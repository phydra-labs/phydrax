#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax._trainable import ArrayRole, resolve_array_roles
from phydrax.signal import (
    ambiguity_function,
    Constellation,
    DelayDomainTukeyFilter,
    design_spectral_weighting_fir,
    ModulationMapperPlan,
    ofdm_demodulate,
    ofdm_modulate,
    OFDMChannelEstimatorPlan,
    OFDMPlan,
    OFDMResourceGrid,
    prepare_pulse_compression,
    PulseCompressionPlan,
    SoftDemapperPlan,
    taylor_window,
)


def _lfm_chirp(
    num_samples: int, bandwidth_hz: float, sample_rate_hz: float
) -> np.ndarray:
    duration = num_samples / sample_rate_hz
    t = (
        np.arange(num_samples, dtype=np.float64) - 0.5 * (num_samples - 1)
    ) / sample_rate_hz
    slope = bandwidth_hz / duration
    return np.exp(1.0j * np.pi * slope * t * t)


def _peak_sidelobe_db(
    compressed: np.ndarray, peak_idx: int, mainlobe_half_width: int
) -> float:
    mag = np.abs(compressed)
    peak = float(mag[peak_idx])
    mask = np.ones(mag.size, dtype=bool)
    lo = max(0, peak_idx - mainlobe_half_width)
    hi = min(mag.size, peak_idx + mainlobe_half_width + 1)
    mask[lo:hi] = False
    return float(20.0 * np.log10(np.max(mag[mask]) / peak + 1.0e-16))


@pytest.mark.strict_jax
def test_lfm_pulse_compression_peak_width_sidelobes_and_fir_weighting() -> None:
    fs = 100.0e6
    bw = 25.0e6
    n_ref = 128
    chirp = _lfm_chirp(n_ref, bw, fs)

    # Embed delayed echo starting at sample index 40 inside length-256 receive buffer.
    delay_idx = 40
    rx = np.zeros(256, dtype=np.complex128)
    rx[delay_idx : delay_idx + n_ref] = 1.5 * np.exp(0.4j) * chirp

    plan_fft = PulseCompressionPlan(
        mode="input-length", scaling="unit-peak", method="fft"
    )
    plan_dir = PulseCompressionPlan(
        mode="input-length", scaling="unit-peak", method="direct"
    )
    prep_fft = prepare_pulse_compression(plan_fft, jnp.asarray(chirp))
    prep_dir = prepare_pulse_compression(plan_dir, jnp.asarray(chirp))

    res_fft = jax.jit(lambda x: prep_fft.apply(x))(jnp.asarray(rx))
    res_dir = prep_dir.apply(jnp.asarray(rx))
    assert bool(res_fft.finite)
    assert int(res_fft.peak_index) == delay_idx
    np.testing.assert_allclose(res_fft.peak_magnitude, 1.5, rtol=1.0e-12)
    np.testing.assert_allclose(res_fft.compressed, res_dir.compressed, atol=1.0e-11)

    # Check 3 dB mainlobe width ≈ 0.886 / B via 16x oversampled correlation around peak.
    oversample = 16
    chirp_os = _lfm_chirp(n_ref * oversample, bw, fs * oversample)
    prep_os = prepare_pulse_compression(
        PulseCompressionPlan(mode="full", scaling="unit-peak", method="fft"),
        jnp.asarray(chirp_os),
    )
    auto_os = np.abs(np.asarray(prep_os.apply(jnp.asarray(chirp_os)).compressed))
    above_half_power = np.flatnonzero(auto_os >= 1.0 / np.sqrt(2.0))
    width_s = (above_half_power[-1] - above_half_power[0]) / (fs * oversample)
    expected_width_s = 0.886 / bw
    np.testing.assert_allclose(width_s, expected_width_s, rtol=0.08)

    # Unweighted LFM first null is at fs/bw = 4 samples; first sidelobe is ≈ -13.3 dB.
    psl_unweighted = _peak_sidelobe_db(np.asarray(res_fft.compressed), delay_idx, 4)
    assert -14.5 < psl_unweighted < -12.0

    tay = taylor_window(
        n_ref, nbar=5, sidelobe_db=35.0, periodic=False, dtype=jnp.float64
    )
    prep_tay = prepare_pulse_compression(plan_fft, jnp.asarray(chirp), window=tay)
    res_tay = prep_tay.apply(jnp.asarray(rx))
    psl_tay = _peak_sidelobe_db(np.asarray(res_tay.compressed), delay_idx, 10)
    assert psl_tay < -28.0

    # Spectral-weighting mismatched FIR via native phydrax.linalg.solve:
    # (a) Windowed target on oversampled LFM suppresses sidelobes by > 15 dB.
    fir_lfm = design_spectral_weighting_fir(
        jnp.asarray(chirp), target_window=tay, filter_length=n_ref, regularization=1.0e-4
    )
    compressed_fir = np.convolve(chirp, np.asarray(fir_lfm), mode="full")
    peak_fir = int(np.argmax(np.abs(compressed_fir)))
    psl_fir = _peak_sidelobe_db(compressed_fir, peak_fir, 10)
    assert psl_fir < psl_unweighted - 15.0

    # (b) Minimum-ISL mismatched FIR on full-band Barker-13 suppresses PSL from -22.3 dB to < -35 dB.
    barker13 = np.asarray([1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1], dtype=np.float64)
    fir_barker = design_spectral_weighting_fir(
        jnp.asarray(barker13), filter_length=39, regularization=1.0e-6
    )
    compressed_barker = np.convolve(barker13, np.asarray(fir_barker), mode="full")
    peak_barker = int(np.argmax(np.abs(compressed_barker)))
    psl_barker = _peak_sidelobe_db(compressed_barker, peak_barker, 0)
    assert psl_barker < -35.0

    # Unit-energy scaling preserves kernel unit L2 norm and differentiability.
    prep_ue = prepare_pulse_compression(
        PulseCompressionPlan(mode="valid", scaling="unit-energy"), jnp.asarray(chirp)
    )
    np.testing.assert_allclose(prep_ue.kernel_energy, 1.0, atol=1.0e-13)
    grad_rx = jax.grad(lambda x: jnp.sum(jnp.abs(prep_ue.apply(x).compressed) ** 2))(
        jnp.asarray(rx)
    )
    assert bool(jnp.all(jnp.isfinite(grad_rx)))


@pytest.mark.strict_jax
def test_ambiguity_function_volume_conservation_and_wideband_limit() -> None:
    fs = 10.0
    n_samples = 24
    waveform = _lfm_chirp(n_samples, 3.0, fs)
    waveform = waveform / np.sqrt(np.sum(np.abs(waveform) ** 2) / fs)

    delays = np.arange(-(n_samples - 1), n_samples, dtype=np.float64) / fs
    n_doppler = 32
    dopplers = np.arange(n_doppler, dtype=np.float64) * (fs / n_doppler) - 0.5 * fs

    chi = jax.jit(
        lambda u: ambiguity_function(
            u, jnp.asarray(delays), jnp.asarray(dopplers), sample_rate_hz=fs
        )
    )(jnp.asarray(waveform))
    assert chi.shape == (delays.size, dopplers.size)

    dtau = 1.0 / fs
    dfd = fs / n_doppler
    volume = float(jnp.sum(jnp.abs(chi) ** 2) * dtau * dfd)
    chi_zero = ambiguity_function(
        jnp.asarray(waveform),
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
        sample_rate_hz=fs,
    )
    np.testing.assert_allclose(float(jnp.abs(chi_zero[0, 0])), 1.0, atol=1.0e-12)
    np.testing.assert_allclose(volume, float(jnp.abs(chi_zero[0, 0]) ** 2), rtol=1.0e-11)

    # Wideband ambiguity approaches narrowband as f_D / f_c -> 0.
    small_delays = jnp.asarray([-0.2, 0.0, 0.25], dtype=jnp.float64)
    small_dopplers = jnp.asarray([-0.5, 0.0, 0.5], dtype=jnp.float64)
    chi_nb = ambiguity_function(
        jnp.asarray(waveform),
        small_delays,
        small_dopplers,
        sample_rate_hz=fs,
        kind="narrowband",
    )
    chi_wb = ambiguity_function(
        jnp.asarray(waveform),
        small_delays,
        small_dopplers,
        sample_rate_hz=fs,
        kind="wideband",
        carrier_frequency_hz=1.0e9,
    )
    np.testing.assert_allclose(chi_wb, chi_nb, rtol=1.0e-6, atol=1.0e-6)


@pytest.mark.strict_jax
def test_ofdm_circular_convolution_isi_evidence_and_differentiable_tukey_filter() -> None:
    n_fft = 64
    cp_len = 16
    n_sym = 4
    pilot_mask = np.zeros((n_sym, n_fft), dtype=bool)
    pilot_mask[0::2, 0::4] = True
    rng = np.random.default_rng(55)
    pilot_vals = np.zeros((n_sym, n_fft), dtype=np.complex128)
    pilot_vals[pilot_mask] = np.exp(
        1.0j * rng.uniform(0.0, 2.0 * np.pi, int(np.sum(pilot_mask)))
    )

    grid = OFDMResourceGrid(
        fft_size=n_fft,
        subcarrier_spacing_hz=15.0e3,
        num_symbols=n_sym,
        cyclic_prefix_length=cp_len,
        dc_null=False,
        guard_carriers=(0, 0),
        pilot_mask=pilot_mask,
        pilot_values=pilot_vals,
    )
    ofdm = OFDMPlan(grid, unit_power_fft=True)

    tx_grid = rng.standard_normal((n_sym, n_fft)) + 1.0j * rng.standard_normal(
        (n_sym, n_fft)
    )
    tx_grid[pilot_mask] = pilot_vals[pilot_mask]

    tx_time = jax.jit(lambda x: ofdm_modulate(ofdm, x))(jnp.asarray(tx_grid))
    rx_ideal = jax.jit(lambda x: ofdm_demodulate(ofdm, x))(tx_time)
    np.testing.assert_allclose(rx_ideal, tx_grid, atol=1.0e-12)

    # Multipath channel within cyclic prefix (L_ch = 6 <= L_cp + 1 = 17): exact circular convolution!
    h_short = np.zeros(6, dtype=np.complex128)
    h_short[0] = 1.0 + 0.0j
    h_short[2] = 0.4 - 0.3j
    h_short[5] = -0.25 + 0.15j
    rx_time_short = np.convolve(np.asarray(tx_time), h_short, mode="full")[: tx_time.size]
    rx_grid_short = ofdm_demodulate(ofdm, jnp.asarray(rx_time_short))
    h_freq_true = np.fft.fftshift(np.fft.fft(h_short, n=n_fft))
    np.testing.assert_allclose(
        rx_grid_short, tx_grid * h_freq_true[None, :], atol=1.0e-12
    )

    # Channel estimation (separable-LMMSE + automatic Tukey delay filter) recovers H cleanly.
    tukey_filter = DelayDomainTukeyFilter(n_fft)
    estimator = OFDMChannelEstimatorPlan(
        grid,
        interpolation="separable-lmmse",
        delay_spread_samples=8.0,
        delay_filter=tukey_filter,
    )
    est_short = jax.jit(lambda y: estimator.estimate(y, noise_variance=1.0e-6))(
        rx_grid_short
    )
    assert bool(est_short.successful)
    assert float(est_short.isi_energy_ratio) < 1.0e-3
    # Active interior subcarriers match ground-truth frequency response closely.
    np.testing.assert_allclose(
        est_short.channel_estimate[:, 4:-4],
        np.broadcast_to(h_freq_true[None, 4:-4], (n_sym, n_fft - 8)),
        atol=3.0e-2,
    )

    # Channel exceeding CP (L_ch = 25 > L_cp + 1 = 17) triggers explicit ISI evidence!
    h_long = np.zeros(25, dtype=np.complex128)
    h_long[0] = 1.0
    h_long[22] = 0.7 - 0.2j
    rx_time_long = np.convolve(np.asarray(tx_time), h_long, mode="full")[: tx_time.size]
    rx_grid_long = ofdm_demodulate(ofdm, jnp.asarray(rx_time_long))
    est_long = estimator.estimate(rx_grid_long, noise_variance=1.0e-4)
    assert float(est_long.isi_energy_ratio) > 0.02
    assert float(est_long.isi_energy_ratio) > 20.0 * float(est_short.isi_energy_ratio)

    # Full-band preamble pilots resolve the exact tap-22 out-of-CP energy directly (> 0.2).
    dense_mask = np.zeros((n_sym, n_fft), dtype=bool)
    dense_mask[0, :] = True
    dense_grid = OFDMResourceGrid(
        fft_size=n_fft,
        subcarrier_spacing_hz=15.0e3,
        num_symbols=n_sym,
        cyclic_prefix_length=cp_len,
        pilot_mask=dense_mask,
        pilot_values=np.where(dense_mask, tx_grid, 0.0),
    )
    est_dense = OFDMChannelEstimatorPlan(dense_grid, interpolation="nearest").estimate(
        rx_grid_long
    )
    assert float(est_dense.isi_energy_ratio) > 0.20

    # Differentiability of DelayDomainTukeyFilter wrt (tau, alpha) verified against finite differences.
    h_noisy = jnp.asarray(h_freq_true) + 0.05 * jnp.asarray(
        rng.standard_normal(n_fft) + 1.0j * rng.standard_normal(n_fft)
    )

    def filter_loss(tau_val: jax.Array, alpha_val: jax.Array) -> jax.Array:
        out, _, _ = tukey_filter.apply(h_noisy, tau=tau_val, alpha=alpha_val)
        return jnp.sum(
            jnp.real(
                (out - jnp.asarray(h_freq_true))
                * jnp.conj(out - jnp.asarray(h_freq_true))
            )
        )

    tau0 = jnp.asarray(10.0, dtype=jnp.float64)
    alpha0 = jnp.asarray(0.4, dtype=jnp.float64)
    g_tau, g_alpha = jax.jit(jax.grad(filter_loss, argnums=(0, 1)))(tau0, alpha0)
    eps = 1.0e-5
    fd_tau = (filter_loss(tau0 + eps, alpha0) - filter_loss(tau0 - eps, alpha0)) / (
        2.0 * eps
    )
    fd_alpha = (filter_loss(tau0, alpha0 + eps) - filter_loss(tau0, alpha0 - eps)) / (
        2.0 * eps
    )
    np.testing.assert_allclose(g_tau, fd_tau, rtol=1.0e-5, atol=1.0e-6)
    np.testing.assert_allclose(g_alpha, fd_alpha, rtol=1.0e-5, atol=1.0e-6)


@pytest.mark.strict_jax
def test_ofdm_estimator_interpolates_staggered_pilots_without_zero_fill() -> None:
    mask = np.asarray(
        [
            [True, False, True, False],
            [False, False, False, False],
            [False, True, False, True],
        ]
    )
    grid = OFDMResourceGrid(
        4, 1.0e3, 3, pilot_mask=mask, pilot_values=mask.astype(np.float64)
    )
    estimator = OFDMChannelEstimatorPlan(grid, interpolation="linear")
    channel_by_symbol = np.asarray([[1.0 + 1j], [2.0 + 2j], [3.0 + 3j]])
    received = np.where(mask, channel_by_symbol, 17.0 + 19j)
    result = jax.jit(lambda y: estimator.estimate(y))(jnp.asarray(received))
    assert bool(result.successful)
    np.testing.assert_allclose(
        result.channel_estimate, np.broadcast_to(channel_by_symbol, mask.shape)
    )


@pytest.mark.strict_jax
def test_ofdm_dense_lmmse_uses_each_frames_noise_variance() -> None:
    mask = np.ones((1, 4), dtype=np.bool_)
    grid = OFDMResourceGrid(4, 1.0e3, 1, pilot_mask=mask, pilot_values=np.ones((1, 4)))
    estimator = OFDMChannelEstimatorPlan(
        grid, interpolation="separable-lmmse", delay_spread_samples=4.0
    )
    received = jnp.ones((2, 1, 4), dtype=jnp.complex128)
    noise = jnp.asarray([0.25, 1.0], dtype=jnp.float64)
    result = jax.jit(lambda r, n: estimator.estimate(r, noise_variance=n))(
        received, noise
    )
    assert bool(result.successful)
    # Both correlations are the identity, so each pass shrinks by 1 / (1 + n).
    expected = (1.0 + np.asarray(noise)) ** -2
    np.testing.assert_allclose(
        result.channel_estimate, np.broadcast_to(expected[:, None, None], (2, 1, 4))
    )


@pytest.mark.strict_jax
def test_ofdm_odd_fft_matches_centered_reference_in_low_precision() -> None:
    size = 1023
    symbols = np.zeros((1, size), dtype=np.float16)
    symbols[0, size // 2 + 1] = 1.0
    plan = OFDMPlan(OFDMResourceGrid(size, 1000.0, 1))
    actual = jax.jit(lambda x: plan.modulate(x))(jnp.asarray(symbols))
    expected = np.exp((2.0j * np.pi / size) * np.arange(size)) / np.sqrt(size)
    assert actual.dtype == jnp.complex64
    np.testing.assert_allclose(actual, expected, atol=3.0e-8)


def test_ofdm_guard_and_dc_null_count_overlapping_exclusions_once() -> None:
    grid = OFDMResourceGrid(4, 1000.0, 1, dc_null=True, guard_carriers=(3, 0))
    np.testing.assert_array_equal(grid.active_mask, [False, False, False, True])


@pytest.mark.strict_jax
def test_automatic_delay_filter_jacobian_is_finite_for_single_path() -> None:
    filt = DelayDomainTukeyFilter(8)
    flat = jnp.ones((8,), dtype=jnp.float64)
    derivative = jax.jacrev(lambda h: jnp.real(filt.apply(h)[0]))(flat)
    assert bool(jnp.all(jnp.isfinite(derivative)))


@pytest.mark.strict_jax
def test_constellation_shaping_gradients_and_soft_demapper_llr_calibration() -> None:
    # Verify ParameterOwner role resolution on Constellation + ModulationMapperPlan + SoftDemapperPlan.
    qam16 = Constellation("qam", 4)
    mapper = ModulationMapperPlan(qam16)
    demapper_app = SoftDemapperPlan(qam16, mode="exact-app")
    demapper_max = SoftDemapperPlan(qam16, mode="max-log")

    roles = resolve_array_roles(demapper_app)
    assert roles.violations == ()
    assert roles.unclassified == ()
    assert roles.role_of(".constellation.points") is ArrayRole.PARAMETER
    assert roles.role_of(".constellation.bit_labels") is ArrayRole.FIXED

    # Unit average symbol energy & zero mean for built-in constellations.
    for kind, bps in (("bpsk", 1), ("qpsk", 2), ("pam", 3), ("qam", 4), ("qam", 6)):
        c = Constellation(kind, bps)
        pts = c.normalized_points()
        np.testing.assert_allclose(jnp.mean(pts), 0.0, atol=1.0e-14)
        np.testing.assert_allclose(jnp.mean(jnp.abs(pts) ** 2), 1.0, atol=1.0e-14)

    # Exact BPSK LLR calibration: L(y) = 4 * Re(y) / N0 and odd symmetry L(-y) = -L(y).
    bpsk = Constellation("bpsk", 1)
    bpsk_demap = SoftDemapperPlan(bpsk, mode="exact-app")
    y_bpsk = jnp.asarray([-1.2 + 0.3j, 0.0 + 0.5j, 1.2 - 0.3j], dtype=jnp.complex128)
    n0 = jnp.asarray(0.4, dtype=jnp.float64)
    llrs_bpsk = bpsk_demap.demap(y_bpsk, n0)
    np.testing.assert_allclose(
        llrs_bpsk, 4.0 * jnp.real(y_bpsk) / n0, rtol=1.0e-12, atol=1.0e-12
    )
    np.testing.assert_allclose(llrs_bpsk[0], -llrs_bpsk[2], atol=1.0e-13)

    # 16-QAM round-trip + high-SNR convergence of exact-APP and max-log + BICM-ID priors.
    rng = np.random.default_rng(99)
    bits = jnp.asarray(rng.integers(0, 2, size=(32 * 4,)), dtype=jnp.int32)
    tx_syms = jax.jit(lambda b: mapper.map_bits(b))(bits)
    assert tx_syms.shape == (32,)

    llrs_app_hi = jax.jit(
        lambda y: demapper_app.demap(y, jnp.asarray(0.01, dtype=jnp.float64))
    )(tx_syms)
    llrs_max_hi = jax.jit(
        lambda y: demapper_max.demap(y, jnp.asarray(0.01, dtype=jnp.float64))
    )(tx_syms)
    hard_bits = (llrs_app_hi > 0.0).astype(jnp.int32)
    np.testing.assert_array_equal(hard_bits, bits)
    np.testing.assert_allclose(llrs_app_hi, llrs_max_hi, rtol=1.0e-3, atol=1.0e-3)

    # BICM-ID extrinsic identity: L_ext(prior) == L_app(prior) - prior.
    priors = jnp.asarray(rng.standard_normal(bits.shape), dtype=jnp.float64)
    noisy_syms = tx_syms + jnp.asarray(
        0.2
        * (rng.standard_normal(tx_syms.shape) + 1.0j * rng.standard_normal(tx_syms.shape))
    )
    app_with_prior = demapper_app.demap(
        noisy_syms,
        jnp.asarray(0.08, dtype=jnp.float64),
        prior_llrs=priors,
        return_extrinsic=False,
    )
    ext_with_prior = demapper_app.demap(
        noisy_syms,
        jnp.asarray(0.08, dtype=jnp.float64),
        prior_llrs=priors,
        return_extrinsic=True,
    )
    np.testing.assert_allclose(ext_with_prior, app_with_prior - priors, atol=1.0e-12)

    # Geometric constellation shaping: gradients flow cleanly wrt trainable Constellation.points.
    custom = Constellation(
        "custom",
        2,
        points=jnp.asarray(
            [-1.2 - 0.8j, -0.7 + 1.1j, 0.9 - 1.0j, 1.0 + 0.7j], dtype=jnp.complex128
        ),
    )

    def bce_loss(constellation: Constellation) -> jax.Array:
        m = ModulationMapperPlan(constellation)
        d = SoftDemapperPlan(constellation, mode="exact-app")
        b = jnp.asarray([0, 0, 0, 1, 1, 0, 1, 1], dtype=jnp.int32)
        s = m.map_bits(b)
        llrs = d.demap(s, jnp.asarray(0.2, dtype=jnp.float64))
        targets = b.astype(jnp.float64)
        return jnp.mean(jax.nn.softplus(llrs) - targets * llrs)

    grad_c = eqx.filter_grad(bce_loss)(custom)
    assert grad_c.points is not None
    assert bool(jnp.all(jnp.isfinite(grad_c.points)))
    assert float(jnp.linalg.norm(grad_c.points)) > 0.0


@pytest.mark.strict_jax
def test_mapper_rejects_fractional_bits_before_integer_conversion() -> None:
    mapper = ModulationMapperPlan(Constellation("bpsk", 1))
    with pytest.raises(eqx.EquinoxRuntimeError, match="only 0 and 1"):
        mapper.map_bits(jnp.asarray([1.0, 0.25], dtype=jnp.float64))


def test_custom_constellation_rejects_duplicate_bit_labels() -> None:
    with pytest.raises(eqx.EquinoxRuntimeError, match="every label exactly once"):
        Constellation(
            "custom",
            1,
            points=jnp.asarray([-1.0, 1.0]),
            bit_labels=jnp.zeros((2, 1), dtype=jnp.int32),
        )
