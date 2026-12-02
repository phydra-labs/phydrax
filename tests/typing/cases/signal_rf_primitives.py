"""Static typing contracts for Wave 2 numerics, covariance shrinkage, and RF/DSP."""

from __future__ import annotations

from typing import assert_type

from jax import Array

from phydrax._numerics import (
    compensated_phasor,
    kahan_sum,
    reduced_product_cycles,
    two_product_fma,
    two_sum,
)
from phydrax.linalg import (
    CovarianceShrinkagePlan,
    CovarianceShrinkageResult,
    shrink_covariance,
)
from phydrax.signal import (
    ambiguity_function,
    analytic_signal,
    blackman_harris_window,
    Constellation,
    DelayDomainTukeyFilter,
    design_spectral_weighting_fir,
    dolph_chebyshev_window,
    estimate_rkhs_spectrum,
    ModulationMapperPlan,
    nco_mix,
    normalize_window,
    ofdm_demodulate,
    ofdm_modulate,
    OFDMChannelEstimateResult,
    OFDMChannelEstimatorPlan,
    OFDMPlan,
    OFDMResourceGrid,
    prepare_pulse_compression,
    prepare_rkhs_spectral,
    PreparedPulseCompression,
    PreparedRKHSSpectral,
    PulseCompressionPlan,
    PulseCompressionResult,
    RKHSSpectralPlan,
    RKHSSpectralResult,
    sample_covariance_matrix,
    SoftDemapperPlan,
    STFTPlan,
    taylor_window,
    WelchSpectrumPlan,
    WelchSpectrumResult,
    window_enbw,
)


def error_free_and_shrinkage_contracts(x: Array, y: Array, cov: Array) -> None:
    s_sum, e_sum = two_sum(x, y)
    assert_type(s_sum, Array)
    assert_type(e_sum, Array)
    p_val, e_val = two_product_fma(x, y)
    assert_type(p_val, Array)
    assert_type(e_val, Array)
    assert_type(reduced_product_cycles(x, y), Array)
    assert_type(compensated_phasor(x, y, sign=-1, reference_delay_s=0.0), Array)
    assert_type(kahan_sum(x, axis=-1), Array)

    plan = CovarianceShrinkagePlan(method="oas", loading=0.0, compute_cholesky=True)
    assert_type(plan, CovarianceShrinkagePlan)
    shrunk = plan.evaluate(cov, 8)
    assert_type(shrunk, CovarianceShrinkageResult)
    assert_type(shrunk.shrunk_covariance, Array)
    assert_type(shrunk.shrinkage_intensity, Array)
    assert_type(shrunk.cholesky_factor, Array | None)
    assert_type(shrink_covariance(cov, 8, method="rblw"), CovarianceShrinkageResult)

    # Deliberate static misuse checks on closed selectors.
    # ty: ignore[invalid-argument-type]
    compensated_phasor(x, y, sign=0)
    # ty: ignore[invalid-argument-type]
    CovarianceShrinkagePlan(method="unknown")


def signal_rf_dsp_contracts(
    sig: Array, snapshots: Array, delays: Array, dopplers: Array, bits: Array
) -> None:
    w_bh = blackman_harris_window(32, normalization="coherent-gain")
    w_cheb = dolph_chebyshev_window(32, 60.0, normalization="noise-power")
    w_tay = taylor_window(32, nbar=4, sidelobe_db=30.0, normalization="unit-energy")
    assert_type(w_bh, Array)
    assert_type(w_cheb, Array)
    assert_type(w_tay, Array)
    assert_type(normalize_window(w_tay, "coherent-gain"), Array)
    assert_type(window_enbw(w_tay), Array)

    assert_type(analytic_signal(sig), Array)
    assert_type(nco_mix(sig, 1.0e6, 10.0e6, sign=-1), Array)
    assert_type(
        sample_covariance_matrix(snapshots, forward_backward=True, subarray_size=4),
        Array,
    )

    stft = STFTPlan(w_bh, 8, fft_size=32, complex_input=True)
    assert_type(stft.transform(sig), Array)
    assert_type(stft.inverse(snapshots, length=32), Array)
    welch = WelchSpectrumPlan(0.01, 32, window="blackman-harris", complex_input=True)
    assert_type(welch.evaluate(sig), WelchSpectrumResult)

    rkhs_plan = RKHSSpectralPlan((32,), grid_shape=(64,), max_atoms=4)
    rkhs_prep = prepare_rkhs_spectral(rkhs_plan)
    assert_type(rkhs_prep, PreparedRKHSSpectral)
    assert_type(estimate_rkhs_spectrum(rkhs_prep, sig), RKHSSpectralResult)

    pc_plan = PulseCompressionPlan(mode="input-length", scaling="unit-peak")
    pc_prep = prepare_pulse_compression(pc_plan, sig)
    assert_type(pc_prep, PreparedPulseCompression)
    assert_type(pc_prep.apply(sig), PulseCompressionResult)
    assert_type(design_spectral_weighting_fir(sig, filter_length=64), Array)
    assert_type(ambiguity_function(sig, delays, dopplers, sample_rate_hz=1.0), Array)

    grid = OFDMResourceGrid(64, 15.0e3, 4, cyclic_prefix_length=16)
    ofdm = OFDMPlan(grid)
    assert_type(ofdm_modulate(ofdm, snapshots), Array)
    assert_type(ofdm_demodulate(ofdm, sig), Array)
    tukey = DelayDomainTukeyFilter(64)
    est_plan = OFDMChannelEstimatorPlan(
        grid, interpolation="separable-lmmse", delay_filter=tukey
    )
    assert_type(est_plan.estimate(snapshots), OFDMChannelEstimateResult)

    const = Constellation("qam", 4)
    mapper = ModulationMapperPlan(const)
    demapper = SoftDemapperPlan(const, mode="exact-app")
    assert_type(const.normalized_points(), Array)
    assert_type(mapper.map_bits(bits), Array)
    assert_type(demapper.demap(sig, 0.1), Array)

    # Deliberate static misuse checks on closed selectors and nominal classes.
    # ty: ignore[invalid-argument-type]
    normalize_window(w_tay, "invalid")
    # ty: ignore[invalid-argument-type]
    PulseCompressionPlan(mode="bad")
    # ty: ignore[invalid-argument-type]
    SoftDemapperPlan(const, mode="bad")
    # ty: ignore[invalid-argument-type]
    prepare_rkhs_spectral("not-a-plan")
    # ty: ignore[invalid-argument-type]
    ofdm_modulate("not-a-plan", snapshots)
