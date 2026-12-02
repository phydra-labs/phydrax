# Ordered series and signal processing

`phydrax.series` is the neutral substrate for fixed-capacity numerical data on
one ordered scalar coordinate. A `SeriesSupport` owns shared or per-series
coordinates, node validity, and adjacent-edge connectivity. A `SampledSeries`
attaches a numerical PyTree explicitly to nodes or edges. Inactive edges are
hard component boundaries: pair views and reconstructions never cross them.

Reconstruction is always explicit. Nearest, previous-value, linear, local
cubic-Hermite, and interval-held policies declare their bounds, knot side,
derivative order, and causal capability. They do not infer Euclidean geometry
for a dynamics state or erase trajectory, stochastic, solver, or physical
provenance.

## Ordered scalar series

::: phydrax.series.SeriesSupport

::: phydrax.series.SampledSeries

::: phydrax.series.SeriesPairView

::: phydrax.series.SampledSeriesReconstruction

::: phydrax.series.SeriesEvaluation

## Windows

::: phydrax.signal.hann_window

::: phydrax.signal.hamming_window

::: phydrax.signal.blackman_window

::: phydrax.signal.kaiser_window

::: phydrax.signal.tukey_window

## Framing

::: phydrax.signal.frame

::: phydrax.signal.overlap_add

## Spectral estimation

`WelchSpectrumPlan` prepares a fixed segment/overlap contract with Hann or
Tukey windows and mean or bias-corrected median periodogram averaging.

::: phydrax.signal.WelchSpectrumPlan

::: phydrax.signal.WelchSpectrumResult

## Convolution and FIR filtering

::: phydrax.signal.convolve

::: phydrax.signal.fir_filter

::: phydrax.signal.FIRFilterPlan

::: phydrax.signal.FIRFilterState

::: phydrax.signal.FIRFilterResult

## Rate conversion

::: phydrax.signal.upfirdn

::: phydrax.signal.kaiser_sinc_resampling_filter

::: phydrax.signal.resample_poly

::: phydrax.signal.RationalResamplingPlan

::: phydrax.signal.RationalResamplingState

::: phydrax.signal.RationalResamplingResult

## Periodic Fourier resampling

::: phydrax.signal.fourier_resample

## Fixed wavelet transforms

::: phydrax.signal.WaveletFilterBank

::: phydrax.signal.DiscreteWaveletTransform

::: phydrax.signal.MultiresolutionCoefficients

## Complex baseband, sidelobe windows, and covariance

See the [RF Sensing & SAR Guide](../guides_rf_sensing_sar.md) for complex spectral
estimation, RKHS Matching Pursuit, pulse compression, and OFDM workflows.

::: phydrax.signal.WindowNormalization

---

::: phydrax.signal.WelchWindowKind

---

::: phydrax.signal.WelchAverageKind

---

::: phydrax.signal.WelchDetrendKind

---

::: phydrax.signal.blackman_harris_window

---

::: phydrax.signal.dolph_chebyshev_window

---

::: phydrax.signal.taylor_window

---

::: phydrax.signal.normalize_window

---

::: phydrax.signal.window_enbw

---

::: phydrax.signal.analytic_signal

---

::: phydrax.signal.nco_mix

---

::: phydrax.signal.sample_covariance_matrix

---

::: phydrax.signal.STFTPlan

Set `complex_input=True` for complex STFTs with an FFT size of one or two.
At those sizes a full complex spectrum and a one-sided real spectrum have
the same bin count, so the inverse cannot infer which transform produced it.

## Separable 1D–3D RKHS spectral estimation

::: phydrax.signal.RKHSSpectralPlan

---

::: phydrax.signal.PreparedRKHSSpectral

---

::: phydrax.signal.RKHSSpectralResult

---

::: phydrax.signal.prepare_rkhs_spectral

---

::: phydrax.signal.estimate_rkhs_spectrum

If supplied for noise estimation, `quiet_mask` must select at least one
frequency bin. Matching pursuit stops when the best remaining candidate has
no signal power above the estimated noise contribution.

## Pulse compression and ambiguity functions

::: phydrax.signal.PulseCompressionMode

---

::: phydrax.signal.PulseCompressionScaling

---

::: phydrax.signal.PulseCompressionMethod

---

::: phydrax.signal.AmbiguityKind

---

::: phydrax.signal.PulseCompressionPlan

---

::: phydrax.signal.PreparedPulseCompression

---

::: phydrax.signal.PulseCompressionResult

---

::: phydrax.signal.prepare_pulse_compression

---

::: phydrax.signal.design_spectral_weighting_fir

---

::: phydrax.signal.ambiguity_function

## Differentiable OFDM and delay-domain filtering

::: phydrax.signal.OFDMInterpolationKind

---

::: phydrax.signal.OFDMResourceGrid

---

::: phydrax.signal.OFDMPlan

---

::: phydrax.signal.ofdm_modulate

---

::: phydrax.signal.ofdm_demodulate

---

::: phydrax.signal.DelayDomainTukeyFilter

---

::: phydrax.signal.OFDMChannelEstimatorPlan

Channel estimation requires at least one active pilot with a finite, nonzero
reference value. Guard and DC null bins are not pilot observations. Frequency
interpolation uses the pilots present in each symbol, including staggered
pilot layouts. With `"separable-lmmse"`, the frequency and time passes use the
noise variance of each frame independently.

---

::: phydrax.signal.OFDMChannelEstimateResult

## Digital constellations and soft demapping

::: phydrax.signal.ConstellationKind

---

::: phydrax.signal.DemappingMode

---

::: phydrax.signal.Constellation

---

::: phydrax.signal.ModulationMapperPlan

---

::: phydrax.signal.SoftDemapperPlan
