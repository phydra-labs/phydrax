# RF sensing, radar DSP, SAR imaging, and multi-target tracking

Phydrax composes spectral signal processing, covariance regularization, differentiable
radar waveforms, receiver front-end modeling, zero-host-sync detection and array
processing, Synthetic Aperture Radar (SAR) operators, stochastic RF channels, and
Bayesian multi-target tracking into one end-to-end differentiable stack.

## Complex spectral DSP, RKHS Matching Pursuit, and covariance shrinkage

### Windows, complex STFT/Welch, and analytic signals

`phydrax.signal` extends real-valued DSP with complex baseband primitives:

- **Sidelobe-controlled windows**: `blackman_harris_window`, `dolph_chebyshev_window`,
  and `taylor_window` support explicit normalization (`WindowNormalization`:
  `"coherent-gain"`, `"noise-power"`, `"unit-energy"`, `"none"` via `normalize_window`)
  and exact equivalent noise bandwidth measurement (`window_enbw`).
- **Complex baseband transforms**: `analytic_signal`, `nco_mix`,
  `sample_covariance_matrix` (with forward-backward averaging and spatial smoothing),
  and complex-input modes on `STFTPlan(..., complex_input=True)` and
  `WelchSpectrumPlan(..., complex_input=True)`.

### Separable 1D–3D RKHS spectral estimation

`RKHSSpectralPlan` estimates sparse off-grid harmonic or spatial-Doppler spectra on
1D, 2D, or 3D observation grids using separable Slepian eigenmodes in a Reproducing
Kernel Hilbert Space:

- `prepare_rkhs_spectral` precomputes separable eigenbases and cross-atom deflation tables
  (`PreparedRKHSSpectral`).
- `estimate_rkhs_spectrum` executes fixed-capacity Matching Pursuit with optional
  `noise_variance` and `quiet_mask`, returning `RKHSSpectralResult` with atom locations,
  complex amplitudes, denoised field, and residual evidence.

### Hermitian covariance shrinkage

`phydrax.linalg` provides closed-form Hermitian covariance regularization through
`CovarianceShrinkagePlan(method="rblw" | "oas" | "diagonal-loading", ...)` and
`shrink_covariance`:

- Implements Rao–Blackwell Ledoit–Wolf (`"rblw"`), Oracle Approximating Shrinkage
  (`"oas"`), and explicit `"diagonal-loading"`.
- Returns `CovarianceShrinkageResult` containing the shrunk Hermitian matrix, optimal
  shrinkage intensity, conditioning diagnostics, and an optional native Cholesky factor
  with inversion-free `whiten()`.

### Pulse compression, OFDM, and constellations

- **Pulse compression and ambiguity**: `PulseCompressionPlan` and
  `prepare_pulse_compression` execute FFT or direct matched/mismatched filtering with
  explicit scaling (`"none"`, `"unit-energy"`, `"unit-peak"`).
  `design_spectral_weighting_fir` solves for finite sidelobe-suppressing mismatched FIR
  filters via native `phydrax.linalg.solve`. `ambiguity_function` evaluates narrowband
  and wideband cross-ambiguity surfaces.
- **Differentiable OFDM and delay filtering**: `OFDMResourceGrid`, `OFDMPlan`,
  `ofdm_modulate`, and `ofdm_demodulate` implement guard bands, DC nulling, cyclic
  prefixes, and pilot grids. `OFDMChannelEstimatorPlan` combines least-squares pilot
  extraction, `"linear"` / `"nearest"` / `"separable-lmmse"` interpolation, and
  `DelayDomainTukeyFilter` (a smooth sigmoid-gated differentiable delay-domain channel
  filter).
- **Modulation and soft demapping**: `Constellation` (with trainable or canonical QAM/PSK
  geometry), `ModulationMapperPlan`, and `SoftDemapperPlan` (`mode="exact-app" |
  "max-log"`) bridge waveforms directly to LLR factor-graph decoders.

## Open radar waveforms, echo synthesis, and 8-stage RF front end

`phydrax.sensing` defines `AbstractRadarWaveform` and seven concrete differentiable
baseband waveforms:

| Waveform | Key parameters & capabilities |
|---|---|
| `LFMWaveform` | Up/down linear chirp (`LFMSweepDirection`), analytical chirp slope and phase. |
| `FMCWWaveform` | Sawtooth or triangle ramps (`FMCWRampKind`) with optional TDM/DDM MIMO multiplexing (`tx_sequence`). |
| `PhaseCodeWaveform` | `"barker"`, `"frank"`, `"p1"`–`"p4"`, `"zadoff-chu"`, and `"custom"` via `phase_code_sequence`. |
| `SteppedFMWaveform` | Phase-restarted frequency-stepped burst (`step_frequencies_hz`). |
| `OFDMRadarWaveform` | Joint radar/communications waveform backed by `OFDMResourceGrid`. |
| `PMCWWaveform` | Continuous-wave phase-modulated sequence (`from_m_sequence`, `from_phase_code`). |
| `SampledWaveform` | Arbitrary differentiable waveform table with 4-tap Catmull–Rom cubic interpolation. |

- **Pulse timelines and coherent echo synthesis**: `RadarTimelinePlan` constructs
  `"fixed-prf"`, `"staggered-pri"`, or `"explicit"` pulse schedules with fill pulses and
  jitter. `RadarEchoSynthesisPlan` synthesizes `"fast-time"`, `"fd-stepped"`, or
  `"dechirped"` baseband radar cubes from either explicit point-target kinematics
  (`synthesize`) or ray-traced `CoherentChannelPaths` (`synthesize_from_paths`).
  `fmcw_acquisition_from_waveform` and `FMCWTransformPlan` connect synthesized FMCW cubes
  directly to range–Doppler processing with Taylor or Dolph–Chebyshev windows.
- **Physically ordered 8-stage RF front-end chain**: `RFFrontEndChainPlan` enforces
  canonical physical stage precedence (`RFFrontEndStageRank`) while propagating
  analytical noise power, ENBW, circularity, and quantization step through
  `SignalDescription`:
  1. `STCStage` (Sensitivity Time Control fast-time gain profile)
  2. `ThermalNoiseStage` (`k_B T F B` additive noise)
  3. `OscillatorPhaseNoiseStage` (polynomial drift + Wiener or Leeson PLL phase noise)
  4. `AnalogFilterStage` (Butterworth, Chebyshev I/II, Elliptic, or Bessel IIR with exact ENBW)
  5. `AmplifierNonlinearityStage` (linear, Rapp, Saleh, or memory-polynomial PA/LNA)
  6. `IQImbalanceStage` (quadrature gain/phase imbalance and image-rejection ratio)
  7. `DCOffsetStage` (complex DC bias injection)
  8. `ADCQuantizerStage` (2–24 bit mid-tread quantizer with rail clipping evidence and optional straight-through estimator)

## Device-sparse CFAR, MTI/STAP, array DOA, and masked DBSCAN

All detection, clutter suppression, angle-of-arrival, and clustering kernels operate with
fixed capacity and zero host synchronization inside `jax.jit`:

- **CFAR detection**: `CFARPlan` implements 1D and 2D `"ca"`, `"go"`, `"so"`, and `"os"`
  detectors with `"clip"` or `"circular"` boundaries and exact `analytic_cfar_multiplier`.
  `RangeDopplerCFARCascadePlan` runs an orthogonal two-stage Doppler-then-Range cascade
  returning a fixed-capacity `SparseDetectionTable` with overflow status (`CFARStatus`).
- **MTI and STAP**: `MTIClutterPlan` implements mean projection, single/double delay
  cancelers, and velocity notches. `STAPPlan` pairs `space_time_steering_vector` with
  native covariance shrinkage (`"rblw"`, `"oas"`, `"diagonal-loading"`, or `"full"`) and
  Cholesky solves under `"distortionless"` or `"unit-noise-gain"` normalization.
- **Virtual MIMO and sparse DOA**: `VirtualMIMOPlan` performs TDM deinterleaving and
  DDM Doppler separation across transmit/receive positions. `SpatialSpectrumPlan` unifies
  `"bartlett"`, `"mvdr"` (backed by Cholesky-factored `prepare_mvdr`), `"music"`,
  `"root-music"`, `"esprit-1d"`, and `"esprit-2d"` over `ula_steering_matrix` and
  `ura_steering_matrix`, with Quinlan 4th-order source-count estimation
  (`estimate_source_count_eft`) and sparse detection-masked invocation (`estimate_sparse`).
  Root-MUSIC and both ESPRIT routes require the CPU Schur provider. They do not
  fall back to host computation inside a GPU executable. The GPU benchmark measures
  MVDR and grid MUSIC.
- **Masked DBSCAN**: `MaskedDBSCANPlan` clusters masked detection tables under Euclidean
  or Manhattan metrics with deterministic canonical cluster IDs and explicit overflow
  status (`DBSCANStatus`).

## Differentiable SAR imaging and autofocus

`phydrax.imaging.sar` provides matched forward/adjoint imaging operators and phase-error
correction over an explicit 3D monostatic/bistatic `SARAcquisitionContract`:

- **Backprojection (`SARBackprojectionPlan`)**: Supports both `"direct-fp64"` exact
  phase evaluation (using compensated phasor reduction) and `"block-taylor-two-leg"`,
  which partitions image tiles and computes certified Taylor-expansion phase remainder
  bounds (`SARBackprojectionEvidence`) enforced according to
  `SARBackprojectionPolicy(..., admission_mode="error" | "warn")`. `SARImageAccumulator`
  supports functional streaming coherent accumulation (`add`, `subtract`, `reset`,
  `snapshot`).
- **NUFFT spectral SAR**: `PolarFormatSARPlan` (Polar Format Algorithm) and
  `RangeMigrationSARPlan` (Range Migration / omega-k) accelerate forward and adjoint
  imaging via native nonuniform FFTs.
- **Autofocus and regularized reconstruction**: `PhaseGradientAutofocusPlan` estimates
  and removes aperture phase errors inside a differentiable `lax.scan` loop, while
  `regularized_sar_objective` builds smoothed sparsity/L2 inverse-imaging losses for
  `phydrax.optim`.

```python
import jax.numpy as jnp
from phydrax.imaging.sar import (
    SARAcquisitionContract,
    SARBackprojectionPlan,
    SARBackprojectionPolicy,
)

pulses = jnp.linspace(-5.0, 5.0, 16, dtype=jnp.float64)
tx_pos = jnp.stack([pulses, jnp.full_like(pulses, -100.0), jnp.full_like(pulses, 40.0)], axis=-1)
freqs = jnp.linspace(9.8e9, 10.2e9, 16, dtype=jnp.float64)
xs, ys = jnp.meshgrid(
    jnp.linspace(-2.0, 2.0, 8, dtype=jnp.float64),
    jnp.linspace(-2.0, 2.0, 8, dtype=jnp.float64),
    indexing="ij",
)
pixels = jnp.stack([xs, ys, jnp.zeros_like(xs)], axis=-1)
contract = SARAcquisitionContract(
    tx_positions=tx_pos, frequencies_hz=freqs, pixel_coordinates=pixels
)
plan = SARBackprojectionPlan(
    contract, SARBackprojectionPolicy(route="direct-fp64")
)
```

## Stochastic RF channels, discrete channels, and multi-target tracking

- **Stochastic RF and radar clutter laws (`phydrax.stochastic`)**: `SwerlingRCSLaw`
  (Cases 0–4), `RadarClutterLaw` (`"k-distribution"`, `"weibull"`, `"log-normal"`,
  `"rayleigh"` in amplitude or power domains), `FadingEnvelopeLaw` (`"rayleigh"`,
  `"rician"`, `"nakagami-m"`), `JakesDopplerProcess` (Zheng–Xiao sum-of-sinusoids),
  `KroneckerSpatialCorrelation` (`exponential_correlation_matrix`),
  `TappedDelayLineChannel`, and geometric MIMO `ClusteredDelayLineChannel`.
- **Differentiable discrete memoryless channels (`phydrax.stochastic`)**:
  `BinarySymmetricChannel`, `BinaryZChannel`, `BinaryErasureChannel`, and general
  `DiscreteMemorylessChannel` with Gumbel-Softmax and straight-through estimators for
  end-to-end differentiable coding experiments.
- **Bayesian multi-target tracking (`phydrax.uq`)**:
  - `IMMFilterPlan`: Interacting Multiple Model filter mixing constant-velocity (`"cv"`),
    constant-acceleration (`"ca"`), and constant-turn-rate-velocity (`"ctrv"`) kinematics
    (`KinematicModeSpec`).
  - `JPDATrackerPlan`: Joint Probabilistic Data Association with exact or
    belief-propagation marginal association (`JPDAAssociationMethod`).
  - `GaussianMixturePHDPlan`: Fixed-capacity Random Finite Set GM-PHD intensity tracker
    paired with persistent track labeling via native `HungarianAssignment`
    (`label_tracks_hungarian`).

## Capability boundaries and non-claims

- **Fixed-capacity sparsity**: `CFARPlan`, `RangeDopplerCFARCascadePlan`,
  `MaskedDBSCANPlan`, and `GaussianMixturePHDPlan` enforce static maximum detection,
  cluster, and Gaussian-component capacities so compiled device kernels never synchronize
  with the host. Overflow is reported in explicit status flags rather than silently
  growing dynamic buffers.
- **SAR geometric admission**: `"block-taylor-two-leg"` is valid only when the certified
  phase remainder bound across each tile satisfies `max_phase_error_rad`. Large squint or
  near-field geometries outside that bound fail admission under `admission_mode="error"`
  and should use smaller `tile_shape` or `"direct-fp64"`.
- **Narrowband vs wideband array models**: `ula_steering_matrix`, `ura_steering_matrix`,
  and `SpatialSpectrumPlan` assume narrowband array manifolds at a single carrier
  wavelength; wideband beam-squint regimes require sub-band decomposition or time-delay
  beamforming.
- **Stochastic channel models vs site-specific ray tracing**: Parametric TDL/CDL and
  clutter laws model ensemble statistical fading and clutter; site-specific geometric
  consistency requires `phydrax.electromagnetics.propagation`.

See the [Sensing API](api/sensing.md), [SAR Imaging API](api/imaging/sar.md),
[Signal Processing API](api/signal.md), [Linear Algebra API](api/linalg.md),
[Stochastic API](api/stochastic/index.md), and [UQ Filtering API](api/uq/filtering.md).
