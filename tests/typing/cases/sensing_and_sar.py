# Copyright © 2026 PHYDRA, Inc. All rights reserved.

"""Public typing contracts for Wave 5 sensing (waveforms, RF, DSP) and SAR imaging."""

from __future__ import annotations

from collections.abc import Callable
from typing import assert_type

from jax import Array

from phydrax._physical import SpatialCoordinateContract
from phydrax.electromagnetics.propagation import CoherentChannelPaths
from phydrax.imaging.sar import (
    PhaseGradientAutofocusPlan,
    PhaseGradientAutofocusResult,
    PolarFormatSARPlan,
    RangeMigrationSARPlan,
    regularized_sar_objective,
    SARAcquisitionContract,
    SARBackprojectionEvidence,
    SARBackprojectionPlan,
    SARBackprojectionPolicy,
    SARImageAccumulator,
)
from phydrax.sensing import (
    ADCQuantizerStage,
    AmplifierNonlinearityStage,
    AnalogFilterStage,
    CFARPlan,
    DCOffsetStage,
    EFTSourceCountResult,
    estimate_source_count_eft,
    fmcw_acquisition_from_waveform,
    FMCWAcquisition,
    FMCWTransformPlan,
    FMCWTransformResult,
    FMCWWaveform,
    IQImbalanceStage,
    LFMWaveform,
    MaskedDBSCANPlan,
    MaskedDBSCANResult,
    MTIClutterPlan,
    MTIClutterResult,
    OFDMRadarWaveform,
    OscillatorPhaseNoiseStage,
    phase_code_sequence,
    PhaseCodeWaveform,
    PMCWWaveform,
    prepare_mvdr,
    PreparedMVDR,
    RadarEchoResult,
    RadarEchoSynthesisPlan,
    RadarTimelinePlan,
    RangeDopplerCFARCascadePlan,
    RFFrontEndChainPlan,
    RFFrontEndResult,
    SampledWaveform,
    SignalDescription,
    space_time_steering_vector,
    SparseDetectionTable,
    SpatialSpectrumPlan,
    SpatialSpectrumResult,
    STAPPlan,
    STAPResult,
    STCStage,
    SteppedFMWaveform,
    ThermalNoiseStage,
    ula_steering_matrix,
    ura_steering_matrix,
    VirtualMIMOPlan,
)
from phydrax.signal import OFDMResourceGrid
from phydrax.typing import PRNGKey
from phydrax.units import UnitDefinition


def wave5_sensing_and_sar_contracts(
    arr1d: Array,
    arr2d: Array,
    arr3d: Array,
    mask1d: Array,
    paths: CoherentChannelPaths,
    contract: SpatialCoordinateContract,
    speed_unit: UnitDefinition,
    key: PRNGKey,
) -> None:
    # 1. Waveforms, Timeline, and Coherent Echo Synthesis.
    lfm = LFMWaveform(
        carrier_frequency_hz=10.0e9,
        bandwidth_hz=20.0e6,
        duration_s=10.0e-6,
        direction="up",
    )
    fmcw = FMCWWaveform(
        carrier_frequency_hz=77.0e9,
        bandwidth_hz=150.0e6,
        duration_s=40.0e-6,
        ramp_kind="triangle",
        tx_sequence=(0, 1),
    )
    pc = PhaseCodeWaveform(
        carrier_frequency_hz=10.0e9,
        chip_duration_s=1.0e-6,
        family="barker",
        length=13,
    )
    sfm = SteppedFMWaveform(
        carrier_frequency_hz=24.0e9,
        frequency_step_hz=1.0e6,
        num_steps=32,
        step_duration_s=1.0e-6,
    )
    grid = OFDMResourceGrid(16, 120.0e3, 4, cyclic_prefix_length=4)
    ofdm = OFDMRadarWaveform(grid, arr2d, carrier_frequency_hz=28.0e9)
    pmcw = PMCWWaveform.from_m_sequence(
        5, carrier_frequency_hz=79.0e9, chip_rate_hz=100.0e6
    )
    sampled = SampledWaveform(arr1d, carrier_frequency_hz=5.0e9, sample_rate_hz=1.0e6)

    assert_type(phase_code_sequence("zadoff-chu", 13, root_index=2), Array)
    assert_type(lfm.sample_envelope(arr1d), Array)
    assert_type(fmcw.sample_uniform(4.0e6), Array)
    assert_type(pc.sample_envelope(arr1d), Array)
    assert_type(sfm.step_frequencies_hz, Array)
    assert_type(ofdm.time_domain_frame(), Array)
    assert_type(pmcw.sample_envelope(arr1d), Array)
    assert_type(sampled.sample_envelope(arr1d), Array)

    timeline = RadarTimelinePlan(kind="fixed-prf", num_pulses=16, prf_hz=1.0e4)
    assert_type(timeline.pulse_times(key=key), Array)
    synth = RadarEchoSynthesisPlan(timeline, domain="dechirped", sample_rate_hz=4.0e6)
    echo = synth.synthesize(fmcw, arr1d, arr1d, arr1d)
    assert_type(echo, RadarEchoResult)
    echo_paths = synth.synthesize_from_paths(fmcw, paths)
    assert_type(echo_paths, RadarEchoResult)
    assert_type(echo.to_fmcw_adc(), Array)

    acq = fmcw_acquisition_from_waveform(fmcw, 4.0e6, arr2d, contract, timeline=timeline)
    assert_type(acq, FMCWAcquisition)
    fmcw_plan = FMCWTransformPlan(
        acq,
        64,
        16,
        propagation_speed=3.0e8,
        propagation_speed_unit=speed_unit,
        window_fast="taylor",
        window_slow="dolph-chebyshev",
    )
    assert_type(fmcw_plan.evaluate(arr3d), FMCWTransformResult)

    # 2. RF Front-End Chain.
    desc = SignalDescription(sample_rate_hz=4.0e6)
    rf_chain = RFFrontEndChainPlan(
        (
            STCStage(mode="power-law"),
            ThermalNoiseStage(temperature_k=290.0),
            OscillatorPhaseNoiseStage(model="wiener", linewidth_hz=100.0),
            AnalogFilterStage(
                kind="butterworth", order=4, cutoff_hz=1.0e6, sample_rate_hz=4.0e6
            ),
            AmplifierNonlinearityStage(model="rapp"),
            IQImbalanceStage(gain_i=1.01, gain_q=0.99, phase_error_rad=0.02),
            DCOffsetStage(offset_i=0.01, offset_q=-0.01),
            ADCQuantizerStage(bits=12, full_scale=1.0, straight_through=True),
        )
    )
    rf_res = rf_chain.apply(echo.baseband, desc, key=key)
    assert_type(rf_res, RFFrontEndResult)

    # 3. Device-Sparse CFAR, MTI/STAP, VirtualMIMO, DOA, and Masked DBSCAN.
    cfar_1d = CFARPlan(variant="os", guard_cells=2, training_cells=8, boundary="circular")
    cascade = RangeDopplerCFARCascadePlan(cfar_1d, cfar_1d, max_detections=32)
    det = cascade.detect(arr2d, input_is_power=True)
    assert_type(det, SparseDetectionTable)

    mti = MTIClutterPlan(mode="double-delay", slow_time_axis=1)
    assert_type(mti.apply(arr3d), MTIClutterResult)
    stap = STAPPlan(covariance_mode="rblw", normalization="distortionless")
    assert_type(space_time_steering_vector(0.1, 0.2, 4, 4), Array)
    assert_type(stap.solve(arr1d, covariance=arr2d), STAPResult)

    vmimo = VirtualMIMOPlan(multiplexing="tdm", tx_positions=arr2d, rx_positions=arr2d)
    assert_type(vmimo.deinterleave_tdm(arr3d), Array)
    assert_type(ula_steering_matrix(arr1d, 8), Array)
    assert_type(ura_steering_matrix(arr1d, arr1d, 4, 4), Array)
    assert_type(estimate_source_count_eft(arr1d, 32), EFTSourceCountResult)
    mvdr = prepare_mvdr(arr2d, sample_count=32, shrinkage="rblw")
    assert_type(mvdr, PreparedMVDR)
    doa_plan = SpatialSpectrumPlan(method="music", num_sources=2, max_sources=2)
    assert_type(
        doa_plan.estimate(covariance=arr2d, angles_rad=arr1d), SpatialSpectrumResult
    )
    assert_type(
        doa_plan.estimate_sparse(arr3d, mask1d, angles_rad=arr1d), SpatialSpectrumResult
    )

    dbscan = MaskedDBSCANPlan(eps=0.2, min_points=2, metric="euclidean", max_clusters=8)
    assert_type(dbscan.cluster(arr2d, valid_mask=mask1d), MaskedDBSCANResult)

    # 4. SAR Backprojection, NUFFT-PFA, Range Migration (omega-k), and PGA Autofocus.
    sar_contract = SARAcquisitionContract(
        tx_positions=arr2d,
        frequencies_hz=arr1d,
        pixel_coordinates=arr3d,
    )
    sar_policy = SARBackprojectionPolicy(
        route="block-taylor-two-leg", admission_mode="error"
    )
    bp_plan = SARBackprojectionPlan(sar_contract, sar_policy)
    assert_type(bp_plan.evidence, SARBackprojectionEvidence)
    assert_type(bp_plan.forward(arr2d), Array)
    assert_type(bp_plan.adjoint(arr2d), Array)

    acc = SARImageAccumulator.empty((16, 16))
    assert_type(acc.add(arr2d, 1), SARImageAccumulator)
    assert_type(acc.snapshot(normalize=True), Array)

    pfa = PolarFormatSARPlan(
        tx_positions=arr2d,
        frequencies_hz=arr1d,
        image_shape=(16, 16),
        pixel_spacing_m=(0.25, 0.25),
    )
    assert_type(pfa.forward(arr2d), Array)
    assert_type(pfa.adjoint(arr2d), Array)

    wk = RangeMigrationSARPlan(
        num_pulses=16,
        aperture_spacing_m=0.5,
        reference_range_m=500.0,
        frequencies_hz=arr1d,
        image_shape=(16, 16),
        pixel_spacing_m=(0.25, 0.25),
    )
    assert_type(wk.forward(arr2d), Array)
    assert_type(wk.adjoint(arr2d), Array)

    pga = PhaseGradientAutofocusPlan(max_iterations=8)
    assert_type(pga.focus(arr2d), PhaseGradientAutofocusResult)
    assert_type(
        regularized_sar_objective(bp_plan.forward, arr2d), Callable[[Array], Array]
    )

    # 5. Deliberate static misuse checks.
    # ty: ignore[invalid-argument-type]
    LFMWaveform(
        carrier_frequency_hz=10.0e9,
        bandwidth_hz=1.0e6,
        duration_s=1.0e-6,
        direction="sideways",
    )
    # ty: ignore[invalid-argument-type]
    PhaseCodeWaveform(
        carrier_frequency_hz=10.0e9, chip_duration_s=1.0e-6, family="gold", length=7
    )
    # ty: ignore[invalid-argument-type]
    RadarTimelinePlan(kind="random-walk", num_pulses=4, prf_hz=1.0e3)
    # ty: ignore[invalid-argument-type]
    RadarEchoSynthesisPlan(timeline, domain="time-frequency", sample_rate_hz=1.0e6)
    # ty: ignore[invalid-argument-type]
    FMCWTransformPlan(
        acq,
        32,
        8,
        propagation_speed=3.0e8,
        propagation_speed_unit=speed_unit,
        window_fast="kaiser",
    )
    # ty: ignore[invalid-argument-type]
    SARBackprojectionPolicy(route="magic-route")
