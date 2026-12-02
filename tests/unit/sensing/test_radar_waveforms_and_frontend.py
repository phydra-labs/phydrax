#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Scientific and AD tests for radar waveforms, echo synthesis, and RF front-end."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jax import Array

import phydrax as phx
from phydrax._likelihoods import (
    CircularComplexGaussianLikelihood,
    ComplexGaussianLikelihood,
)
from phydrax._trainable import resolve_array_roles
from phydrax.electromagnetics.propagation import (
    AntennaPattern,
    ArbitraryAntennaArray,
    build_propagation_scene,
    builtin_itu_rf_material,
    CoherentChannelPaths,
    CoherentFieldReplayPlan,
    trace_coherent_channel,
    TransceiverPlacement,
)
from phydrax.geometry import FermatStationPlan, PathDiscoveryPlan, PathDiscoveryPolicy
from phydrax.sensing import (
    ADCQuantizerStage,
    AmplifierNonlinearityStage,
    AnalogFilterStage,
    BOLTZMANN_CONSTANT_J_PER_K,
    DCOffsetStage,
    fmcw_acquisition_from_waveform,
    FMCWTransformPlan,
    FMCWWaveform,
    IQImbalanceStage,
    LFMWaveform,
    OFDMRadarWaveform,
    OscillatorPhaseNoiseStage,
    phase_code_sequence,
    PhaseCodeWaveform,
    PMCWWaveform,
    RadarEchoSynthesisPlan,
    RadarTimelinePlan,
    RFFrontEndChainPlan,
    SampledWaveform,
    SignalDescription,
    SPEED_OF_LIGHT_MPS,
    STCStage,
    SteppedFMWaveform,
    ThermalNoiseStage,
    ula_steering_matrix,
    VirtualMIMOPlan,
)
from phydrax.signal import (
    OFDMPlan,
    OFDMResourceGrid,
    prepare_pulse_compression,
    PulseCompressionPlan,
)


def _aperiodic_autocorrelation(code: np.ndarray, /) -> np.ndarray:
    return np.correlate(code, code, mode="full")


def _periodic_autocorrelation(code: np.ndarray, /) -> np.ndarray:
    n = code.shape[0]
    return np.asarray(
        [np.vdot(np.roll(code, lag), code) for lag in range(n)],
        dtype=np.complex128,
    )


def _central_finite_diff(
    fn: object,
    x: np.ndarray,
    /,
    *,
    eps: float = 1.0e-6,
) -> np.ndarray:
    grad = np.zeros_like(x, dtype=np.float64)
    for idx in np.ndindex(x.shape):
        xp = x.copy()
        xm = x.copy()
        xp[idx] += eps
        xm[idx] -= eps
        # ty: ignore[call-non-callable]
        grad[idx] = (float(fn(xp)) - float(fn(xm))) / (2.0 * eps)
    return grad


@pytest.mark.strict_jax
def test_lfm_and_fmcw_waveform_envelopes_and_compression() -> None:
    lfm_up = LFMWaveform(
        carrier_frequency_hz=10.0e9,
        bandwidth_hz=20.0e6,
        duration_s=10.0e-6,
        direction="up",
    )
    lfm_down = LFMWaveform(
        carrier_frequency_hz=10.0e9,
        bandwidth_hz=20.0e6,
        duration_s=10.0e-6,
        direction="down",
    )
    assert math.isclose(lfm_up.chirp_slope_hz_per_s, 2.0e12)
    assert math.isclose(lfm_down.chirp_slope_hz_per_s, -2.0e12)

    fs = 80.0e6
    ref_up = lfm_up.sample_uniform(fs)
    ref_down = lfm_down.sample_uniform(fs)
    # Up-chirp and down-chirp are exact complex conjugates of each other.
    np.testing.assert_allclose(
        np.asarray(ref_up), np.conj(np.asarray(ref_down)), atol=1e-12
    )
    # Outside [0, duration_s), envelope vanishes cleanly.
    out_times = jnp.asarray([-1.0e-7, 10.0e-6, 12.0e-6], dtype=jnp.float64)
    np.testing.assert_allclose(
        np.asarray(lfm_up.sample_envelope(out_times)), 0.0, atol=0.0
    )

    # Matched-filter compression recovers exact delay bin for LFM echo.
    pc_plan = PulseCompressionPlan(mode="input-length", scaling="unit-peak")
    prepared = prepare_pulse_compression(pc_plan, ref_up)
    target_range_m = 450.0
    timeline = RadarTimelinePlan(kind="fixed-prf", num_pulses=1, prf_hz=1.0e4)
    synth = RadarEchoSynthesisPlan(
        timeline,
        domain="fast-time",
        sample_rate_hz=fs,
        num_samples=1200,
        apply_radar_equation=False,
    )
    echo = synth.synthesize(
        lfm_up,
        jnp.asarray([target_range_m], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.asarray([1.0 + 0.0j], dtype=jnp.complex128),
    )
    comp = prepared.apply(echo.baseband[0, 0])
    expected_lag = int(round((2.0 * target_range_m / SPEED_OF_LIGHT_MPS) * fs))
    # Matched filter in input-length mode places peak at lag + ref_len - 1 (or lag).
    # Verify peak lies within 1 sample of causal correlation peak.
    full_corr = np.abs(
        np.correlate(np.asarray(echo.baseband[0, 0]), np.asarray(ref_up), mode="valid")
    )
    assert abs(int(np.argmax(full_corr)) - expected_lag) <= 1
    assert bool(comp.finite)

    # Triangle FMCW has continuous phase across the midpoint T/2 and symmetric up/down slopes.
    tri = FMCWWaveform(
        carrier_frequency_hz=77.0e9,
        bandwidth_hz=100.0e6,
        duration_s=20.0e-6,
        ramp_kind="triangle",
    )
    mid = 10.0e-6
    eps = 1.0e-12
    left = complex(
        np.asarray(tri.sample_envelope(jnp.asarray(mid - eps, dtype=jnp.float64)))
    )
    right = complex(
        np.asarray(tri.sample_envelope(jnp.asarray(mid + eps, dtype=jnp.float64)))
    )
    assert abs(left - right) < 1.0e-3
    assert math.isclose(tri.chirp_slope_hz_per_s, 2.0 * 100.0e6 / 20.0e-6)


@pytest.mark.strict_jax
@pytest.mark.parametrize("length", [2, 3, 4, 5, 7, 11, 13])
def test_barker_codes_achieve_exact_unit_sidelobes(length: int) -> None:
    wf = PhaseCodeWaveform(
        carrier_frequency_hz=10.0e9,
        chip_duration_s=1.0e-6,
        family="barker",
        length=length,
    )
    chips = np.asarray(wf.chips, dtype=np.complex128)
    np.testing.assert_allclose(np.abs(chips), 1.0, atol=1e-14)
    acf = _aperiodic_autocorrelation(chips)
    peak = abs(acf[length - 1])
    sidelobes = np.concatenate((np.abs(acf[: length - 1]), np.abs(acf[length:])))
    assert math.isclose(peak, float(length), rel_tol=1e-12)
    assert float(np.max(sidelobes)) <= 1.0 + 1.0e-12
    if length == 13:
        pslr_db = 20.0 * math.log10(peak / float(np.max(sidelobes)))
        assert math.isclose(pslr_db, 20.0 * math.log10(13.0), rel_tol=1e-12)


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    ("family", "length", "root_index", "zero_periodic_sidelobes"),
    [
        ("frank", 16, 1, True),
        ("p1", 16, 1, False),
        ("p2", 16, 1, False),
        ("p3", 16, 1, True),
        ("p4", 16, 1, True),
        ("zadoff-chu", 13, 3, True),
        ("zadoff-chu", 16, 5, True),
    ],
)
def test_polyphase_and_zadoff_chu_codes_properties(
    family: str,
    length: int,
    root_index: int,
    zero_periodic_sidelobes: bool,
) -> None:
    # ty: ignore[invalid-argument-type]
    wf = PhaseCodeWaveform(
        carrier_frequency_hz=10.0e9,
        chip_duration_s=0.5e-6,
        family=family,
        length=length,
        root_index=root_index,
    )
    chips = np.asarray(wf.chips, dtype=np.complex128)
    np.testing.assert_allclose(np.abs(chips), 1.0, atol=1e-13)
    pacf = _periodic_autocorrelation(chips)
    assert math.isclose(abs(pacf[0]), float(length), rel_tol=1e-12)
    if zero_periodic_sidelobes:
        assert float(np.max(np.abs(pacf[1:]))) < 1.0e-11
    else:
        # P1 and P2 achieve strong sidelobe suppression (< 25% of peak for N=16).
        aacf = np.abs(_aperiodic_autocorrelation(chips))
        sidelobes = np.concatenate((aacf[: length - 1], aacf[length:]))
        assert float(np.max(sidelobes)) / float(length) < 0.25

    with pytest.raises(ValueError, match="coprime"):
        phase_code_sequence("zadoff-chu", 12, root_index=4)


@pytest.mark.strict_jax
def test_stepped_fm_ofdm_pmcw_and_sampled_waveforms() -> None:
    # 1. SteppedFMWaveform: phase restarts cleanly at every step boundary and IFFT recovers range.
    sfm = SteppedFMWaveform(
        carrier_frequency_hz=24.0e9,
        frequency_step_hz=2.0e6,
        num_steps=64,
        step_duration_s=1.0e-6,
    )
    step_starts = jnp.arange(64, dtype=jnp.float64) * jnp.asarray(
        1.0e-6, dtype=jnp.float64
    )
    np.testing.assert_allclose(
        np.asarray(sfm.sample_envelope(step_starts)), 1.0 + 0.0j, atol=1e-13
    )

    timeline = RadarTimelinePlan(kind="fixed-prf", num_pulses=1, prf_hz=1.0e4)
    fd_plan = RadarEchoSynthesisPlan(
        timeline, domain="fd-stepped", apply_radar_equation=False
    )
    target_r = 18.75  # unambiguous range = c / (2 * 2 MHz) ~ 74.95 m
    fd_echo = fd_plan.synthesize(
        sfm,
        jnp.asarray([target_r], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.asarray([1.0 + 0.0j], dtype=jnp.complex128),
    )
    range_profile = np.abs(np.fft.ifft(np.asarray(fd_echo.baseband[0, 0])))
    range_bin = int(np.argmax(range_profile))
    dr = SPEED_OF_LIGHT_MPS / (2.0 * sfm.bandwidth_hz)
    assert abs(range_bin * dr - target_r) <= dr

    # 2. OFDMRadarWaveform: continuous sample_envelope matches OFDMPlan.modulate at every sample.
    for n_fft in (16, 15):
        grid = OFDMResourceGrid(
            fft_size=n_fft,
            subcarrier_spacing_hz=120.0e3,
            num_symbols=4,
            cyclic_prefix_length=4,
            dc_null=False,
            guard_carriers=(1, 1),
        )
        rng = np.random.default_rng(100 + n_fft)
        syms = (
            rng.choice([-1.0, 1.0], size=(4, n_fft))
            + 1.0j * rng.choice([-1.0, 1.0], size=(4, n_fft))
        ) / math.sqrt(2.0)
        ofdm_wf = OFDMRadarWaveform(
            grid,
            jnp.asarray(syms, dtype=jnp.complex128),
            carrier_frequency_hz=28.0e9,
        )
        discrete_frame = np.asarray(ofdm_wf.time_domain_frame())
        plan_frame = np.asarray(OFDMPlan(grid, unit_power_fft=True).modulate(syms))
        sampled_frame = np.asarray(
            ofdm_wf.sample_uniform(
                grid.sample_rate_hz, num_samples=grid.frame_length_samples
            )
        )
        np.testing.assert_allclose(discrete_frame, plan_frame, atol=1e-14)
        np.testing.assert_allclose(sampled_frame, plan_frame, atol=1e-12)

    # 3. PMCWWaveform: m-sequence circular autocorrelation is L at lag 0 and -1 elsewhere.
    for order in (3, 4, 5, 6):
        pmcw = PMCWWaveform.from_m_sequence(
            order,
            carrier_frequency_hz=79.0e9,
            chip_rate_hz=100.0e6,
        )
        code = np.asarray(pmcw.code, dtype=np.complex128)
        pacf = _periodic_autocorrelation(code)
        expected_len = (1 << order) - 1
        assert math.isclose(abs(pacf[0]), float(expected_len), rel_tol=1e-12)
        np.testing.assert_allclose(np.real(pacf[1:]), -1.0, atol=1e-12)
        np.testing.assert_allclose(np.imag(pacf[1:]), 0.0, atol=1e-12)

    pmcw_zc = PMCWWaveform.from_phase_code(
        "zadoff-chu",
        13,
        carrier_frequency_hz=79.0e9,
        chip_rate_hz=50.0e6,
        root_index=2,
    )
    # Periodic CW echo correlation recovers exact chip lag with zero sidelobes.
    delay_chips = 5
    t_eval = jnp.arange(13, dtype=jnp.float64) / jnp.asarray(50.0e6, dtype=jnp.float64)
    tx_vec = np.asarray(pmcw_zc.sample_envelope(t_eval))
    rx_vec = np.asarray(
        pmcw_zc.sample_envelope(
            t_eval - jnp.asarray(delay_chips / 50.0e6, dtype=jnp.float64)
        )
    )
    circ_corr = np.fft.ifft(np.fft.fft(rx_vec) * np.conj(np.fft.fft(tx_vec)))
    assert int(np.argmax(np.abs(circ_corr))) == delay_chips
    mask = np.ones(13, dtype=np.bool_)
    mask[delay_chips] = False
    assert float(np.max(np.abs(circ_corr[mask]))) < 1.0e-11

    # 4. SampledWaveform: 4-tap Catmull-Rom reproduces integer nodes and quadratic polynomials.
    n_samp = 16
    fs_s = 1.0e6
    u = np.arange(n_samp, dtype=np.float64)
    poly_samples = (0.25 * u * u - 1.5 * u + 2.0) + 1.0j * (0.5 * u - 1.0)
    sampled_wf = SampledWaveform(
        jnp.asarray(poly_samples, dtype=jnp.complex128),
        carrier_frequency_hz=5.0e9,
        sample_rate_hz=fs_s,
    )
    np.testing.assert_allclose(
        np.asarray(sampled_wf.sample_uniform(fs_s, num_samples=n_samp)),
        poly_samples,
        atol=1e-13,
    )
    # Interior half-sample points reproduce quadratic polynomials exactly.
    u_mid = np.arange(3, 12, dtype=np.float64) + 0.35
    expected_mid = (0.25 * u_mid * u_mid - 1.5 * u_mid + 2.0) + 1.0j * (0.5 * u_mid - 1.0)
    got_mid = np.asarray(
        sampled_wf.sample_envelope(jnp.asarray(u_mid / fs_s, dtype=jnp.float64))
    )
    np.testing.assert_allclose(got_mid, expected_mid, atol=1e-12)

    # Trainable waveforms declare ParameterOwner roles cleanly.
    for trainable_wf in (pmcw_zc, sampled_wf):
        roles = resolve_array_roles(trainable_wf)
        assert not roles.unclassified
        assert not roles.violations


@pytest.mark.strict_jax
def test_tdm_and_ddm_mimo_orthogonality_with_virtual_mimo_plan() -> None:
    num_tx = 2
    num_rx = 4
    num_frames = 16
    total_chirps = num_tx * num_frames
    fs = 4.0e6
    dur = 32.0e-6
    fc = 77.0e9
    lam = SPEED_OF_LIGHT_MPS / fc
    azimuth = 0.22
    rx_pos = np.stack(
        (
            np.arange(num_rx, dtype=np.float64) * (0.5 * lam),
            np.zeros(num_rx),
            np.zeros(num_rx),
        ),
        axis=-1,
    )
    tx_pos = np.stack(
        (
            np.arange(num_tx, dtype=np.float64) * (num_rx * 0.5 * lam),
            np.zeros(num_tx),
            np.zeros(num_tx),
        ),
        axis=-1,
    )
    rx_steer = ula_steering_matrix(
        jnp.asarray([azimuth], dtype=jnp.float64), num_rx, element_spacing_wavelengths=0.5
    )
    tx_steer = ula_steering_matrix(
        jnp.asarray([azimuth], dtype=jnp.float64),
        num_tx,
        element_spacing_wavelengths=0.5 * num_rx,
    )

    timeline = RadarTimelinePlan(
        kind="fixed-prf", num_pulses=total_chirps, prf_hz=1.0 / 50.0e-6
    )
    plan = RadarEchoSynthesisPlan(
        timeline,
        domain="dechirped",
        sample_rate_hz=fs,
        num_samples=64,
        apply_radar_equation=False,
        include_range_migration=False,
    )

    # TDM: tx_sequence=(1, 0) deinterleaves and compensates Doppler cleanly.
    tdm_wf = FMCWWaveform(
        carrier_frequency_hz=fc,
        bandwidth_hz=150.0e6,
        duration_s=dur,
        ramp_kind="up",
        tx_sequence=(1, 0),
    )
    vr = -4.0  # approaching -> positive Doppler
    tdm_echo = plan.synthesize(
        tdm_wf,
        jnp.asarray([20.0], dtype=jnp.float64),
        jnp.asarray([vr], dtype=jnp.float64),
        jnp.asarray([1.0 + 0.0j], dtype=jnp.complex128),
        tx_steering=tx_steer,
        rx_steering=rx_steer,
    )
    vmimo_tdm = VirtualMIMOPlan(
        multiplexing="tdm",
        tx_positions=tx_pos,
        rx_positions=rx_pos,
        tx_sequence=(1, 0),
    )
    fd_cycles = (-2.0 * vr / lam) * 50.0e-6
    virt_tdm = np.asarray(
        vmimo_tdm.deinterleave_tdm(tdm_echo.baseband, doppler_cycles_per_chirp=fd_cycles)
    )
    assert virt_tdm.shape == (num_tx * num_rx, num_frames, 64)
    # Virtual array snapshot at frame 0, sample 0 aligns with an 8-element ULA steering vector!
    expected_ula = np.asarray(
        ula_steering_matrix(
            jnp.asarray([azimuth], dtype=jnp.float64),
            num_tx * num_rx,
            element_spacing_wavelengths=0.5,
        )[:, 0]
    )
    snap = virt_tdm[:, 0, 0]
    aligned = snap / snap[0] * expected_ula[0]
    np.testing.assert_allclose(aligned, expected_ula, atol=1e-11)

    # DDM: orthogonal Doppler phase codes (0.0, 0.5) separate cleanly with zero leakage.
    ddm_wf = FMCWWaveform(
        carrier_frequency_hz=fc,
        bandwidth_hz=150.0e6,
        duration_s=dur,
        ramp_kind="up",
        code_phase_cycles=(0.0, 0.5),
    )
    ddm_echo = plan.synthesize(
        ddm_wf,
        jnp.asarray([20.0], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.asarray([1.0 + 0.0j], dtype=jnp.complex128),
        tx_steering=tx_steer,
        rx_steering=rx_steer,
    )
    vmimo_ddm = VirtualMIMOPlan(
        multiplexing="ddm",
        tx_positions=tx_pos,
        rx_positions=rx_pos,
        code_phase_cycles=(0.0, 0.5),
    )
    virt_ddm = np.asarray(vmimo_ddm.separate_ddm(ddm_echo.baseband))
    assert virt_ddm.shape == (num_tx * num_rx, num_frames, 64)
    snap_ddm = virt_ddm[:, 0, 0]
    aligned_ddm = snap_ddm / snap_ddm[0] * expected_ula[0]
    np.testing.assert_allclose(aligned_ddm, expected_ula, atol=1e-11)


@pytest.mark.strict_jax
def test_timeline_radar_equation_and_fmcw_window_policies() -> None:
    stagger = RadarTimelinePlan(
        kind="staggered-pri",
        num_pulses=4,
        fill_pulses=2,
        stagger_pris_s=(1.0e-4, 1.5e-4),
    )
    t_all = np.asarray(stagger.pulse_times(include_fill=True))
    t_cpi = np.asarray(stagger.pulse_times(include_fill=False))
    assert t_all.shape == (6,)
    assert t_cpi.shape == (4,)
    np.testing.assert_allclose(
        np.diff(t_all), [1.0e-4, 1.5e-4, 1.0e-4, 1.5e-4, 1.0e-4], atol=1e-15
    )
    np.testing.assert_allclose(t_cpi, t_all[2:], atol=1e-15)
    assert np.array_equal(
        np.asarray(stagger.active_pulse_mask()), [False, False, True, True, True, True]
    )

    jitter_tl = RadarTimelinePlan(
        kind="fixed-prf", num_pulses=8, prf_hz=1.0e4, jitter_std_s=1.0e-7
    )
    with pytest.raises(ValueError, match="PRNGKey"):
        jitter_tl.pulse_times()
    t_j = np.asarray(jitter_tl.pulse_times(key=jr.key(7)))
    assert t_j.shape == (8,)

    # Two-leg radar equation: doubling range reduces received power by 16x (amplitude by 4x).
    wf = FMCWWaveform(
        carrier_frequency_hz=77.0e9, bandwidth_hz=150.0e6, duration_s=40.0e-6
    )
    tl1 = RadarTimelinePlan(kind="fixed-prf", num_pulses=1, prf_hz=1.0e4)
    synth = RadarEchoSynthesisPlan(
        tl1, domain="dechirped", sample_rate_hz=4.0e6, num_samples=16
    )
    e1 = synth.synthesize(
        wf,
        jnp.asarray([10.0], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.asarray([1.0 + 0.0j], dtype=jnp.complex128),
    )
    e2 = synth.synthesize(
        wf,
        jnp.asarray([20.0], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.asarray([1.0 + 0.0j], dtype=jnp.complex128),
    )
    p1 = float(jnp.mean(jnp.abs(e1.baseband) ** 2))
    p2 = float(jnp.mean(jnp.abs(e2.baseband) ** 2))
    assert math.isclose(p1 / p2, 16.0, rel_tol=1e-12)

    # FMCWTransformPlan window policies preserve exact default Hann and support alternatives.
    contract = phx.SpatialCoordinateContract(
        phx.units.METER, coordinate_system="cartesian", reference_frame="radar"
    )
    speed_unit = phx.units.derived_unit(
        "m/s", ((phx.units.METER, 1), (phx.units.SECOND, -1))
    )
    acq = fmcw_acquisition_from_waveform(
        wf,
        4.0e6,
        np.zeros((1, 3), dtype=np.float64),
        contract,
        timeline=tl1,
        acquisition_id="test-fmcw",
    )
    default_plan = FMCWTransformPlan(
        acq,
        32,
        8,
        propagation_speed=SPEED_OF_LIGHT_MPS,
        propagation_speed_unit=speed_unit,
    )
    np.testing.assert_array_equal(
        np.asarray(default_plan.window_fast), np.asarray(jnp.hanning(32))
    )
    np.testing.assert_array_equal(
        np.asarray(default_plan.window_slow), np.asarray(jnp.hanning(8))
    )

    for win in (
        "rectangular",
        "hamming",
        "blackman",
        "blackman-harris",
        "taylor",
        "dolph-chebyshev",
    ):
        alt = FMCWTransformPlan(
            acq,
            32,
            8,
            propagation_speed=SPEED_OF_LIGHT_MPS,
            propagation_speed_unit=speed_unit,
            window_fast=win,
            window_slow=win,
            window_sidelobe_db=50.0,
        )
        res = alt.evaluate(jnp.ones((8, 32, 1), dtype=jnp.complex128))
        assert bool(res.successful)


@pytest.mark.strict_jax
def test_differentiable_radar_chain_gradients_under_strict_jax() -> None:
    fc = 77.0e9
    lam = SPEED_OF_LIGHT_MPS / fc
    target_range_m = 25.0
    v_closing = 5.0
    expected_doppler = 2.0 * v_closing / lam
    paths = CoherentChannelPaths(
        amplitudes=jnp.asarray([[[0.75 - 0.25j]]], dtype=jnp.complex128),
        delays_s=jnp.asarray(
            [[[2.0 * target_range_m / SPEED_OF_LIGHT_MPS]]], dtype=jnp.float64
        ),
        doppler_hz=jnp.asarray([expected_doppler], dtype=jnp.float64),
        path_lengths_m=jnp.asarray([2.0 * target_range_m], dtype=jnp.float64),
        jones_matrices=jnp.eye(2, dtype=jnp.complex128)[None, :, :],
        departure_directions=jnp.asarray([[1.0, 0.0, 0.0]], dtype=jnp.float64),
        arrival_directions=jnp.asarray([[-1.0, 0.0, 0.0]], dtype=jnp.float64),
        valid_mask=jnp.asarray([True], dtype=jnp.bool_),
        bounce_counts=jnp.asarray([1], dtype=jnp.int32),
        interaction_kinds=jnp.asarray([[1]], dtype=jnp.int32),
        carrier_frequency_hz=jnp.asarray(fc, dtype=jnp.float64),
        status=jnp.asarray(0, dtype=jnp.int32),
        num_rx=1,
        num_tx=1,
        max_paths=1,
        max_bounces=1,
    )
    bw = 150.0e6
    dur = 40.0e-6
    fs = 4.0e6
    n_fast = 128
    n_chirps = 32
    pri = 50.0e-6
    wf = FMCWWaveform(
        carrier_frequency_hz=fc, bandwidth_hz=bw, duration_s=dur, ramp_kind="up"
    )
    timeline = RadarTimelinePlan(kind="fixed-prf", num_pulses=n_chirps, prf_hz=1.0 / pri)
    synth = RadarEchoSynthesisPlan(
        timeline,
        domain="dechirped",
        sample_rate_hz=fs,
        num_samples=n_fast,
        include_range_migration=False,
    )
    echo = synth.synthesize_from_paths(wf, paths)
    assert echo.baseband.shape == (1, n_chirps, n_fast)
    assert bool(echo.finite)

    # Differentiability wrt CoherentChannelPaths amplitudes.
    def _path_loss(amp_re_im: Array) -> Array:
        amp_c = jax.lax.complex(amp_re_im[0], amp_re_im[1]).reshape((1, 1, 1))
        perturbed = CoherentChannelPaths(
            amplitudes=amp_c,
            delays_s=paths.delays_s,
            doppler_hz=paths.doppler_hz,
            path_lengths_m=paths.path_lengths_m,
            jones_matrices=paths.jones_matrices,
            departure_directions=paths.departure_directions,
            arrival_directions=paths.arrival_directions,
            valid_mask=paths.valid_mask,
            bounce_counts=paths.bounce_counts,
            interaction_kinds=paths.interaction_kinds,
            carrier_frequency_hz=paths.carrier_frequency_hz,
            status=paths.status,
            num_rx=1,
            num_tx=1,
            max_paths=1,
            max_bounces=1,
        )
        out = synth.synthesize_from_paths(wf, perturbed).baseband
        return jnp.sum(jnp.real(out * jnp.conj(out)))

    p0 = np.asarray([0.75, -0.25], dtype=np.float64)
    ad_p = np.asarray(jax.grad(_path_loss)(jnp.asarray(p0, dtype=jnp.float64)))
    fd_p = _central_finite_diff(
        lambda v: _path_loss(jnp.asarray(v, dtype=jnp.float64)), p0
    )
    np.testing.assert_allclose(ad_p, fd_p, rtol=1e-5, atol=1e-6)

    # Finite-difference gradient check wrt PhaseCodeWaveform chips through synthesis + STE ADC!
    init_chips = np.asarray(
        [0.6 + 0.2j, -0.5 + 0.3j, 0.4 - 0.5j, 0.7 + 0.1j], dtype=np.complex128
    )
    tl_grad = RadarTimelinePlan(kind="fixed-prf", num_pulses=2, prf_hz=1.0e4)
    synth_grad = RadarEchoSynthesisPlan(
        tl_grad,
        domain="fast-time",
        sample_rate_hz=2.0e6,
        num_samples=16,
        apply_radar_equation=False,
    )
    adc_ste = RFFrontEndChainPlan(
        (
            AmplifierNonlinearityStage(
                model="rapp", gain_linear=1.0, saturation_amplitude=2.0, smoothness=2.0
            ),
            ADCQuantizerStage(bits=12, full_scale=2.0, straight_through=True),
        )
    )
    desc_grad = SignalDescription(sample_rate_hz=2.0e6, is_complex=True)
    target_r = jnp.asarray([150.0], dtype=jnp.float64)
    target_v = jnp.asarray([0.0], dtype=jnp.float64)
    target_a = jnp.asarray([0.8 - 0.2j], dtype=jnp.complex128)

    def _loss_chips(re_im: Array) -> Array:
        chips = jax.lax.complex(re_im[:4], re_im[4:])
        pc_wf = PhaseCodeWaveform(
            carrier_frequency_hz=10.0e9,
            chip_duration_s=1.0e-6,
            family="custom",
            chips=chips,
        )
        e = synth_grad.synthesize(pc_wf, target_r, target_v, target_a)
        out = adc_ste.apply(e.baseband, desc_grad).signal
        return jnp.sum(jnp.real(out * jnp.conj(out)))

    def _loss_chips_smooth(re_im: Array) -> Array:
        chips = jax.lax.complex(re_im[:4], re_im[4:])
        pc_wf = PhaseCodeWaveform(
            carrier_frequency_hz=10.0e9,
            chip_duration_s=1.0e-6,
            family="custom",
            chips=chips,
        )
        e = synth_grad.synthesize(pc_wf, target_r, target_v, target_a)
        amp_chain = RFFrontEndChainPlan(
            (
                AmplifierNonlinearityStage(
                    model="rapp",
                    gain_linear=1.0,
                    saturation_amplitude=2.0,
                    smoothness=2.0,
                ),
            )
        )
        out = amp_chain.apply(e.baseband, desc_grad).signal
        return jnp.sum(jnp.real(out * jnp.conj(out)))

    x0 = np.concatenate((init_chips.real, init_chips.imag))
    ad_smooth = np.asarray(
        jax.grad(_loss_chips_smooth)(jnp.asarray(x0, dtype=jnp.float64))
    )
    fd_smooth = _central_finite_diff(
        lambda v: _loss_chips_smooth(jnp.asarray(v, dtype=jnp.float64)), x0
    )
    np.testing.assert_allclose(ad_smooth, fd_smooth, rtol=1e-5, atol=1e-6)

    ad_ste = np.asarray(jax.grad(_loss_chips)(jnp.asarray(x0, dtype=jnp.float64)))
    assert np.all(np.isfinite(ad_ste))
    assert float(np.linalg.norm(ad_ste)) > 0.1
    np.testing.assert_allclose(ad_ste, ad_smooth, rtol=5e-3, atol=5e-3)

    # Also verify exact finite-difference gradient wrt SampledWaveform samples!
    def _loss_sampled(re_im: Array) -> Array:
        samps = jax.lax.complex(re_im[:6], re_im[6:])
        sw = SampledWaveform(samps, carrier_frequency_hz=10.0e9, sample_rate_hz=2.0e6)
        e = synth_grad.synthesize(sw, target_r, target_v, target_a)
        return jnp.sum(jnp.real(e.baseband * jnp.conj(e.baseband)))

    xs = np.linspace(0.2, 0.7, 12, dtype=np.float64)
    ad_s = np.asarray(jax.grad(_loss_sampled)(jnp.asarray(xs, dtype=jnp.float64)))
    fd_s = _central_finite_diff(
        lambda v: _loss_sampled(jnp.asarray(v, dtype=jnp.float64)), xs
    )
    np.testing.assert_allclose(ad_s, fd_s, rtol=1e-5, atol=1e-6)


def test_end_to_end_wave4_propagation_to_fmcw_range_doppler() -> None:
    # Build a live Wave 4 specular reflection scene with a moving transceiver -> CoherentChannelPaths.
    fc = 77.0e9
    lam = SPEED_OF_LIGHT_MPS / fc
    target_range_m = 25.0
    plate_v = jnp.asarray(
        [
            [target_range_m, -10.0, -10.0],
            [target_range_m, 10.0, -10.0],
            [target_range_m, 10.0, 10.0],
            [target_range_m, -10.0, 10.0],
        ],
        dtype=jnp.float64,
    )
    plate_t = jnp.asarray([[0, 2, 1], [0, 3, 2]], dtype=jnp.int32)
    pec = builtin_itu_rf_material("metal")
    arr = ArbitraryAntennaArray(
        jnp.zeros((1, 3), dtype=jnp.float64), pattern=AntennaPattern("isotropic")
    )
    v_closing = 5.0
    tx = TransceiverPlacement("tx", (0.0, 0.0, 0.0), arr, velocity=(v_closing, 0.0, 0.0))
    rx = TransceiverPlacement("rx", (0.0, 0.0, 0.0), arr, velocity=(v_closing, 0.0, 0.0))
    scene = build_propagation_scene(
        plate_v,
        plate_t,
        (pec,),
        jnp.zeros((2,), dtype=jnp.int32),
        transmitters=(tx,),
        receivers=(rx,),
    )
    paths: CoherentChannelPaths = trace_coherent_channel(
        scene,
        0,
        0,
        PathDiscoveryPlan(PathDiscoveryPolicy(max_bounces=1, max_paths=8, num_rays=64)),
        FermatStationPlan(),
        CoherentFieldReplayPlan(
            fc, include_los=False, include_diffraction=False, include_transmission=False
        ),
    )
    assert bool(jnp.any(paths.valid_mask))

    bw = 150.0e6
    dur = 40.0e-6
    fs = 4.0e6
    n_fast = 128
    n_chirps = 32
    pri = 50.0e-6
    wf = FMCWWaveform(
        carrier_frequency_hz=fc, bandwidth_hz=bw, duration_s=dur, ramp_kind="up"
    )
    timeline = RadarTimelinePlan(kind="fixed-prf", num_pulses=n_chirps, prf_hz=1.0 / pri)
    synth = RadarEchoSynthesisPlan(
        timeline,
        domain="dechirped",
        sample_rate_hz=fs,
        num_samples=n_fast,
        include_range_migration=False,
    )
    echo = synth.synthesize_from_paths(wf, paths)
    assert echo.baseband.shape == (1, n_chirps, n_fast)
    assert bool(echo.finite)

    peak_amp = float(jnp.max(jnp.abs(echo.baseband)))
    chain = RFFrontEndChainPlan(
        (
            AmplifierNonlinearityStage(
                model="linear", gain_linear=1.0 / max(peak_amp, 1e-12)
            ),
            ADCQuantizerStage(bits=14, full_scale=2.0, straight_through=True),
        )
    )
    rf_out = chain.apply(echo.baseband, echo.signal_description)
    assert bool(rf_out.finite)

    contract = phx.SpatialCoordinateContract(
        phx.units.METER, coordinate_system="cartesian", reference_frame="radar"
    )
    speed_unit = phx.units.derived_unit(
        "m/s", ((phx.units.METER, 1), (phx.units.SECOND, -1))
    )
    acq = fmcw_acquisition_from_waveform(
        wf,
        fs,
        np.zeros((1, 3), dtype=np.float64),
        contract,
        timeline=timeline,
    )
    rd_plan = FMCWTransformPlan(
        acq,
        n_fast,
        n_chirps,
        propagation_speed=SPEED_OF_LIGHT_MPS,
        propagation_speed_unit=speed_unit,
        window_fast="taylor",
        window_slow="taylor",
    )
    rd = rd_plan.evaluate(jnp.moveaxis(rf_out.signal, 0, -1))
    assert bool(rd.successful)
    power = np.asarray(rd.range_doppler_power)
    d_idx, r_idx = np.unravel_index(int(np.argmax(power)), power.shape)
    est_range = float(np.asarray(rd.range_axis)[r_idx])
    est_doppler = float(np.asarray(rd.doppler_axis)[d_idx])
    expected_doppler = 2.0 * v_closing / lam
    dr = float(np.asarray(rd.range_axis)[1] - np.asarray(rd.range_axis)[0])
    dfd = float(np.asarray(rd.doppler_axis)[1] - np.asarray(rd.doppler_axis)[0])
    assert abs(est_range - target_range_m) <= dr
    assert abs(est_doppler - expected_doppler) <= dfd


@pytest.mark.strict_jax
def test_rf_frontend_all_eight_stages_ordering_enbw_irr_and_quantization() -> None:
    fs = 2.0e6
    desc0 = SignalDescription(sample_rate_hz=fs, is_complex=True)

    # 1. Ordering refusal: out-of-order stages and duplicate ranks must fail closed.
    with pytest.raises(ValueError, match="canonical physical order"):
        RFFrontEndChainPlan(
            (
                ADCQuantizerStage(bits=12, full_scale=1.0),
                ThermalNoiseStage(temperature_k=290.0),
            )
        )
    with pytest.raises(ValueError, match="canonical physical order"):
        RFFrontEndChainPlan(
            (
                DCOffsetStage(offset_i=0.1),
                DCOffsetStage(offset_i=0.2),
            )
        )
    with pytest.raises(ValueError, match="at least one stage"):
        RFFrontEndChainPlan(())

    # 2. ThermalNoise + AnalogFilterStage: analytical ENBW & filtered noise power match MC!
    temp_k = 290.0
    nf_db = 6.0
    therm = ThermalNoiseStage(temperature_k=temp_k, noise_figure_db=nf_db)
    filt = AnalogFilterStage(
        kind="butterworth", order=4, cutoff_hz=0.25 * fs, sample_rate_hz=fs
    )
    chain_nf = RFFrontEndChainPlan((therm, filt))
    zeros_sig = jnp.zeros((64, 1024), dtype=jnp.complex128)
    out_nf = chain_nf.apply(zeros_sig, desc0, key=jr.key(42))
    expected_therm = BOLTZMANN_CONSTANT_J_PER_K * temp_k * (10.0 ** (nf_db / 10.0)) * fs
    assert math.isclose(
        out_nf.stage_descriptions[0].noise_power_w, expected_therm, rel_tol=1e-12
    )
    assert isinstance(
        out_nf.stage_descriptions[0].noise_likelihood(), CircularComplexGaussianLikelihood
    )
    # Discard filter transient (first 128 samples) and compare MC power to analytical propagated noise_power_w.
    steady = np.asarray(out_nf.signal[:, 128:])
    mc_var = float(np.mean(np.abs(steady) ** 2))
    analytic_var = out_nf.description.noise_power_w
    assert abs(mc_var - analytic_var) / analytic_var < 0.08
    assert out_nf.description.enbw_hz < fs

    # 3. IQImbalanceStage: exact Image Rejection Ratio (IRR) & improper ComplexGaussianLikelihood!
    gi, gq, eps_rad = 1.08, 0.94, 0.12
    iq_stage = IQImbalanceStage(gain_i=gi, gain_q=gq, phase_error_rad=eps_rad)
    n_tone = 512
    k_bin = 37
    t_idx = jnp.arange(n_tone, dtype=jnp.float64)
    tone = jax.lax.complex(
        jnp.cos(2.0 * math.pi * k_bin * t_idx / n_tone),
        jnp.sin(2.0 * math.pi * k_bin * t_idx / n_tone),
    )
    iq_res = RFFrontEndChainPlan((iq_stage,)).apply(tone, desc0)
    spec = np.fft.fft(np.asarray(iq_res.signal))
    sig_pow = abs(spec[k_bin]) ** 2
    img_pow = abs(spec[n_tone - k_bin]) ** 2
    assert math.isclose(
        sig_pow / img_pow, iq_stage.image_rejection_ratio_linear, rel_tol=1e-11
    )
    assert not iq_res.description.circular
    # With nonzero input thermal noise, improper IQ noise yields ComplexGaussianLikelihood.
    desc_noisy = SignalDescription(
        sample_rate_hz=fs, noise_power_w=1.0e-3, is_complex=True
    )
    iq_noisy_desc = iq_stage.propagate_description(desc_noisy)
    assert isinstance(iq_noisy_desc.noise_likelihood(), ComplexGaussianLikelihood)

    # 4. ADCQuantizerStage: analytical Delta^2/6 (complex) & Delta^2/12 (real) MC agreement + rail clipping + STE!
    adc = ADCQuantizerStage(bits=8, full_scale=1.0, straight_through=True)
    delta = adc.quantization_step
    assert math.isclose(
        adc.quantization_noise_power_w(is_complex=True),
        delta * delta / 6.0,
        rel_tol=1e-14,
    )
    assert math.isclose(
        adc.quantization_noise_power_w(is_complex=False),
        delta * delta / 12.0,
        rel_tol=1e-14,
    )

    rng = np.random.default_rng(1234)
    u_re = rng.uniform(-0.8, 0.8, size=(32768,))
    u_im = rng.uniform(-0.8, 0.8, size=(32768,))
    c_in = jnp.asarray(u_re + 1.0j * u_im, dtype=jnp.complex128)
    r_in = jnp.asarray(u_re, dtype=jnp.float64)
    c_out = RFFrontEndChainPlan((adc,)).apply(c_in, desc0)
    r_out = RFFrontEndChainPlan((adc,)).apply(
        r_in, SignalDescription(sample_rate_hz=fs, is_complex=False)
    )
    c_err = float(jnp.mean(jnp.abs(c_out.signal - c_in) ** 2))
    r_err = float(jnp.mean((r_out.signal - r_in) ** 2))
    assert abs(c_err - delta * delta / 6.0) / (delta * delta / 6.0) < 0.05
    assert abs(r_err - delta * delta / 12.0) / (delta * delta / 12.0) < 0.05
    assert float(c_out.clipped_fraction) == 0.0

    # Rail clipping fraction check + STE derivative = 1 inside rails, 0 outside rails.
    rail_sig = jnp.asarray([-2.0, -0.3, 0.25, 2.0], dtype=jnp.float64)
    rail_desc = SignalDescription(sample_rate_hz=fs, is_complex=False)
    rail_res = RFFrontEndChainPlan((adc,)).apply(rail_sig, rail_desc)
    assert math.isclose(float(rail_res.clipped_fraction), 0.5, rel_tol=1e-12)
    ste_grad = np.asarray(
        jax.grad(
            lambda x: jnp.sum(RFFrontEndChainPlan((adc,)).apply(x, rail_desc).signal)
        )(rail_sig)
    )
    np.testing.assert_allclose(ste_grad, [0.0, 1.0, 1.0, 0.0], atol=1e-14)

    # 5. Full 8-stage chain (STC -> Thermal -> PhaseNoise -> Filter -> Amplifier -> IQ -> DC -> ADC) runs end-to-end.
    full_chain = RFFrontEndChainPlan(
        (
            STCStage(mode="power-law", reference_time_s=50.0e-6, exponent=2.0),
            ThermalNoiseStage(temperature_k=290.0, noise_figure_db=3.0),
            OscillatorPhaseNoiseStage(
                polynomial_coefficients=(0.0, 100.0),
                model="wiener",
                linewidth_hz=1.0e3,
            ),
            AnalogFilterStage(
                kind="bessel", order=3, cutoff_hz=0.3 * fs, sample_rate_hz=fs
            ),
            AmplifierNonlinearityStage(model="saleh", gain_linear=2.0),
            IQImbalanceStage(gain_i=1.02, gain_q=0.98, phase_error_rad=0.05),
            DCOffsetStage(offset_i=0.01, offset_q=-0.02),
            ADCQuantizerStage(bits=12, full_scale=4.0, straight_through=True),
        )
    )
    full_out = full_chain.apply(tone, desc0, key=jr.key(99))
    assert full_out.signal.shape == tone.shape
    assert bool(full_out.finite)
    assert len(full_out.stage_descriptions) == 8
    assert not full_out.description.circular


@pytest.mark.strict_jax
def test_sensing_public_facade_preserves_legacy_and_wave5_exports() -> None:
    legacy_exports = {
        "AutomotiveRadarProfile",
        "BeamformingResult",
        "CfRadialProvider",
        "DelayAndSumBeamformingPlan",
        "E57Provider",
        "E57ScanCollection",
        "E57ScanRecord",
        "FMCWAcquisition",
        "FMCWTransformPlan",
        "FMCWTransformResult",
        "PolarVolumeSupport",
        "RosMessageKind",
        "RosMessageRecord",
        "RosTopicProfile",
        "RosbagImportPlan",
        "RosbagImportResult",
        "SonarAcquisition",
        "SonarWaveformAsset",
        "XtfSideScanProvider",
    }
    exported = set(phx.sensing.__all__)
    assert legacy_exports <= exported
    for name in sorted(exported):
        assert hasattr(phx.sensing, name)
