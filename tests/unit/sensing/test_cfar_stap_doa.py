#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Scientific unit tests for RF front-end, CFAR, MTI/STAP, DOA, and masked DBSCAN."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from phydrax._likelihoods import (
    CircularComplexGaussianLikelihood,
    ComplexGaussianLikelihood,
)
from phydrax.sensing._array_doa import (
    estimate_source_count_eft,
    prepare_mvdr,
    SpatialSpectrumPlan,
    ula_steering_matrix,
    ura_steering_matrix,
    VirtualMIMOPlan,
)
from phydrax.sensing._cfar import (
    analytic_cfar_multiplier,
    CFARPlan,
    CFARStatus,
    RangeDopplerCFARCascadePlan,
)
from phydrax.sensing._clustering import DBSCANStatus, MaskedDBSCANPlan
from phydrax.sensing._clutter_stap import (
    MTIClutterPlan,
    space_time_steering_vector,
    STAPPlan,
)
from phydrax.sensing._rf_frontend import (
    ADCQuantizerStage,
    AmplifierNonlinearityStage,
    AnalogFilterStage,
    BOLTZMANN_CONSTANT_J_PER_K,
    DCOffsetStage,
    IQImbalanceStage,
    OscillatorPhaseNoiseStage,
    RFFrontEndChainPlan,
    SignalDescription,
    STCStage,
    ThermalNoiseStage,
)


def _unit_phasor(angle: jnp.ndarray) -> jnp.ndarray:
    return jax.lax.complex(jnp.cos(angle), jnp.sin(angle))


@pytest.mark.strict_jax
def test_rf_frontend_stage_ordering_refusal() -> None:
    with pytest.raises(ValueError, match="canonical physical order"):
        RFFrontEndChainPlan(
            [
                DCOffsetStage(offset_i=0.1),
                IQImbalanceStage(gain_i=1.0, gain_q=0.95),
            ]
        )
    with pytest.raises(ValueError, match="canonical physical order"):
        RFFrontEndChainPlan([ThermalNoiseStage(), ThermalNoiseStage()])


@pytest.mark.strict_jax
def test_rf_frontend_full_chain_noise_enbw_irr_and_adc_ste() -> None:
    fs = 2.0e6
    desc0 = SignalDescription(sample_rate_hz=fs, noise_power_w=0.0, is_complex=True)
    iq_stage = IQImbalanceStage(gain_i=1.05, gain_q=0.92, phase_error_rad=0.08)
    adc_stage = ADCQuantizerStage(bits=8, full_scale=1.0, straight_through=True)
    filt_stage = AnalogFilterStage(
        kind="butterworth", order=4, cutoff_hz=0.25e6, sample_rate_hz=fs
    )
    chain = RFFrontEndChainPlan(
        [
            STCStage(reference_time_s=1.0e-5, exponent=1.0, reference_gain_linear=1.0),
            ThermalNoiseStage(temperature_k=290.0, noise_figure_db=6.0),
            OscillatorPhaseNoiseStage(
                polynomial_coefficients=(0.0, 2.0 * math.pi * 1.0e3),
                model="wiener",
                linewidth_hz=10.0,
            ),
            filt_stage,
            AmplifierNonlinearityStage(
                model="rapp", gain_linear=10.0, saturation_amplitude=2.0
            ),
            iq_stage,
            DCOffsetStage(offset_i=0.02, offset_q=-0.01),
            adc_stage,
        ]
    )
    t = jnp.arange(1024, dtype=jnp.float64) / fs
    tone = jnp.asarray(0.05, dtype=jnp.complex128) * _unit_phasor(
        jnp.asarray(2.0 * math.pi * 5.0e4, dtype=jnp.float64) * t
    )
    result = chain.apply(tone, desc0, key=jr.key(11))
    assert bool(result.finite)
    assert result.signal.shape == tone.shape
    assert not result.description.circular
    assert isinstance(result.description.noise_likelihood(), ComplexGaussianLikelihood)
    assert math.isclose(result.description.quantization_step, adc_stage.quantization_step)
    assert result.description.enbw_hz < fs

    # Verify thermal noise power formula k_B * T * F * B and circular likelihood.
    therm = ThermalNoiseStage(temperature_k=300.0, noise_figure_db=3.0)
    desc_therm = therm.propagate_description(desc0)
    expected_n = BOLTZMANN_CONSTANT_J_PER_K * 300.0 * (10.0**0.3) * fs
    assert math.isclose(desc_therm.noise_power_w, expected_n, rel_tol=1.0e-12)
    assert isinstance(desc_therm.noise_likelihood(), CircularComplexGaussianLikelihood)

    # Verify exact IQ imbalance IRR against single-tone FFT image ratio.
    n_fft = 1024
    k_bin = 37
    pure_tone = _unit_phasor(
        jnp.asarray(2.0 * math.pi * k_bin / n_fft, dtype=jnp.float64)
        * jnp.arange(n_fft, dtype=jnp.float64)
    )
    iq_out, _ = iq_stage.apply(pure_tone, desc0)
    spec = jnp.fft.fft(iq_out)
    empirical_irr = float(jnp.abs(spec[k_bin]) ** 2 / jnp.abs(spec[n_fft - k_bin]) ** 2)
    assert math.isclose(
        empirical_irr, iq_stage.image_rejection_ratio_linear, rel_tol=1.0e-10
    )

    # Verify ADC quantization noise variance Δ²/6 (complex) and Δ²/12 (real) + STE gradient.
    key_q = jr.key(99)
    k_r, k_i = jr.split(key_q)
    u_re = jr.uniform(k_r, (32768,), minval=-0.5, maxval=0.5, dtype=jnp.float64)
    u_im = jr.uniform(k_i, (32768,), minval=-0.5, maxval=0.5, dtype=jnp.float64)
    z_in = jax.lax.complex(u_re, u_im)
    q_adc = ADCQuantizerStage(bits=6, full_scale=1.0, straight_through=True)
    z_q, q_desc, clip_frac = q_adc.apply_with_clipping(z_in, desc0)
    assert float(clip_frac) == 0.0
    emp_var_c = float(jnp.mean(jnp.abs(z_q - z_in) ** 2))
    assert math.isclose(
        emp_var_c, q_adc.quantization_noise_power_w(is_complex=True), rel_tol=0.05
    )
    assert math.isclose(
        q_desc.noise_power_w,
        q_adc.quantization_noise_power_w(is_complex=True),
        rel_tol=1.0e-12,
    )

    r_desc0 = SignalDescription(sample_rate_hz=fs, noise_power_w=0.0, is_complex=False)
    r_q, r_desc, _ = q_adc.apply_with_clipping(u_re, r_desc0)
    emp_var_r = float(jnp.mean((r_q - u_re) ** 2))
    assert math.isclose(
        emp_var_r, q_adc.quantization_noise_power_w(is_complex=False), rel_tol=0.05
    )
    assert math.isclose(
        r_desc.noise_power_w,
        q_adc.quantization_noise_power_w(is_complex=False),
        rel_tol=1.0e-12,
    )

    # STE gradient flows cleanly inside non-clipping rails and zeros outside rails.
    grad_fn = jax.grad(lambda x: jnp.sum(q_adc.apply(x, r_desc0)[0]))
    grads = grad_fn(jnp.asarray([0.1, -0.3, 1.5], dtype=jnp.float64))
    np.testing.assert_allclose(np.asarray(grads), np.array([1.0, 1.0, 0.0]), atol=1.0e-12)

    # Verify filter ENBW matches white-noise steady-state variance scaling.
    filt_bessel = AnalogFilterStage(
        kind="bessel", order=3, cutoff_hz=0.2e6, sample_rate_hz=fs
    )
    k_n1, k_n2 = jr.split(jr.key(202))
    white = jax.lax.complex(
        jr.normal(k_n1, (16384,), dtype=jnp.float64),
        jr.normal(k_n2, (16384,), dtype=jnp.float64),
    ) / math.sqrt(2.0)
    d_in = SignalDescription(sample_rate_hz=fs, noise_power_w=1.0, is_complex=True)
    y_filt, d_out = filt_bessel.apply(white, d_in)
    emp_out_var = float(jnp.mean(jnp.abs(y_filt[256:]) ** 2))
    assert math.isclose(emp_out_var, d_out.noise_power_w, rel_tol=0.08)

    # Verify Saleh and memory-polynomial amplifiers produce finite differentiable outputs.
    saleh = AmplifierNonlinearityStage(model="saleh", gain_linear=1.2)
    mem = AmplifierNonlinearityStage(
        model="memory-polynomial",
        memory_coefficients=jnp.asarray(
            [[1.0 + 0.0j, -0.05 + 0.02j], [0.1 + 0.0j, -0.01 + 0.0j]]
        ),
    )
    y_s, _ = saleh.apply(tone[:64], desc0)
    y_m, _ = mem.apply(tone[:64], desc0)
    assert bool(jnp.all(jnp.isfinite(y_s))) and bool(jnp.all(jnp.isfinite(y_m)))

    # Verify Leeson PLL stochastic phase noise.
    leeson = OscillatorPhaseNoiseStage(
        model="leeson",
        noise_floor_rad2_per_hz=1.0e-12,
        corner_frequency_hz=1.0e4,
        loop_bandwidth_hz=1.0e5,
    )
    y_l, _ = leeson.apply(tone[:256], desc0, key=jr.key(55))
    assert bool(jnp.all(jnp.isfinite(y_l)))


@pytest.mark.strict_jax
def test_cfar_variants_pfa_masking_cascade_and_edge_cases() -> None:
    # 1. Analytic vs Monte Carlo calibration agreement for CA, GO, SO, OS.
    for variant in ("ca", "go", "so", "os"):
        alpha_an = analytic_cfar_multiplier(variant, 1.0e-2, 16, os_rank=12)
        plan_mc = CFARPlan(
            variant=variant,
            guard_cells=2,
            training_cells=8,
            false_alarm_rate=1.0e-2,
            threshold_method="monte-carlo",
            os_rank=12,
            calibration_key=jr.key(7),
            calibration_trials=20000,
        )
        assert math.isclose(alpha_an, plan_mc.threshold_multiplier, rel_tol=0.08)

    # 2. Closely spaced targets: CA masks weaker neighbor while OS & SO detect both.
    base = jnp.ones((128,), dtype=jnp.float64)
    profile = base.at[50].set(80.0).at[55].set(500.0)
    ca_plan = CFARPlan(
        variant="ca",
        guard_cells=1,
        training_cells=6,
        false_alarm_rate=1.0e-3,
        max_detections=16,
        peak_suppression=True,
    )
    os_plan = CFARPlan(
        variant="os",
        guard_cells=1,
        training_cells=6,
        os_rank=8,
        false_alarm_rate=1.0e-3,
        max_detections=16,
        peak_suppression=True,
    )
    so_plan = CFARPlan(
        variant="so",
        guard_cells=1,
        training_cells=6,
        false_alarm_rate=1.0e-3,
        max_detections=16,
        peak_suppression=True,
    )
    ca_res = jax.jit(ca_plan.detect)(profile)
    os_res = jax.jit(os_plan.detect)(profile)
    so_res = jax.jit(so_plan.detect)(profile)
    ca_hits = set(
        int(i) for i in np.asarray(ca_res.indices[: int(ca_res.valid_count), 0])
    )
    os_hits = set(
        int(i) for i in np.asarray(os_res.indices[: int(os_res.valid_count), 0])
    )
    so_hits = set(
        int(i) for i in np.asarray(so_res.indices[: int(so_res.valid_count), 0])
    )
    assert 55 in ca_hits and 50 not in ca_hits
    assert {50, 55}.issubset(os_hits)
    assert {50, 55}.issubset(so_hits)

    # 3. Zero detections and capacity overflow edge cases + circular boundary.
    zero_res = ca_plan.detect(jnp.ones((64,), dtype=jnp.float64))
    assert int(zero_res.valid_count) == 0
    assert not bool(zero_res.overflow)
    assert int(zero_res.status) == int(CFARStatus.SUCCESS)
    assert bool(jnp.all(jnp.isfinite(zero_res.powers)))

    tiny_cap = CFARPlan(
        variant="ca",
        guard_cells=1,
        training_cells=4,
        false_alarm_rate=1.0e-2,
        max_detections=2,
        boundary="circular",
    )
    many_targets = (
        jnp.ones((64,), dtype=jnp.float64).at[jnp.asarray([10, 25, 40, 55])].set(200.0)
    )
    ov_res = tiny_cap.detect(many_targets)
    assert bool(ov_res.overflow)
    assert int(ov_res.valid_count) == 2
    assert int(ov_res.total_detections) >= 4
    assert int(ov_res.status) == int(CFARStatus.CAPACITY_OVERFLOW)

    # 4. 2D CFAR & 2-stage Range-Doppler cascade + smooth sigmoid gradient.
    rd_map = (
        jnp.ones((32, 32), dtype=jnp.float64).at[12, 18].set(250.0).at[22, 8].set(180.0)
    )
    cfar_2d = CFARPlan(
        variant="ca",
        guard_cells=(1, 1),
        training_cells=(3, 3),
        false_alarm_rate=1.0e-4,
        max_detections=8,
        peak_suppression=True,
        smooth_temperature=0.25,
    )
    res_2d = cfar_2d.detect(rd_map)
    found_2d = {
        (int(r), int(c)) for r, c in np.asarray(res_2d.indices[: int(res_2d.valid_count)])
    }
    assert (12, 18) in found_2d and (22, 8) in found_2d
    assert res_2d.soft_probabilities is not None
    grad_soft = jax.grad(
        lambda x: jnp.sum(cfar_2d.detect(x).soft_probabilities)  # ty: ignore[invalid-argument-type]
    )(rd_map)
    assert (
        bool(jnp.all(jnp.isfinite(grad_soft))) and float(jnp.linalg.norm(grad_soft)) > 0.0
    )

    cascade = RangeDopplerCFARCascadePlan(
        CFARPlan(
            variant="ca",
            guard_cells=1,
            training_cells=4,
            false_alarm_rate=1.0e-3,
            boundary="circular",
        ),
        CFARPlan(
            variant="ca",
            guard_cells=1,
            training_cells=4,
            false_alarm_rate=1.0e-3,
            boundary="clip",
        ),
        max_detections=8,
        peak_suppression=True,
    )
    casc_res = cascade.detect(rd_map)
    found_casc = {
        (int(r), int(c))
        for r, c in np.asarray(casc_res.indices[: int(casc_res.valid_count)])
    }
    assert (12, 18) in found_casc and (22, 8) in found_casc


@pytest.mark.strict_jax
def test_mti_clutter_modes_and_stap_clairvoyant_sinr() -> None:
    pulses = 16
    t = jnp.arange(pulses, dtype=jnp.float64)
    static_clutter = jnp.full((pulses,), 10.0 + 3.0j, dtype=jnp.complex128)
    moving_target = _unit_phasor(jnp.asarray(2.0 * math.pi * 0.35, dtype=jnp.float64) * t)
    for mode in (
        "mean-projection",
        "single-delay",
        "double-delay",
        "length-preserving-double-delay",
    ):
        plan = MTIClutterPlan(mode=mode)
        res_clutter = plan.apply(static_clutter)
        assert float(jnp.max(jnp.abs(res_clutter.filtered))) < 1.0e-12
        res_moving = plan.apply(moving_target)
        assert float(jnp.linalg.norm(res_moving.filtered)) > 1.0
        if mode in ("mean-projection", "length-preserving-double-delay"):
            assert res_moving.filtered.shape == moving_target.shape

    v_plan = MTIClutterPlan(
        mode="velocity-notch", prf_hz=1000.0, wavelength_m=0.03, notch_velocity_mps=1.5
    )
    res_vc = v_plan.apply(static_clutter)
    res_vm = v_plan.apply(moving_target)
    assert float(jnp.max(jnp.abs(res_vc.filtered))) < 1.0e-12
    assert float(jnp.linalg.norm(res_vm.filtered)) > 3.0

    # STAP against clutter ridge: check exact Clairvoyant SINR and distortionless gain.
    n_el, n_pu = 4, 4
    dim = n_el * n_pu
    fs_ridge = jnp.linspace(-0.4, 0.4, 15, dtype=jnp.float64)
    fd_ridge = fs_ridge  # beta = 1 diagonal clutter ridge.
    a_clutter = space_time_steering_vector(fs_ridge, fd_ridge, n_el, n_pu)  # (15, 16)
    r_true = jnp.eye(dim, dtype=jnp.complex128) + jnp.asarray(
        100.0, dtype=jnp.complex128
    ) * (a_clutter.T @ jnp.conj(a_clutter))
    s_target = space_time_steering_vector(0.0, 0.35, n_el, n_pu)
    stap_full = STAPPlan(covariance_mode="full", normalization="distortionless")
    res_full = stap_full.solve(s_target, covariance=r_true)
    assert bool(res_full.successful)
    # Distortionless constraint w^H s == 1.
    gain_at_target = jnp.sum(jnp.conj(res_full.weights) * s_target)
    assert abs(complex(gain_at_target) - 1.0) < 1.0e-10
    # Compare against independent NumPy Clairvoyant SINR s^H R^{-1} s.
    r_np = np.asarray(r_true)
    s_np = np.asarray(s_target)
    clairvoyant_sinr = float(np.real(np.vdot(s_np, np.linalg.solve(r_np, s_np))))
    assert math.isclose(
        float(res_full.output_sinr_linear), clairvoyant_sinr, rel_tol=1.0e-10
    )
    assert float(res_full.sinr_improvement_db) > 10.0

    # RBLW shrinkage STAP from finite training snapshots (K < 2*dim).
    chol_r = jnp.linalg.cholesky(r_true)
    k1, k2 = jr.split(jr.key(42))
    z_snap = jax.lax.complex(
        jr.normal(k1, (dim, 48), dtype=jnp.float64),
        jr.normal(k2, (dim, 48), dtype=jnp.float64),
    ) / math.sqrt(2.0)
    snaps = chol_r @ z_snap
    stap_rblw = STAPPlan(covariance_mode="rblw", diagonal_loading=1.0e-4)
    res_rblw = stap_rblw.solve(s_target, training_snapshots=snaps, cut_snapshot=s_target)
    assert bool(res_rblw.successful)
    assert res_rblw.output is not None
    assert abs(complex(res_rblw.output) - 1.0) < 1.0e-9
    assert float(res_rblw.sinr_improvement_db) > 4.0
    # Evaluate true-covariance SINR gain achieved by RBLW weights vs matched filter.
    w_rblw = np.asarray(res_rblw.weights)
    sinr_rblw_true = 1.0 / float(np.real(np.vdot(w_rblw, r_np @ w_rblw)))
    sinr_mf_true = float(
        np.real(np.vdot(s_np, s_np)) ** 2 / np.real(np.vdot(s_np, r_np @ s_np))
    )
    assert 10.0 * math.log10(sinr_rblw_true / sinr_mf_true) > 10.0


@pytest.mark.strict_jax
def test_virtual_mimo_doa_subspace_and_masked_dbscan() -> None:
    # 1. TDM and DDM virtual MIMO aperture synthesis.
    tx_pos = jnp.asarray([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=jnp.float64)
    rx_pos = jnp.asarray(
        [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0], [1.5, 0.0, 0.0]],
        dtype=jnp.float64,
    )
    tdm = VirtualMIMOPlan(multiplexing="tdm", tx_positions=tx_pos, rx_positions=rx_pos)
    assert tdm.virtual_positions.shape == (8, 3)
    fd_cyc = 0.1
    # Synthesize 16 chirps (8 frames x 2 TX slots) with known Doppler.
    chirps = jnp.arange(16, dtype=jnp.float64)
    sig_rx = _unit_phasor(
        jnp.asarray(2.0 * math.pi * fd_cyc, dtype=jnp.float64) * chirps
    )[None, :] * jnp.ones((4, 1), dtype=jnp.complex128)
    virt_tdm = tdm.deinterleave_tdm(sig_rx, doppler_cycles_per_chirp=fd_cyc)
    assert virt_tdm.shape == (8, 8)
    # After Doppler compensation, TX0 and TX1 channels are phase-aligned.
    np.testing.assert_allclose(
        np.asarray(virt_tdm[0]), np.asarray(virt_tdm[4]), atol=1.0e-12
    )

    ddm = VirtualMIMOPlan(
        multiplexing="ddm",
        tx_positions=tx_pos,
        rx_positions=rx_pos,
        code_phase_cycles=(0.0, 0.5),
    )
    ddm_sig = (
        jnp.ones((4, 16), dtype=jnp.complex128)
        + jnp.asarray(2.0, dtype=jnp.complex128)
        * _unit_phasor(jnp.asarray(2.0 * math.pi * 0.5, dtype=jnp.float64) * chirps)[
            None, :
        ]
    )
    virt_ddm = ddm.separate_ddm(ddm_sig)
    assert virt_ddm.shape == (8, 8)
    np.testing.assert_allclose(np.abs(np.asarray(virt_ddm[0])), 1.0, atol=1.0e-10)
    np.testing.assert_allclose(np.abs(np.asarray(virt_ddm[4])), 2.0, atol=1.0e-10)

    # 2. Sub-beamwidth 1D DOA: MVDR, MUSIC, Root-MUSIC, 1D ESPRIT + EFT + LCMV.
    m_el = 10
    true_angles = np.array([-0.12, 0.08])
    a_true = ula_steering_matrix(true_angles, m_el)  # (10, 2)
    # High-SNR incoherent snapshots + also test coherent with FB/spatial smoothing.
    k_snaps = 256
    k1, k2, k3, k4 = jr.split(jr.key(123), 4)
    src = (
        jax.lax.complex(
            jr.normal(k1, (2, k_snaps), dtype=jnp.float64),
            jr.normal(k2, (2, k_snaps), dtype=jnp.float64),
        )
        * 5.0
    )
    noise = jax.lax.complex(
        jr.normal(k3, (m_el, k_snaps), dtype=jnp.float64),
        jr.normal(k4, (m_el, k_snaps), dtype=jnp.float64),
    ) / math.sqrt(2.0)
    snaps = a_true @ src + noise
    cov = (snaps @ jnp.conj(snaps.T)) / float(k_snaps)

    # EFT source counting: 2 sources vs 0 sources (pure noise).
    evals_sig = jnp.linalg.eigvalsh(cov)[::-1]
    eft_sig = estimate_source_count_eft(evals_sig, k_snaps)
    assert int(eft_sig.source_count) == 2
    cov_noise = (noise @ jnp.conj(noise.T)) / float(k_snaps)
    eft_noise = estimate_source_count_eft(jnp.linalg.eigvalsh(cov_noise)[::-1], k_snaps)
    assert int(eft_noise.source_count) == 0

    # PreparedMVDR + LCMV nulling check.
    prep_mvdr = prepare_mvdr(cov, sample_count=k_snaps, shrinkage="rblw", loading=1.0e-4)
    assert bool(prep_mvdr.successful)
    w_lcmv = prep_mvdr.lcmv_weights(a_true, jnp.asarray([1.0 + 0.0j, 0.0 + 0.0j]))
    resp = jnp.conj(a_true.T) @ w_lcmv
    np.testing.assert_allclose(
        np.asarray(resp), np.array([1.0 + 0.0j, 0.0 + 0.0j]), atol=1.0e-8
    )

    grid = jnp.linspace(-0.8, 0.8, 401, dtype=jnp.float64)
    for method in ("bartlett", "mvdr", "music"):
        plan = SpatialSpectrumPlan(
            method=method,
            num_sources=2,
            forward_backward=True,
        )
        res = plan.estimate(snapshots=snaps, angles_rad=grid)
        assert bool(res.successful)
        if method in ("mvdr", "music"):
            est_sorted = np.sort(np.asarray(res.azimuths_rad))
            np.testing.assert_allclose(est_sorted, np.sort(true_angles), atol=0.02)

    # 3. MaskedDBSCANPlan: clusters, noise, weighted centroids, manhattan, overflow, JIT.
    pts = jnp.asarray(
        [
            [0.0, 0.0],
            [0.2, 0.1],
            [0.1, -0.1],  # cluster 0
            [5.0, 5.0],
            [5.1, 5.2],  # cluster 1
            [20.0, 20.0],  # noise
            [0.0, 0.0],  # masked-out inactive slot
            [0.0, 0.0],  # masked-out inactive slot
        ],
        dtype=jnp.float64,
    )
    mask = jnp.asarray(
        [True, True, True, True, True, True, False, False], dtype=jnp.bool_
    )
    weights = jnp.asarray(
        [10.0, 1.0, 1.0, 1.0, 9.0, 5.0, 100.0, 100.0], dtype=jnp.float64
    )
    dbscan = MaskedDBSCANPlan(eps=0.5, min_points=2, metric="euclidean", max_clusters=4)
    db_res = jax.jit(dbscan.cluster)(pts, valid_mask=mask, weights=weights)
    assert int(db_res.status) == int(DBSCANStatus.SUCCESS)
    assert int(db_res.cluster_count) == 2
    assert not bool(db_res.overflow)
    labels_np = np.asarray(db_res.labels)
    assert list(labels_np[:3]) == [0, 0, 0]
    assert list(labels_np[3:5]) == [1, 1]
    assert labels_np[5] == -1
    assert labels_np[6] == -1 and labels_np[7] == -1
    # Weighted centroid of cluster 0 is heavily pulled toward [0.0, 0.0] (weight 10).
    expected_c0 = (
        10.0 * np.array([0.0, 0.0]) + np.array([0.2, 0.1]) + np.array([0.1, -0.1])
    ) / 12.0
    np.testing.assert_allclose(
        np.asarray(db_res.cluster_centroids[0]), expected_c0, atol=1.0e-12
    )

    # Overflow evidence when max_clusters < total_clusters.
    db_ov = MaskedDBSCANPlan(
        eps=0.5, min_points=2, metric="manhattan", max_clusters=1
    ).cluster(pts, valid_mask=mask)
    assert bool(db_ov.overflow)
    assert int(db_ov.status) == int(DBSCANStatus.CLUSTER_CAPACITY_OVERFLOW)
    assert int(db_ov.total_clusters) == 2
    assert int(db_ov.cluster_count) == 1


def test_subspace_doa_root_music_esprit_and_sparse_batch() -> None:
    m_el = 10
    true_angles = np.array([-0.12, 0.08])
    a_true = ula_steering_matrix(true_angles, m_el)
    k_snaps = 256
    k1, k2, k3, k4 = jr.split(jr.key(123), 4)
    src = (
        jax.lax.complex(
            jr.normal(k1, (2, k_snaps), dtype=jnp.float64),
            jr.normal(k2, (2, k_snaps), dtype=jnp.float64),
        )
        * 5.0
    )
    noise = jax.lax.complex(
        jr.normal(k3, (m_el, k_snaps), dtype=jnp.float64),
        jr.normal(k4, (m_el, k_snaps), dtype=jnp.float64),
    ) / math.sqrt(2.0)
    snaps = a_true @ src + noise

    for method in ("root-music", "esprit-1d"):
        plan = SpatialSpectrumPlan(method=method, num_sources=2, forward_backward=True)
        res = plan.estimate(snapshots=snaps)
        assert bool(res.successful)
        np.testing.assert_allclose(
            np.sort(np.asarray(res.azimuths_rad)), np.sort(true_angles), atol=0.02
        )

    # Coherent sources resolved via forward-backward + spatial smoothing!
    coh_src = jnp.stack(
        (
            src[0],
            src[0]
            * jnp.asarray(complex(math.cos(0.4), math.sin(0.4)), dtype=jnp.complex128),
        ),
        axis=0,
    )
    coh_snaps = a_true @ coh_src + jnp.asarray(0.1, dtype=jnp.complex128) * noise
    coh_plan = SpatialSpectrumPlan(
        method="root-music", num_sources=2, forward_backward=True, subarray_size=7
    )
    coh_res = coh_plan.estimate(snapshots=coh_snaps)
    np.testing.assert_allclose(
        np.sort(np.asarray(coh_res.azimuths_rad)), np.sort(true_angles), atol=0.02
    )

    # 2D Dual ESPRIT with automatic pairing (including shared azimuth!).
    nx, ny = 5, 5
    az_true = np.array([0.20, 0.20, -0.30])
    el_true = np.array([-0.15, 0.25, 0.10])
    a_ura = ura_steering_matrix(az_true, el_true, nx, ny)
    r_ura = jnp.asarray(200.0, dtype=jnp.complex128) * (
        a_ura @ jnp.conj(a_ura.T)
    ) + jnp.eye(nx * ny, dtype=jnp.complex128)
    plan_2d = SpatialSpectrumPlan(method="esprit-2d", num_sources=3, ura_shape=(nx, ny))
    res_2d = plan_2d.estimate(covariance=r_ura)
    assert bool(res_2d.successful)
    assert res_2d.elevations_rad is not None
    est_pairs = sorted(
        zip(
            np.asarray(res_2d.azimuths_rad).tolist(),
            np.asarray(res_2d.elevations_rad).tolist(),
            strict=True,
        )
    )
    true_pairs = sorted(zip(az_true.tolist(), el_true.tolist(), strict=True))
    np.testing.assert_allclose(np.asarray(est_pairs), np.asarray(true_pairs), atol=1.0e-3)

    # Fixed-capacity masked sparse snapshots under jax.jit (zero host sync).
    sparse_snaps = jnp.stack((snaps, jnp.zeros_like(snaps), snaps), axis=0)
    sparse_mask = jnp.asarray([True, False, True], dtype=jnp.bool_)
    sparse_plan = SpatialSpectrumPlan(method="esprit-1d", num_sources=2)
    sparse_res = jax.jit(sparse_plan.estimate_sparse)(sparse_snaps, sparse_mask)
    assert bool(jnp.all(sparse_res.successful))
    np.testing.assert_allclose(
        np.sort(np.asarray(sparse_res.azimuths_rad[0])), np.sort(true_angles), atol=0.02
    )
    np.testing.assert_allclose(np.asarray(sparse_res.azimuths_rad[1]), 0.0, atol=1.0e-12)
