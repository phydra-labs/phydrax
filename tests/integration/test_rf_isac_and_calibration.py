#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""End-to-end integration tests for :mod:`phydrax.applications.rf`.

Covers four cross-domain workflows:
1. Multiscale RCWA (``fourier_modal``) -> ``ProgrammableMetasurface`` ->
   ``PropagationScene`` -> differentiable RIS phase optimization.
2. End-to-end differentiable ISAC (``PropagationScene`` -> OFDM radar peak recovery +
   OFDM soft-demapping / LDPC decoding + joint gradient descent wrt trainable
   ``Constellation`` and ``DelayDomainTukeyFilter``).
3. Bayesian urban digital-twin calibration (``RayBulkCalibrationPlan`` + ``fit_laplace``
   posterior uncertainty shrinkage + active EIG/Fisher next-waypoint selection).
4. Stateful multi-TTI closed-loop PF/OLLA/HybridRidingPeaks + MU-MIMO WMMSE network
   rollout, cognitive radar-jammer minimax game + ``phydrax.control.games`` KKT bridge,
   and IMM / GM-PHD radar target tracking.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jax import Array

import phydrax as phx
import phydrax.solver.maxwell.fourier_modal as fm
from phydrax.applications import rf
from phydrax.control.games import plan_open_loop_game_kkt
from phydrax.discretization.spectral import LatticeHarmonicPlan
from phydrax.electromagnetics.propagation import (
    AntennaPattern,
    build_propagation_scene,
    CoherentFieldReplayPlan,
    metasurface_table_from_fourier_modal,
    PlanarAntennaArray,
    ProgrammableMetasurface,
    RayBulkCalibrationPlan,
    replay_coherent_paths,
    RFMaterialSpec,
    solve_sensing_rcs_paths,
    SPEED_OF_LIGHT_M_S,
    TransceiverPlacement,
)
from phydrax.geometry import (
    discover_wave_paths,
    FermatStationPlan,
    PathDiscoveryPlan,
    PathDiscoveryPolicy,
    refine_fermat_paths,
)
from phydrax.optim import (
    AlphaFairAllocationPlan,
    BFGS,
    minimize,
    WMMSEBeamformingPlan,
)
from phydrax.pgm import (
    ExpectationPropagationPlan,
    LLRBeliefPropagationPlan,
    ParityCheckGraph,
)
from phydrax.sensing import (
    AmplifierNonlinearityStage,
    CFARPlan,
    IQImbalanceStage,
    RadarEchoSynthesisPlan,
    RadarTimelinePlan,
    RFFrontEndChainPlan,
    SpatialSpectrumPlan,
)
from phydrax.signal import (
    Constellation,
    DelayDomainTukeyFilter,
    OFDMChannelEstimatorPlan,
    OFDMResourceGrid,
)
from phydrax.uq import (
    GaussianMixturePHDPlan,
    IMMFilterPlan,
    KinematicModeSpec,
)


def _flat_ground_mesh(half_extent: float = 25.0) -> tuple[np.ndarray, np.ndarray]:
    verts = np.asarray(
        [
            [-half_extent, -half_extent, 0.0],
            [half_extent, -half_extent, 0.0],
            [half_extent, half_extent, 0.0],
            [-half_extent, half_extent, 0.0],
        ],
        dtype=np.float64,
    )
    tris = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    return verts, tris


def _ground_and_wall_mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two-surface urban canyon: ground (group 0) + vertical side wall (group 1)."""
    verts = np.asarray(
        [
            # Ground z = 0
            [-30.0, -30.0, 0.0],
            [30.0, -30.0, 0.0],
            [30.0, 30.0, 0.0],
            [-30.0, 30.0, 0.0],
            # Side wall y = 6.0
            [-30.0, 6.0, 0.0],
            [30.0, 6.0, 0.0],
            [30.0, 6.0, 15.0],
            [-30.0, 6.0, 15.0],
        ],
        dtype=np.float64,
    )
    tris = np.asarray(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 5, 6],
            [4, 6, 7],
        ],
        dtype=np.int32,
    )
    hashes = np.asarray([100, 100, 200, 200], dtype=np.uint64)
    return verts, tris, hashes


def test_applications_rf_lazy_facade_exports() -> None:
    """Verify ``phydrax.applications.rf`` is exported lazily and exposes core symbols."""
    assert phx.applications.rf is rf
    assert hasattr(rf, "ISACDesignPlan")
    assert hasattr(rf, "BayesianDigitalTwinCalibrationPlan")
    assert hasattr(rf, "PHYAbstractionModel")
    assert hasattr(rf, "MultiTTISchedulerPlan")
    assert hasattr(rf, "CognitiveRadarJammerGamePlan")


def test_multiscale_rcwa_to_programmable_metasurface_ris_phase_optimization() -> None:
    """RCWA -> ProgrammableMetasurface -> PropagationScene -> differentiable RIS gain."""
    harmonics = LatticeHarmonicPlan.parallelogramic((1,), (3,)).prepare(
        jnp.asarray(((0.1, 0.0),), dtype=jnp.float64),
        numeric_version="rf-int-ris",
    )
    exterior = fm.FrequencyMaxwellMaterial(1.0, 1.0, material_id="air", passive=True)
    slab = fm.FrequencyMaxwellMaterial(4.2, 1.0, material_id="metaslab", passive=True)
    omega = 5.0
    angles = np.asarray([0.0, 0.4], dtype=np.float64)
    rcwa_results = []
    for theta in angles:
        kx = omega * math.sin(float(theta))
        problem = fm.FourierModalMaxwellProblem(
            harmonics,
            omega,
            jnp.asarray((kx, 0.0), dtype=jnp.float64),
            fm.HomogeneousMaxwellPort(exterior, port_id="left"),
            (
                fm.FourierModalLayer(
                    slab,
                    0.18,
                    fm.DirectFourierFactorizationPlan(),
                    layer_id="slab",
                ),
            ),
            fm.HomogeneousMaxwellPort(exterior, port_id="right"),
            numeric_version="rf-int-ris",
        )
        prepared = fm.prepare_fourier_modal_maxwell(problem)
        exc = fm.plane_wave_excitation(
            prepared.scattering,
            prepared.problem.harmonics.plan.layout.mode_ids[0],
            "te",
            side="left",
        )
        rcwa_results.append(fm.solve_fourier_modal_maxwell(prepared, exc))

    freq_hz = 10.0e9
    lam = SPEED_OF_LIGHT_M_S / freq_hz
    table = metasurface_table_from_fourier_modal(
        rcwa_results, angles, frequency_hz=freq_hz
    )

    # Build an NLoS PropagationScene with an occluding blocker wall between TX and RX
    # so the RCWA-derived ProgrammableMetasurface is the coherent relay path.
    verts = np.asarray(
        [
            # Ground z = 0
            [-20.0, -20.0, 0.0],
            [20.0, -20.0, 0.0],
            [20.0, 20.0, 0.0],
            [-20.0, 20.0, 0.0],
            # Opaque blocker wall at y = -2.8, x in [4, 10] between TX (5, -4.0) and
            # RX (5, -0.5): blocks LOS & ground bounce (x=5) while leaving anomalous
            # reflection path TX->RIS (crosses y=-2.8 at x=3.5) -> RX unoccluded!
            [4.0, -2.8, 0.0],
            [10.0, -2.8, 0.0],
            [10.0, -2.8, 8.0],
            [4.0, -2.8, 8.0],
        ],
        dtype=np.float64,
    )
    tris = np.asarray(
        [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]],
        dtype=np.int32,
    )
    ground_mat = RFMaterialSpec(permittivity_a=5.0, conductivity_c=0.05)
    arr = PlanarAntennaArray(
        num_rows=1,
        num_cols=1,
        pattern=AntennaPattern("isotropic", polarization="V"),
        synthetic_array=True,
    )
    tx = TransceiverPlacement("tx", (5.0, -4.0, 1.5), arr)
    rx = TransceiverPlacement("rx", (5.0, -0.5, 1.5), arr)
    ris_center = jnp.asarray([0.0, 0.0, 1.5], dtype=jnp.float64)
    n_u, n_v = 4, 4

    ris_init = ProgrammableMetasurface.from_scattering_table(
        table,
        ris_center,
        num_cells_u=n_u,
        num_cells_v=n_v,
        cell_spacing_u_m=0.5 * lam,
        cell_spacing_v_m=0.5 * lam,
        reflection_phases_rad=jnp.zeros((n_u, n_v, 2, 2), dtype=jnp.float64),
    )
    scene = build_propagation_scene(
        verts,
        tris,
        (ground_mat,),
        transmitters=(tx,),
        receivers=(rx,),
        metasurfaces=(ris_init,),
    )
    disc = PathDiscoveryPlan(
        PathDiscoveryPolicy(
            max_bounces=1,
            max_paths=4,
            num_rays=128,
            include_los=False,
            include_specular=True,
            include_diffraction=False,
        )
    )
    fermat = FermatStationPlan(derivative_mode="detached")
    cands = discover_wave_paths(scene.mesh, tx.position, rx.position, disc)
    refined = refine_fermat_paths(cands, scene.mesh, tx.position, rx.position, fermat)
    replay_plan = CoherentFieldReplayPlan(
        freq_hz,
        include_ris=True,
        include_diffraction=False,
        include_transmission=False,
    )

    def received_power(phase_flat: Array) -> Array:
        phi = jnp.broadcast_to(phase_flat.reshape((n_u, n_v, 1, 1)), (n_u, n_v, 2, 2))
        ris_cur = ProgrammableMetasurface.from_scattering_table(
            table,
            ris_center,
            num_cells_u=n_u,
            num_cells_v=n_v,
            cell_spacing_u_m=0.5 * lam,
            cell_spacing_v_m=0.5 * lam,
            reflection_phases_rad=phi,
        )
        sc_cur = scene.with_metasurfaces((ris_cur,))
        ch = replay_coherent_paths(sc_cur, refined, 0, 0, replay_plan)
        return jnp.sum(jnp.abs(ch.narrowband_channel_matrix()) ** 2)

    init_phases = jnp.zeros((n_u * n_v,), dtype=jnp.float64)
    init_power, init_grad = jax.value_and_grad(received_power)(init_phases)
    assert jnp.isfinite(init_power)
    assert float(init_power) > 0.0
    assert jnp.all(jnp.isfinite(init_grad))
    assert float(jnp.linalg.norm(init_grad)) > 0.0

    # Optimize RIS phases to maximize received power (minimize -log(power)).
    def neg_log_power(phase_flat: Array, _args: None) -> Array:
        return -jnp.log(jnp.maximum(received_power(phase_flat), 1.0e-30))

    opt_res = minimize(neg_log_power, init_phases, method=BFGS())
    opt_power = float(received_power(opt_res.parameters))
    assert np.isfinite(opt_power)
    assert opt_power > 1.5 * float(init_power)


def test_end_to_end_differentiable_isac_and_joint_optimization() -> None:
    """ISAC: PropagationScene -> radar CFAR/DOA + OFDM/LDPC + joint autodiff update."""
    freq_hz = 28.0e9
    lam = SPEED_OF_LIGHT_M_S / freq_hz
    verts, tris = _flat_ground_mesh(half_extent=30.0)
    mat = RFMaterialSpec(permittivity_a=5.3, conductivity_c=0.08)
    tx_arr = PlanarAntennaArray(
        num_rows=1,
        num_cols=2,
        row_spacing_m=0.5 * lam,
        col_spacing_m=0.5 * lam,
        pattern=AntennaPattern("isotropic", polarization="V"),
        synthetic_array=True,
    )
    rx_arr = PlanarAntennaArray(
        num_rows=1,
        num_cols=2,
        row_spacing_m=0.5 * lam,
        col_spacing_m=0.5 * lam,
        pattern=AntennaPattern("isotropic", polarization="V"),
        synthetic_array=True,
    )
    tx = TransceiverPlacement("tx", (0.0, 0.0, 3.0), tx_arr)
    rx = TransceiverPlacement("rx", (10.0, 0.0, 2.0), rx_arr)
    scene = build_propagation_scene(
        verts, tris, (mat,), transmitters=(tx,), receivers=(rx,)
    )

    # OFDM grid: 32 subcarriers, 8 symbols, pilots on symbols 0 & 4 every 4th subcarrier.
    fft_size = 32
    num_syms = 8
    scs_hz = 240.0e3
    cp_len = 8
    sym_dur = float(fft_size + cp_len) / float(fft_size * scs_hz)
    pilot_mask = np.zeros((num_syms, fft_size), dtype=np.bool_)
    pilot_mask[0, 2::4] = True
    pilot_mask[4, 2::4] = True
    pilot_values = np.ones((num_syms, fft_size), dtype=np.complex128)
    grid = OFDMResourceGrid(
        fft_size,
        scs_hz,
        num_syms,
        cyclic_prefix_length=cp_len,
        dc_null=True,
        guard_carriers=(2, 2),
        pilot_mask=pilot_mask,
        pilot_values=pilot_values,
    )
    estimator = OFDMChannelEstimatorPlan(
        grid,
        interpolation="linear",
        delay_filter=DelayDomainTukeyFilter(fft_size),
    )

    # (8, 4) extended Hamming LDPC parity-check graph (4 parity equations on 8 bits).
    parity_graph = ParityCheckGraph(
        (
            (0, 1, 2, 4),
            (0, 1, 3, 5),
            (0, 2, 3, 6),
            (1, 2, 3, 7),
        ),
        8,
    )
    # Valid codeword H c = 0 (mod 2): info=[1, 0, 1, 1] -> parities=[0, 0, 1, 0].
    tx_bits = jnp.asarray([1, 0, 1, 1, 0, 0, 1, 0], dtype=jnp.int32)

    front_end = RFFrontEndChainPlan(
        (
            AmplifierNonlinearityStage(
                model="rapp",
                gain_linear=1.0,
                saturation_amplitude=4.0,
                smoothness=3.0,
            ),
            IQImbalanceStage(gain_i=1.01, gain_q=0.99, phase_error_rad=0.015),
        )
    )
    cfar_plan = CFARPlan(
        variant="ca",
        guard_cells=(1, 1),
        training_cells=(2, 3),
        false_alarm_rate=1.0e-3,
        max_detections=8,
    )
    doa_plan = SpatialSpectrumPlan(
        method="music",
        num_sources=1,
        element_spacing_wavelengths=0.5,
    )
    replay_plan = CoherentFieldReplayPlan(
        freq_hz,
        include_diffraction=False,
        include_transmission=False,
    )
    timeline = RadarTimelinePlan(num_pulses=num_syms, prf_hz=1.0 / sym_dur)
    echo_plan = RadarEchoSynthesisPlan(
        timeline, domain="fd-stepped", apply_radar_equation=False
    )
    isac_plan = rf.ISACDesignPlan(
        grid,
        replay_plan,
        echo_plan,
        cfar_plan,
        channel_estimator=estimator,
        rf_frontend=front_end,
        doa_plan=doa_plan,
        parity_graph=parity_graph,
        llr_bp_plan=LLRBeliefPropagationPlan(max_iterations=12),
        comm_detector="lmmse",
        sensing_metric="target-snr",
        comm_weight=1.0,
        sensing_weight=0.25,
        comm_noise_variance=1.0e-11,
        sensing_noise_variance=1.0e-12,
        guard_doppler_cells=1,
        guard_range_cells=2,
    )

    # Pre-discover comms paths so inner autodiff differentiates over scene & DSP.
    disc = PathDiscoveryPlan(
        PathDiscoveryPolicy(
            max_bounces=1,
            max_paths=6,
            num_rays=128,
            include_los=True,
            include_specular=True,
            include_diffraction=False,
        )
    )
    fermat = FermatStationPlan(derivative_mode="detached")
    cands = discover_wave_paths(scene.mesh, tx.position, rx.position, disc)
    refined_comm = refine_fermat_paths(
        cands, scene.mesh, tx.position, rx.position, fermat
    )

    # Physical Optics RCS target paths from a moving metallic reflector plate facing
    # -x toward the radar at (0, 0, 3) at range ~120 m (interior range-Doppler bin).
    plate_center = np.asarray([120.0, 10.0, 3.0], dtype=np.float64)
    plate_v = jnp.asarray(
        [
            plate_center + np.asarray([0.0, -1.0, -1.0]),
            plate_center + np.asarray([0.0, 1.0, -1.0]),
            plate_center + np.asarray([0.0, 1.0, 1.0]),
            plate_center + np.asarray([0.0, -1.0, 1.0]),
        ],
        dtype=jnp.float64,
    )
    # Clockwise winding from +x gives outward normal (-1, 0, 0) facing the radar.
    plate_t = jnp.asarray([[0, 2, 1], [0, 3, 2]], dtype=jnp.int32)
    sensing_paths = solve_sensing_rcs_paths(
        plate_v,
        plate_t,
        tx,
        tx,
        freq_hz,
        target_velocity=(20.0, 0.0, 0.0),
    )

    # Trainable constellation initialized as slightly distorted QPSK + Tukey params.
    base_qpsk = Constellation("qam", 2)
    init_points = base_qpsk.points + jnp.asarray(
        [0.18 - 0.12j, -0.15 + 0.10j, 0.10 + 0.15j, -0.12 - 0.14j],
        dtype=jnp.complex128,
    )
    init_const = Constellation(
        "custom", 2, points=init_points, center=True, normalize_energy=True
    )
    init_params = rf.ISACJointParameters(
        init_const,
        tukey_tau=5.0,
        tukey_alpha=0.4,
        tx_precoding=jnp.asarray([1.0 + 0.0j, 1.0 + 0.0j], dtype=jnp.complex128)
        / math.sqrt(2.0),
    )

    doa_grid = jnp.linspace(-0.8, 0.8, 65, dtype=jnp.float64)
    eval_res = isac_plan.evaluate(
        scene,
        init_params.constellation,
        tx_bits,
        sensing_paths=sensing_paths,
        refined_comm_paths=refined_comm,
        tx_precoding=init_params.tx_precoding,
        tukey_tau=init_params.tukey_tau,
        tukey_alpha=init_params.tukey_alpha,
        doa_angles_rad=doa_grid,
        key=jr.key(11),
    )
    assert bool(eval_res.finite)
    assert jnp.isfinite(eval_res.joint_objective)
    assert float(eval_res.post_eq_sinr_db) > 5.0
    assert bool(eval_res.syndrome_satisfied)
    assert float(eval_res.bit_error_rate) == 0.0
    assert int(eval_res.cfar_detections.valid_count) >= 1
    assert eval_res.doa_result is not None
    assert eval_res.doa_result.spectrum is not None
    assert jnp.all(jnp.isfinite(eval_res.doa_result.spectrum))

    # Joint differentiable optimization wrt Constellation + Tukey filter (tau, alpha).
    def joint_loss_fn(
        const_points: Array,
        tau_val: Array,
        alpha_val: Array,
    ) -> Array:
        c_cur = Constellation(
            "custom", 2, points=const_points, center=True, normalize_energy=True
        )
        out = isac_plan.evaluate(
            scene,
            c_cur,
            tx_bits,
            sensing_paths=sensing_paths,
            refined_comm_paths=refined_comm,
            tx_precoding=init_params.tx_precoding,
            tukey_tau=tau_val,
            tukey_alpha=alpha_val,
            key=jr.key(11),
        )
        return out.joint_objective

    # Use slightly higher noise so soft-bit BCE has strong smooth gradients.
    noisy_plan = rf.ISACDesignPlan(
        grid,
        replay_plan,
        echo_plan,
        cfar_plan,
        channel_estimator=estimator,
        rf_frontend=front_end,
        parity_graph=parity_graph,
        llr_bp_plan=LLRBeliefPropagationPlan(max_iterations=8),
        comm_detector="lmmse",
        sensing_metric="target-snr",
        comm_weight=1.0,
        sensing_weight=0.5,
        comm_noise_variance=2.0e-8,
        sensing_noise_variance=1.0e-9,
    )

    def noisy_loss(c_pts: Array, tau_v: Array, alpha_v: Array) -> Array:
        c_cur = Constellation(
            "custom", 2, points=c_pts, center=True, normalize_energy=True
        )
        return noisy_plan.evaluate(
            scene,
            c_cur,
            tx_bits,
            sensing_paths=sensing_paths,
            refined_comm_paths=refined_comm,
            tx_precoding=init_params.tx_precoding,
            tukey_tau=tau_v,
            tukey_alpha=alpha_v,
            key=jr.key(17),
        ).joint_objective

    # Verify both high-SNR and noisy-SNR value_and_grad are finite and non-trivial.
    loss0_hi, grads_hi = jax.value_and_grad(joint_loss_fn, argnums=(0, 1, 2))(
        init_params.constellation.points,
        init_params.tukey_tau,
        init_params.tukey_alpha,
    )
    assert jnp.isfinite(loss0_hi)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in grads_hi)

    pts = init_params.constellation.points
    tau = init_params.tukey_tau
    alpha = init_params.tukey_alpha
    loss0, (g_pts0, g_tau0, g_alpha0) = jax.value_and_grad(noisy_loss, argnums=(0, 1, 2))(
        pts, tau, alpha
    )
    assert jnp.isfinite(loss0)
    assert float(jnp.linalg.norm(g_pts0)) > 0.0
    assert float(jnp.abs(g_tau0)) + float(jnp.abs(g_alpha0)) > 0.0

    # Take 5 gradient descent steps and verify strict objective decrease.
    for _ in range(5):
        _, (gp, gt, ga) = jax.value_and_grad(noisy_loss, argnums=(0, 1, 2))(
            pts, tau, alpha
        )
        pts = pts - jnp.asarray(0.05, dtype=jnp.float64) * jnp.conj(gp)
        tau = jnp.clip(
            tau - jnp.asarray(0.25, dtype=jnp.float64) * gt,
            jnp.asarray(2.0, dtype=jnp.float64),
            jnp.asarray(15.0, dtype=jnp.float64),
        )
        alpha = jnp.clip(
            alpha - jnp.asarray(0.05, dtype=jnp.float64) * ga,
            jnp.asarray(0.05, dtype=jnp.float64),
            jnp.asarray(0.95, dtype=jnp.float64),
        )
    loss_final = noisy_loss(pts, tau, alpha)
    assert float(loss_final) < float(loss0)

    # Smoke test Expectation Propagation detector branch.
    ep_plan = rf.ISACDesignPlan(
        grid,
        replay_plan,
        echo_plan,
        cfar_plan,
        channel_estimator=estimator,
        ep_plan=ExpectationPropagationPlan(prior_kind="discrete", max_iterations=4),
        comm_detector="ep",
        sensing_metric="cramer-rao",
        comm_noise_variance=1.0e-10,
        sensing_noise_variance=1.0e-11,
    )
    ep_res = ep_plan.evaluate(
        scene,
        base_qpsk,
        tx_bits,
        sensing_paths=sensing_paths,
        refined_comm_paths=refined_comm,
        tx_precoding=init_params.tx_precoding,
        key=jr.key(23),
    )
    assert bool(ep_res.finite)
    assert jnp.isfinite(ep_res.joint_objective)
    assert float(ep_res.sensing_delay_crlb_s2) > 0.0


def test_bayesian_digital_twin_calibration_and_active_waypoint_selection() -> None:
    """Bayesian Laplace posterior shrinkage and active EIG/Fisher waypoint selection."""
    verts, tris, hashes = _ground_and_wall_mesh()
    freq_hz = 2.4e9
    arr = PlanarAntennaArray(
        num_rows=1,
        num_cols=1,
        pattern=AntennaPattern("isotropic", polarization="H"),
        synthetic_array=True,
    )
    tx = TransceiverPlacement("tx", (0.0, 0.0, 2.5), arr)
    rxs = (
        TransceiverPlacement("rx0", (6.0, 1.0, 2.0), arr),
        TransceiverPlacement("rx1", (10.0, 2.0, 2.2), arr),
        TransceiverPlacement("rx2", (14.0, 3.0, 1.8), arr),
        TransceiverPlacement("rx_cand_good", (12.0, 4.0, 2.0), arr),
        TransceiverPlacement("rx_cand_weak", (2.0, -4.0, 2.5), arr),
    )
    true_mats = (
        RFMaterialSpec(permittivity_a=7.2, conductivity_c=0.05, thickness_m=0.4),
        RFMaterialSpec(permittivity_a=4.8, conductivity_c=0.03, thickness_m=0.3),
    )
    init_mats = (
        RFMaterialSpec(permittivity_a=3.5, conductivity_c=0.05, thickness_m=0.4),
        RFMaterialSpec(permittivity_a=2.6, conductivity_c=0.03, thickness_m=0.3),
    )
    face_mats = np.asarray([0, 0, 1, 1], dtype=np.int32)
    scene_true = build_propagation_scene(
        verts,
        tris,
        true_mats,
        face_mats,
        face_surface_hashes=hashes,
        transmitters=(tx,),
        receivers=rxs,
    )
    scene_init = build_propagation_scene(
        verts,
        tris,
        init_mats,
        face_mats,
        face_surface_hashes=hashes,
        transmitters=(tx,),
        receivers=rxs,
    )
    disc = PathDiscoveryPlan(
        PathDiscoveryPolicy(
            max_bounces=1,
            max_paths=8,
            num_rays=256,
            include_los=True,
            include_specular=True,
            include_diffraction=False,
        )
    )
    fermat = FermatStationPlan(derivative_mode="detached")
    replay = CoherentFieldReplayPlan(
        freq_hz,
        include_diffraction=False,
        include_transmission=False,
        apply_roughness=False,
        apply_scattering_reduction=False,
        single_interface_fresnel=True,
    )

    # Compare posterior uncertainty with 1 measurement link vs 3 measurement links.
    cal_true_few = RayBulkCalibrationPlan.prepare(
        scene_true, ((0, 0),), disc, fermat, replay, observable="rsrp-db", noise_std=0.15
    )
    cal_init_few = RayBulkCalibrationPlan.prepare(
        scene_init, ((0, 0),), disc, fermat, replay, observable="rsrp-db", noise_std=0.15
    )
    obs_few = cal_true_few.predict(cal_true_few.initial_parameters())

    cal_true_full = RayBulkCalibrationPlan.prepare(
        scene_true,
        ((0, 0), (0, 1), (0, 2)),
        disc,
        fermat,
        replay,
        observable="rsrp-db",
        noise_std=0.15,
    )
    cal_init_full = RayBulkCalibrationPlan.prepare(
        scene_init,
        ((0, 0), (0, 1), (0, 2)),
        disc,
        fermat,
        replay,
        observable="rsrp-db",
        noise_std=0.15,
    )
    obs_full = cal_true_full.predict(cal_true_full.initial_parameters())

    bayes_few = rf.BayesianDigitalTwinCalibrationPlan(
        cal_init_few, prior_std=1.2, laplace_damping=1.0e-2
    )
    bayes_full = rf.BayesianDigitalTwinCalibrationPlan(
        cal_init_full, prior_std=1.2, laplace_damping=1.0e-2
    )

    res_few = bayes_few.calibrate(obs_few)
    res_full = bayes_full.calibrate(obs_full)
    assert res_full.num_groups == 2
    assert jnp.all(jnp.isfinite(res_full.posterior_covariance))
    assert jnp.all(res_full.posterior_std > 0.0)
    assert jnp.all(jnp.isfinite(res_full.physical_covariance))
    # More drive-test links must strictly shrink posterior log-det volume!
    assert float(res_full.log_det_covariance) < float(res_few.log_det_covariance)
    # Material permittivity MAP estimate moves closer to true values than initial guess.
    init_err = float(
        jnp.linalg.norm(
            jnp.asarray([3.5, 2.6], dtype=jnp.float64)
            - jnp.asarray([7.2, 4.8], dtype=jnp.float64)
        )
    )
    map_err = float(
        jnp.linalg.norm(
            res_full.permittivity_a - jnp.asarray([7.2, 4.8], dtype=jnp.float64)
        )
    )
    assert map_err < init_err
    assert res_full.to_parameter_spec().num_groups == 2

    # Active next-waypoint selection: compare low-noise high-sensitivity waypoint vs
    # noisy low-information waypoint.
    cand_high_info = RayBulkCalibrationPlan.prepare(
        scene_init,
        ((0, 3),),
        disc,
        fermat,
        replay,
        observable="rsrp-db",
        noise_std=0.05,
    )
    cand_low_info = RayBulkCalibrationPlan.prepare(
        scene_init,
        ((0, 4),),
        disc,
        fermat,
        replay,
        observable="rsrp-db",
        noise_std=2.0,
    )
    eig_sel = bayes_full.select_active_measurement_waypoints(
        res_full,
        (cand_low_info, cand_high_info),
        waypoint_ids=("wp-noisy", "wp-informative"),
        max_waypoints=1,
    )
    assert bool(eig_sel.valid)
    assert eig_sel.selected_ids == ("wp-informative",)
    assert float(eig_sel.expected_information_gains[1]) > float(
        eig_sel.expected_information_gains[0]
    )

    dopt_sel = rf.select_active_measurement_waypoints(
        res_full.laplace,
        (cand_low_info, cand_high_info),
        waypoint_ids=("wp-noisy", "wp-informative"),
        acquisition="fisher-d-optimal",
        max_waypoints=2,
        redundancy_weight=0.0,
    )
    assert bool(dopt_sel.valid)
    assert len(dopt_sel.selected_ids) == 2
    assert float(dopt_sel.fisher_logdet_gains[1]) > float(dopt_sel.fisher_logdet_gains[0])


def test_multi_tti_closed_loop_network_radar_jammer_game_and_tracking() -> None:
    """Multi-TTI PF/OLLA/PRG/MU-MIMO + Radar-Jammer minimax game + IMM/PHD tracking."""
    # 1. PHY abstraction EESM & MIESM identities and Jensen concavity.
    sinr_const = jnp.asarray([4.0, 4.0, 4.0, 4.0], dtype=jnp.float64)
    sinr_selective = jnp.asarray([0.5, 2.0, 6.0, 7.5], dtype=jnp.float64)
    for kind in ("eesm", "miesm"):
        phy = rf.PHYAbstractionModel(
            kind=kind,
            beta=2.0,
            modulation_order=16,
            bler_midpoint_db=6.0,
            bler_slope_db=1.2,
            max_spectral_efficiency=4.0,
        )
        eff_const = float(phy.effective_sinr_linear(sinr_const))
        np.testing.assert_allclose(eff_const, 4.0, rtol=1.0e-10)
        eff_sel = float(phy.effective_sinr_linear(sinr_selective))
        assert 0.5 <= eff_sel < float(jnp.mean(sinr_selective))
        grad_sel = jax.grad(phy.effective_sinr_db)(sinr_selective)
        assert jnp.all(jnp.isfinite(grad_sel))
        assert jnp.all(grad_sel > 0.0)

    # 2. Exact OLLA step ratio delta_up = delta_down * (1 - BLER_t) / BLER_t.
    olla0 = rf.OuterLoopLinkAdaptationState.zeros(2)
    olla1 = rf.step_olla(
        olla0,
        jnp.asarray([True, False], dtype=jnp.bool_),
        target_bler=0.1,
        step_down_db=0.2,
    )
    np.testing.assert_allclose(
        np.asarray(olla1.offset_db), np.asarray([-0.2, 1.8]), atol=1.0e-12
    )

    # 3. Multi-TTI closed-loop contiguous-PRG PF + HybridRidingPeaks + AlphaFair + OLLA.
    key_net = jr.key(42)
    n_ttis_prg, n_users, n_prgs = 80, 4, 12
    # Construct frequency-selective channels where each user peaks on a distinct subband.
    prg_idx = jnp.arange(n_prgs, dtype=jnp.float64)[None, :]
    user_peaks = jnp.asarray([1.5, 4.5, 7.5, 10.5], dtype=jnp.float64)[:, None]
    base_gain = 1.0 + 3.0 * jnp.exp(-0.25 * (prg_idx - user_peaks) ** 2)  # (U, R)
    fading = 0.8 + 0.4 * jr.uniform(
        key_net, (n_ttis_prg, n_users, n_prgs), dtype=jnp.float64
    )
    prg_channels = base_gain[None, :, :] * fading

    prg_plan = rf.MultiTTISchedulerPlan(
        scheduler_mode="contiguous-prg",
        phy_model=rf.PHYAbstractionModel(
            kind="eesm",
            beta=1.8,
            bler_midpoint_db=6.0,
            bler_slope_db=1.0,
            max_spectral_efficiency=3.0,
        ),
        alpha_fair_plan=AlphaFairAllocationPlan(alpha=1.0),
        ewma_beta=0.15,
        target_bler=0.1,
        olla_step_down_db=0.15,
    )
    prg_res = rf.run_multi_tti_network_loop(
        prg_plan,
        prg_channels,
        power_budget=4.0,
        noise_variance=0.25,
        key=jr.key(101),
    )
    assert bool(prg_res.valid)
    assert float(prg_res.mean_sum_throughput) > 0.5
    assert float(prg_res.jain_fairness_index) > 0.7
    # OLLA steers empirical BLER near target 0.1 over the closed-loop rollout.
    assert 0.01 <= float(prg_res.empirical_bler) <= 0.30

    # 4. Multi-TTI closed-loop MU-MIMO OrthogonalityPairing + WMMSE + MIESM + OLLA.
    n_ttis_mimo, n_tx = 20, 4
    k_re, k_im = jr.split(jr.key(77))
    # Build two strongly orthogonal user pairs per TTI so pairing activates cleanly.
    eye4 = jnp.eye(n_tx, dtype=jnp.complex128)
    pert = 0.08 * (
        jr.normal(k_re, (n_ttis_mimo, n_users, 1, n_tx), dtype=jnp.float64)
        + 1.0j * jr.normal(k_im, (n_ttis_mimo, n_users, 1, n_tx), dtype=jnp.float64)
    )
    h_mimo = eye4[None, :, None, :] + pert

    mimo_plan = rf.MultiTTISchedulerPlan(
        scheduler_mode="mu-mimo-pairing",
        phy_model=rf.PHYAbstractionModel(
            kind="miesm",
            beta=1.5,
            modulation_order=16,
            bler_midpoint_db=4.0,
            bler_slope_db=1.0,
            max_spectral_efficiency=4.0,
        ),
        wmmse_plan=WMMSEBeamformingPlan(max_iterations=20),
        ewma_beta=0.2,
        target_bler=0.1,
        olla_step_down_db=0.2,
    )
    mimo_res = rf.run_multi_tti_network_loop(
        mimo_plan,
        h_mimo,
        power_budget=4.0,
        noise_variance=0.1,
        key=jr.key(102),
    )
    assert bool(mimo_res.valid)
    assert float(mimo_res.mean_sum_throughput) > 1.0
    assert jnp.all(jnp.isfinite(mimo_res.effective_sinr_db_history))

    # 5. Cognitive Radar vs. Jammer zero-sum minimax game + control.games KKT bridge.
    radar_g = jnp.asarray([2.4, 1.8, 1.1, 0.7], dtype=jnp.float64)
    jammer_h = jnp.asarray([1.5, 1.2, 0.9, 0.6], dtype=jnp.float64)
    noise_s = jnp.asarray([0.2, 0.25, 0.3, 0.35], dtype=jnp.float64)

    for payoff_kind in ("mutual-information", "sinr-sum"):
        game_plan = rf.CognitiveRadarJammerGamePlan(
            payoff=payoff_kind,
            radar_power_budget=2.0,
            jammer_power_budget=1.5,
            max_iterations=500,
            tolerance=1.0e-4,
        )
        game_res = rf.solve_radar_jammer_minimax(game_plan, radar_g, jammer_h, noise_s)
        assert bool(game_res.valid)
        assert bool(game_res.converged)
        np.testing.assert_allclose(float(jnp.sum(game_res.radar_power)), 2.0, atol=1e-9)
        np.testing.assert_allclose(float(jnp.sum(game_res.jammer_power)), 1.5, atol=1e-9)
        assert float(game_res.best_response_gap) < 1.0e-4

    # Differentiability of saddle value wrt radar channel gains (envelope theorem > 0).
    mi_plan = rf.CognitiveRadarJammerGamePlan(
        payoff="mutual-information",
        radar_power_budget=2.0,
        jammer_power_budget=1.5,
        max_iterations=400,
    )
    grad_g = jax.grad(
        lambda g_in: (
            rf.solve_radar_jammer_minimax(mi_plan, g_in, jammer_h, noise_s).saddle_value
        )
    )(radar_g)
    assert jnp.all(jnp.isfinite(grad_g))
    assert jnp.all(grad_g >= 0.0)
    assert float(jnp.sum(grad_g)) > 0.0

    # Verify composability with phydrax.control.games open-loop KKT planner.
    ol_problem = mi_plan.to_open_loop_game_problem(radar_g, jammer_h, noise_s)
    kkt_plan = plan_open_loop_game_kkt(ol_problem)
    assert ol_problem.num_players == 2
    assert ol_problem.partition.player_ids == ("radar", "jammer")
    assert kkt_plan.problem_id == ol_problem.problem_id

    # 6. IMM + GM-PHD radar target tracking smoke.
    imm_plan = IMMFilterPlan(
        models=(
            KinematicModeSpec("cv", process_noise_std=0.2),
            KinematicModeSpec("ctrv", process_noise_std=0.4, turn_rate_noise_std=0.2),
        ),
        observation_covariance=0.05 * jnp.eye(2, dtype=jnp.float64),
    )
    dt_s = 0.2
    steps = 15
    t_vec = jnp.arange(1, steps + 1, dtype=jnp.float64) * dt_s
    true_xy = jnp.stack((10.0 + 4.0 * t_vec, 2.0 + 1.5 * t_vec), axis=-1)
    imm_init = imm_plan.initialize(
        jnp.asarray([10.0, 2.0, 4.0, 1.5, 0.0, 0.0, 0.0], dtype=jnp.float64),
        0.5 * jnp.eye(7, dtype=jnp.float64),
    )
    imm_res = imm_plan.filter(imm_init, true_xy, dt_s)
    assert bool(imm_res.successful)
    np.testing.assert_allclose(
        np.asarray(imm_res.combined_means[-1, :2]),
        np.asarray(true_xy[-1]),
        atol=0.5,
    )

    f_cv = jnp.asarray(
        [
            [1.0, 0.0, dt_s, 0.0],
            [0.0, 1.0, 0.0, dt_s],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=jnp.float64,
    )
    h_pos = jnp.asarray([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=jnp.float64)
    phd_plan = GaussianMixturePHDPlan(
        transition_matrix=f_cv,
        process_covariance=0.05 * jnp.eye(4, dtype=jnp.float64),
        observation_matrix=h_pos,
        observation_covariance=0.1 * jnp.eye(2, dtype=jnp.float64),
        birth_weights=jnp.asarray([0.2, 0.2], dtype=jnp.float64),
        birth_means=jnp.asarray(
            [[0.0, 0.0, 2.0, 0.0], [20.0, 10.0, -1.5, 0.5]], dtype=jnp.float64
        ),
        birth_covariances=jnp.broadcast_to(
            jnp.eye(4, dtype=jnp.float64)[None, :, :], (2, 4, 4)
        ),
        max_components=16,
    )
    phd_state = phd_plan.empty_state()
    prev_ext = None
    for k in range(1, 7):
        tk = float(k) * dt_s
        meas = jnp.asarray(
            [[2.0 * tk, 0.0], [20.0 - 1.5 * tk, 10.0 + 0.5 * tk]],
            dtype=jnp.float64,
        )
        phd_state = phd_plan.step(phd_state, meas)
        prev_ext = phd_plan.extract_targets(phd_state, previous_extraction=prev_ext)
    assert bool(phd_state.successful)
    assert prev_ext is not None
    assert int(prev_ext.target_count) == 2


def test_rf_applications_contract_validation() -> None:
    """Verify invalid selectors and mismatched shapes raise expected contract errors."""
    with pytest.raises(ValueError):
        rf.PHYAbstractionModel(kind="invalid")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError):
        rf.MultiTTISchedulerPlan(scheduler_mode="unknown")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError):
        rf.CognitiveRadarJammerGamePlan(payoff="bad")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError):
        rf.step_olla(
            rf.OuterLoopLinkAdaptationState.zeros(2),
            jnp.asarray([True, False], dtype=jnp.bool_),
            target_bler=1.5,
        )
