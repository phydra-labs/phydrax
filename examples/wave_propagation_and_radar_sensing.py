#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""End-to-end wave propagation, radar sensing, SAR imaging, and LLR decoding."""

from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np

import phydrax as phx
from phydrax.discretization import PolygonalConnectivity
from phydrax.electromagnetics.propagation import (
    AntennaPattern,
    build_propagation_scene,
    builtin_itu_rf_material,
    CoherentFieldReplayPlan,
    PlanarAntennaArray,
    trace_coherent_channel,
    TransceiverPlacement,
)
from phydrax.geometry import (
    condition_surface_for_wave_propagation,
    extrude_footprint_surface,
    FermatStationPlan,
    MeshConditioningPolicy,
    PathDiscoveryPlan,
    PathDiscoveryPolicy,
)
from phydrax.geometry.surface import SurfaceMetadata
from phydrax.imaging.sar import (
    SARAcquisitionContract,
    SARBackprojectionPlan,
    SARBackprojectionPolicy,
)
from phydrax.pgm import (
    LLRBeliefPropagationPlan,
    parity_graph_from_matrix,
    prepare_llr_belief_propagation,
    run_llr_belief_propagation,
)
from phydrax.sensing import (
    ADCQuantizerStage,
    CFARPlan,
    FMCWWaveform,
    RadarEchoSynthesisPlan,
    RadarTimelinePlan,
    RangeDopplerCFARCascadePlan,
    RFFrontEndChainPlan,
    SpatialSpectrumPlan,
    ThermalNoiseStage,
    ula_steering_matrix,
)
from phydrax.signal import sample_covariance_matrix


def main() -> None:
    """Run geometry conditioning -> EM propagation -> radar -> CFAR/DOA -> SAR -> LDPC."""
    key = jax.random.key(7)

    # 1. Geometry conditioning: lift a 2D building footprint and audit topology.
    contract = phx.SpatialCoordinateContract(
        phx.units.METER,
        coordinate_system="cartesian-world",
        reference_frame="urban-scene",
    )
    metadata = SurfaceMetadata(
        source_id="reflector-block",
        source_revision="1",
        coordinate_contract=contract,
        provenance=("synthetic-example",),
    )
    footprint_xy = np.asarray(
        [[6.0, -4.0], [10.0, -4.0], [10.0, 4.0], [6.0, 4.0]],
        dtype=np.float64,
    )
    building = extrude_footprint_surface(footprint_xy, 0.0, 12.0, metadata)
    conditioned, cond_evidence = condition_surface_for_wave_propagation(
        building, MeshConditioningPolicy(enforce_manifold_shell=True)
    )
    if not cond_evidence.successful:
        raise RuntimeError("Wave-propagation surface conditioning failed.")

    # 2. Polarized EM propagation with Fermat implicit differentiation.
    concrete = builtin_itu_rf_material("concrete")
    tx_array = PlanarAntennaArray(
        num_rows=1,
        num_cols=1,
        pattern=AntennaPattern("isotropic", polarization="V"),
    )
    rx_array = PlanarAntennaArray(
        num_rows=1,
        num_cols=2,
        col_spacing_m=0.005,
        pattern=AntennaPattern("isotropic", polarization="V"),
    )
    tx = TransceiverPlacement(
        "tx0", jnp.asarray([-4.0, -2.0, 3.0], dtype=jnp.float64), tx_array
    )
    rx = TransceiverPlacement(
        "rx0", jnp.asarray([-4.0, 2.0, 3.0], dtype=jnp.float64), rx_array
    )
    connectivity = conditioned.mesh.connectivity
    if not isinstance(connectivity, PolygonalConnectivity):
        raise RuntimeError("Expected polygonal triangle surface connectivity.")
    scene = build_propagation_scene(
        conditioned.mesh.coordinates,
        connectivity.cell_vertices[:, :3],
        (concrete,),
        transmitters=(tx,),
        receivers=(rx,),
    )
    channel = trace_coherent_channel(
        scene,
        0,
        0,
        PathDiscoveryPlan(PathDiscoveryPolicy(max_bounces=1, max_paths=8, num_rays=24)),
        FermatStationPlan(derivative_mode="implicit-fermat"),
        CoherentFieldReplayPlan(28.0e9),
    )
    valid_paths = int(jnp.sum(channel.valid_mask))
    if valid_paths < 1:
        raise RuntimeError("Expected at least one valid coherent propagation path.")

    # 3. Coherent FMCW radar echo synthesis and RF front-end chain.
    waveform = FMCWWaveform(
        carrier_frequency_hz=28.0e9,
        bandwidth_hz=120.0e6,
        duration_s=20.0e-6,
        ramp_kind="up",
        amplitude=1.0e4,
    )
    timeline = RadarTimelinePlan(kind="fixed-prf", num_pulses=16, prf_hz=5.0e3)
    synth = RadarEchoSynthesisPlan(
        timeline, domain="dechirped", sample_rate_hz=3.2e6, num_samples=64
    )
    echo = synth.synthesize_from_paths(waveform, channel)
    peak_echo = float(jnp.max(jnp.abs(echo.baseband)))
    rf_chain = RFFrontEndChainPlan(
        (
            ThermalNoiseStage(temperature_k=290.0, noise_figure_db=3.0),
            ADCQuantizerStage(
                bits=12, full_scale=max(peak_echo * 2.0, 1.0), straight_through=True
            ),
        )
    )
    rf_key, doa_key = jax.random.split(key)
    rf_out = rf_chain.apply(echo.baseband, echo.signal_description, key=rf_key)

    # 4. Device-sparse range-Doppler CFAR detection and MUSIC DOA estimation.
    rd_spectrum = jnp.fft.fft2(rf_out.signal[0])
    rd_power = jnp.abs(rd_spectrum) ** 2
    cfar_doppler = CFARPlan(
        variant="ca",
        guard_cells=1,
        training_cells=4,
        false_alarm_rate=1.0e-3,
        boundary="circular",
    )
    cfar_range = CFARPlan(
        variant="os",
        guard_cells=1,
        training_cells=6,
        false_alarm_rate=1.0e-3,
        boundary="circular",
    )
    detections = RangeDopplerCFARCascadePlan(
        cfar_doppler, cfar_range, max_detections=16
    ).detect(rd_power, input_is_power=True)
    if int(detections.valid_count) < 1:
        raise RuntimeError("Expected at least one CFAR range-Doppler detection.")

    true_angle_rad = 0.25
    steering = ula_steering_matrix(jnp.asarray([true_angle_rad], dtype=jnp.float64), 6)
    k_sig, k_noise = jax.random.split(doa_key)
    symbols = (
        jax.random.normal(k_sig, (1, 32), dtype=jnp.float64)
        + 1.0j * jax.random.normal(k_sig, (1, 32), dtype=jnp.float64)
    ) / jnp.sqrt(2.0)
    noise = (
        0.05
        * (
            jax.random.normal(k_noise, (6, 32), dtype=jnp.float64)
            + 1.0j * jax.random.normal(k_noise, (6, 32), dtype=jnp.float64)
        )
        / jnp.sqrt(2.0)
    )
    snapshots = steering @ symbols + noise
    cov = sample_covariance_matrix(snapshots, forward_backward=True)
    angle_grid = jnp.linspace(-0.8, 0.8, 81, dtype=jnp.float64)
    doa_res = SpatialSpectrumPlan(method="music", num_sources=1, max_sources=1).estimate(
        covariance=cov, angles_rad=angle_grid
    )
    estimated_angle_rad = float(doa_res.azimuths_rad[0])

    # 5. Monostatic SAR backprojection forward and adjoint focus check.
    aperture_x = jnp.linspace(-4.0, 4.0, 8, dtype=jnp.float64)
    tx_positions = jnp.stack(
        [
            aperture_x,
            jnp.full_like(aperture_x, -80.0),
            jnp.full_like(aperture_x, 30.0),
        ],
        axis=-1,
    )
    sar_freqs = jnp.linspace(9.8e9, 10.2e9, 8, dtype=jnp.float64)
    grid_axis = jnp.linspace(-1.5, 1.5, 5, dtype=jnp.float64)
    gx, gy = jnp.meshgrid(grid_axis, grid_axis, indexing="ij")
    pixels = jnp.stack([gx, gy, jnp.zeros_like(gx)], axis=-1)
    sar_plan = SARBackprojectionPlan(
        SARAcquisitionContract(
            tx_positions=tx_positions,
            frequencies_hz=sar_freqs,
            pixel_coordinates=pixels,
        ),
        SARBackprojectionPolicy(route="direct-fp64"),
    )
    scene_reflectivity = jnp.zeros((5, 5), dtype=jnp.complex128).at[2, 2].set(1.0 + 0.0j)
    phase_history = sar_plan.forward(scene_reflectivity)
    focused = sar_plan.adjoint(phase_history)
    peak_flat = int(jnp.argmax(jnp.abs(focused)))
    peak_rc = (peak_flat // 5, peak_flat % 5)
    if peak_rc != (2, 2):
        raise RuntimeError(f"Expected SAR focus peak at (2, 2), got {peak_rc}.")

    # 6. Binary LLR parity-check decoding (Hamming (7, 4) layered BP).
    h_matrix = jnp.asarray(
        [
            [1, 0, 1, 0, 1, 0, 1],
            [0, 1, 1, 0, 0, 1, 1],
            [0, 0, 0, 1, 1, 1, 1],
        ],
        dtype=jnp.int32,
    )
    parity_graph = parity_graph_from_matrix(h_matrix)
    prepared_bp = prepare_llr_belief_propagation(
        parity_graph,
        LLRBeliefPropagationPlan(
            rule="boxplus-tanh", schedule="layered", max_iterations=12
        ),
    )
    noisy_llrs = jnp.asarray([4.0, 4.0, -1.5, 4.0, 4.0, 4.0, 4.0], dtype=jnp.float64)
    decoded = run_llr_belief_propagation(prepared_bp, noisy_llrs)
    if not bool(decoded.syndrome_satisfied) or int(jnp.sum(decoded.hard_bits)) != 0:
        raise RuntimeError("LLR belief propagation failed to recover the codeword.")

    print(
        json.dumps(
            {
                "conditioned_faces": int(cond_evidence.conditioned_face_count),
                "valid_em_paths": valid_paths,
                "echo_shape": list(echo.baseband.shape),
                "cfar_detections": int(detections.valid_count),
                "music_doa_error_rad": abs(estimated_angle_rad - true_angle_rad),
                "sar_peak_rc": list(peak_rc),
                "bp_iterations_used": int(decoded.iterations_used),
                "bp_syndrome_satisfied": bool(decoded.syndrome_satisfied),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
