#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Installed-wheel public typing contracts for Waves 1-8 RF, sensing, coding, and pipelines."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, assert_type

import jax
import jax.numpy as jnp
from jax import Array

from phydrax import SpatialCoordinateContract
from phydrax.acoustics import (
    AcousticImpulseResponseResult,
    AcousticRayTracingPlan,
    AcousticSurfaceMaterial,
    iso9613_air_attenuation_np_m,
    trace_acoustic_impulse_response,
)
from phydrax.applications.marine_dynamics import (
    ChoppyOceanSurfaceState,
    JONSWAPWaveSpectrum,
    LinearOceanSurfaceState,
    MitsuyasuGodaSpreading,
    NonlinearOceanSurfacePlan,
    OceanWaveTileSpec,
    PreparedNonlinearOceanSurface,
    PreparedSecondOrderBoundWaves,
    RigidBodySeakeepingPlan,
    RigidBodySeakeepingStepResult,
    RigidBodySeakeepingTrajectoryResult,
    SecondOrderOceanSurfaceState,
)
from phydrax.applications.rf import (
    CognitiveRadarJammerGamePlan,
    MultiTTINetworkResult,
    MultiTTISchedulerPlan,
    OuterLoopLinkAdaptationState,
    PHYAbstractionModel,
    RadarJammerMinimaxResult,
    run_multi_tti_network_loop,
    solve_radar_jammer_minimax,
    step_olla,
)
from phydrax.backends import BackendAvailability
from phydrax.combinatorial import (
    ContiguousPartitionSpace,
    ExactContiguousPartition,
    HybridRidingPeaks,
    IncrementalGramState,
    initialize_incremental_gram,
    LinearCombinatorialProblem,
    OrthogonalityPairingPlan,
    OrthogonalityPairingResult,
    perturbed_combinatorial_solution,
    PerturbedCombinatorialPolicy,
    SinkhornAssignmentPlan,
    SinkhornAssignmentResult,
    solve_combinatorial,
    solve_sinkhorn_assignment,
    update_dirty_rows,
)
from phydrax.electromagnetics.propagation import (
    AntennaPattern,
    ArbitraryAntennaArray,
    build_propagation_scene,
    builtin_itu_rf_material,
    CalibrationParameterSpec,
    CanopyVegetationMaterial,
    CoherentChannelPaths,
    CoherentFieldReplayPlan,
    compute_radio_map,
    concat_channel_paths,
    evaluate_fresnel_slab,
    evaluate_physical_optics_triangle,
    evaluate_utd_edge_diffraction,
    FresnelSlabCoefficients,
    ITUMaterialName,
    MaterialGroupMapping,
    MeshRadioMapSupport,
    PhysicalOpticsResult,
    PlanarAntennaArray,
    PlanarRadioMapGrid,
    ProgrammableMetasurface,
    PropagationScene,
    RadioMapPlan,
    RadioMapResult,
    RayBulkCalibrationPlan,
    replay_coherent_paths,
    RFMaterialSpec,
    solve_sensing_rcs_paths,
    trace_coherent_channel,
    TransceiverPlacement,
    UTDDiffractionResult,
    VirtualMIMOArray,
)
from phydrax.execution import (
    BlockSizingObjective,
    BlockSizingPlan,
    BufferAddressContract,
    CompiledPipelinePlan,
    ConnectionCopyMode,
    execute_compiled_pipeline,
    negotiate_port_copy_mode,
    PIPELINE_ARENA_TIERS,
    PipelineArenaTier,
    PipelineBufferPlan,
    PipelineEdgeSpec,
    PipelineStageSpec,
    PipelineStepEvidence,
    plan_execution_block_size,
    prepare_compiled_pipeline,
    PreparedCompiledPipeline,
    resolve_pipeline_buffer_plan,
    ResourceRequest,
    StageBufferRequirement,
    StageResourceModel,
)
from phydrax.export import (
    admit_export_dtypes,
    ComplexBoundaryAdapter,
    ComplexBoundaryMetadata,
    export_stablehlo_module,
    ExportTensorSpec,
    IREEExportPolicy,
    IREERuntimeDriver,
    IREETargetBackend,
    load_tensorrt,
    PrecisionEvidenceEnvelope,
    prepare_tensorrt_mlir,
    PreparedTensorRTProgram,
    rewrite_custom_calls_to_opaque_plugins,
    save_tensorrt,
    tensorrt_availability,
    TensorRTExecutable,
    TensorRTExportPolicy,
    TensorRTExportResult,
    TensorRTPluginBinding,
    wrap_complex_boundary,
)
from phydrax.geometry import (
    BVHMobilityPlan,
    BVHMobilityPolicy,
    BVHMobilityResult,
    coarsen_surface_hash,
    condition_surface_for_wave_propagation,
    decode_octahedral_morton_hash,
    discover_wave_paths,
    encode_octahedral_morton_hash,
    encode_surface_class_hash,
    extract_wedge_topology,
    FermatStationPlan,
    fibonacci_sphere_directions,
    FrameTransformTimeline,
    intersect_triangle_rays,
    MeshConditioningEvidence,
    MeshConditioningPolicy,
    PathCandidateTopology,
    PathDiscoveryPlan,
    PathDiscoveryPolicy,
    plan_bvh_rrt_trajectories,
    prepare_triangle_ray_query,
    PreparedSceneQuery,
    PreparedTriangleRayQuery,
    refine_fermat_paths,
    RefinedWavePaths,
    SceneActorVelocities,
    SpatialSurfaceHashConfig,
    SurfaceHashClass,
    SurfaceModel,
    trajectories_to_frame_timelines,
    TriangleRayIntersectionResult,
    TriangleRayQueryPlan,
    WedgeExtractionEvidence,
    WedgeExtractionPolicy,
    WedgeTopology,
)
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
from phydrax.interchange import (
    AdapterReport,
    citygml_surface_to_itu_material,
    CPHDChannelData,
    CPHDRecord,
    decode_cphd_bytes,
    encode_cphd_bytes,
    encode_usd_rf_usda,
    ExternalTransportNegotiationPolicy,
    ExternalTransportSelection,
    MitsubaRadioMaterial,
    MitsubaSceneDocument,
    MitsubaShapeEntry,
    MitsubaTransform,
    negotiate_external_transport,
    parquet_pyarrow_availability,
    ParquetTableRecord,
    PublicationReceipt,
    QualifiedGeospatialGrid,
    read_citygml_buildings,
    read_cphd,
    read_geojson_buildings,
    read_mitsuba_scene,
    read_osm_xml_buildings,
    read_parquet_table,
    read_sigmf,
    read_usd_rf_scene,
    SigMFAnnotation,
    SigMFCapture,
    SigMFRecord,
    UrbanBoundingWindow,
    UrbanBuildingFootprint,
    UrbanSceneBuilderPlan,
    UrbanSceneBuilderPolicy,
    UrbanSceneBuildResult,
    UrbanSceneDocument,
    UsdRFGeoreference,
    UsdRFMeshPrim,
    UsdRFSceneDocument,
    write_cphd,
    write_mitsuba_scene,
    write_parquet_table,
    write_sigmf,
    write_usd_rf_scene,
)
from phydrax.linalg import (
    CovarianceShrinkagePlan,
    CovarianceShrinkageResult,
    shrink_covariance,
)
from phydrax.optim import (
    AlphaFairAllocationPlan,
    AlphaFairAllocationResult,
    solve_alpha_fair_allocation,
    solve_wmmse_beamforming,
    WMMSEBeamformingPlan,
    WMMSEBeamformingResult,
)
from phydrax.pgm import (
    BinaryTrellisSpec,
    build_quasi_cyclic_parity_graph,
    convolutional_trellis,
    CRCSCLPolarPlan,
    DiscreteVariableGroup,
    EvenParityFactorGroup,
    ExpectationPropagationPlan,
    ExpectationPropagationResult,
    FastSSCPolarPlan,
    ImplicitLLRBeliefPropagationResult,
    IterativeTurboPlan,
    IterativeTurboResult,
    LLRBeliefPropagationPlan,
    LLRBeliefPropagationResult,
    MMSEPICPlan,
    MMSEPICResult,
    parity_graph_from_matrix,
    ParityCheckGraph,
    polar_code_from_bhattacharyya,
    polar_encode,
    PolarBeliefPropagationPlan,
    PolarCodeSpec,
    PolarDecodeResult,
    prepare_llr_belief_propagation,
    PreparedLLRBeliefPropagation,
    QuasiCyclicLiftingSpec,
    run_implicit_llr_belief_propagation,
    run_llr_belief_propagation,
    TrellisBCJRPlan,
    TrellisBCJRResult,
    TrellisViterbiPlan,
    TrellisViterbiResult,
    VariableSelection,
    WeightedLLRBeliefPropagation,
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
    window_enbw,
)
from phydrax.stochastic import (
    BinaryErasureChannel,
    BinarySymmetricChannel,
    BinaryZChannel,
    ClusteredDelayLineChannel,
    DiscreteMemorylessChannel,
    exponential_correlation_matrix,
    FadingEnvelopeLaw,
    JakesDopplerProcess,
    KroneckerSpatialCorrelation,
    RadarClutterLaw,
    SwerlingRCSLaw,
    TappedDelayLineChannel,
)
from phydrax.typing import PRNGKey
from phydrax.units import UnitDefinition
from phydrax.uq import (
    GaussianMixturePHDPlan,
    GMPhdExtraction,
    GMPhdState,
    IMMFilterPlan,
    IMMFilterResult,
    IMMFilterState,
    JPDAStepResult,
    JPDATrackerPlan,
    JPDATrackerState,
    KinematicModeSpec,
    label_tracks_hungarian,
    PosteriorProblem,
)


def geometry_and_propagation_installed(
    surface: SurfaceModel,
    vertices: Array,
    triangles: Array,
    vec3: Array,
    mat_ids: Array,
    scene_query: PreparedSceneQuery,
    key: PRNGKey,
) -> None:
    ray_plan = TriangleRayQueryPlan(
        vertices,
        triangles,
        acceleration="bvh",
        precision_mode="fp64-refined",
        hit_mode="closest",
    )
    prepared_ray = prepare_triangle_ray_query(ray_plan)
    assert_type(prepared_ray, PreparedTriangleRayQuery)
    assert_type(
        intersect_triangle_rays(prepared_ray, vertices, vertices),
        TriangleRayIntersectionResult,
    )
    assert_type(
        SceneActorVelocities(vertices, vertices, vertices).linear_velocities, Array
    )

    cond_surface, cond_ev = condition_surface_for_wave_propagation(
        surface, MeshConditioningPolicy(enforce_manifold_shell=True)
    )
    assert_type(cond_surface, SurfaceModel)
    assert_type(cond_ev, MeshConditioningEvidence)

    wedges, wedge_ev = extract_wedge_topology(
        vertices, triangles, policy=WedgeExtractionPolicy(include_free_edges=True)
    )
    assert_type(wedges, WedgeTopology)
    assert_type(wedge_ev, WedgeExtractionEvidence)

    hash_cfg = SpatialSurfaceHashConfig()
    keys = encode_octahedral_morton_hash(vec3, vec3, config=hash_cfg)
    assert_type(keys, Array)
    dec_lat, dec_lon = decode_octahedral_morton_hash(keys, config=hash_cfg)
    assert_type(dec_lat, Array)
    assert_type(dec_lon, Array)
    assert_type(coarsen_surface_hash(keys, 4, config=hash_cfg), Array)
    assert_type(
        encode_surface_class_hash(SurfaceHashClass.TERRAIN, config=hash_cfg), Array
    )

    assert_type(fibonacci_sphere_directions(32), Array)
    cand = discover_wave_paths(
        prepared_ray, vec3, vec3, PathDiscoveryPlan(PathDiscoveryPolicy()), wedges=wedges
    )
    assert_type(cand, PathCandidateTopology)
    refined = refine_fermat_paths(
        cand, prepared_ray, vec3, vec3, FermatStationPlan(), wedges=wedges
    )
    assert_type(refined, RefinedWavePaths)

    mob_res = plan_bvh_rrt_trajectories(
        BVHMobilityPlan(scene_query, BVHMobilityPolicy("outdoor-3d")),
        vertices,
        vertices,
        key,
    )
    assert_type(mob_res, BVHMobilityResult)
    assert_type(
        trajectories_to_frame_timelines(mob_res), tuple[FrameTransformTimeline, ...]
    )

    mat = builtin_itu_rf_material("concrete")
    assert_type(mat, RFMaterialSpec)
    assert_type(evaluate_fresnel_slab(mat, 28.0e9, 0.8), FresnelSlabCoefficients)
    assert_type(CanopyVegetationMaterial().excess_attenuation_db(5.0, 3.5e9), Array)
    assert_type(
        evaluate_utd_edge_diffraction(vec3, vec3, vec3, vec3, 1.5, 2.0, 3.0, 28.0e9),
        UTDDiffractionResult,
    )
    assert_type(
        evaluate_physical_optics_triangle(
            vec3, vec3, vec3, vec3, vec3, 28.0e9, material=mat
        ),
        PhysicalOpticsResult,
    )

    pat = AntennaPattern("tr38901")
    upa = PlanarAntennaArray(num_rows=2, num_cols=2, pattern=pat)
    arb = ArbitraryAntennaArray(vertices, pattern=pat)
    assert_type(VirtualMIMOArray(upa, arb).evaluate_element_vectors(vec3, 28.0e9), Array)
    ris = ProgrammableMetasurface(
        vec3, num_cells_u=2, num_cells_v=2, cell_spacing_u_m=0.01, cell_spacing_v_m=0.01
    )
    tx = TransceiverPlacement("tx0", vec3, upa)
    rx = TransceiverPlacement("rx0", vec3, arb)
    scene = build_propagation_scene(
        vertices,
        triangles,
        (mat,),
        mat_ids,
        metasurfaces=(ris,),
        transmitters=(tx,),
        receivers=(rx,),
    )
    assert_type(scene, PropagationScene)
    replay_plan = CoherentFieldReplayPlan(28.0e9)
    ch = replay_coherent_paths(scene, refined, 0, 0, replay_plan)
    assert_type(ch, CoherentChannelPaths)
    assert_type(
        trace_coherent_channel(
            scene, 0, 0, PathDiscoveryPlan(), FermatStationPlan(), replay_plan
        ),
        CoherentChannelPaths,
    )
    rcs = solve_sensing_rcs_paths(
        vertices, triangles, tx, rx, 28.0e9, target_material=mat
    )
    assert_type(concat_channel_paths(ch, rcs), CoherentChannelPaths)

    grid = PlanarRadioMapGrid(vec3, size_xy=(10.0, 10.0), cell_size_m=(2.0, 2.0))
    mesh_sup = MeshRadioMapSupport(vertices, triangles)
    assert_type(compute_radio_map(scene, RadioMapPlan(grid, 28.0e9)), RadioMapResult)
    assert_type(compute_radio_map(scene, RadioMapPlan(mesh_sup, 28.0e9)), RadioMapResult)

    cal = RayBulkCalibrationPlan(scene, (refined,), ((0, 0),), replay_plan)
    assert_type(cal.group_mapping, MaterialGroupMapping)
    params = cal.initial_parameters()
    assert_type(params, CalibrationParameterSpec)
    assert_type(cal.build_posterior_problem(vec3), PosteriorProblem)

    a_res = trace_acoustic_impulse_response(
        prepared_ray,
        (AcousticSurfaceMaterial(),),
        mat_ids,
        vec3,
        vec3,
        AcousticRayTracingPlan(),
    )
    assert_type(a_res, AcousticImpulseResponseResult)
    assert_type(iso9613_air_attenuation_np_m(1000.0), Array)


def signal_sensing_sar_tracking_installed(
    arr1d: Array,
    arr2d: Array,
    arr3d: Array,
    mask1d: Array,
    paths: CoherentChannelPaths,
    contract: SpatialCoordinateContract,
    speed_unit: UnitDefinition,
    key: PRNGKey,
) -> None:
    shrunk = CovarianceShrinkagePlan(method="oas", compute_cholesky=True).evaluate(
        arr2d, 8
    )
    assert_type(shrunk, CovarianceShrinkageResult)
    assert_type(shrink_covariance(arr2d, 8, method="rblw"), CovarianceShrinkageResult)

    w_bh = blackman_harris_window(32, normalization="coherent-gain")
    w_cheb = dolph_chebyshev_window(32, 60.0)
    w_tay = taylor_window(32, nbar=4, sidelobe_db=30.0)
    assert_type(normalize_window(w_tay, "unit-energy"), Array)
    assert_type(window_enbw(w_cheb), Array)
    assert_type(analytic_signal(arr1d), Array)
    assert_type(nco_mix(arr1d, 1.0e6, 10.0e6), Array)
    assert_type(sample_covariance_matrix(arr2d, forward_backward=True), Array)
    assert_type(
        STFTPlan(w_bh, 8, fft_size=32, complex_input=True).transform(arr1d), Array
    )

    rkhs_prep = prepare_rkhs_spectral(
        RKHSSpectralPlan((32,), grid_shape=(64,), max_atoms=4)
    )
    assert_type(rkhs_prep, PreparedRKHSSpectral)
    assert_type(estimate_rkhs_spectrum(rkhs_prep, arr1d), RKHSSpectralResult)

    pc_prep = prepare_pulse_compression(PulseCompressionPlan(), arr1d)
    assert_type(pc_prep, PreparedPulseCompression)
    assert_type(pc_prep.apply(arr1d), PulseCompressionResult)
    assert_type(design_spectral_weighting_fir(arr1d, filter_length=32), Array)
    assert_type(ambiguity_function(arr1d, arr1d, arr1d, sample_rate_hz=1.0), Array)

    grid = OFDMResourceGrid(16, 120.0e3, 4, cyclic_prefix_length=4)
    ofdm = OFDMPlan(grid)
    assert_type(ofdm_modulate(ofdm, arr2d), Array)
    assert_type(ofdm_demodulate(ofdm, arr1d), Array)
    est = OFDMChannelEstimatorPlan(grid, delay_filter=DelayDomainTukeyFilter(16))
    assert_type(est.estimate(arr2d), OFDMChannelEstimateResult)

    const = Constellation("qam", 4)
    assert_type(ModulationMapperPlan(const).map_bits(arr1d), Array)
    assert_type(SoftDemapperPlan(const, mode="exact-app").demap(arr1d, 0.1), Array)

    lfm = LFMWaveform(
        carrier_frequency_hz=10.0e9, bandwidth_hz=20.0e6, duration_s=10.0e-6
    )
    fmcw = FMCWWaveform(
        carrier_frequency_hz=77.0e9, bandwidth_hz=150.0e6, duration_s=40.0e-6
    )
    pc_wf = PhaseCodeWaveform(
        carrier_frequency_hz=10.0e9, chip_duration_s=1.0e-6, family="barker", length=13
    )
    sfm = SteppedFMWaveform(
        carrier_frequency_hz=24.0e9,
        frequency_step_hz=1.0e6,
        num_steps=16,
        step_duration_s=1.0e-6,
    )
    ofdm_wf = OFDMRadarWaveform(grid, arr2d, carrier_frequency_hz=28.0e9)
    pmcw = PMCWWaveform.from_m_sequence(
        5, carrier_frequency_hz=79.0e9, chip_rate_hz=100.0e6
    )
    sampled = SampledWaveform(arr1d, carrier_frequency_hz=5.0e9, sample_rate_hz=1.0e6)
    assert_type(phase_code_sequence("zadoff-chu", 13), Array)
    assert_type(lfm.sample_envelope(arr1d), Array)
    assert_type(pc_wf.sample_envelope(arr1d), Array)
    assert_type(sfm.step_frequencies_hz, Array)
    assert_type(ofdm_wf.time_domain_frame(), Array)
    assert_type(pmcw.sample_envelope(arr1d), Array)
    assert_type(sampled.sample_envelope(arr1d), Array)

    tl = RadarTimelinePlan(kind="fixed-prf", num_pulses=16, prf_hz=1.0e4)
    synth = RadarEchoSynthesisPlan(tl, domain="dechirped", sample_rate_hz=4.0e6)
    echo = synth.synthesize_from_paths(fmcw, paths)
    assert_type(echo, RadarEchoResult)
    acq = fmcw_acquisition_from_waveform(fmcw, 4.0e6, arr2d, contract, timeline=tl)
    assert_type(acq, FMCWAcquisition)
    assert_type(
        FMCWTransformPlan(
            acq, 32, 16, propagation_speed=3.0e8, propagation_speed_unit=speed_unit
        ).evaluate(arr3d),
        FMCWTransformResult,
    )

    rf_chain = RFFrontEndChainPlan(
        (
            STCStage(),
            ThermalNoiseStage(),
            OscillatorPhaseNoiseStage(model="wiener", linewidth_hz=50.0),
            AnalogFilterStage(
                kind="butterworth", order=4, cutoff_hz=1.0e6, sample_rate_hz=4.0e6
            ),
            AmplifierNonlinearityStage(model="rapp"),
            IQImbalanceStage(),
            DCOffsetStage(),
            ADCQuantizerStage(bits=12, straight_through=True),
        )
    )
    assert_type(
        rf_chain.apply(echo.baseband, SignalDescription(sample_rate_hz=4.0e6), key=key),
        RFFrontEndResult,
    )

    cfar = CFARPlan(variant="os", guard_cells=2, training_cells=8)
    assert_type(
        RangeDopplerCFARCascadePlan(cfar, cfar).detect(arr2d, input_is_power=True),
        SparseDetectionTable,
    )
    assert_type(MTIClutterPlan().apply(arr3d), MTIClutterResult)
    assert_type(space_time_steering_vector(0.1, 0.2, 4, 4), Array)
    assert_type(STAPPlan().solve(arr1d, covariance=arr2d), STAPResult)
    assert_type(
        VirtualMIMOPlan(tx_positions=arr2d, rx_positions=arr2d).deinterleave_tdm(arr3d),
        Array,
    )
    assert_type(ula_steering_matrix(arr1d, 8), Array)
    assert_type(ura_steering_matrix(arr1d, arr1d, 4, 4), Array)
    assert_type(estimate_source_count_eft(arr1d, 32), EFTSourceCountResult)
    assert_type(prepare_mvdr(arr2d, sample_count=32), PreparedMVDR)
    assert_type(
        SpatialSpectrumPlan(method="music", num_sources=2).estimate(
            covariance=arr2d, angles_rad=arr1d
        ),
        SpatialSpectrumResult,
    )
    assert_type(
        MaskedDBSCANPlan(eps=0.2).cluster(arr2d, valid_mask=mask1d), MaskedDBSCANResult
    )

    sar_contract = SARAcquisitionContract(
        tx_positions=arr2d, frequencies_hz=arr1d, pixel_coordinates=arr3d
    )
    bp = SARBackprojectionPlan(
        sar_contract, SARBackprojectionPolicy(route="block-taylor-two-leg")
    )
    assert_type(bp.evidence, SARBackprojectionEvidence)
    assert_type(bp.forward(arr2d), Array)
    assert_type(bp.adjoint(arr2d), Array)
    assert_type(SARImageAccumulator.empty((8, 8)).add(arr2d, 1), SARImageAccumulator)
    assert_type(
        PolarFormatSARPlan(
            tx_positions=arr2d,
            frequencies_hz=arr1d,
            image_shape=(8, 8),
            pixel_spacing_m=(0.25, 0.25),
        ).adjoint(arr2d),
        Array,
    )
    assert_type(
        RangeMigrationSARPlan(
            num_pulses=8,
            aperture_spacing_m=0.5,
            reference_range_m=500.0,
            frequencies_hz=arr1d,
            image_shape=(8, 8),
            pixel_spacing_m=(0.25, 0.25),
        ).adjoint(arr2d),
        Array,
    )
    assert_type(PhaseGradientAutofocusPlan().focus(arr2d), PhaseGradientAutofocusResult)
    assert_type(regularized_sar_objective(bp.forward, arr2d), Callable[[Array], Array])

    assert_type(SwerlingRCSLaw(case=1).sample(key, (4,)), Array)
    assert_type(RadarClutterLaw(kind="k-distribution").sample(key, (4,)), Array)
    assert_type(
        FadingEnvelopeLaw(kind="rician", k_factor=2.0).sample_complex(key, (4,)), Array
    )
    assert_type(JakesDopplerProcess(max_doppler_hz=50.0).sample(key, arr1d), Array)
    corr = exponential_correlation_matrix(4, 0.5)
    assert_type(KroneckerSpatialCorrelation(corr, corr).sample(key), Array)
    assert_type(
        TappedDelayLineChannel(delays_s=arr1d, powers_linear=arr1d).sample_taps(
            key, arr1d
        ),
        Array,
    )
    assert_type(
        ClusteredDelayLineChannel(
            delays_s=arr1d,
            powers_linear=arr1d,
            aod_azimuth_rad=arr1d,
            aoa_azimuth_rad=arr1d,
        ).sample_mimo_taps(key, arr2d, arr2d, arr1d),
        Array,
    )
    assert_type(BinarySymmetricChannel(0.05).sample(key, arr1d), Array)
    assert_type(BinaryZChannel(0.05).sample(key, arr1d), Array)
    assert_type(BinaryErasureChannel(0.1).sample(key, arr1d), Array)
    assert_type(DiscreteMemorylessChannel(arr2d).sample(key, arr1d), Array)

    imm = IMMFilterPlan(models=(KinematicModeSpec("cv"), KinematicModeSpec("ctrv")))
    imm_state = imm.initialize(arr1d, arr2d)
    assert_type(imm_state, IMMFilterState)
    assert_type(imm.filter(imm_state, arr2d, 0.1), IMMFilterResult)

    jpda = JPDATrackerPlan(
        transition_matrix=arr2d,
        process_covariance=arr2d,
        observation_matrix=arr2d,
        observation_covariance=arr2d,
    )
    jpda_state = jpda.initialize(arr2d, arr3d)
    assert_type(jpda_state, JPDATrackerState)
    assert_type(jpda.step(jpda_state, arr2d), JPDAStepResult)

    phd = GaussianMixturePHDPlan(
        transition_matrix=arr2d,
        process_covariance=arr2d,
        observation_matrix=arr2d,
        observation_covariance=arr2d,
        birth_weights=arr1d,
        birth_means=arr2d,
        birth_covariances=arr3d,
    )
    phd_state = phd.empty_state()
    assert_type(phd_state, GMPhdState)
    assert_type(phd.extract_targets(phd_state), GMPhdExtraction)
    assert_type(
        label_tracks_hungarian(arr2d, mask1d, arr1d, arr2d, mask1d),
        tuple[Array, Array, Array],
    )


def coding_allocation_pipelines_interchange_installed(
    arr1d: Array,
    arr2d: Array,
    arr3d: Array,
    path: Path,
    trusted_root: Path,
    dem: QualifiedGeospatialGrid,
    key: PRNGKey,
) -> None:
    bits = DiscreteVariableGroup("b", shape=(4,), num_states=2)
    assert_type(
        EvenParityFactorGroup((VariableSelection.all(bits),)), EvenParityFactorGroup
    )
    qc_graph = build_quasi_cyclic_parity_graph(
        QuasiCyclicLiftingSpec(jnp.zeros((2, 4), dtype=jnp.int32), 2)
    )
    assert_type(qc_graph, ParityCheckGraph)
    pgraph = parity_graph_from_matrix(jnp.ones((2, 4), dtype=jnp.int32))
    prep_bp = prepare_llr_belief_propagation(
        pgraph, LLRBeliefPropagationPlan(schedule="layered")
    )
    assert_type(prep_bp, PreparedLLRBeliefPropagation)
    assert_type(run_llr_belief_propagation(prep_bp, arr1d), LLRBeliefPropagationResult)
    assert_type(WeightedLLRBeliefPropagation(prep_bp)(arr1d), LLRBeliefPropagationResult)
    assert_type(
        run_implicit_llr_belief_propagation(prep_bp, arr1d),
        ImplicitLLRBeliefPropagationResult,
    )

    pspec = polar_code_from_bhattacharyya(8, 4)
    assert_type(pspec, PolarCodeSpec)
    assert_type(polar_encode(pspec, jnp.zeros((4,), dtype=jnp.int32)), Array)
    assert_type(PolarBeliefPropagationPlan(pspec).decode(arr1d), PolarDecodeResult)
    assert_type(FastSSCPolarPlan(pspec).decode(arr1d), PolarDecodeResult)
    assert_type(CRCSCLPolarPlan(pspec, list_size=4).decode(arr1d), PolarDecodeResult)

    trellis = convolutional_trellis((0o7, 0o5))
    assert_type(trellis, BinaryTrellisSpec)
    bcjr = TrellisBCJRPlan(trellis)
    assert_type(bcjr.decode(arr2d), TrellisBCJRResult)
    assert_type(TrellisViterbiPlan(trellis).decode(arr2d), TrellisViterbiResult)
    component = TrellisBCJRPlan(
        convolutional_trellis((0o7, 0o5), feedback=0o7, terminated=False)
    )
    assert_type(
        IterativeTurboPlan(component, component, jnp.arange(4, dtype=jnp.int32)).decode(
            arr1d, arr1d, arr1d
        ),
        IterativeTurboResult,
    )

    assert_type(
        ExpectationPropagationPlan().solve(
            arr2d, arr1d, 0.1, support=jnp.asarray([-1.0, 1.0])
        ),
        ExpectationPropagationResult,
    )
    assert_type(MMSEPICPlan().solve(arr2d, arr1d, 0.1), MMSEPICResult)

    part_problem = LinearCombinatorialProblem(ContiguousPartitionSpace(3, 6), arr2d)
    solve_combinatorial(part_problem, ExactContiguousPartition())
    solve_combinatorial(part_problem, HybridRidingPeaks())
    gram = initialize_incremental_gram(arr2d)
    assert_type(gram, IncrementalGramState)
    gram2 = update_dirty_rows(gram, jnp.asarray([0], dtype=jnp.int32), arr2d[:1])
    assert_type(OrthogonalityPairingPlan().pair(gram2), OrthogonalityPairingResult)
    assert_type(
        solve_sinkhorn_assignment(SinkhornAssignmentPlan(), arr2d),
        SinkhornAssignmentResult,
    )
    perturbed_combinatorial_solution(
        part_problem,
        ExactContiguousPartition(),
        key,
        policy=PerturbedCombinatorialPolicy(),
    )

    assert_type(
        solve_alpha_fair_allocation(AlphaFairAllocationPlan(), arr1d, 10.0),
        AlphaFairAllocationResult,
    )
    assert_type(
        solve_wmmse_beamforming(WMMSEBeamformingPlan(), arr3d, 1.0, 0.1),
        WMMSEBeamformingResult,
    )

    req = ResourceRequest(
        cpu_cores=2,
        memory_bytes=65_536,
        maximum_device_bytes=16_384,
        maximum_step_latency_ns=500_000,
    )
    assert_type(
        plan_execution_block_size(
            req, BlockSizingObjective((4, 8), (StageResourceModel("s0"),))
        ),
        BlockSizingPlan,
    )
    c_up = BufferAddressContract(
        provides_fixed_address=True, requires_fixed_address=False
    )
    c_dn = BufferAddressContract(
        provides_fixed_address=False, requires_fixed_address=True
    )
    assert_type(negotiate_port_copy_mode(c_up, c_dn), ConnectionCopyMode)
    assert_type(PIPELINE_ARENA_TIERS, tuple[PipelineArenaTier, ...])
    assert_type(
        resolve_pipeline_buffer_plan(
            (StageBufferRequirement("s0", "out", "device-tensors", 256),)
        ),
        PipelineBufferPlan,
    )
    pipe_plan = CompiledPipelinePlan(
        "pipe",
        (
            PipelineStageSpec(
                "s0", input_contract=c_dn, output_contract=c_up, fn=lambda x, _: x
            ),
            PipelineStageSpec("s1", fn=lambda x, _: x),
        ),
        (PipelineEdgeSpec("e0", "s0", "s1"),),
        execution_mode="eager-jax",
        resources=req,
    )
    pipe_prep = prepare_compiled_pipeline(pipe_plan)
    assert_type(pipe_prep, PreparedCompiledPipeline)
    outs, ev = execute_compiled_pipeline(pipe_prep, {"s0": arr1d})
    assert_type(outs, dict[str, Any])
    assert_type(ev, PipelineStepEvidence)

    backend: IREETargetBackend = "cuda"
    driver: IREERuntimeDriver = "cuda"
    iree_pol = IREEExportPolicy(target_backend=backend, runtime_driver=driver)
    assert_type(iree_pol.target_backend, IREETargetBackend)
    assert_type(tensorrt_availability(), BackendAvailability)
    x32 = jnp.ones((4,), dtype=jnp.float32)
    fn32 = lambda v: v + jnp.asarray(1.0, dtype=jnp.float32)
    exported = export_stablehlo_module(fn32, (x32,))
    assert_type(exported, jax.export.Exported)
    adapter = wrap_complex_boundary(fn32, (x32,), "split-real-imag")
    assert_type(adapter, ComplexBoundaryAdapter)
    assert_type(adapter.metadata, ComplexBoundaryMetadata)
    assert_type(
        admit_export_dtypes(
            (ExportTensorSpec("x", (4,), jnp.float32),),
            ("float32",),
            target_name="tensorrt",
        ),
        PrecisionEvidenceEnvelope,
    )
    binding = TensorRTPluginBinding(
        custom_call_target="rf_op",
        dso_path="/tmp/libop.so",
        dso_sha256="a" * 64,
        plugin_name="RfOpPlugin",
    )
    assert_type(
        rewrite_custom_calls_to_opaque_plugins(exported.mlir_module(), (binding,)), str
    )
    trt_pol = TensorRTExportPolicy(plugin_bindings=(binding,), target_sm_arch="sm_90")
    assert_type(
        prepare_tensorrt_mlir(fn32, inputs=(x32,), policy=trt_pol),
        PreparedTensorRTProgram,
    )
    assert_type(
        save_tensorrt(fn32, path, inputs=(x32,), policy=trt_pol), TensorRTExportResult
    )
    assert_type(load_tensorrt(path, trusted_manifest_sha256="0" * 64), TensorRTExecutable)

    assert_type(
        negotiate_external_transport(
            same_process=True,
            policy=ExternalTransportNegotiationPolicy(prefer_zero_copy=True),
        ),
        ExternalTransportSelection,
    )
    usd_doc = UsdRFSceneDocument(
        (UsdRFMeshPrim("/World/Wall", arr2d, arr2d, material_tag="concrete"),),
        georeference=UsdRFGeoreference(crs="EPSG:32632"),
    )
    assert_type(encode_usd_rf_usda(usd_doc), str)
    assert_type(
        read_usd_rf_scene(path, trusted_root=trusted_root),
        tuple[UsdRFSceneDocument, AdapterReport],
    )
    assert_type(
        write_usd_rf_scene(usd_doc, path), tuple[PublicationReceipt, AdapterReport]
    )

    m_doc = MitsubaSceneDocument(
        (MitsubaShapeEntry("b0", "ply", arr2d, arr2d, to_world=MitsubaTransform(arr2d)),),
        materials=(MitsubaRadioMaterial("itu_brick", itu_type="brick"),),
    )
    assert_type(
        read_mitsuba_scene(path, trusted_root=trusted_root),
        tuple[MitsubaSceneDocument, AdapterReport],
    )
    assert_type(
        write_mitsuba_scene(m_doc, path), tuple[PublicationReceipt, AdapterReport]
    )

    assert_type(citygml_surface_to_itu_material("WallSurface"), ITUMaterialName)
    u_pol = UrbanSceneBuilderPolicy(
        s2_bbox_window=UrbanBoundingWindow.from_s2_latlon_box(48.0, 11.0, 48.2, 11.2)
    )
    u_doc = UrbanSceneDocument((UrbanBuildingFootprint("b0", arr2d, height_m=12.0),))
    assert_type(
        read_geojson_buildings(path, trusted_root=trusted_root),
        tuple[UrbanSceneDocument, AdapterReport],
    )
    assert_type(
        read_citygml_buildings(path, trusted_root=trusted_root),
        tuple[UrbanSceneDocument, AdapterReport],
    )
    assert_type(
        read_osm_xml_buildings(path, trusted_root=trusted_root),
        tuple[UrbanSceneDocument, AdapterReport],
    )
    assert_type(
        UrbanSceneBuilderPlan(u_pol).build(u_doc, terrain_grid=dem), UrbanSceneBuildResult
    )

    assert_type(parquet_pyarrow_availability(), BackendAvailability)
    pq = ParquetTableRecord({"x": arr1d})
    assert_type(write_parquet_table(pq, path), tuple[PublicationReceipt, AdapterReport])
    assert_type(
        read_parquet_table(path, trusted_root=trusted_root),
        tuple[ParquetTableRecord, AdapterReport],
    )

    cphd_rec = CPHDRecord(
        (
            CPHDChannelData(
                "ch0",
                arr2d,
                tx_time_s=arr1d,
                tx_pos_m=arr2d,
                tx_vel_m_s=arr2d,
                rcv_time_s=arr1d,
                rcv_pos_m=arr2d,
                rcv_vel_m_s=arr2d,
                srp_pos_m=arr2d,
                fx1_hz=arr1d,
                fx2_hz=arr1d,
                sc0_hz=arr1d,
                scss_hz=arr1d,
            ),
        )
    )
    raw_cphd = encode_cphd_bytes(cphd_rec)
    assert_type(raw_cphd, bytes)
    assert_type(decode_cphd_bytes(raw_cphd), tuple[CPHDRecord, AdapterReport])
    assert_type(write_cphd(cphd_rec, path), tuple[PublicationReceipt, AdapterReport])
    assert_type(
        read_cphd(path, trusted_root=trusted_root), tuple[CPHDRecord, AdapterReport]
    )

    sig_rec = SigMFRecord(
        arr1d,
        "cf32_le",
        captures=(SigMFCapture(0, frequency_hz=2.4e9),),
        annotations=(SigMFAnnotation(0, sample_count=8, label="burst"),),
    )
    assert_type(
        write_sigmf(sig_rec, path),
        tuple[tuple[PublicationReceipt, PublicationReceipt], AdapterReport],
    )
    assert_type(
        read_sigmf(path, trusted_root=trusted_root), tuple[SigMFRecord, AdapterReport]
    )

    ocean_plan = NonlinearOceanSurfacePlan(
        JONSWAPWaveSpectrum(2.5, 8.0),
        MitsuyasuGodaSpreading(),
        (OceanWaveTileSpec(100.0, 16),),
    )
    ocean_prep = ocean_plan.prepare(key)
    assert_type(ocean_prep, PreparedNonlinearOceanSurface)
    assert_type(ocean_prep.evaluate_linear(0.5), LinearOceanSurfaceState)
    assert_type(ocean_prep.evaluate_choppy_eulerian(0.5), ChoppyOceanSurfaceState)
    bound = ocean_prep.prepare_second_order_bound_waves(rank=4)
    assert_type(bound, PreparedSecondOrderBoundWaves)
    assert_type(
        ocean_prep.evaluate_second_order(bound, 0.5), SecondOrderOceanSurfaceState
    )
    seakeep = RigidBodySeakeepingPlan(arr2d, arr2d, arr2d)
    assert_type(seakeep.step(arr1d, arr1d, 0.1), RigidBodySeakeepingStepResult)
    assert_type(
        seakeep.integrate(arr1d, arr1d, 0.1, 4), RigidBodySeakeepingTrajectoryResult
    )

    phy_abs = PHYAbstractionModel(kind="eesm")
    assert_type(phy_abs.effective_sinr_db(arr1d), Array)
    olla = OuterLoopLinkAdaptationState(arr1d)
    assert_type(step_olla(olla, arr1d > 0.0), OuterLoopLinkAdaptationState)
    tti_plan = MultiTTISchedulerPlan(phy_model=phy_abs, scheduler_mode="contiguous-prg")
    assert_type(
        run_multi_tti_network_loop(tti_plan, arr2d[:, :, None], key=key),
        MultiTTINetworkResult,
    )
    game_plan = CognitiveRadarJammerGamePlan()
    assert_type(
        solve_radar_jammer_minimax(game_plan, arr1d, arr1d, arr1d),
        RadarJammerMinimaxResult,
    )
