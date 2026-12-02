# Copyright © 2026 PHYDRA, Inc. All rights reserved.

"""Public typing contracts for Wave 4 EM propagation and acoustic ray tracing."""

from __future__ import annotations

from typing import assert_type

from jax import Array

from phydrax.acoustics import (
    AcousticImpulseResponseResult,
    AcousticRayTracingPlan,
    AcousticSurfaceMaterial,
    iso9613_air_attenuation_np_m,
    trace_acoustic_impulse_response,
)
from phydrax.electromagnetics.propagation import (
    antenna_pattern_from_maxwell_far_field,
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
    evaluate_diffuse_jones_matrix,
    evaluate_fresnel_slab,
    evaluate_physical_optics_triangle,
    evaluate_scattering_pattern,
    evaluate_utd_edge_diffraction,
    fresnel_transition_function,
    FresnelSlabCoefficients,
    MaterialGroupMapping,
    MeshRadioMapSupport,
    metasurface_table_from_fourier_modal,
    MetasurfaceScatteringTable,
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
    roughness_attenuation_factor,
    solve_sensing_rcs_paths,
    TabulatedAntennaPattern,
    trace_coherent_channel,
    TransceiverPlacement,
    triangle_po_phase_integral,
    UTDDiffractionResult,
    VirtualMIMOArray,
)
from phydrax.geometry import (
    FermatStationPlan,
    PathDiscoveryPlan,
    PreparedTriangleRayQuery,
    RefinedWavePaths,
)
from phydrax.solver._maxwell_far_field import MaxwellFarFieldResult
from phydrax.solver.maxwell.fourier_modal import FourierModalSolveResult
from phydrax.uq._posterior import PosteriorProblem


def wave4_propagation_contracts(
    vertices: Array,
    triangles: Array,
    vec3: Array,
    mat_ids: Array,
    refined: RefinedWavePaths,
    mesh: PreparedTriangleRayQuery,
    far_field: MaxwellFarFieldResult,
    fm_result: FourierModalSolveResult,
) -> None:
    # 1. Materials, Canopy, Fresnel, and UTD/PO.
    mat = builtin_itu_rf_material("concrete")
    assert_type(mat, RFMaterialSpec)
    slab = evaluate_fresnel_slab(mat, 28.0e9, 0.7)
    assert_type(slab, FresnelSlabCoefficients)
    assert_type(roughness_attenuation_factor(0.001, 28.0e9, 0.7), Array)
    assert_type(evaluate_scattering_pattern(mat, vec3, vec3, vec3), Array)
    assert_type(evaluate_diffuse_jones_matrix(mat, 28.0e9, vec3, vec3, vec3, 1.0), Array)

    canopy = CanopyVegetationMaterial()
    assert_type(canopy.excess_attenuation_db(5.0, 3.5e9), Array)
    assert_type(canopy.transmission_jones(5.0, 3.5e9), Array)

    assert_type(fresnel_transition_function(1.5), Array)
    utd = evaluate_utd_edge_diffraction(vec3, vec3, vec3, vec3, 1.5, 3.0, 4.0, 28.0e9)
    assert_type(utd, UTDDiffractionResult)
    assert_type(triangle_po_phase_integral(vec3, vec3, vec3, vec3), Array)
    po = evaluate_physical_optics_triangle(
        vec3, vec3, vec3, vec3, vec3, 28.0e9, material=mat
    )
    assert_type(po, PhysicalOpticsResult)

    # 2. Antennas, Arrays, and Maxwell Far-Field Multiscale Bridge.
    tab = antenna_pattern_from_maxwell_far_field(far_field, frequency_index=0)
    assert_type(tab, TabulatedAntennaPattern)
    pat = AntennaPattern("tabulated", tabulated=tab)
    assert_type(pat, AntennaPattern)
    upa = PlanarAntennaArray(num_rows=2, num_cols=2, pattern=pat)
    arb = ArbitraryAntennaArray(vertices, pattern=pat)
    virt = VirtualMIMOArray(upa, arb)
    assert_type(upa.steering_vector(vec3, 28.0e9), Array)
    assert_type(virt.evaluate_element_vectors(vec3, 28.0e9), Array)

    # 3. Programmable Metasurface & Fourier-Modal RCWA Bridge.
    table = metasurface_table_from_fourier_modal((fm_result,), [0.0], frequency_hz=10.0e9)
    assert_type(table, MetasurfaceScatteringTable)
    ris = ProgrammableMetasurface.from_scattering_table(
        table,
        vec3,
        num_cells_u=4,
        num_cells_v=4,
        cell_spacing_u_m=0.01,
        cell_spacing_v_m=0.01,
    )
    assert_type(ris, ProgrammableMetasurface)
    assert_type(ris.evaluate_po_reradiation(vec3, vec3, 10.0e9), Array)

    # 4. Scene, Coherent Replay, Sensing RCS, Radio Map, and RayBulk Calibration.
    tx = TransceiverPlacement("tx0", vec3, upa)
    rx = TransceiverPlacement("rx0", vec3, arb)
    scene = build_propagation_scene(
        vertices,
        triangles,
        (mat,),
        mat_ids,
        canopies=(canopy,),
        metasurfaces=(ris,),
        transmitters=(tx,),
        receivers=(rx,),
    )
    assert_type(scene, PropagationScene)

    replay_plan = CoherentFieldReplayPlan(28.0e9)
    ch = replay_coherent_paths(scene, refined, 0, 0, replay_plan)
    assert_type(ch, CoherentChannelPaths)
    ch2 = trace_coherent_channel(
        scene, 0, 0, PathDiscoveryPlan(), FermatStationPlan(), replay_plan
    )
    assert_type(ch2, CoherentChannelPaths)
    rcs_ch = solve_sensing_rcs_paths(
        vertices, triangles, tx, rx, 28.0e9, target_material=mat
    )
    assert_type(concat_channel_paths(ch, rcs_ch), CoherentChannelPaths)
    assert_type(ch.to_cfr(vec3), Array)
    assert_type(ch.to_taps(100.0e6, 0, 16), Array)

    grid = PlanarRadioMapGrid(vec3, size_xy=(10.0, 10.0), cell_size_m=(2.0, 2.0))
    mesh_sup = MeshRadioMapSupport(vertices, triangles)
    rm_res = compute_radio_map(scene, RadioMapPlan(grid, 28.0e9))
    assert_type(rm_res, RadioMapResult)
    assert_type(compute_radio_map(scene, RadioMapPlan(mesh_sup, 28.0e9)), RadioMapResult)

    cal_plan = RayBulkCalibrationPlan(scene, (refined,), ((0, 0),), replay_plan)
    assert_type(cal_plan.group_mapping, MaterialGroupMapping)
    params = cal_plan.initial_parameters()
    assert_type(params, CalibrationParameterSpec)
    assert_type(cal_plan.loss(params, vec3), Array)
    assert_type(cal_plan.build_posterior_problem(vec3), PosteriorProblem)

    # 5. Acoustics Ray Tracing.
    a_mat = AcousticSurfaceMaterial(absorption=0.2)
    a_plan = AcousticRayTracingPlan()
    a_res = trace_acoustic_impulse_response(mesh, (a_mat,), mat_ids, vec3, vec3, a_plan)
    assert_type(a_res, AcousticImpulseResponseResult)
    assert_type(iso9613_air_attenuation_np_m(1000.0), Array)

    # 6. Deliberate static misuse checks.
    # ty: ignore[invalid-argument-type]
    builtin_itu_rf_material("unobtainium")
    # ty: ignore[invalid-argument-type]
    CoherentFieldReplayPlan(28.0e9, utd_formulation="invalid-utd")
    # ty: ignore[invalid-argument-type]
    AntennaPattern("unknown-pattern")
    # ty: ignore[invalid-argument-type]
    AcousticRayTracingPlan(response_mode="invalid")
