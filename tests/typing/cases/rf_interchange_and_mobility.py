#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Public typing contracts for Wave 8 RF interchange, GIS, BVH mobility, and nonlinear waves."""

from __future__ import annotations

from pathlib import Path
from typing import assert_type

from jax import Array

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
from phydrax.backends import BackendAvailability
from phydrax.electromagnetics.propagation import ITUMaterialName, PropagationScene
from phydrax.geometry import (
    BVHMobilityPlan,
    BVHMobilityPolicy,
    BVHMobilityResult,
    FrameTransformTimeline,
    MobilityDomainMode,
    plan_bvh_rrt_trajectories,
    PreparedSceneQuery,
    trajectories_to_frame_timelines,
)
from phydrax.geometry.surface import SurfaceModel
from phydrax.interchange import (
    AdapterReport,
    citygml_surface_to_itu_material,
    CityGMLSurfaceKind,
    CPHDChannelData,
    CPHDRecord,
    decode_cphd_bytes,
    encode_cphd_bytes,
    encode_usd_rf_usda,
    MitsubaEndpointMetadata,
    MitsubaMeshFormat,
    MitsubaRadioMaterial,
    MitsubaSceneDocument,
    MitsubaShapeEntry,
    MitsubaTransform,
    parquet_pyarrow_availability,
    ParquetCompression,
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
    ResourceLimits,
    SigMFAnnotation,
    SigMFCapture,
    SigMFDatatype,
    SigMFRecord,
    UrbanBoundingWindow,
    UrbanBuildingFootprint,
    UrbanSceneBuilderPlan,
    UrbanSceneBuilderPolicy,
    UrbanSceneBuildResult,
    UrbanSceneDocument,
    UrbanSemanticSurface,
    UsdRFFormatKind,
    UsdRFGeoreference,
    UsdRFMeshPrim,
    UsdRFSceneDocument,
    UsdRFUpAxis,
    UsdRFVegetationInstance,
    write_cphd,
    write_mitsuba_scene,
    write_parquet_table,
    write_sigmf,
    write_usd_rf_scene,
)
from phydrax.typing import PRNGKey


def wave8_rf_interchange_and_mobility_contracts(
    path: Path,
    trusted_root: Path,
    limits: ResourceLimits,
    arr: Array,
    key: PRNGKey,
    scene_query: PreparedSceneQuery,
    dem: QualifiedGeospatialGrid,
) -> None:
    # 1. OpenUSD RF Scene Interchange.
    usd_fmt: UsdRFFormatKind = "usda"
    up_axis: UsdRFUpAxis = "Z"
    georef = UsdRFGeoreference(crs="EPSG:32632", center_lat_deg=48.1, center_lon_deg=11.5)
    mesh = UsdRFMeshPrim("/World/Wall", arr, arr, material_tag="concrete")
    veg = UsdRFVegetationInstance("/World/Trees", arr, material_hash=42)
    usd_doc = UsdRFSceneDocument(
        (mesh,), vegetation=(veg,), up_axis=up_axis, georeference=georef
    )
    assert_type(encode_usd_rf_usda(usd_doc), str)
    usd_read = read_usd_rf_scene(path, trusted_root=trusted_root, format_kind=usd_fmt)
    assert_type(usd_read, tuple[UsdRFSceneDocument, AdapterReport])
    usd_write = write_usd_rf_scene(usd_doc, path, format_kind=usd_fmt)
    assert_type(usd_write, tuple[PublicationReceipt, AdapterReport])
    assert_type(usd_doc.to_propagation_scene(), PropagationScene)

    # 2. Mitsuba 3 XML Scene Interchange.
    m_fmt: MitsubaMeshFormat = "ply"
    m_mat = MitsubaRadioMaterial(
        "itu_brick", bsdf_kind="itu-radio-material", itu_type="brick"
    )
    m_tf = MitsubaTransform(arr)
    m_shape = MitsubaShapeEntry(
        "b0", "ply", arr, arr, material_ref="itu_brick", to_world=m_tf
    )
    m_ep = MitsubaEndpointMetadata("tx0", "emitter", "point", to_world=m_tf)
    m_doc = MitsubaSceneDocument((m_shape,), materials=(m_mat,), emitters=(m_ep,))
    m_read = read_mitsuba_scene(path, trusted_root=trusted_root, limits=limits)
    assert_type(m_read, tuple[MitsubaSceneDocument, AdapterReport])
    m_write = write_mitsuba_scene(m_doc, path, mesh_format=m_fmt)
    assert_type(m_write, tuple[PublicationReceipt, AdapterReport])
    assert_type(m_doc.to_propagation_scene(), PropagationScene)

    # 3. Urban Vector GIS-to-3D Scene Builder.
    cgml_kind: CityGMLSurfaceKind = "WallSurface"
    assert_type(citygml_surface_to_itu_material(cgml_kind), ITUMaterialName)
    win = UrbanBoundingWindow.from_s2_latlon_box(48.0, 11.0, 48.2, 11.2)
    sem = UrbanSemanticSurface("s0", cgml_kind, arr)
    fp = UrbanBuildingFootprint("b0", arr, height_m=12.0, semantic_surfaces=(sem,))
    u_pol = UrbanSceneBuilderPolicy(s2_bbox_window=win, reject_ballpark_transforms=True)
    u_plan = UrbanSceneBuilderPlan(u_pol)
    gj_read = read_geojson_buildings(path, trusted_root=trusted_root)
    assert_type(gj_read, tuple[UrbanSceneDocument, AdapterReport])
    cg_read = read_citygml_buildings(path, trusted_root=trusted_root)
    assert_type(cg_read, tuple[UrbanSceneDocument, AdapterReport])
    osm_read = read_osm_xml_buildings(path, trusted_root=trusted_root)
    assert_type(osm_read, tuple[UrbanSceneDocument, AdapterReport])
    u_doc = UrbanSceneDocument((fp,))
    u_res = u_plan.build(u_doc, terrain_grid=dem)
    assert_type(u_res, UrbanSceneBuildResult)
    assert_type(u_res.surface, SurfaceModel)
    assert_type(u_res.to_scene_query(), PreparedSceneQuery)
    assert_type(u_res.to_propagation_scene(), PropagationScene)

    # 4. Apache Parquet Interchange.
    assert_type(parquet_pyarrow_availability(), BackendAvailability)
    comp: ParquetCompression = "zstd"
    pq_rec = ParquetTableRecord({"x": arr})
    pq_write = write_parquet_table(pq_rec, path, compression=comp)
    assert_type(pq_write, tuple[PublicationReceipt, AdapterReport])
    pq_read = read_parquet_table(path, trusted_root=trusted_root)
    assert_type(pq_read, tuple[ParquetTableRecord, AdapterReport])

    # 5. CPHD 1.1.0 & SigMF RF Recordings.
    cphd_ch = CPHDChannelData(
        "ch0",
        arr,
        tx_time_s=arr,
        tx_pos_m=arr,
        tx_vel_m_s=arr,
        rcv_time_s=arr,
        rcv_pos_m=arr,
        rcv_vel_m_s=arr,
        srp_pos_m=arr,
        fx1_hz=arr,
        fx2_hz=arr,
        sc0_hz=arr,
        scss_hz=arr,
    )
    cphd_rec = CPHDRecord((cphd_ch,), domain_type="FX", signal_format="CF8")
    raw_cphd = encode_cphd_bytes(cphd_rec)
    assert_type(raw_cphd, bytes)
    assert_type(decode_cphd_bytes(raw_cphd), tuple[CPHDRecord, AdapterReport])
    assert_type(write_cphd(cphd_rec, path), tuple[PublicationReceipt, AdapterReport])
    assert_type(
        read_cphd(path, trusted_root=trusted_root), tuple[CPHDRecord, AdapterReport]
    )

    sig_dt: SigMFDatatype = "cf32_le"
    sig_rec = SigMFRecord(
        arr,
        sig_dt,
        captures=(SigMFCapture(0, frequency_hz=2.4e9),),
        annotations=(SigMFAnnotation(0, sample_count=16, label="burst"),),
    )
    assert_type(
        write_sigmf(sig_rec, path),
        tuple[tuple[PublicationReceipt, PublicationReceipt], AdapterReport],
    )
    assert_type(
        read_sigmf(path, trusted_root=trusted_root), tuple[SigMFRecord, AdapterReport]
    )

    # 6. Navmesh-Free GPU BVH Mobility.
    mob_mode: MobilityDomainMode = "outdoor-3d"
    mob_pol = BVHMobilityPolicy(mob_mode, max_iterations=64)
    mob_plan = BVHMobilityPlan(scene_query, mob_pol)
    mob_res = plan_bvh_rrt_trajectories(mob_plan, arr, arr, key)
    assert_type(mob_res, BVHMobilityResult)
    assert_type(
        trajectories_to_frame_timelines(mob_res), tuple[FrameTransformTimeline, ...]
    )

    # 7. Nonlinear Ocean Waves & Seakeeping.
    spec = JONSWAPWaveSpectrum(2.5, 8.0)
    spread = MitsuyasuGodaSpreading()
    tile = OceanWaveTileSpec(100.0, 16)
    ocean_plan = NonlinearOceanSurfacePlan(spec, spread, (tile,))
    ocean_prep = ocean_plan.prepare(key)
    assert_type(ocean_prep, PreparedNonlinearOceanSurface)
    assert_type(ocean_prep.evaluate_linear(0.5), LinearOceanSurfaceState)
    assert_type(ocean_prep.evaluate_choppy_eulerian(0.5), ChoppyOceanSurfaceState)
    bound_prep = ocean_prep.prepare_second_order_bound_waves(rank=4)
    assert_type(bound_prep, PreparedSecondOrderBoundWaves)
    assert_type(
        ocean_prep.evaluate_second_order(bound_prep, 0.5),
        SecondOrderOceanSurfaceState,
    )
    seakeep = RigidBodySeakeepingPlan(arr, arr, arr)
    assert_type(seakeep.step(arr, arr, 0.1), RigidBodySeakeepingStepResult)
    assert_type(seakeep.integrate(arr, arr, 0.1, 4), RigidBodySeakeepingTrajectoryResult)

    # 8. Deliberate static misuse checks.
    UsdRFSceneDocument((mesh,), up_axis="W")  # ty: ignore[invalid-argument-type]
    read_usd_rf_scene(path, format_kind="usdz")  # ty: ignore[invalid-argument-type]
    write_usd_rf_scene(m_doc, path)  # ty: ignore[invalid-argument-type]
    MitsubaRadioMaterial("x", bsdf_kind="invalid")  # ty: ignore[invalid-argument-type]
    write_mitsuba_scene(usd_doc, path)  # ty: ignore[invalid-argument-type]
    citygml_surface_to_itu_material("ChimneySurface")  # ty: ignore[invalid-argument-type]
    UrbanSceneBuilderPolicy(vertical_datum_mode="ballpark")  # ty: ignore[invalid-argument-type]
    write_parquet_table(pq_rec, path, compression="rar")  # ty: ignore[invalid-argument-type]
    CPHDRecord((cphd_ch,), domain_type="INVALID")  # ty: ignore[invalid-argument-type]
    SigMFRecord(arr, "cf128_le")  # ty: ignore[invalid-argument-type]
    BVHMobilityPolicy("submarine-4d")  # ty: ignore[invalid-argument-type]
