# Copyright © 2026 PHYDRA, Inc. All rights reserved.

"""Public typing contracts for quantized SDF subgrids, narrowphase, and scene queries."""

from __future__ import annotations

from typing import assert_type

import numpy as np
import numpy.typing as npt
from jax import Array

from phydrax.discretization.contact import (
    SDFContactWitnessResult,
    SDFNarrowphasePolicy,
    SubgridSDFContactGeometry,
    triangle_sdf_contact,
    vertex_sdf_contact,
)
from phydrax.discretization.spatial import (
    build_quantized_subgrid_sdf,
    encode_ordered_float32,
    pack_env_morton_keys,
    PreparedQuantizedSubgridSDF,
    QuantizedSDFQueryResult,
    QuantizedSubgridSDFPlan,
    sample_quantized_subgrid_sdf,
)
from phydrax.geometry import (
    CompiledGeometry,
    ConvexCoreParameters,
    HeightFieldGeometrySpec,
    prepare_scene_query,
    PreparedSceneQuery,
    SceneOverlapResult,
    ScenePenetrationResult,
    ScenePointDistanceResult,
    SceneQueryFilter,
    SceneQueryPlan,
    SceneRaycastResult,
    SceneShapeEntry,
    SceneSweepResult,
)
from phydrax.typing import (
    Dim,
    HostUInt8,
    HostUInt16,
    HostUInt64,
    Int8,
    Int16,
    UInt8,
    UInt16,
    UInt64,
)


class VoxelCellDim(Dim, minimum=1):
    """Number of quantized voxel entries."""


def quantized_typing_forms(
    u8: UInt8[VoxelCellDim],
    u16: UInt16[VoxelCellDim],
    u64: UInt64[VoxelCellDim],
    i8: Int8[VoxelCellDim],
    i16: Int16[VoxelCellDim],
    hu8: HostUInt8[VoxelCellDim],
    hu16: HostUInt16[VoxelCellDim],
    hu64: HostUInt64[VoxelCellDim],
) -> None:
    assert_type(u8, Array)
    assert_type(u16, Array)
    assert_type(u64, Array)
    assert_type(i8, Array)
    assert_type(i16, Array)
    assert_type(hu8, npt.NDArray[np.uint8])
    assert_type(hu16, npt.NDArray[np.uint16])
    assert_type(hu64, npt.NDArray[np.uint64])
    bad_host: HostUInt8[VoxelCellDim] = np.zeros(4, dtype=np.uint16)  # ty: ignore[invalid-assignment]
    del bad_host


def sdf_subgrid_and_scene_query_contracts(
    source_geometry: CompiledGeometry,
    core: ConvexCoreParameters,
    points: Array,
    v0: Array,
    v1: Array,
    v2: Array,
    env_ids: Array,
    morton_codes: Array,
    heights: Array,
    origins: Array,
    directions: Array,
    max_distances: Array,
    poses: Array,
) -> None:
    sdf_plan = QuantizedSubgridSDFPlan((8, 8, 8), subgrid_size=4, quantization="uint16")
    assert_type(sdf_plan, QuantizedSubgridSDFPlan)

    prepared_sdf = build_quantized_subgrid_sdf(source_geometry, sdf_plan)
    assert_type(prepared_sdf, PreparedQuantizedSubgridSDF)
    assert_type(
        sample_quantized_subgrid_sdf(prepared_sdf, points),
        QuantizedSDFQueryResult,
    )
    assert_type(encode_ordered_float32(points), Array)
    assert_type(pack_env_morton_keys(env_ids, morton_codes), Array)

    sdf_contact = SubgridSDFContactGeometry(prepared_sdf, position=(0.0, 0.0, 0.0))
    assert_type(sdf_contact, SubgridSDFContactGeometry)
    narrowphase_policy = SDFNarrowphasePolicy(
        golden_section_iterations=12, pgd_iterations=24
    )
    assert_type(narrowphase_policy, SDFNarrowphasePolicy)
    assert_type(
        vertex_sdf_contact(sdf_contact, points, policy=narrowphase_policy),
        SDFContactWitnessResult,
    )
    assert_type(
        triangle_sdf_contact(prepared_sdf, v0, v1, v2, policy=narrowphase_policy),
        SDFContactWitnessResult,
    )

    heightfield = HeightFieldGeometrySpec(heights, row_scale=0.5, column_scale=0.5)
    assert_type(heightfield, HeightFieldGeometrySpec)
    query_filter = SceneQueryFilter((1, 0, 0, 0), include_static=True)
    assert_type(query_filter, SceneQueryFilter)

    entry_core = SceneShapeEntry("convex-core", convex_core=core)
    entry_hf = SceneShapeEntry("heightfield", heightfield=heightfield)
    entry_sdf = SceneShapeEntry("subgrid-sdf", subgrid_sdf=prepared_sdf)
    scene_plan = SceneQueryPlan((entry_core, entry_hf, entry_sdf), max_touches=4)
    assert_type(scene_plan, SceneQueryPlan)

    prepared_scene = prepare_scene_query(scene_plan)
    assert_type(prepared_scene, PreparedSceneQuery)
    assert_type(scene_plan.prepare(), PreparedSceneQuery)

    assert_type(
        prepared_scene.raycast(
            origins,
            directions,
            max_distances,
            query_filter=query_filter,
            mode="closest-block",
        ),
        SceneRaycastResult,
    )
    assert_type(
        prepared_scene.sweep(
            core,
            poses,
            directions,
            max_distances,
            query_filter=query_filter,
            mode="any-hit",
        ),
        SceneSweepResult,
    )
    assert_type(
        prepared_scene.overlap(
            core, poses, query_filter=query_filter, mode="multi-touch"
        ),
        SceneOverlapResult,
    )
    assert_type(
        prepared_scene.point_distance(points, query_filter=query_filter),
        ScenePointDistanceResult,
    )
    assert_type(
        prepared_scene.compute_penetration(core, poses, query_filter=query_filter),
        ScenePenetrationResult,
    )

    # Deliberate static contract rejections.
    QuantizedSubgridSDFPlan((8, 8, 8), quantization="int8")  # ty: ignore[invalid-argument-type]
    SubgridSDFContactGeometry(sdf_plan)  # ty: ignore[invalid-argument-type]
    vertex_sdf_contact(sdf_plan, points)  # ty: ignore[invalid-argument-type]
    SceneShapeEntry("plane")  # ty: ignore[invalid-argument-type]
    prepared_scene.raycast(origins, directions, max_distances, mode="first-hit")  # ty: ignore[invalid-argument-type]
    prepared_scene.sweep(heightfield, poses, directions, max_distances)  # ty: ignore[invalid-argument-type]
