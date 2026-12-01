"""Prepared spatial families and explicit graph query plans remain typed."""

from jax import Array
from typing_extensions import assert_type

from phydrax.discretization.spatial import (
    build_quantized_subgrid_sdf,
    BVHNeighborQueryPlan,
    BVHNeighborQueryResult,
    BVHSourcePlan,
    HaloBoundaryMode,
    HaloSparseBlockTopologyPlan,
    HaloSparseBlockTopologyState,
    HaloSparseBlockTransition,
    MortonAddressPlan,
    MortonNeighborQueryPlan,
    MortonNeighborQueryResult,
    MortonSourcePlan,
    pack_env_morton_keys,
    PreparedBVHSources,
    PreparedMortonSources,
    PreparedQuantizedSubgridSDF,
    QuantizedSDFQueryResult,
    QuantizedSubgridSDFPlan,
    sample_quantized_subgrid_sdf,
    SparseBlockTopologyPlan,
    sync_block_halos,
)
from phydrax.geometry import CompiledGeometry
from phydrax.graph import (
    batched_knn_graph,
    batched_knn_query_graph,
    GraphIR,
    query_neighbors,
    QueryGraph,
    QueryNeighborhood,
)


def spatial_queries(points: Array, targets: Array, address: MortonAddressPlan) -> None:
    morton_source = MortonSourcePlan(address, 8)
    bvh_source = BVHSourcePlan(3, 8)
    assert_type(morton_source.prepare(points), PreparedMortonSources)
    assert_type(bvh_source.prepare(points), PreparedBVHSources)
    morton = MortonNeighborQueryPlan(morton_source, 8, 2)
    bvh = BVHNeighborQueryPlan(bvh_source, 8, 2)
    prepared_morton = morton_source.prepare(points)
    prepared_bvh = bvh_source.prepare(points)
    assert_type(morton.query(prepared_morton, targets), MortonNeighborQueryResult)
    assert_type(bvh.query(prepared_bvh, targets), BVHNeighborQueryResult)
    assert_type(query_neighbors(prepared_morton, targets, plan=morton), QueryNeighborhood)
    assert_type(query_neighbors(prepared_bvh, targets, plan=bvh), QueryNeighborhood)
    assert_type(query_neighbors(points, targets, plan=bvh), QueryNeighborhood)
    assert_type(batched_knn_query_graph(prepared_bvh, targets, k=2, plan=bvh), QueryGraph)
    assert_type(batched_knn_graph(prepared_morton, k=2, plan=morton), GraphIR)
    morton.query(prepared_bvh, targets)  # ty: ignore[invalid-argument-type]
    bvh.query(prepared_morton, targets)  # ty: ignore[invalid-argument-type]


def subgrid_sdf_halo_blocks_and_env_morton(
    source_geometry: CompiledGeometry,
    base_topology: SparseBlockTopologyPlan,
    points: Array,
    indices: Array,
    values: Array,
    env_ids: Array,
    morton_codes: Array,
) -> None:
    sdf_plan = QuantizedSubgridSDFPlan((8, 8, 8), subgrid_size=4, quantization="uint16")
    assert_type(sdf_plan, QuantizedSubgridSDFPlan)
    QuantizedSubgridSDFPlan((8, 8, 8), quantization="int4")  # ty: ignore[invalid-argument-type]

    prepared_sdf = build_quantized_subgrid_sdf(source_geometry, sdf_plan)
    assert_type(prepared_sdf, PreparedQuantizedSubgridSDF)
    assert_type(
        sample_quantized_subgrid_sdf(prepared_sdf, points),
        QuantizedSDFQueryResult,
    )
    sample_quantized_subgrid_sdf(sdf_plan, points)  # ty: ignore[invalid-argument-type]

    boundary_mode: HaloBoundaryMode = "ambient"
    halo_plan = HaloSparseBlockTopologyPlan(
        base_topology, halo_width=1, default_boundary_mode=boundary_mode
    )
    assert_type(halo_plan, HaloSparseBlockTopologyPlan)
    HaloSparseBlockTopologyPlan(base_topology, default_boundary_mode="reflective")  # ty: ignore[invalid-argument-type]

    halo_state = halo_plan.build(indices)
    assert_type(halo_state, HaloSparseBlockTopologyState)
    assert_type(halo_state.neighbor_slots, Array)
    assert_type(
        halo_plan.refresh(halo_state, indices),
        HaloSparseBlockTransition,
    )
    assert_type(sync_block_halos(halo_state, values), Array)
    halo_plan.refresh(base_topology, indices)  # ty: ignore[invalid-argument-type]

    packed_keys = pack_env_morton_keys(env_ids, morton_codes, env_bits=16, code_bits=30)
    assert_type(packed_keys, Array)
    pack_env_morton_keys(env_ids, morton_codes, env_bits="16")  # ty: ignore[invalid-argument-type]
