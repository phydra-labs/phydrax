# Sparse spatial hierarchies and subgrid SDFs

`phydrax.discretization.spatial` owns canonical Morton and Hilbert addressing,
ordered IEEE-754 and multi-environment broadphase keys, two-level quantized
narrow-band signed distance fields (SDFs), fixed-capacity sparse block
topologies with 27-neighbor halo LUTs, sparse voxel grids, occupied point
hierarchies, and adaptive dyadic grids. See the
[sparse spatial hierarchies guide](../../guides_sparse_spatial_hierarchies.md),
[convex and SDF contact guide](../../guides_convex_and_sdf_contact.md), and
[sparse Eulerian flow and surface meshing guide](../../guides_sparse_eulerian_and_meshing.md)
for architectural semantics and workflows.

## Two-level quantized narrow-band SDF subgrids

`QuantizedSubgridSDFPlan` prepares a dense float32 coarse background grid paired
with sparse duplicated-boundary narrow-band subgrid blocks quantized to
`"uint8"`, `"uint16"`, or `"float32"`. `sample_quantized_subgrid_sdf` returns
signed distances, exact analytical trilinear gradients, smooth outside-box
extrapolation, and explicit quantization error bounds and admissibility
evidence.

::: phydrax.discretization.spatial.QuantizedSubgridSDFPlan

---

::: phydrax.discretization.spatial.PreparedQuantizedSubgridSDF

---

::: phydrax.discretization.spatial.QuantizedSDFQueryResult

---

::: phydrax.discretization.spatial.QuantizedSubgridSDFEvidence

---

::: phydrax.discretization.spatial.SDFHoleRepairPolicy

---

::: phydrax.discretization.spatial.SDFHoleRepairMode

---

::: phydrax.discretization.spatial.SDFSubgridQuantization

---

::: phydrax.discretization.spatial.SDFSubgridReason

---

::: phydrax.discretization.spatial.build_quantized_subgrid_sdf

---

::: phydrax.discretization.spatial.sample_quantized_subgrid_sdf

---

::: phydrax.discretization.spatial.SDF_SUBGRID_CLAMP_SWITCH

---

::: phydrax.discretization.spatial.SDF_SUBGRID_LEVEL_SELECT_SWITCH

---

::: phydrax.discretization.spatial.SDF_SUBGRID_GRADIENT_FLOOR_SWITCH

## Halo-padded sparse 3-D block topology

`HaloSparseBlockTopologyPlan` augments `SparseBlockTopologyPlan` with a
precomputed 27-neighbor physical slot lookup table (`compute_neighbor_block_lut`),
LUT-only 1-voxel halo synchronization (`sync_block_halos`), and hysteresis block
lifetimes (`evaluate_block_activity_summary`).

::: phydrax.discretization.spatial.HaloSparseBlockTopologyPlan

---

::: phydrax.discretization.spatial.HaloSparseBlockTopologyState

---

::: phydrax.discretization.spatial.HaloSparseBlockTransition

---

::: phydrax.discretization.spatial.HaloBoundaryMode

---

::: phydrax.discretization.spatial.BlockActivitySummary

---

::: phydrax.discretization.spatial.compute_neighbor_block_lut

---

::: phydrax.discretization.spatial.sync_block_halos

---

::: phydrax.discretization.spatial.evaluate_block_activity_summary

## Ordered IEEE-754 bounds and multi-environment Morton keys

Order-preserving IEEE-754 `float32` encoders and MSB environment-ID packers
provide deterministic radix-sort keys for sweep-and-prune and multi-environment
LBVH broadphase isolation with full-span shared obstacles.

::: phydrax.discretization.spatial.encode_ordered_float32

---

::: phydrax.discretization.spatial.decode_ordered_float32

---

::: phydrax.discretization.spatial.encode_ordered_aabb_bounds

---

::: phydrax.discretization.spatial.pack_env_morton_keys

---

::: phydrax.discretization.spatial.pack_env_ordered_bounds

---

::: phydrax.discretization.spatial.MortonAddressPlan

---

::: phydrax.discretization.spatial.MortonEncoding

---

::: phydrax.discretization.spatial.MortonCellGeometry

---

::: phydrax.discretization.spatial.canonical_morton_order

---

::: phydrax.discretization.spatial.morton_encode_integer

---

::: phydrax.discretization.spatial.morton_decode_integer

---

::: phydrax.discretization.spatial.hilbert_encode_integer

## Core sparse block, voxel, point, and dyadic plans

::: phydrax.discretization.spatial.SparseBlockTopologyPlan

---

::: phydrax.discretization.spatial.SparseBlockTopologyState

---

::: phydrax.discretization.spatial.SparseBlockTransition

---

::: phydrax.discretization.spatial.SparseBlockLookup

---

::: phydrax.discretization.spatial.SparseBlockBuildEvidence

---

::: phydrax.discretization.spatial.BlockKeyOrdering

---

::: phydrax.discretization.spatial.SparseVoxelGridPlan

---

::: phydrax.discretization.spatial.PreparedSparseVoxelGrid

---

::: phydrax.discretization.spatial.SparseVoxelField

---

::: phydrax.discretization.spatial.MortonPointHierarchyPlan

---

::: phydrax.discretization.spatial.MortonPointHierarchyState

---

::: phydrax.discretization.spatial.AdaptiveDyadicGridPlan

---

::: phydrax.discretization.spatial.DyadicCellTopology

---

::: phydrax.discretization.spatial.AdaptiveOctreePlan

---

::: phydrax.discretization.spatial.CornerstoneOctreePlan
