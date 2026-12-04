/*
 * Copyright © 2026 PHYDRA, Inc. All rights reserved.
 *
 * Layer 1 (Graph & TDA — CSR): plain C ABI for unified CSR/hypergraph coloring,
 * discrete CSR graph primitives (DAE structural matching & Tarjan SCC,
 * distributed graph refinement proposals & unweighted cut, Threefry2x32 Wolff
 * cluster BFS, weighted Dijkstra + linear-time tight-subgraph BFS shortest-path
 * fields, Euclidean/periodic KD-tree spatial queries), and flat CSR structural
 * sparsity DependencyMap propagation.
 *
 * No C++ exception crosses the ABI; every entry point returns a
 * `phx_compute_status` code from `phx_compute_base.h`.
 */
#ifndef PHX_GRAPH_TDA_CSR_H
#define PHX_GRAPH_TDA_CSR_H

#include <stdint.h>

#include "phx_compute_base.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ================================================================ coloring */

/* Greedy LDF distance-2 coloring on a bipartite group-vertex pattern.
 * Orders active vertices by (-membership_count[v], v) and assigns the smallest
 * color not used by any vertex sharing a group. Inactive vertices receive -1. */
PHX_COMPUTE_API int32_t phx_compute_color_distance2_bipartite(
    int64_t num_vertices, int64_t num_groups, int64_t nnz, const int64_t* group_indices,
    const int64_t* vertex_indices, int32_t* out_colors, int32_t* out_num_colors);

/* Validate an ordinary (nonsymmetric) distance-2 coloring in O(nnz + G + C).
 * Sets *out_valid to 1 if collision-free and every active vertex color is in
 * [0, num_colors), otherwise 0. */
PHX_COMPUTE_API int32_t phx_compute_validate_ordinary_coloring(
    int64_t num_vertices, int64_t num_groups, int64_t nnz, const int64_t* group_indices,
    const int64_t* vertex_indices, const int32_t* colors, int32_t num_colors, int32_t* out_valid);

/* Validate a symmetric direct/transposed coloring in O(nnz + N + C).
 * Sets *out_error_code to:
 *   0: valid
 *   1: extraction does not address an endpoint color at the opposite endpoint
 *   2: unresolved seed collision (or missing/invalid color). */
PHX_COMPUTE_API int32_t phx_compute_validate_symmetric_coloring(
    int64_t num_vertices, int64_t nnz, const int64_t* rows, const int64_t* cols,
    const int32_t* colors, const int32_t* gather_colors, const int32_t* gather_elements,
    int32_t num_colors, int32_t is_rev, int32_t* out_error_code);

/* ColPack-style LDF symmetric star coloring with direct/transposed recovery.
 * Pattern must be symmetric (n x n). Inactive vertices receive -1. For each
 * entry k = (rows[k], cols[k]), populates (out_gather_colors[k],
 * out_gather_elements[k]) as direct (colors[col], row) when uniquely
 * recoverable, else transposed (colors[row], col). */
PHX_COMPUTE_API int32_t phx_compute_color_symmetric_star(int64_t num_vertices, int64_t nnz,
                                                         const int64_t* rows, const int64_t* cols,
                                                         int32_t* out_colors,
                                                         int32_t* out_gather_colors,
                                                         int32_t* out_gather_elements,
                                                         int32_t* out_num_colors);

/* Natural-order (0..num_items-1) first-fit hypergraph conflict coloring.
 * Two items conflict if they share a resource in item_resources.
 * If max_colors < 0, colors are unlimited; if max_colors == 0, all items
 * overflow (-1); if max_colors > 0, colors lie in [0, max_colors) and
 * overflowing items receive -1. */
PHX_COMPUTE_API int32_t phx_compute_color_hypergraph_natural(
    int64_t num_items, int64_t num_resources, const int64_t* item_offsets,
    const int32_t* item_resources, int32_t max_colors, int32_t* out_colors,
    int32_t* out_num_colors);

/* BFS 2-coloring of face-adjacent hexahedra (8 corners per hex, 6 quad faces).
 * Writes 0/1 parity per hexahedron into out_parity. */
PHX_COMPUTE_API int32_t phx_compute_hex_checkerboard_parity(int64_t hex_count,
                                                            const int32_t* hexahedra,
                                                            uint8_t* out_parity);

/* Degree-ordered hypergraph conflict coloring: orders items by
 * (-max(resource_degree[r] for r in item[i]), i), assigns first-fit colors,
 * and packs items grouped by color with ascending item index inside each color.
 * Empty items receive color 0. out_offsets must have length num_items + 1;
 * entries [0..*out_num_colors] are written. */
PHX_COMPUTE_API int32_t phx_compute_color_hypergraph_degree(
    int64_t num_items, int64_t num_resources, const int64_t* item_offsets,
    const int32_t* item_resources, int32_t* out_colors, int32_t* out_order, int64_t* out_offsets,
    int32_t* out_num_colors);

/* Merge-pinned incremental conflict recoloring for multi-marker VOF bubbles.
 * Sets *out_feasible to 1 and populates out_colors on success, or 0 if
 * marker_capacity is exhausted / both conflicting endpoints are pinned. */
PHX_COMPUTE_API int32_t phx_compute_color_incremental_markers(
    int64_t num_slots, const int64_t* slot_ids, const int32_t* initial_colors, int64_t num_pairs,
    const int32_t* pair_first, const int32_t* pair_second, int32_t marker_capacity,
    int64_t atmosphere_id, int64_t num_merge_pairs, const int64_t* merge_keep,
    const int64_t* merge_absorb, int64_t num_exempt_pairs, const int64_t* exempt_first,
    const int64_t* exempt_second, int32_t* out_colors, int32_t* out_feasible);

/* Greedy periodic seam recoloring on an N-D structured grid.
 * Resets seam_mask cells to -1 and visits them in C-order, assigning the
 * smallest nonnegative color not present among stencil difference neighbors. */
PHX_COMPUTE_API int32_t phx_compute_color_periodic_seams(
    int32_t ndim, const int64_t* grid_shape, const uint8_t* periodic_axes, const uint8_t* seam_mask,
    int64_t num_diff_offsets, const int32_t* diff_offsets, const int32_t* base_colors,
    int32_t* out_colors);

/* Deterministic greedy bipartite edge coloring of directed (source, target)
 * pairs into phases with at most one outgoing and one incoming edge per node.
 * Deduplicates input pairs, sorts lexicographically, and packs phases in order.
 * out_sources, out_targets must have capacity >= num_pairs; out_phase_offsets
 * must have capacity >= num_pairs + 1. */
PHX_COMPUTE_API int32_t phx_compute_color_directed_pairs(int64_t num_pairs, const int64_t* sources,
                                                         const int64_t* targets,
                                                         int64_t* out_sources, int64_t* out_targets,
                                                         int64_t* out_phase_offsets,
                                                         int64_t* out_num_phases,
                                                         int64_t* out_unique_count);

/* =================================================== discrete CSR kernels */

/* Iterative Tarjan strongly connected components on a directed CSR graph.
 * Sorts vertices ascending within each SCC and sorts SCCs ascending by their
 * smallest vertex. out_scc_vertices has length num_vertices; out_scc_offsets
 * has length num_vertices + 1. */
PHX_COMPUTE_API int32_t phx_compute_tarjan_scc(int64_t num_vertices, const int64_t* offsets,
                                               const int32_t* neighbors, int32_t* out_scc_vertices,
                                               int64_t* out_scc_offsets, int64_t* out_num_sccs);

/* Structural DAE matching (Hopcroft-Karp + sparse shortest-augmenting-path
 * minimum-weight matching for differentiated square systems) + iterative
 * Tarjan SCC on the induced variable dependency graph. */
PHX_COMPUTE_API int32_t phx_compute_dae_matching_and_scc(
    int64_t num_equations, int64_t num_variables, const int32_t* max_deriv_orders,
    const int64_t* eq_offsets, const int32_t* eq_vars, const int32_t* eq_orders,
    int32_t* out_eq_to_var, int32_t* out_var_to_eq, int32_t* out_scc_vertices,
    int64_t* out_scc_offsets, int64_t* out_num_sccs);

/* Owner-local distributed graph refinement candidate proposals using exact
 * 128-bit integer cross-multiplication matching Python Fraction comparisons.
 * out_proposals has capacity num_rows * 5 (5 int64 fields per proposal:
 * entity_id, source, target, weight, gain), grouped by target part in
 * out_target_offsets[0..part_count]. */
PHX_COMPUTE_API int32_t phx_compute_dist_partition_proposals(
    int64_t num_rows, int64_t part_count, const int64_t* offsets, const int64_t* entity_ids,
    const int32_t* labels, const int32_t* edge_labels, const int64_t* edge_weights,
    const int64_t* vertex_weights, const int64_t* loads, const int64_t* targets,
    const int64_t* capacities, const int64_t* protected_ids, int64_t* out_proposals,
    int64_t* out_target_offsets);

/* Owner-local unweighted cut-edge count for distributed CSR graphs. */
PHX_COMPUTE_API int32_t phx_compute_dist_unweighted_cut(
    int64_t num_rows, const int64_t* offsets, const int64_t* neighbors, const int64_t* entity_ids,
    const int32_t* labels, const int32_t* edge_labels, int64_t* out_local_cut);

/* Exact Threefry2x32 Wolff cluster BFS step on a zero-field ferromagnetic
 * Ising CSR graph. Matches JAX `derive_key(key, addr, counter, src, dst)` and
 * both float32/int32 (`use_x64 == 0`) and float64/int64 (`use_x64 != 0`). */
PHX_COMPUTE_API int32_t phx_compute_wolff_cluster_step(
    int64_t num_variables, const int64_t* adj_offsets, const int32_t* adj_neighbors,
    const double* adj_couplings, const int32_t* state_in, double beta, uint32_t key_k0,
    uint32_t key_k1, uint32_t address_token, int32_t use_x64, int32_t* state_out);

/* Multi-source nonnegative-cost shortest-path field: weighted Dijkstra with
 * parallel-edge minimum dedup and offset shift, linear-time tight-subgraph
 * minimum-hop BFS, deterministic smallest-edge-ID predecessor forest, and
 * stable hop-sorted topological order. */
PHX_COMPUTE_API int32_t phx_compute_shortest_path_field(
    int64_t num_vertices, int64_t num_edges, int64_t num_sources, const double* costs,
    const int32_t* sources, const double* offsets, const int32_t* edge_sources,
    const int32_t* edge_targets, const uint8_t* edge_valid, double* out_distance,
    int32_t* out_predecessor, int32_t* out_hops, int32_t* out_order, int32_t* out_root,
    int32_t* out_sweeps, int64_t* out_work);

/* Opaque handle holding exact spatial radius/kNN query pair results. */
typedef struct phx_spatial_query_result phx_spatial_query_result;

/* Exact Euclidean or periodic-torus radius and/or kNN pair query using
 * banker's rounding (`std::nearbyint`) for periodic minimum image and exact
 * `(distance, source_index)` / ascending `source_index` tie-breaking.
 * Pass has_radius != 0 to enable radius query, k > 0 to enable kNN query.
 * periodic_box may be null for non-periodic Euclidean space. */
PHX_COMPUTE_API int32_t phx_compute_spatial_query_pairs_create(
    int64_t num_source, int64_t num_target, int32_t dim, const double* source_points,
    const double* target_points, const double* periodic_box, int32_t has_radius, double radius,
    int64_t k, int32_t same_points, int32_t include_self, int64_t* out_num_pairs,
    phx_spatial_query_result** out_result);

PHX_COMPUTE_API int32_t phx_compute_spatial_query_pairs_copy(const phx_spatial_query_result* result,
                                                             int32_t* out_sources,
                                                             int32_t* out_targets);

PHX_COMPUTE_API void phx_compute_spatial_query_pairs_destroy(phx_spatial_query_result* result);

/* ========================================== structural sparsity DepStore */

/* Opaque handle for an arena of immutable CSR sorted-vector dependency arrays. */
typedef struct phx_dep_store phx_dep_store;

PHX_COMPUTE_API int32_t phx_compute_dep_store_create(phx_dep_store** out_store);
PHX_COMPUTE_API void phx_compute_dep_store_destroy(phx_dep_store* store);

PHX_COMPUTE_API int32_t phx_compute_dep_empty(phx_dep_store* store, int64_t size, int32_t* out_id);
PHX_COMPUTE_API int32_t phx_compute_dep_identity(phx_dep_store* store, int64_t size,
                                                 int32_t* out_id);
PHX_COMPUTE_API int32_t phx_compute_dep_from_csr(phx_dep_store* store, int64_t size,
                                                 const int64_t* offsets, const int32_t* indices,
                                                 int32_t* out_id);
PHX_COMPUTE_API int32_t phx_compute_dep_to_csr_sizes(const phx_dep_store* store, int32_t array_id,
                                                     int64_t* out_size, int64_t* out_nnz);
PHX_COMPUTE_API int32_t phx_compute_dep_to_csr_data(const phx_dep_store* store, int32_t array_id,
                                                    int64_t* out_offsets, int32_t* out_indices);
PHX_COMPUTE_API int32_t phx_compute_dep_to_coo_size(const phx_dep_store* store, int64_t num_arrays,
                                                    const int32_t* array_ids,
                                                    int64_t* out_total_rows, int64_t* out_nnz);
PHX_COMPUTE_API int32_t phx_compute_dep_to_coo_data(const phx_dep_store* store, int64_t num_arrays,
                                                    const int32_t* array_ids, int32_t* out_rows,
                                                    int32_t* out_cols);
PHX_COMPUTE_API int32_t phx_compute_dep_any_nonempty(const phx_dep_store* store, int32_t array_id,
                                                     int32_t* out_nonempty);
PHX_COMPUTE_API int32_t phx_compute_dep_equal(const phx_dep_store* store, int32_t id1, int32_t id2,
                                              int32_t* out_equal);

PHX_COMPUTE_API int32_t phx_compute_dep_clear_mask(phx_dep_store* store, int32_t array_id,
                                                   int64_t mask_len, const uint8_t* clear_mask,
                                                   int32_t* out_id);
PHX_COMPUTE_API int32_t phx_compute_dep_conservative(phx_dep_store* store, int64_t num_inputs,
                                                     const int32_t* input_ids, int64_t out_size,
                                                     int32_t* out_id);
PHX_COMPUTE_API int32_t phx_compute_dep_elementwise_binary(
    phx_dep_store* store, int32_t id1, int32_t id2, int32_t in1_ndim, const int64_t* in1_shape,
    int32_t in2_ndim, const int64_t* in2_shape, int32_t out_ndim, const int64_t* out_shape,
    int32_t zero_d1, int32_t zero_d2, int32_t* out_id);
PHX_COMPUTE_API int32_t phx_compute_dep_elementwise_nary(phx_dep_store* store, int64_t num_inputs,
                                                         const int32_t* input_ids, int64_t out_size,
                                                         int32_t* out_id);
PHX_COMPUTE_API int32_t phx_compute_dep_broadcast(phx_dep_store* store, int32_t in_id,
                                                  int32_t in_ndim, const int64_t* in_shape,
                                                  int32_t out_ndim, const int64_t* out_shape,
                                                  const int32_t* broadcast_dims, int32_t* out_id);
PHX_COMPUTE_API int32_t phx_compute_dep_transpose(phx_dep_store* store, int32_t in_id, int32_t ndim,
                                                  const int64_t* in_shape,
                                                  const int32_t* permutation, int32_t* out_id);
PHX_COMPUTE_API int32_t phx_compute_dep_slice(phx_dep_store* store, int32_t in_id, int32_t ndim,
                                              const int64_t* in_shape, const int64_t* starts,
                                              const int64_t* limits, const int64_t* strides,
                                              int32_t* out_id);
PHX_COMPUTE_API int32_t phx_compute_dep_reduce(phx_dep_store* store, int32_t in_id, int32_t in_ndim,
                                               const int64_t* in_shape, int32_t num_axes,
                                               const int32_t* axes, int32_t* out_id);
PHX_COMPUTE_API int32_t phx_compute_dep_dot_general(
    phx_dep_store* store, int32_t lhs_id, int32_t rhs_id, int32_t lhs_ndim,
    const int64_t* lhs_shape, int32_t rhs_ndim, const int64_t* rhs_shape, int32_t n_contract,
    const int32_t* lhs_contract, const int32_t* rhs_contract, int32_t n_batch,
    const int32_t* lhs_batch, const int32_t* rhs_batch, const uint8_t* lhs_zero_mask,
    const uint8_t* rhs_zero_mask, int32_t* out_id);
PHX_COMPUTE_API int32_t phx_compute_dep_conv(
    phx_dep_store* store, int32_t lhs_id, int32_t ndim, const int64_t* lhs_shape,
    const int64_t* out_shape, int32_t lhs_batch_dim, int32_t lhs_feature_dim,
    const int32_t* lhs_spatial_dims, int32_t out_batch_dim, int32_t out_feature_dim,
    const int32_t* out_spatial_dims, const int64_t* kernel_spatial_sizes,
    const int64_t* window_strides, const int64_t* lhs_dilation, const int64_t* rhs_dilation,
    const int64_t* pad_low, int64_t feature_group_count, int64_t batch_group_count,
    int32_t* out_id);
PHX_COMPUTE_API int32_t phx_compute_dep_gather(phx_dep_store* store, int32_t in_id,
                                               int64_t out_size, const int64_t* flat_map,
                                               int32_t* out_id);
PHX_COMPUTE_API int32_t phx_compute_dep_scatter(phx_dep_store* store, int32_t operand_id,
                                                int32_t updates_id, int64_t updates_size,
                                                const int64_t* flat_map, int32_t is_combine,
                                                int32_t* out_id);
PHX_COMPUTE_API int32_t phx_compute_dep_union_pair(phx_dep_store* store, int32_t id1, int32_t id2,
                                                   int32_t* out_id);
PHX_COMPUTE_API int32_t phx_compute_dep_select_const(phx_dep_store* store, int64_t num_cases,
                                                     const int32_t* case_ids, int64_t out_size,
                                                     const int64_t* flat_which, int32_t* out_id);
PHX_COMPUTE_API int32_t phx_compute_dep_concat_pool(phx_dep_store* store, int64_t num_inputs,
                                                    const int32_t* input_ids, int64_t out_size,
                                                    const int64_t* pool_map, int32_t* out_id);

#ifdef __cplusplus
}
#endif

#endif /* PHX_GRAPH_TDA_CSR_H */
