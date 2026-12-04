/*
 * Copyright © 2026 PHYDRA, Inc. All rights reserved.
 *
 * Layer 1 (Graph & TDA) Part A plain C ABI:
 *  - Exact sparse column reduction over F_2 and F_p (p <= 2^31 - 1)
 *  - Exact Elder-rule H0 union-find persistence
 *  - Overflow-checked sparse integral Morse unit-pair Schur complement
 *  - Dense F_p matrix multiply, Gauss-Jordan inverse, and RREF rank
 *  - Vietoris-Rips and Cech simplicial complexes with predicate margin checks
 *  - Exact persistence diagram Bottleneck and Wasserstein distances
 *  - Exact SSA greedy & branch-and-bound optimal DP Einstein contraction paths
 *  - Cross-platform hypergraph contraction planner & automatic leg slicer
 *  - PGM min-fill / min-degree variable elimination & Kruskal junction tree
 *
 * All entry points use the phx_compute_status codes from phx_compute_base.h
 * and guarantee that no C++ exception crosses the C ABI.
 */
#ifndef PHX_GRAPH_TDA_H
#define PHX_GRAPH_TDA_H

#include <stdint.h>

#include "phx_compute_base.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ================================================= TDA Reduction & Homology */

typedef struct phx_tda_reduction_result phx_tda_reduction_result;

typedef struct phx_tda_reduction_stats {
  int64_t operations;
  int64_t peak_entries;
  int64_t representative_entries;
  int64_t reduced_nnz;
  int64_t transform_nnz;
  int64_t pivot_count;
  int64_t zero_count;
  /* 0=none, 1=max_operations, 2=max_reduction_entries, 3=max_representative_entries */
  int32_t exceeded_limit;
} phx_tda_reduction_stats;

/* Sparse column reduction over prime field F_p (2 <= p <= 2^31 - 1).
 *
 * When use_clearing == 0, executes left-to-right monic column reduction with
 * exact operation/entry counts matching TopologyResourcePolicy. When
 * use_clearing != 0, applies Chen-Kerber clearing top-down by col_degrees
 * (requires col_degrees != NULL and track_transformations == 0).
 *
 * If out_result is NULL, runs rank/stats-only reduction without retaining
 * reduced columns or pivots.
 */
PHX_COMPUTE_API int32_t phx_compute_tda_reduce_columns(
    int64_t num_rows, int64_t num_cols, const int64_t* col_offsets, const int32_t* row_indices,
    const int64_t* values, int64_t modulus, int32_t track_transformations, int32_t use_clearing,
    const int32_t* col_degrees, int64_t max_operations, int64_t max_reduction_entries,
    int64_t max_representative_entries, int64_t initial_operations, int64_t initial_peak_entries,
    int64_t initial_representative_entries, phx_tda_reduction_stats* out_stats,
    phx_tda_reduction_result** out_result);

/* Copy arrays from a completed reduction handle into caller buffers.
 * reduced_col_offsets/reduced_row_indices/reduced_values may all be NULL to
 * skip copying the reduced matrix; transform_* may all be NULL when not
 * tracked; pivot_rows/pivot_cols and zero_cols may be NULL to skip. */
PHX_COMPUTE_API int32_t phx_compute_tda_reduction_copy(
    const phx_tda_reduction_result* result, int64_t* reduced_col_offsets,
    int32_t* reduced_row_indices, int64_t* reduced_values, int64_t* transform_col_offsets,
    int32_t* transform_row_indices, int64_t* transform_values, int32_t* pivot_rows,
    int32_t* pivot_cols, int32_t* zero_cols);

PHX_COMPUTE_API void phx_compute_tda_reduction_free(phx_tda_reduction_result* result);

/* Exact Elder-rule H0 union-find persistence on contiguous filtration arrays.
 * Output buffers must have capacity >= num_vertices; *out_count receives the
 * exact number of H0 intervals (<= num_vertices), sorted canonically by
 * (birth_value, !has_finite_death, birth_entity_id). */
PHX_COMPUTE_API int32_t phx_compute_tda_h0_union_find(
    int64_t num_vertices, int64_t num_ambient_vertices, int64_t num_ambient_edges,
    const int32_t* ambient_to_compact_v, const double* vertex_values,
    const double* canonical_vertex_values, const int64_t* vertex_entities,
    const double* edge_values, const int64_t* edge_entities, int64_t num_incidences,
    const int32_t* incidence_vertices, const int32_t* incidence_edges, int64_t order_length,
    const int32_t* order_degrees, const int32_t* order_ambient, double* out_births,
    double* out_deaths, int64_t* out_birth_entities, int64_t* out_death_entities,
    uint8_t* out_finite, int64_t* out_count);

typedef struct phx_tda_morse_result phx_tda_morse_result;

/* Sparse Schur complement M[r, c] - M[r, upper] * pivot * M[lower, c] with
 * overflow-checked int64 arithmetic.
 * Returns PHX_COMPUTE_RANGE_ERROR if any intermediate or output coefficient
 * overflows int64 (caller should escalate to arbitrary-precision integers).
 * Returns PHX_COMPUTE_INVALID_INPUT if |M[lower, upper]| != 1.
 * Returns PHX_COMPUTE_CAPACITY_EXCEEDED if output entries exceed max_entries. */
PHX_COMPUTE_API int32_t phx_compute_tda_morse_cancel_unit(
    int64_t num_rows, int64_t num_cols, int64_t nnz, const int32_t* rows, const int32_t* cols,
    const int64_t* vals, int32_t lower_cell, int32_t upper_cell, int64_t max_entries,
    int64_t* out_pivot, int64_t* out_nnz, phx_tda_morse_result** out_result);

PHX_COMPUTE_API int32_t phx_compute_tda_morse_copy(const phx_tda_morse_result* result,
                                                   int32_t* out_rows, int32_t* out_cols,
                                                   int64_t* out_vals);

PHX_COMPUTE_API void phx_compute_tda_morse_free(phx_tda_morse_result* result);

/* Dense finite-field F_p (2 <= p <= 2^31 - 1) matrix multiply and Gauss-Jordan
 * inverse on row-major int64 arrays.
 *   op == 0: out_c (m x n) = a (m x k) * b (k x n) mod p
 *   op == 1: out_c (m x m) = a (m x m)^(-1) mod p   (b ignored, k/n == m)
 *   op == 2: out_c (m x m) = (a (m x k) * b (k x m))^(-1) mod p
 * Returns PHX_COMPUTE_DEGENERATE_INPUT when inverting a singular matrix. */
PHX_COMPUTE_API int32_t phx_compute_tda_fp_matmul_inv(int32_t op, int64_t m, int64_t k, int64_t n,
                                                      const int64_t* a, const int64_t* b,
                                                      int64_t modulus, int64_t* out_c);

/* Dense finite-field F_p RREF and rank of row-major (rows x cols) matrix a.
 * out_rref (length rows * cols) and out_pivots (length min(rows, cols)) are
 * optional and may be NULL when only *out_rank is needed. */
PHX_COMPUTE_API int32_t phx_compute_tda_fp_rank(int64_t rows, int64_t cols, const int64_t* a,
                                                int64_t modulus, int64_t* out_rank,
                                                int64_t* out_rref, int32_t* out_pivots);

/* ========================================== TDA Complexes & Diagram Distances */

typedef struct phx_tda_complex_result phx_tda_complex_result;

typedef struct phx_tda_complex_summary {
  int32_t max_found_dim;
  int64_t total_simplices;
  int64_t total_vertices_packed;
} phx_tda_complex_summary;

/* Vietoris-Rips flag complex up to maximum_dimension with ambiguity checking.
 * Returns PHX_COMPUTE_UNRESOLVED if any edge/vertex predicate falls within
 * predicate_tolerance of radius, and PHX_COMPUTE_CAPACITY_EXCEEDED if simplex
 * count exceeds maximum_simplices. */
PHX_COMPUTE_API int32_t phx_compute_tda_rips_simplices(
    int64_t num_points, int32_t ambient_dim, const double* points, double radius,
    int32_t maximum_dimension, int64_t maximum_simplices, double predicate_tolerance,
    phx_tda_complex_summary* out_summary, phx_tda_complex_result** out_result);

/* Cech nerve complex via exact smallest enclosing ball on Rips-2r cliques.
 * Returns PHX_COMPUTE_UNRESOLVED on predicate ambiguity within tolerance and
 * PHX_COMPUTE_CAPACITY_EXCEEDED when exceeding maximum_simplices. */
PHX_COMPUTE_API int32_t phx_compute_tda_cech_simplices(
    int64_t num_points, int32_t ambient_dim, const double* points, double radius,
    int32_t maximum_dimension, int64_t maximum_simplices, double predicate_tolerance,
    phx_tda_complex_summary* out_summary, phx_tda_complex_result** out_result);

PHX_COMPUTE_API int32_t phx_compute_tda_complex_copy(const phx_tda_complex_result* result,
                                                     int64_t* level_counts,
                                                     int32_t* simplices_packed, double* margins);

PHX_COMPUTE_API void phx_compute_tda_complex_free(phx_tda_complex_result* result);

/* Exact represented L-infinity Bottleneck distance with essential-bar
 * forbidden-diagonal semantics via binary search + Hopcroft-Karp matching.
 * out_assignment must have length (source_count + target_count). */
PHX_COMPUTE_API int32_t phx_compute_tda_bottleneck_distance(
    int64_t source_count, const int32_t* source_degrees, const double* source_births,
    const double* source_deaths, const uint8_t* source_finite, int64_t target_count,
    const int32_t* target_degrees, const double* target_births, const double* target_deaths,
    const uint8_t* target_finite, double* out_distance, int32_t* out_assignment,
    uint8_t* out_valid);

/* Exact represented finite-p Wasserstein distance with essential-bar
 * forbidden-diagonal semantics via Jonker-Volgenant LAPJV per (degree, finite)
 * block. out_assignment must have length (source_count + target_count). */
PHX_COMPUTE_API int32_t phx_compute_tda_wasserstein_distance(
    int64_t source_count, const int32_t* source_degrees, const double* source_births,
    const double* source_deaths, const uint8_t* source_finite, int64_t target_count,
    const int32_t* target_degrees, const double* target_births, const double* target_deaths,
    const uint8_t* target_finite, double order, double ground_order, double* out_distance,
    int32_t* out_assignment, uint8_t* out_valid);

/* ============================= Contraction Path, Treewidth, Min-Fill & Slicing */

/* Exact SSA greedy contraction planner matching phydrax.ein._contract._greedy_ssa_path.
 * Output buffers out_ssa_left / out_ssa_right must have length max(0, num_inputs - 1).
 * timeout_seconds < 0 disables deadline checks; <= 0 returns PHX_COMPUTE_TIMEOUT.
 * Returns PHX_COMPUTE_RANGE_ERROR if intermediate sizes or FLOPs overflow int64. */
PHX_COMPUTE_API int32_t
phx_compute_ein_greedy_ssa(int64_t num_inputs, int64_t num_labels, const int64_t* label_sizes,
                           const int64_t* input_offsets, const int32_t* input_labels,
                           int64_t output_count, const int32_t* output_labels,
                           double timeout_seconds, int32_t* out_ssa_left, int32_t* out_ssa_right);

/* Exact uint64-bitmask branch-and-bound optimal DP contraction planner (n <= 24).
 * Seeded with greedy upper bound, strict-< pruning, and wall-clock timeout check
 * every 256 iterations. Output buffers must have length max(0, num_inputs - 1). */
PHX_COMPUTE_API int32_t phx_compute_ein_optimal_dp(
    int64_t num_inputs, int64_t num_labels, const int64_t* label_sizes,
    const int64_t* input_offsets, const int32_t* input_labels, int64_t output_count,
    const int32_t* output_labels, double timeout_seconds, int32_t* out_ssa_left,
    int32_t* out_ssa_right, int64_t* out_flops);

/* Cross-platform hypergraph contraction planner: recursive Fiduccia-Mattheyses
 * bipartitioning + Boltzmann randomized greedy + exact-DP subtree
 * reconfiguration. Output buffers must have length max(0, num_inputs - 1).
 * out_log10_flops and out_log2_peak_size are optional (nullable). */
PHX_COMPUTE_API int32_t phx_compute_tn_hypergraph_path(
    int64_t num_inputs, int64_t num_labels, const int64_t* label_sizes,
    const int64_t* input_offsets, const int32_t* input_labels, int64_t output_count,
    const int32_t* output_labels, int32_t max_trials, double imbalance, double temperature,
    int32_t reconfig_subtree_size, uint64_t seed, double timeout_seconds, int32_t* out_ssa_left,
    int32_t* out_ssa_right, double* out_log10_flops, double* out_log2_peak_size);

/* Automatic greedy minimum-overhead leg slicer for an SSA contraction path.
 * Never slices output labels. Output buffer out_sliced_labels must have length
 * >= max_sliced_labels. Optional outputs may be NULL. */
PHX_COMPUTE_API int32_t phx_compute_tn_auto_slice(
    int64_t num_inputs, int64_t num_labels, const int64_t* label_sizes,
    const int64_t* input_offsets, const int32_t* input_labels, int64_t output_count,
    const int32_t* output_labels, const int32_t* ssa_left, const int32_t* ssa_right,
    int64_t target_max_elements, int64_t max_slices, int32_t max_sliced_labels,
    int32_t* out_sliced_count, int32_t* out_sliced_labels, int64_t* out_residual_max_elements,
    int64_t* out_total_slices, double* out_overhead_ratio);

typedef struct phx_pgm_elim_result phx_pgm_elim_result;

typedef struct phx_pgm_elim_summary {
  int32_t treewidth;
  int64_t max_workspace_elements;
  int64_t total_induced_entries;
  int64_t clique_count;
  int64_t total_clique_entries;
  int64_t total_separator_entries;
} phx_pgm_elim_summary;

/* Variable elimination ordering (ordering_mode: 0=min-fill, 1=min-degree,
 * 2=given), induced scopes, treewidth, workspace bound, and optional maximal
 * clique + Kruskal junction-tree construction.
 * preserve_multiplicity == 0 uses exact distinct-edge fill; nonzero preserves
 * scope edge multiplicity matching legacy scope-scan scoring. */
PHX_COMPUTE_API int32_t phx_compute_pgm_elimination_order(
    int64_t num_vars, int64_t num_factors, const int64_t* factor_offsets,
    const int32_t* factor_vars, const int64_t* cardinalities, int32_t ordering_mode,
    const int32_t* given_order, int32_t preserve_multiplicity, int32_t build_junction_tree,
    phx_pgm_elim_summary* out_summary, phx_pgm_elim_result** out_result);

PHX_COMPUTE_API int32_t phx_compute_pgm_elimination_copy(
    const phx_pgm_elim_result* result, int32_t* out_order, int64_t* out_induced_offsets,
    int32_t* out_induced_vars, int64_t* out_clique_offsets, int32_t* out_clique_vars,
    int64_t* out_separator_offsets, int32_t* out_separator_vars, int32_t* out_parents);

PHX_COMPUTE_API void phx_compute_pgm_elimination_free(phx_pgm_elim_result* result);

/* Build maximal cliques and Kruskal running-intersection junction tree directly
 * from caller-provided induced elimination scopes (CSR of sorted variable IDs).
 * Returns PHX_COMPUTE_INVALID_INPUT if running intersection is violated. */
PHX_COMPUTE_API int32_t phx_compute_pgm_junction_tree(int64_t num_vars, int64_t num_scopes,
                                                      const int64_t* scope_offsets,
                                                      const int32_t* scope_vars,
                                                      phx_pgm_elim_summary* out_summary,
                                                      phx_pgm_elim_result** out_result);

#ifdef __cplusplus
}
#endif

#endif /* PHX_GRAPH_TDA_H */
