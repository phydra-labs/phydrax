/*
 * Copyright © 2026 PHYDRA, Inc. All rights reserved.
 *
 * Layer 3 (Domain CPU — BEM 3D Galerkin & H2/BBFMM/ACA Host Assembly) plain C ABI:
 *  - Precomputed 4D Sauter-Schwab / Duffy (6/5/2 region) Gauss-Legendre rules
 *  - BVH near-pair culling, surface pair classification, and parallel deterministic
 *    3D Galerkin quadrature for real (Laplace, modified Helmholtz) and complex
 *    (outgoing Helmholtz) single- and double-layer kernels
 *  - Host KD-tree lexsort cluster hierarchy and dual-tree block partition
 *    (sphere and bounding-box admissibility)
 *  - Chebyshev tensor-product Lagrange leaf basis and child-to-parent transfer
 *    packing
 *  - Host partially-pivoted ACA with deterministic smallest-index pivot tie-break
 *    and optional QR + core-SVD recompression (callback and native BEM Galerkin)
 *  - Host ExtendedSparseFormPreconditioner CSR/COO assembly and deterministic
 *    duplicate-merging COO-to-CSR conversion
 *
 * All entry points use the phx_compute_status codes from phx_compute_base.h
 * and guarantee that no C++ exception crosses the C ABI.
 */
#ifndef PHX_DOMAIN_BEM_H
#define PHX_DOMAIN_BEM_H

#include <stdint.h>

#include "phx_compute_base.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ================================================= BEM 3D Galerkin Assembly */

enum phx_bem_kernel_kind {
  PHX_BEM_KERNEL_LAPLACE_SINGLE = 0,
  PHX_BEM_KERNEL_LAPLACE_DOUBLE = 1,
  PHX_BEM_KERNEL_MODIFIED_HELMHOLTZ_SINGLE = 2,
  PHX_BEM_KERNEL_MODIFIED_HELMHOLTZ_DOUBLE = 3,
  PHX_BEM_KERNEL_HELMHOLTZ_SINGLE = 4,
  PHX_BEM_KERNEL_HELMHOLTZ_DOUBLE = 5
};

enum phx_bem_duffy_adjacency {
  PHX_BEM_ADJACENCY_COINCIDENT = 0,
  PHX_BEM_ADJACENCY_SHARED_EDGE = 1,
  PHX_BEM_ADJACENCY_SHARED_VERTEX = 2
};

enum phx_bem_failure_code {
  PHX_BEM_FAILURE_NONE = 0,
  PHX_BEM_FAILURE_EXCEPTION_CAPACITY = 1,
  PHX_BEM_FAILURE_PREPARATION_BYTES = 2,
  PHX_BEM_FAILURE_RESIDENT_BYTES = 3,
  PHX_BEM_FAILURE_SINGULAR_POINT_COINCIDENT = 4,
  PHX_BEM_FAILURE_SINGULAR_POINT_SHARED_EDGE = 5,
  PHX_BEM_FAILURE_SINGULAR_POINT_SHARED_VERTEX = 6,
  PHX_BEM_FAILURE_SINGULAR_POINT_NEAR = 7,
  PHX_BEM_FAILURE_SINGULAR_POINT_REGULAR = 8,
  PHX_BEM_FAILURE_TOLERANCE_COINCIDENT = 9,
  PHX_BEM_FAILURE_TOLERANCE_SHARED_EDGE = 10,
  PHX_BEM_FAILURE_TOLERANCE_SHARED_VERTEX = 11,
  PHX_BEM_FAILURE_NEAR_SUBDIVISION_DEPTH = 12,
  PHX_BEM_FAILURE_TOLERANCE_REGULAR = 13
};

typedef struct phx_bem_surface_pairs_result phx_bem_surface_pairs_result;

typedef struct phx_bem_surface_pairs_summary {
  int64_t exception_count;
  int64_t regular_point_count;
  int32_t is_complex;
  int32_t failure_code;
  int64_t counts[5];
  double maximum_errors[5];
  double maximum_tolerances[5];
  int64_t evaluations[5];
  int64_t class_workspace_bytes[5];
  int64_t preparation_workspace_bytes;
  int64_t resident_bytes;
} phx_bem_surface_pairs_summary;

/* Generate a 4D Sauter-Schwab / Duffy product quadrature rule on the reference
 * triangle for coincident (6 regions), shared-edge (5 regions), or
 * shared-vertex (2 regions) adjacency.
 *
 * Output arrays (out_test_points [N, 2], out_trial_points [N, 2],
 * out_weights [N]) may all be NULL to query *out_point_count only. Otherwise
 * capacity must be >= *out_point_count.
 */
PHX_COMPUTE_API int32_t phx_compute_bem_duffy_rule(int32_t order, int32_t adjacency,
                                                   int64_t capacity, int64_t* out_point_count,
                                                   double* out_test_points,
                                                   double* out_trial_points, double* out_weights);

/* Classify all 3D triangular surface pairs via BVH near-pair culling and
 * integrate non-regular pairs (coincident / shared-edge / shared-vertex /
 * adaptive subdivided near) plus optional regular-pair error verification.
 *
 * Supports real (Laplace, modified Helmholtz) and complex (outgoing Helmholtz)
 * single- and double-layer kernels. Uses phx::compute::parallel_for with
 * deterministic chunk reductions so outputs are bit-identical across
 * parallelism values.
 *
 * If max_preparation_workspace_bytes <= 0 or max_resident_bytes <= 0, the
 * corresponding byte budget check is disabled. On domain refusal (capacity,
 * byte budgets, tolerance, near subdivision depth, or singular point),
 * out_summary->failure_code records the exact canonical failure code and
 * *out_result is set to NULL.
 */
PHX_COMPUTE_API int32_t phx_compute_bem_prepare_surface_pairs_3d(
    int64_t num_vertices, const double* vertices, int64_t num_faces, const int32_t* faces,
    int32_t kernel_kind, double kernel_parameter, int32_t regular_order, int32_t singular_order,
    int32_t near_order, double near_ratio, int32_t near_max_depth, double absolute_tolerance,
    double relative_tolerance, int64_t max_exception_pairs, int64_t max_preparation_workspace_bytes,
    int64_t max_resident_bytes, int32_t verify_regular_pairs, int32_t parallelism,
    phx_bem_surface_pairs_summary* out_summary, phx_bem_surface_pairs_result** out_result);

/* Copy arrays from a prepared 3D surface-pairs handle into caller buffers.
 * Any individual output pointer may be NULL to skip copying that array.
 * For complex kernels, out_values receives 2 * exception_count interleaved
 * (real, imag) doubles matching complex128 layout.
 */
PHX_COMPUTE_API int32_t phx_compute_bem_surface_pairs_copy(
    const phx_bem_surface_pairs_result* result, int64_t* out_exception_keys, int32_t* out_targets,
    int32_t* out_sources, int32_t* out_classes, double* out_values, double* out_regular_points,
    double* out_regular_weights);

PHX_COMPUTE_API void phx_compute_bem_surface_pairs_free(phx_bem_surface_pairs_result* result);

/* ======================================= Host H2 KD-Tree & Block Partition */

enum phx_h2_admissibility_kind { PHX_H2_ADMISSIBILITY_SPHERE = 0, PHX_H2_ADMISSIBILITY_BOX = 1 };

typedef struct phx_h2_kdtree_result phx_h2_kdtree_result;

typedef struct phx_h2_kdtree_summary {
  int64_t cluster_count;
  int64_t point_count;
  int32_t dim;
  int32_t max_depth;
  int32_t root_index;
} phx_h2_kdtree_summary;

/* Build a deterministic binary KD-tree via longest-axis lexsort split
 * (primary: coordinate along argmax(upper - lower), tie-break: original index).
 * Every cluster's point indices form a contiguous slice
 * permutation[index_offsets[c] .. index_offsets[c] + index_counts[c]).
 *
 * regular_points is optional (NULL when unused); when provided, it has shape
 * (num_points, quad_points_per_item, dim) and sets
 * basis_scale = max(0.5 * quad_diameter, 0.5 * diameter, eps).
 */
PHX_COMPUTE_API int32_t phx_compute_h2_kdtree_build(
    int64_t num_points, int32_t dim, const double* points, int64_t quad_points_per_item,
    const double* regular_points, int32_t leaf_size, int32_t maximum_depth,
    phx_h2_kdtree_summary* out_summary, phx_h2_kdtree_result** out_result);

PHX_COMPUTE_API int32_t phx_compute_h2_kdtree_copy(
    const phx_h2_kdtree_result* result, int32_t* out_permutation, int64_t* out_index_offsets,
    int64_t* out_index_counts, double* out_centers, double* out_lower, double* out_upper,
    double* out_diameters, double* out_basis_scales, int32_t* out_depths, int32_t* out_parents,
    int32_t* out_left_children, int32_t* out_right_children);

PHX_COMPUTE_API void phx_compute_h2_kdtree_free(phx_h2_kdtree_result* result);

typedef struct phx_h2_block_partition_result phx_h2_block_partition_result;

typedef struct phx_h2_block_partition_summary {
  int64_t far_count;
  int64_t near_count;
} phx_h2_block_partition_summary;

/* Dual-tree preorder block partition supporting arbitrary-arity trees and both
 * sphere admissibility (centers + diameters) and axis-aligned box admissibility
 * (lower + upper + diameters). Returns PHX_COMPUTE_CAPACITY_EXCEEDED if the
 * block count reaches maximum_blocks.
 */
PHX_COMPUTE_API int32_t phx_compute_h2_block_partition(
    int32_t dim, int32_t admissibility_kind, double admissibility, int64_t maximum_blocks,
    int64_t target_cluster_count, int32_t target_root, const double* target_centers,
    const double* target_lower, const double* target_upper, const double* target_diameters,
    const int64_t* target_child_offsets, const int32_t* target_children,
    int64_t source_cluster_count, int32_t source_root, const double* source_centers,
    const double* source_lower, const double* source_upper, const double* source_diameters,
    const int64_t* source_child_offsets, const int32_t* source_children,
    phx_h2_block_partition_summary* out_summary, phx_h2_block_partition_result** out_result);

PHX_COMPUTE_API int32_t phx_compute_h2_block_partition_copy(
    const phx_h2_block_partition_result* result, int32_t* out_far_targets, int32_t* out_far_sources,
    int32_t* out_near_targets, int32_t* out_near_sources);

PHX_COMPUTE_API void phx_compute_h2_block_partition_free(phx_h2_block_partition_result* result);

/* Pack Chebyshev tensor-product Lagrange leaf interpolation bases and
 * child-to-parent transfer matrices for a 1D/2D/3D cluster tree.
 *
 * leaf_bases receives shape (leaf_count, max_leaf_size, order^dim).
 * edge_transfers receives shape (edge_count, order^dim, order^dim).
 */
PHX_COMPUTE_API int32_t phx_compute_h2_chebyshev_pack(
    int32_t dim, int32_t order, int64_t point_count, const double* points, int64_t cluster_count,
    const double* cluster_lower, const double* cluster_upper, int64_t leaf_count,
    int64_t max_leaf_size, const int32_t* leaf_cluster_ids, const int32_t* leaf_sizes,
    const int32_t* leaf_point_indices, int64_t edge_count, const int32_t* edge_children,
    const int32_t* edge_parents, double* out_leaf_bases, double* out_edge_transfers);

/* ========================================= Host Partially-Pivoted ACA + SVD */

/* Row or column evaluation callback. Writes cols (or rows) values into
 * out_values (double[n] if real, interleaved double[2*n] if complex).
 * Must return PHX_COMPUTE_OK on success or a nonzero phx_compute_status.
 */
typedef int32_t (*phx_aca_eval_callback)(void* context, int64_t index, double* out_values);

typedef struct phx_aca_result phx_aca_result;

typedef struct phx_aca_summary {
  int64_t rank;
  int64_t aca_rank;
  int64_t row_evaluations;
  int64_t column_evaluations;
  double estimated_relative_error;
  int32_t converged;
  int32_t is_complex;
} phx_aca_summary;

/* Host partially-pivoted ACA producing U @ V^T (transpose, not Hermitian)
 * with deterministic smallest-index argmax pivot tie-break and optional
 * thin-QR + core-SVD recompression using phx_blas_table / pure-C++ fallback.
 *
 * If initial_row0 is non-NULL, it supplies pre-evaluated row 0 (and counts as
 * row_evaluations = 1) so callers that already probed row 0 do not re-evaluate.
 */
PHX_COMPUTE_API int32_t phx_compute_aca_partial(int64_t rows, int64_t cols, int32_t is_complex,
                                                double tolerance, int64_t maximum_rank,
                                                int32_t recompress, const double* initial_row0,
                                                phx_aca_eval_callback eval_row,
                                                phx_aca_eval_callback eval_col, void* context,
                                                phx_aca_summary* out_summary,
                                                phx_aca_result** out_result);

/* Zero-callback native partially-pivoted ACA on a 3D Laplace DP0 Galerkin
 * admissible block using prepared regular quadrature and sorted exception keys.
 */
PHX_COMPUTE_API int32_t phx_compute_aca_bem_galerkin_block(
    int64_t face_count, int64_t quad_count, const double* regular_points,
    const double* regular_weights, int64_t exception_count, const int64_t* exception_keys,
    const double* exception_values, const double* areas, int32_t strong_formulation,
    int64_t target_count, const int32_t* target_indices, int64_t source_count,
    const int32_t* source_indices, double tolerance, int64_t maximum_rank, int32_t recompress,
    phx_aca_summary* out_summary, phx_aca_result** out_result);

PHX_COMPUTE_API int32_t phx_compute_aca_copy(const phx_aca_result* result, double* out_left_factor,
                                             double* out_right_factor, double* out_singular_values);

PHX_COMPUTE_API void phx_compute_aca_free(phx_aca_result* result);

/* ============================== Extended Sparse Form Preconditioner Assembly */

typedef struct phx_h2_extended_sparse_result phx_h2_extended_sparse_result;

typedef struct phx_h2_extended_sparse_summary {
  int64_t extended_size;
  int64_t nnz;
  int32_t is_complex;
} phx_h2_extended_sparse_summary;

/* Assemble the complete ExtendedSparseFormPreconditioner sparse matrix in
 * deterministic sorted (row, col) CSR + COO format, summing duplicates in
 * canonical insertion order and honoring entry_drop_tolerance (diagonal
 * entries are never dropped).
 */
PHX_COMPUTE_API int32_t phx_compute_h2_extended_sparse_assemble(
    int64_t extended_size, int64_t n_dof, int32_t channels, int32_t is_complex,
    double total_shift_re, double total_shift_im, double entry_drop_tolerance, int64_t num_near,
    const int64_t* near_row_offsets, const int32_t* near_rows, const int64_t* near_col_offsets,
    const int32_t* near_cols, const int64_t* near_val_offsets, const double* near_vals,
    int64_t num_active_leaves, const int64_t* leaf_dof_offsets, const int32_t* leaf_dofs,
    const int32_t* leaf_l_starts, const int32_t* leaf_m_starts, const int32_t* leaf_ranks,
    const int64_t* leaf_q_offsets, const double* leaf_q, int64_t num_transfers,
    const int32_t* transfer_m_c, const int32_t* transfer_l_c, const int32_t* transfer_m_p,
    const int32_t* transfer_l_p, const int32_t* transfer_r_c, const int32_t* transfer_r_p,
    const int64_t* transfer_t_offsets, const double* transfer_t, int64_t num_m2l, int32_t k_nodes,
    const int32_t* m2l_l_starts, const int32_t* m2l_m_starts, const int32_t* m2l_r_t,
    const int32_t* m2l_r_s, const int64_t* m2l_rt_offsets, const double* m2l_rt,
    const int64_t* m2l_rs_offsets, const double* m2l_rs, const double* m2l_c,
    phx_h2_extended_sparse_summary* out_summary, phx_h2_extended_sparse_result** out_result);

/* Deterministically sort and merge duplicate COO entries into canonical
 * sorted (row, col) CSR + COO format. When filter_input != 0, drops exact
 * zeros and off-diagonal entries with |val| < entry_drop_tolerance before
 * summing duplicates.
 */
PHX_COMPUTE_API int32_t phx_compute_coo_merge_csr(int64_t num_rows, int64_t num_cols,
                                                  int64_t input_nnz, int32_t is_complex,
                                                  const int32_t* in_rows, const int32_t* in_cols,
                                                  const double* in_vals,
                                                  double entry_drop_tolerance, int32_t filter_input,
                                                  phx_h2_extended_sparse_summary* out_summary,
                                                  phx_h2_extended_sparse_result** out_result);

/* Copy CSR indptr (length extended_size + 1), sorted COO rows/cols (length
 * nnz), and values (length nnz or 2 * nnz if complex). Any output pointer may
 * be NULL to skip copying that buffer.
 */
PHX_COMPUTE_API int32_t phx_compute_h2_extended_sparse_copy(
    const phx_h2_extended_sparse_result* result, int64_t* out_indptr, int32_t* out_rows,
    int32_t* out_cols, double* out_vals);

PHX_COMPUTE_API void phx_compute_h2_extended_sparse_free(phx_h2_extended_sparse_result* result);

#ifdef __cplusplus
}
#endif

#endif /* PHX_DOMAIN_BEM_H */
