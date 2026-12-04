//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Plain C ABI entry points for Layer 2 (phx_sparse_cpu). Every entry point
// executes inside phx::compute::guarded so no C++ exception crosses the ABI.
#include "phx_sparse_cpu.h"

#include <cstdint>

#include "base/capi_guard.hpp"
#include "sparse/sparse_internal.hpp"

extern "C" {

PHX_COMPUTE_API int32_t phx_compute_sparse_amd(int64_t size, const int64_t* indptr,
                                               const int64_t* indices, int64_t nnz,
                                               int64_t work_limit, int64_t* out_permutation,
                                               int64_t* out_work, int32_t* out_refusal_kind) {
  return phx::compute::guarded([&]() {
    return phx::compute::sparse::sparse_amd_impl(size, indptr, indices, nnz, work_limit,
                                                 out_permutation, out_work, out_refusal_kind);
  });
}

PHX_COMPUTE_API int32_t phx_compute_sparse_colamd(int64_t n_rows, int64_t n_cols,
                                                  const int64_t* indptr, const int64_t* indices,
                                                  int64_t nnz, int64_t work_limit,
                                                  int64_t* out_permutation, int64_t* out_work,
                                                  int32_t* out_refusal_kind) {
  return phx::compute::guarded([&]() {
    return phx::compute::sparse::sparse_colamd_impl(n_rows, n_cols, indptr, indices, nnz,
                                                    work_limit, out_permutation, out_work,
                                                    out_refusal_kind);
  });
}

PHX_COMPUTE_API int32_t phx_compute_sparse_rcm(int64_t size, const int64_t* indptr,
                                               const int64_t* indices, int64_t nnz,
                                               int64_t work_limit, int64_t* out_permutation,
                                               int64_t* out_work, int32_t* out_refusal_kind) {
  return phx::compute::guarded([&]() {
    return phx::compute::sparse::sparse_rcm_impl(size, indptr, indices, nnz, work_limit,
                                                 out_permutation, out_work, out_refusal_kind);
  });
}

PHX_COMPUTE_API int32_t phx_compute_sparse_nested_dissection(
    int64_t size, const int64_t* indptr, const int64_t* indices, int64_t nnz,
    const double* coordinates, int64_t coord_dim, int64_t leaf_capacity, int64_t separator_capacity,
    int64_t work_limit, int64_t* out_permutation, int64_t* out_separator_sizes,
    int64_t* out_num_separators, int64_t* out_leaf_sizes, int64_t* out_num_leaves,
    int64_t* out_work, int32_t* out_refusal_kind, int64_t* out_refusal_value) {
  return phx::compute::guarded([&]() {
    return phx::compute::sparse::sparse_nested_dissection_impl(
        size, indptr, indices, nnz, coordinates, coord_dim, leaf_capacity, separator_capacity,
        work_limit, out_permutation, out_separator_sizes, out_num_separators, out_leaf_sizes,
        out_num_leaves, out_work, out_refusal_kind, out_refusal_value);
  });
}

PHX_COMPUTE_API int32_t phx_compute_sparse_column_etree_counts(
    int64_t n_rows, int64_t n_cols, const int64_t* indptr, const int64_t* indices, int64_t nnz,
    const int64_t* inverse_col_perm, int64_t* out_parent, int64_t* out_postorder,
    int64_t* out_counts, int32_t* out_structurally_nonsingular) {
  return phx::compute::guarded([&]() {
    return phx::compute::sparse::sparse_column_etree_counts_impl(
        n_rows, n_cols, indptr, indices, nnz, inverse_col_perm, out_parent, out_postorder,
        out_counts, out_structurally_nonsingular);
  });
}

PHX_COMPUTE_API int32_t phx_compute_sparse_supernodal_counts(
    int64_t size, const int64_t* indptr, const int64_t* indices, int64_t nnz,
    const int64_t* inverse_perm, int64_t* out_post_parent, int64_t* out_postorder,
    int64_t* out_column_counts, int64_t* out_lower_indptr, int64_t* out_lower_indices,
    int64_t* out_lower_nnz, int64_t* out_source_rows, int64_t* out_source_columns,
    int64_t* out_source_positions, uint8_t* out_source_conjugate, int64_t* out_num_pairs,
    int64_t* out_supernode_columns, int64_t* out_row_counts, int64_t* out_num_supernodes) {
  return phx::compute::guarded([&]() {
    return phx::compute::sparse::sparse_supernodal_counts_impl(
        size, indptr, indices, nnz, inverse_perm, out_post_parent, out_postorder, out_column_counts,
        out_lower_indptr, out_lower_indices, out_lower_nnz, out_source_rows, out_source_columns,
        out_source_positions, out_source_conjugate, out_num_pairs, out_supernode_columns,
        out_row_counts, out_num_supernodes);
  });
}

PHX_COMPUTE_API int32_t phx_compute_sparse_supernodal_analyze(
    int64_t size, int64_t num_supernodes, int64_t num_pairs, int64_t rows_total,
    const int64_t* permutation, const int64_t* post_parent, const int64_t* postorder,
    const int64_t* lower_indptr, const int64_t* lower_indices, const int64_t* source_rows,
    const int64_t* source_columns, const int64_t* supernode_columns, const int64_t* row_counts,
    int64_t* out_elimination, int64_t* out_row_offsets, int64_t* out_rows,
    int64_t* out_value_offsets, int64_t* out_update_offsets, int64_t* out_relative,
    uint8_t* out_contiguous_update, int64_t* out_child_counts, int64_t* out_input_targets,
    int64_t* out_diagonal_targets, int64_t* out_factor_size, int64_t* out_factor_flops,
    int64_t* out_solve_flops, int64_t* out_front_entries, int64_t* out_stack_entries) {
  return phx::compute::guarded([&]() {
    return phx::compute::sparse::sparse_supernodal_analyze_impl(
        size, num_supernodes, num_pairs, rows_total, permutation, post_parent, postorder,
        lower_indptr, lower_indices, source_rows, source_columns, supernode_columns, row_counts,
        out_elimination, out_row_offsets, out_rows, out_value_offsets, out_update_offsets,
        out_relative, out_contiguous_update, out_child_counts, out_input_targets,
        out_diagonal_targets, out_factor_size, out_factor_flops, out_solve_flops, out_front_entries,
        out_stack_entries);
  });
}

PHX_COMPUTE_API int32_t phx_compute_sparse_ilu_symbolic(int64_t size, const int64_t* indptr,
                                                        const int64_t* indices, int64_t nnz,
                                                        const int64_t* permutation,
                                                        int32_t is_cholesky, int64_t fill_level,
                                                        const phx_sparse_ilu_symbolic_caps* caps,
                                                        phx_sparse_ilu_symbolic_out* out) {
  return phx::compute::guarded([&]() {
    return phx::compute::sparse::sparse_ilu_symbolic_impl(size, indptr, indices, nnz, permutation,
                                                          is_cholesky, fill_level, caps, out);
  });
}

PHX_COMPUTE_API int32_t phx_compute_sparse_triangular_levels(
    int64_t size, const int64_t* indptr, const int64_t* indices, int64_t nnz, int32_t is_upper,
    int32_t unit_diagonal, phx_sparse_triangular_levels_out* out) {
  return phx::compute::guarded([&]() {
    return phx::compute::sparse::sparse_triangular_levels_impl(size, indptr, indices, nnz, is_upper,
                                                               unit_diagonal, out);
  });
}

PHX_COMPUTE_API int32_t phx_compute_sparse_ata_kkt_pattern(
    int64_t n, int64_t m, int64_t num_zero_rows, const int64_t* zero_rows, const int64_t* a_rows,
    const int64_t* a_cols, const int64_t* a_edges, int64_t a_nnz, const int64_t* q_rows,
    const int64_t* q_cols, int64_t q_nnz, int64_t num_blocks, const int64_t* block_starts,
    const int64_t* block_stops, const int32_t* block_kinds, int64_t max_symbolic_work,
    phx_sparse_ata_kkt_out* out) {
  return phx::compute::guarded([&]() {
    return phx::compute::sparse::sparse_ata_kkt_pattern_impl(
        n, m, num_zero_rows, zero_rows, a_rows, a_cols, a_edges, a_nnz, q_rows, q_cols, q_nnz,
        num_blocks, block_starts, block_stops, block_kinds, max_symbolic_work, out);
  });
}

PHX_COMPUTE_API int32_t phx_compute_sparse_augmented_kkt_pattern(
    int64_t n, int64_t nc, int64_t nd, const int32_t* equality_indices,
    const int32_t* general_indices, const int32_t* h_rows, const int32_t* h_cols, int64_t h_nnz,
    const int32_t* j_rows, const int32_t* j_cols, int64_t j_nnz,
    phx_sparse_augmented_kkt_out* out) {
  return phx::compute::guarded([&]() {
    return phx::compute::sparse::sparse_augmented_kkt_pattern_impl(
        n, nc, nd, equality_indices, general_indices, h_rows, h_cols, h_nnz, j_rows, j_cols, j_nnz,
        out);
  });
}

PHX_COMPUTE_API int32_t phx_compute_supernodal_factor(
    int32_t dtype_code, int64_t batch_count, const phx_sparse_supernodal_view* view,
    const void* values, double diagonal_shift, double pivot_tolerance, int32_t allow_replacement,
    double replacement_value, void* out_panels, int32_t* out_status, void* out_minimum_pivot,
    int32_t* out_replaced, int32_t* out_rejected, int32_t* out_nonzeros, uint8_t* out_finite,
    int32_t* out_minimum_position, int8_t* out_pivot_kinds) {
  return phx::compute::guarded([&]() {
    return phx::compute::sparse::supernodal_factor_impl(
        dtype_code, batch_count, view, values, diagonal_shift, pivot_tolerance, allow_replacement,
        replacement_value, out_panels, out_status, out_minimum_pivot, out_replaced, out_rejected,
        out_nonzeros, out_finite, out_minimum_position, out_pivot_kinds);
  });
}

PHX_COMPUTE_API int32_t phx_compute_supernodal_admit(
    int32_t dtype_code, int64_t batch_count, const phx_sparse_supernodal_view* view,
    const void* values, double diagonal_shift, double pivot_tolerance, int32_t allow_replacement,
    double replacement_value, int32_t* out_status, void* out_minimum_pivot, int32_t* out_replaced,
    int32_t* out_rejected, uint8_t* out_finite) {
  return phx::compute::guarded([&]() {
    return phx::compute::sparse::supernodal_factor_impl(
        dtype_code, batch_count, view, values, diagonal_shift, pivot_tolerance, allow_replacement,
        replacement_value, nullptr, out_status, out_minimum_pivot, out_replaced, out_rejected,
        nullptr, out_finite, nullptr, nullptr);
  });
}

PHX_COMPUTE_API int32_t phx_compute_supernodal_solve(
    int32_t panels_dtype_code, int32_t rhs_dtype_code, int32_t out_dtype_code, int64_t batch_count,
    int64_t nrhs, const phx_sparse_supernodal_view* view, const void* panels, const void* rhs,
    void* out_solution, int32_t* out_forward_status, int32_t* out_backward_status) {
  return phx::compute::guarded([&]() {
    return phx::compute::sparse::supernodal_solve_impl(
        panels_dtype_code, rhs_dtype_code, out_dtype_code, batch_count, nrhs, view, panels, rhs,
        out_solution, out_forward_status, out_backward_status);
  });
}

PHX_COMPUTE_API int32_t phx_compute_supernodal_tangent(
    int32_t panels_dtype_code, int32_t seed_dtype_code, int32_t out_dtype_code, int64_t batch_count,
    const phx_sparse_supernodal_view* view, const void* panels, const int8_t* pivot_kinds,
    const void* seed, void* out_tangents) {
  return phx::compute::guarded([&]() {
    return phx::compute::sparse::supernodal_tangent_impl(panels_dtype_code, seed_dtype_code,
                                                         out_dtype_code, batch_count, view, panels,
                                                         pivot_kinds, seed, out_tangents);
  });
}

PHX_COMPUTE_API int32_t phx_compute_supernodal_product(int32_t left_dtype_code,
                                                       int32_t right_dtype_code,
                                                       int32_t out_dtype_code, int64_t batch_count,
                                                       const phx_sparse_supernodal_view* view,
                                                       const void* left, const void* right,
                                                       void* out_product) {
  return phx::compute::guarded([&]() {
    return phx::compute::sparse::supernodal_product_impl(left_dtype_code, right_dtype_code,
                                                         out_dtype_code, batch_count, view, left,
                                                         right, out_product);
  });
}

PHX_COMPUTE_API int32_t phx_compute_sparse_csr_trsv(
    int32_t dtype_code, int64_t batch_count, int64_t size, int64_t nnz, int64_t nrhs,
    const int64_t* indptr, const int64_t* indices, const int64_t* diagonal_positions,
    const void* values, const void* rhs, int32_t is_upper, int32_t unit_diagonal, int32_t conjugate,
    double pivot_tolerance, void* out_solution, int32_t* out_status, void* out_minimum_pivot,
    uint8_t* out_finite) {
  return phx::compute::guarded([&]() {
    return phx::compute::sparse::sparse_csr_trsv_impl(
        dtype_code, batch_count, size, nnz, nrhs, indptr, indices, diagonal_positions, values, rhs,
        is_upper, unit_diagonal, conjugate, pivot_tolerance, out_solution, out_status,
        out_minimum_pivot, out_finite);
  });
}

PHX_COMPUTE_API int32_t phx_compute_sparse_csr_ilu(
    int32_t dtype_code, int64_t batch_count, int64_t size, int64_t factor_nnz, int64_t input_nnz,
    int64_t strictly_lower_nnz, const int64_t* factor_indptr, const int64_t* factor_indices,
    const int64_t* factor_rows, const int64_t* diagonal_positions, const int64_t* input_positions,
    const uint8_t* input_conjugate, const int64_t* column_offsets, const int64_t* column_positions,
    const void* input_values, double diagonal_shift, double pivot_tolerance, double drop_tolerance,
    int64_t maximum_fill_per_row, int32_t allow_replacement, double replacement_value,
    void* out_values, int32_t* out_status, void* out_minimum_pivot, int32_t* out_replaced,
    int32_t* out_rejected, int32_t* out_dropped) {
  return phx::compute::guarded([&]() {
    return phx::compute::sparse::sparse_csr_elim_impl(
        dtype_code, batch_count, size, factor_nnz, input_nnz, strictly_lower_nnz, factor_indptr,
        factor_indices, factor_rows, diagonal_positions, input_positions, input_conjugate,
        column_offsets, column_positions, input_values, 0, diagonal_shift, pivot_tolerance,
        drop_tolerance, maximum_fill_per_row, allow_replacement, replacement_value, out_values,
        out_status, out_minimum_pivot, out_replaced, out_rejected, out_dropped);
  });
}

PHX_COMPUTE_API int32_t phx_compute_sparse_csr_ic(
    int32_t dtype_code, int64_t batch_count, int64_t size, int64_t factor_nnz, int64_t input_nnz,
    int64_t strictly_lower_nnz, const int64_t* factor_indptr, const int64_t* factor_indices,
    const int64_t* factor_rows, const int64_t* diagonal_positions, const int64_t* input_positions,
    const uint8_t* input_conjugate, const int64_t* column_offsets, const int64_t* column_positions,
    const void* input_values, double diagonal_shift, double pivot_tolerance, double drop_tolerance,
    int64_t maximum_fill_per_row, int32_t allow_replacement, double replacement_value,
    void* out_values, int32_t* out_status, void* out_minimum_pivot, int32_t* out_replaced,
    int32_t* out_rejected, int32_t* out_dropped) {
  return phx::compute::guarded([&]() {
    return phx::compute::sparse::sparse_csr_elim_impl(
        dtype_code, batch_count, size, factor_nnz, input_nnz, strictly_lower_nnz, factor_indptr,
        factor_indices, factor_rows, diagonal_positions, input_positions, input_conjugate,
        column_offsets, column_positions, input_values, 1, diagonal_shift, pivot_tolerance,
        drop_tolerance, maximum_fill_per_row, allow_replacement, replacement_value, out_values,
        out_status, out_minimum_pivot, out_replaced, out_rejected, out_dropped);
  });
}

PHX_COMPUTE_API int32_t phx_compute_amg_strength_graph(
    int32_t dtype_code, int32_t mode, int64_t size, const int64_t* indptr, const int64_t* indices,
    const void* values, int64_t nnz, int64_t num_blocks, const int64_t* block_offsets,
    double threshold, int64_t out_capacity, int64_t* out_indptr, int64_t* out_indices,
    double* out_weights, int64_t* out_nnz, int64_t* out_in_degree) {
  return phx::compute::guarded([&]() {
    return phx::compute::sparse::amg_strength_graph_impl(
        dtype_code, mode, size, indptr, indices, values, nnz, num_blocks, block_offsets, threshold,
        out_capacity, out_indptr, out_indices, out_weights, out_nnz, out_in_degree);
  });
}

PHX_COMPUTE_API int32_t phx_compute_amg_vanek_aggregates(int64_t size, const int64_t* indptr,
                                                         const int64_t* indices,
                                                         const double* weights, int64_t nnz,
                                                         int64_t* out_aggregate,
                                                         int64_t* out_num_aggregates) {
  return phx::compute::guarded([&]() {
    return phx::compute::sparse::amg_vanek_aggregates_impl(size, indptr, indices, weights, nnz,
                                                           out_aggregate, out_num_aggregates);
  });
}

PHX_COMPUTE_API int32_t phx_compute_amg_pairwise_match(
    int64_t size, const int64_t* indptr, const int64_t* indices, const double* weights, int64_t nnz,
    int32_t drop_isolated, const int64_t* node_priority, int64_t* out_aggregate,
    int64_t* out_num_coarse) {
  return phx::compute::guarded([&]() {
    return phx::compute::sparse::amg_pairwise_match_impl(size, indptr, indices, weights, nnz,
                                                         drop_isolated, node_priority,
                                                         out_aggregate, out_num_coarse);
  });
}

PHX_COMPUTE_API int32_t phx_compute_amg_tentative_prolongator(
    int32_t dtype_code, int64_t n_fine, int64_t n_candidates, int64_t num_aggregates,
    const int64_t* aggregate, const void* candidates, int32_t has_rank_tolerance,
    double rank_tolerance, int32_t parallelism, int64_t* out_indptr, int64_t* out_indices,
    void* out_values, int64_t* out_nnz, void* out_coarse_candidates, int64_t* out_coarse_size,
    int64_t* out_ranks) {
  return phx::compute::guarded([&]() {
    return phx::compute::sparse::amg_tentative_prolongator_impl(
        dtype_code, n_fine, n_candidates, num_aggregates, aggregate, candidates, has_rank_tolerance,
        rank_tolerance, parallelism, out_indptr, out_indices, out_values, out_nnz,
        out_coarse_candidates, out_coarse_size, out_ranks);
  });
}

PHX_COMPUTE_API int32_t phx_compute_amg_arnoldi_radius(int32_t dtype_code, int64_t size,
                                                       const int64_t* indptr,
                                                       const int64_t* indices, const void* values,
                                                       int64_t nnz, int64_t max_steps,
                                                       double* out_radius) {
  return phx::compute::guarded([&]() {
    return phx::compute::sparse::amg_arnoldi_radius_impl(dtype_code, size, indptr, indices, values,
                                                         nnz, max_steps, out_radius);
  });
}

PHX_COMPUTE_API int32_t phx_compute_amg_galerkin_rap(
    int32_t dtype_code, int64_t r_rows, int64_t a_rows, int64_t a_cols, int64_t p_cols,
    const int64_t* r_indptr, const int64_t* r_indices, const void* r_values, int64_t r_nnz,
    const int64_t* a_indptr, const int64_t* a_indices, const void* a_values, int64_t a_nnz,
    const int64_t* p_indptr, const int64_t* p_indices, const void* p_values, int64_t p_nnz,
    int32_t drop_zeros, int32_t parallelism, int64_t out_capacity, int64_t* out_indptr,
    int64_t* out_indices, void* out_values, int64_t* out_nnz) {
  return phx::compute::guarded([&]() {
    return phx::compute::sparse::amg_galerkin_rap_impl(
        dtype_code, r_rows, a_rows, a_cols, p_cols, r_indptr, r_indices, r_values, r_nnz, a_indptr,
        a_indices, a_values, a_nnz, p_indptr, p_indices, p_values, p_nnz, drop_zeros, parallelism,
        out_capacity, out_indptr, out_indices, out_values, out_nnz);
  });
}

}  // extern "C"
