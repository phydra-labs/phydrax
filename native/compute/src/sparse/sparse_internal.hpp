//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Internal C++ declarations shared across Layer 2 (phx_sparse_cpu) translation
// units and Layer 4 (sparse_cpu_ffi.cpp).
#pragma once

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "phx_sparse_cpu.h"

namespace phx::compute::sparse {

template <class T>
struct ScalarOps {
  using Real = T;
  static constexpr bool kComplex = false;

  static constexpr T zero() noexcept { return T{0}; }
  static constexpr T one() noexcept { return T{1}; }
  static constexpr T from_real(Real v) noexcept { return v; }
  static constexpr Real real(T v) noexcept { return v; }
  static constexpr Real imag(T) noexcept { return Real{0}; }
  static constexpr T conj(T v) noexcept { return v; }
  static constexpr Real abs2(T v) noexcept { return v * v; }
  static Real abs(T v) noexcept { return std::abs(v); }
  static bool is_finite(T v) noexcept { return std::isfinite(v); }
  static constexpr bool is_zero(T v) noexcept { return v == T{0}; }
};

template <class R>
struct ScalarOps<std::complex<R>> {
  using Real = R;
  static constexpr bool kComplex = true;

  static constexpr std::complex<R> zero() noexcept { return std::complex<R>{R{0}, R{0}}; }
  static constexpr std::complex<R> one() noexcept { return std::complex<R>{R{1}, R{0}}; }
  static constexpr std::complex<R> from_real(R v) noexcept { return std::complex<R>{v, R{0}}; }
  static constexpr R real(std::complex<R> v) noexcept { return v.real(); }
  static constexpr R imag(std::complex<R> v) noexcept { return v.imag(); }
  static constexpr std::complex<R> conj(std::complex<R> v) noexcept {
    return std::complex<R>{v.real(), -v.imag()};
  }
  static constexpr R abs2(std::complex<R> v) noexcept {
    return v.real() * v.real() + v.imag() * v.imag();
  }
  static R abs(std::complex<R> v) noexcept { return std::hypot(v.real(), v.imag()); }
  static bool is_finite(std::complex<R> v) noexcept {
    return std::isfinite(v.real()) && std::isfinite(v.imag());
  }
  static constexpr bool is_zero(std::complex<R> v) noexcept {
    return v.real() == R{0} && v.imag() == R{0};
  }
};

inline std::size_t dtype_itemsize(int32_t dtype_code) noexcept {
  switch (dtype_code) {
    case PHX_SPARSE_F32:
      return sizeof(float);
    case PHX_SPARSE_F64:
      return sizeof(double);
    case PHX_SPARSE_C64:
      return sizeof(std::complex<float>);
    case PHX_SPARSE_C128:
      return sizeof(std::complex<double>);
    default:
      return 0;
  }
}

inline bool dtype_is_complex(int32_t dtype_code) noexcept {
  return dtype_code == PHX_SPARSE_C64 || dtype_code == PHX_SPARSE_C128;
}

inline int64_t integer_sqrt_floor(int64_t value) noexcept {
  if (value <= 0) return 0;
  auto r = static_cast<int64_t>(std::sqrt(static_cast<double>(value)));
  while (r > 0 && r > value / r) {
    --r;
  }
  while ((r + 1) <= value / (r + 1)) {
    ++r;
  }
  return r;
}

// ------------------------------------------------------------------ Ordering
int32_t sparse_amd_impl(int64_t size, const int64_t* indptr, const int64_t* indices, int64_t nnz,
                        int64_t work_limit, int64_t* out_permutation, int64_t* out_work,
                        int32_t* out_refusal_kind);

int32_t sparse_colamd_impl(int64_t n_rows, int64_t n_cols, const int64_t* indptr,
                           const int64_t* indices, int64_t nnz, int64_t work_limit,
                           int64_t* out_permutation, int64_t* out_work, int32_t* out_refusal_kind);

int32_t sparse_rcm_impl(int64_t size, const int64_t* indptr, const int64_t* indices, int64_t nnz,
                        int64_t work_limit, int64_t* out_permutation, int64_t* out_work,
                        int32_t* out_refusal_kind);

int32_t sparse_nested_dissection_impl(int64_t size, const int64_t* indptr, const int64_t* indices,
                                      int64_t nnz, const double* coordinates, int64_t coord_dim,
                                      int64_t leaf_capacity, int64_t separator_capacity,
                                      int64_t work_limit, int64_t* out_permutation,
                                      int64_t* out_separator_sizes, int64_t* out_num_separators,
                                      int64_t* out_leaf_sizes, int64_t* out_num_leaves,
                                      int64_t* out_work, int32_t* out_refusal_kind,
                                      int64_t* out_refusal_value);

// ------------------------------------------------------------------ Symbolic
int32_t sparse_column_etree_counts_impl(int64_t n_rows, int64_t n_cols, const int64_t* indptr,
                                        const int64_t* indices, int64_t nnz,
                                        const int64_t* inverse_col_perm, int64_t* out_parent,
                                        int64_t* out_postorder, int64_t* out_counts,
                                        int32_t* out_structurally_nonsingular);

int32_t sparse_supernodal_counts_impl(int64_t size, const int64_t* indptr, const int64_t* indices,
                                      int64_t nnz, const int64_t* inverse_perm,
                                      int64_t* out_post_parent, int64_t* out_postorder,
                                      int64_t* out_column_counts, int64_t* out_lower_indptr,
                                      int64_t* out_lower_indices, int64_t* out_lower_nnz,
                                      int64_t* out_source_rows, int64_t* out_source_columns,
                                      int64_t* out_source_positions, uint8_t* out_source_conjugate,
                                      int64_t* out_num_pairs, int64_t* out_supernode_columns,
                                      int64_t* out_row_counts, int64_t* out_num_supernodes);

int32_t sparse_supernodal_analyze_impl(
    int64_t size, int64_t num_supernodes, int64_t num_pairs, int64_t rows_total,
    const int64_t* permutation, const int64_t* post_parent, const int64_t* postorder,
    const int64_t* lower_indptr, const int64_t* lower_indices, const int64_t* source_rows,
    const int64_t* source_columns, const int64_t* supernode_columns, const int64_t* row_counts,
    int64_t* out_elimination, int64_t* out_row_offsets, int64_t* out_rows,
    int64_t* out_value_offsets, int64_t* out_update_offsets, int64_t* out_relative,
    uint8_t* out_contiguous_update, int64_t* out_child_counts, int64_t* out_input_targets,
    int64_t* out_diagonal_targets, int64_t* out_factor_size, int64_t* out_factor_flops,
    int64_t* out_solve_flops, int64_t* out_front_entries, int64_t* out_stack_entries);

int32_t sparse_ilu_symbolic_impl(int64_t size, const int64_t* indptr, const int64_t* indices,
                                 int64_t nnz, const int64_t* permutation, int32_t is_cholesky,
                                 int64_t fill_level, const phx_sparse_ilu_symbolic_caps* caps,
                                 phx_sparse_ilu_symbolic_out* out);

int32_t sparse_triangular_levels_impl(int64_t size, const int64_t* indptr, const int64_t* indices,
                                      int64_t nnz, int32_t is_upper, int32_t unit_diagonal,
                                      phx_sparse_triangular_levels_out* out);

int32_t sparse_ata_kkt_pattern_impl(int64_t n, int64_t m, int64_t num_zero_rows,
                                    const int64_t* zero_rows, const int64_t* a_rows,
                                    const int64_t* a_cols, const int64_t* a_edges, int64_t a_nnz,
                                    const int64_t* q_rows, const int64_t* q_cols, int64_t q_nnz,
                                    int64_t num_blocks, const int64_t* block_starts,
                                    const int64_t* block_stops, const int32_t* block_kinds,
                                    int64_t max_symbolic_work, phx_sparse_ata_kkt_out* out);

int32_t sparse_augmented_kkt_pattern_impl(int64_t n, int64_t nc, int64_t nd,
                                          const int32_t* equality_indices,
                                          const int32_t* general_indices, const int32_t* h_rows,
                                          const int32_t* h_cols, int64_t h_nnz,
                                          const int32_t* j_rows, const int32_t* j_cols,
                                          int64_t j_nnz, phx_sparse_augmented_kkt_out* out);

// --------------------------------------------------------- Supernodal Numeric
int32_t supernodal_factor_impl(int32_t dtype_code, int64_t batch_count,
                               const phx_sparse_supernodal_view* view, const void* values,
                               double diagonal_shift, double pivot_tolerance,
                               int32_t allow_replacement, double replacement_value,
                               void* out_panels, int32_t* out_status, void* out_minimum_pivot,
                               int32_t* out_replaced, int32_t* out_rejected, int32_t* out_nonzeros,
                               uint8_t* out_finite, int32_t* out_minimum_position,
                               int8_t* out_pivot_kinds);

int32_t supernodal_solve_impl(int32_t panels_dtype_code, int32_t rhs_dtype_code,
                              int32_t out_dtype_code, int64_t batch_count, int64_t nrhs,
                              const phx_sparse_supernodal_view* view, const void* panels,
                              const void* rhs, void* out_solution, int32_t* out_forward_status,
                              int32_t* out_backward_status);

int32_t supernodal_tangent_impl(int32_t panels_dtype_code, int32_t seed_dtype_code,
                                int32_t out_dtype_code, int64_t batch_count,
                                const phx_sparse_supernodal_view* view, const void* panels,
                                const int8_t* pivot_kinds, const void* seed, void* out_tangents);

int32_t supernodal_product_impl(int32_t left_dtype_code, int32_t right_dtype_code,
                                int32_t out_dtype_code, int64_t batch_count,
                                const phx_sparse_supernodal_view* view, const void* left,
                                const void* right, void* out_product);

// -------------------------------------------------- Unpadded CSR ILU/IC/SpTRSV
int32_t sparse_csr_trsv_impl(int32_t dtype_code, int64_t batch_count, int64_t size, int64_t nnz,
                             int64_t nrhs, const int64_t* indptr, const int64_t* indices,
                             const int64_t* diagonal_positions, const void* values, const void* rhs,
                             int32_t is_upper, int32_t unit_diagonal, int32_t conjugate,
                             double pivot_tolerance, void* out_solution, int32_t* out_status,
                             void* out_minimum_pivot, uint8_t* out_finite);

// Direct unpadded CSR triangular solve with pre-split off_values and safe_diagonal
// (used by CPU XLA FFI handler phydrax_cpu_sparse_trsv_* inside custom_linear_solve).
template <class T>
void sparse_csr_trsv_split_batch(int64_t batch_count, int64_t size, int64_t nnz, int64_t nrhs,
                                 const int64_t* indptr, const int64_t* indices, const T* off_values,
                                 int64_t off_stride, const T* safe_diagonal, int64_t diag_stride,
                                 const T* rhs, int64_t rhs_stride, bool is_upper, T* out_solution);

int32_t sparse_csr_elim_impl(
    int32_t dtype_code, int64_t batch_count, int64_t size, int64_t factor_nnz, int64_t input_nnz,
    int64_t strictly_lower_nnz, const int64_t* factor_indptr, const int64_t* factor_indices,
    const int64_t* factor_rows, const int64_t* diagonal_positions, const int64_t* input_positions,
    const uint8_t* input_conjugate, const int64_t* column_offsets, const int64_t* column_positions,
    const void* input_values, int32_t is_cholesky, double diagonal_shift, double pivot_tolerance,
    double drop_tolerance, int64_t maximum_fill_per_row, int32_t allow_replacement,
    double replacement_value, void* out_values, int32_t* out_status, void* out_minimum_pivot,
    int32_t* out_replaced, int32_t* out_rejected, int32_t* out_dropped);

// ------------------------------------------------------------------ AMG Setup
int32_t amg_strength_graph_impl(int32_t dtype_code, int32_t mode, int64_t size,
                                const int64_t* indptr, const int64_t* indices, const void* values,
                                int64_t nnz, int64_t num_blocks, const int64_t* block_offsets,
                                double threshold, int64_t out_capacity, int64_t* out_indptr,
                                int64_t* out_indices, double* out_weights, int64_t* out_nnz,
                                int64_t* out_in_degree);

int32_t amg_vanek_aggregates_impl(int64_t size, const int64_t* indptr, const int64_t* indices,
                                  const double* weights, int64_t nnz, int64_t* out_aggregate,
                                  int64_t* out_num_aggregates);

int32_t amg_pairwise_match_impl(int64_t size, const int64_t* indptr, const int64_t* indices,
                                const double* weights, int64_t nnz, int32_t drop_isolated,
                                const int64_t* node_priority, int64_t* out_aggregate,
                                int64_t* out_num_coarse);

int32_t amg_tentative_prolongator_impl(int32_t dtype_code, int64_t n_fine, int64_t n_candidates,
                                       int64_t num_aggregates, const int64_t* aggregate,
                                       const void* candidates, int32_t has_rank_tolerance,
                                       double rank_tolerance, int32_t parallelism,
                                       int64_t* out_indptr, int64_t* out_indices, void* out_values,
                                       int64_t* out_nnz, void* out_coarse_candidates,
                                       int64_t* out_coarse_size, int64_t* out_ranks);

int32_t amg_arnoldi_radius_impl(int32_t dtype_code, int64_t size, const int64_t* indptr,
                                const int64_t* indices, const void* values, int64_t nnz,
                                int64_t max_steps, double* out_radius);

int32_t amg_galerkin_rap_impl(int32_t dtype_code, int64_t r_rows, int64_t a_rows, int64_t a_cols,
                              int64_t p_cols, const int64_t* r_indptr, const int64_t* r_indices,
                              const void* r_values, int64_t r_nnz, const int64_t* a_indptr,
                              const int64_t* a_indices, const void* a_values, int64_t a_nnz,
                              const int64_t* p_indptr, const int64_t* p_indices,
                              const void* p_values, int64_t p_nnz, int32_t drop_zeros,
                              int32_t parallelism, int64_t out_capacity, int64_t* out_indptr,
                              int64_t* out_indices, void* out_values, int64_t* out_nnz);

// Shared Hopcroft-Karp helper used by both ordering (Konig cover) and symbolic
// (structural rank).
int64_t hopcroft_karp_matching(int64_t n_left, int64_t n_right, const int64_t* indptr,
                               const int64_t* indices, int64_t* match_left, int64_t* match_right);

}  // namespace phx::compute::sparse
