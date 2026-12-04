//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Layer 4 stateless CPU XLA FFI handlers for supernodal Cholesky (factor,
// admit, solve, tangent, product), unpadded CSR triangular solve (SpTRSV), and
// unpadded CSR elimination (ILU/ILUT/IC/LU).
//
// Every handler receives immutable index arrays as FFI operands so handlers are
// 100% pure, stateless, thread-safe, and safe under vmap_method="broadcast_all".
#if defined(PHX_COMPUTE_HAS_XLA_FFI) && PHX_COMPUTE_HAS_XLA_FFI

#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <string>
#include <vector>

#include <xla/ffi/api/ffi.h>

#include "ffi/compute_ffi_registry.hpp"
#include "phx_compute_base.h"
#include "phx_sparse_cpu.h"
#include "sparse/sparse_internal.hpp"

namespace {

namespace ffi = xla::ffi;
namespace sp = phx::compute::sparse;

template <ffi::DataType DT>
constexpr int32_t to_sparse_dtype() noexcept {
  if constexpr (DT == ffi::F32) return PHX_SPARSE_F32;
  if constexpr (DT == ffi::F64) return PHX_SPARSE_F64;
  if constexpr (DT == ffi::C64) return PHX_SPARSE_C64;
  return PHX_SPARSE_C128;
}

template <class Buf>
int64_t trailing_dim(const Buf& buf) noexcept {
  const auto dims = buf.dimensions();
  return dims.size() == 0 ? 0 : dims[dims.size() - 1];
}

template <class Buf>
int64_t leading_product(const Buf& buf, std::size_t trailing_rank) noexcept {
  const auto dims = buf.dimensions();
  if (dims.size() < trailing_rank) return -1;
  int64_t prod = 1;
  const std::size_t n_lead = dims.size() - trailing_rank;
  for (std::size_t i = 0; i < n_lead; ++i)
    prod *= dims[i];
  return prod;
}

template <class Buf>
const auto* safe_data(const Buf& buf) noexcept {
  return buf.element_count() > 0 ? buf.typed_data() : nullptr;
}

template <class Buf>
auto* safe_mut_data(Buf& buf) noexcept {
  return buf->element_count() > 0 ? buf->typed_data() : nullptr;
}

ffi::Error map_status(int32_t status, const char* op) {
  if (status == PHX_COMPUTE_OK) return ffi::Error::Success();
  if (status == PHX_COMPUTE_ALLOCATION_FAILURE) {
    return ffi::Error(ffi::ErrorCode::kResourceExhausted,
                      std::string(op) + ": native allocation failure.");
  }
  if (status == PHX_COMPUTE_INVALID_ARGUMENT || status == PHX_COMPUTE_INVALID_INPUT) {
    return ffi::Error::InvalidArgument(std::string(op) + ": invalid native sparse input.");
  }
  return ffi::Error::Internal(std::string(op) + ": native sparse call failed with status " +
                              std::to_string(status) + ".");
}

template <class Body>
ffi::Error ffi_guarded(const char* op, Body&& body) noexcept {
  try {
    return body();
  } catch (const std::bad_alloc&) {
    return ffi::Error(ffi::ErrorCode::kResourceExhausted,
                      std::string(op) + ": native allocation failure.");
  } catch (const std::exception& exc) {
    return ffi::Error::Internal(std::string(op) + ": " + exc.what());
  } catch (...) {
    return ffi::Error::Internal(std::string(op) + ": unexpected native error.");
  }
}

// -------------------------------------------------- Supernodal Factor / Admit

template <ffi::DataType DT>
ffi::Error supernodal_factor_handler(
    ffi::Buffer<ffi::S64> supernode_columns, ffi::Buffer<ffi::S64> row_offsets,
    ffi::Buffer<ffi::S64> value_offsets, ffi::Buffer<ffi::S64> update_offsets,
    ffi::Buffer<ffi::S64> relative, ffi::Buffer<ffi::U8> contiguous_update,
    ffi::Buffer<ffi::S64> child_counts, ffi::Buffer<ffi::S64> input_sources,
    ffi::Buffer<ffi::S64> input_targets, ffi::Buffer<ffi::U8> input_conjugate,
    ffi::Buffer<ffi::S64> diagonal_targets, ffi::Buffer<DT> values,
    ffi::ResultBuffer<DT> out_panels, ffi::ResultBuffer<ffi::S32> out_status,
    ffi::ResultBuffer<ffi::ToReal(DT)> out_minimum_pivot, ffi::ResultBuffer<ffi::S32> out_replaced,
    ffi::ResultBuffer<ffi::S32> out_rejected, ffi::ResultBuffer<ffi::S32> out_nonzeros,
    ffi::ResultBuffer<ffi::PRED> out_finite, ffi::ResultBuffer<ffi::S32> out_minimum_position,
    ffi::ResultBuffer<ffi::S8> out_pivot_kinds, int64_t size, int64_t factor_size,
    int64_t front_entries, int64_t stack_entries, double diagonal_shift, double pivot_tolerance,
    int64_t allow_replacement, double replacement_value) {
  return ffi_guarded("phydrax_cpu_supernodal_factor", [&]() -> ffi::Error {
    const int64_t batch_count = leading_product(*out_status, 0);
    if (batch_count < 0) return ffi::Error::InvalidArgument("invalid batch shape");
    if (batch_count == 0) return ffi::Error::Success();

    const int64_t sn_cols_len = trailing_dim(supernode_columns);
    if (sn_cols_len < 1) return ffi::Error::InvalidArgument("supernode_columns empty");
    const int64_t num_supernodes = sn_cols_len - 1;

    phx_sparse_supernodal_view view{};
    view.size = size;
    view.num_supernodes = num_supernodes;
    view.factor_size = factor_size;
    view.input_nnz = trailing_dim(values);
    view.num_entries = trailing_dim(input_sources);
    view.rows_len = 0;
    view.relative_len = trailing_dim(relative);
    view.front_entries = front_entries;
    view.stack_entries = stack_entries;
    view.supernode_columns = safe_data(supernode_columns);
    view.row_offsets = safe_data(row_offsets);
    view.value_offsets = safe_data(value_offsets);
    view.update_offsets = safe_data(update_offsets);
    view.relative = safe_data(relative);
    view.contiguous_update = safe_data(contiguous_update);
    view.child_counts = safe_data(child_counts);
    view.input_sources = safe_data(input_sources);
    view.input_targets = safe_data(input_targets);
    view.input_conjugate = safe_data(input_conjugate);
    view.diagonal_targets = safe_data(diagonal_targets);

    std::vector<uint8_t> finite_u8(static_cast<std::size_t>(batch_count), 0);
    const int32_t st = sp::supernodal_factor_impl(
        to_sparse_dtype<DT>(), batch_count, &view, safe_data(values), diagonal_shift,
        pivot_tolerance, static_cast<int32_t>(allow_replacement), replacement_value,
        safe_mut_data(out_panels), safe_mut_data(out_status), safe_mut_data(out_minimum_pivot),
        safe_mut_data(out_replaced), safe_mut_data(out_rejected), safe_mut_data(out_nonzeros),
        finite_u8.data(), safe_mut_data(out_minimum_position), safe_mut_data(out_pivot_kinds));
    if (st != PHX_COMPUTE_OK) return map_status(st, "phydrax_cpu_supernodal_factor");
    bool* fin_dst = out_finite->typed_data();
    for (int64_t b = 0; b < batch_count; ++b) {
      fin_dst[b] = (finite_u8[static_cast<std::size_t>(b)] != 0);
    }
    return ffi::Error::Success();
  });
}

template <ffi::DataType DT>
ffi::Error supernodal_admit_handler(
    ffi::Buffer<ffi::S64> supernode_columns, ffi::Buffer<ffi::S64> row_offsets,
    ffi::Buffer<ffi::S64> value_offsets, ffi::Buffer<ffi::S64> update_offsets,
    ffi::Buffer<ffi::S64> relative, ffi::Buffer<ffi::U8> contiguous_update,
    ffi::Buffer<ffi::S64> child_counts, ffi::Buffer<ffi::S64> input_sources,
    ffi::Buffer<ffi::S64> input_targets, ffi::Buffer<ffi::U8> input_conjugate,
    ffi::Buffer<ffi::S64> diagonal_targets, ffi::Buffer<DT> values,
    ffi::ResultBuffer<ffi::S32> out_status, ffi::ResultBuffer<ffi::ToReal(DT)> out_minimum_pivot,
    ffi::ResultBuffer<ffi::S32> out_replaced, ffi::ResultBuffer<ffi::S32> out_rejected,
    ffi::ResultBuffer<ffi::PRED> out_finite, int64_t size, int64_t factor_size,
    int64_t front_entries, int64_t stack_entries, double diagonal_shift, double pivot_tolerance,
    int64_t allow_replacement, double replacement_value) {
  return ffi_guarded("phydrax_cpu_supernodal_admit", [&]() -> ffi::Error {
    const int64_t batch_count = leading_product(*out_status, 0);
    if (batch_count < 0) return ffi::Error::InvalidArgument("invalid batch shape");
    if (batch_count == 0) return ffi::Error::Success();

    const int64_t sn_cols_len = trailing_dim(supernode_columns);
    if (sn_cols_len < 1) return ffi::Error::InvalidArgument("supernode_columns empty");
    const int64_t num_supernodes = sn_cols_len - 1;

    phx_sparse_supernodal_view view{};
    view.size = size;
    view.num_supernodes = num_supernodes;
    view.factor_size = factor_size;
    view.input_nnz = trailing_dim(values);
    view.num_entries = trailing_dim(input_sources);
    view.relative_len = trailing_dim(relative);
    view.front_entries = front_entries;
    view.stack_entries = stack_entries;
    view.supernode_columns = safe_data(supernode_columns);
    view.row_offsets = safe_data(row_offsets);
    view.value_offsets = safe_data(value_offsets);
    view.update_offsets = safe_data(update_offsets);
    view.relative = safe_data(relative);
    view.contiguous_update = safe_data(contiguous_update);
    view.child_counts = safe_data(child_counts);
    view.input_sources = safe_data(input_sources);
    view.input_targets = safe_data(input_targets);
    view.input_conjugate = safe_data(input_conjugate);
    view.diagonal_targets = safe_data(diagonal_targets);

    std::vector<uint8_t> finite_u8(static_cast<std::size_t>(batch_count), 0);
    const int32_t st = sp::supernodal_factor_impl(
        to_sparse_dtype<DT>(), batch_count, &view, safe_data(values), diagonal_shift,
        pivot_tolerance, static_cast<int32_t>(allow_replacement), replacement_value, nullptr,
        safe_mut_data(out_status), safe_mut_data(out_minimum_pivot), safe_mut_data(out_replaced),
        safe_mut_data(out_rejected), nullptr, finite_u8.data(), nullptr, nullptr);
    if (st != PHX_COMPUTE_OK) return map_status(st, "phydrax_cpu_supernodal_admit");
    bool* fin_dst = out_finite->typed_data();
    for (int64_t b = 0; b < batch_count; ++b) {
      fin_dst[b] = (finite_u8[static_cast<std::size_t>(b)] != 0);
    }
    return ffi::Error::Success();
  });
}

// ----------------------------------------------------------- Supernodal Solve

template <ffi::DataType DT>
ffi::Error supernodal_solve_handler(ffi::Buffer<ffi::S64> elimination,
                                    ffi::Buffer<ffi::S64> supernode_columns,
                                    ffi::Buffer<ffi::S64> row_offsets, ffi::Buffer<ffi::S64> rows,
                                    ffi::Buffer<ffi::S64> value_offsets, ffi::Buffer<DT> panels,
                                    ffi::Buffer<DT> rhs, ffi::ResultBuffer<DT> out_solution,
                                    ffi::ResultBuffer<ffi::S32> out_forward_status,
                                    ffi::ResultBuffer<ffi::S32> out_backward_status, int64_t size,
                                    int64_t factor_size) {
  return ffi_guarded("phydrax_cpu_supernodal_solve", [&]() -> ffi::Error {
    const int64_t batch_count = leading_product(*out_forward_status, 0);
    if (batch_count < 0) return ffi::Error::InvalidArgument("invalid batch shape");
    if (batch_count == 0) return ffi::Error::Success();

    const auto rhs_dims = rhs.dimensions();
    if (rhs_dims.size() < 2) return ffi::Error::InvalidArgument("rhs must have rank >= 2");
    const int64_t nrhs = rhs_dims.back();
    const int64_t sn_cols_len = trailing_dim(supernode_columns);
    if (sn_cols_len < 1) return ffi::Error::InvalidArgument("supernode_columns empty");

    phx_sparse_supernodal_view view{};
    view.size = size;
    view.num_supernodes = sn_cols_len - 1;
    view.factor_size = factor_size;
    view.rows_len = trailing_dim(rows);
    view.elimination = safe_data(elimination);
    view.supernode_columns = safe_data(supernode_columns);
    view.row_offsets = safe_data(row_offsets);
    view.rows = safe_data(rows);
    view.value_offsets = safe_data(value_offsets);

    constexpr int32_t dt = to_sparse_dtype<DT>();
    const int32_t st = sp::supernodal_solve_impl(
        dt, dt, dt, batch_count, nrhs, &view, safe_data(panels), safe_data(rhs),
        safe_mut_data(out_solution), safe_mut_data(out_forward_status),
        safe_mut_data(out_backward_status));
    return map_status(st, "phydrax_cpu_supernodal_solve");
  });
}

// ------------------------------------------------ Supernodal Tangent & Product

template <ffi::DataType DT>
ffi::Error supernodal_tangent_handler(
    ffi::Buffer<ffi::S64> supernode_columns, ffi::Buffer<ffi::S64> row_offsets,
    ffi::Buffer<ffi::S64> value_offsets, ffi::Buffer<ffi::S64> update_offsets,
    ffi::Buffer<ffi::S64> relative, ffi::Buffer<ffi::U8> contiguous_update,
    ffi::Buffer<ffi::S64> child_counts, ffi::Buffer<DT> panels, ffi::Buffer<ffi::S8> pivot_kinds,
    ffi::Buffer<DT> seed, ffi::ResultBuffer<DT> out_tangents, int64_t size, int64_t factor_size,
    int64_t front_entries, int64_t stack_entries) {
  return ffi_guarded("phydrax_cpu_supernodal_tangent", [&]() -> ffi::Error {
    const int64_t batch_count = leading_product(*out_tangents, 1);
    if (batch_count < 0) return ffi::Error::InvalidArgument("invalid batch shape");
    if (batch_count == 0 || size == 0) return ffi::Error::Success();

    const int64_t sn_cols_len = trailing_dim(supernode_columns);
    if (sn_cols_len < 1) return ffi::Error::InvalidArgument("supernode_columns empty");

    phx_sparse_supernodal_view view{};
    view.size = size;
    view.num_supernodes = sn_cols_len - 1;
    view.factor_size = factor_size;
    view.relative_len = trailing_dim(relative);
    view.front_entries = front_entries;
    view.stack_entries = stack_entries;
    view.supernode_columns = safe_data(supernode_columns);
    view.row_offsets = safe_data(row_offsets);
    view.value_offsets = safe_data(value_offsets);
    view.update_offsets = safe_data(update_offsets);
    view.relative = safe_data(relative);
    view.contiguous_update = safe_data(contiguous_update);
    view.child_counts = safe_data(child_counts);

    constexpr int32_t dt = to_sparse_dtype<DT>();
    const int32_t st = sp::supernodal_tangent_impl(dt, dt, dt, batch_count, &view,
                                                   safe_data(panels), safe_data(pivot_kinds),
                                                   safe_data(seed), safe_mut_data(out_tangents));
    return map_status(st, "phydrax_cpu_supernodal_tangent");
  });
}

template <ffi::DataType DT>
ffi::Error supernodal_product_handler(
    ffi::Buffer<ffi::S64> supernode_columns, ffi::Buffer<ffi::S64> row_offsets,
    ffi::Buffer<ffi::S64> value_offsets, ffi::Buffer<ffi::S64> update_offsets,
    ffi::Buffer<ffi::S64> relative, ffi::Buffer<ffi::U8> contiguous_update,
    ffi::Buffer<ffi::S64> child_counts, ffi::Buffer<DT> left, ffi::Buffer<DT> right,
    ffi::ResultBuffer<DT> out_product, int64_t size, int64_t factor_size, int64_t front_entries,
    int64_t stack_entries) {
  return ffi_guarded("phydrax_cpu_supernodal_product", [&]() -> ffi::Error {
    const int64_t batch_count = leading_product(*out_product, 1);
    if (batch_count < 0) return ffi::Error::InvalidArgument("invalid batch shape");
    if (batch_count == 0 || size == 0) return ffi::Error::Success();

    const int64_t sn_cols_len = trailing_dim(supernode_columns);
    if (sn_cols_len < 1) return ffi::Error::InvalidArgument("supernode_columns empty");

    phx_sparse_supernodal_view view{};
    view.size = size;
    view.num_supernodes = sn_cols_len - 1;
    view.factor_size = factor_size;
    view.relative_len = trailing_dim(relative);
    view.front_entries = front_entries;
    view.stack_entries = stack_entries;
    view.supernode_columns = safe_data(supernode_columns);
    view.row_offsets = safe_data(row_offsets);
    view.value_offsets = safe_data(value_offsets);
    view.update_offsets = safe_data(update_offsets);
    view.relative = safe_data(relative);
    view.contiguous_update = safe_data(contiguous_update);
    view.child_counts = safe_data(child_counts);

    constexpr int32_t dt = to_sparse_dtype<DT>();
    const int32_t st = sp::supernodal_product_impl(dt, dt, dt, batch_count, &view, safe_data(left),
                                                   safe_data(right), safe_mut_data(out_product));
    return map_status(st, "phydrax_cpu_supernodal_product");
  });
}

// --------------------------------------------------- Unpadded CSR SpTRSV FFI

template <ffi::DataType DT>
ffi::Error sparse_trsv_handler(ffi::Buffer<ffi::S64> indptr, ffi::Buffer<ffi::S64> indices,
                               ffi::Buffer<DT> off_values, ffi::Buffer<DT> safe_diagonal,
                               ffi::Buffer<DT> rhs, ffi::ResultBuffer<DT> out_solution,
                               int64_t size, int64_t is_upper) {
  return ffi_guarded("phydrax_cpu_sparse_trsv", [&]() -> ffi::Error {
    if (size < 0) return ffi::Error::InvalidArgument("sparse_trsv size must be nonnegative");
    const auto out_dims = out_solution->dimensions();
    if (out_dims.size() < 2) return ffi::Error::InvalidArgument("solution must have rank >= 2");
    const int64_t out_rows = out_dims[out_dims.size() - 2];
    const int64_t nrhs = out_dims.back();
    if (out_rows != size) {
      return ffi::Error::InvalidArgument("sparse_trsv solution row dimension must match size");
    }
    if (indptr.dimensions().size() < 1 || trailing_dim(indptr) < size + 1) {
      return ffi::Error::InvalidArgument("sparse_trsv indptr trailing length must be >= size + 1");
    }
    if (indices.dimensions().size() < 1) {
      return ffi::Error::InvalidArgument("sparse_trsv indices must have rank >= 1");
    }
    const int64_t nnz = trailing_dim(indices);
    if (off_values.dimensions().size() < 1 || trailing_dim(off_values) != nnz) {
      return ffi::Error::InvalidArgument("sparse_trsv off_values trailing dim must match nnz");
    }
    if (safe_diagonal.dimensions().size() < 1 || trailing_dim(safe_diagonal) != size) {
      return ffi::Error::InvalidArgument("sparse_trsv safe_diagonal trailing dim must match size");
    }
    const auto rhs_dims = rhs.dimensions();
    if (rhs_dims.size() < 2 || rhs_dims[rhs_dims.size() - 2] != size || rhs_dims.back() != nrhs) {
      return ffi::Error::InvalidArgument("sparse_trsv rhs trailing dims must match (size, nrhs)");
    }

    const int64_t batch_count = leading_product(*out_solution, 2);
    if (batch_count < 0) return ffi::Error::InvalidArgument("invalid batch shape");
    if (batch_count == 0) return ffi::Error::Success();

    const int64_t indptr_batch = leading_product(indptr, 1);
    const int64_t indices_batch = leading_product(indices, 1);
    const int64_t off_batch = leading_product(off_values, 1);
    const int64_t diag_batch = leading_product(safe_diagonal, 1);
    const int64_t rhs_batch = leading_product(rhs, 2);
    if ((off_batch != 1 && off_batch != batch_count) ||
        (diag_batch != 1 && diag_batch != batch_count) ||
        (rhs_batch != 1 && rhs_batch != batch_count)) {
      return ffi::Error::InvalidArgument(
          "sparse_trsv operand batch counts must be 1 or match output batch_count");
    }
    if ((indptr_batch != 1 && indptr_batch != batch_count) ||
        (indices_batch != 1 && indices_batch != batch_count)) {
      return ffi::Error::InvalidArgument(
          "sparse_trsv structural indptr/indices batch counts must be 1 or match batch_count");
    }

    const int64_t* indptr_ptr = safe_data(indptr);
    const int64_t* indices_ptr = safe_data(indices);
    if (indptr_ptr == nullptr) {
      return ffi::Error::InvalidArgument("sparse_trsv indptr buffer must not be null");
    }
    const int64_t indptr_stride = trailing_dim(indptr);
    if (indptr_batch > 1) {
      const std::size_t cmp_bytes = static_cast<std::size_t>(size + 1) * sizeof(int64_t);
      for (int64_t b = 1; b < indptr_batch; ++b) {
        if (std::memcmp(indptr_ptr + b * indptr_stride, indptr_ptr, cmp_bytes) != 0) {
          return ffi::Error::InvalidArgument(
              "sparse_trsv broadcast structural indptr slices must be identical");
        }
      }
    }
    if (indices_batch > 1 && nnz > 0) {
      if (indices_ptr == nullptr) {
        return ffi::Error::InvalidArgument("sparse_trsv indices buffer must not be null");
      }
      const std::size_t cmp_bytes = static_cast<std::size_t>(nnz) * sizeof(int64_t);
      for (int64_t b = 1; b < indices_batch; ++b) {
        if (std::memcmp(indices_ptr + b * nnz, indices_ptr, cmp_bytes) != 0) {
          return ffi::Error::InvalidArgument(
              "sparse_trsv broadcast structural indices slices must be identical");
        }
      }
    }

    if (indptr_ptr[0] < 0 || indptr_ptr[size] > nnz) {
      return ffi::Error::InvalidArgument("sparse_trsv indptr endpoints out of [0, nnz]");
    }
    for (int64_t r = 0; r < size; ++r) {
      if (indptr_ptr[r + 1] < indptr_ptr[r]) {
        return ffi::Error::InvalidArgument("sparse_trsv indptr must be nondecreasing");
      }
    }
    if (nnz > 0) {
      if (indices_ptr == nullptr) {
        return ffi::Error::InvalidArgument("sparse_trsv indices buffer must not be null");
      }
      for (int64_t p = 0; p < nnz; ++p) {
        if (indices_ptr[p] < 0 || indices_ptr[p] >= size) {
          return ffi::Error::InvalidArgument("sparse_trsv column index out of [0, size)");
        }
      }
    }

    if (size == 0 || nrhs == 0) return ffi::Error::Success();
    if (size > std::numeric_limits<int64_t>::max() / nrhs) {
      return ffi::Error::InvalidArgument("sparse_trsv rhs size overflow");
    }

    const int64_t off_stride = (off_batch == 1) ? 0 : nnz;
    const int64_t diag_stride = (diag_batch == 1) ? 0 : size;
    const int64_t rhs_stride = (rhs_batch == 1) ? 0 : (size * nrhs);

    using Native = ffi::NativeType<DT>;
    sp::sparse_csr_trsv_split_batch<Native>(batch_count, size, nnz, nrhs, indptr_ptr, indices_ptr,
                                            safe_data(off_values), off_stride,
                                            safe_data(safe_diagonal), diag_stride, safe_data(rhs),
                                            rhs_stride, is_upper != 0, safe_mut_data(out_solution));
    return ffi::Error::Success();
  });
}

// ----------------------------------------------- Unpadded CSR Elimination FFI

template <ffi::DataType DT>
ffi::Error sparse_csr_elim_handler(
    ffi::Buffer<ffi::S64> factor_indptr, ffi::Buffer<ffi::S64> factor_indices,
    ffi::Buffer<ffi::S64> factor_rows, ffi::Buffer<ffi::S64> diagonal_positions,
    ffi::Buffer<ffi::S64> input_positions, ffi::Buffer<ffi::U8> input_conjugate,
    ffi::Buffer<ffi::S64> column_offsets, ffi::Buffer<ffi::S64> column_positions,
    ffi::Buffer<DT> input_values, ffi::ResultBuffer<DT> out_values,
    ffi::ResultBuffer<ffi::S32> out_status, ffi::ResultBuffer<ffi::ToReal(DT)> out_minimum_pivot,
    ffi::ResultBuffer<ffi::S32> out_replaced, ffi::ResultBuffer<ffi::S32> out_rejected,
    ffi::ResultBuffer<ffi::S32> out_dropped, int64_t size, int64_t factor_nnz, int64_t is_cholesky,
    double diagonal_shift, double pivot_tolerance, double drop_tolerance,
    int64_t maximum_fill_per_row, int64_t allow_replacement, double replacement_value) {
  return ffi_guarded("phydrax_cpu_sparse_csr_elim", [&]() -> ffi::Error {
    const int64_t batch_count = leading_product(*out_status, 0);
    if (batch_count < 0) return ffi::Error::InvalidArgument("invalid batch shape");
    if (batch_count == 0) return ffi::Error::Success();

    const int64_t input_nnz = trailing_dim(input_values);
    const int64_t sl_nnz = trailing_dim(column_positions);
    const int32_t st = sp::sparse_csr_elim_impl(
        to_sparse_dtype<DT>(), batch_count, size, factor_nnz, input_nnz, sl_nnz,
        safe_data(factor_indptr), safe_data(factor_indices), safe_data(factor_rows),
        safe_data(diagonal_positions), safe_data(input_positions), safe_data(input_conjugate),
        safe_data(column_offsets), safe_data(column_positions), safe_data(input_values),
        static_cast<int32_t>(is_cholesky), diagonal_shift, pivot_tolerance, drop_tolerance,
        maximum_fill_per_row, static_cast<int32_t>(allow_replacement), replacement_value,
        safe_mut_data(out_values), safe_mut_data(out_status), safe_mut_data(out_minimum_pivot),
        safe_mut_data(out_replaced), safe_mut_data(out_rejected), safe_mut_data(out_dropped));
    return map_status(st, "phydrax_cpu_sparse_csr_elim");
  });
}

}  // namespace

#define PHX_DEFINE_SUPERNODAL_FACTOR_FFI(SUFFIX, DT)                                         \
  extern "C" {                                                                               \
  PHX_COMPUTE_API XLA_FFI_Error* phydrax_cpu_supernodal_factor_##SUFFIX(                     \
      XLA_FFI_CallFrame* call_frame);                                                        \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(phydrax_cpu_supernodal_factor_##SUFFIX,                      \
                                supernodal_factor_handler<xla::ffi::DT>,                     \
                                xla::ffi::Ffi::Bind()                                        \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()                  \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()                  \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()                  \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()                  \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()                  \
                                    .Arg<xla::ffi::Buffer<xla::ffi::U8>>()                   \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()                  \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()                  \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()                  \
                                    .Arg<xla::ffi::Buffer<xla::ffi::U8>>()                   \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()                  \
                                    .Arg<xla::ffi::Buffer<xla::ffi::DT>>()                   \
                                    .Ret<xla::ffi::Buffer<xla::ffi::DT>>()                   \
                                    .Ret<xla::ffi::Buffer<xla::ffi::S32>>()                  \
                                    .Ret<xla::ffi::Buffer<xla::ffi::ToReal(xla::ffi::DT)>>() \
                                    .Ret<xla::ffi::Buffer<xla::ffi::S32>>()                  \
                                    .Ret<xla::ffi::Buffer<xla::ffi::S32>>()                  \
                                    .Ret<xla::ffi::Buffer<xla::ffi::S32>>()                  \
                                    .Ret<xla::ffi::Buffer<xla::ffi::PRED>>()                 \
                                    .Ret<xla::ffi::Buffer<xla::ffi::S32>>()                  \
                                    .Ret<xla::ffi::Buffer<xla::ffi::S8>>()                   \
                                    .Attr<int64_t>("size")                                   \
                                    .Attr<int64_t>("factor_size")                            \
                                    .Attr<int64_t>("front_entries")                          \
                                    .Attr<int64_t>("stack_entries")                          \
                                    .Attr<double>("diagonal_shift")                          \
                                    .Attr<double>("pivot_tolerance")                         \
                                    .Attr<int64_t>("allow_replacement")                      \
                                    .Attr<double>("replacement_value"));                     \
  }                                                                                          \
  static const phx::compute::FfiHandlerRegistrar phx_reg_sn_factor_##SUFFIX(                 \
      "phydrax_cpu_supernodal_factor_" #SUFFIX,                                              \
      reinterpret_cast<void*>(&phydrax_cpu_supernodal_factor_##SUFFIX))

#define PHX_DEFINE_SUPERNODAL_ADMIT_FFI(SUFFIX, DT)                                          \
  extern "C" {                                                                               \
  PHX_COMPUTE_API XLA_FFI_Error* phydrax_cpu_supernodal_admit_##SUFFIX(                      \
      XLA_FFI_CallFrame* call_frame);                                                        \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(phydrax_cpu_supernodal_admit_##SUFFIX,                       \
                                supernodal_admit_handler<xla::ffi::DT>,                      \
                                xla::ffi::Ffi::Bind()                                        \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()                  \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()                  \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()                  \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()                  \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()                  \
                                    .Arg<xla::ffi::Buffer<xla::ffi::U8>>()                   \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()                  \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()                  \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()                  \
                                    .Arg<xla::ffi::Buffer<xla::ffi::U8>>()                   \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()                  \
                                    .Arg<xla::ffi::Buffer<xla::ffi::DT>>()                   \
                                    .Ret<xla::ffi::Buffer<xla::ffi::S32>>()                  \
                                    .Ret<xla::ffi::Buffer<xla::ffi::ToReal(xla::ffi::DT)>>() \
                                    .Ret<xla::ffi::Buffer<xla::ffi::S32>>()                  \
                                    .Ret<xla::ffi::Buffer<xla::ffi::S32>>()                  \
                                    .Ret<xla::ffi::Buffer<xla::ffi::PRED>>()                 \
                                    .Attr<int64_t>("size")                                   \
                                    .Attr<int64_t>("factor_size")                            \
                                    .Attr<int64_t>("front_entries")                          \
                                    .Attr<int64_t>("stack_entries")                          \
                                    .Attr<double>("diagonal_shift")                          \
                                    .Attr<double>("pivot_tolerance")                         \
                                    .Attr<int64_t>("allow_replacement")                      \
                                    .Attr<double>("replacement_value"));                     \
  }                                                                                          \
  static const phx::compute::FfiHandlerRegistrar phx_reg_sn_admit_##SUFFIX(                  \
      "phydrax_cpu_supernodal_admit_" #SUFFIX,                                               \
      reinterpret_cast<void*>(&phydrax_cpu_supernodal_admit_##SUFFIX))

#define PHX_DEFINE_SUPERNODAL_SOLVE_FFI(SUFFIX, DT)                         \
  extern "C" {                                                              \
  PHX_COMPUTE_API XLA_FFI_Error* phydrax_cpu_supernodal_solve_##SUFFIX(     \
      XLA_FFI_CallFrame* call_frame);                                       \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(phydrax_cpu_supernodal_solve_##SUFFIX,      \
                                supernodal_solve_handler<xla::ffi::DT>,     \
                                xla::ffi::Ffi::Bind()                       \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>() \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>() \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>() \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>() \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>() \
                                    .Arg<xla::ffi::Buffer<xla::ffi::DT>>()  \
                                    .Arg<xla::ffi::Buffer<xla::ffi::DT>>()  \
                                    .Ret<xla::ffi::Buffer<xla::ffi::DT>>()  \
                                    .Ret<xla::ffi::Buffer<xla::ffi::S32>>() \
                                    .Ret<xla::ffi::Buffer<xla::ffi::S32>>() \
                                    .Attr<int64_t>("size")                  \
                                    .Attr<int64_t>("factor_size"));         \
  }                                                                         \
  static const phx::compute::FfiHandlerRegistrar phx_reg_sn_solve_##SUFFIX( \
      "phydrax_cpu_supernodal_solve_" #SUFFIX,                              \
      reinterpret_cast<void*>(&phydrax_cpu_supernodal_solve_##SUFFIX))

#define PHX_DEFINE_SUPERNODAL_TANGENT_FFI(SUFFIX, DT)                         \
  extern "C" {                                                                \
  PHX_COMPUTE_API XLA_FFI_Error* phydrax_cpu_supernodal_tangent_##SUFFIX(     \
      XLA_FFI_CallFrame* call_frame);                                         \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(phydrax_cpu_supernodal_tangent_##SUFFIX,      \
                                supernodal_tangent_handler<xla::ffi::DT>,     \
                                xla::ffi::Ffi::Bind()                         \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()   \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()   \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()   \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()   \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()   \
                                    .Arg<xla::ffi::Buffer<xla::ffi::U8>>()    \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()   \
                                    .Arg<xla::ffi::Buffer<xla::ffi::DT>>()    \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S8>>()    \
                                    .Arg<xla::ffi::Buffer<xla::ffi::DT>>()    \
                                    .Ret<xla::ffi::Buffer<xla::ffi::DT>>()    \
                                    .Attr<int64_t>("size")                    \
                                    .Attr<int64_t>("factor_size")             \
                                    .Attr<int64_t>("front_entries")           \
                                    .Attr<int64_t>("stack_entries"));         \
  }                                                                           \
  static const phx::compute::FfiHandlerRegistrar phx_reg_sn_tangent_##SUFFIX( \
      "phydrax_cpu_supernodal_tangent_" #SUFFIX,                              \
      reinterpret_cast<void*>(&phydrax_cpu_supernodal_tangent_##SUFFIX))

#define PHX_DEFINE_SUPERNODAL_PRODUCT_FFI(SUFFIX, DT)                         \
  extern "C" {                                                                \
  PHX_COMPUTE_API XLA_FFI_Error* phydrax_cpu_supernodal_product_##SUFFIX(     \
      XLA_FFI_CallFrame* call_frame);                                         \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(phydrax_cpu_supernodal_product_##SUFFIX,      \
                                supernodal_product_handler<xla::ffi::DT>,     \
                                xla::ffi::Ffi::Bind()                         \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()   \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()   \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()   \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()   \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()   \
                                    .Arg<xla::ffi::Buffer<xla::ffi::U8>>()    \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()   \
                                    .Arg<xla::ffi::Buffer<xla::ffi::DT>>()    \
                                    .Arg<xla::ffi::Buffer<xla::ffi::DT>>()    \
                                    .Ret<xla::ffi::Buffer<xla::ffi::DT>>()    \
                                    .Attr<int64_t>("size")                    \
                                    .Attr<int64_t>("factor_size")             \
                                    .Attr<int64_t>("front_entries")           \
                                    .Attr<int64_t>("stack_entries"));         \
  }                                                                           \
  static const phx::compute::FfiHandlerRegistrar phx_reg_sn_product_##SUFFIX( \
      "phydrax_cpu_supernodal_product_" #SUFFIX,                              \
      reinterpret_cast<void*>(&phydrax_cpu_supernodal_product_##SUFFIX))

#define PHX_DEFINE_SPARSE_TRSV_FFI(SUFFIX, DT)                                                    \
  extern "C" {                                                                                    \
  PHX_COMPUTE_API XLA_FFI_Error* phydrax_cpu_sparse_trsv_##SUFFIX(XLA_FFI_CallFrame* call_frame); \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(phydrax_cpu_sparse_trsv_##SUFFIX,                                 \
                                sparse_trsv_handler<xla::ffi::DT>,                                \
                                xla::ffi::Ffi::Bind()                                             \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()                       \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()                       \
                                    .Arg<xla::ffi::Buffer<xla::ffi::DT>>()                        \
                                    .Arg<xla::ffi::Buffer<xla::ffi::DT>>()                        \
                                    .Arg<xla::ffi::Buffer<xla::ffi::DT>>()                        \
                                    .Ret<xla::ffi::Buffer<xla::ffi::DT>>()                        \
                                    .Attr<int64_t>("size")                                        \
                                    .Attr<int64_t>("is_upper"));                                  \
  }                                                                                               \
  static const phx::compute::FfiHandlerRegistrar phx_reg_trsv_##SUFFIX(                           \
      "phydrax_cpu_sparse_trsv_" #SUFFIX,                                                         \
      reinterpret_cast<void*>(&phydrax_cpu_sparse_trsv_##SUFFIX))

#define PHX_DEFINE_SPARSE_CSR_ELIM_FFI(SUFFIX, DT)                                           \
  extern "C" {                                                                               \
  PHX_COMPUTE_API XLA_FFI_Error* phydrax_cpu_sparse_csr_elim_##SUFFIX(                       \
      XLA_FFI_CallFrame* call_frame);                                                        \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(phydrax_cpu_sparse_csr_elim_##SUFFIX,                        \
                                sparse_csr_elim_handler<xla::ffi::DT>,                       \
                                xla::ffi::Ffi::Bind()                                        \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()                  \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()                  \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()                  \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()                  \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()                  \
                                    .Arg<xla::ffi::Buffer<xla::ffi::U8>>()                   \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()                  \
                                    .Arg<xla::ffi::Buffer<xla::ffi::S64>>()                  \
                                    .Arg<xla::ffi::Buffer<xla::ffi::DT>>()                   \
                                    .Ret<xla::ffi::Buffer<xla::ffi::DT>>()                   \
                                    .Ret<xla::ffi::Buffer<xla::ffi::S32>>()                  \
                                    .Ret<xla::ffi::Buffer<xla::ffi::ToReal(xla::ffi::DT)>>() \
                                    .Ret<xla::ffi::Buffer<xla::ffi::S32>>()                  \
                                    .Ret<xla::ffi::Buffer<xla::ffi::S32>>()                  \
                                    .Ret<xla::ffi::Buffer<xla::ffi::S32>>()                  \
                                    .Attr<int64_t>("size")                                   \
                                    .Attr<int64_t>("factor_nnz")                             \
                                    .Attr<int64_t>("is_cholesky")                            \
                                    .Attr<double>("diagonal_shift")                          \
                                    .Attr<double>("pivot_tolerance")                         \
                                    .Attr<double>("drop_tolerance")                          \
                                    .Attr<int64_t>("maximum_fill_per_row")                   \
                                    .Attr<int64_t>("allow_replacement")                      \
                                    .Attr<double>("replacement_value"));                     \
  }                                                                                          \
  static const phx::compute::FfiHandlerRegistrar phx_reg_csr_elim_##SUFFIX(                  \
      "phydrax_cpu_sparse_csr_elim_" #SUFFIX,                                                \
      reinterpret_cast<void*>(&phydrax_cpu_sparse_csr_elim_##SUFFIX))

PHX_DEFINE_SUPERNODAL_FACTOR_FFI(f32, F32);
PHX_DEFINE_SUPERNODAL_FACTOR_FFI(f64, F64);
PHX_DEFINE_SUPERNODAL_FACTOR_FFI(c64, C64);
PHX_DEFINE_SUPERNODAL_FACTOR_FFI(c128, C128);

PHX_DEFINE_SUPERNODAL_ADMIT_FFI(f32, F32);
PHX_DEFINE_SUPERNODAL_ADMIT_FFI(f64, F64);
PHX_DEFINE_SUPERNODAL_ADMIT_FFI(c64, C64);
PHX_DEFINE_SUPERNODAL_ADMIT_FFI(c128, C128);

PHX_DEFINE_SUPERNODAL_SOLVE_FFI(f32, F32);
PHX_DEFINE_SUPERNODAL_SOLVE_FFI(f64, F64);
PHX_DEFINE_SUPERNODAL_SOLVE_FFI(c64, C64);
PHX_DEFINE_SUPERNODAL_SOLVE_FFI(c128, C128);

PHX_DEFINE_SUPERNODAL_TANGENT_FFI(f32, F32);
PHX_DEFINE_SUPERNODAL_TANGENT_FFI(f64, F64);
PHX_DEFINE_SUPERNODAL_TANGENT_FFI(c64, C64);
PHX_DEFINE_SUPERNODAL_TANGENT_FFI(c128, C128);

PHX_DEFINE_SUPERNODAL_PRODUCT_FFI(f32, F32);
PHX_DEFINE_SUPERNODAL_PRODUCT_FFI(f64, F64);
PHX_DEFINE_SUPERNODAL_PRODUCT_FFI(c64, C64);
PHX_DEFINE_SUPERNODAL_PRODUCT_FFI(c128, C128);

PHX_DEFINE_SPARSE_TRSV_FFI(f32, F32);
PHX_DEFINE_SPARSE_TRSV_FFI(f64, F64);
PHX_DEFINE_SPARSE_TRSV_FFI(c64, C64);
PHX_DEFINE_SPARSE_TRSV_FFI(c128, C128);

PHX_DEFINE_SPARSE_CSR_ELIM_FFI(f32, F32);
PHX_DEFINE_SPARSE_CSR_ELIM_FFI(f64, F64);
PHX_DEFINE_SPARSE_CSR_ELIM_FFI(c64, C64);
PHX_DEFINE_SPARSE_CSR_ELIM_FFI(c128, C128);

#endif  // PHX_COMPUTE_HAS_XLA_FFI
