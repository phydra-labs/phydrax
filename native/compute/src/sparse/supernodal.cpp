//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Multifrontal supernodal sparse Cholesky numeric kernels: factor, admit,
// solve, forward-mode panel tangent, and symmetric panel product.
// Supports float32, float64, complex64, and complex128 with arbitrary batch
// counts, mixed factor/RHS solve dtypes, reusable front/stack arenas, and
// Layer 0 blas_dispatch.hpp dispatch.
#include "sparse/sparse_internal.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "base/blas_dispatch.hpp"
#include "base/capi_guard.hpp"

namespace phx::compute::sparse {
namespace {

inline std::size_t col_idx(int64_t row, int64_t col, int64_t ld) noexcept {
  return static_cast<std::size_t>(row) +
         static_cast<std::size_t>(col) * static_cast<std::size_t>(ld);
}

template <class T>
void rank_update_lower(int32_t u, int32_t c, typename ScalarOps<T>::Real alpha, const T* a,
                       int32_t lda, typename ScalarOps<T>::Real beta, T* out_c,
                       int32_t ldc) noexcept {
  if constexpr (ScalarOps<T>::kComplex) {
    phx::compute::blas::herk('L', 'N', u, c, alpha, a, lda, beta, out_c, ldc);
  } else {
    phx::compute::blas::syrk('L', 'N', u, c, alpha, a, lda, beta, out_c, ldc);
  }
}

template <class Dst, class Src>
void convert_typed(const Src* src, int64_t count, Dst* dst) noexcept {
  for (int64_t i = 0; i < count; ++i) {
    if constexpr (ScalarOps<Dst>::kComplex && ScalarOps<Src>::kComplex) {
      using R = typename ScalarOps<Dst>::Real;
      dst[i] = Dst{static_cast<R>(src[i].real()), static_cast<R>(src[i].imag())};
    } else if constexpr (ScalarOps<Dst>::kComplex && !ScalarOps<Src>::kComplex) {
      using R = typename ScalarOps<Dst>::Real;
      dst[i] = Dst{static_cast<R>(src[i]), R{0}};
    } else {
      dst[i] = static_cast<Dst>(src[i]);
    }
  }
}

template <class Dst>
bool convert_from_code(int32_t src_code, const void* src, int64_t count, Dst* dst) noexcept {
  if (count == 0) return true;
  if (src == nullptr || dst == nullptr) return false;
  switch (src_code) {
    case PHX_SPARSE_F32:
      convert_typed<Dst, float>(static_cast<const float*>(src), count, dst);
      return true;
    case PHX_SPARSE_F64:
      convert_typed<Dst, double>(static_cast<const double*>(src), count, dst);
      return true;
    case PHX_SPARSE_C64:
      if constexpr (ScalarOps<Dst>::kComplex) {
        convert_typed<Dst, std::complex<float>>(static_cast<const std::complex<float>*>(src), count,
                                                dst);
        return true;
      }
      return false;
    case PHX_SPARSE_C128:
      if constexpr (ScalarOps<Dst>::kComplex) {
        convert_typed<Dst, std::complex<double>>(static_cast<const std::complex<double>*>(src),
                                                 count, dst);
        return true;
      }
      return false;
    default:
      return false;
  }
}

struct StackFrame {
  int64_t node;
  std::size_t offset;
  int64_t u;
};

struct ArenaSizes {
  std::size_t max_front = 0;
  std::size_t max_stack = 0;
  int64_t max_columns = 0;
  int64_t max_update = 0;
  int64_t max_height = 0;
  bool valid = false;
};

ArenaSizes compute_arena_sizes(const phx_sparse_supernodal_view& view) noexcept {
  ArenaSizes sizes;
  std::vector<std::size_t> live_stack;
  live_stack.reserve(static_cast<std::size_t>(view.num_supernodes));
  std::size_t live = 0;
  for (int64_t node = 0; node < view.num_supernodes; ++node) {
    const int64_t c = view.supernode_columns[node + 1] - view.supernode_columns[node];
    const int64_t h = view.row_offsets[node + 1] - view.row_offsets[node];
    if (c < 0 || h < c) return sizes;
    const int64_t u = h - c;
    if (c > sizes.max_columns) sizes.max_columns = c;
    if (u > sizes.max_update) sizes.max_update = u;
    if (h > sizes.max_height) sizes.max_height = h;
    std::size_t hh = 0;
    std::size_t uu = 0;
    if (!checked_mul_size(static_cast<std::size_t>(h), static_cast<std::size_t>(h), hh) ||
        !checked_mul_size(static_cast<std::size_t>(u), static_cast<std::size_t>(u), uu)) {
      return sizes;
    }
    if (hh > sizes.max_front) sizes.max_front = hh;
    // Peak while children are still live on stack before popping.
    if (live > sizes.max_stack) sizes.max_stack = live;
    const int64_t children = view.child_counts[node];
    if (children < 0 || static_cast<std::size_t>(children) > live_stack.size()) return sizes;
    for (int64_t k = 0; k < children; ++k) {
      live -= live_stack.back();
      live_stack.pop_back();
    }
    if (live > std::numeric_limits<std::size_t>::max() - uu) return sizes;
    live += uu;
    if (live > sizes.max_stack) sizes.max_stack = live;
    live_stack.push_back(uu);
  }
  sizes.valid = true;
  return sizes;
}

template <class T>
void extend_add_lower(T* front, int64_t height, const T* update, int64_t u, const int64_t* located,
                      bool contiguous) noexcept {
  if (u <= 0) return;
  if (contiguous) {
    const int64_t first = located[0];
    for (int64_t j = 0; j < u; ++j) {
      T* dst_col = front + col_idx(first + j, first + j, height);
      const T* src_col = update + col_idx(j, j, u);
      const int64_t len = u - j;
      for (int64_t i = 0; i < len; ++i) {
        dst_col[i] += src_col[i];
      }
    }
  } else {
    for (int64_t j = 0; j < u; ++j) {
      const int64_t col = located[j];
      T* dst_col = front + static_cast<std::size_t>(col) * static_cast<std::size_t>(height);
      const T* src_col = update + static_cast<std::size_t>(j) * static_cast<std::size_t>(u);
      for (int64_t i = j; i < u; ++i) {
        dst_col[located[i]] += src_col[i];
      }
    }
  }
}

template <class T>
struct PivotState {
  using Real = typename ScalarOps<T>::Real;
  int32_t status = PHX_SPARSE_FACTOR_SUCCESS;
  Real minimum_pivot = std::numeric_limits<Real>::infinity();
  int32_t minimum_position = -1;
  int32_t replaced = 0;
  int32_t rejected = 0;

  void observe(Real magnitude, int32_t position) noexcept {
    if (magnitude < minimum_pivot) {
      minimum_pivot = magnitude;
      minimum_position = position;
    }
  }
};

template <class T>
void unblocked_front(T* front, int8_t* kinds, int64_t columns, int64_t height, int64_t start_offset,
                     PivotState<T>& state, double pivot_tolerance, bool allow_replacement,
                     double replacement_value) noexcept {
  using Ops = ScalarOps<T>;
  using Real = typename Ops::Real;
  const double eps = static_cast<double>(std::numeric_limits<Real>::epsilon());
  const double replacement = std::max(replacement_value, pivot_tolerance);

  for (int64_t p = 0; p < columns; ++p) {
    const T pivot = front[col_idx(p, p, height)];
    const bool finite = Ops::is_finite(pivot);
    const double real_val =
        finite ? static_cast<double>(Ops::real(pivot)) : std::numeric_limits<double>::quiet_NaN();
    const double imag_abs = finite ? std::abs(static_cast<double>(Ops::imag(pivot)))
                                   : std::numeric_limits<double>::infinity();
    const double imag_tol =
        std::max(pivot_tolerance, 64.0 * eps * std::max(1.0, std::abs(real_val)));
    const bool acceptable = finite && (real_val > pivot_tolerance) && (imag_abs <= imag_tol);

    if (!finite) {
      state.status = PHX_SPARSE_FACTOR_NONFINITE;
    } else if (!acceptable && state.status == PHX_SPARSE_FACTOR_SUCCESS) {
      state.status = PHX_SPARSE_FACTOR_NONPOSITIVE_PIVOT;
    }
    if (!acceptable) {
      ++state.rejected;
    }
    const bool use_replacement = (!acceptable) && allow_replacement;
    if (use_replacement && state.status == PHX_SPARSE_FACTOR_NONPOSITIVE_PIVOT) {
      state.status = PHX_SPARSE_FACTOR_SUCCESS;
    }
    const double effective = acceptable ? real_val : (use_replacement ? replacement : 1.0);
    if (use_replacement) {
      ++state.replaced;
    }
    state.observe(static_cast<Real>(std::abs(effective)),
                  acceptable ? static_cast<int32_t>(start_offset + p * (height + 1)) : -1);
    if (kinds != nullptr) {
      kinds[p] =
          static_cast<int8_t>(acceptable ? PHX_SPARSE_PIVOT_ACCEPTED : PHX_SPARSE_PIVOT_CONSTANT);
    }

    const Real root = static_cast<Real>(std::sqrt(effective));
    front[col_idx(p, p, height)] = Ops::from_real(root);
    T* col_p = front + col_idx(0, p, height);
    for (int64_t i = p + 1; i < height; ++i) {
      col_p[i] /= root;
    }
    for (int64_t j = p + 1; j < height; ++j) {
      const T conj_j = Ops::conj(col_p[j]);
      T* col_j = front + col_idx(0, j, height);
      for (int64_t i = j; i < height; ++i) {
        col_j[i] -= col_p[i] * conj_j;
      }
    }
  }
}

template <class T>
int32_t factor_typed(int64_t batch_count, const phx_sparse_supernodal_view& view,
                     const T* values_all, double diagonal_shift, double pivot_tolerance,
                     bool allow_replacement, double replacement_value, T* out_panels_all,
                     int32_t* out_status, typename ScalarOps<T>::Real* out_minimum_pivot,
                     int32_t* out_replaced, int32_t* out_rejected, int32_t* out_nonzeros,
                     uint8_t* out_finite, int32_t* out_minimum_position, int8_t* out_pivot_kinds) {
  using Ops = ScalarOps<T>;
  using Real = typename Ops::Real;

  constexpr int64_t kMaxI32 = std::numeric_limits<int32_t>::max();
  if (view.factor_size > kMaxI32 || view.size > kMaxI32) {
    return PHX_COMPUTE_INDEX_RANGE_ERROR;
  }

  const ArenaSizes arenas = compute_arena_sizes(view);
  if (!arenas.valid || arenas.max_height > kMaxI32) return PHX_COMPUTE_INDEX_RANGE_ERROR;

  std::vector<T> front_arena(arenas.max_front);
  std::vector<T> stack_arena(arenas.max_stack);
  std::vector<T> pivot_block(static_cast<std::size_t>(arenas.max_columns) *
                             static_cast<std::size_t>(arenas.max_columns));
  std::vector<T> panels_scratch;
  if (out_panels_all == nullptr) {
    panels_scratch.resize(static_cast<std::size_t>(view.factor_size));
  }
  std::vector<StackFrame> stack;
  stack.reserve(static_cast<std::size_t>(view.num_supernodes));

  const Real eps = std::numeric_limits<Real>::epsilon();
  const char trans = Ops::kComplex ? 'C' : 'T';
  const T one = Ops::one();
  const Real shift_r = static_cast<Real>(diagonal_shift);

  for (int64_t b = 0; b < batch_count; ++b) {
    const T* values = values_all + b * view.input_nnz;
    T* panels = (out_panels_all != nullptr) ? (out_panels_all + b * view.factor_size)
                                            : panels_scratch.data();
    int8_t* kinds = (out_pivot_kinds != nullptr) ? (out_pivot_kinds + b * view.size) : nullptr;

    std::fill(panels, panels + view.factor_size, Ops::zero());
    for (int64_t e = 0; e < view.num_entries; ++e) {
      T v = values[view.input_sources[e]];
      if constexpr (Ops::kComplex) {
        if (view.input_conjugate[e] != 0) v = Ops::conj(v);
      }
      panels[view.input_targets[e]] = v;
    }
    if (diagonal_shift != 0.0) {
      for (int64_t i = 0; i < view.size; ++i) {
        panels[view.diagonal_targets[i]] += Ops::from_real(shift_r);
      }
    }
    if (kinds != nullptr) {
      std::fill(kinds, kinds + view.size, static_cast<int8_t>(PHX_SPARSE_PIVOT_BLOCKED));
    }

    PivotState<T> state;
    stack.clear();
    std::size_t stack_top = 0;

    for (int64_t node = 0; node < view.num_supernodes; ++node) {
      const int64_t first = view.supernode_columns[node];
      const int64_t columns = view.supernode_columns[node + 1] - first;
      const int64_t height = view.row_offsets[node + 1] - view.row_offsets[node];
      const int64_t u = height - columns;
      const int64_t start = view.value_offsets[node];
      const auto hh = static_cast<std::size_t>(height) * static_cast<std::size_t>(height);

      T* front = front_arena.data();
      std::fill(front, front + hh, Ops::zero());
      const auto panel_count = static_cast<std::size_t>(height) * static_cast<std::size_t>(columns);
      if (panel_count > 0) {
        std::memcpy(front, panels + start, panel_count * sizeof(T));
      }

      const int64_t n_children = view.child_counts[node];
      for (int64_t c = 0; c < n_children; ++c) {
        const StackFrame frame = stack.back();
        stack.pop_back();
        stack_top = frame.offset;
        if (frame.u > 0) {
          extend_add_lower(front, height, stack_arena.data() + frame.offset, frame.u,
                           view.relative + view.update_offsets[frame.node],
                           view.contiguous_update[frame.node] != 0);
        }
      }

      // Check blocked-potrf eligibility.
      bool blocked = true;
      for (int64_t j = 0; j < columns; ++j) {
        const T d = front[col_idx(j, j, height)];
        if (!Ops::is_finite(d)) {
          blocked = false;
          break;
        }
        if constexpr (Ops::kComplex) {
          const double re_abs = std::abs(static_cast<double>(Ops::real(d)));
          const double tol =
              std::max(pivot_tolerance, 64.0 * static_cast<double>(eps) * std::max(1.0, re_abs));
          if (!(std::abs(static_cast<double>(Ops::imag(d))) <= tol)) {
            blocked = false;
            break;
          }
        }
      }

      if (blocked && columns > 0) {
        // Copy lower triangle of front[:columns, :columns] into pivot_block (columns x columns).
        for (int64_t j = 0; j < columns; ++j) {
          for (int64_t i = 0; i < j; ++i) {
            pivot_block[col_idx(i, j, columns)] = Ops::zero();
          }
          for (int64_t i = j; i < columns; ++i) {
            pivot_block[col_idx(i, j, columns)] = front[col_idx(i, j, height)];
          }
        }
        int32_t info = 0;
        phx::compute::blas::potrf('L', static_cast<int32_t>(columns), pivot_block.data(),
                                  static_cast<int32_t>(columns), info);
        if (info != 0) {
          blocked = false;
        } else {
          Real smallest_val = std::numeric_limits<Real>::infinity();
          int64_t smallest_idx = 0;
          for (int64_t j = 0; j < columns; ++j) {
            const Real p = Ops::abs2(pivot_block[col_idx(j, j, columns)]);
            if (!std::isfinite(p) ||
                (pivot_tolerance > 0.0 && !(static_cast<double>(p) > pivot_tolerance))) {
              blocked = false;
              break;
            }
            if (p < smallest_val) {
              smallest_val = p;
              smallest_idx = j;
            }
          }
          if (blocked) {
            state.observe(smallest_val, static_cast<int32_t>(start + smallest_idx * (height + 1)));
          }
        }
      }

      T* panel_dst = panels + start;
      T* update_dst = stack_arena.data() + stack_top;
      const auto uu = static_cast<std::size_t>(u) * static_cast<std::size_t>(u);

      if (blocked) {
        // Write L11 (lower triangle, zero strict upper) into panel_dst.
        for (int64_t j = 0; j < columns; ++j) {
          for (int64_t i = 0; i < j; ++i) {
            panel_dst[col_idx(i, j, height)] = Ops::zero();
          }
          for (int64_t i = j; i < columns; ++i) {
            panel_dst[col_idx(i, j, height)] = pivot_block[col_idx(i, j, columns)];
          }
        }
        if (u > 0) {
          // Copy A21 into panel_dst[columns:, :] and solve L21 * L11^H = A21 in place.
          for (int64_t j = 0; j < columns; ++j) {
            std::memcpy(panel_dst + col_idx(columns, j, height),
                        front + col_idx(columns, j, height),
                        static_cast<std::size_t>(u) * sizeof(T));
          }
          phx::compute::blas::trsm('R', 'L', trans, 'N', static_cast<int32_t>(u),
                                   static_cast<int32_t>(columns), one, pivot_block.data(),
                                   static_cast<int32_t>(columns), panel_dst + columns,
                                   static_cast<int32_t>(height));
          // Initialize update_dst lower triangle from front[columns:, columns:] and apply -L21
          // L21^H.
          for (int64_t j = 0; j < u; ++j) {
            for (int64_t i = 0; i < j; ++i) {
              update_dst[col_idx(i, j, u)] = Ops::zero();
            }
            for (int64_t i = j; i < u; ++i) {
              update_dst[col_idx(i, j, u)] = front[col_idx(columns + i, columns + j, height)];
            }
          }
          rank_update_lower<T>(static_cast<int32_t>(u), static_cast<int32_t>(columns), Real{-1},
                               panel_dst + columns, static_cast<int32_t>(height), Real{1},
                               update_dst, static_cast<int32_t>(u));
        }
      } else {
        unblocked_front<T>(front, (kinds != nullptr) ? (kinds + first) : nullptr, columns, height,
                           start, state, pivot_tolerance, allow_replacement, replacement_value);
        // Copy lower trapezoid of front[:, :columns] to panel_dst.
        for (int64_t j = 0; j < columns; ++j) {
          for (int64_t i = 0; i < j; ++i) {
            panel_dst[col_idx(i, j, height)] = Ops::zero();
          }
          for (int64_t i = j; i < height; ++i) {
            panel_dst[col_idx(i, j, height)] = front[col_idx(i, j, height)];
          }
        }
        // Copy lower triangle of front[columns:, columns:] to update_dst.
        for (int64_t j = 0; j < u; ++j) {
          for (int64_t i = 0; i < j; ++i) {
            update_dst[col_idx(i, j, u)] = Ops::zero();
          }
          for (int64_t i = j; i < u; ++i) {
            update_dst[col_idx(i, j, u)] = front[col_idx(columns + i, columns + j, height)];
          }
        }
      }

      stack.push_back({node, stack_top, u});
      stack_top += uu;
    }

    bool all_finite = true;
    int32_t nnz_count = 0;
    for (int64_t p = 0; p < view.factor_size; ++p) {
      if (!Ops::is_finite(panels[p])) {
        all_finite = false;
      }
      if (!Ops::is_zero(panels[p])) {
        ++nnz_count;
      }
    }
    if (!all_finite) {
      state.status = PHX_SPARSE_FACTOR_NONFINITE;
    }
    out_status[b] = state.status;
    out_minimum_pivot[b] = state.minimum_pivot;
    out_replaced[b] = state.replaced;
    out_rejected[b] = state.rejected;
    if (out_nonzeros != nullptr) out_nonzeros[b] = nnz_count;
    if (out_finite != nullptr) {
      out_finite[b] = static_cast<uint8_t>(state.status != PHX_SPARSE_FACTOR_NONFINITE ? 1 : 0);
    }
    if (out_minimum_position != nullptr) out_minimum_position[b] = state.minimum_position;
  }
  return PHX_COMPUTE_OK;
}

template <class T>
int32_t solve_typed(int32_t panels_dtype, int32_t rhs_dtype, int64_t batch_count, int64_t nrhs,
                    const phx_sparse_supernodal_view& view, const void* panels_raw,
                    const void* rhs_raw, T* out_sol_all, int32_t* out_fwd, int32_t* out_bwd) {
  using Ops = ScalarOps<T>;
  const int64_t size = view.size;
  if (size == 0 || nrhs == 0) {
    for (int64_t b = 0; b < batch_count; ++b) {
      out_fwd[b] = PHX_SPARSE_TRIANGULAR_SUCCESS;
      out_bwd[b] = PHX_SPARSE_TRIANGULAR_SUCCESS;
    }
    return PHX_COMPUTE_OK;
  }

  constexpr int64_t kMaxI32 = std::numeric_limits<int32_t>::max();
  if (size > kMaxI32 || nrhs > kMaxI32) {
    return PHX_COMPUTE_INDEX_RANGE_ERROR;
  }

  int64_t max_u = 0;
  for (int64_t node = 0; node < view.num_supernodes; ++node) {
    const int64_t c = view.supernode_columns[node + 1] - view.supernode_columns[node];
    const int64_t h = view.row_offsets[node + 1] - view.row_offsets[node];
    if (c < 0 || h < c) return PHX_COMPUTE_INVALID_INPUT;
    if (h > kMaxI32) return PHX_COMPUTE_INDEX_RANGE_ERROR;
    if (h - c > max_u) max_u = h - c;
  }

  std::size_t work_size = 0;
  std::size_t tmp_size = 0;
  if (!checked_mul_size(static_cast<std::size_t>(size), static_cast<std::size_t>(nrhs),
                        work_size) ||
      !checked_mul_size(static_cast<std::size_t>(max_u), static_cast<std::size_t>(nrhs),
                        tmp_size)) {
    return PHX_COMPUTE_INDEX_RANGE_ERROR;
  }

  std::vector<T> work(work_size);
  std::vector<T> tmp(tmp_size);
  std::vector<T> panels_conv;
  std::vector<T> rhs_conv;
  const int32_t self_code =
      std::is_same_v<T, float>
          ? PHX_SPARSE_F32
          : (std::is_same_v<T, double>
                 ? PHX_SPARSE_F64
                 : (std::is_same_v<T, std::complex<float>> ? PHX_SPARSE_C64 : PHX_SPARSE_C128));
  const bool need_panels_conv = (panels_dtype != self_code);
  const bool need_rhs_conv = (rhs_dtype != self_code);
  if (need_panels_conv) panels_conv.resize(static_cast<std::size_t>(view.factor_size));
  if (need_rhs_conv) rhs_conv.resize(work_size);

  const std::size_t panels_item = dtype_itemsize(panels_dtype);
  const std::size_t rhs_item = dtype_itemsize(rhs_dtype);
  const char trans = Ops::kComplex ? 'C' : 'T';
  const T one = Ops::one();
  const T zero = Ops::zero();
  const T neg_one = -Ops::one();

  for (int64_t b = 0; b < batch_count; ++b) {
    const T* panels = nullptr;
    if (need_panels_conv) {
      const auto* ptr = static_cast<const uint8_t*>(panels_raw) +
                        static_cast<std::size_t>(b * view.factor_size) * panels_item;
      if (!convert_from_code<T>(panels_dtype, ptr, view.factor_size, panels_conv.data())) {
        return PHX_COMPUTE_INVALID_ARGUMENT;
      }
      panels = panels_conv.data();
    } else {
      panels = static_cast<const T*>(panels_raw) + b * view.factor_size;
    }

    const T* rhs = nullptr;
    if (need_rhs_conv) {
      const auto* ptr =
          static_cast<const uint8_t*>(rhs_raw) + static_cast<std::size_t>(b) * work_size * rhs_item;
      if (!convert_from_code<T>(rhs_dtype, ptr, static_cast<int64_t>(work_size), rhs_conv.data())) {
        return PHX_COMPUTE_INVALID_ARGUMENT;
      }
      rhs = rhs_conv.data();
    } else {
      rhs = static_cast<const T*>(rhs_raw) + static_cast<std::size_t>(b) * work_size;
    }

    // Permute row-major RHS (size x nrhs) into column-major work (size x nrhs).
    for (int64_t p = 0; p < size; ++p) {
      const int64_t orig = view.elimination[p];
      const T* src_row = rhs + static_cast<std::size_t>(orig) * static_cast<std::size_t>(nrhs);
      for (int64_t k = 0; k < nrhs; ++k) {
        work[col_idx(p, k, size)] = src_row[k];
      }
    }

    // Forward sweep: L y = b.
    for (int64_t node = 0; node < view.num_supernodes; ++node) {
      const int64_t first = view.supernode_columns[node];
      const int64_t c = view.supernode_columns[node + 1] - first;
      const int64_t h = view.row_offsets[node + 1] - view.row_offsets[node];
      const int64_t u = h - c;
      const T* panel = panels + view.value_offsets[node];
      if (c > 0) {
        phx::compute::blas::trsm('L', 'L', 'N', 'N', static_cast<int32_t>(c),
                                 static_cast<int32_t>(nrhs), one, panel, static_cast<int32_t>(h),
                                 work.data() + first, static_cast<int32_t>(size));
      }
      if (u > 0 && c > 0) {
        phx::compute::blas::gemm('N', 'N', static_cast<int32_t>(u), static_cast<int32_t>(nrhs),
                                 static_cast<int32_t>(c), one, panel + c, static_cast<int32_t>(h),
                                 work.data() + first, static_cast<int32_t>(size), zero, tmp.data(),
                                 static_cast<int32_t>(u));
        const int64_t* below = view.rows + view.row_offsets[node] + c;
        for (int64_t k = 0; k < nrhs; ++k) {
          T* work_col = work.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(size);
          const T* tmp_col = tmp.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(u);
          for (int64_t i = 0; i < u; ++i) {
            work_col[below[i]] -= tmp_col[i];
          }
        }
      }
    }

    bool fwd_ok = true;
    for (const T& v : work) {
      if (!Ops::is_finite(v)) {
        fwd_ok = false;
        break;
      }
    }
    out_fwd[b] = fwd_ok ? PHX_SPARSE_TRIANGULAR_SUCCESS : PHX_SPARSE_TRIANGULAR_NONFINITE;

    // Backward sweep: L^H x = y.
    for (int64_t node = view.num_supernodes - 1; node >= 0; --node) {
      const int64_t first = view.supernode_columns[node];
      const int64_t c = view.supernode_columns[node + 1] - first;
      const int64_t h = view.row_offsets[node + 1] - view.row_offsets[node];
      const int64_t u = h - c;
      const T* panel = panels + view.value_offsets[node];
      if (u > 0 && c > 0) {
        const int64_t* below = view.rows + view.row_offsets[node] + c;
        for (int64_t k = 0; k < nrhs; ++k) {
          const T* work_col =
              work.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(size);
          T* tmp_col = tmp.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(u);
          for (int64_t i = 0; i < u; ++i) {
            tmp_col[i] = work_col[below[i]];
          }
        }
        phx::compute::blas::gemm(trans, 'N', static_cast<int32_t>(c), static_cast<int32_t>(nrhs),
                                 static_cast<int32_t>(u), neg_one, panel + c,
                                 static_cast<int32_t>(h), tmp.data(), static_cast<int32_t>(u), one,
                                 work.data() + first, static_cast<int32_t>(size));
      }
      if (c > 0) {
        phx::compute::blas::trsm('L', 'L', trans, 'N', static_cast<int32_t>(c),
                                 static_cast<int32_t>(nrhs), one, panel, static_cast<int32_t>(h),
                                 work.data() + first, static_cast<int32_t>(size));
      }
    }

    bool bwd_ok = true;
    for (const T& v : work) {
      if (!Ops::is_finite(v)) {
        bwd_ok = false;
        break;
      }
    }
    out_bwd[b] = bwd_ok ? PHX_SPARSE_TRIANGULAR_SUCCESS : PHX_SPARSE_TRIANGULAR_NONFINITE;

    // Unpermute column-major work into row-major out_sol.
    T* out_sol = out_sol_all + static_cast<std::size_t>(b) * work_size;
    for (int64_t p = 0; p < size; ++p) {
      const int64_t orig = view.elimination[p];
      T* dst_row = out_sol + static_cast<std::size_t>(orig) * static_cast<std::size_t>(nrhs);
      for (int64_t k = 0; k < nrhs; ++k) {
        dst_row[k] = work[col_idx(p, k, size)];
      }
    }
  }
  return PHX_COMPUTE_OK;
}

template <class T>
int32_t tangent_typed(int32_t panels_dtype, int32_t seed_dtype, int64_t batch_count,
                      const phx_sparse_supernodal_view& view, const void* panels_raw,
                      const int8_t* pivot_kinds_all, const void* seed_raw, T* out_tangents_all) {
  using Ops = ScalarOps<T>;
  using Real = typename Ops::Real;

  constexpr int64_t kMaxI32 = std::numeric_limits<int32_t>::max();
  const ArenaSizes arenas = compute_arena_sizes(view);
  if (!arenas.valid || view.size > kMaxI32 || arenas.max_height > kMaxI32) {
    return PHX_COMPUTE_INDEX_RANGE_ERROR;
  }

  std::vector<T> front_arena(arenas.max_front);
  std::vector<T> stack_arena(arenas.max_stack);
  const auto cc_max =
      static_cast<std::size_t>(arenas.max_columns) * static_cast<std::size_t>(arenas.max_columns);
  const auto uu_max =
      static_cast<std::size_t>(arenas.max_update) * static_cast<std::size_t>(arenas.max_update);
  std::vector<T> herm_buf(cc_max);
  std::vector<T> ft_buf(cc_max);
  std::vector<T> prod_buf(uu_max);
  std::vector<StackFrame> stack;
  stack.reserve(static_cast<std::size_t>(view.num_supernodes));

  const int32_t self_code =
      std::is_same_v<T, float>
          ? PHX_SPARSE_F32
          : (std::is_same_v<T, double>
                 ? PHX_SPARSE_F64
                 : (std::is_same_v<T, std::complex<float>> ? PHX_SPARSE_C64 : PHX_SPARSE_C128));
  const bool need_panels_conv = (panels_dtype != self_code);
  const bool need_seed_conv = (seed_dtype != self_code);
  std::vector<T> panels_conv(need_panels_conv ? static_cast<std::size_t>(view.factor_size) : 0);
  std::vector<T> seed_conv(need_seed_conv ? static_cast<std::size_t>(view.factor_size) : 0);
  const std::size_t panels_item = dtype_itemsize(panels_dtype);
  const std::size_t seed_item = dtype_itemsize(seed_dtype);

  const char trans = Ops::kComplex ? 'C' : 'T';
  const T one = Ops::one();
  const T zero = Ops::zero();
  const T neg_one = -Ops::one();

  for (int64_t b = 0; b < batch_count; ++b) {
    const T* panels = nullptr;
    if (need_panels_conv) {
      const auto* ptr = static_cast<const uint8_t*>(panels_raw) +
                        static_cast<std::size_t>(b * view.factor_size) * panels_item;
      if (!convert_from_code<T>(panels_dtype, ptr, view.factor_size, panels_conv.data())) {
        return PHX_COMPUTE_INVALID_ARGUMENT;
      }
      panels = panels_conv.data();
    } else {
      panels = static_cast<const T*>(panels_raw) + b * view.factor_size;
    }

    const T* seed = nullptr;
    if (need_seed_conv) {
      const auto* ptr = static_cast<const uint8_t*>(seed_raw) +
                        static_cast<std::size_t>(b * view.factor_size) * seed_item;
      if (!convert_from_code<T>(seed_dtype, ptr, view.factor_size, seed_conv.data())) {
        return PHX_COMPUTE_INVALID_ARGUMENT;
      }
      seed = seed_conv.data();
    } else {
      seed = static_cast<const T*>(seed_raw) + b * view.factor_size;
    }

    const int8_t* kinds = pivot_kinds_all + b * view.size;
    T* out_tan = out_tangents_all + b * view.factor_size;
    std::fill(out_tan, out_tan + view.factor_size, Ops::zero());

    stack.clear();
    std::size_t stack_top = 0;

    for (int64_t node = 0; node < view.num_supernodes; ++node) {
      const int64_t first = view.supernode_columns[node];
      const int64_t c = view.supernode_columns[node + 1] - first;
      const int64_t h = view.row_offsets[node + 1] - view.row_offsets[node];
      const int64_t u = h - c;
      const int64_t start = view.value_offsets[node];
      const auto hh = static_cast<std::size_t>(h) * static_cast<std::size_t>(h);
      const auto panel_count = static_cast<std::size_t>(h) * static_cast<std::size_t>(c);

      const T* panel = panels + start;
      T* front = front_arena.data();
      std::fill(front, front + hh, Ops::zero());
      if (panel_count > 0) {
        std::memcpy(front, seed + start, panel_count * sizeof(T));
      }

      const int64_t n_children = view.child_counts[node];
      for (int64_t k = 0; k < n_children; ++k) {
        const StackFrame frame = stack.back();
        stack.pop_back();
        stack_top = frame.offset;
        if (frame.u > 0) {
          extend_add_lower(front, h, stack_arena.data() + frame.offset, frame.u,
                           view.relative + view.update_offsets[frame.node],
                           view.contiguous_update[frame.node] != 0);
        }
      }

      T* tan_dst = out_tan + start;
      T* update_dst = stack_arena.data() + stack_top;
      const auto uu = static_cast<std::size_t>(u) * static_cast<std::size_t>(u);

      if (c > 0 && kinds[first] == PHX_SPARSE_PIVOT_BLOCKED) {
        // hermitian = tril(block) + tril(block, -1)^H
        for (int64_t j = 0; j < c; ++j) {
          herm_buf[col_idx(j, j, c)] = front[col_idx(j, j, h)];
          for (int64_t i = j + 1; i < c; ++i) {
            const T val = front[col_idx(i, j, h)];
            herm_buf[col_idx(i, j, c)] = val;
            herm_buf[col_idx(j, i, c)] = Ops::conj(val);
          }
        }
        // scaled = L11^{-1} hermitian L11^{-H}
        phx::compute::blas::trsm('L', 'L', 'N', 'N', static_cast<int32_t>(c),
                                 static_cast<int32_t>(c), one, panel, static_cast<int32_t>(h),
                                 herm_buf.data(), static_cast<int32_t>(c));
        phx::compute::blas::trsm('R', 'L', trans, 'N', static_cast<int32_t>(c),
                                 static_cast<int32_t>(c), one, panel, static_cast<int32_t>(h),
                                 herm_buf.data(), static_cast<int32_t>(c));
        // phi = tril(scaled, -1) + diag(0.5 * real(diag(scaled)))
        for (int64_t j = 0; j < c; ++j) {
          for (int64_t i = 0; i < j; ++i) {
            herm_buf[col_idx(i, j, c)] = Ops::zero();
          }
          herm_buf[col_idx(j, j, c)] =
              Ops::from_real(Real{0.5} * Ops::real(herm_buf[col_idx(j, j, c)]));
        }
        // factor_tangent = L11 @ phi
        phx::compute::blas::gemm('N', 'N', static_cast<int32_t>(c), static_cast<int32_t>(c),
                                 static_cast<int32_t>(c), one, panel, static_cast<int32_t>(h),
                                 herm_buf.data(), static_cast<int32_t>(c), zero, ft_buf.data(),
                                 static_cast<int32_t>(c));
        for (int64_t j = 0; j < c; ++j) {
          for (int64_t i = 0; i < j; ++i) {
            ft_buf[col_idx(i, j, c)] = Ops::zero();
            tan_dst[col_idx(i, j, h)] = Ops::zero();
          }
          for (int64_t i = j; i < c; ++i) {
            tan_dst[col_idx(i, j, h)] = ft_buf[col_idx(i, j, c)];
          }
        }
        if (u > 0) {
          // lower_tangent = (front[c:, :c] - L21 @ factor_tangent^H) L11^{-H}
          for (int64_t j = 0; j < c; ++j) {
            std::memcpy(tan_dst + col_idx(c, j, h), front + col_idx(c, j, h),
                        static_cast<std::size_t>(u) * sizeof(T));
          }
          phx::compute::blas::gemm('N', trans, static_cast<int32_t>(u), static_cast<int32_t>(c),
                                   static_cast<int32_t>(c), neg_one, panel + c,
                                   static_cast<int32_t>(h), ft_buf.data(), static_cast<int32_t>(c),
                                   one, tan_dst + c, static_cast<int32_t>(h));
          phx::compute::blas::trsm('R', 'L', trans, 'N', static_cast<int32_t>(u),
                                   static_cast<int32_t>(c), one, panel, static_cast<int32_t>(h),
                                   tan_dst + c, static_cast<int32_t>(h));
          // product = lower_tangent @ L21^H
          phx::compute::blas::gemm('N', trans, static_cast<int32_t>(u), static_cast<int32_t>(u),
                                   static_cast<int32_t>(c), one, tan_dst + c,
                                   static_cast<int32_t>(h), panel + c, static_cast<int32_t>(h),
                                   zero, prod_buf.data(), static_cast<int32_t>(u));
          for (int64_t j = 0; j < u; ++j) {
            for (int64_t i = 0; i < j; ++i) {
              update_dst[col_idx(i, j, u)] = Ops::zero();
            }
            for (int64_t i = j; i < u; ++i) {
              const T sym = prod_buf[col_idx(i, j, u)] + Ops::conj(prod_buf[col_idx(j, i, u)]);
              update_dst[col_idx(i, j, u)] = front[col_idx(c + i, c + j, h)] - sym;
            }
          }
        }
      } else {
        for (int64_t p = 0; p < c; ++p) {
          const Real root = Ops::real(panel[col_idx(p, p, h)]);
          const Real root_tan = (kinds[first + p] == PHX_SPARSE_PIVOT_ACCEPTED)
                                    ? (Ops::real(front[col_idx(p, p, h)]) / (Real{2} * root))
                                    : Real{0};
          front[col_idx(p, p, h)] = Ops::from_real(root_tan);
          const T* p_col = panel + col_idx(0, p, h);
          T* f_col = front + col_idx(0, p, h);
          for (int64_t i = p + 1; i < h; ++i) {
            f_col[i] = (f_col[i] - p_col[i] * root_tan) / root;
          }
          for (int64_t j = p + 1; j < h; ++j) {
            const T conj_p_j = Ops::conj(p_col[j]);
            const T conj_f_j = Ops::conj(f_col[j]);
            T* dst_col = front + col_idx(0, j, h);
            for (int64_t i = j; i < h; ++i) {
              dst_col[i] -= f_col[i] * conj_p_j + p_col[i] * conj_f_j;
            }
          }
        }
        for (int64_t j = 0; j < c; ++j) {
          for (int64_t i = 0; i < j; ++i)
            tan_dst[col_idx(i, j, h)] = Ops::zero();
          for (int64_t i = j; i < h; ++i)
            tan_dst[col_idx(i, j, h)] = front[col_idx(i, j, h)];
        }
        for (int64_t j = 0; j < u; ++j) {
          for (int64_t i = 0; i < j; ++i)
            update_dst[col_idx(i, j, u)] = Ops::zero();
          for (int64_t i = j; i < u; ++i) {
            update_dst[col_idx(i, j, u)] = front[col_idx(c + i, c + j, h)];
          }
        }
      }

      stack.push_back({node, stack_top, u});
      stack_top += uu;
    }
  }
  return PHX_COMPUTE_OK;
}

template <class T>
int32_t product_typed(int32_t left_dtype, int32_t right_dtype, int64_t batch_count,
                      const phx_sparse_supernodal_view& view, const void* left_raw,
                      const void* right_raw, T* out_prod_all) {
  using Ops = ScalarOps<T>;

  constexpr int64_t kMaxI32 = std::numeric_limits<int32_t>::max();
  const ArenaSizes arenas = compute_arena_sizes(view);
  if (!arenas.valid || view.size > kMaxI32 || arenas.max_height > kMaxI32) {
    return PHX_COMPUTE_INDEX_RANGE_ERROR;
  }

  std::vector<T> front_arena(arenas.max_front);
  std::vector<T> prod_arena(arenas.max_front);
  std::vector<T> stack_arena(arenas.max_stack);
  std::vector<StackFrame> stack;
  stack.reserve(static_cast<std::size_t>(view.num_supernodes));

  const int32_t self_code =
      std::is_same_v<T, float>
          ? PHX_SPARSE_F32
          : (std::is_same_v<T, double>
                 ? PHX_SPARSE_F64
                 : (std::is_same_v<T, std::complex<float>> ? PHX_SPARSE_C64 : PHX_SPARSE_C128));
  const bool need_left_conv = (left_dtype != self_code);
  const bool need_right_conv = (right_dtype != self_code);
  std::vector<T> left_conv(need_left_conv ? static_cast<std::size_t>(view.factor_size) : 0);
  std::vector<T> right_conv(need_right_conv ? static_cast<std::size_t>(view.factor_size) : 0);
  const std::size_t left_item = dtype_itemsize(left_dtype);
  const std::size_t right_item = dtype_itemsize(right_dtype);

  const char trans = Ops::kComplex ? 'C' : 'T';
  const T one = Ops::one();
  const T zero = Ops::zero();

  for (int64_t b = 0; b < batch_count; ++b) {
    const T* left = nullptr;
    if (need_left_conv) {
      const auto* ptr = static_cast<const uint8_t*>(left_raw) +
                        static_cast<std::size_t>(b * view.factor_size) * left_item;
      if (!convert_from_code<T>(left_dtype, ptr, view.factor_size, left_conv.data())) {
        return PHX_COMPUTE_INVALID_ARGUMENT;
      }
      left = left_conv.data();
    } else {
      left = static_cast<const T*>(left_raw) + b * view.factor_size;
    }

    const T* right = nullptr;
    if (need_right_conv) {
      const auto* ptr = static_cast<const uint8_t*>(right_raw) +
                        static_cast<std::size_t>(b * view.factor_size) * right_item;
      if (!convert_from_code<T>(right_dtype, ptr, view.factor_size, right_conv.data())) {
        return PHX_COMPUTE_INVALID_ARGUMENT;
      }
      right = right_conv.data();
    } else {
      right = static_cast<const T*>(right_raw) + b * view.factor_size;
    }

    T* out_prod = out_prod_all + b * view.factor_size;
    std::fill(out_prod, out_prod + view.factor_size, Ops::zero());
    stack.clear();
    std::size_t stack_top = 0;

    for (int64_t node = 0; node < view.num_supernodes; ++node) {
      const int64_t c = view.supernode_columns[node + 1] - view.supernode_columns[node];
      const int64_t h = view.row_offsets[node + 1] - view.row_offsets[node];
      const int64_t u = h - c;
      const int64_t start = view.value_offsets[node];

      T* front = front_arena.data();
      T* prod = prod_arena.data();
      if (h > 0 && c > 0) {
        phx::compute::blas::gemm('N', trans, static_cast<int32_t>(h), static_cast<int32_t>(h),
                                 static_cast<int32_t>(c), one, left + start,
                                 static_cast<int32_t>(h), right + start, static_cast<int32_t>(h),
                                 zero, prod, static_cast<int32_t>(h));
        for (int64_t j = 0; j < h; ++j) {
          for (int64_t i = j; i < h; ++i) {
            front[col_idx(i, j, h)] = prod[col_idx(i, j, h)] + Ops::conj(prod[col_idx(j, i, h)]);
          }
        }
      } else {
        std::fill(front, front + static_cast<std::size_t>(h) * static_cast<std::size_t>(h),
                  Ops::zero());
      }

      const int64_t n_children = view.child_counts[node];
      for (int64_t k = 0; k < n_children; ++k) {
        const StackFrame frame = stack.back();
        stack.pop_back();
        stack_top = frame.offset;
        if (frame.u > 0) {
          extend_add_lower(front, h, stack_arena.data() + frame.offset, frame.u,
                           view.relative + view.update_offsets[frame.node],
                           view.contiguous_update[frame.node] != 0);
        }
      }

      T* dst = out_prod + start;
      for (int64_t j = 0; j < c; ++j) {
        for (int64_t i = 0; i < j; ++i)
          dst[col_idx(i, j, h)] = Ops::zero();
        for (int64_t i = j; i < h; ++i)
          dst[col_idx(i, j, h)] = front[col_idx(i, j, h)];
      }
      T* update_dst = stack_arena.data() + stack_top;
      for (int64_t j = 0; j < u; ++j) {
        for (int64_t i = 0; i < j; ++i)
          update_dst[col_idx(i, j, u)] = Ops::zero();
        for (int64_t i = j; i < u; ++i) {
          update_dst[col_idx(i, j, u)] = front[col_idx(c + i, c + j, h)];
        }
      }
      stack.push_back({node, stack_top, u});
      stack_top += static_cast<std::size_t>(u) * static_cast<std::size_t>(u);
    }
  }
  return PHX_COMPUTE_OK;
}

bool validate_supernodal_common(const phx_sparse_supernodal_view* view) noexcept {
  if (view == nullptr) return false;
  if (view->size < 0 || view->num_supernodes < 0 || view->factor_size < 0 || view->input_nnz < 0 ||
      view->num_entries < 0 || view->rows_len < 0 || view->relative_len < 0) {
    return false;
  }
  if (view->num_supernodes > 0) {
    if (view->supernode_columns == nullptr || view->row_offsets == nullptr ||
        view->value_offsets == nullptr || view->update_offsets == nullptr ||
        view->contiguous_update == nullptr || view->child_counts == nullptr) {
      return false;
    }
  }
  if (view->relative_len > 0 && view->relative == nullptr) return false;
  return true;
}

}  // namespace

int32_t supernodal_factor_impl(int32_t dtype_code, int64_t batch_count,
                               const phx_sparse_supernodal_view* view, const void* values,
                               double diagonal_shift, double pivot_tolerance,
                               int32_t allow_replacement, double replacement_value,
                               void* out_panels, int32_t* out_status, void* out_minimum_pivot,
                               int32_t* out_replaced, int32_t* out_rejected, int32_t* out_nonzeros,
                               uint8_t* out_finite, int32_t* out_minimum_position,
                               int8_t* out_pivot_kinds) {
  if (!validate_supernodal_common(view) || batch_count < 0 || dtype_itemsize(dtype_code) == 0) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (batch_count == 0) return PHX_COMPUTE_OK;
  if (out_status == nullptr || out_minimum_pivot == nullptr || out_replaced == nullptr ||
      out_rejected == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (view->input_nnz > 0 && values == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
  if (view->num_entries > 0 && (view->input_sources == nullptr || view->input_targets == nullptr ||
                                view->input_conjugate == nullptr)) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (view->size > 0 && view->diagonal_targets == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;

  const bool allow_rep = (allow_replacement != 0);
  switch (dtype_code) {
    case PHX_SPARSE_F32:
      return factor_typed<float>(batch_count, *view, static_cast<const float*>(values),
                                 diagonal_shift, pivot_tolerance, allow_rep, replacement_value,
                                 static_cast<float*>(out_panels), out_status,
                                 static_cast<float*>(out_minimum_pivot), out_replaced, out_rejected,
                                 out_nonzeros, out_finite, out_minimum_position, out_pivot_kinds);
    case PHX_SPARSE_F64:
      return factor_typed<double>(
          batch_count, *view, static_cast<const double*>(values), diagonal_shift, pivot_tolerance,
          allow_rep, replacement_value, static_cast<double*>(out_panels), out_status,
          static_cast<double*>(out_minimum_pivot), out_replaced, out_rejected, out_nonzeros,
          out_finite, out_minimum_position, out_pivot_kinds);
    case PHX_SPARSE_C64:
      return factor_typed<std::complex<float>>(
          batch_count, *view, static_cast<const std::complex<float>*>(values), diagonal_shift,
          pivot_tolerance, allow_rep, replacement_value,
          static_cast<std::complex<float>*>(out_panels), out_status,
          static_cast<float*>(out_minimum_pivot), out_replaced, out_rejected, out_nonzeros,
          out_finite, out_minimum_position, out_pivot_kinds);
    case PHX_SPARSE_C128:
      return factor_typed<std::complex<double>>(
          batch_count, *view, static_cast<const std::complex<double>*>(values), diagonal_shift,
          pivot_tolerance, allow_rep, replacement_value,
          static_cast<std::complex<double>*>(out_panels), out_status,
          static_cast<double*>(out_minimum_pivot), out_replaced, out_rejected, out_nonzeros,
          out_finite, out_minimum_position, out_pivot_kinds);
    default:
      return PHX_COMPUTE_INVALID_ARGUMENT;
  }
}

int32_t supernodal_solve_impl(int32_t panels_dtype_code, int32_t rhs_dtype_code,
                              int32_t out_dtype_code, int64_t batch_count, int64_t nrhs,
                              const phx_sparse_supernodal_view* view, const void* panels,
                              const void* rhs, void* out_solution, int32_t* out_forward_status,
                              int32_t* out_backward_status) {
  if (view == nullptr || batch_count < 0 || nrhs < 0 || dtype_itemsize(panels_dtype_code) == 0 ||
      dtype_itemsize(rhs_dtype_code) == 0 || dtype_itemsize(out_dtype_code) == 0) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (batch_count == 0) return PHX_COMPUTE_OK;
  if (out_forward_status == nullptr || out_backward_status == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (view->size > 0) {
    if (view->elimination == nullptr || view->supernode_columns == nullptr ||
        view->row_offsets == nullptr || view->value_offsets == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (view->rows_len > 0 && view->rows == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (view->factor_size > 0 && panels == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (nrhs > 0 && (rhs == nullptr || out_solution == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
  }
  switch (out_dtype_code) {
    case PHX_SPARSE_F32:
      return solve_typed<float>(panels_dtype_code, rhs_dtype_code, batch_count, nrhs, *view, panels,
                                rhs, static_cast<float*>(out_solution), out_forward_status,
                                out_backward_status);
    case PHX_SPARSE_F64:
      return solve_typed<double>(panels_dtype_code, rhs_dtype_code, batch_count, nrhs, *view,
                                 panels, rhs, static_cast<double*>(out_solution),
                                 out_forward_status, out_backward_status);
    case PHX_SPARSE_C64:
      return solve_typed<std::complex<float>>(
          panels_dtype_code, rhs_dtype_code, batch_count, nrhs, *view, panels, rhs,
          static_cast<std::complex<float>*>(out_solution), out_forward_status, out_backward_status);
    case PHX_SPARSE_C128:
      return solve_typed<std::complex<double>>(panels_dtype_code, rhs_dtype_code, batch_count, nrhs,
                                               *view, panels, rhs,
                                               static_cast<std::complex<double>*>(out_solution),
                                               out_forward_status, out_backward_status);
    default:
      return PHX_COMPUTE_INVALID_ARGUMENT;
  }
}

int32_t supernodal_tangent_impl(int32_t panels_dtype_code, int32_t seed_dtype_code,
                                int32_t out_dtype_code, int64_t batch_count,
                                const phx_sparse_supernodal_view* view, const void* panels,
                                const int8_t* pivot_kinds, const void* seed, void* out_tangents) {
  if (!validate_supernodal_common(view) || batch_count < 0 ||
      dtype_itemsize(panels_dtype_code) == 0 || dtype_itemsize(seed_dtype_code) == 0 ||
      dtype_itemsize(out_dtype_code) == 0) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (batch_count == 0 || view->size == 0) return PHX_COMPUTE_OK;
  if (panels == nullptr || pivot_kinds == nullptr || seed == nullptr || out_tangents == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  switch (out_dtype_code) {
    case PHX_SPARSE_F32:
      return tangent_typed<float>(panels_dtype_code, seed_dtype_code, batch_count, *view, panels,
                                  pivot_kinds, seed, static_cast<float*>(out_tangents));
    case PHX_SPARSE_F64:
      return tangent_typed<double>(panels_dtype_code, seed_dtype_code, batch_count, *view, panels,
                                   pivot_kinds, seed, static_cast<double*>(out_tangents));
    case PHX_SPARSE_C64:
      return tangent_typed<std::complex<float>>(panels_dtype_code, seed_dtype_code, batch_count,
                                                *view, panels, pivot_kinds, seed,
                                                static_cast<std::complex<float>*>(out_tangents));
    case PHX_SPARSE_C128:
      return tangent_typed<std::complex<double>>(panels_dtype_code, seed_dtype_code, batch_count,
                                                 *view, panels, pivot_kinds, seed,
                                                 static_cast<std::complex<double>*>(out_tangents));
    default:
      return PHX_COMPUTE_INVALID_ARGUMENT;
  }
}

int32_t supernodal_product_impl(int32_t left_dtype_code, int32_t right_dtype_code,
                                int32_t out_dtype_code, int64_t batch_count,
                                const phx_sparse_supernodal_view* view, const void* left,
                                const void* right, void* out_product) {
  if (!validate_supernodal_common(view) || batch_count < 0 ||
      dtype_itemsize(left_dtype_code) == 0 || dtype_itemsize(right_dtype_code) == 0 ||
      dtype_itemsize(out_dtype_code) == 0) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (batch_count == 0 || view->size == 0) return PHX_COMPUTE_OK;
  if (left == nullptr || right == nullptr || out_product == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  switch (out_dtype_code) {
    case PHX_SPARSE_F32:
      return product_typed<float>(left_dtype_code, right_dtype_code, batch_count, *view, left,
                                  right, static_cast<float*>(out_product));
    case PHX_SPARSE_F64:
      return product_typed<double>(left_dtype_code, right_dtype_code, batch_count, *view, left,
                                   right, static_cast<double*>(out_product));
    case PHX_SPARSE_C64:
      return product_typed<std::complex<float>>(left_dtype_code, right_dtype_code, batch_count,
                                                *view, left, right,
                                                static_cast<std::complex<float>*>(out_product));
    case PHX_SPARSE_C128:
      return product_typed<std::complex<double>>(left_dtype_code, right_dtype_code, batch_count,
                                                 *view, left, right,
                                                 static_cast<std::complex<double>*>(out_product));
    default:
      return PHX_COMPUTE_INVALID_ARGUMENT;
  }
}

}  // namespace phx::compute::sparse
