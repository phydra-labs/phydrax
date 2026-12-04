//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Unpadded CSR numeric kernels for sparse triangular substitution (SpTRSV) and
// incomplete/complete LU (ILU(k), ILUT, LU) and Cholesky (IC(k), Cholesky)
// elimination.
#include "sparse/sparse_internal.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "base/capi_guard.hpp"

namespace phx::compute::sparse {
namespace {

template <class T>
int32_t csr_trsv_typed(int64_t batch_count, int64_t size, int64_t nnz, int64_t nrhs,
                       const int64_t* indptr, const int64_t* indices,
                       const int64_t* diagonal_positions, const T* values_all, const T* rhs_all,
                       bool is_upper, bool unit_diagonal, bool conjugate, double pivot_tolerance,
                       T* out_solution_all, int32_t* out_status,
                       typename ScalarOps<T>::Real* out_minimum_pivot, uint8_t* out_finite) {
  using Ops = ScalarOps<T>;
  using Real = typename Ops::Real;
  const Real tol = static_cast<Real>(pivot_tolerance);
  const auto sn = static_cast<std::size_t>(size);
  std::vector<T> safe_diag(sn);
  std::vector<T> acc(static_cast<std::size_t>(nrhs));

  auto maybe_conj = [conjugate](T v) noexcept -> T {
    if constexpr (Ops::kComplex) {
      return conjugate ? Ops::conj(v) : v;
    } else {
      static_cast<void>(conjugate);
      return v;
    }
  };

  for (int64_t b = 0; b < batch_count; ++b) {
    if (size == 0) {
      out_status[b] = PHX_SPARSE_TRIANGULAR_SUCCESS;
      out_minimum_pivot[b] = std::numeric_limits<Real>::infinity();
      out_finite[b] = 1;
      continue;
    }
    const T* values = values_all + b * nnz;
    const T* rhs = rhs_all + b * size * nrhs;
    T* sol = out_solution_all + b * size * nrhs;

    bool inputs_finite = true;
    for (int64_t p = 0; p < nnz; ++p) {
      if (!Ops::is_finite(values[p])) {
        inputs_finite = false;
        break;
      }
    }
    if (inputs_finite) {
      const int64_t rhs_len = size * nrhs;
      for (int64_t i = 0; i < rhs_len; ++i) {
        if (!Ops::is_finite(rhs[i])) {
          inputs_finite = false;
          break;
        }
      }
    }

    bool all_diag_finite = true;
    bool any_zero_pivot = false;
    bool min_is_nan = false;
    Real min_pivot = std::numeric_limits<Real>::infinity();

    for (int64_t r = 0; r < size; ++r) {
      T d = Ops::one();
      if (!unit_diagonal) {
        const int64_t dpos = diagonal_positions[r];
        d = (dpos >= 0 && dpos < nnz) ? maybe_conj(values[dpos]) : Ops::zero();
      }
      const Real d_abs = Ops::abs(d);
      if (std::isnan(d_abs)) {
        min_is_nan = true;
      } else if (d_abs < min_pivot) {
        min_pivot = d_abs;
      }
      const bool d_fin = Ops::is_finite(d);
      if (!d_fin) all_diag_finite = false;
      const bool valid = d_fin && (d_abs > tol);
      if (!(d_abs > tol)) any_zero_pivot = true;
      safe_diag[static_cast<std::size_t>(r)] = valid ? d : Ops::one();
    }

    if (nrhs == 1) {
      if (!is_upper) {
        for (int64_t r = 0; r < size; ++r) {
          T sum = rhs[r];
          const int64_t dpos = unit_diagonal ? -1 : diagonal_positions[r];
          for (int64_t p = indptr[r]; p < indptr[r + 1]; ++p) {
            const int64_t c = indices[p];
            if (c == r || p == dpos) continue;
            sum -= maybe_conj(values[p]) * sol[c];
          }
          sol[r] = unit_diagonal ? sum : (sum / safe_diag[static_cast<std::size_t>(r)]);
        }
      } else {
        for (int64_t r = size - 1; r >= 0; --r) {
          T sum = rhs[r];
          const int64_t dpos = unit_diagonal ? -1 : diagonal_positions[r];
          for (int64_t p = indptr[r]; p < indptr[r + 1]; ++p) {
            const int64_t c = indices[p];
            if (c == r || p == dpos) continue;
            sum -= maybe_conj(values[p]) * sol[c];
          }
          sol[r] = unit_diagonal ? sum : (sum / safe_diag[static_cast<std::size_t>(r)]);
        }
      }
    } else if (nrhs > 1) {
      auto solve_row = [&](int64_t r) noexcept {
        const T* rhs_row = rhs + r * nrhs;
        for (int64_t k = 0; k < nrhs; ++k)
          acc[static_cast<std::size_t>(k)] = rhs_row[k];
        const int64_t dpos = unit_diagonal ? -1 : diagonal_positions[r];
        for (int64_t p = indptr[r]; p < indptr[r + 1]; ++p) {
          const int64_t c = indices[p];
          if (c == r || p == dpos) continue;
          const T a = maybe_conj(values[p]);
          const T* sol_c = sol + c * nrhs;
          for (int64_t k = 0; k < nrhs; ++k) {
            acc[static_cast<std::size_t>(k)] -= a * sol_c[k];
          }
        }
        T* sol_r = sol + r * nrhs;
        if (unit_diagonal) {
          for (int64_t k = 0; k < nrhs; ++k)
            sol_r[k] = acc[static_cast<std::size_t>(k)];
        } else {
          const T d = safe_diag[static_cast<std::size_t>(r)];
          for (int64_t k = 0; k < nrhs; ++k)
            sol_r[k] = acc[static_cast<std::size_t>(k)] / d;
        }
      };
      if (!is_upper) {
        for (int64_t r = 0; r < size; ++r)
          solve_row(r);
      } else {
        for (int64_t r = size - 1; r >= 0; --r)
          solve_row(r);
      }
    }

    bool sol_finite = true;
    const int64_t total_out = size * nrhs;
    for (int64_t i = 0; i < total_out; ++i) {
      if (!Ops::is_finite(sol[i])) {
        sol_finite = false;
        break;
      }
    }
    const bool finite = inputs_finite && sol_finite;
    const bool zero_piv = all_diag_finite && any_zero_pivot;
    out_finite[b] = static_cast<uint8_t>(finite ? 1 : 0);
    out_status[b] =
        !finite ? PHX_SPARSE_TRIANGULAR_NONFINITE
                : (zero_piv ? PHX_SPARSE_TRIANGULAR_ZERO_PIVOT : PHX_SPARSE_TRIANGULAR_SUCCESS);
    out_minimum_pivot[b] = min_is_nan ? std::numeric_limits<Real>::quiet_NaN() : min_pivot;
  }
  return PHX_COMPUTE_OK;
}

template <class T>
int32_t csr_elim_typed(int64_t batch_count, int64_t size, int64_t factor_nnz, int64_t input_nnz,
                       const int64_t* factor_indptr, const int64_t* factor_indices,
                       const int64_t* factor_rows, const int64_t* diagonal_positions,
                       const int64_t* input_positions, const uint8_t* input_conjugate,
                       const int64_t* column_offsets, const int64_t* column_positions,
                       const T* input_values_all, bool is_cholesky, double diagonal_shift,
                       double pivot_tolerance, double drop_tolerance, int64_t maximum_fill_per_row,
                       bool allow_replacement, double replacement_value, T* out_values_all,
                       int32_t* out_status, typename ScalarOps<T>::Real* out_minimum_pivot,
                       int32_t* out_replaced, int32_t* out_rejected, int32_t* out_dropped) {
  using Ops = ScalarOps<T>;
  using Real = typename Ops::Real;

  const auto sn = static_cast<std::size_t>(size);
  std::vector<int64_t> marker(sn, -1);
  std::vector<std::pair<Real, int64_t>> candidates;
  std::vector<uint8_t> keep_flags;

  const Real pivot_tol_r = static_cast<Real>(pivot_tolerance);
  const Real drop_tol_r = static_cast<Real>(drop_tolerance);
  const Real shift_r = static_cast<Real>(diagonal_shift);
  const Real rep_mag = static_cast<Real>(std::max(replacement_value, pivot_tolerance));
  const Real herm_eps = Real{64} * std::numeric_limits<Real>::epsilon();
  const bool do_prune = (drop_tolerance > 0.0) || (maximum_fill_per_row >= 0);

  for (int64_t b = 0; b < batch_count; ++b) {
    const T* in_vals = input_values_all + b * input_nnz;
    T* values = out_values_all + b * factor_nnz;

    // Scatter input values into factor pattern.
    for (int64_t p = 0; p < factor_nnz; ++p) {
      const int64_t ipos = input_positions[p];
      if (ipos >= 0) {
        T v = in_vals[ipos];
        if constexpr (Ops::kComplex) {
          if (input_conjugate[p] != 0) v = Ops::conj(v);
        }
        values[p] = v;
      } else {
        values[p] = Ops::zero();
      }
    }
    if (diagonal_shift != 0.0) {
      for (int64_t r = 0; r < size; ++r) {
        values[diagonal_positions[r]] += Ops::from_real(shift_r);
      }
    }

    int32_t status = PHX_SPARSE_FACTOR_SUCCESS;
    int32_t replaced = 0;
    int32_t rejected = 0;
    int32_t dropped = 0;
    Real minimum_pivot = std::numeric_limits<Real>::infinity();
    bool seen_nonfinite = false;
    for (int64_t p = 0; p < input_nnz; ++p) {
      if (!Ops::is_finite(in_vals[p])) {
        seen_nonfinite = true;
        break;
      }
    }

    for (int64_t k = 0; k < size; ++k) {
      const int64_t dpos = diagonal_positions[k];

      // Optional row pruning (ILUT / maximum_fill_per_row).
      if (do_prune) {
        const int64_t r_start = factor_indptr[k];
        const int64_t r_stop = factor_indptr[k + 1];
        const int64_t r_len = r_stop - r_start;
        Real row_scale = Real{0};
        bool row_has_nan = false;
        for (int64_t p = r_start; p < r_stop; ++p) {
          if (!Ops::is_finite(values[p])) {
            seen_nonfinite = true;
          }
          const Real mag = Ops::abs(values[p]);
          if (std::isnan(mag)) {
            row_has_nan = true;
          } else if (!row_has_nan && mag > row_scale) {
            row_scale = mag;
          }
        }
        const Real threshold =
            row_has_nan ? std::numeric_limits<Real>::quiet_NaN() : (drop_tol_r * row_scale);
        keep_flags.assign(static_cast<std::size_t>(r_len), 0);
        candidates.clear();
        for (int64_t idx = 0; idx < r_len; ++idx) {
          const int64_t p = r_start + idx;
          if (p == dpos) {
            keep_flags[static_cast<std::size_t>(idx)] = 1;
            continue;
          }
          const Real mag = Ops::abs(values[p]);
          if (mag >= threshold) {
            if (maximum_fill_per_row < 0) {
              keep_flags[static_cast<std::size_t>(idx)] = 1;
            } else if (maximum_fill_per_row > 0) {
              candidates.emplace_back(mag, idx);
            }
          }
        }
        if (maximum_fill_per_row > 0 && !candidates.empty()) {
          const auto keep_n = std::min<std::size_t>(static_cast<std::size_t>(maximum_fill_per_row),
                                                    candidates.size());
          std::stable_sort(candidates.begin(), candidates.end(),
                           [](const auto& a, const auto& b) { return a.first > b.first; });
          for (std::size_t t = 0; t < keep_n; ++t) {
            keep_flags[static_cast<std::size_t>(candidates[t].second)] = 1;
          }
        }
        for (int64_t idx = 0; idx < r_len; ++idx) {
          if (keep_flags[static_cast<std::size_t>(idx)] == 0) {
            values[r_start + idx] = Ops::zero();
            ++dropped;
          }
        }
      }

      // Pivot acceptance, replacement, and status precedence.
      const T pivot = values[dpos];
      const bool finite = Ops::is_finite(pivot);
      bool acceptable = false;
      int32_t failure_status = PHX_SPARSE_FACTOR_ZERO_PIVOT;
      T replacement = Ops::from_real(rep_mag);

      if (is_cholesky) {
        const Real real_p = Ops::real(pivot);
        const Real herm_roundoff = herm_eps * std::max(Real{1}, std::abs(real_p));
        const Real imag_tol = std::max(pivot_tol_r, herm_roundoff);
        acceptable = finite && (real_p > pivot_tol_r) && (std::abs(Ops::imag(pivot)) <= imag_tol);
        failure_status = PHX_SPARSE_FACTOR_NONPOSITIVE_PIVOT;
      } else {
        const Real abs_p = Ops::abs(pivot);
        acceptable = finite && (abs_p > pivot_tol_r);
        failure_status = PHX_SPARSE_FACTOR_ZERO_PIVOT;
        if (abs_p > Real{0} && finite) {
          replacement = (pivot / Ops::from_real(abs_p)) * Ops::from_real(rep_mag);
        }
      }

      const bool bad = !acceptable;
      if (bad) ++rejected;
      if (!finite) {
        status = PHX_SPARSE_FACTOR_NONFINITE;
      } else if (status == PHX_SPARSE_FACTOR_SUCCESS && bad) {
        status = failure_status;
      }
      const bool use_replacement = bad && allow_replacement;
      const T effective_pivot = acceptable ? pivot : (use_replacement ? replacement : Ops::one());
      if (use_replacement) {
        ++replaced;
        if (status == failure_status) status = PHX_SPARSE_FACTOR_SUCCESS;
      }
      const Real eff_abs = Ops::abs(effective_pivot);
      if (eff_abs < minimum_pivot) minimum_pivot = eff_abs;

      T denominator = effective_pivot;
      if (is_cholesky) {
        denominator = Ops::from_real(std::sqrt(Ops::real(effective_pivot)));
      }
      values[dpos] = denominator;

      // Divide strictly lower column entries by denominator.
      const int64_t col_start = column_offsets[k];
      const int64_t col_stop = column_offsets[k + 1];
      if (col_start == col_stop) continue;
      for (int64_t ci = col_start; ci < col_stop; ++ci) {
        values[column_positions[ci]] /= denominator;
      }

      // Mark update row/column entries and scatter rank-1 update onto exact symbolic pattern.
      if (!is_cholesky) {
        const int64_t u_start = dpos + 1;
        const int64_t u_stop = factor_indptr[k + 1];
        if (u_start >= u_stop) continue;
        for (int64_t p = u_start; p < u_stop; ++p) {
          marker[static_cast<std::size_t>(factor_indices[p])] = p;
        }
        for (int64_t ci = col_start; ci < col_stop; ++ci) {
          const int64_t l_pos = column_positions[ci];
          const int64_t row = factor_rows[l_pos];
          const T mult = values[l_pos];
          const int64_t row_stop = factor_indptr[row + 1];
          for (int64_t q = l_pos + 1; q < row_stop; ++q) {
            const int64_t m = marker[static_cast<std::size_t>(factor_indices[q])];
            if (m >= 0) {
              values[q] -= mult * values[m];
            }
          }
        }
        for (int64_t p = u_start; p < u_stop; ++p) {
          marker[static_cast<std::size_t>(factor_indices[p])] = -1;
        }
      } else {
        for (int64_t ci = col_start; ci < col_stop; ++ci) {
          const int64_t l_pos = column_positions[ci];
          marker[static_cast<std::size_t>(factor_rows[l_pos])] = l_pos;
        }
        for (int64_t ci = col_start; ci < col_stop; ++ci) {
          const int64_t l_pos = column_positions[ci];
          const int64_t row = factor_rows[l_pos];
          const T mult = values[l_pos];
          const int64_t row_stop = factor_indptr[row + 1];
          for (int64_t q = l_pos + 1; q < row_stop; ++q) {
            const int64_t m = marker[static_cast<std::size_t>(factor_indices[q])];
            if (m >= 0) {
              values[q] -= mult * Ops::conj(values[m]);
            }
          }
        }
        for (int64_t ci = col_start; ci < col_stop; ++ci) {
          marker[static_cast<std::size_t>(factor_rows[column_positions[ci]])] = -1;
        }
      }
    }

    // Final finiteness check across full factor values (never allow pruning to
    // erase input or intermediate non-finite entries into SUCCESS).
    bool all_finite = !seen_nonfinite && (status != PHX_SPARSE_FACTOR_NONFINITE);
    if (all_finite) {
      for (int64_t p = 0; p < factor_nnz; ++p) {
        if (!Ops::is_finite(values[p])) {
          all_finite = false;
          break;
        }
      }
    }
    if (!all_finite) status = PHX_SPARSE_FACTOR_NONFINITE;

    out_status[b] = status;
    out_minimum_pivot[b] = minimum_pivot;
    out_replaced[b] = replaced;
    out_rejected[b] = rejected;
    out_dropped[b] = dropped;
  }
  return PHX_COMPUTE_OK;
}

}  // namespace

template <class T>
void sparse_csr_trsv_split_batch(int64_t batch_count, int64_t size, int64_t nnz, int64_t nrhs,
                                 const int64_t* indptr, const int64_t* indices,
                                 const T* off_values_all, int64_t off_stride,
                                 const T* safe_diagonal_all, int64_t diag_stride, const T* rhs_all,
                                 int64_t rhs_stride, bool is_upper, T* out_solution_all) {
  if (batch_count <= 0 || size <= 0 || nrhs <= 0 || nnz < 0) return;
  if (size > std::numeric_limits<int64_t>::max() / nrhs) return;
  const int64_t rhs_elems = size * nrhs;
  if ((off_stride != 0 && off_stride != nnz) || (diag_stride != 0 && diag_stride != size) ||
      (rhs_stride != 0 && rhs_stride != rhs_elems)) {
    return;
  }
  if (indptr == nullptr || safe_diagonal_all == nullptr || rhs_all == nullptr ||
      out_solution_all == nullptr) {
    return;
  }
  if (indptr[0] < 0 || indptr[size] > nnz) return;
  for (int64_t r = 0; r < size; ++r) {
    if (indptr[r + 1] < indptr[r]) return;
  }
  if (nnz > 0) {
    if (indices == nullptr || off_values_all == nullptr) return;
    for (int64_t p = 0; p < nnz; ++p) {
      if (indices[p] < 0 || indices[p] >= size) return;
    }
  }
  std::vector<T> acc(nrhs > 1 ? static_cast<std::size_t>(nrhs) : 0);

  for (int64_t b = 0; b < batch_count; ++b) {
    const T* off_values = off_values_all + b * off_stride;
    const T* safe_diag = safe_diagonal_all + b * diag_stride;
    const T* rhs = rhs_all + b * rhs_stride;
    T* sol = out_solution_all + b * rhs_elems;

    if (nrhs == 1) {
      if (!is_upper) {
        for (int64_t r = 0; r < size; ++r) {
          T sum = rhs[r];
          for (int64_t p = indptr[r]; p < indptr[r + 1]; ++p) {
            const int64_t c = indices[p];
            if (c != r) sum -= off_values[p] * sol[c];
          }
          sol[r] = sum / safe_diag[r];
        }
      } else {
        for (int64_t r = size - 1; r >= 0; --r) {
          T sum = rhs[r];
          for (int64_t p = indptr[r]; p < indptr[r + 1]; ++p) {
            const int64_t c = indices[p];
            if (c != r) sum -= off_values[p] * sol[c];
          }
          sol[r] = sum / safe_diag[r];
        }
      }
    } else {
      auto solve_row = [&](int64_t r) noexcept {
        const T* rhs_r = rhs + r * nrhs;
        for (int64_t k = 0; k < nrhs; ++k)
          acc[static_cast<std::size_t>(k)] = rhs_r[k];
        for (int64_t p = indptr[r]; p < indptr[r + 1]; ++p) {
          const int64_t c = indices[p];
          if (c == r) continue;
          const T a = off_values[p];
          const T* sol_c = sol + c * nrhs;
          for (int64_t k = 0; k < nrhs; ++k) {
            acc[static_cast<std::size_t>(k)] -= a * sol_c[k];
          }
        }
        const T d = safe_diag[r];
        T* sol_r = sol + r * nrhs;
        for (int64_t k = 0; k < nrhs; ++k) {
          sol_r[k] = acc[static_cast<std::size_t>(k)] / d;
        }
      };
      if (!is_upper) {
        for (int64_t r = 0; r < size; ++r)
          solve_row(r);
      } else {
        for (int64_t r = size - 1; r >= 0; --r)
          solve_row(r);
      }
    }
  }
}

template void sparse_csr_trsv_split_batch<float>(int64_t, int64_t, int64_t, int64_t, const int64_t*,
                                                 const int64_t*, const float*, int64_t,
                                                 const float*, int64_t, const float*, int64_t, bool,
                                                 float*);
template void sparse_csr_trsv_split_batch<double>(int64_t, int64_t, int64_t, int64_t,
                                                  const int64_t*, const int64_t*, const double*,
                                                  int64_t, const double*, int64_t, const double*,
                                                  int64_t, bool, double*);
template void sparse_csr_trsv_split_batch<std::complex<float>>(int64_t, int64_t, int64_t, int64_t,
                                                               const int64_t*, const int64_t*,
                                                               const std::complex<float>*, int64_t,
                                                               const std::complex<float>*, int64_t,
                                                               const std::complex<float>*, int64_t,
                                                               bool, std::complex<float>*);
template void sparse_csr_trsv_split_batch<std::complex<double>>(
    int64_t, int64_t, int64_t, int64_t, const int64_t*, const int64_t*, const std::complex<double>*,
    int64_t, const std::complex<double>*, int64_t, const std::complex<double>*, int64_t, bool,
    std::complex<double>*);

int32_t sparse_csr_trsv_impl(int32_t dtype_code, int64_t batch_count, int64_t size, int64_t nnz,
                             int64_t nrhs, const int64_t* indptr, const int64_t* indices,
                             const int64_t* diagonal_positions, const void* values, const void* rhs,
                             int32_t is_upper, int32_t unit_diagonal, int32_t conjugate,
                             double pivot_tolerance, void* out_solution, int32_t* out_status,
                             void* out_minimum_pivot, uint8_t* out_finite) {
  if (batch_count < 0 || size < 0 || nnz < 0 || nrhs < 0 || dtype_itemsize(dtype_code) == 0 ||
      !std::isfinite(pivot_tolerance) || pivot_tolerance < 0.0) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (batch_count == 0) return PHX_COMPUTE_OK;
  if (out_status == nullptr || out_minimum_pivot == nullptr || out_finite == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (size > 0) {
    if (indptr == nullptr || (!unit_diagonal && diagonal_positions == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (nnz > 0 && (indices == nullptr || values == nullptr)) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (nrhs > 0 && (rhs == nullptr || out_solution == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (indptr[0] != 0 || indptr[size] > nnz) return PHX_COMPUTE_INVALID_ARGUMENT;
    for (int64_t r = 0; r < size; ++r) {
      if (indptr[r + 1] < indptr[r]) return PHX_COMPUTE_INVALID_ARGUMENT;
      if (!unit_diagonal && (diagonal_positions[r] < -1 || diagonal_positions[r] >= nnz)) {
        return PHX_COMPUTE_INVALID_ARGUMENT;
      }
    }
    for (int64_t p = 0; p < nnz; ++p) {
      if (indices[p] < 0 || indices[p] >= size) return PHX_COMPUTE_INVALID_ARGUMENT;
    }
  }
  switch (dtype_code) {
    case PHX_SPARSE_F32:
      return csr_trsv_typed<float>(
          batch_count, size, nnz, nrhs, indptr, indices, diagonal_positions,
          static_cast<const float*>(values), static_cast<const float*>(rhs), is_upper != 0,
          unit_diagonal != 0, conjugate != 0, pivot_tolerance, static_cast<float*>(out_solution),
          out_status, static_cast<float*>(out_minimum_pivot), out_finite);
    case PHX_SPARSE_F64:
      return csr_trsv_typed<double>(
          batch_count, size, nnz, nrhs, indptr, indices, diagonal_positions,
          static_cast<const double*>(values), static_cast<const double*>(rhs), is_upper != 0,
          unit_diagonal != 0, conjugate != 0, pivot_tolerance, static_cast<double*>(out_solution),
          out_status, static_cast<double*>(out_minimum_pivot), out_finite);
    case PHX_SPARSE_C64:
      return csr_trsv_typed<std::complex<float>>(
          batch_count, size, nnz, nrhs, indptr, indices, diagonal_positions,
          static_cast<const std::complex<float>*>(values),
          static_cast<const std::complex<float>*>(rhs), is_upper != 0, unit_diagonal != 0,
          conjugate != 0, pivot_tolerance, static_cast<std::complex<float>*>(out_solution),
          out_status, static_cast<float*>(out_minimum_pivot), out_finite);
    case PHX_SPARSE_C128:
      return csr_trsv_typed<std::complex<double>>(
          batch_count, size, nnz, nrhs, indptr, indices, diagonal_positions,
          static_cast<const std::complex<double>*>(values),
          static_cast<const std::complex<double>*>(rhs), is_upper != 0, unit_diagonal != 0,
          conjugate != 0, pivot_tolerance, static_cast<std::complex<double>*>(out_solution),
          out_status, static_cast<double*>(out_minimum_pivot), out_finite);
    default:
      return PHX_COMPUTE_INVALID_ARGUMENT;
  }
}

int32_t sparse_csr_elim_impl(
    int32_t dtype_code, int64_t batch_count, int64_t size, int64_t factor_nnz, int64_t input_nnz,
    int64_t strictly_lower_nnz, const int64_t* factor_indptr, const int64_t* factor_indices,
    const int64_t* factor_rows, const int64_t* diagonal_positions, const int64_t* input_positions,
    const uint8_t* input_conjugate, const int64_t* column_offsets, const int64_t* column_positions,
    const void* input_values, int32_t is_cholesky, double diagonal_shift, double pivot_tolerance,
    double drop_tolerance, int64_t maximum_fill_per_row, int32_t allow_replacement,
    double replacement_value, void* out_values, int32_t* out_status, void* out_minimum_pivot,
    int32_t* out_replaced, int32_t* out_rejected, int32_t* out_dropped) {
  if (batch_count < 0 || size < 0 || factor_nnz < 0 || input_nnz < 0 || strictly_lower_nnz < 0 ||
      dtype_itemsize(dtype_code) == 0 || !std::isfinite(diagonal_shift) ||
      !std::isfinite(pivot_tolerance) || !std::isfinite(drop_tolerance) ||
      !std::isfinite(replacement_value)) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (batch_count == 0) return PHX_COMPUTE_OK;
  if (out_status == nullptr || out_minimum_pivot == nullptr || out_replaced == nullptr ||
      out_rejected == nullptr || out_dropped == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (size > 0 &&
      (factor_indptr == nullptr || diagonal_positions == nullptr || column_offsets == nullptr)) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (factor_nnz > 0 &&
      (factor_indices == nullptr || factor_rows == nullptr || input_positions == nullptr ||
       input_conjugate == nullptr || out_values == nullptr)) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (input_nnz > 0 && input_values == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
  if (strictly_lower_nnz > 0 && column_positions == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
  if (size > 0) {
    if (factor_indptr[0] < 0 || factor_indptr[size] > factor_nnz) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (column_offsets[0] < 0 || column_offsets[size] > strictly_lower_nnz) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    for (int64_t r = 0; r < size; ++r) {
      if (factor_indptr[r + 1] < factor_indptr[r] || column_offsets[r + 1] < column_offsets[r]) {
        return PHX_COMPUTE_INVALID_ARGUMENT;
      }
      if (diagonal_positions[r] < 0 || diagonal_positions[r] >= factor_nnz) {
        return PHX_COMPUTE_INVALID_ARGUMENT;
      }
    }
    for (int64_t p = 0; p < factor_nnz; ++p) {
      if (factor_indices[p] < 0 || factor_indices[p] >= size || factor_rows[p] < 0 ||
          factor_rows[p] >= size || input_positions[p] < -1 || input_positions[p] >= input_nnz) {
        return PHX_COMPUTE_INVALID_ARGUMENT;
      }
    }
    for (int64_t ci = 0; ci < strictly_lower_nnz; ++ci) {
      if (column_positions[ci] < 0 || column_positions[ci] >= factor_nnz) {
        return PHX_COMPUTE_INVALID_ARGUMENT;
      }
    }
  }

  switch (dtype_code) {
    case PHX_SPARSE_F32:
      return csr_elim_typed<float>(
          batch_count, size, factor_nnz, input_nnz, factor_indptr, factor_indices, factor_rows,
          diagonal_positions, input_positions, input_conjugate, column_offsets, column_positions,
          static_cast<const float*>(input_values), is_cholesky != 0, diagonal_shift,
          pivot_tolerance, drop_tolerance, maximum_fill_per_row, allow_replacement != 0,
          replacement_value, static_cast<float*>(out_values), out_status,
          static_cast<float*>(out_minimum_pivot), out_replaced, out_rejected, out_dropped);
    case PHX_SPARSE_F64:
      return csr_elim_typed<double>(
          batch_count, size, factor_nnz, input_nnz, factor_indptr, factor_indices, factor_rows,
          diagonal_positions, input_positions, input_conjugate, column_offsets, column_positions,
          static_cast<const double*>(input_values), is_cholesky != 0, diagonal_shift,
          pivot_tolerance, drop_tolerance, maximum_fill_per_row, allow_replacement != 0,
          replacement_value, static_cast<double*>(out_values), out_status,
          static_cast<double*>(out_minimum_pivot), out_replaced, out_rejected, out_dropped);
    case PHX_SPARSE_C64:
      return csr_elim_typed<std::complex<float>>(
          batch_count, size, factor_nnz, input_nnz, factor_indptr, factor_indices, factor_rows,
          diagonal_positions, input_positions, input_conjugate, column_offsets, column_positions,
          static_cast<const std::complex<float>*>(input_values), is_cholesky != 0, diagonal_shift,
          pivot_tolerance, drop_tolerance, maximum_fill_per_row, allow_replacement != 0,
          replacement_value, static_cast<std::complex<float>*>(out_values), out_status,
          static_cast<float*>(out_minimum_pivot), out_replaced, out_rejected, out_dropped);
    case PHX_SPARSE_C128:
      return csr_elim_typed<std::complex<double>>(
          batch_count, size, factor_nnz, input_nnz, factor_indptr, factor_indices, factor_rows,
          diagonal_positions, input_positions, input_conjugate, column_offsets, column_positions,
          static_cast<const std::complex<double>*>(input_values), is_cholesky != 0, diagonal_shift,
          pivot_tolerance, drop_tolerance, maximum_fill_per_row, allow_replacement != 0,
          replacement_value, static_cast<std::complex<double>*>(out_values), out_status,
          static_cast<double*>(out_minimum_pivot), out_replaced, out_rejected, out_dropped);
    default:
      return PHX_COMPUTE_INVALID_ARGUMENT;
  }
}

}  // namespace phx::compute::sparse
