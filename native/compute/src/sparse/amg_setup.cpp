//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// CPU AMG setup kernels: strength graphs (Vanek scalar/block, pairwise
// heavy-edge & Notay double), Vanek 3-pass greedy aggregation, deterministic
// pairwise matching, parallel per-aggregate QR tentative prolongator,
// deterministic Arnoldi spectral radius, and multi-threaded CSR Galerkin RAP.
#include "sparse/sparse_internal.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "base/blas_dispatch.hpp"
#include "base/capi_guard.hpp"
#include "base/flat_hash.hpp"
#include "base/parallel.hpp"

namespace phx::compute::sparse {
namespace {

inline double read_magnitude(int32_t dtype_code, const void* values, int64_t p) noexcept {
  switch (dtype_code) {
    case PHX_SPARSE_F32:
      return std::abs(static_cast<double>(static_cast<const float*>(values)[p]));
    case PHX_SPARSE_F64:
      return std::abs(static_cast<const double*>(values)[p]);
    case PHX_SPARSE_C64: {
      const auto z = static_cast<const std::complex<float>*>(values)[p];
      if (std::isnan(z.real()) || std::isnan(z.imag())) {
        return std::numeric_limits<double>::quiet_NaN();
      }
      return std::hypot(static_cast<double>(z.real()), static_cast<double>(z.imag()));
    }
    case PHX_SPARSE_C128: {
      const auto z = static_cast<const std::complex<double>*>(values)[p];
      if (std::isnan(z.real()) || std::isnan(z.imag())) {
        return std::numeric_limits<double>::quiet_NaN();
      }
      return std::hypot(z.real(), z.imag());
    }
    default:
      return 0.0;
  }
}

inline std::complex<double> read_complex(int32_t dtype_code, const void* values,
                                         int64_t p) noexcept {
  switch (dtype_code) {
    case PHX_SPARSE_F32:
      return {static_cast<double>(static_cast<const float*>(values)[p]), 0.0};
    case PHX_SPARSE_F64:
      return {static_cast<const double*>(values)[p], 0.0};
    case PHX_SPARSE_C64: {
      const auto z = static_cast<const std::complex<float>*>(values)[p];
      return {static_cast<double>(z.real()), static_cast<double>(z.imag())};
    }
    case PHX_SPARSE_C128:
      return static_cast<const std::complex<double>*>(values)[p];
    default:
      return {0.0, 0.0};
  }
}

inline bool validate_csr_rect(int64_t n_rows, int64_t n_cols, const int64_t* indptr,
                              const int64_t* indices, int64_t nnz) noexcept {
  if (n_rows < 0 || n_cols < 0 || nnz < 0 || indptr == nullptr) return false;
  if (nnz > 0 && indices == nullptr) return false;
  if (!addressable(n_rows + 1, 1, sizeof(int64_t)) || !addressable(nnz, 1, sizeof(int64_t))) {
    return false;
  }
  if (indptr[0] != 0 || indptr[n_rows] != nnz) return false;
  for (int64_t r = 0; r < n_rows; ++r) {
    if (indptr[r + 1] < indptr[r]) return false;
  }
  for (int64_t p = 0; p < nnz; ++p) {
    if (indices[p] < 0 || indices[p] >= n_cols) return false;
  }
  return true;
}

inline std::size_t col_idx(int32_t row, int32_t col, int32_t ld) noexcept {
  return static_cast<std::size_t>(row) +
         static_cast<std::size_t>(col) * static_cast<std::size_t>(ld);
}

// Assemble sorted CSR from unsorted (row, col, weight) triples with combine rule
// (`take_max = true` -> max, else sum). Drops exact zeros if `drop_zeros`.
int32_t emit_sorted_csr_triples(int64_t dim, std::vector<int64_t>& rows, std::vector<int64_t>& cols,
                                std::vector<double>& weights, bool take_max, bool drop_zeros,
                                int64_t out_capacity, int64_t* out_indptr, int64_t* out_indices,
                                double* out_weights, int64_t* out_nnz) {
  const auto n = static_cast<std::size_t>(dim);
  std::vector<int64_t> counts(n, 0);
  for (int64_t r : rows)
    ++counts[static_cast<std::size_t>(r)];
  std::vector<int64_t> ptr(n + 1, 0);
  for (std::size_t r = 0; r < n; ++r)
    ptr[r + 1] = ptr[r] + counts[r];
  const std::size_t total = static_cast<std::size_t>(ptr[n]);
  std::vector<std::pair<int64_t, double>> grouped(total);
  std::vector<int64_t> cursor = ptr;
  for (std::size_t k = 0; k < rows.size(); ++k) {
    const auto r = static_cast<std::size_t>(rows[k]);
    grouped[static_cast<std::size_t>(cursor[r]++)] = {cols[k], weights[k]};
  }

  std::vector<int64_t> final_cols;
  std::vector<double> final_vals;
  final_cols.reserve(total);
  final_vals.reserve(total);
  out_indptr[0] = 0;
  for (std::size_t r = 0; r < n; ++r) {
    auto begin = grouped.begin() + static_cast<std::ptrdiff_t>(ptr[r]);
    auto end = grouped.begin() + static_cast<std::ptrdiff_t>(ptr[r + 1]);
    std::sort(begin, end, [](const auto& a, const auto& b) { return a.first < b.first; });
    auto it = begin;
    while (it != end) {
      const int64_t col = it->first;
      double val = it->second;
      ++it;
      while (it != end && it->first == col) {
        val = take_max ? std::max(val, it->second) : (val + it->second);
        ++it;
      }
      if (!drop_zeros || val != 0.0) {
        final_cols.push_back(col);
        final_vals.push_back(val);
      }
    }
    out_indptr[r + 1] = static_cast<int64_t>(final_cols.size());
  }

  const auto nnz = static_cast<int64_t>(final_cols.size());
  *out_nnz = nnz;
  if (out_capacity < nnz) {
    return PHX_COMPUTE_CAPACITY_EXCEEDED;
  }
  if (nnz > 0) {
    if (out_indices == nullptr || out_weights == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    std::copy(final_cols.begin(), final_cols.end(), out_indices);
    std::copy(final_vals.begin(), final_vals.end(), out_weights);
  }
  return PHX_COMPUTE_OK;
}

// Wilkinson-shifted single-shift QR iteration for a small complex upper
// Hessenberg matrix H (m x m, row-major), returning max |lambda_i|.
double hessenberg_spectral_radius(std::vector<std::complex<double>>& h, int64_t m) noexcept {
  using C = std::complex<double>;
  if (m <= 0) return 0.0;
  for (const C& entry : h) {
    if (std::isnan(entry.real()) || std::isnan(entry.imag())) {
      return std::numeric_limits<double>::quiet_NaN();
    }
  }
  if (m == 1) return std::abs(h[0]);

  auto at = [&](int64_t r, int64_t c) noexcept -> C& {
    return h[static_cast<std::size_t>(r * m + c)];
  };

  constexpr double kEps = std::numeric_limits<double>::epsilon();
  int64_t hi = m - 1;
  int iter = 0;
  int total_iter = 0;
  constexpr int kMaxTotalIter = 60 * 64;
  double radius = 0.0;

  while (hi > 0 && total_iter < kMaxTotalIter) {
    // Deflation scan from bottom up.
    int64_t lo = hi;
    while (lo > 0) {
      const double diag_scale = std::abs(at(lo - 1, lo - 1)) + std::abs(at(lo, lo));
      const double scale = (diag_scale > 0.0) ? diag_scale : 1.0;
      if (std::abs(at(lo, lo - 1)) <= kEps * scale) {
        at(lo, lo - 1) = C{0.0, 0.0};
        break;
      }
      --lo;
    }
    if (lo == hi) {
      const double ev = std::abs(at(hi, hi));
      if (std::isnan(ev)) return ev;
      if (ev > radius) radius = ev;
      --hi;
      iter = 0;
      continue;
    }
    if (lo == hi - 1) {
      // Exact 2x2 eigenvalues.
      const C a = at(lo, lo);
      const C b = at(lo, hi);
      const C c = at(hi, lo);
      const C d = at(hi, hi);
      const C tr = a + d;
      const C diff = a - d;
      const C disc = std::sqrt(diff * diff + 4.0 * b * c);
      const C l1 = 0.5 * (tr + disc);
      const C l2 = 0.5 * (tr - disc);
      const double ev1 = std::abs(l1);
      const double ev2 = std::abs(l2);
      if (std::isnan(ev1)) return ev1;
      if (std::isnan(ev2)) return ev2;
      if (ev1 > radius) radius = ev1;
      if (ev2 > radius) radius = ev2;
      hi -= 2;
      iter = 0;
      continue;
    }

    // Wilkinson shift from trailing 2x2 block, with exceptional shift every 10 steps.
    C shift;
    if (iter > 0 && (iter % 10 == 0)) {
      const double s = std::abs(at(hi, hi - 1)) + std::abs(at(hi - 1, hi - 2));
      shift = C{0.75 * s, 0.4375 * s};
    } else {
      const C a = at(hi - 1, hi - 1);
      const C b = at(hi - 1, hi);
      const C c = at(hi, hi - 1);
      const C d = at(hi, hi);
      const C tr = a + d;
      const C diff = a - d;
      const C disc = std::sqrt(diff * diff + 4.0 * b * c);
      const C l1 = 0.5 * (tr + disc);
      const C l2 = 0.5 * (tr - disc);
      shift = (std::abs(l1 - d) <= std::abs(l2 - d)) ? l1 : l2;
    }

    // Single shifted QR step on H[lo..hi, lo..hi] via Givens rotations.
    const int64_t len = hi - lo + 1;
    std::vector<double> cs(static_cast<std::size_t>(len - 1));
    std::vector<C> sn(static_cast<std::size_t>(len - 1));

    for (int64_t i = lo; i <= hi; ++i)
      at(i, i) -= shift;
    for (int64_t k = lo; k < hi; ++k) {
      const C x = at(k, k);
      const C y = at(k + 1, k);
      const double norm = std::hypot(std::abs(x), std::abs(y));
      double c_val = 1.0;
      C s_val{0.0, 0.0};
      if (norm > 0.0) {
        // Choose Givens rotation G = [[c, s], [-conj(s), c]] with real c >= 0 so
        // (G * [x; y])_1 == 0: -conj(s)*x + c*y == 0 -> s = conj(y / norm) * phase(x).
        const double abs_x = std::abs(x);
        if (abs_x == 0.0) {
          c_val = 0.0;
          s_val = std::conj(y) / norm;
        } else {
          const C phase = x / abs_x;
          c_val = abs_x / norm;
          s_val = phase * std::conj(y) / norm;
        }
      }
      cs[static_cast<std::size_t>(k - lo)] = c_val;
      sn[static_cast<std::size_t>(k - lo)] = s_val;
      const C s_conj = std::conj(s_val);
      for (int64_t j = k; j <= hi; ++j) {
        const C t1 = at(k, j);
        const C t2 = at(k + 1, j);
        at(k, j) = c_val * t1 + s_val * t2;
        at(k + 1, j) = -s_conj * t1 + c_val * t2;
      }
      at(k + 1, k) = C{0.0, 0.0};
    }
    // Apply G^H on the right: R * G^H.
    for (int64_t k = lo; k < hi; ++k) {
      const double c_val = cs[static_cast<std::size_t>(k - lo)];
      const C s_val = sn[static_cast<std::size_t>(k - lo)];
      const C s_conj = std::conj(s_val);
      const int64_t row_end = std::min(k + 2, hi);
      for (int64_t i = lo; i <= row_end; ++i) {
        const C t1 = at(i, k);
        const C t2 = at(i, k + 1);
        at(i, k) = t1 * c_val + t2 * s_conj;
        at(i, k + 1) = -t1 * s_val + t2 * c_val;
      }
    }
    for (int64_t i = lo; i <= hi; ++i)
      at(i, i) += shift;
    ++iter;
    ++total_iter;
  }
  if (hi == 0) {
    const double ev = std::abs(at(0, 0));
    if (std::isnan(ev)) return ev;
    if (ev > radius) radius = ev;
  } else {
    for (int64_t i = 0; i <= hi; ++i) {
      const double ev = std::abs(at(i, i));
      if (std::isnan(ev)) return ev;
      if (ev > radius) radius = ev;
    }
  }
  return radius;
}

template <class T>
int32_t arnoldi_radius_typed(int64_t size, const int64_t* indptr, const int64_t* indices,
                             const T* values, int64_t max_steps, double* out_radius) {
  using Ops = ScalarOps<T>;
  using WorkT = std::conditional_t<Ops::kComplex, std::complex<double>, double>;
  using WorkOps = ScalarOps<WorkT>;

  if (size == 0 || max_steps <= 0) return PHX_COMPUTE_DEGENERATE_INPUT;

  const auto sn = static_cast<std::size_t>(size);
  std::vector<WorkT> inv_diag(sn, WorkOps::zero());
  for (int64_t r = 0; r < size; ++r) {
    WorkT d = WorkOps::zero();
    bool has_diag = false;
    for (int64_t p = indptr[r]; p < indptr[r + 1]; ++p) {
      if (indices[p] == r) {
        if constexpr (Ops::kComplex) {
          d += std::complex<double>(static_cast<double>(values[p].real()),
                                    static_cast<double>(values[p].imag()));
        } else {
          d += static_cast<double>(values[p]);
        }
        has_diag = true;
      }
    }
    if (!has_diag || !WorkOps::is_finite(d) || WorkOps::is_zero(d)) {
      return PHX_COMPUTE_DEGENERATE_INPUT;
    }
    inv_diag[static_cast<std::size_t>(r)] = WorkOps::one() / d;
  }

  const int64_t steps = std::min(max_steps, size);
  std::vector<WorkT> basis(static_cast<std::size_t>(steps + 1) * sn, WorkOps::zero());
  std::vector<WorkT> vec(sn, WorkOps::zero());
  std::vector<std::complex<double>> hess(
      static_cast<std::size_t>(steps) * static_cast<std::size_t>(steps),
      std::complex<double>{0.0, 0.0});

  // Deterministic probe start[i] = sin((i+1)*sqrt(2)) + cos((i+1)*sqrt(3)).
  const double s2 = std::sqrt(2.0);
  const double s3 = std::sqrt(3.0);
  double start_norm2 = 0.0;
  for (int64_t i = 0; i < size; ++i) {
    const double idx = static_cast<double>(i + 1);
    const double val = std::sin(idx * s2) + std::cos(idx * s3);
    basis[static_cast<std::size_t>(i)] = WorkOps::from_real(val);
    start_norm2 += val * val;
  }
  const double start_norm = std::sqrt(start_norm2);
  if (!(start_norm > 0.0) || !std::isfinite(start_norm)) return PHX_COMPUTE_DEGENERATE_INPUT;
  for (int64_t i = 0; i < size; ++i) {
    basis[static_cast<std::size_t>(i)] /= start_norm;
  }

  auto norm2_vec = [](const WorkT* ptr, int64_t len) noexcept -> double {
    double sum = 0.0;
    for (int64_t i = 0; i < len; ++i)
      sum += WorkOps::abs2(ptr[i]);
    return std::sqrt(sum);
  };

  const double tol_factor = std::numeric_limits<double>::epsilon() * static_cast<double>(size);
  int64_t actual_size = steps;

  for (int64_t step = 0; step < steps; ++step) {
    const WorkT* q_cur = basis.data() + static_cast<std::size_t>(step) * sn;
    // vec = D^{-1} * (A @ q_cur)
    for (int64_t r = 0; r < size; ++r) {
      WorkT acc = WorkOps::zero();
      for (int64_t p = indptr[r]; p < indptr[r + 1]; ++p) {
        WorkT a;
        if constexpr (Ops::kComplex) {
          a = std::complex<double>(static_cast<double>(values[p].real()),
                                   static_cast<double>(values[p].imag()));
        } else {
          a = static_cast<double>(values[p]);
        }
        acc += a * q_cur[indices[p]];
      }
      vec[static_cast<std::size_t>(r)] = inv_diag[static_cast<std::size_t>(r)] * acc;
    }

    const double scale = norm2_vec(vec.data(), size);
    for (int64_t prev = 0; prev <= step; ++prev) {
      const WorkT* q_prev = basis.data() + static_cast<std::size_t>(prev) * sn;
      WorkT dot = WorkOps::zero();
      for (int64_t i = 0; i < size; ++i) {
        dot += WorkOps::conj(q_prev[i]) * vec[static_cast<std::size_t>(i)];
      }
      if constexpr (Ops::kComplex) {
        hess[static_cast<std::size_t>(prev * steps + step)] = dot;
      } else {
        hess[static_cast<std::size_t>(prev * steps + step)] = std::complex<double>{dot, 0.0};
      }
      for (int64_t i = 0; i < size; ++i) {
        vec[static_cast<std::size_t>(i)] -= dot * q_prev[i];
      }
    }
    const double residual = norm2_vec(vec.data(), size);
    if (step + 1 < steps) {
      hess[static_cast<std::size_t>((step + 1) * steps + step)] =
          std::complex<double>{residual, 0.0};
    }
    if (residual <= tol_factor * scale) {
      actual_size = step + 1;
      break;
    }
    WorkT* q_next = basis.data() + static_cast<std::size_t>(step + 1) * sn;
    for (int64_t i = 0; i < size; ++i) {
      q_next[i] = vec[static_cast<std::size_t>(i)] / residual;
    }
  }

  // Extract leading actual_size x actual_size submatrix.
  std::vector<std::complex<double>> h_sub(static_cast<std::size_t>(actual_size * actual_size));
  for (int64_t r = 0; r < actual_size; ++r) {
    for (int64_t c = 0; c < actual_size; ++c) {
      h_sub[static_cast<std::size_t>(r * actual_size + c)] =
          hess[static_cast<std::size_t>(r * steps + c)];
    }
  }
  const double radius = hessenberg_spectral_radius(h_sub, actual_size);
  if (!std::isfinite(radius) || radius <= 0.0) {
    return PHX_COMPUTE_DEGENERATE_INPUT;
  }
  *out_radius = radius;
  return PHX_COMPUTE_OK;
}

template <class T>
int32_t tentative_prolongator_typed(int64_t n_fine, int64_t n_candidates, int64_t num_aggregates,
                                    const int64_t* aggregate, const T* candidates,
                                    bool has_rank_tolerance, double rank_tolerance,
                                    int32_t parallelism, int64_t* out_indptr, int64_t* out_indices,
                                    T* out_values, int64_t* out_nnz, T* out_coarse_candidates,
                                    int64_t* out_coarse_size, int64_t* out_ranks) {
  using Ops = ScalarOps<T>;
  using Real = typename Ops::Real;
  using QrScalar = std::conditional_t<Ops::kComplex, std::complex<double>, double>;
  using QrOps = ScalarOps<QrScalar>;

  if (n_candidates > std::numeric_limits<int32_t>::max()) {
    return PHX_COMPUTE_INDEX_RANGE_ERROR;
  }
  if (n_fine > 0 && n_candidates > std::numeric_limits<int64_t>::max() / n_fine) {
    return PHX_COMPUTE_INDEX_RANGE_ERROR;
  }
  const int64_t total_candidates = n_fine * n_candidates;
  for (int64_t i = 0; i < total_candidates; ++i) {
    if (!Ops::is_finite(candidates[i])) return PHX_COMPUTE_NONFINITE_INPUT;
  }

  const auto na = static_cast<std::size_t>(num_aggregates);
  std::vector<int64_t> counts(na, 0);
  for (int64_t i = 0; i < n_fine; ++i) {
    const int64_t a = aggregate[i];
    if (a >= 0) {
      if (a >= num_aggregates) return PHX_COMPUTE_INVALID_ARGUMENT;
      ++counts[static_cast<std::size_t>(a)];
    }
  }
  std::vector<int64_t> agg_ptr(na + 1, 0);
  for (std::size_t a = 0; a < na; ++a)
    agg_ptr[a + 1] = agg_ptr[a] + counts[a];
  std::vector<int64_t> members(static_cast<std::size_t>(agg_ptr[na]));
  std::vector<int64_t> cursor = agg_ptr;
  for (int64_t i = 0; i < n_fine; ++i) {
    const int64_t a = aggregate[i];
    if (a >= 0) {
      members[static_cast<std::size_t>(cursor[static_cast<std::size_t>(a)]++)] = i;
    }
  }

  // Per-aggregate outputs stored in pre-indexed slots for deterministic parallel execution.
  struct AggResult {
    int64_t rank = 0;
    std::vector<T> q_active;     // row-major (m x rank)
    std::vector<T> coarse_cand;  // row-major (rank x n_candidates)
  };
  std::vector<AggResult> results(na);

  const double input_eps = static_cast<double>(std::numeric_limits<Real>::epsilon());
  const auto k = static_cast<int32_t>(n_candidates);

  const uint32_t workers = static_cast<uint32_t>(std::max<int32_t>(1, parallelism));
  const int32_t par_status = parallel_for(
      na, ParallelRequest{16, workers},
      [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
        std::vector<QrScalar> a_mat;
        std::vector<int32_t> jpvt;
        std::vector<QrScalar> tau;
        std::vector<QrScalar> work;
        std::vector<double> rwork;
        std::vector<QrScalar> q_colmajor;

        for (std::size_t agg_idx = begin; agg_idx < end; ++agg_idx) {
          const int64_t start = agg_ptr[agg_idx];
          const int64_t stop = agg_ptr[agg_idx + 1];
          if (stop - start > std::numeric_limits<int32_t>::max()) {
            return PHX_COMPUTE_INDEX_RANGE_ERROR;
          }
          const auto m = static_cast<int32_t>(stop - start);
          auto& res = results[agg_idx];
          if (m == 0 || k == 0) {
            res.rank = 0;
            continue;
          }

          a_mat.resize(static_cast<std::size_t>(m) * static_cast<std::size_t>(k));
          for (int32_t c = 0; c < k; ++c) {
            for (int32_t r = 0; r < m; ++r) {
              const int64_t node = members[static_cast<std::size_t>(start + r)];
              const T val = candidates[node * n_candidates + c];
              if constexpr (Ops::kComplex) {
                a_mat[col_idx(r, c, m)] = std::complex<double>(static_cast<double>(val.real()),
                                                               static_cast<double>(val.imag()));
              } else {
                a_mat[col_idx(r, c, m)] = static_cast<double>(val);
              }
            }
          }

          const int32_t min_mk = std::min(m, k);
          jpvt.assign(static_cast<std::size_t>(k), 0);
          tau.assign(static_cast<std::size_t>(min_mk), QrOps::zero());
          int32_t info = 0;

          // Workspace query + geqp3 execution.
          if constexpr (Ops::kComplex) {
            rwork.assign(static_cast<std::size_t>(2 * k), 0.0);
            QrScalar wq{0.0, 0.0};
            phx::compute::blas::geqp3(m, k, a_mat.data(), m, jpvt.data(), tau.data(), &wq, -1,
                                      rwork.data(), info);
            if (info != 0 || !std::isfinite(wq.real()) || wq.real() < 0.0 ||
                wq.real() > static_cast<double>(std::numeric_limits<int32_t>::max())) {
              return PHX_COMPUTE_INTERNAL_ERROR;
            }
            const int32_t lwork = std::max<int32_t>(k + 1, static_cast<int32_t>(wq.real()));
            work.assign(static_cast<std::size_t>(lwork), QrOps::zero());
            phx::compute::blas::geqp3(m, k, a_mat.data(), m, jpvt.data(), tau.data(), work.data(),
                                      lwork, rwork.data(), info);
          } else {
            double wq = 0.0;
            phx::compute::blas::geqp3(m, k, a_mat.data(), m, jpvt.data(), tau.data(), &wq, -1,
                                      info);
            if (info != 0 || !std::isfinite(wq) || wq < 0.0 ||
                wq > static_cast<double>(std::numeric_limits<int32_t>::max())) {
              return PHX_COMPUTE_INTERNAL_ERROR;
            }
            const int32_t lwork = std::max<int32_t>(3 * k + 1, static_cast<int32_t>(wq));
            work.assign(static_cast<std::size_t>(lwork), 0.0);
            phx::compute::blas::geqp3(m, k, a_mat.data(), m, jpvt.data(), tau.data(), work.data(),
                                      lwork, info);
          }
          if (info != 0) return PHX_COMPUTE_INTERNAL_ERROR;

          // Determine numerical rank from |diag(R)|, stopping at the first drop <= cutoff.
          const double d0 = QrOps::abs(a_mat[col_idx(0, 0, m)]);
          const double rel = has_rank_tolerance ? rank_tolerance
                                                : (input_eps * static_cast<double>(std::max(m, k)));
          const double cutoff = rel * d0;
          int32_t rank = 0;
          if (std::isfinite(d0) && d0 > 0.0) {
            for (int32_t j = 0; j < min_mk; ++j) {
              if (!(QrOps::abs(a_mat[col_idx(j, j, m)]) > cutoff)) break;
              ++rank;
            }
          }
          res.rank = rank;
          if (rank == 0) continue;

          // Form Q_active = H_0 * ... * H_{rank-1} * [I_rank; 0] (m x rank, column-major).
          q_colmajor.assign(static_cast<std::size_t>(m) * static_cast<std::size_t>(rank),
                            QrOps::zero());
          for (int32_t j = 0; j < rank; ++j) {
            q_colmajor[col_idx(j, j, m)] = QrOps::one();
          }
          for (int32_t t = rank - 1; t >= 0; --t) {
            const QrScalar tau_t = tau[static_cast<std::size_t>(t)];
            if (QrOps::is_zero(tau_t)) continue;
            for (int32_t j = t; j < rank; ++j) {
              QrScalar dot = q_colmajor[col_idx(t, j, m)];
              for (int32_t i = t + 1; i < m; ++i) {
                dot += QrOps::conj(a_mat[col_idx(i, t, m)]) * q_colmajor[col_idx(i, j, m)];
              }
              const QrScalar factor = tau_t * dot;
              q_colmajor[col_idx(t, j, m)] -= factor;
              for (int32_t i = t + 1; i < m; ++i) {
                q_colmajor[col_idx(i, j, m)] -= a_mat[col_idx(i, t, m)] * factor;
              }
            }
          }

          // Store Q_active in row-major (m x rank) cast to T, and compute Q_active^H @ local.
          res.q_active.resize(static_cast<std::size_t>(m) * static_cast<std::size_t>(rank));
          for (int32_t r = 0; r < m; ++r) {
            for (int32_t c = 0; c < rank; ++c) {
              const QrScalar qv = q_colmajor[col_idx(r, c, m)];
              if constexpr (Ops::kComplex) {
                res.q_active[static_cast<std::size_t>(r * rank + c)] =
                    T{static_cast<Real>(qv.real()), static_cast<Real>(qv.imag())};
              } else {
                res.q_active[static_cast<std::size_t>(r * rank + c)] = static_cast<T>(qv);
              }
            }
          }
          res.coarse_cand.assign(static_cast<std::size_t>(rank) * static_cast<std::size_t>(k),
                                 Ops::zero());
          for (int32_t r = 0; r < m; ++r) {
            const int64_t node = members[static_cast<std::size_t>(start + r)];
            const T* cand_row = candidates + node * n_candidates;
            for (int32_t rc = 0; rc < rank; ++rc) {
              const T q_conj = Ops::conj(res.q_active[static_cast<std::size_t>(r * rank + rc)]);
              T* dst = res.coarse_cand.data() + static_cast<std::size_t>(rc * k);
              for (int32_t c = 0; c < k; ++c) {
                dst[c] += q_conj * cand_row[c];
              }
            }
          }
        }
        return PHX_COMPUTE_OK;
      });
  if (par_status != PHX_COMPUTE_OK) return par_status;

  std::vector<int64_t> agg_offsets(na + 1, 0);
  for (std::size_t a = 0; a < na; ++a) {
    out_ranks[a] = results[a].rank;
    agg_offsets[a + 1] = agg_offsets[a] + results[a].rank;
  }
  const int64_t coarse_size = agg_offsets[na];
  *out_coarse_size = coarse_size;
  if (coarse_size <= 0) return PHX_COMPUTE_DEGENERATE_INPUT;

  // Map each fine node to its local position inside its aggregate.
  std::vector<int64_t> local_pos(static_cast<std::size_t>(n_fine), -1);
  for (std::size_t a = 0; a < na; ++a) {
    const int64_t start = agg_ptr[a];
    const int64_t stop = agg_ptr[a + 1];
    for (int64_t p = start; p < stop; ++p) {
      local_pos[static_cast<std::size_t>(members[static_cast<std::size_t>(p)])] = p - start;
    }
  }

  // Emit sorted CSR directly in ascending fine-node order (O(nnz), zero sorting!).
  out_indptr[0] = 0;
  int64_t pos = 0;
  for (int64_t i = 0; i < n_fine; ++i) {
    const int64_t a = aggregate[i];
    if (a >= 0) {
      const auto sa = static_cast<std::size_t>(a);
      const int64_t rank = results[sa].rank;
      if (rank > 0) {
        const int64_t col_base = agg_offsets[sa];
        const int64_t loc = local_pos[static_cast<std::size_t>(i)];
        const T* q_row = results[sa].q_active.data() + static_cast<std::size_t>(loc * rank);
        for (int64_t r = 0; r < rank; ++r) {
          out_indices[pos] = col_base + r;
          out_values[pos] = q_row[r];
          ++pos;
        }
      }
    }
    out_indptr[i + 1] = pos;
  }
  *out_nnz = pos;

  // Assemble coarse candidates.
  for (std::size_t a = 0; a < na; ++a) {
    const int64_t rank = results[a].rank;
    if (rank > 0) {
      const T* src = results[a].coarse_cand.data();
      T* dst = out_coarse_candidates + agg_offsets[a] * n_candidates;
      std::copy(src, src + static_cast<std::size_t>(rank * n_candidates), dst);
    }
  }
  return PHX_COMPUTE_OK;
}

// Multi-threaded Gustavson CSR SpGEMM: C = A @ B (m x k times k x n -> m x n).
template <class T>
int32_t csr_spgemm_typed(int64_t m, int64_t n, const int64_t* a_indptr, const int64_t* a_indices,
                         const T* a_values, const int64_t* b_indptr, const int64_t* b_indices,
                         const T* b_values, bool drop_zeros, int32_t parallelism,
                         std::vector<int64_t>& c_indptr, std::vector<int64_t>& c_indices,
                         std::vector<T>& c_values) {
  using Ops = ScalarOps<T>;
  c_indptr.assign(static_cast<std::size_t>(m + 1), 0);
  c_indices.clear();
  c_values.clear();
  if (m == 0 || n == 0) return PHX_COMPUTE_OK;

  const uint32_t workers = static_cast<uint32_t>(std::max<int32_t>(1, parallelism));
  // Phase 1: Symbolic row counts (per-worker timestamp markers; exact when !drop_zeros,
  // upper bound when drop_zeros).
  std::vector<int64_t> row_counts(static_cast<std::size_t>(m), 0);
  std::vector<std::vector<int64_t>> worker_marks(
      workers, std::vector<int64_t>(static_cast<std::size_t>(n), -1));

  const int32_t sym_status =
      parallel_for(static_cast<std::size_t>(m), ParallelRequest{64, workers},
                   [&](std::size_t begin, std::size_t end, ChunkContext& ctx) {
                     auto& mark = worker_marks[ctx.worker_index % workers];
                     for (std::size_t r = begin; r < end; ++r) {
                       const auto row_tag = static_cast<int64_t>(r);
                       int64_t cnt = 0;
                       for (int64_t pa = a_indptr[r]; pa < a_indptr[r + 1]; ++pa) {
                         const int64_t mid = a_indices[pa];
                         for (int64_t pb = b_indptr[mid]; pb < b_indptr[mid + 1]; ++pb) {
                           const int64_t col = b_indices[pb];
                           if (mark[static_cast<std::size_t>(col)] != row_tag) {
                             mark[static_cast<std::size_t>(col)] = row_tag;
                             ++cnt;
                           }
                         }
                       }
                       row_counts[r] = cnt;
                     }
                   });
  if (sym_status != PHX_COMPUTE_OK) return sym_status;

  std::vector<int64_t> upper_ptr(static_cast<std::size_t>(m + 1), 0);
  for (int64_t r = 0; r < m; ++r) {
    upper_ptr[static_cast<std::size_t>(r + 1)] =
        upper_ptr[static_cast<std::size_t>(r)] + row_counts[static_cast<std::size_t>(r)];
  }
  const int64_t total_upper = upper_ptr[static_cast<std::size_t>(m)];
  if (!addressable(total_upper, 1, sizeof(T))) return PHX_COMPUTE_INDEX_RANGE_ERROR;

  // Phase 2: Parallel numeric accumulation into disjoint row slices of upper_ptr.
  std::vector<int64_t> raw_indices(static_cast<std::size_t>(total_upper));
  std::vector<T> raw_values(static_cast<std::size_t>(total_upper));
  std::vector<int64_t> actual_counts(static_cast<std::size_t>(m), 0);
  for (auto& mk : worker_marks)
    std::fill(mk.begin(), mk.end(), -1);
  std::vector<std::vector<T>> worker_acc(workers,
                                         std::vector<T>(static_cast<std::size_t>(n), Ops::zero()));

  const int32_t num_status =
      parallel_for(static_cast<std::size_t>(m), ParallelRequest{64, workers},
                   [&](std::size_t begin, std::size_t end, ChunkContext& ctx) {
                     auto& mark = worker_marks[ctx.worker_index % workers];
                     auto& acc = worker_acc[ctx.worker_index % workers];
                     std::vector<int64_t> cols_buf;
                     for (std::size_t r = begin; r < end; ++r) {
                       const auto row_tag = static_cast<int64_t>(r);
                       cols_buf.clear();
                       for (int64_t pa = a_indptr[r]; pa < a_indptr[r + 1]; ++pa) {
                         const T av = a_values[pa];
                         const int64_t mid = a_indices[pa];
                         for (int64_t pb = b_indptr[mid]; pb < b_indptr[mid + 1]; ++pb) {
                           const int64_t col = b_indices[pb];
                           const auto sc = static_cast<std::size_t>(col);
                           if (mark[sc] != row_tag) {
                             mark[sc] = row_tag;
                             acc[sc] = av * b_values[pb];
                             cols_buf.push_back(col);
                           } else {
                             acc[sc] += av * b_values[pb];
                           }
                         }
                       }
                       std::sort(cols_buf.begin(), cols_buf.end());
                       int64_t write = upper_ptr[r];
                       int64_t kept = 0;
                       for (int64_t col : cols_buf) {
                         const T val = acc[static_cast<std::size_t>(col)];
                         if (!drop_zeros || !Ops::is_zero(val)) {
                           raw_indices[static_cast<std::size_t>(write)] = col;
                           raw_values[static_cast<std::size_t>(write)] = val;
                           ++write;
                           ++kept;
                         }
                       }
                       actual_counts[r] = kept;
                     }
                   });
  if (num_status != PHX_COMPUTE_OK) return num_status;

  if (!drop_zeros) {
    c_indptr = std::move(upper_ptr);
    c_indices = std::move(raw_indices);
    c_values = std::move(raw_values);
  } else {
    c_indptr[0] = 0;
    for (int64_t r = 0; r < m; ++r) {
      c_indptr[static_cast<std::size_t>(r + 1)] =
          c_indptr[static_cast<std::size_t>(r)] + actual_counts[static_cast<std::size_t>(r)];
    }
    const auto final_nnz = static_cast<std::size_t>(c_indptr[static_cast<std::size_t>(m)]);
    c_indices.resize(final_nnz);
    c_values.resize(final_nnz);
    for (int64_t r = 0; r < m; ++r) {
      const auto cnt = static_cast<std::size_t>(actual_counts[static_cast<std::size_t>(r)]);
      if (cnt == 0) continue;
      const auto src = static_cast<std::size_t>(upper_ptr[static_cast<std::size_t>(r)]);
      const auto dst = static_cast<std::size_t>(c_indptr[static_cast<std::size_t>(r)]);
      std::copy(raw_indices.begin() + static_cast<std::ptrdiff_t>(src),
                raw_indices.begin() + static_cast<std::ptrdiff_t>(src + cnt),
                c_indices.begin() + static_cast<std::ptrdiff_t>(dst));
      std::copy(raw_values.begin() + static_cast<std::ptrdiff_t>(src),
                raw_values.begin() + static_cast<std::ptrdiff_t>(src + cnt),
                c_values.begin() + static_cast<std::ptrdiff_t>(dst));
    }
  }
  return PHX_COMPUTE_OK;
}

template <class T>
int32_t galerkin_rap_typed(int64_t r_rows, int64_t a_rows, int64_t p_cols, const int64_t* r_indptr,
                           const int64_t* r_indices, const T* r_values, const int64_t* a_indptr,
                           const int64_t* a_indices, const T* a_values, const int64_t* p_indptr,
                           const int64_t* p_indices, const T* p_values, bool drop_zeros,
                           int32_t parallelism, int64_t out_capacity, int64_t* out_indptr,
                           int64_t* out_indices, T* out_values, int64_t* out_nnz) {
  const bool ap_drop = (r_indptr == nullptr) && drop_zeros;
  std::vector<int64_t> ap_indptr;
  std::vector<int64_t> ap_indices;
  std::vector<T> ap_values;
  int32_t status =
      csr_spgemm_typed<T>(a_rows, p_cols, a_indptr, a_indices, a_values, p_indptr, p_indices,
                          p_values, ap_drop, parallelism, ap_indptr, ap_indices, ap_values);
  if (status != PHX_COMPUTE_OK) return status;

  std::vector<int64_t> final_indptr;
  std::vector<int64_t> final_indices;
  std::vector<T> final_values;
  if (r_indptr == nullptr) {
    final_indptr = std::move(ap_indptr);
    final_indices = std::move(ap_indices);
    final_values = std::move(ap_values);
  } else {
    status = csr_spgemm_typed<T>(r_rows, p_cols, r_indptr, r_indices, r_values, ap_indptr.data(),
                                 ap_indices.data(), ap_values.data(), drop_zeros, parallelism,
                                 final_indptr, final_indices, final_values);
    if (status != PHX_COMPUTE_OK) return status;
  }

  std::copy(final_indptr.begin(), final_indptr.end(), out_indptr);
  const auto nnz = static_cast<int64_t>(final_indices.size());
  *out_nnz = nnz;
  if (out_capacity < nnz) {
    return PHX_COMPUTE_CAPACITY_EXCEEDED;
  }
  if (nnz > 0) {
    if (out_indices == nullptr || out_values == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    std::copy(final_indices.begin(), final_indices.end(), out_indices);
    std::copy(final_values.begin(), final_values.end(), out_values);
  }
  return PHX_COMPUTE_OK;
}

}  // namespace

int32_t amg_strength_graph_impl(int32_t dtype_code, int32_t mode, int64_t size,
                                const int64_t* indptr, const int64_t* indices, const void* values,
                                int64_t nnz, int64_t num_blocks, const int64_t* block_offsets,
                                double threshold, int64_t out_capacity, int64_t* out_indptr,
                                int64_t* out_indices, double* out_weights, int64_t* out_nnz,
                                int64_t* out_in_degree) {
  if (!validate_csr_rect(size, size, indptr, indices, nnz) || dtype_itemsize(dtype_code) == 0 ||
      out_indptr == nullptr || out_nnz == nullptr || !std::isfinite(threshold) || threshold < 0.0) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (nnz > 0 && values == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;

  if (mode == PHX_AMG_STRENGTH_VANEK_SCALAR) {
    const auto sn = static_cast<std::size_t>(size);
    std::vector<double> diag(sn, 0.0);
    const bool is_complex = dtype_is_complex(dtype_code);
    for (int64_t r = 0; r < size; ++r) {
      if (is_complex) {
        std::complex<double> d_sum{0.0, 0.0};
        for (int64_t p = indptr[r]; p < indptr[r + 1]; ++p) {
          if (indices[p] == r) {
            d_sum += read_complex(dtype_code, values, p);
          }
        }
        diag[static_cast<std::size_t>(r)] = (std::isnan(d_sum.real()) || std::isnan(d_sum.imag()))
                                                ? std::numeric_limits<double>::quiet_NaN()
                                                : std::hypot(d_sum.real(), d_sum.imag());
      } else {
        double d_sum = 0.0;
        for (int64_t p = indptr[r]; p < indptr[r + 1]; ++p) {
          if (indices[p] == r) {
            d_sum += read_complex(dtype_code, values, p).real();
          }
        }
        diag[static_cast<std::size_t>(r)] = std::abs(d_sum);
      }
    }
    std::vector<int64_t> rows;
    std::vector<int64_t> cols;
    std::vector<double> wts;
    rows.reserve(static_cast<std::size_t>(2 * nnz));
    cols.reserve(static_cast<std::size_t>(2 * nnz));
    wts.reserve(static_cast<std::size_t>(2 * nnz));
    for (int64_t r = 0; r < size; ++r) {
      const double dr = diag[static_cast<std::size_t>(r)];
      for (int64_t p = indptr[r]; p < indptr[r + 1]; ++p) {
        const int64_t c = indices[p];
        if (c == r) continue;
        const double mag = read_magnitude(dtype_code, values, p);
        const double scale = std::sqrt(dr * diag[static_cast<std::size_t>(c)]);
        if (mag > 0.0 && mag >= threshold * scale) {
          const double w = (scale == 0.0) ? std::numeric_limits<double>::infinity() : (mag / scale);
          rows.push_back(r);
          cols.push_back(c);
          wts.push_back(w);
          rows.push_back(c);
          cols.push_back(r);
          wts.push_back(w);
        }
      }
    }
    return emit_sorted_csr_triples(size, rows, cols, wts, true, false, out_capacity, out_indptr,
                                   out_indices, out_weights, out_nnz);
  }

  if (mode == PHX_AMG_STRENGTH_VANEK_BLOCK) {
    if (num_blocks < 0 || block_offsets == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (!addressable(num_blocks + 1, 1, sizeof(int64_t))) return PHX_COMPUTE_INDEX_RANGE_ERROR;
    if (block_offsets[0] != 0 || block_offsets[num_blocks] != size) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    for (int64_t b = 0; b < num_blocks; ++b) {
      if (block_offsets[b + 1] < block_offsets[b]) return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_blocks > 0 && num_blocks > std::numeric_limits<int64_t>::max() / num_blocks) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    const auto sn = static_cast<std::size_t>(size);
    const auto nb = static_cast<std::size_t>(num_blocks);
    std::vector<int64_t> dof_to_block(sn);
    for (int64_t b = 0; b < num_blocks; ++b) {
      for (int64_t i = block_offsets[b]; i < block_offsets[b + 1]; ++i) {
        dof_to_block[static_cast<std::size_t>(i)] = b;
      }
    }
    double peak = 0.0;
    for (int64_t p = 0; p < nnz; ++p) {
      const double m = read_magnitude(dtype_code, values, p);
      if (std::isnan(m)) {
        peak = m;
        break;
      }
      if (m > peak) peak = m;
    }
    const double inv_peak = (peak > 0.0 && std::isfinite(peak)) ? (1.0 / peak) : 1.0;

    FlatHashMap<int64_t, double> sq_blocks;
    std::vector<double> diag_sq(nb, 0.0);
    for (int64_t r = 0; r < size; ++r) {
      const int64_t br = dof_to_block[static_cast<std::size_t>(r)];
      for (int64_t p = indptr[r]; p < indptr[r + 1]; ++p) {
        const int64_t bc = dof_to_block[static_cast<std::size_t>(indices[p])];
        const double m = read_magnitude(dtype_code, values, p) * inv_peak;
        const double m2 = m * m;
        if (br == bc) {
          diag_sq[static_cast<std::size_t>(br)] += m2;
        } else {
          sq_blocks[br * num_blocks + bc] += m2;
        }
      }
    }
    std::vector<double> diag_frob(nb);
    for (std::size_t b = 0; b < nb; ++b)
      diag_frob[b] = std::sqrt(std::max(diag_sq[b], 0.0));

    std::vector<int64_t> rows;
    std::vector<int64_t> cols;
    std::vector<double> wts;
    rows.reserve(sq_blocks.size() * 2);
    cols.reserve(sq_blocks.size() * 2);
    wts.reserve(sq_blocks.size() * 2);
    for (const auto& [key, sq_val] : sq_blocks) {
      const int64_t br = key / num_blocks;
      const int64_t bc = key % num_blocks;
      const double norm = std::sqrt(std::max(sq_val, 0.0));
      const double scale = std::sqrt(diag_frob[static_cast<std::size_t>(br)] *
                                     diag_frob[static_cast<std::size_t>(bc)]);
      if (norm > 0.0 && norm >= threshold * scale) {
        const double w = (scale == 0.0) ? std::numeric_limits<double>::infinity() : (norm / scale);
        rows.push_back(br);
        cols.push_back(bc);
        wts.push_back(w);
        rows.push_back(bc);
        cols.push_back(br);
        wts.push_back(w);
      }
    }
    return emit_sorted_csr_triples(num_blocks, rows, cols, wts, true, false, out_capacity,
                                   out_indptr, out_indices, out_weights, out_nnz);
  }

  if (mode == PHX_AMG_STRENGTH_PAIRWISE_HEAVY_EDGE ||
      mode == PHX_AMG_STRENGTH_PAIRWISE_NOTAY_DOUBLE) {
    if (size > 0 && size > std::numeric_limits<int64_t>::max() / size) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    const auto sn = static_cast<std::size_t>(size);
    // Build symmetrized weights |A_off| + |A_off|^T and row_max of raw |A_off|.
    FlatHashMap<int64_t, double> sym_map;
    std::vector<double> raw_row_max(sn, 0.0);
    for (int64_t r = 0; r < size; ++r) {
      for (int64_t p = indptr[r]; p < indptr[r + 1]; ++p) {
        const int64_t c = indices[p];
        if (c == r) continue;
        const double m = read_magnitude(dtype_code, values, p);
        if (!(m > 0.0)) continue;
        if (m > raw_row_max[static_cast<std::size_t>(r)]) {
          raw_row_max[static_cast<std::size_t>(r)] = m;
        }
        sym_map[r * size + c] += m;
        sym_map[c * size + r] += m;
      }
    }

    std::vector<int64_t> rows;
    std::vector<int64_t> cols;
    std::vector<double> wts;

    if (mode == PHX_AMG_STRENGTH_PAIRWISE_HEAVY_EDGE) {
      std::vector<double> sym_row_max(sn, 0.0);
      for (const auto& [key, val] : sym_map) {
        const auto r = static_cast<std::size_t>(key / size);
        if (val > sym_row_max[r]) sym_row_max[r] = val;
      }
      rows.reserve(sym_map.size());
      cols.reserve(sym_map.size());
      wts.reserve(sym_map.size());
      for (const auto& [key, val] : sym_map) {
        const int64_t r = key / size;
        const int64_t c = key % size;
        const double scale = std::sqrt(sym_row_max[static_cast<std::size_t>(r)]) *
                             std::sqrt(sym_row_max[static_cast<std::size_t>(c)]);
        if (val > 0.0 && val >= threshold * scale) {
          rows.push_back(r);
          cols.push_back(c);
          wts.push_back(val);
        }
      }
      return emit_sorted_csr_triples(size, rows, cols, wts, false, true, out_capacity, out_indptr,
                                     out_indices, out_weights, out_nnz);
    }

    // PHX_AMG_STRENGTH_PAIRWISE_NOTAY_DOUBLE
    if (size > 0 && out_in_degree == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    std::fill(out_in_degree, out_in_degree + size, int64_t{0});
    FlatHashSet<int64_t> mask;
    for (int64_t r = 0; r < size; ++r) {
      const double thresh = threshold * raw_row_max[static_cast<std::size_t>(r)];
      for (int64_t p = indptr[r]; p < indptr[r + 1]; ++p) {
        const int64_t c = indices[p];
        if (c == r) continue;
        const double m = read_magnitude(dtype_code, values, p);
        if (m > 0.0 && m >= thresh) {
          ++out_in_degree[c];
          mask.insert(r * size + c);
          mask.insert(c * size + r);
        }
      }
    }
    rows.reserve(mask.size());
    cols.reserve(mask.size());
    wts.reserve(mask.size());
    for (int64_t key : mask) {
      const auto it = sym_map.find(key);
      if (it != sym_map.end() && it->second > 0.0) {
        rows.push_back(key / size);
        cols.push_back(key % size);
        wts.push_back(it->second);
      }
    }
    return emit_sorted_csr_triples(size, rows, cols, wts, false, true, out_capacity, out_indptr,
                                   out_indices, out_weights, out_nnz);
  }

  return PHX_COMPUTE_INVALID_ARGUMENT;
}

int32_t amg_vanek_aggregates_impl(int64_t size, const int64_t* indptr, const int64_t* indices,
                                  const double* weights, int64_t nnz, int64_t* out_aggregate,
                                  int64_t* out_num_aggregates) {
  if (!validate_csr_rect(size, size, indptr, indices, nnz) || out_num_aggregates == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (size > 0 && out_aggregate == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
  if (nnz > 0 && weights == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;

  std::fill(out_aggregate, out_aggregate + size, int64_t{-1});
  int64_t count = 0;

  // Pass 1: maximal independent aggregates.
  for (int64_t node = 0; node < size; ++node) {
    if (out_aggregate[node] >= 0 || indptr[node] == indptr[node + 1]) continue;
    bool free_neighborhood = true;
    for (int64_t p = indptr[node]; p < indptr[node + 1]; ++p) {
      if (out_aggregate[indices[p]] >= 0) {
        free_neighborhood = false;
        break;
      }
    }
    if (!free_neighborhood) continue;
    out_aggregate[node] = count;
    for (int64_t p = indptr[node]; p < indptr[node + 1]; ++p) {
      out_aggregate[indices[p]] = count;
    }
    ++count;
  }

  // Pass 2: attach unassigned nodes to strongest first-pass aggregate (strict > tie-break).
  std::vector<int64_t> roots(out_aggregate, out_aggregate + size);
  for (int64_t node = 0; node < size; ++node) {
    if (out_aggregate[node] >= 0) continue;
    int64_t best_label = -1;
    double best_weight = -1.0;
    for (int64_t p = indptr[node]; p < indptr[node + 1]; ++p) {
      const int64_t label = roots[static_cast<std::size_t>(indices[p])];
      if (label >= 0 && weights[p] > best_weight) {
        best_label = label;
        best_weight = weights[p];
      }
    }
    out_aggregate[node] = best_label;
  }

  // Pass 3: form new aggregates from remaining connected nodes.
  for (int64_t node = 0; node < size; ++node) {
    if (out_aggregate[node] >= 0 || indptr[node] == indptr[node + 1]) continue;
    out_aggregate[node] = count;
    for (int64_t p = indptr[node]; p < indptr[node + 1]; ++p) {
      const int64_t nb = indices[p];
      if (out_aggregate[nb] < 0) out_aggregate[nb] = count;
    }
    ++count;
  }

  *out_num_aggregates = count;
  return PHX_COMPUTE_OK;
}

int32_t amg_pairwise_match_impl(int64_t size, const int64_t* indptr, const int64_t* indices,
                                const double* weights, int64_t nnz, int32_t drop_isolated,
                                const int64_t* node_priority, int64_t* out_aggregate,
                                int64_t* out_num_coarse) {
  if (!validate_csr_rect(size, size, indptr, indices, nnz) || out_num_coarse == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (size > 0 && out_aggregate == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
  if (nnz > 0 && weights == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;

  if (size == 0) {
    *out_num_coarse = 0;
    return PHX_COMPUTE_OK;
  }

  const auto sn = static_cast<std::size_t>(size);
  // Filter off-diagonal nonzero entries (matching setdiag(0); eliminate_zeros(); sort_indices()).
  std::vector<int64_t> deg(sn, 0);
  std::vector<int64_t> clean_ptr(sn + 1, 0);
  std::vector<std::pair<int64_t, double>> clean_edges;
  clean_edges.reserve(static_cast<std::size_t>(nnz));
  for (int64_t r = 0; r < size; ++r) {
    const std::size_t row_start = clean_edges.size();
    for (int64_t p = indptr[r]; p < indptr[r + 1]; ++p) {
      const int64_t c = indices[p];
      const double w = weights[p];
      if (c != r && w != 0.0) {
        clean_edges.emplace_back(c, w);
      }
    }
    std::sort(clean_edges.begin() + static_cast<std::ptrdiff_t>(row_start), clean_edges.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    deg[static_cast<std::size_t>(r)] = static_cast<int64_t>(clean_edges.size() - row_start);
    clean_ptr[static_cast<std::size_t>(r + 1)] = static_cast<int64_t>(clean_edges.size());
  }

  std::vector<int64_t> order;
  order.reserve(sn);
  for (int64_t node = 0; node < size; ++node) {
    if (!drop_isolated || deg[static_cast<std::size_t>(node)] > 0) {
      order.push_back(node);
    }
  }
  if (node_priority != nullptr) {
    std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
      if (node_priority[a] != node_priority[b]) return node_priority[a] < node_priority[b];
      const int64_t da = deg[static_cast<std::size_t>(a)];
      const int64_t db = deg[static_cast<std::size_t>(b)];
      if (da != db) return da < db;
      return a < b;
    });
  } else {
    std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
      const int64_t da = deg[static_cast<std::size_t>(a)];
      const int64_t db = deg[static_cast<std::size_t>(b)];
      if (da != db) return da < db;
      return a < b;
    });
  }

  std::fill(out_aggregate, out_aggregate + size, int64_t{-1});
  int64_t count = 0;
  for (int64_t node : order) {
    if (out_aggregate[node] >= 0) continue;
    int64_t best_neighbor = -1;
    double best_weight = -1.0;
    const int64_t start = clean_ptr[static_cast<std::size_t>(node)];
    const int64_t stop = clean_ptr[static_cast<std::size_t>(node + 1)];
    for (int64_t p = start; p < stop; ++p) {
      const auto [nb, w] = clean_edges[static_cast<std::size_t>(p)];
      if (out_aggregate[nb] < 0 && w > best_weight) {
        best_neighbor = nb;
        best_weight = w;
      }
    }
    out_aggregate[node] = count;
    if (best_neighbor >= 0) out_aggregate[best_neighbor] = count;
    ++count;
  }

  *out_num_coarse = count;
  return PHX_COMPUTE_OK;
}

int32_t amg_tentative_prolongator_impl(int32_t dtype_code, int64_t n_fine, int64_t n_candidates,
                                       int64_t num_aggregates, const int64_t* aggregate,
                                       const void* candidates, int32_t has_rank_tolerance,
                                       double rank_tolerance, int32_t parallelism,
                                       int64_t* out_indptr, int64_t* out_indices, void* out_values,
                                       int64_t* out_nnz, void* out_coarse_candidates,
                                       int64_t* out_coarse_size, int64_t* out_ranks) {
  if (n_fine < 0 || n_candidates <= 0 || num_aggregates < 0 || dtype_itemsize(dtype_code) == 0 ||
      out_indptr == nullptr || out_nnz == nullptr || out_coarse_size == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (has_rank_tolerance != 0 && (!std::isfinite(rank_tolerance) || rank_tolerance < 0.0)) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (num_aggregates == 0) return PHX_COMPUTE_DEGENERATE_INPUT;
  if (aggregate == nullptr || candidates == nullptr || out_indices == nullptr ||
      out_values == nullptr || out_coarse_candidates == nullptr || out_ranks == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  switch (dtype_code) {
    case PHX_SPARSE_F32:
      return tentative_prolongator_typed<float>(
          n_fine, n_candidates, num_aggregates, aggregate, static_cast<const float*>(candidates),
          has_rank_tolerance != 0, rank_tolerance, parallelism, out_indptr, out_indices,
          static_cast<float*>(out_values), out_nnz, static_cast<float*>(out_coarse_candidates),
          out_coarse_size, out_ranks);
    case PHX_SPARSE_F64:
      return tentative_prolongator_typed<double>(
          n_fine, n_candidates, num_aggregates, aggregate, static_cast<const double*>(candidates),
          has_rank_tolerance != 0, rank_tolerance, parallelism, out_indptr, out_indices,
          static_cast<double*>(out_values), out_nnz, static_cast<double*>(out_coarse_candidates),
          out_coarse_size, out_ranks);
    case PHX_SPARSE_C64:
      return tentative_prolongator_typed<std::complex<float>>(
          n_fine, n_candidates, num_aggregates, aggregate,
          static_cast<const std::complex<float>*>(candidates), has_rank_tolerance != 0,
          rank_tolerance, parallelism, out_indptr, out_indices,
          static_cast<std::complex<float>*>(out_values), out_nnz,
          static_cast<std::complex<float>*>(out_coarse_candidates), out_coarse_size, out_ranks);
    case PHX_SPARSE_C128:
      return tentative_prolongator_typed<std::complex<double>>(
          n_fine, n_candidates, num_aggregates, aggregate,
          static_cast<const std::complex<double>*>(candidates), has_rank_tolerance != 0,
          rank_tolerance, parallelism, out_indptr, out_indices,
          static_cast<std::complex<double>*>(out_values), out_nnz,
          static_cast<std::complex<double>*>(out_coarse_candidates), out_coarse_size, out_ranks);
    default:
      return PHX_COMPUTE_INVALID_ARGUMENT;
  }
}

int32_t amg_arnoldi_radius_impl(int32_t dtype_code, int64_t size, const int64_t* indptr,
                                const int64_t* indices, const void* values, int64_t nnz,
                                int64_t max_steps, double* out_radius) {
  if (!validate_csr_rect(size, size, indptr, indices, nnz) || max_steps <= 0 ||
      dtype_itemsize(dtype_code) == 0 || out_radius == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (nnz > 0 && values == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;

  switch (dtype_code) {
    case PHX_SPARSE_F32:
      return arnoldi_radius_typed<float>(size, indptr, indices, static_cast<const float*>(values),
                                         max_steps, out_radius);
    case PHX_SPARSE_F64:
      return arnoldi_radius_typed<double>(size, indptr, indices, static_cast<const double*>(values),
                                          max_steps, out_radius);
    case PHX_SPARSE_C64:
      return arnoldi_radius_typed<std::complex<float>>(
          size, indptr, indices, static_cast<const std::complex<float>*>(values), max_steps,
          out_radius);
    case PHX_SPARSE_C128:
      return arnoldi_radius_typed<std::complex<double>>(
          size, indptr, indices, static_cast<const std::complex<double>*>(values), max_steps,
          out_radius);
    default:
      return PHX_COMPUTE_INVALID_ARGUMENT;
  }
}

int32_t amg_galerkin_rap_impl(int32_t dtype_code, int64_t r_rows, int64_t a_rows, int64_t a_cols,
                              int64_t p_cols, const int64_t* r_indptr, const int64_t* r_indices,
                              const void* r_values, int64_t r_nnz, const int64_t* a_indptr,
                              const int64_t* a_indices, const void* a_values, int64_t a_nnz,
                              const int64_t* p_indptr, const int64_t* p_indices,
                              const void* p_values, int64_t p_nnz, int32_t drop_zeros,
                              int32_t parallelism, int64_t out_capacity, int64_t* out_indptr,
                              int64_t* out_indices, void* out_values, int64_t* out_nnz) {
  if (r_rows < 0 || a_rows < 0 || a_cols < 0 || p_cols < 0 || r_nnz < 0 || a_nnz < 0 || p_nnz < 0 ||
      out_capacity < 0 || dtype_itemsize(dtype_code) == 0 || a_indptr == nullptr ||
      p_indptr == nullptr || out_indptr == nullptr || out_nnz == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (!validate_csr_rect(a_rows, a_cols, a_indptr, a_indices, a_nnz) ||
      !validate_csr_rect(a_cols, p_cols, p_indptr, p_indices, p_nnz)) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (r_indptr != nullptr) {
    if (!validate_csr_rect(r_rows, a_rows, r_indptr, r_indices, r_nnz)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (r_nnz > 0 && r_values == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (a_nnz > 0 && a_values == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
  if (p_nnz > 0 && p_values == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
  switch (dtype_code) {
    case PHX_SPARSE_F32:
      return galerkin_rap_typed<float>(
          r_rows, a_rows, p_cols, r_indptr, r_indices, static_cast<const float*>(r_values),
          a_indptr, a_indices, static_cast<const float*>(a_values), p_indptr, p_indices,
          static_cast<const float*>(p_values), drop_zeros != 0, parallelism, out_capacity,
          out_indptr, out_indices, static_cast<float*>(out_values), out_nnz);
    case PHX_SPARSE_F64:
      return galerkin_rap_typed<double>(
          r_rows, a_rows, p_cols, r_indptr, r_indices, static_cast<const double*>(r_values),
          a_indptr, a_indices, static_cast<const double*>(a_values), p_indptr, p_indices,
          static_cast<const double*>(p_values), drop_zeros != 0, parallelism, out_capacity,
          out_indptr, out_indices, static_cast<double*>(out_values), out_nnz);
    case PHX_SPARSE_C64:
      return galerkin_rap_typed<std::complex<float>>(
          r_rows, a_rows, p_cols, r_indptr, r_indices,
          static_cast<const std::complex<float>*>(r_values), a_indptr, a_indices,
          static_cast<const std::complex<float>*>(a_values), p_indptr, p_indices,
          static_cast<const std::complex<float>*>(p_values), drop_zeros != 0, parallelism,
          out_capacity, out_indptr, out_indices, static_cast<std::complex<float>*>(out_values),
          out_nnz);
    case PHX_SPARSE_C128:
      return galerkin_rap_typed<std::complex<double>>(
          r_rows, a_rows, p_cols, r_indptr, r_indices,
          static_cast<const std::complex<double>*>(r_values), a_indptr, a_indices,
          static_cast<const std::complex<double>*>(a_values), p_indptr, p_indices,
          static_cast<const std::complex<double>*>(p_values), drop_zeros != 0, parallelism,
          out_capacity, out_indptr, out_indices, static_cast<std::complex<double>*>(out_values),
          out_nnz);
    default:
      return PHX_COMPUTE_INVALID_ARGUMENT;
  }
}

}  // namespace phx::compute::sparse
