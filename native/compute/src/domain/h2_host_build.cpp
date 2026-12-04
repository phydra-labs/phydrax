//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Layer 3 (Domain CPU — H2/BBFMM/ACA Host Assembly):
//  - Deterministic KD-tree longest-axis lexsort construction
//  - Dual-tree preorder block partition (sphere and bounding-box admissibility)
//  - Chebyshev tensor-product Lagrange leaf basis and transfer matrix packing
//  - Host partially-pivoted ACA (callback and native BEM Galerkin block) with
//    deterministic smallest-index pivot tie-break and QR + Jacobi-SVD recompression
//  - Host ExtendedSparseFormPreconditioner CSR/COO assembly and deterministic
//    duplicate-merging COO-to-CSR conversion
#include "phx_domain_bem.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <numeric>
#include <type_traits>
#include <utility>
#include <vector>

#include "base/blas_dispatch.hpp"
#include "base/capi_guard.hpp"

struct phx_h2_kdtree_result {
  int64_t cluster_count = 0;
  int64_t point_count = 0;
  int32_t dim = 0;
  int32_t max_depth = 0;
  int32_t root_index = 0;
  std::vector<int32_t> permutation;
  std::vector<int64_t> index_offsets;
  std::vector<int64_t> index_counts;
  std::vector<double> centers;
  std::vector<double> lower;
  std::vector<double> upper;
  std::vector<double> diameters;
  std::vector<double> basis_scales;
  std::vector<int32_t> depths;
  std::vector<int32_t> parents;
  std::vector<int32_t> left_children;
  std::vector<int32_t> right_children;
};

struct phx_h2_block_partition_result {
  std::vector<int32_t> far_targets;
  std::vector<int32_t> far_sources;
  std::vector<int32_t> near_targets;
  std::vector<int32_t> near_sources;
};

struct phx_aca_result {
  int64_t rows = 0;
  int64_t cols = 0;
  int64_t rank = 0;
  int32_t is_complex = 0;
  std::vector<double> left_factor;      // row-major (rows, rank) real or interleaved complex
  std::vector<double> right_factor;     // row-major (cols, rank) real or interleaved complex
  std::vector<double> singular_values;  // length rank
};

struct phx_h2_extended_sparse_result {
  int64_t extended_size = 0;
  int64_t nnz = 0;
  int32_t is_complex = 0;
  std::vector<int64_t> indptr;
  std::vector<int32_t> rows;
  std::vector<int32_t> cols;
  std::vector<double> vals;  // length nnz (real) or 2 * nnz (complex)
};

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kInvFourPi = 1.0 / (4.0 * kPi);
constexpr int64_t kAcaProbeLimit = 4;

bool addressable_factors(std::initializer_list<int64_t> factors, std::size_t item_bytes) noexcept {
  if (item_bytes == 0) return false;
  const std::size_t limit =
      static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / item_bytes;
  std::size_t prod = 1;
  for (int64_t f : factors) {
    if (f < 0) return false;
    if (f == 0) return true;
    if (!phx::compute::checked_mul_size(prod, static_cast<std::size_t>(f), prod)) return false;
    if (prod > limit) return false;
  }
  return true;
}

// ======================================================== Scalar Traits & BLAS

template <class Scalar>
struct AcaTraits;

template <>
struct AcaTraits<double> {
  static constexpr bool kIsComplex = false;
  static constexpr std::size_t kStride = 1;
  static constexpr double zero() noexcept { return 0.0; }
  static constexpr double one() noexcept { return 1.0; }
  static constexpr double conj(double v) noexcept { return v; }
  static constexpr double real_part(double v) noexcept { return v; }
  static double abs_val(double v) noexcept { return std::abs(v); }
  static double abs2(double v) noexcept { return v * v; }
  static bool is_finite(double v) noexcept { return std::isfinite(v); }
  static bool is_zero(double v) noexcept { return v == 0.0; }
  static double from_real(double v) noexcept { return v; }
  static double read(const double* buf, std::size_t i) noexcept { return buf[i]; }
  static void write(double* buf, std::size_t i, double v) noexcept { buf[i] = v; }
};

template <>
struct AcaTraits<std::complex<double>> {
  static constexpr bool kIsComplex = true;
  static constexpr std::size_t kStride = 2;
  static constexpr std::complex<double> zero() noexcept { return {0.0, 0.0}; }
  static constexpr std::complex<double> one() noexcept { return {1.0, 0.0}; }
  static std::complex<double> conj(const std::complex<double>& v) noexcept {
    return {v.real(), -v.imag()};
  }
  static constexpr double real_part(const std::complex<double>& v) noexcept { return v.real(); }
  static double abs_val(const std::complex<double>& v) noexcept {
    return std::hypot(v.real(), v.imag());
  }
  static double abs2(const std::complex<double>& v) noexcept {
    return v.real() * v.real() + v.imag() * v.imag();
  }
  static bool is_finite(const std::complex<double>& v) noexcept {
    return std::isfinite(v.real()) && std::isfinite(v.imag());
  }
  static bool is_zero(const std::complex<double>& v) noexcept {
    return v.real() == 0.0 && v.imag() == 0.0;
  }
  static constexpr std::complex<double> from_real(double v) noexcept { return {v, 0.0}; }
  static std::complex<double> read(const double* buf, std::size_t i) noexcept {
    return {buf[2 * i], buf[2 * i + 1]};
  }
  static void write(double* buf, std::size_t i, const std::complex<double>& v) noexcept {
    buf[2 * i] = v.real();
    buf[2 * i + 1] = v.imag();
  }
};

inline std::size_t col_major_idx(int32_t row, int32_t col, int32_t ld) noexcept {
  return static_cast<std::size_t>(row) +
         static_cast<std::size_t>(col) * static_cast<std::size_t>(ld);
}

// Thin QR factorization A (m x r, m >= r, column-major) = Q (m x r) * R (r x r)
// using phx::compute::blas::geqp3 (LP64 SciPy LAPACK or pure-C++ fallback).
template <class Scalar>
bool thin_qr_factor(int32_t m, int32_t r, const Scalar* a_col_major, std::vector<Scalar>& q_col,
                    std::vector<Scalar>& r_col) {
  using Traits = AcaTraits<Scalar>;
  const std::size_t ms = static_cast<std::size_t>(m);
  const std::size_t rs = static_cast<std::size_t>(r);
  std::vector<Scalar> work_a(a_col_major, a_col_major + ms * rs);
  std::vector<int32_t> jpvt(rs, 0);
  std::vector<Scalar> tau(rs, Traits::zero());

  int32_t info = 0;
  Scalar work_query = Traits::zero();
  if constexpr (!Traits::kIsComplex) {
    phx::compute::blas::geqp3(m, r, work_a.data(), m, jpvt.data(), tau.data(), &work_query, -1,
                              info);
    if (info != 0) return false;
    const int32_t opt = static_cast<int32_t>(work_query);
    const int32_t lwork = std::max<int32_t>({opt, 3 * r + 1, 1});
    std::vector<double> work(static_cast<std::size_t>(lwork), 0.0);
    phx::compute::blas::geqp3(m, r, work_a.data(), m, jpvt.data(), tau.data(), work.data(), lwork,
                              info);
  } else {
    std::vector<double> rwork(static_cast<std::size_t>(std::max<int32_t>(1, 2 * r)), 0.0);
    phx::compute::blas::geqp3(m, r, work_a.data(), m, jpvt.data(), tau.data(), &work_query, -1,
                              rwork.data(), info);
    if (info != 0) return false;
    const int32_t opt = static_cast<int32_t>(work_query.real());
    const int32_t lwork = std::max<int32_t>({opt, r + 1, 1});
    std::vector<std::complex<double>> work(static_cast<std::size_t>(lwork), Traits::zero());
    phx::compute::blas::geqp3(m, r, work_a.data(), m, jpvt.data(), tau.data(), work.data(), lwork,
                              rwork.data(), info);
  }
  if (info != 0) return false;

  for (const Scalar& v : work_a) {
    if (!Traits::is_finite(v)) return false;
  }
  for (const Scalar& t : tau) {
    if (!Traits::is_finite(t)) return false;
  }

  // Unpermute upper-triangular R_piv so that A = Q * R holds without column pivot.
  r_col.assign(rs * rs, Traits::zero());
  for (int32_t j = 0; j < r; ++j) {
    const int32_t orig_col = jpvt[static_cast<std::size_t>(j)] - 1;
    if (orig_col < 0 || orig_col >= r) return false;
    for (int32_t i = 0; i <= j; ++i) {
      r_col[col_major_idx(i, orig_col, r)] = work_a[col_major_idx(i, j, m)];
    }
  }

  // Accumulate Q = H_0 * H_1 * ... * H_{r-1} * [I_r; 0] backward from k = r - 1 down to 0.
  q_col.assign(ms * rs, Traits::zero());
  for (int32_t j = 0; j < r; ++j) {
    q_col[col_major_idx(j, j, m)] = Traits::one();
  }
  for (int32_t k = r - 1; k >= 0; --k) {
    const Scalar tk = tau[static_cast<std::size_t>(k)];
    if (Traits::is_zero(tk)) continue;
    for (int32_t j = k; j < r; ++j) {
      Scalar dot = q_col[col_major_idx(k, j, m)];
      for (int32_t i = k + 1; i < m; ++i) {
        dot += Traits::conj(work_a[col_major_idx(i, k, m)]) * q_col[col_major_idx(i, j, m)];
      }
      const Scalar w = tk * dot;
      q_col[col_major_idx(k, j, m)] -= w;
      for (int32_t i = k + 1; i < m; ++i) {
        q_col[col_major_idx(i, j, m)] -= work_a[col_major_idx(i, k, m)] * w;
      }
    }
  }
  return true;
}

// Deterministic one-sided Jacobi SVD of a small r x r column-major matrix A:
// Produces B = A * V with mutually orthogonal columns and unitary V, so
// A = B * V^H = sum_j B[:, j] * V[:, j]^H, with singular values ||B[:, j]||_2.
template <class Scalar>
bool one_sided_jacobi_svd(int32_t r, const Scalar* a_col_major, std::vector<Scalar>& b_col,
                          std::vector<Scalar>& v_col, std::vector<double>& s_vals,
                          std::vector<int32_t>& order) {
  using Traits = AcaTraits<Scalar>;
  const std::size_t rs = static_cast<std::size_t>(r);
  b_col.assign(a_col_major, a_col_major + rs * rs);
  v_col.assign(rs * rs, Traits::zero());
  for (int32_t j = 0; j < r; ++j) {
    v_col[col_major_idx(j, j, r)] = Traits::one();
  }

  constexpr int kMaxSweeps = 64;
  const double tol =
      std::max(1.0e-15, static_cast<double>(r) * std::numeric_limits<double>::epsilon());
  bool converged = false;
  for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
    bool rotated = false;
    for (int32_t p = 0; p < r; ++p) {
      for (int32_t q = p + 1; q < r; ++q) {
        double a_pp = 0.0;
        double a_qq = 0.0;
        Scalar g = Traits::zero();
        for (int32_t i = 0; i < r; ++i) {
          const Scalar bp = b_col[col_major_idx(i, p, r)];
          const Scalar bq = b_col[col_major_idx(i, q, r)];
          a_pp += Traits::abs2(bp);
          a_qq += Traits::abs2(bq);
          g += Traits::conj(bp) * bq;
        }
        const double abs_g = Traits::abs_val(g);
        if (!std::isfinite(abs_g) || !std::isfinite(a_pp) || !std::isfinite(a_qq)) return false;
        if (!(abs_g > 0.0) || !(a_pp > 0.0) || !(a_qq > 0.0)) continue;
        if (abs_g <= tol * (std::sqrt(a_pp) * std::sqrt(a_qq))) continue;

        rotated = true;
        const double tau = (a_qq - a_pp) / (2.0 * abs_g);
        const double sign_tau = (tau >= 0.0) ? 1.0 : -1.0;
        const double t = sign_tau / (std::abs(tau) + std::hypot(1.0, tau));
        const double c = 1.0 / std::hypot(1.0, t);
        const double s = t * c;

        Scalar phi = Traits::one();
        if constexpr (!Traits::kIsComplex) {
          phi = (g >= 0.0) ? 1.0 : -1.0;
        } else {
          phi = g / abs_g;
        }
        const Scalar s_phi = phi * s;
        const Scalar s_conj_phi = Traits::conj(phi) * s;

        for (int32_t i = 0; i < r; ++i) {
          const std::size_t ip = col_major_idx(i, p, r);
          const std::size_t iq = col_major_idx(i, q, r);
          const Scalar bp = b_col[ip];
          const Scalar bq = b_col[iq];
          b_col[ip] = bp * c - s_conj_phi * bq;
          b_col[iq] = s_phi * bp + bq * c;

          const Scalar vp = v_col[ip];
          const Scalar vq = v_col[iq];
          v_col[ip] = vp * c - s_conj_phi * vq;
          v_col[iq] = s_phi * vp + vq * c;
        }
      }
    }
    if (!rotated) {
      converged = true;
      break;
    }
  }
  if (!converged) return false;

  s_vals.resize(rs);
  order.resize(rs);
  for (int32_t j = 0; j < r; ++j) {
    double sum_sq = 0.0;
    for (int32_t i = 0; i < r; ++i) {
      const Scalar val = b_col[col_major_idx(i, j, r)];
      if (!Traits::is_finite(val)) return false;
      sum_sq += Traits::abs2(val);
    }
    s_vals[static_cast<std::size_t>(j)] = std::sqrt(sum_sq);
    order[static_cast<std::size_t>(j)] = j;
  }
  std::sort(order.begin(), order.end(), [&](int32_t lhs, int32_t rhs) {
    const double sl = s_vals[static_cast<std::size_t>(lhs)];
    const double sr = s_vals[static_cast<std::size_t>(rhs)];
    if (sl != sr) return sl > sr;
    return lhs < rhs;
  });
  return true;
}

// =========================================================== KD-Tree & Blocks

struct KdBuildContext {
  const double* points = nullptr;
  const double* regular_points = nullptr;
  int64_t quad_points_per_item = 0;
  int32_t dim = 0;
  int32_t leaf_size = 1;
  int32_t maximum_depth = 0;
  bool depth_exceeded = false;
  phx_h2_kdtree_result* out = nullptr;
};

int32_t build_kdtree_recursive(KdBuildContext& ctx, int64_t start, int64_t count, int32_t depth,
                               int32_t parent) {
  const std::size_t dim = static_cast<std::size_t>(ctx.dim);
  std::vector<double> lower(dim, std::numeric_limits<double>::infinity());
  std::vector<double> upper(dim, -std::numeric_limits<double>::infinity());
  for (int64_t i = start; i < start + count; ++i) {
    const std::size_t pt =
        static_cast<std::size_t>(ctx.out->permutation[static_cast<std::size_t>(i)]);
    const double* p = ctx.points + pt * dim;
    for (std::size_t d = 0; d < dim; ++d) {
      lower[d] = std::min(lower[d], p[d]);
      upper[d] = std::max(upper[d], p[d]);
    }
  }
  std::vector<double> center(dim, 0.0);
  double diam_sq = 0.0;
  for (std::size_t d = 0; d < dim; ++d) {
    center[d] = 0.5 * (lower[d] + upper[d]);
    const double span = upper[d] - lower[d];
    diam_sq += span * span;
  }
  const double diameter = std::sqrt(diam_sq);

  double quad_diameter = 0.0;
  if (ctx.regular_points != nullptr && ctx.quad_points_per_item > 0) {
    std::vector<double> q_lo(dim, std::numeric_limits<double>::infinity());
    std::vector<double> q_hi(dim, -std::numeric_limits<double>::infinity());
    const std::size_t q_stride = static_cast<std::size_t>(ctx.quad_points_per_item) * dim;
    for (int64_t i = start; i < start + count; ++i) {
      const std::size_t pt =
          static_cast<std::size_t>(ctx.out->permutation[static_cast<std::size_t>(i)]);
      const double* qp = ctx.regular_points + pt * q_stride;
      for (int64_t q = 0; q < ctx.quad_points_per_item; ++q) {
        const double* row = qp + static_cast<std::size_t>(q) * dim;
        for (std::size_t d = 0; d < dim; ++d) {
          q_lo[d] = std::min(q_lo[d], row[d]);
          q_hi[d] = std::max(q_hi[d], row[d]);
        }
      }
    }
    double q_sq = 0.0;
    for (std::size_t d = 0; d < dim; ++d) {
      const double span = q_hi[d] - q_lo[d];
      q_sq += span * span;
    }
    quad_diameter = std::sqrt(q_sq);
  }
  const double eps = std::numeric_limits<double>::epsilon();
  const double basis_scale = std::max({0.5 * quad_diameter, 0.5 * diameter, eps});

  const int32_t cid = static_cast<int32_t>(ctx.out->index_offsets.size());
  ctx.out->index_offsets.push_back(start);
  ctx.out->index_counts.push_back(count);
  ctx.out->centers.insert(ctx.out->centers.end(), center.begin(), center.end());
  ctx.out->lower.insert(ctx.out->lower.end(), lower.begin(), lower.end());
  ctx.out->upper.insert(ctx.out->upper.end(), upper.begin(), upper.end());
  ctx.out->diameters.push_back(diameter);
  ctx.out->basis_scales.push_back(basis_scale);
  ctx.out->depths.push_back(depth);
  ctx.out->parents.push_back(parent);
  ctx.out->left_children.push_back(-1);
  ctx.out->right_children.push_back(-1);
  ctx.out->max_depth = std::max(ctx.out->max_depth, depth);

  if (count <= static_cast<int64_t>(ctx.leaf_size)) {
    return cid;
  }
  if (depth >= ctx.maximum_depth) {
    ctx.depth_exceeded = true;
    return -1;
  }

  std::size_t axis = 0;
  double best_span = upper[0] - lower[0];
  for (std::size_t d = 1; d < dim; ++d) {
    const double span = upper[d] - lower[d];
    if (span > best_span) {
      best_span = span;
      axis = d;
    }
  }

  auto begin_it = ctx.out->permutation.begin() + static_cast<std::ptrdiff_t>(start);
  auto end_it = begin_it + static_cast<std::ptrdiff_t>(count);
  std::sort(begin_it, end_it, [&](int32_t lhs, int32_t rhs) {
    const double xl = ctx.points[static_cast<std::size_t>(lhs) * dim + axis];
    const double xr = ctx.points[static_cast<std::size_t>(rhs) * dim + axis];
    if (xl != xr) return xl < xr;
    return lhs < rhs;
  });

  const int64_t mid = count / 2;
  const int32_t left = build_kdtree_recursive(ctx, start, mid, depth + 1, cid);
  if (ctx.depth_exceeded) return -1;
  const int32_t right = build_kdtree_recursive(ctx, start + mid, count - mid, depth + 1, cid);
  if (ctx.depth_exceeded) return -1;

  ctx.out->left_children[static_cast<std::size_t>(cid)] = left;
  ctx.out->right_children[static_cast<std::size_t>(cid)] = right;
  return cid;
}

struct BlockPartitionCtx {
  int32_t dim = 0;
  int32_t kind = PHX_H2_ADMISSIBILITY_SPHERE;
  double eta = 0.0;
  int64_t max_blocks = 0;
  int64_t max_recursion_depth = 0;
  const double* t_centers = nullptr;
  const double* t_lower = nullptr;
  const double* t_upper = nullptr;
  const double* t_diam = nullptr;
  const int64_t* t_child_offsets = nullptr;
  const int32_t* t_children = nullptr;
  const double* s_centers = nullptr;
  const double* s_lower = nullptr;
  const double* s_upper = nullptr;
  const double* s_diam = nullptr;
  const int64_t* s_child_offsets = nullptr;
  const int32_t* s_children = nullptr;
  phx_h2_block_partition_result* out = nullptr;
  int32_t status = PHX_COMPUTE_OK;

  bool is_admissible(int32_t t_id, int32_t s_id) const noexcept {
    const std::size_t d_u = static_cast<std::size_t>(dim);
    const std::size_t ti = static_cast<std::size_t>(t_id);
    const std::size_t si = static_cast<std::size_t>(s_id);
    double distance = 0.0;
    if (kind == PHX_H2_ADMISSIBILITY_SPHERE) {
      double sep_sq = 0.0;
      for (std::size_t d = 0; d < d_u; ++d) {
        const double diff = t_centers[ti * d_u + d] - s_centers[si * d_u + d];
        sep_sq += diff * diff;
      }
      distance = std::sqrt(sep_sq) - 0.5 * (t_diam[ti] + s_diam[si]);
    } else {
      double gap_sq = 0.0;
      for (std::size_t d = 0; d < d_u; ++d) {
        const double g = std::max({t_lower[ti * d_u + d] - s_upper[si * d_u + d],
                                   s_lower[si * d_u + d] - t_upper[ti * d_u + d], 0.0});
        gap_sq += g * g;
      }
      distance = std::sqrt(gap_sq);
    }
    return distance > 0.0 && std::max(t_diam[ti], s_diam[si]) <= eta * distance;
  }

  void visit(int32_t t_id, int32_t s_id, int64_t depth) {
    if (status != PHX_COMPUTE_OK) return;
    if (depth > max_recursion_depth) {
      status = PHX_COMPUTE_INVALID_INPUT;
      return;
    }
    const int64_t cur = static_cast<int64_t>(out->far_targets.size() + out->near_targets.size());
    if (cur >= max_blocks) {
      status = PHX_COMPUTE_CAPACITY_EXCEEDED;
      return;
    }
    if (is_admissible(t_id, s_id)) {
      out->far_targets.push_back(t_id);
      out->far_sources.push_back(s_id);
      return;
    }
    const std::size_t ti = static_cast<std::size_t>(t_id);
    const std::size_t si = static_cast<std::size_t>(s_id);
    const int64_t t_begin = t_child_offsets[ti];
    const int64_t t_end = t_child_offsets[ti + 1];
    const int64_t s_begin = s_child_offsets[si];
    const int64_t s_end = s_child_offsets[si + 1];
    const bool t_has = t_end > t_begin;
    const bool s_has = s_end > s_begin;
    if (!t_has && !s_has) {
      out->near_targets.push_back(t_id);
      out->near_sources.push_back(s_id);
      return;
    }
    const bool split_target = t_has && (!s_has || t_diam[ti] >= s_diam[si]);
    if (split_target) {
      for (int64_t pos = t_begin; pos < t_end; ++pos) {
        visit(t_children[static_cast<std::size_t>(pos)], s_id, depth + 1);
        if (status != PHX_COMPUTE_OK) return;
      }
    } else {
      for (int64_t pos = s_begin; pos < s_end; ++pos) {
        visit(t_id, s_children[static_cast<std::size_t>(pos)], depth + 1);
        if (status != PHX_COMPUTE_OK) return;
      }
    }
  }
};

// ====================================================== Chebyshev Lagrange 1D

void build_chebyshev_1d_tables(int32_t order, std::vector<double>& nodes,
                               std::vector<double>& weights) {
  const std::size_t ord = static_cast<std::size_t>(order);
  nodes.resize(ord);
  weights.resize(ord * ord);
  const double inv_ord = 1.0 / static_cast<double>(order);
  for (std::size_t j = 0; j < ord; ++j) {
    const double angle = (2.0 * static_cast<double>(j) + 1.0) * (kPi * 0.5 * inv_ord);
    nodes[j] = std::cos(angle);
    weights[j] = inv_ord;
    for (std::size_t deg = 1; deg < ord; ++deg) {
      weights[deg * ord + j] = (2.0 * inv_ord) * std::cos(static_cast<double>(deg) * angle);
    }
  }
}

void eval_chebyshev_lagrange_1d(const double* x, std::size_t count, int32_t order,
                                const std::vector<double>& weights, std::vector<double>& cheb_row,
                                std::vector<double>& out) {
  const std::size_t ord = static_cast<std::size_t>(order);
  out.resize(count * ord);
  if (order == 1) {
    std::fill(out.begin(), out.end(), 1.0);
    return;
  }
  cheb_row.resize(ord);
  for (std::size_t i = 0; i < count; ++i) {
    const double xi = x[i];
    cheb_row[0] = 1.0;
    cheb_row[1] = xi;
    for (std::size_t d = 2; d < ord; ++d) {
      cheb_row[d] = 2.0 * xi * cheb_row[d - 1] - cheb_row[d - 2];
    }
    double* dst = out.data() + i * ord;
    for (std::size_t j = 0; j < ord; ++j) {
      double acc = 0.0;
      for (std::size_t d = 0; d < ord; ++d) {
        acc += cheb_row[d] * weights[d * ord + j];
      }
      dst[j] = acc;
    }
  }
}

// ====================================================== Partially-Pivoted ACA

template <class Scalar, class EvalRowFn, class EvalColFn>
int32_t run_partially_pivoted_aca(int64_t rows, int64_t cols, double tolerance,
                                  int64_t maximum_rank, bool recompress, const double* initial_row0,
                                  EvalRowFn&& eval_row, EvalColFn&& eval_col,
                                  phx_aca_summary& summary,
                                  std::unique_ptr<phx_aca_result>& result) {
  using Traits = AcaTraits<Scalar>;
  const std::size_t m = static_cast<std::size_t>(rows);
  const std::size_t n = static_cast<std::size_t>(cols);
  const int64_t rank_cap = std::min({rows, cols, maximum_rank});
  const std::size_t rc = static_cast<std::size_t>(rank_cap);

  constexpr double kEps = std::numeric_limits<double>::epsilon();
  constexpr double kTiny = std::numeric_limits<double>::min();

  // Store u_buf (m x rc) and v_buf (n x rc) column-major so columns are contiguous.
  std::vector<Scalar> u_buf(m * rc, Traits::zero());
  std::vector<Scalar> v_buf(n * rc, Traits::zero());
  std::vector<uint8_t> used_rows(m, 0);
  std::vector<uint8_t> used_cols(n, 0);
  std::vector<Scalar> cached_row0(n, Traits::zero());
  bool has_cached_row0 = false;
  std::vector<double> raw_row_buf(n * Traits::kStride, 0.0);
  std::vector<double> raw_col_buf(m * Traits::kStride, 0.0);

  int64_t row_evals = 0;
  int64_t col_evals = 0;
  if (initial_row0 != nullptr) {
    for (std::size_t j = 0; j < n; ++j) {
      const Scalar v = Traits::read(initial_row0, j);
      if (!Traits::is_finite(v)) return PHX_COMPUTE_NONFINITE_INPUT;
      cached_row0[j] = v;
    }
    has_cached_row0 = true;
    row_evals = 1;
  } else {
    const int32_t st = eval_row(0, raw_row_buf.data());
    if (st != PHX_COMPUTE_OK) return st;
    for (std::size_t j = 0; j < n; ++j) {
      const Scalar v = Traits::read(raw_row_buf.data(), j);
      if (!Traits::is_finite(v)) return PHX_COMPUTE_NONFINITE_INPUT;
      cached_row0[j] = v;
    }
    has_cached_row0 = true;
    row_evals = 1;
  }

  int64_t rank = 0;
  double frobenius_sq = 0.0;
  const double aca_tol = std::min(0.25 * tolerance, 0.5);
  double estimated_rel_err = 1.0;
  bool converged = false;
  int32_t consecutive_small = 0;
  int64_t next_row = 0;

  std::vector<int64_t> candidates;
  candidates.reserve(static_cast<std::size_t>(kAcaProbeLimit + 1));
  std::vector<int64_t> extras;
  extras.reserve(m);
  std::vector<Scalar> res_row(n, Traits::zero());
  std::vector<Scalar> u_k(m, Traits::zero());
  std::vector<Scalar> v_k(n, Traits::zero());

  auto compute_residual_row = [&](int64_t row_idx) -> int32_t {
    if (row_idx == 0 && has_cached_row0) {
      res_row = cached_row0;
      has_cached_row0 = false;
    } else {
      const int32_t st = eval_row(row_idx, raw_row_buf.data());
      if (st != PHX_COMPUTE_OK) return st;
      ++row_evals;
      for (std::size_t j = 0; j < n; ++j) {
        const Scalar v = Traits::read(raw_row_buf.data(), j);
        if (!Traits::is_finite(v)) return PHX_COMPUTE_NONFINITE_INPUT;
        res_row[j] = v;
      }
    }
    const std::size_t ri = static_cast<std::size_t>(row_idx);
    for (int64_t p = 0; p < rank; ++p) {
      const std::size_t pu = static_cast<std::size_t>(p);
      const Scalar u_rp = u_buf[pu * m + ri];
      const Scalar* v_col = v_buf.data() + pu * n;
      for (std::size_t j = 0; j < n; ++j) {
        res_row[j] -= v_col[j] * u_rp;
      }
    }
    return PHX_COMPUTE_OK;
  };

  auto compute_residual_col = [&](int64_t col_idx) -> int32_t {
    const int32_t st = eval_col(col_idx, raw_col_buf.data());
    if (st != PHX_COMPUTE_OK) return st;
    ++col_evals;
    for (std::size_t i = 0; i < m; ++i) {
      const Scalar v = Traits::read(raw_col_buf.data(), i);
      if (!Traits::is_finite(v)) return PHX_COMPUTE_NONFINITE_INPUT;
      u_k[i] = v;
    }
    const std::size_t ci = static_cast<std::size_t>(col_idx);
    for (int64_t p = 0; p < rank; ++p) {
      const std::size_t pu = static_cast<std::size_t>(p);
      const Scalar v_cp = v_buf[pu * n + ci];
      const Scalar* u_col = u_buf.data() + pu * m;
      for (std::size_t i = 0; i < m; ++i) {
        u_k[i] -= u_col[i] * v_cp;
      }
    }
    return PHX_COMPUTE_OK;
  };

  for (int64_t step = 0; step < rank_cap; ++step) {
    const double scale = std::sqrt(std::max(frobenius_sq, 0.0));
    const double pivot_threshold =
        (rank > 0) ? std::max(kEps * scale, (aca_tol / std::sqrt(static_cast<double>(
                                                           std::max<int64_t>(rows * cols, 1)))) *
                                                scale)
                   : 0.0;

    // Build candidate probe rows matching _probe_candidate_rows exactly.
    candidates.clear();
    if (used_rows[static_cast<std::size_t>(next_row)] == 0) {
      candidates.push_back(next_row);
    }
    extras.clear();
    for (int64_t r_idx = 0; r_idx < rows; ++r_idx) {
      if (used_rows[static_cast<std::size_t>(r_idx)] == 0 && r_idx != next_row) {
        extras.push_back(r_idx);
      }
    }
    if (!extras.empty()) {
      const int64_t sample_count =
          std::min<int64_t>(kAcaProbeLimit, static_cast<int64_t>(extras.size()));
      if (sample_count == static_cast<int64_t>(extras.size())) {
        for (int64_t r_idx : extras) {
          candidates.push_back(r_idx);
        }
      } else {
        const double denom = static_cast<double>(sample_count - 1);
        const double max_pos = static_cast<double>(extras.size() - 1);
        for (int64_t k = 0; k < sample_count; ++k) {
          const std::size_t pos = (k == sample_count - 1)
                                      ? (extras.size() - 1)
                                      : static_cast<std::size_t>(static_cast<int64_t>(
                                            static_cast<double>(k) * (max_pos / denom)));
          candidates.push_back(extras[pos]);
        }
      }
    }

    int64_t pivot_col = -1;
    double max_probe_norm = 0.0;
    for (int64_t cand_row : candidates) {
      const int32_t st = compute_residual_row(cand_row);
      if (st != PHX_COMPUTE_OK) return st;
      used_rows[static_cast<std::size_t>(cand_row)] = 1;
      int64_t best_col = 0;
      double best_abs = -1.0;
      for (int64_t j = 0; j < cols; ++j) {
        const double mag = (used_cols[static_cast<std::size_t>(j)] != 0)
                               ? -1.0
                               : Traits::abs_val(res_row[static_cast<std::size_t>(j)]);
        if (mag > best_abs) {  // strict > preserves smallest index tie-break
          best_abs = mag;
          best_col = j;
        }
      }
      if (best_abs > pivot_threshold) {
        pivot_col = best_col;
        break;
      }
      double row_norm_sq = 0.0;
      for (std::size_t j = 0; j < n; ++j) {
        row_norm_sq += Traits::abs2(res_row[j]);
      }
      max_probe_norm = std::max(max_probe_norm, std::sqrt(row_norm_sq));
    }

    if (pivot_col < 0) {
      converged = true;
      estimated_rel_err =
          (rank == 0) ? 0.0
                      : std::min(estimated_rel_err,
                                 std::sqrt(static_cast<double>(std::max<int64_t>(rows - rank, 1))) *
                                     max_probe_norm / std::max(scale, kTiny));
      break;
    }

    used_cols[static_cast<std::size_t>(pivot_col)] = 1;
    const Scalar pivot = res_row[static_cast<std::size_t>(pivot_col)];
    for (std::size_t j = 0; j < n; ++j) {
      v_k[j] = res_row[j] / pivot;
    }
    const int32_t col_st = compute_residual_col(pivot_col);
    if (col_st != PHX_COMPUTE_OK) return col_st;

    double u_norm_sq = 0.0;
    for (std::size_t i = 0; i < m; ++i) {
      u_norm_sq += Traits::abs2(u_k[i]);
    }
    double v_norm_sq = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
      v_norm_sq += Traits::abs2(v_k[j]);
    }
    const double uv_norm_sq = u_norm_sq * v_norm_sq;
    double cross = 0.0;
    for (int64_t p = 0; p < rank; ++p) {
      const std::size_t pu = static_cast<std::size_t>(p);
      const Scalar* u_col = u_buf.data() + pu * m;
      const Scalar* v_col = v_buf.data() + pu * n;
      Scalar u_dot = Traits::zero();
      for (std::size_t i = 0; i < m; ++i) {
        u_dot += Traits::conj(u_col[i]) * u_k[i];
      }
      Scalar v_dot = Traits::zero();
      for (std::size_t j = 0; j < n; ++j) {
        v_dot += Traits::conj(v_col[j]) * v_k[j];
      }
      cross += Traits::real_part(u_dot * v_dot);
    }
    frobenius_sq = std::max(frobenius_sq + 2.0 * cross + uv_norm_sq, 0.0);

    const std::size_t rk = static_cast<std::size_t>(rank);
    std::copy(u_k.begin(), u_k.end(), u_buf.data() + rk * m);
    std::copy(v_k.begin(), v_k.end(), v_buf.data() + rk * n);
    ++rank;

    const double step_norm = std::sqrt(std::max(uv_norm_sq, 0.0));
    const double approx_norm = std::sqrt(std::max(frobenius_sq, kTiny));
    estimated_rel_err = step_norm / approx_norm;

    if (rank == std::min(rows, cols)) {
      converged = true;
      estimated_rel_err = 0.0;
      break;
    }
    if (step_norm <= aca_tol * approx_norm) {
      ++consecutive_small;
      if (consecutive_small >= 2) {
        converged = true;
        break;
      }
    } else {
      consecutive_small = 0;
    }

    int64_t best_next_row = 0;
    double best_u_abs = -1.0;
    for (int64_t i = 0; i < rows; ++i) {
      const double mag = (used_rows[static_cast<std::size_t>(i)] != 0)
                             ? -1.0
                             : Traits::abs_val(u_k[static_cast<std::size_t>(i)]);
      if (mag > best_u_abs) {  // strict > preserves smallest index tie-break
        best_u_abs = mag;
        best_next_row = i;
      }
    }
    if (best_u_abs < 0.0) {
      converged = true;
      estimated_rel_err = 0.0;
      break;
    }
    next_row = best_next_row;
  }

  result->rows = rows;
  result->cols = cols;
  result->is_complex = Traits::kIsComplex ? 1 : 0;
  summary.aca_rank = rank;
  summary.row_evaluations = row_evals;
  summary.column_evaluations = col_evals;
  summary.is_complex = result->is_complex;

  if (rank == 0) {
    result->rank = 0;
    summary.rank = 0;
    summary.estimated_relative_error = 0.0;
    summary.converged = 1;
    return PHX_COMPUTE_OK;
  }

  if (!recompress) {
    result->rank = rank;
    const std::size_t rk = static_cast<std::size_t>(rank);
    result->left_factor.resize(m * rk * Traits::kStride);
    result->right_factor.resize(n * rk * Traits::kStride);
    result->singular_values.resize(rk);
    for (std::size_t p = 0; p < rk; ++p) {
      double u_sq = 0.0;
      for (std::size_t i = 0; i < m; ++i) {
        const Scalar val = u_buf[p * m + i];
        u_sq += Traits::abs2(val);
        Traits::write(result->left_factor.data(), i * rk + p, val);
      }
      double v_sq = 0.0;
      for (std::size_t j = 0; j < n; ++j) {
        const Scalar val = v_buf[p * n + j];
        v_sq += Traits::abs2(val);
        Traits::write(result->right_factor.data(), j * rk + p, val);
      }
      result->singular_values[p] = std::sqrt(u_sq * v_sq);
    }
    summary.rank = rank;
    summary.estimated_relative_error = estimated_rel_err;
    summary.converged = converged ? 1 : 0;
    return PHX_COMPUTE_OK;
  }

  // Thin QR + Core Jacobi SVD recompression via phx::compute::blas.
  const int32_t m32 = static_cast<int32_t>(rows);
  const int32_t n32 = static_cast<int32_t>(cols);
  const int32_t r32 = static_cast<int32_t>(rank);
  const std::size_t rk = static_cast<std::size_t>(rank);

  std::vector<Scalar> q_u;
  std::vector<Scalar> r_u;
  std::vector<Scalar> q_v;
  std::vector<Scalar> r_v;
  if (!thin_qr_factor(m32, r32, u_buf.data(), q_u, r_u) ||
      !thin_qr_factor(n32, r32, v_buf.data(), q_v, r_v)) {
    return PHX_COMPUTE_DEGENERATE_INPUT;
  }

  // core = r_u @ r_v^T (transpose without conjugation to preserve U @ V^T).
  std::vector<Scalar> core(rk * rk, Traits::zero());
  phx::compute::blas::gemm('N', 'T', r32, r32, r32, Traits::one(), r_u.data(), r32, r_v.data(), r32,
                           Traits::zero(), core.data(), r32);

  std::vector<Scalar> b_core;
  std::vector<Scalar> v_core;
  std::vector<double> sv_raw;
  std::vector<int32_t> sv_order;
  if (!one_sided_jacobi_svd(r32, core.data(), b_core, v_core, sv_raw, sv_order)) {
    return PHX_COMPUTE_DEGENERATE_INPUT;
  }

  std::vector<double> sv_sorted(rk);
  double total_sq = 0.0;
  for (std::size_t j = 0; j < rk; ++j) {
    const double s = sv_raw[static_cast<std::size_t>(sv_order[j])];
    sv_sorted[j] = s;
    total_sq += s * s;
  }
  if (!(total_sq > 0.0)) {
    result->rank = 0;
    summary.rank = 0;
    summary.estimated_relative_error = estimated_rel_err;
    summary.converged = converged ? 1 : 0;
    return PHX_COMPUTE_OK;
  }

  std::vector<double> tail_sq(rk + 1, 0.0);
  for (int64_t j = rank - 1; j >= 0; --j) {
    const std::size_t ju = static_cast<std::size_t>(j);
    tail_sq[ju] = tail_sq[ju + 1] + sv_sorted[ju] * sv_sorted[ju];
  }
  const int64_t limit = std::min(rank, maximum_rank);
  const double recomp_tol = 0.25 * tolerance;
  const double threshold_sq = (recomp_tol * recomp_tol) * total_sq;
  int64_t keep = limit;
  double truncation_rel = 0.0;
  for (int64_t cand = 1; cand <= limit; ++cand) {
    const double rem_sq = tail_sq[static_cast<std::size_t>(cand)];
    if (rem_sq <= threshold_sq) {
      keep = cand;
      truncation_rel = std::sqrt(std::max(rem_sq, 0.0) / total_sq);
      break;
    }
    if (cand == limit) {
      truncation_rel = std::sqrt(std::max(rem_sq, 0.0) / total_sq);
    }
  }

  const int32_t k32 = static_cast<int32_t>(keep);
  const std::size_t ku = static_cast<std::size_t>(keep);
  std::vector<Scalar> b_keep(rk * ku, Traits::zero());
  std::vector<Scalar> v_keep_conj(rk * ku, Traits::zero());
  for (std::size_t j = 0; j < ku; ++j) {
    const int32_t src_col = sv_order[j];
    for (int32_t i = 0; i < r32; ++i) {
      b_keep[col_major_idx(i, static_cast<int32_t>(j), r32)] =
          b_core[col_major_idx(i, src_col, r32)];
      v_keep_conj[col_major_idx(i, static_cast<int32_t>(j), r32)] =
          Traits::conj(v_core[col_major_idx(i, src_col, r32)]);
    }
  }

  std::vector<Scalar> left_col(m * ku, Traits::zero());
  std::vector<Scalar> right_col(n * ku, Traits::zero());
  phx::compute::blas::gemm('N', 'N', m32, k32, r32, Traits::one(), q_u.data(), m32, b_keep.data(),
                           r32, Traits::zero(), left_col.data(), m32);
  phx::compute::blas::gemm('N', 'N', n32, k32, r32, Traits::one(), q_v.data(), n32,
                           v_keep_conj.data(), r32, Traits::zero(), right_col.data(), n32);

  result->rank = keep;
  result->left_factor.resize(m * ku * Traits::kStride);
  result->right_factor.resize(n * ku * Traits::kStride);
  result->singular_values.assign(sv_sorted.begin(),
                                 sv_sorted.begin() + static_cast<std::ptrdiff_t>(ku));
  for (std::size_t j = 0; j < ku; ++j) {
    for (std::size_t i = 0; i < m; ++i) {
      Traits::write(result->left_factor.data(), i * ku + j, left_col[j * m + i]);
    }
    for (std::size_t i = 0; i < n; ++i) {
      Traits::write(result->right_factor.data(), i * ku + j, right_col[j * n + i]);
    }
  }
  summary.rank = keep;
  summary.estimated_relative_error = estimated_rel_err + truncation_rel;
  summary.converged = converged ? 1 : 0;
  return PHX_COMPUTE_OK;
}

// =========================================== Extended Sparse CSR/COO Assembly

template <class Scalar>
struct CooEntry {
  int32_t row = 0;
  int32_t col = 0;
  Scalar val{};
};

template <class Scalar>
inline bool keep_entry(int32_t row, int32_t col, const Scalar& val, double drop_tol) noexcept {
  using Traits = AcaTraits<Scalar>;
  if (Traits::is_zero(val)) return false;
  if (drop_tol > 0.0 && row != col && Traits::abs_val(val) < drop_tol) return false;
  return true;
}

template <class Scalar>
void bucket_merge_coo_to_csr(int64_t num_rows, const std::vector<CooEntry<Scalar>>& entries,
                             phx_h2_extended_sparse_result& out) {
  using Traits = AcaTraits<Scalar>;
  const std::size_t nr = static_cast<std::size_t>(num_rows);
  out.extended_size = num_rows;
  out.is_complex = Traits::kIsComplex ? 1 : 0;
  out.indptr.assign(nr + 1, 0);

  if (entries.empty()) {
    out.nnz = 0;
    out.rows.clear();
    out.cols.clear();
    out.vals.clear();
    return;
  }

  std::vector<std::size_t> row_counts(nr, 0);
  for (const auto& e : entries) {
    ++row_counts[static_cast<std::size_t>(e.row)];
  }
  std::vector<std::size_t> row_offsets(nr + 1, 0);
  for (std::size_t r = 0; r < nr; ++r) {
    row_offsets[r + 1] = row_offsets[r] + row_counts[r];
  }

  // Stable scatter by row preserves exact insertion order within each row.
  std::vector<CooEntry<Scalar>> bucketed(entries.size());
  std::vector<std::size_t> cursors = row_offsets;
  for (const auto& e : entries) {
    const std::size_t r = static_cast<std::size_t>(e.row);
    bucketed[cursors[r]++] = e;
  }

  out.rows.reserve(entries.size());
  out.cols.reserve(entries.size());
  out.vals.reserve(entries.size() * Traits::kStride);

  int64_t total_nnz = 0;
  for (std::size_t r = 0; r < nr; ++r) {
    const std::size_t start = row_offsets[r];
    const std::size_t stop = row_offsets[r + 1];
    if (start < stop) {
      std::stable_sort(
          bucketed.begin() + static_cast<std::ptrdiff_t>(start),
          bucketed.begin() + static_cast<std::ptrdiff_t>(stop),
          [](const CooEntry<Scalar>& a, const CooEntry<Scalar>& b) { return a.col < b.col; });
      std::size_t pos = start;
      while (pos < stop) {
        const int32_t col = bucketed[pos].col;
        Scalar acc = bucketed[pos].val;
        ++pos;
        while (pos < stop && bucketed[pos].col == col) {
          acc += bucketed[pos].val;
          ++pos;
        }
        out.rows.push_back(static_cast<int32_t>(r));
        out.cols.push_back(col);
        if constexpr (!Traits::kIsComplex) {
          out.vals.push_back(acc);
        } else {
          out.vals.push_back(acc.real());
          out.vals.push_back(acc.imag());
        }
        ++total_nnz;
      }
    }
    out.indptr[r + 1] = total_nnz;
  }
  out.nnz = total_nnz;
}

template <class Scalar>
int32_t assemble_extended_sparse_impl(
    int64_t extended_size, int64_t n_dof, int32_t channels, double total_shift_re,
    double total_shift_im, double entry_drop_tolerance, int64_t num_near,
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
    phx_h2_extended_sparse_result& out) {
  using Traits = AcaTraits<Scalar>;
  const int32_t ext32 = static_cast<int32_t>(extended_size);
  const int32_t ch = channels;

  auto valid_idx = [ext32](int32_t idx) noexcept -> bool { return idx >= 0 && idx < ext32; };

  std::vector<CooEntry<Scalar>> entries;
  {
    std::size_t reserve_cap = 0;
    if (phx::compute::checked_mul_size(static_cast<std::size_t>(extended_size), std::size_t{4},
                                       reserve_cap)) {
      entries.reserve(reserve_cap);
    }
  }

  // 1. Near blocks.
  for (int64_t b = 0; b < num_near; ++b) {
    const int64_t r0 = near_row_offsets[b];
    const int64_t r1 = near_row_offsets[b + 1];
    const int64_t c0 = near_col_offsets[b];
    const int64_t c1 = near_col_offsets[b + 1];
    const int64_t v0 = near_val_offsets[b];
    const int64_t v1 = near_val_offsets[b + 1];
    if (r0 < 0 || r1 < r0 || c0 < 0 || c1 < c0 || v0 < 0 || v1 < v0) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    const int64_t m = r1 - r0;
    const int64_t n = c1 - c0;
    std::size_t mn_sz = 0;
    if (!phx::compute::checked_mul_size(static_cast<std::size_t>(m), static_cast<std::size_t>(n),
                                        mn_sz) ||
        static_cast<int64_t>(mn_sz) != v1 - v0) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if ((m > 0 && near_rows == nullptr) || (n > 0 && near_cols == nullptr) ||
        (mn_sz > 0 && near_vals == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    for (int64_t i = 0; i < m; ++i) {
      const int32_t row = near_rows[r0 + i];
      if (!valid_idx(row)) return PHX_COMPUTE_INDEX_RANGE_ERROR;
      for (int64_t j = 0; j < n; ++j) {
        const int32_t col = near_cols[c0 + j];
        if (!valid_idx(col)) return PHX_COMPUTE_INDEX_RANGE_ERROR;
        const Scalar val = Traits::read(near_vals, static_cast<std::size_t>(v0 + i * n + j));
        if (!Traits::is_finite(val)) return PHX_COMPUTE_NONFINITE_INPUT;
        if (keep_entry(row, col, val, entry_drop_tolerance)) {
          entries.push_back({row, col, val});
        }
      }
    }
  }

  // 2. Physical diagonal shift (unconditional, matching _h2_preconditioners.py).
  Scalar shift_val{};
  if constexpr (!Traits::kIsComplex) {
    shift_val = total_shift_re;
  } else {
    shift_val = {total_shift_re, total_shift_im};
  }
  for (int64_t i = 0; i < n_dof; ++i) {
    const int32_t d = static_cast<int32_t>(i);
    entries.push_back({d, d, shift_val});
  }

  // 3. Auxiliary identity diagonal on [n_dof, extended_size).
  for (int64_t i = n_dof; i < extended_size; ++i) {
    const int32_t d = static_cast<int32_t>(i);
    entries.push_back({d, d, Traits::one()});
  }

  // 4. Active leaf Q lifts (+Q and -Q^T).
  for (int64_t idx = 0; idx < num_active_leaves; ++idx) {
    const int64_t d0 = leaf_dof_offsets[idx];
    const int64_t d1 = leaf_dof_offsets[idx + 1];
    const int64_t q0 = leaf_q_offsets[idx];
    const int64_t q1 = leaf_q_offsets[idx + 1];
    const int32_t rank = leaf_ranks[idx];
    const int32_t l_start = leaf_l_starts[idx];
    const int32_t m_start = leaf_m_starts[idx];
    if (d0 < 0 || d1 < d0 || q0 < 0 || q1 < q0 || rank < 0) return PHX_COMPUTE_INVALID_ARGUMENT;
    const int64_t dof_count = d1 - d0;
    if (dof_count % ch != 0) return PHX_COMPUTE_INVALID_ARGUMENT;
    const int64_t m_pts = dof_count / ch;
    std::size_t q_span = 0;
    if (!phx::compute::checked_mul_size(static_cast<std::size_t>(m_pts),
                                        static_cast<std::size_t>(rank), q_span) ||
        static_cast<int64_t>(q_span) != q1 - q0) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if ((dof_count > 0 && leaf_dofs == nullptr) || (q_span > 0 && leaf_q == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (l_start < 0 || m_start < 0 ||
        static_cast<int64_t>(l_start) + static_cast<int64_t>(rank) * static_cast<int64_t>(ch) >
            extended_size ||
        static_cast<int64_t>(m_start) + static_cast<int64_t>(rank) * static_cast<int64_t>(ch) >
            extended_size) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }

    // +Q_lift: rows = dofs, cols = l_start..l_start + rank*ch
    for (int64_t i = 0; i < m_pts; ++i) {
      for (int32_t c = 0; c < ch; ++c) {
        const int32_t row = leaf_dofs[d0 + i * ch + c];
        if (!valid_idx(row)) return PHX_COMPUTE_INDEX_RANGE_ERROR;
        for (int32_t r = 0; r < rank; ++r) {
          const double qv = leaf_q[q0 + i * rank + r];
          if (!std::isfinite(qv)) return PHX_COMPUTE_NONFINITE_INPUT;
          const Scalar val = Traits::from_real(qv);
          const int32_t col = l_start + r * ch + c;
          if (keep_entry(row, col, val, entry_drop_tolerance)) {
            entries.push_back({row, col, val});
          }
        }
      }
    }
    // -Q_lift^T: rows = m_start..m_start + rank*ch, cols = dofs
    for (int32_t r = 0; r < rank; ++r) {
      for (int32_t c = 0; c < ch; ++c) {
        const int32_t row = m_start + r * ch + c;
        for (int64_t i = 0; i < m_pts; ++i) {
          const double qv = -leaf_q[q0 + i * rank + r];
          const Scalar val = Traits::from_real(qv);
          const int32_t col = leaf_dofs[d0 + i * ch + c];
          if (keep_entry(row, col, val, entry_drop_tolerance)) {
            entries.push_back({row, col, val});
          }
        }
      }
    }
  }

  // 5. Active child-to-parent transfer lifts (-T^T and -T).
  for (int64_t idx = 0; idx < num_transfers; ++idx) {
    const int32_t m_c = transfer_m_c[idx];
    const int32_t l_c = transfer_l_c[idx];
    const int32_t m_p = transfer_m_p[idx];
    const int32_t l_p = transfer_l_p[idx];
    const int32_t r_c = transfer_r_c[idx];
    const int32_t r_p = transfer_r_p[idx];
    const int64_t t0 = transfer_t_offsets[idx];
    const int64_t t1 = transfer_t_offsets[idx + 1];
    std::size_t t_span = 0;
    if (r_c < 0 || r_p < 0 || t0 < 0 || t1 < t0 ||
        !phx::compute::checked_mul_size(static_cast<std::size_t>(r_c),
                                        static_cast<std::size_t>(r_p), t_span) ||
        static_cast<int64_t>(t_span) != t1 - t0) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (t_span > 0 && transfer_t == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (m_c < 0 || l_c < 0 || m_p < 0 || l_p < 0 ||
        static_cast<int64_t>(m_c) + static_cast<int64_t>(r_c) * static_cast<int64_t>(ch) >
            extended_size ||
        static_cast<int64_t>(l_c) + static_cast<int64_t>(r_c) * static_cast<int64_t>(ch) >
            extended_size ||
        static_cast<int64_t>(m_p) + static_cast<int64_t>(r_p) * static_cast<int64_t>(ch) >
            extended_size ||
        static_cast<int64_t>(l_p) + static_cast<int64_t>(r_p) * static_cast<int64_t>(ch) >
            extended_size) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    // -T_lift^T: (m_p, m_c)
    for (int32_t rp = 0; rp < r_p; ++rp) {
      for (int32_t c = 0; c < ch; ++c) {
        const int32_t row = m_p + rp * ch + c;
        for (int32_t rc = 0; rc < r_c; ++rc) {
          const double tv = transfer_t[t0 + static_cast<int64_t>(rc) * r_p + rp];
          if (!std::isfinite(tv)) return PHX_COMPUTE_NONFINITE_INPUT;
          const Scalar val = Traits::from_real(-tv);
          const int32_t col = m_c + rc * ch + c;
          if (keep_entry(row, col, val, entry_drop_tolerance)) {
            entries.push_back({row, col, val});
          }
        }
      }
    }
    // -T_lift: (l_c, l_p)
    for (int32_t rc = 0; rc < r_c; ++rc) {
      for (int32_t c = 0; c < ch; ++c) {
        const int32_t row = l_c + rc * ch + c;
        for (int32_t rp = 0; rp < r_p; ++rp) {
          const double tv = transfer_t[t0 + static_cast<int64_t>(rc) * r_p + rp];
          const Scalar val = Traits::from_real(-tv);
          const int32_t col = l_p + rp * ch + c;
          if (keep_entry(row, col, val, entry_drop_tolerance)) {
            entries.push_back({row, col, val});
          }
        }
      }
    }
  }

  // 6. M2L orthogonalized couplings: c_orth[a, o, l, j] = sum_{k, b} r_t[a, k] * c[k, o, b, j] *
  // r_s[l, b].
  if (num_m2l > 0) {
    if (k_nodes <= 0) return PHX_COMPUTE_INVALID_ARGUMENT;
    const std::size_t kn = static_cast<std::size_t>(k_nodes);
    const std::size_t chu = static_cast<std::size_t>(ch);
    std::size_t kc = 0;
    std::size_t m2l_block_elems = 0;
    if (!phx::compute::checked_mul_size(kn, chu, kc) ||
        !phx::compute::checked_mul_size(kc, kc, m2l_block_elems) ||
        !addressable_factors({num_m2l, static_cast<int64_t>(kc), static_cast<int64_t>(kc)},
                             sizeof(double) * Traits::kStride)) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    std::vector<Scalar> tmp;
    for (int64_t idx = 0; idx < num_m2l; ++idx) {
      const int32_t l_start = m2l_l_starts[idx];
      const int32_t m_start = m2l_m_starts[idx];
      const int32_t r_t = m2l_r_t[idx];
      const int32_t r_s = m2l_r_s[idx];
      const int64_t rt0 = m2l_rt_offsets[idx];
      const int64_t rt1 = m2l_rt_offsets[idx + 1];
      const int64_t rs0 = m2l_rs_offsets[idx];
      const int64_t rs1 = m2l_rs_offsets[idx + 1];
      std::size_t rt_span = 0;
      std::size_t rs_span = 0;
      if (r_t < 0 || r_s < 0 || rt0 < 0 || rt1 < rt0 || rs0 < 0 || rs1 < rs0 ||
          !phx::compute::checked_mul_size(static_cast<std::size_t>(r_t), kn, rt_span) ||
          !phx::compute::checked_mul_size(static_cast<std::size_t>(r_s), kn, rs_span) ||
          static_cast<int64_t>(rt_span) != rt1 - rt0 ||
          static_cast<int64_t>(rs_span) != rs1 - rs0) {
        return PHX_COMPUTE_INVALID_ARGUMENT;
      }
      if ((rt_span > 0 && m2l_rt == nullptr) || (rs_span > 0 && m2l_rs == nullptr)) {
        return PHX_COMPUTE_INVALID_ARGUMENT;
      }
      if (l_start < 0 || m_start < 0 ||
          static_cast<int64_t>(l_start) + static_cast<int64_t>(r_t) * static_cast<int64_t>(ch) >
              extended_size ||
          static_cast<int64_t>(m_start) + static_cast<int64_t>(r_s) * static_cast<int64_t>(ch) >
              extended_size) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
      const double* rt_ptr = (rt_span > 0) ? (m2l_rt + rt0) : nullptr;
      const double* rs_ptr = (rs_span > 0) ? (m2l_rs + rs0) : nullptr;
      const std::size_t c_base = static_cast<std::size_t>(idx) * m2l_block_elems;
      // Validate finiteness of rt, rs, and full M2L coupling block before skipping zeros.
      for (std::size_t i = 0; i < rt_span; ++i) {
        if (!std::isfinite(rt_ptr[i])) return PHX_COMPUTE_NONFINITE_INPUT;
      }
      for (std::size_t i = 0; i < rs_span; ++i) {
        if (!std::isfinite(rs_ptr[i])) return PHX_COMPUTE_NONFINITE_INPUT;
      }
      for (std::size_t i = 0; i < m2l_block_elems; ++i) {
        if (!Traits::is_finite(Traits::read(m2l_c, c_base + i))) {
          return PHX_COMPUTE_NONFINITE_INPUT;
        }
      }
      const std::size_t rtu = static_cast<std::size_t>(r_t);
      const std::size_t rsu = static_cast<std::size_t>(r_s);
      if (rtu == 0 || rsu == 0) continue;

      std::size_t tmp_size = 0;
      if (!phx::compute::checked_mul_size(rtu, chu, tmp_size) ||
          !phx::compute::checked_mul_size(tmp_size, kc, tmp_size)) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
      // Stage 1: tmp[a, o, b, j] = sum_k rt[a, k] * c[(k*ch + o) * kc + (b*ch + j)]
      tmp.assign(tmp_size, Traits::zero());
      for (std::size_t a = 0; a < rtu; ++a) {
        const double* rt_row = rt_ptr + a * kn;
        for (std::size_t k = 0; k < kn; ++k) {
          const double r_ak = rt_row[k];
          if (r_ak == 0.0) continue;
          const Scalar s_ak = Traits::from_real(r_ak);
          for (std::size_t o = 0; o < chu; ++o) {
            const std::size_t c_row = c_base + (k * chu + o) * kc;
            Scalar* dst = tmp.data() + (a * chu + o) * kc;
            for (std::size_t col_bj = 0; col_bj < kc; ++col_bj) {
              const Scalar cv = Traits::read(m2l_c, c_row + col_bj);
              dst[col_bj] += s_ak * cv;
            }
          }
        }
      }

      // Stage 2: out[a, o, l, j] = sum_b tmp[a, o, b, j] * rs[l, b]; emit -out.
      for (std::size_t a = 0; a < rtu; ++a) {
        for (std::size_t o = 0; o < chu; ++o) {
          const int32_t row = l_start + static_cast<int32_t>(a * chu + o);
          const Scalar* t_row = tmp.data() + (a * chu + o) * kc;
          for (std::size_t l = 0; l < rsu; ++l) {
            const double* rs_row = rs_ptr + l * kn;
            for (std::size_t j = 0; j < chu; ++j) {
              Scalar acc = Traits::zero();
              for (std::size_t b = 0; b < kn; ++b) {
                const double r_lb = rs_row[b];
                acc += t_row[b * chu + j] * Traits::from_real(r_lb);
              }
              const Scalar neg_acc = Traits::zero() - acc;
              if (!Traits::is_finite(neg_acc)) return PHX_COMPUTE_NONFINITE_INPUT;
              const int32_t col = m_start + static_cast<int32_t>(l * chu + j);
              if (keep_entry(row, col, neg_acc, entry_drop_tolerance)) {
                entries.push_back({row, col, neg_acc});
              }
            }
          }
        }
      }
    }
  }

  bucket_merge_coo_to_csr(extended_size, entries, out);
  return PHX_COMPUTE_OK;
}

}  // namespace

extern "C" {

PHX_COMPUTE_API int32_t phx_compute_h2_kdtree_build(
    int64_t num_points, int32_t dim, const double* points, int64_t quad_points_per_item,
    const double* regular_points, int32_t leaf_size, int32_t maximum_depth,
    phx_h2_kdtree_summary* out_summary, phx_h2_kdtree_result** out_result) {
  return phx::compute::guarded([&]() -> int32_t {
    if (out_summary == nullptr || out_result == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    *out_result = nullptr;
    *out_summary = phx_h2_kdtree_summary{};
    if (num_points <= 0 || dim <= 0 || points == nullptr || leaf_size <= 0 || maximum_depth < 0 ||
        quad_points_per_item < 0) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if ((regular_points != nullptr && quad_points_per_item <= 0) ||
        (regular_points == nullptr && quad_points_per_item > 0)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_points > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        !phx::compute::addressable(num_points, dim, sizeof(double))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    const std::size_t n = static_cast<std::size_t>(num_points);
    const std::size_t d = static_cast<std::size_t>(dim);
    for (std::size_t i = 0; i < n * d; ++i) {
      if (!std::isfinite(points[i])) return PHX_COMPUTE_NONFINITE_INPUT;
    }
    if (regular_points != nullptr) {
      std::size_t q_stride = 0;
      std::size_t q_total = 0;
      if (!phx::compute::checked_mul_size(static_cast<std::size_t>(quad_points_per_item), d,
                                          q_stride) ||
          !phx::compute::checked_mul_size(n, q_stride, q_total) ||
          !addressable_factors({num_points, quad_points_per_item, dim}, sizeof(double))) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
      for (std::size_t i = 0; i < q_total; ++i) {
        if (!std::isfinite(regular_points[i])) return PHX_COMPUTE_NONFINITE_INPUT;
      }
    }

    auto res = std::make_unique<phx_h2_kdtree_result>();
    res->point_count = num_points;
    res->dim = dim;
    res->permutation.resize(n);
    std::iota(res->permutation.begin(), res->permutation.end(), 0);

    KdBuildContext ctx;
    ctx.points = points;
    ctx.regular_points = regular_points;
    ctx.quad_points_per_item = quad_points_per_item;
    ctx.dim = dim;
    ctx.leaf_size = leaf_size;
    ctx.maximum_depth = maximum_depth;
    ctx.out = res.get();

    const int32_t root = build_kdtree_recursive(ctx, 0, num_points, 0, -1);
    if (ctx.depth_exceeded || root < 0) {
      return PHX_COMPUTE_CAPACITY_EXCEEDED;
    }
    res->root_index = root;
    res->cluster_count = static_cast<int64_t>(res->index_offsets.size());

    out_summary->cluster_count = res->cluster_count;
    out_summary->point_count = res->point_count;
    out_summary->dim = res->dim;
    out_summary->max_depth = res->max_depth;
    out_summary->root_index = res->root_index;
    *out_result = res.release();
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_h2_kdtree_copy(
    const phx_h2_kdtree_result* result, int32_t* out_permutation, int64_t* out_index_offsets,
    int64_t* out_index_counts, double* out_centers, double* out_lower, double* out_upper,
    double* out_diameters, double* out_basis_scales, int32_t* out_depths, int32_t* out_parents,
    int32_t* out_left_children, int32_t* out_right_children) {
  return phx::compute::guarded([&]() -> int32_t {
    if (result == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (out_permutation != nullptr) {
      phx::compute::copy_output_bank(result->permutation, out_permutation);
    }
    if (out_index_offsets != nullptr) {
      phx::compute::copy_output_bank(result->index_offsets, out_index_offsets);
    }
    if (out_index_counts != nullptr) {
      phx::compute::copy_output_bank(result->index_counts, out_index_counts);
    }
    if (out_centers != nullptr) phx::compute::copy_output_bank(result->centers, out_centers);
    if (out_lower != nullptr) phx::compute::copy_output_bank(result->lower, out_lower);
    if (out_upper != nullptr) phx::compute::copy_output_bank(result->upper, out_upper);
    if (out_diameters != nullptr) phx::compute::copy_output_bank(result->diameters, out_diameters);
    if (out_basis_scales != nullptr) {
      phx::compute::copy_output_bank(result->basis_scales, out_basis_scales);
    }
    if (out_depths != nullptr) phx::compute::copy_output_bank(result->depths, out_depths);
    if (out_parents != nullptr) phx::compute::copy_output_bank(result->parents, out_parents);
    if (out_left_children != nullptr) {
      phx::compute::copy_output_bank(result->left_children, out_left_children);
    }
    if (out_right_children != nullptr) {
      phx::compute::copy_output_bank(result->right_children, out_right_children);
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API void phx_compute_h2_kdtree_free(phx_h2_kdtree_result* result) { delete result; }

PHX_COMPUTE_API int32_t phx_compute_h2_block_partition(
    int32_t dim, int32_t admissibility_kind, double admissibility, int64_t maximum_blocks,
    int64_t target_cluster_count, int32_t target_root, const double* target_centers,
    const double* target_lower, const double* target_upper, const double* target_diameters,
    const int64_t* target_child_offsets, const int32_t* target_children,
    int64_t source_cluster_count, int32_t source_root, const double* source_centers,
    const double* source_lower, const double* source_upper, const double* source_diameters,
    const int64_t* source_child_offsets, const int32_t* source_children,
    phx_h2_block_partition_summary* out_summary, phx_h2_block_partition_result** out_result) {
  return phx::compute::guarded([&]() -> int32_t {
    if (out_summary == nullptr || out_result == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    *out_result = nullptr;
    *out_summary = phx_h2_block_partition_summary{};

    if (dim <= 0 || maximum_blocks <= 0 || target_cluster_count <= 0 || source_cluster_count <= 0) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (admissibility_kind != PHX_H2_ADMISSIBILITY_SPHERE &&
        admissibility_kind != PHX_H2_ADMISSIBILITY_BOX) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!std::isfinite(admissibility)) return PHX_COMPUTE_NONFINITE_INPUT;
    if (admissibility <= 0.0) return PHX_COMPUTE_RANGE_ERROR;
    if (target_cluster_count > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        source_cluster_count > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        !phx::compute::addressable(target_cluster_count, dim, sizeof(double)) ||
        !phx::compute::addressable(source_cluster_count, dim, sizeof(double))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (target_root < 0 || static_cast<int64_t>(target_root) >= target_cluster_count ||
        source_root < 0 || static_cast<int64_t>(source_root) >= source_cluster_count) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (target_diameters == nullptr || source_diameters == nullptr ||
        target_child_offsets == nullptr || source_child_offsets == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (admissibility_kind == PHX_H2_ADMISSIBILITY_SPHERE) {
      if (target_centers == nullptr || source_centers == nullptr) {
        return PHX_COMPUTE_INVALID_ARGUMENT;
      }
    } else {
      if (target_lower == nullptr || target_upper == nullptr || source_lower == nullptr ||
          source_upper == nullptr) {
        return PHX_COMPUTE_INVALID_ARGUMENT;
      }
    }

    auto validate_tree = [](int64_t count, const int64_t* offsets,
                            const int32_t* children) noexcept -> int32_t {
      if (offsets[0] != 0) return PHX_COMPUTE_INVALID_ARGUMENT;
      for (int64_t i = 0; i < count; ++i) {
        if (offsets[i + 1] < offsets[i]) return PHX_COMPUTE_INVALID_ARGUMENT;
      }
      const int64_t total = offsets[count];
      if (!phx::compute::addressable(total, 1, sizeof(int32_t))) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
      if (total > 0 && children == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
      for (int64_t k = 0; k < total; ++k) {
        const int32_t c = children[k];
        if (c < 0 || static_cast<int64_t>(c) >= count) return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
      return PHX_COMPUTE_OK;
    };
    const int32_t tv = validate_tree(target_cluster_count, target_child_offsets, target_children);
    if (tv != PHX_COMPUTE_OK) return tv;
    const int32_t sv = validate_tree(source_cluster_count, source_child_offsets, source_children);
    if (sv != PHX_COMPUTE_OK) return sv;

    const auto all_finite = [](const double* arr, int64_t count) noexcept -> bool {
      for (int64_t i = 0; i < count; ++i) {
        if (!std::isfinite(arr[i])) return false;
      }
      return true;
    };
    for (int64_t i = 0; i < target_cluster_count; ++i) {
      if (!std::isfinite(target_diameters[i])) return PHX_COMPUTE_NONFINITE_INPUT;
      if (target_diameters[i] < 0.0) return PHX_COMPUTE_RANGE_ERROR;
    }
    for (int64_t i = 0; i < source_cluster_count; ++i) {
      if (!std::isfinite(source_diameters[i])) return PHX_COMPUTE_NONFINITE_INPUT;
      if (source_diameters[i] < 0.0) return PHX_COMPUTE_RANGE_ERROR;
    }
    const int64_t t_coords = target_cluster_count * static_cast<int64_t>(dim);
    const int64_t s_coords = source_cluster_count * static_cast<int64_t>(dim);
    if (admissibility_kind == PHX_H2_ADMISSIBILITY_SPHERE) {
      if (!all_finite(target_centers, t_coords) || !all_finite(source_centers, s_coords)) {
        return PHX_COMPUTE_NONFINITE_INPUT;
      }
    } else {
      if (!all_finite(target_lower, t_coords) || !all_finite(target_upper, t_coords) ||
          !all_finite(source_lower, s_coords) || !all_finite(source_upper, s_coords)) {
        return PHX_COMPUTE_NONFINITE_INPUT;
      }
    }

    auto res = std::make_unique<phx_h2_block_partition_result>();
    BlockPartitionCtx ctx;
    ctx.dim = dim;
    ctx.kind = admissibility_kind;
    ctx.eta = admissibility;
    ctx.max_blocks = maximum_blocks;
    ctx.max_recursion_depth = target_cluster_count + source_cluster_count + 4;
    ctx.t_centers = target_centers;
    ctx.t_lower = target_lower;
    ctx.t_upper = target_upper;
    ctx.t_diam = target_diameters;
    ctx.t_child_offsets = target_child_offsets;
    ctx.t_children = target_children;
    ctx.s_centers = source_centers;
    ctx.s_lower = source_lower;
    ctx.s_upper = source_upper;
    ctx.s_diam = source_diameters;
    ctx.s_child_offsets = source_child_offsets;
    ctx.s_children = source_children;
    ctx.out = res.get();

    ctx.visit(target_root, source_root, 0);
    if (ctx.status != PHX_COMPUTE_OK) return ctx.status;

    out_summary->far_count = static_cast<int64_t>(res->far_targets.size());
    out_summary->near_count = static_cast<int64_t>(res->near_targets.size());
    *out_result = res.release();
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_h2_block_partition_copy(
    const phx_h2_block_partition_result* result, int32_t* out_far_targets, int32_t* out_far_sources,
    int32_t* out_near_targets, int32_t* out_near_sources) {
  return phx::compute::guarded([&]() -> int32_t {
    if (result == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (out_far_targets != nullptr) {
      phx::compute::copy_output_bank(result->far_targets, out_far_targets);
    }
    if (out_far_sources != nullptr) {
      phx::compute::copy_output_bank(result->far_sources, out_far_sources);
    }
    if (out_near_targets != nullptr) {
      phx::compute::copy_output_bank(result->near_targets, out_near_targets);
    }
    if (out_near_sources != nullptr) {
      phx::compute::copy_output_bank(result->near_sources, out_near_sources);
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API void phx_compute_h2_block_partition_free(phx_h2_block_partition_result* result) {
  delete result;
}

PHX_COMPUTE_API int32_t phx_compute_h2_chebyshev_pack(
    int32_t dim, int32_t order, int64_t point_count, const double* points, int64_t cluster_count,
    const double* cluster_lower, const double* cluster_upper, int64_t leaf_count,
    int64_t max_leaf_size, const int32_t* leaf_cluster_ids, const int32_t* leaf_sizes,
    const int32_t* leaf_point_indices, int64_t edge_count, const int32_t* edge_children,
    const int32_t* edge_parents, double* out_leaf_bases, double* out_edge_transfers) {
  return phx::compute::guarded([&]() -> int32_t {
    if ((dim < 1 || dim > 3) || order <= 0 || point_count <= 0 || cluster_count <= 0 ||
        leaf_count < 0 || max_leaf_size < 0 || edge_count < 0) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (points == nullptr || cluster_lower == nullptr || cluster_upper == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (leaf_count > 0 && (leaf_cluster_ids == nullptr || leaf_sizes == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (leaf_count > 0 && max_leaf_size > 0 &&
        (leaf_point_indices == nullptr || out_leaf_bases == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (edge_count > 0 &&
        (edge_children == nullptr || edge_parents == nullptr || out_edge_transfers == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }

    std::size_t kn = 1;
    for (int32_t d = 0; d < dim; ++d) {
      if (!phx::compute::checked_mul_size(kn, static_cast<std::size_t>(order), kn)) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
    }
    if (kn > static_cast<std::size_t>(std::numeric_limits<int64_t>::max())) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    const int64_t k_nodes = static_cast<int64_t>(kn);
    if (!phx::compute::addressable(point_count, dim, sizeof(double)) ||
        !phx::compute::addressable(cluster_count, dim, sizeof(double)) ||
        !addressable_factors({leaf_count, max_leaf_size}, sizeof(int32_t)) ||
        !addressable_factors({leaf_count, max_leaf_size, k_nodes}, sizeof(double)) ||
        !addressable_factors({edge_count, k_nodes, k_nodes}, sizeof(double))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    const std::size_t du = static_cast<std::size_t>(dim);
    const std::size_t ord = static_cast<std::size_t>(order);
    for (std::size_t i = 0; i < static_cast<std::size_t>(point_count) * du; ++i) {
      if (!std::isfinite(points[i])) return PHX_COMPUTE_NONFINITE_INPUT;
    }
    for (std::size_t i = 0; i < static_cast<std::size_t>(cluster_count) * du; ++i) {
      if (!std::isfinite(cluster_lower[i]) || !std::isfinite(cluster_upper[i])) {
        return PHX_COMPUTE_NONFINITE_INPUT;
      }
    }
    if (leaf_count > 0 && max_leaf_size == 0) {
      for (int64_t pos = 0; pos < leaf_count; ++pos) {
        const int32_t cid = leaf_cluster_ids[pos];
        const int32_t m = leaf_sizes[pos];
        if (cid < 0 || static_cast<int64_t>(cid) >= cluster_count || m != 0) {
          return PHX_COMPUTE_INDEX_RANGE_ERROR;
        }
      }
    }

    std::vector<double> nodes_1d;
    std::vector<double> weights_1d;
    build_chebyshev_1d_tables(order, nodes_1d, weights_1d);

    std::vector<double> cheb_row;
    std::vector<double> axis_coords;
    std::vector<double> axis_mat;
    std::vector<double> basis_cur;
    std::vector<double> basis_next;

    // 1. Leaf tensor-product Lagrange bases.
    if (leaf_count > 0 && max_leaf_size > 0) {
      const std::size_t leaf_stride = static_cast<std::size_t>(max_leaf_size) * kn;
      std::fill(out_leaf_bases, out_leaf_bases + static_cast<std::size_t>(leaf_count) * leaf_stride,
                0.0);
      for (int64_t pos = 0; pos < leaf_count; ++pos) {
        const int32_t cid = leaf_cluster_ids[pos];
        const int32_t m = leaf_sizes[pos];
        if (cid < 0 || static_cast<int64_t>(cid) >= cluster_count || m < 0 ||
            static_cast<int64_t>(m) > max_leaf_size) {
          return PHX_COMPUTE_INDEX_RANGE_ERROR;
        }
        if (m == 0) continue;
        const std::size_t mu = static_cast<std::size_t>(m);
        const double* lo = cluster_lower + static_cast<std::size_t>(cid) * du;
        const double* hi = cluster_upper + static_cast<std::size_t>(cid) * du;
        const int32_t* pt_ids = leaf_point_indices + static_cast<std::size_t>(pos) *
                                                         static_cast<std::size_t>(max_leaf_size);

        axis_coords.resize(mu);
        basis_cur.assign(mu, 1.0);
        std::size_t cur_cols = 1;
        for (std::size_t d = 0; d < du; ++d) {
          const double center = 0.5 * (lo[d] + hi[d]);
          const double half = 0.5 * (hi[d] - lo[d]);
          for (std::size_t i = 0; i < mu; ++i) {
            const int32_t pid = pt_ids[i];
            if (pid < 0 || static_cast<int64_t>(pid) >= point_count) {
              return PHX_COMPUTE_INDEX_RANGE_ERROR;
            }
            const double coord = points[static_cast<std::size_t>(pid) * du + d];
            axis_coords[i] = (half > 0.0) ? ((coord - center) / half) : 0.0;
          }
          eval_chebyshev_lagrange_1d(axis_coords.data(), mu, order, weights_1d, cheb_row, axis_mat);
          const std::size_t next_cols = cur_cols * ord;
          basis_next.resize(mu * next_cols);
          for (std::size_t i = 0; i < mu; ++i) {
            for (std::size_t c = 0; c < cur_cols; ++c) {
              const double bv = basis_cur[i * cur_cols + c];
              for (std::size_t j = 0; j < ord; ++j) {
                basis_next[i * next_cols + c * ord + j] = bv * axis_mat[i * ord + j];
              }
            }
          }
          basis_cur.swap(basis_next);
          cur_cols = next_cols;
        }
        double* dst = out_leaf_bases + static_cast<std::size_t>(pos) * leaf_stride;
        std::copy(basis_cur.begin(), basis_cur.end(), dst);
      }
    }

    // 2. Child-to-parent Kronecker transfer matrices.
    std::vector<double> t_cur;
    std::vector<double> t_next;
    std::vector<double> local_1d(ord);
    for (int64_t e = 0; e < edge_count; ++e) {
      const int32_t child = edge_children[e];
      const int32_t parent = edge_parents[e];
      if (child < 0 || static_cast<int64_t>(child) >= cluster_count || parent < 0 ||
          static_cast<int64_t>(parent) >= cluster_count) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
      const double* c_lo = cluster_lower + static_cast<std::size_t>(child) * du;
      const double* c_hi = cluster_upper + static_cast<std::size_t>(child) * du;
      const double* p_lo = cluster_lower + static_cast<std::size_t>(parent) * du;
      const double* p_hi = cluster_upper + static_cast<std::size_t>(parent) * du;

      t_cur.assign(1, 1.0);
      std::size_t cur_dim = 1;
      for (std::size_t d = 0; d < du; ++d) {
        const double p_center = 0.5 * (p_lo[d] + p_hi[d]);
        const double p_half = 0.5 * (p_hi[d] - p_lo[d]);
        const double c_center = 0.5 * (c_lo[d] + c_hi[d]);
        const double c_half = 0.5 * (c_hi[d] - c_lo[d]);
        for (std::size_t j = 0; j < ord; ++j) {
          const double coord = c_center + c_half * nodes_1d[j];
          local_1d[j] = (p_half > 0.0) ? ((coord - p_center) / p_half) : 0.0;
        }
        eval_chebyshev_lagrange_1d(local_1d.data(), ord, order, weights_1d, cheb_row, axis_mat);
        const std::size_t next_dim = cur_dim * ord;
        t_next.resize(next_dim * next_dim);
        for (std::size_t r0 = 0; r0 < cur_dim; ++r0) {
          for (std::size_t c0 = 0; c0 < cur_dim; ++c0) {
            const double tv = t_cur[r0 * cur_dim + c0];
            for (std::size_t r1 = 0; r1 < ord; ++r1) {
              for (std::size_t c1 = 0; c1 < ord; ++c1) {
                t_next[(r0 * ord + r1) * next_dim + (c0 * ord + c1)] = tv * axis_mat[r1 * ord + c1];
              }
            }
          }
        }
        t_cur.swap(t_next);
        cur_dim = next_dim;
      }
      double* dst = out_edge_transfers + static_cast<std::size_t>(e) * kn * kn;
      std::copy(t_cur.begin(), t_cur.end(), dst);
    }

    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_aca_partial(int64_t rows, int64_t cols, int32_t is_complex,
                                                double tolerance, int64_t maximum_rank,
                                                int32_t recompress, const double* initial_row0,
                                                phx_aca_eval_callback eval_row,
                                                phx_aca_eval_callback eval_col, void* context,
                                                phx_aca_summary* out_summary,
                                                phx_aca_result** out_result) {
  return phx::compute::guarded([&]() -> int32_t {
    if (out_summary == nullptr || out_result == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    *out_result = nullptr;
    *out_summary = phx_aca_summary{};

    if (rows <= 0 || cols <= 0 || maximum_rank <= 0 || eval_row == nullptr || eval_col == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!std::isfinite(tolerance)) return PHX_COMPUTE_NONFINITE_INPUT;
    if (tolerance <= 0.0) return PHX_COMPUTE_RANGE_ERROR;
    if (rows > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        cols > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    const int64_t rank_cap = std::min({rows, cols, maximum_rank});
    const std::size_t elem_bytes = (is_complex != 0) ? (2 * sizeof(double)) : sizeof(double);
    if (!phx::compute::addressable(rows, rank_cap, elem_bytes) ||
        !phx::compute::addressable(cols, rank_cap, elem_bytes)) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }

    auto row_fn = [&](int64_t idx, double* buf) -> int32_t { return eval_row(context, idx, buf); };
    auto col_fn = [&](int64_t idx, double* buf) -> int32_t { return eval_col(context, idx, buf); };

    auto res = std::make_unique<phx_aca_result>();
    int32_t status = PHX_COMPUTE_OK;
    if (is_complex != 0) {
      status = run_partially_pivoted_aca<std::complex<double>>(rows, cols, tolerance, maximum_rank,
                                                               recompress != 0, initial_row0,
                                                               row_fn, col_fn, *out_summary, res);
    } else {
      status =
          run_partially_pivoted_aca<double>(rows, cols, tolerance, maximum_rank, recompress != 0,
                                            initial_row0, row_fn, col_fn, *out_summary, res);
    }
    if (status != PHX_COMPUTE_OK) return status;
    *out_result = res.release();
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_aca_bem_galerkin_block(
    int64_t face_count, int64_t quad_count, const double* regular_points,
    const double* regular_weights, int64_t exception_count, const int64_t* exception_keys,
    const double* exception_values, const double* areas, int32_t strong_formulation,
    int64_t target_count, const int32_t* target_indices, int64_t source_count,
    const int32_t* source_indices, double tolerance, int64_t maximum_rank, int32_t recompress,
    phx_aca_summary* out_summary, phx_aca_result** out_result) {
  return phx::compute::guarded([&]() -> int32_t {
    if (out_summary == nullptr || out_result == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    *out_result = nullptr;
    *out_summary = phx_aca_summary{};

    if (face_count <= 0 || quad_count <= 0 || target_count <= 0 || source_count <= 0 ||
        maximum_rank <= 0 || exception_count < 0) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (regular_points == nullptr || regular_weights == nullptr || areas == nullptr ||
        target_indices == nullptr || source_indices == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (exception_count > 0 && (exception_keys == nullptr || exception_values == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!std::isfinite(tolerance)) return PHX_COMPUTE_NONFINITE_INPUT;
    if (tolerance <= 0.0) return PHX_COMPUTE_RANGE_ERROR;
    if (face_count > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        target_count > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        source_count > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        !addressable_factors({face_count, quad_count, 3}, sizeof(double)) ||
        !phx::compute::addressable(face_count, 1, sizeof(double)) ||
        !phx::compute::addressable(exception_count, 1, sizeof(int64_t))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    const int64_t rank_cap = std::min({target_count, source_count, maximum_rank});
    if (!phx::compute::addressable(target_count, rank_cap, sizeof(double)) ||
        !phx::compute::addressable(source_count, rank_cap, sizeof(double))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }

    for (int64_t i = 0; i < target_count; ++i) {
      if (target_indices[i] < 0 || static_cast<int64_t>(target_indices[i]) >= face_count) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
    }
    for (int64_t j = 0; j < source_count; ++j) {
      if (source_indices[j] < 0 || static_cast<int64_t>(source_indices[j]) >= face_count) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
    }
    for (int64_t i = 0; i < face_count; ++i) {
      if (!std::isfinite(areas[i])) return PHX_COMPUTE_NONFINITE_INPUT;
      if (strong_formulation != 0 && !(areas[i] > 0.0)) return PHX_COMPUTE_RANGE_ERROR;
    }
    const std::size_t q = static_cast<std::size_t>(quad_count);
    const std::size_t fq = static_cast<std::size_t>(face_count) * q;
    for (std::size_t i = 0; i < fq * 3; ++i) {
      if (!std::isfinite(regular_points[i])) return PHX_COMPUTE_NONFINITE_INPUT;
    }
    for (std::size_t i = 0; i < fq; ++i) {
      if (!std::isfinite(regular_weights[i])) return PHX_COMPUTE_NONFINITE_INPUT;
    }
    for (int64_t i = 0; i < exception_count; ++i) {
      if (!std::isfinite(exception_values[i])) return PHX_COMPUTE_NONFINITE_INPUT;
      if (i > 0 && exception_keys[i] < exception_keys[i - 1]) {
        return PHX_COMPUTE_INVALID_ARGUMENT;
      }
    }
    const auto lookup_exception = [&](int64_t key, double& out_val) noexcept -> bool {
      if (exception_count == 0) return false;
      const int64_t* begin = exception_keys;
      const int64_t* end = exception_keys + exception_count;
      const int64_t* it = std::lower_bound(begin, end, key);
      if (it != end && *it == key) {
        out_val = exception_values[it - begin];
        return true;
      }
      return false;
    };

    const auto eval_pair = [&](int32_t t_face, int32_t s_face,
                               double& out_val) noexcept -> int32_t {
      const int64_t key = static_cast<int64_t>(t_face) * face_count + static_cast<int64_t>(s_face);
      double val = 0.0;
      if (!lookup_exception(key, val)) {
        const double* tp = regular_points + static_cast<std::size_t>(t_face) * q * 3;
        const double* tw = regular_weights + static_cast<std::size_t>(t_face) * q;
        const double* sp = regular_points + static_cast<std::size_t>(s_face) * q * 3;
        const double* sw = regular_weights + static_cast<std::size_t>(s_face) * q;
        double acc = 0.0;
        for (std::size_t qi = 0; qi < q; ++qi) {
          const double tx = tp[3 * qi];
          const double ty = tp[3 * qi + 1];
          const double tz = tp[3 * qi + 2];
          const double wi = tw[qi];
          double row_acc = 0.0;
          for (std::size_t qj = 0; qj < q; ++qj) {
            const double dx = tx - sp[3 * qj];
            const double dy = ty - sp[3 * qj + 1];
            const double dz = tz - sp[3 * qj + 2];
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (!(r > 0.0) || !std::isfinite(r)) return PHX_COMPUTE_DEGENERATE_INPUT;
            row_acc += sw[qj] * (kInvFourPi / r);
          }
          acc += wi * row_acc;
        }
        val = acc;
      }
      if (strong_formulation != 0) {
        val /= areas[static_cast<std::size_t>(t_face)];
      }
      out_val = val;
      return PHX_COMPUTE_OK;
    };

    auto eval_row = [&](int64_t local_row, double* out_buf) -> int32_t {
      const int32_t t_face = target_indices[local_row];
      for (int64_t j = 0; j < source_count; ++j) {
        const int32_t st = eval_pair(t_face, source_indices[j], out_buf[j]);
        if (st != PHX_COMPUTE_OK) return st;
      }
      return PHX_COMPUTE_OK;
    };
    auto eval_col = [&](int64_t local_col, double* out_buf) -> int32_t {
      const int32_t s_face = source_indices[local_col];
      for (int64_t i = 0; i < target_count; ++i) {
        const int32_t st = eval_pair(target_indices[i], s_face, out_buf[i]);
        if (st != PHX_COMPUTE_OK) return st;
      }
      return PHX_COMPUTE_OK;
    };

    auto res = std::make_unique<phx_aca_result>();
    const int32_t status = run_partially_pivoted_aca<double>(target_count, source_count, tolerance,
                                                             maximum_rank, recompress != 0, nullptr,
                                                             eval_row, eval_col, *out_summary, res);
    if (status != PHX_COMPUTE_OK) return status;
    *out_result = res.release();
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_aca_copy(const phx_aca_result* result, double* out_left_factor,
                                             double* out_right_factor,
                                             double* out_singular_values) {
  return phx::compute::guarded([&]() -> int32_t {
    if (result == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (out_left_factor != nullptr) {
      phx::compute::copy_output_bank(result->left_factor, out_left_factor);
    }
    if (out_right_factor != nullptr) {
      phx::compute::copy_output_bank(result->right_factor, out_right_factor);
    }
    if (out_singular_values != nullptr) {
      phx::compute::copy_output_bank(result->singular_values, out_singular_values);
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API void phx_compute_aca_free(phx_aca_result* result) { delete result; }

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
    phx_h2_extended_sparse_summary* out_summary, phx_h2_extended_sparse_result** out_result) {
  return phx::compute::guarded([&]() -> int32_t {
    if (out_summary == nullptr || out_result == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    *out_result = nullptr;
    *out_summary = phx_h2_extended_sparse_summary{};

    if (extended_size < 0 || n_dof < 0 || n_dof > extended_size || channels <= 0 || num_near < 0 ||
        num_active_leaves < 0 || num_transfers < 0 || num_m2l < 0) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (extended_size > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (!std::isfinite(total_shift_re) || !std::isfinite(total_shift_im) ||
        !std::isfinite(entry_drop_tolerance)) {
      return PHX_COMPUTE_NONFINITE_INPUT;
    }
    if (entry_drop_tolerance < 0.0) return PHX_COMPUTE_RANGE_ERROR;

    if (num_near > 0 && (near_row_offsets == nullptr || near_col_offsets == nullptr ||
                         near_val_offsets == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_active_leaves > 0 &&
        (leaf_dof_offsets == nullptr || leaf_l_starts == nullptr || leaf_m_starts == nullptr ||
         leaf_ranks == nullptr || leaf_q_offsets == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_transfers > 0 &&
        (transfer_m_c == nullptr || transfer_l_c == nullptr || transfer_m_p == nullptr ||
         transfer_l_p == nullptr || transfer_r_c == nullptr || transfer_r_p == nullptr ||
         transfer_t_offsets == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_m2l > 0 && (m2l_l_starts == nullptr || m2l_m_starts == nullptr || m2l_r_t == nullptr ||
                        m2l_r_s == nullptr || m2l_rt_offsets == nullptr ||
                        m2l_rs_offsets == nullptr || m2l_c == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }

    auto res = std::make_unique<phx_h2_extended_sparse_result>();
    int32_t status = PHX_COMPUTE_OK;
    if (is_complex != 0) {
      status = assemble_extended_sparse_impl<std::complex<double>>(
          extended_size, n_dof, channels, total_shift_re, total_shift_im, entry_drop_tolerance,
          num_near, near_row_offsets, near_rows, near_col_offsets, near_cols, near_val_offsets,
          near_vals, num_active_leaves, leaf_dof_offsets, leaf_dofs, leaf_l_starts, leaf_m_starts,
          leaf_ranks, leaf_q_offsets, leaf_q, num_transfers, transfer_m_c, transfer_l_c,
          transfer_m_p, transfer_l_p, transfer_r_c, transfer_r_p, transfer_t_offsets, transfer_t,
          num_m2l, k_nodes, m2l_l_starts, m2l_m_starts, m2l_r_t, m2l_r_s, m2l_rt_offsets, m2l_rt,
          m2l_rs_offsets, m2l_rs, m2l_c, *res);
    } else {
      status = assemble_extended_sparse_impl<double>(
          extended_size, n_dof, channels, total_shift_re, total_shift_im, entry_drop_tolerance,
          num_near, near_row_offsets, near_rows, near_col_offsets, near_cols, near_val_offsets,
          near_vals, num_active_leaves, leaf_dof_offsets, leaf_dofs, leaf_l_starts, leaf_m_starts,
          leaf_ranks, leaf_q_offsets, leaf_q, num_transfers, transfer_m_c, transfer_l_c,
          transfer_m_p, transfer_l_p, transfer_r_c, transfer_r_p, transfer_t_offsets, transfer_t,
          num_m2l, k_nodes, m2l_l_starts, m2l_m_starts, m2l_r_t, m2l_r_s, m2l_rt_offsets, m2l_rt,
          m2l_rs_offsets, m2l_rs, m2l_c, *res);
    }
    if (status != PHX_COMPUTE_OK) return status;

    out_summary->extended_size = res->extended_size;
    out_summary->nnz = res->nnz;
    out_summary->is_complex = res->is_complex;
    *out_result = res.release();
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_coo_merge_csr(int64_t num_rows, int64_t num_cols,
                                                  int64_t input_nnz, int32_t is_complex,
                                                  const int32_t* in_rows, const int32_t* in_cols,
                                                  const double* in_vals,
                                                  double entry_drop_tolerance, int32_t filter_input,
                                                  phx_h2_extended_sparse_summary* out_summary,
                                                  phx_h2_extended_sparse_result** out_result) {
  return phx::compute::guarded([&]() -> int32_t {
    if (out_summary == nullptr || out_result == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    *out_result = nullptr;
    *out_summary = phx_h2_extended_sparse_summary{};

    if (num_rows < 0 || num_cols < 0 || input_nnz < 0) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (num_rows > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        num_cols > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (!std::isfinite(entry_drop_tolerance)) return PHX_COMPUTE_NONFINITE_INPUT;
    if (entry_drop_tolerance < 0.0) return PHX_COMPUTE_RANGE_ERROR;
    if (input_nnz > 0 && (in_rows == nullptr || in_cols == nullptr || in_vals == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }

    auto res = std::make_unique<phx_h2_extended_sparse_result>();
    if (is_complex != 0) {
      std::vector<CooEntry<std::complex<double>>> entries;
      entries.reserve(static_cast<std::size_t>(input_nnz));
      for (int64_t i = 0; i < input_nnz; ++i) {
        const int32_t r = in_rows[i];
        const int32_t c = in_cols[i];
        if (r < 0 || static_cast<int64_t>(r) >= num_rows || c < 0 ||
            static_cast<int64_t>(c) >= num_cols) {
          return PHX_COMPUTE_INDEX_RANGE_ERROR;
        }
        const std::complex<double> v =
            AcaTraits<std::complex<double>>::read(in_vals, static_cast<std::size_t>(i));
        if (!AcaTraits<std::complex<double>>::is_finite(v)) return PHX_COMPUTE_NONFINITE_INPUT;
        if (filter_input == 0 || keep_entry(r, c, v, entry_drop_tolerance)) {
          entries.push_back({r, c, v});
        }
      }
      bucket_merge_coo_to_csr(num_rows, entries, *res);
    } else {
      std::vector<CooEntry<double>> entries;
      entries.reserve(static_cast<std::size_t>(input_nnz));
      for (int64_t i = 0; i < input_nnz; ++i) {
        const int32_t r = in_rows[i];
        const int32_t c = in_cols[i];
        if (r < 0 || static_cast<int64_t>(r) >= num_rows || c < 0 ||
            static_cast<int64_t>(c) >= num_cols) {
          return PHX_COMPUTE_INDEX_RANGE_ERROR;
        }
        const double v = in_vals[i];
        if (!std::isfinite(v)) return PHX_COMPUTE_NONFINITE_INPUT;
        if (filter_input == 0 || keep_entry(r, c, v, entry_drop_tolerance)) {
          entries.push_back({r, c, v});
        }
      }
      bucket_merge_coo_to_csr(num_rows, entries, *res);
    }

    out_summary->extended_size = res->extended_size;
    out_summary->nnz = res->nnz;
    out_summary->is_complex = res->is_complex;
    *out_result = res.release();
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_h2_extended_sparse_copy(
    const phx_h2_extended_sparse_result* result, int64_t* out_indptr, int32_t* out_rows,
    int32_t* out_cols, double* out_vals) {
  return phx::compute::guarded([&]() -> int32_t {
    if (result == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (out_indptr != nullptr) phx::compute::copy_output_bank(result->indptr, out_indptr);
    if (out_rows != nullptr) phx::compute::copy_output_bank(result->rows, out_rows);
    if (out_cols != nullptr) phx::compute::copy_output_bank(result->cols, out_cols);
    if (out_vals != nullptr) phx::compute::copy_output_bank(result->vals, out_vals);
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API void phx_compute_h2_extended_sparse_free(phx_h2_extended_sparse_result* result) {
  delete result;
}

}  // extern "C"
