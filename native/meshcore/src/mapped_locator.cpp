// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Batched curved-cell polynomial inverse locator reusing PackedBVH, outward-rounded
// directed intervals, Krawczyk uniqueness/exclusion, and deterministic one-sided Jacobi SVD.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "bvh_query.hpp"
#include "cad_krawczyk.hpp"
#include "directed_interval.hpp"
#include "floating_point_mode.hpp"
#include "parallel.hpp"
#include "phx_mesh_wave2.h"
#include "rounding.hpp"

namespace phx::mc::mapped {

namespace {

using remesh::Interval;

struct BoxState {
  double lo[3] = {0.0, 0.0, 0.0};
  double hi[3] = {0.0, 0.0, 0.0};
  int32_t depth = 0;
};

struct IsolatedRoot {
  double ref[3] = {0.0, 0.0, 0.0};
  double enc_lo[3] = {0.0, 0.0, 0.0};
  double enc_hi[3] = {0.0, 0.0, 0.0};
  double residual = std::numeric_limits<double>::infinity();
  double condition = std::numeric_limits<double>::infinity();
  int32_t steps = 0;
  int32_t selected_rows[3] = {0, 1, 2};
};

struct UnresolvedBox {
  double lo[3] = {0.0, 0.0, 0.0};
  double hi[3] = {0.0, 0.0, 0.0};
  bool rootless = false;
};

struct PairRecord {
  int64_t point_idx = 0;
  int32_t cell_idx = -1;
  int32_t status = PHX_MC_MAPPED_UNRESOLVED;
  double ref[3] = {0.0, 0.0, 0.0};
  double enc_lo[3] = {0.0, 0.0, 0.0};
  double enc_hi[3] = {0.0, 0.0, 0.0};
  double residual = std::numeric_limits<double>::infinity();
  double condition = std::numeric_limits<double>::infinity();
  int32_t steps = 0;
  int32_t selected_rows[3] = {0, 1, 2};
};

inline double pow_point(double x, int32_t e) noexcept {
  double result = 1.0;
  double base = x;
  int32_t p = e;
  while (p > 0) {
    if ((p & 1) != 0) result *= base;
    p >>= 1;
    if (p > 0) base *= base;
  }
  return result;
}

inline Interval interval_pow(const Interval& x, int32_t e) noexcept {
  if (e == 0) return {1.0, 1.0};
  if (e == 1) return x;
  if (e == 2) return cad::interval_sq(x);
  if (!remesh::finite(x)) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    return {nan, nan};
  }
  if ((e & 1) == 0 && x.lower < 0.0 && x.upper > 0.0) {
    const double m = remesh::greatest(-x.lower, x.upper);
    Interval base{m, m};
    Interval acc{1.0, 1.0};
    int32_t p = e;
    while (p > 0) {
      if ((p & 1) != 0) acc = remesh::multiply(acc, base);
      p >>= 1;
      if (p > 0) base = cad::interval_sq(base);
    }
    return {0.0, acc.upper};
  }
  Interval base = x;
  Interval acc{1.0, 1.0};
  int32_t p = e;
  while (p > 0) {
    if ((p & 1) != 0) acc = remesh::multiply(acc, base);
    p >>= 1;
    if (p > 0) base = cad::interval_sq(base);
  }
  return acc;
}

void eval_poly_point(int32_t ref_dim, int32_t ambient_dim, int64_t cell,
                     const int64_t* term_offsets, const int32_t* term_exponents,
                     const double* term_coeffs, const double* xi, double* f_out,
                     double* j_out) noexcept {
  for (int32_t a = 0; a < ambient_dim; ++a) {
    const int64_t slot = cell * ambient_dim + a;
    const int64_t begin = term_offsets[slot];
    const int64_t end = term_offsets[slot + 1];
    double val = 0.0;
    double grad[3] = {0.0, 0.0, 0.0};
    for (int64_t t = begin; t < end; ++t) {
      const double coeff = term_coeffs[t];
      const int32_t* exp = term_exponents + t * ref_dim;
      double monomial = coeff;
      for (int32_t d = 0; d < ref_dim; ++d) {
        if (exp[d] != 0) monomial *= pow_point(xi[d], exp[d]);
      }
      val += monomial;
      if (j_out != nullptr) {
        for (int32_t k = 0; k < ref_dim; ++k) {
          if (exp[k] == 0) continue;
          double deriv = coeff * static_cast<double>(exp[k]);
          for (int32_t d = 0; d < ref_dim; ++d) {
            const int32_t pw = (d == k) ? (exp[d] - 1) : exp[d];
            if (pw != 0) deriv *= pow_point(xi[d], pw);
          }
          grad[k] += deriv;
        }
      }
    }
    if (f_out != nullptr) f_out[a] = val;
    if (j_out != nullptr) {
      for (int32_t k = 0; k < ref_dim; ++k) {
        j_out[a * ref_dim + k] = grad[k];
      }
    }
  }
}

bool eval_poly_interval(int32_t ref_dim, int32_t ambient_dim, int64_t cell,
                        const int64_t* term_offsets, const int32_t* term_exponents,
                        const double* term_coeffs, const double* target, const double* lo,
                        const double* hi, Interval* f_out, Interval* j_out) noexcept {
  Interval x[3];
  for (int32_t d = 0; d < ref_dim; ++d)
    x[d] = {lo[d], hi[d]};

  for (int32_t a = 0; a < ambient_dim; ++a) {
    const int64_t slot = cell * ambient_dim + a;
    const int64_t begin = term_offsets[slot];
    const int64_t end = term_offsets[slot + 1];
    Interval val{0.0, 0.0};
    Interval grad[3] = {{0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}};
    for (int64_t t = begin; t < end; ++t) {
      const Interval c = remesh::point(term_coeffs[t]);
      const int32_t* exp = term_exponents + t * ref_dim;
      Interval mon = c;
      for (int32_t d = 0; d < ref_dim; ++d) {
        if (exp[d] != 0) mon = remesh::multiply(mon, interval_pow(x[d], exp[d]));
      }
      val = remesh::add(val, mon);
      if (j_out != nullptr) {
        for (int32_t k = 0; k < ref_dim; ++k) {
          if (exp[k] == 0) continue;
          Interval deriv = remesh::multiply(c, remesh::point(static_cast<double>(exp[k])));
          for (int32_t d = 0; d < ref_dim; ++d) {
            const int32_t pw = (d == k) ? (exp[d] - 1) : exp[d];
            if (pw != 0) deriv = remesh::multiply(deriv, interval_pow(x[d], pw));
          }
          grad[k] = remesh::add(grad[k], deriv);
        }
      }
    }
    if (target != nullptr) {
      val = remesh::subtract(val, remesh::point(target[a]));
    }
    if (!remesh::finite(val)) return false;
    f_out[a] = val;
    if (j_out != nullptr) {
      for (int32_t k = 0; k < ref_dim; ++k) {
        if (!remesh::finite(grad[k])) return false;
        j_out[a * ref_dim + k] = grad[k];
      }
    }
  }
  return true;
}

// Evaluate sound mean-value tightened enclosure F([lo, hi]) - target and J([lo, hi]).
bool eval_box_tight(int32_t ref_dim, int32_t ambient_dim, int64_t cell, const int64_t* term_offsets,
                    const int32_t* term_exponents, const double* term_coeffs, const double* target,
                    const double* lo, const double* hi, const double* center,
                    Interval* f_center_out, Interval* f_box_out, Interval* j_box_out) noexcept {
  if (!eval_poly_interval(ref_dim, ambient_dim, cell, term_offsets, term_exponents, term_coeffs,
                          target, lo, hi, f_box_out, j_box_out)) {
    return false;
  }
  if (!eval_poly_interval(ref_dim, ambient_dim, cell, term_offsets, term_exponents, term_coeffs,
                          target, center, center, f_center_out, nullptr)) {
    return false;
  }
  // Mean-value form intersection: F(x) in F(m) + J([lo, hi]) * ([lo, hi] - m).
  Interval dx[3];
  for (int32_t d = 0; d < ref_dim; ++d) {
    dx[d] = remesh::subtract({lo[d], hi[d]}, remesh::point(center[d]));
  }
  for (int32_t a = 0; a < ambient_dim; ++a) {
    Interval mv = f_center_out[a];
    for (int32_t d = 0; d < ref_dim; ++d) {
      mv = remesh::add(mv, remesh::multiply(j_box_out[a * ref_dim + d], dx[d]));
    }
    if (remesh::finite(mv)) {
      Interval tight;
      if (cad::interval_intersect(f_box_out[a], mv, tight)) {
        f_box_out[a] = tight;
      }
    }
  }
  return true;
}

Interval reference_margin_bounds(int32_t cell_kind, int32_t ref_dim, const double* lo,
                                 const double* hi) noexcept {
  double min_lo = std::numeric_limits<double>::infinity();
  double min_hi = std::numeric_limits<double>::infinity();
  auto consider = [&](const Interval& iv) {
    if (iv.lower < min_lo) min_lo = iv.lower;
    if (iv.upper < min_hi) min_hi = iv.upper;
  };
  if (cell_kind == PHX_MC_MAPPED_SIMPLEX) {
    Interval sum{0.0, 0.0};
    for (int32_t d = 0; d < ref_dim; ++d) {
      consider({lo[d], hi[d]});
      sum = remesh::add(sum, {lo[d], hi[d]});
    }
    consider(remesh::subtract({1.0, 1.0}, sum));
  } else if (cell_kind == PHX_MC_MAPPED_PRISM) {
    consider({lo[0], hi[0]});
    consider({lo[1], hi[1]});
    const Interval s01 = remesh::add({lo[0], hi[0]}, {lo[1], hi[1]});
    consider(remesh::subtract({1.0, 1.0}, s01));
    consider({lo[2], hi[2]});
    consider(remesh::subtract({1.0, 1.0}, {lo[2], hi[2]}));
  } else {
    for (int32_t d = 0; d < ref_dim; ++d) {
      consider({lo[d], hi[d]});
      consider(remesh::subtract({1.0, 1.0}, {lo[d], hi[d]}));
    }
    if (cell_kind == PHX_MC_MAPPED_PYRAMID) {
      const Interval half_z = remesh::multiply({0.5, 0.5}, {lo[2], hi[2]});
      for (int32_t d = 0; d < 2; ++d) {
        const Interval xd = {lo[d], hi[d]};
        consider(remesh::subtract(xd, half_z));
        consider(remesh::subtract(remesh::subtract({1.0, 1.0}, half_z), xd));
      }
    }
  }
  return {min_lo, min_hi};
}

double residual_lower_bound(int32_t ambient_dim, const Interval* f_box) noexcept {
  double sq_lo = 0.0;
  for (int32_t a = 0; a < ambient_dim; ++a) {
    const double mig = remesh::mignitude(f_box[a]);
    if (mig <= 0.0) continue;
    const double s = geometry::next_down(mig * mig);
    sq_lo = geometry::next_down(sq_lo + std::max(0.0, s));
  }
  return geometry::next_down(std::sqrt(std::max(0.0, sq_lo)));
}

double residual_point_norm(int32_t ambient_dim, const double* f, const double* target) noexcept {
  double sum = 0.0;
  for (int32_t a = 0; a < ambient_dim; ++a) {
    const double diff = f[a] - target[a];
    sum += diff * diff;
  }
  return std::sqrt(sum);
}

// Deterministic one-sided Jacobi SVD condition number for m x n matrix (1 <= n <= m <= 3).
double matrix_condition_number(int32_t m, int32_t n, const double* mat) noexcept {
  for (int32_t i = 0; i < m * n; ++i) {
    if (!std::isfinite(mat[i])) return std::numeric_limits<double>::infinity();
  }
  const double tiny = std::numeric_limits<double>::min();
  if (n == 1) {
    double sq = 0.0;
    for (int32_t r = 0; r < m; ++r)
      sq += mat[r] * mat[r];
    const double s = std::sqrt(sq);
    return (std::isfinite(s) && s > tiny) ? 1.0 : std::numeric_limits<double>::infinity();
  }
  // Copy into column-major workspace cols[col][row] (max 3x3).
  double cols[3][3] = {};
  for (int32_t r = 0; r < m; ++r) {
    for (int32_t c = 0; c < n; ++c) {
      cols[c][r] = mat[r * n + c];
    }
  }
  // Up to 32 deterministic Jacobi sweeps on column pairs (p, q).
  for (int32_t sweep = 0; sweep < 32; ++sweep) {
    bool rotated = false;
    for (int32_t p = 0; p < n; ++p) {
      for (int32_t q = p + 1; q < n; ++q) {
        double alpha = 0.0;
        double beta = 0.0;
        double gamma = 0.0;
        for (int32_t r = 0; r < m; ++r) {
          alpha += cols[p][r] * cols[p][r];
          beta += cols[q][r] * cols[q][r];
          gamma += cols[p][r] * cols[q][r];
        }
        if (std::fabs(gamma) <= 1.0e-15 * std::sqrt(alpha * beta)) continue;
        rotated = true;
        const double zeta = (beta - alpha) / (2.0 * gamma);
        const double sign_z = zeta >= 0.0 ? 1.0 : -1.0;
        const double t = sign_z / (std::fabs(zeta) + std::sqrt(1.0 + zeta * zeta));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = c * t;
        for (int32_t r = 0; r < m; ++r) {
          const double ap = cols[p][r];
          const double aq = cols[q][r];
          cols[p][r] = c * ap - s * aq;
          cols[q][r] = s * ap + c * aq;
        }
      }
    }
    if (!rotated) break;
  }
  double s_min = std::numeric_limits<double>::infinity();
  double s_max = 0.0;
  for (int32_t c = 0; c < n; ++c) {
    double sq = 0.0;
    for (int32_t r = 0; r < m; ++r)
      sq += cols[c][r] * cols[c][r];
    const double sv = std::sqrt(sq);
    if (!std::isfinite(sv)) return std::numeric_limits<double>::infinity();
    if (sv < s_min) s_min = sv;
    if (sv > s_max) s_max = sv;
  }
  if (s_min <= tiny) return std::numeric_limits<double>::infinity();
  return s_max / s_min;
}

enum class KrawczykDecision : int32_t {
  kExcluded = 0,
  kIsolated = 1,
  kRootless = 2,
  kUnresolved = 3,
};

struct KrawczykOutcome {
  KrawczykDecision decision = KrawczykDecision::kUnresolved;
  double img_lo[3] = {0.0, 0.0, 0.0};
  double img_hi[3] = {0.0, 0.0, 0.0};
  int32_t rows[3] = {0, 1, 2};
};

// Enumerate all combinations of `k` rows from `0..m-1` (m <= 3, k <= m).
int32_t enumerate_row_choices(int32_t m, int32_t k, int32_t choices[3][3]) noexcept {
  if (k == m) {
    for (int32_t i = 0; i < k; ++i)
      choices[0][i] = i;
    return 1;
  }
  if (k == 1) {
    for (int32_t i = 0; i < m; ++i)
      choices[i][0] = i;
    return m;
  }
  // k == 2, m == 3
  choices[0][0] = 0;
  choices[0][1] = 1;
  choices[1][0] = 0;
  choices[1][1] = 2;
  choices[2][0] = 1;
  choices[2][1] = 2;
  return 3;
}

KrawczykOutcome test_krawczyk_box(int32_t ref_dim, int32_t ambient_dim, int64_t cell,
                                  const int64_t* term_offsets, const int32_t* term_exponents,
                                  const double* term_coeffs, const double* target, const double* lo,
                                  const double* hi, double residual_tol,
                                  const int32_t* fixed_rows) noexcept {
  KrawczykOutcome out;
  double center[3] = {0.0, 0.0, 0.0};
  for (int32_t d = 0; d < ref_dim; ++d) {
    center[d] = cad::interval_midpoint({lo[d], hi[d]});
  }
  Interval f_center[3];
  Interval f_box[3];
  Interval j_box[9];
  if (!eval_box_tight(ref_dim, ambient_dim, cell, term_offsets, term_exponents, term_coeffs, target,
                      lo, hi, center, f_center, f_box, j_box)) {
    out.decision = KrawczykDecision::kUnresolved;
    return out;
  }
  for (int32_t a = 0; a < ambient_dim; ++a) {
    if (f_box[a].lower > residual_tol || f_box[a].upper < -residual_tol) {
      out.decision = KrawczykDecision::kExcluded;
      return out;
    }
  }
  double j_center[9] = {};
  eval_poly_point(ref_dim, ambient_dim, cell, term_offsets, term_exponents, term_coeffs, center,
                  nullptr, j_center);
  for (int32_t i = 0; i < ambient_dim * ref_dim; ++i) {
    if (!std::isfinite(j_center[i])) {
      out.decision = KrawczykDecision::kUnresolved;
      return out;
    }
  }

  int32_t choices[3][3] = {};
  int32_t choice_count = 0;
  if (fixed_rows != nullptr) {
    for (int32_t d = 0; d < ref_dim; ++d)
      choices[0][d] = fixed_rows[d];
    choice_count = 1;
  } else {
    choice_count = enumerate_row_choices(ambient_dim, ref_dim, choices);
  }

  for (int32_t c = 0; c < choice_count; ++c) {
    const int32_t* rows = choices[c];
    double j_sub[9] = {};
    for (int32_t r = 0; r < ref_dim; ++r) {
      for (int32_t col = 0; col < ref_dim; ++col) {
        j_sub[r * ref_dim + col] = j_center[rows[r] * ref_dim + col];
      }
    }
    double precond[9] = {};
    if (!cad::invert_dense_matrix(ref_dim, j_sub, precond)) continue;

    // Extract J_box_sub and compute M = I - Y * J_box_sub.
    Interval j_sub_iv[9];
    for (int32_t r = 0; r < ref_dim; ++r) {
      for (int32_t col = 0; col < ref_dim; ++col) {
        j_sub_iv[r * ref_dim + col] = j_box[rows[r] * ref_dim + col];
      }
    }
    Interval kmat[9];
    cad::interval_residual_identity(ref_dim, precond, j_sub_iv, kmat);
    const double contraction = cad::interval_inf_norm(ref_dim, kmat);
    if (!std::isfinite(contraction)) continue;

    // Center image: m - Y * F(m).
    Interval f_sub[3];
    for (int32_t r = 0; r < ref_dim; ++r)
      f_sub[r] = f_center[rows[r]];
    Interval corr[3];
    cad::interval_mat_vec(ref_dim, precond, f_sub, corr);

    Interval radius[3];
    for (int32_t d = 0; d < ref_dim; ++d) {
      radius[d] = remesh::subtract({lo[d], hi[d]}, remesh::point(center[d]));
    }
    Interval image[3];
    bool all_finite = true;
    for (int32_t r = 0; r < ref_dim; ++r) {
      Interval total = remesh::subtract(remesh::point(center[r]), corr[r]);
      for (int32_t col = 0; col < ref_dim; ++col) {
        total = remesh::add(total, remesh::multiply(kmat[r * ref_dim + col], radius[col]));
      }
      if (!remesh::finite(total)) {
        all_finite = false;
        break;
      }
      image[r] = total;
    }
    if (!all_finite) continue;

    bool disjoint = false;
    bool contained = true;
    for (int32_t d = 0; d < ref_dim; ++d) {
      if (image[d].upper < lo[d] || image[d].lower > hi[d]) {
        disjoint = true;
        break;
      }
      if (image[d].lower < lo[d] || image[d].upper > hi[d]) {
        contained = false;
      }
    }
    if (disjoint) {
      if (residual_lower_bound(ambient_dim, f_box) > residual_tol) {
        out.decision = KrawczykDecision::kExcluded;
      } else {
        out.decision = KrawczykDecision::kRootless;
      }
      return out;
    }
    if (contained && contraction < 1.0) {
      out.decision = KrawczykDecision::kIsolated;
      for (int32_t d = 0; d < ref_dim; ++d) {
        out.img_lo[d] = std::max(lo[d], image[d].lower);
        out.img_hi[d] = std::min(hi[d], image[d].upper);
        out.rows[d] = rows[d];
      }
      return out;
    }
  }
  out.decision = KrawczykDecision::kUnresolved;
  return out;
}

bool split_box(int32_t ref_dim, const double* lo, const double* hi, double param_res,
               BoxState& left, BoxState& right, int32_t depth) noexcept {
  int32_t axis = 0;
  double max_w = -1.0;
  for (int32_t d = 0; d < ref_dim; ++d) {
    const double w = hi[d] - lo[d];
    if (w > max_w) {
      max_w = w;
      axis = d;
    }
  }
  if (!(max_w > param_res)) return false;
  const double a = lo[axis];
  const double b = hi[axis];
  double mid = a + 0.5 * (b - a);
  if (!(a < mid && mid < b)) mid = std::nextafter(a, b);
  if (!(a < mid && mid < b)) return false;
  for (int32_t d = 0; d < ref_dim; ++d) {
    left.lo[d] = lo[d];
    left.hi[d] = hi[d];
    right.lo[d] = lo[d];
    right.hi[d] = hi[d];
  }
  left.hi[axis] = mid;
  right.lo[axis] = mid;
  left.depth = depth + 1;
  right.depth = depth + 1;
  return true;
}

enum class RefineResult : int32_t {
  kRoot = 0,
  kDropped = 1,
  kUnresolved = 2,
};

RefineResult refine_isolated(const phx_mc_mapped_locate_request& req, int64_t cell,
                             const double* target, const double* init_lo, const double* init_hi,
                             const int32_t* rows, int32_t depth, IsolatedRoot& root_out,
                             UnresolvedBox& unres_out) noexcept {
  const int32_t rdim = req.ref_dim;
  const int32_t adim = req.ambient_dim;
  double lo[3] = {0.0, 0.0, 0.0};
  double hi[3] = {0.0, 0.0, 0.0};
  for (int32_t d = 0; d < rdim; ++d) {
    lo[d] = init_lo[d];
    hi[d] = init_hi[d];
  }
  bool row_selected[3] = {false, false, false};
  for (int32_t d = 0; d < rdim; ++d)
    row_selected[rows[d]] = true;

  for (int32_t step = 1; step <= 128; ++step) {
    double center[3] = {0.0, 0.0, 0.0};
    double width = 0.0;
    for (int32_t d = 0; d < rdim; ++d) {
      center[d] = cad::interval_midpoint({lo[d], hi[d]});
      width = std::max(width, hi[d] - lo[d]);
    }
    Interval f_center[3];
    Interval f_box[3];
    Interval j_box[9];
    if (!eval_box_tight(rdim, adim, cell, req.term_offsets, req.term_exponents, req.term_coeffs,
                        target, lo, hi, center, f_center, f_box, j_box)) {
      for (int32_t d = 0; d < rdim; ++d) {
        unres_out.lo[d] = lo[d];
        unres_out.hi[d] = hi[d];
      }
      return RefineResult::kUnresolved;
    }
    const Interval margin = reference_margin_bounds(req.cell_kind, rdim, lo, hi);
    const bool margin_inside = margin.lower >= -req.reference_tolerance;
    const bool margin_outside = margin.upper < -req.reference_tolerance;
    bool res_outside = false;
    bool res_inside = true;
    for (int32_t a = 0; a < adim; ++a) {
      if (row_selected[a]) continue;
      if (f_box[a].lower > req.residual_tolerance || f_box[a].upper < -req.residual_tolerance) {
        res_outside = true;
      }
      if (f_box[a].lower < -req.residual_tolerance || f_box[a].upper > req.residual_tolerance) {
        res_inside = false;
      }
    }
    double f_pt[3] = {};
    double j_pt[9] = {};
    eval_poly_point(rdim, adim, cell, req.term_offsets, req.term_exponents, req.term_coeffs, center,
                    f_pt, j_pt);
    const double res_norm = residual_point_norm(adim, f_pt, target);

    if (margin_inside && res_inside && width <= req.parameter_resolution &&
        std::isfinite(res_norm) && res_norm <= req.residual_tolerance) {
      for (int32_t d = 0; d < rdim; ++d) {
        root_out.ref[d] = center[d];
        root_out.enc_lo[d] = lo[d];
        root_out.enc_hi[d] = hi[d];
        root_out.selected_rows[d] = rows[d];
      }
      root_out.residual = res_norm;
      root_out.steps = depth + step;
      root_out.condition = matrix_condition_number(adim, rdim, j_pt);
      return RefineResult::kRoot;
    }
    if (margin_outside || res_outside) {
      return RefineResult::kDropped;
    }
    if (width <= req.parameter_resolution) {
      for (int32_t d = 0; d < rdim; ++d) {
        unres_out.lo[d] = lo[d];
        unres_out.hi[d] = hi[d];
      }
      return RefineResult::kUnresolved;
    }
    const KrawczykOutcome refined =
        test_krawczyk_box(rdim, adim, cell, req.term_offsets, req.term_exponents, req.term_coeffs,
                          target, lo, hi, req.residual_tolerance, rows);
    bool unchanged = true;
    if (refined.decision == KrawczykDecision::kIsolated) {
      for (int32_t d = 0; d < rdim; ++d) {
        if (refined.img_lo[d] != lo[d] || refined.img_hi[d] != hi[d]) unchanged = false;
      }
    }
    if (refined.decision != KrawczykDecision::kIsolated || unchanged) {
      for (int32_t d = 0; d < rdim; ++d) {
        unres_out.lo[d] = lo[d];
        unres_out.hi[d] = hi[d];
      }
      return RefineResult::kUnresolved;
    }
    for (int32_t d = 0; d < rdim; ++d) {
      lo[d] = refined.img_lo[d];
      hi[d] = refined.img_hi[d];
    }
  }
  for (int32_t d = 0; d < rdim; ++d) {
    unres_out.lo[d] = lo[d];
    unres_out.hi[d] = hi[d];
  }
  return RefineResult::kUnresolved;
}

bool hull_isolated_by_any_root(const phx_mc_mapped_locate_request& req, int64_t cell,
                               const double* target, const double* lo, const double* hi,
                               const std::vector<IsolatedRoot>& roots) noexcept {
  for (const auto& root : roots) {
    double hlo[3] = {0.0, 0.0, 0.0};
    double hhi[3] = {0.0, 0.0, 0.0};
    for (int32_t d = 0; d < req.ref_dim; ++d) {
      hlo[d] = std::min(lo[d], root.enc_lo[d]);
      hhi[d] = std::max(hi[d], root.enc_hi[d]);
    }
    const KrawczykOutcome hull = test_krawczyk_box(
        req.ref_dim, req.ambient_dim, cell, req.term_offsets, req.term_exponents, req.term_coeffs,
        target, hlo, hhi, req.residual_tolerance, root.selected_rows);
    if (hull.decision == KrawczykDecision::kIsolated) return true;
  }
  return false;
}

bool box_covered_by_roots(const phx_mc_mapped_locate_request& req, int64_t cell,
                          const double* target, const UnresolvedBox& box,
                          const std::vector<IsolatedRoot>& roots, int32_t max_subdiv) {
  if (!box.rootless) {
    return hull_isolated_by_any_root(req, cell, target, box.lo, box.hi, roots);
  }
  std::vector<BoxState> stack;
  BoxState init;
  for (int32_t d = 0; d < req.ref_dim; ++d) {
    init.lo[d] = box.lo[d];
    init.hi[d] = box.hi[d];
  }
  stack.push_back(init);
  int32_t splits = 0;
  while (!stack.empty()) {
    const BoxState cur = stack.back();
    stack.pop_back();
    const Interval margin = reference_margin_bounds(req.cell_kind, req.ref_dim, cur.lo, cur.hi);
    if (margin.upper < -req.reference_tolerance) continue;
    const KrawczykOutcome kc =
        test_krawczyk_box(req.ref_dim, req.ambient_dim, cell, req.term_offsets, req.term_exponents,
                          req.term_coeffs, target, cur.lo, cur.hi, req.residual_tolerance, nullptr);
    if (kc.decision == KrawczykDecision::kExcluded) continue;
    if (hull_isolated_by_any_root(req, cell, target, cur.lo, cur.hi, roots)) continue;
    if (splits >= max_subdiv) return false;
    BoxState left;
    BoxState right;
    if (!split_box(req.ref_dim, cur.lo, cur.hi, req.parameter_resolution, left, right, cur.depth)) {
      return false;
    }
    ++splits;
    stack.push_back(right);
    stack.push_back(left);
  }
  return true;
}

void locate_one_cell(const phx_mc_mapped_locate_request& req, int64_t point_idx, int32_t cell,
                     const double* target, std::vector<PairRecord>& out_records) {
  if (req.cell_poly_valid != nullptr && req.cell_poly_valid[cell] == 0) {
    PairRecord rec;
    rec.point_idx = point_idx;
    rec.cell_idx = cell;
    rec.status = PHX_MC_MAPPED_UNRESOLVED;
    out_records.push_back(rec);
    return;
  }
  const int32_t rdim = req.ref_dim;
  const int32_t max_subdiv = req.max_subdivisions > 0 ? req.max_subdivisions : 512;
  const double padding = std::max(req.reference_tolerance, req.parameter_resolution);
  BoxState root_box;
  for (int32_t d = 0; d < rdim; ++d) {
    root_box.lo[d] = -padding;
    root_box.hi[d] = 1.0 + padding;
  }
  std::vector<BoxState> stack;
  stack.reserve(64);
  stack.push_back(root_box);

  std::vector<IsolatedRoot> roots;
  std::vector<UnresolvedBox> unresolved;
  int32_t subdivisions = 0;
  bool hit_subdiv_cap = false;

  while (!stack.empty()) {
    const BoxState cur = stack.back();
    stack.pop_back();
    const Interval margin = reference_margin_bounds(req.cell_kind, rdim, cur.lo, cur.hi);
    if (margin.upper < -req.reference_tolerance) continue;

    const KrawczykOutcome outcome =
        test_krawczyk_box(rdim, req.ambient_dim, cell, req.term_offsets, req.term_exponents,
                          req.term_coeffs, target, cur.lo, cur.hi, req.residual_tolerance, nullptr);
    if (outcome.decision == KrawczykDecision::kExcluded) continue;
    if (outcome.decision == KrawczykDecision::kIsolated) {
      IsolatedRoot root;
      UnresolvedBox ubox;
      const RefineResult rr = refine_isolated(req, cell, target, outcome.img_lo, outcome.img_hi,
                                              outcome.rows, cur.depth, root, ubox);
      if (rr == RefineResult::kRoot) {
        roots.push_back(root);
      } else if (rr == RefineResult::kUnresolved) {
        unresolved.push_back(ubox);
      }
      continue;
    }
    if (outcome.decision == KrawczykDecision::kRootless) {
      UnresolvedBox ubox;
      ubox.rootless = true;
      for (int32_t d = 0; d < rdim; ++d) {
        ubox.lo[d] = cur.lo[d];
        ubox.hi[d] = cur.hi[d];
      }
      unresolved.push_back(ubox);
      continue;
    }
    // Unresolved: subdivide up to cap.
    if (subdivisions >= max_subdiv) {
      hit_subdiv_cap = true;
      break;
    }
    BoxState left;
    BoxState right;
    if (!split_box(rdim, cur.lo, cur.hi, req.parameter_resolution, left, right, cur.depth)) {
      UnresolvedBox ubox;
      for (int32_t d = 0; d < rdim; ++d) {
        ubox.lo[d] = cur.lo[d];
        ubox.hi[d] = cur.hi[d];
      }
      unresolved.push_back(ubox);
      continue;
    }
    ++subdivisions;
    stack.push_back(right);
    stack.push_back(left);
  }

  if (hit_subdiv_cap) {
    PairRecord rec;
    rec.point_idx = point_idx;
    rec.cell_idx = cell;
    rec.status = PHX_MC_MAPPED_UNRESOLVED;
    out_records.push_back(rec);
    return;
  }

  // Merge duplicate roots.
  std::sort(roots.begin(), roots.end(), [rdim](const IsolatedRoot& a, const IsolatedRoot& b) {
    for (int32_t d = 0; d < rdim; ++d) {
      if (a.ref[d] != b.ref[d]) return a.ref[d] < b.ref[d];
    }
    return false;
  });
  const double dup_tol = 4.0 * std::sqrt(static_cast<double>(rdim)) * req.parameter_resolution;
  std::vector<IsolatedRoot> unique_roots;
  bool merge_failed = false;
  for (const auto& root : roots) {
    int32_t dup_idx = -1;
    for (std::size_t i = 0; i < unique_roots.size(); ++i) {
      double dist_sq = 0.0;
      for (int32_t d = 0; d < rdim; ++d) {
        const double diff = root.ref[d] - unique_roots[i].ref[d];
        dist_sq += diff * diff;
      }
      if (std::sqrt(dist_sq) <= dup_tol) {
        dup_idx = static_cast<int32_t>(i);
        break;
      }
    }
    if (dup_idx < 0) {
      unique_roots.push_back(root);
      continue;
    }
    const auto& prev = unique_roots[static_cast<std::size_t>(dup_idx)];
    bool same_rows = true;
    for (int32_t d = 0; d < rdim; ++d) {
      if (root.selected_rows[d] != prev.selected_rows[d]) same_rows = false;
    }
    if (!same_rows) {
      merge_failed = true;
      break;
    }
    double hlo[3] = {0.0, 0.0, 0.0};
    double hhi[3] = {0.0, 0.0, 0.0};
    for (int32_t d = 0; d < rdim; ++d) {
      hlo[d] = std::min(root.enc_lo[d], prev.enc_lo[d]);
      hhi[d] = std::max(root.enc_hi[d], prev.enc_hi[d]);
    }
    const KrawczykOutcome merged = test_krawczyk_box(
        rdim, req.ambient_dim, cell, req.term_offsets, req.term_exponents, req.term_coeffs, target,
        hlo, hhi, req.residual_tolerance, root.selected_rows);
    if (merged.decision != KrawczykDecision::kIsolated) {
      merge_failed = true;
      break;
    }
    IsolatedRoot chosen = (root.residual < prev.residual) ? root : prev;
    for (int32_t d = 0; d < rdim; ++d) {
      chosen.enc_lo[d] = merged.img_lo[d];
      chosen.enc_hi[d] = merged.img_hi[d];
    }
    unique_roots[static_cast<std::size_t>(dup_idx)] = chosen;
  }

  bool any_unresolved = merge_failed;
  if (!any_unresolved) {
    for (const auto& ubox : unresolved) {
      if (!box_covered_by_roots(req, cell, target, ubox, unique_roots, max_subdiv)) {
        any_unresolved = true;
        break;
      }
    }
  }

  if (any_unresolved) {
    PairRecord rec;
    rec.point_idx = point_idx;
    rec.cell_idx = cell;
    rec.status = PHX_MC_MAPPED_UNRESOLVED;
    out_records.push_back(rec);
    return;
  }
  if (unique_roots.empty()) {
    return;  // Certified excluded.
  }
  const int32_t status =
      unique_roots.size() == 1 ? PHX_MC_MAPPED_ISOLATED : PHX_MC_MAPPED_AMBIGUOUS;
  for (const auto& root : unique_roots) {
    PairRecord rec;
    rec.point_idx = point_idx;
    rec.cell_idx = cell;
    rec.status = status;
    for (int32_t d = 0; d < rdim; ++d) {
      rec.ref[d] = root.ref[d];
      rec.enc_lo[d] = root.enc_lo[d];
      rec.enc_hi[d] = root.enc_hi[d];
      rec.selected_rows[d] = root.selected_rows[d];
    }
    rec.residual = root.residual;
    rec.condition = root.condition;
    rec.steps = root.steps;
    out_records.push_back(rec);
  }
}

void collect_bvh_candidates(const phx_mc_bvh_tree_view& tree, int32_t dim, const uint8_t* cell_mask,
                            const double* query, std::vector<int64_t>& node_stack,
                            std::vector<int32_t>& candidates) {
  candidates.clear();
  if (tree.node_count == 0 || tree.item_count == 0) return;
  node_stack.clear();
  node_stack.push_back(0);
  while (!node_stack.empty()) {
    const int64_t node = node_stack.back();
    node_stack.pop_back();
    bool inside_node = true;
    for (int32_t a = 0; a < dim; ++a) {
      if (!(query[a] >= tree.node_min[node * dim + a] &&
            query[a] <= tree.node_max[node * dim + a])) {
        inside_node = false;
        break;
      }
    }
    if (!inside_node) continue;
    const int64_t leaf = tree.leaf[node];
    if (leaf < 0) {
      node_stack.push_back(tree.left[node]);
      node_stack.push_back(tree.right[node]);
      continue;
    }
    const int64_t* items = tree.leaf_items + leaf * tree.leaf_width;
    for (int64_t k = 0; k < tree.leaf_width; ++k) {
      const int64_t cell = items[k];
      if (cell < 0) continue;
      if (cell_mask != nullptr && cell_mask[cell] == 0) continue;
      bool inside_item = true;
      for (int32_t a = 0; a < dim; ++a) {
        if (!(query[a] >= tree.item_min[cell * dim + a] &&
              query[a] <= tree.item_max[cell * dim + a])) {
          inside_item = false;
          break;
        }
      }
      if (inside_item) candidates.push_back(static_cast<int32_t>(cell));
    }
  }
  std::sort(candidates.begin(), candidates.end());
  candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
}

}  // namespace

int32_t locate_polynomial(const phx_mc_mapped_locate_request& req,
                          phx_mc_mapped_locate_output& out) {
  if (req.query_count == 0 || req.cell_count == 0) {
    out.pair_count = 0;
    return PHX_MC_OK;
  }
  std::vector<std::vector<PairRecord>> per_query(static_cast<std::size_t>(req.query_count));
  const int64_t chunks_target = static_cast<int64_t>(req.parallelism) * 4;
  const std::size_t chunk =
      static_cast<std::size_t>(std::max<int64_t>(1, (req.query_count - 1) / chunks_target + 1));
  const int32_t status =
      parallel_for(static_cast<std::size_t>(req.query_count),
                   ParallelRequest{chunk, static_cast<uint32_t>(req.parallelism)},
                   [&](std::size_t begin, std::size_t end, ChunkContext& /*chunk_ctx*/) -> int32_t {
                     GradualNearestScope fp_scope;
                     if (!fp_scope.established()) return PHX_MC_INTERNAL_ERROR;
                     std::vector<int64_t> node_stack;
                     node_stack.reserve(64);
                     std::vector<int32_t> candidates;
                     candidates.reserve(16);
                     for (std::size_t q_u = begin; q_u < end; ++q_u) {
                       const int64_t q = static_cast<int64_t>(q_u);
                       const double* target = req.query_points + q * req.ambient_dim;
                       bool finite = true;
                       for (int32_t a = 0; a < req.ambient_dim; ++a) {
                         if (!std::isfinite(target[a])) {
                           finite = false;
                           break;
                         }
                       }
                       if (!finite) continue;
                       collect_bvh_candidates(*req.tree, req.ambient_dim, req.cell_mask, target,
                                              node_stack, candidates);
                       auto& bucket = per_query[static_cast<std::size_t>(q)];
                       for (int32_t cell : candidates) {
                         locate_one_cell(req, q, cell, target, bucket);
                       }
                     }
                     return PHX_MC_OK;
                   });
  if (status != PHX_MC_OK) return status;

  int64_t total = 0;
  for (const auto& bucket : per_query) {
    total += static_cast<int64_t>(bucket.size());
  }
  out.pair_count = total;
  if (out.pair_points == nullptr) {
    return PHX_MC_OK;
  }
  if (total > out.pair_capacity) {
    return PHX_MC_CAPACITY_EXCEEDED;
  }
  const int32_t rdim = req.ref_dim;
  int64_t pos = 0;
  for (const auto& bucket : per_query) {
    for (const auto& rec : bucket) {
      out.pair_points[pos] = rec.point_idx;
      out.pair_cells[pos] = rec.cell_idx;
      out.pair_status[pos] = rec.status;
      out.pair_residual[pos] = rec.residual;
      out.pair_condition[pos] = rec.condition;
      out.pair_steps[pos] = rec.steps;
      for (int32_t d = 0; d < rdim; ++d) {
        out.pair_reference[pos * rdim + d] = rec.ref[d];
        out.pair_enclosure_lower[pos * rdim + d] = rec.enc_lo[d];
        out.pair_enclosure_upper[pos * rdim + d] = rec.enc_hi[d];
        out.pair_selected_rows[pos * rdim + d] = rec.selected_rows[d];
      }
      ++pos;
    }
  }
  return PHX_MC_OK;
}

int32_t eval_jacobians(int32_t ref_dim, int32_t ambient_dim, int64_t /*cell_count*/,
                       const int64_t* term_offsets, const int32_t* term_exponents,
                       const double* term_coeffs, int64_t count, const int64_t* cell_indices,
                       const double* reference_points, double* out_jacobians) noexcept {
  const int64_t mat_size = static_cast<int64_t>(ambient_dim) * ref_dim;
  for (int64_t row = 0; row < count; ++row) {
    eval_poly_point(ref_dim, ambient_dim, cell_indices[row], term_offsets, term_exponents,
                    term_coeffs, reference_points + row * ref_dim, nullptr,
                    out_jacobians + row * mat_size);
  }
  return PHX_MC_OK;
}

}  // namespace phx::mc::mapped
