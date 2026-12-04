// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Filtered directed-interval algebraic certification kernels (Layer 0).
// Every floating-point decision uses outward-rounded binary64 interval
// arithmetic under gradual round-to-nearest-even with FP contraction disabled.
#include "algebraic_cert.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <utility>
#include <vector>

#include "deterministic_float.hpp"
#include "directed_interval.hpp"
#include "rounding.hpp"

namespace phx::mc::algebraic {
namespace {

using phx::mc::geometry::next_down;
using phx::mc::geometry::next_up;
using phx::mc::remesh::add;
using phx::mc::remesh::finite;
using phx::mc::remesh::mignitude;
using phx::mc::remesh::multiply;
using phx::mc::remesh::subtract;

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr int64_t kMaxSmaleVisits = 500000;
constexpr int32_t kMaxExactFactorialOrder = 12;
constexpr int32_t kMaxDegree = 1 << 20;
constexpr int64_t kMaxPowerTableEntries = int64_t{1} << 24;

inline Interval whole_line() noexcept { return {-kInf, kInf}; }

inline Interval sanitize_interval(const Interval& iv) noexcept {
  if (std::isnan(iv.lower) || std::isnan(iv.upper) || iv.lower > iv.upper) {
    return whole_line();
  }
  return iv;
}

// Exact TwoSum: a + b = s + e in binary64 round-to-nearest-even.
inline void two_sum(double a, double b, double& s, double& e) noexcept {
  s = a + b;
  const double bv = s - a;
  e = (a - (s - bv)) + (b - bv);
}

// Exact TwoDiff: a - b = s + e in binary64 round-to-nearest-even.
inline void two_diff(double a, double b, double& s, double& e) noexcept {
  s = a - b;
  const double bv = a - s;
  e = (a - (s + bv)) + (bv - b);
}

// Tight outward enclosure [lo, hi] of exact a + b (0 ulp when error-free).
inline Interval exact_add_interval(double a, double b) noexcept {
  double s = 0.0;
  double e = 0.0;
  two_sum(a, b, s, e);
  if (!std::isfinite(s) || std::isnan(e)) {
    const double raw = a + b;
    if (std::isnan(raw)) return whole_line();
    return {next_down(raw), next_up(raw)};
  }
  if (e == 0.0) return {s, s};
  if (e > 0.0) return {s, next_up(s)};
  return {next_down(s), s};
}

// Tight outward enclosure [lo, hi] of exact a - b (0 ulp when error-free).
inline Interval exact_diff_interval(double a, double b) noexcept {
  double s = 0.0;
  double e = 0.0;
  two_diff(a, b, s, e);
  if (!std::isfinite(s) || std::isnan(e)) {
    const double raw = a - b;
    if (std::isnan(raw)) return whole_line();
    return {next_down(raw), next_up(raw)};
  }
  if (e == 0.0) return {s, s};
  if (e > 0.0) return {s, next_up(s)};
  return {next_down(s), s};
}

inline Interval iv_add_safe(const Interval& a, const Interval& b) noexcept {
  if (a.lower == 0.0 && a.upper == 0.0) return b;
  if (b.lower == 0.0 && b.upper == 0.0) return a;
  return sanitize_interval(add(a, b));
}

inline Interval iv_sub_safe(const Interval& a, const Interval& b) noexcept {
  if (b.lower == 0.0 && b.upper == 0.0) return a;
  return sanitize_interval(subtract(a, b));
}

inline Interval iv_mul_safe(const Interval& a, const Interval& b) noexcept {
  if ((a.lower == 0.0 && a.upper == 0.0) || (b.lower == 0.0 && b.upper == 0.0)) {
    return {0.0, 0.0};
  }
  if (a.lower == 1.0 && a.upper == 1.0) return b;
  if (b.lower == 1.0 && b.upper == 1.0) return a;
  return sanitize_interval(multiply(a, b));
}

inline Interval iv_scale(double factor, const Interval& x) noexcept {
  if (factor == 0.0) return {0.0, 0.0};
  if (factor == 1.0) return x;
  if (factor == -1.0) return {-x.upper, -x.lower};
  return iv_mul_safe({factor, factor}, x);
}

inline Interval iv_square(const Interval& x) noexcept {
  if (!finite(x)) return {0.0, kInf};
  const double hi_abs = std::fmax(std::fabs(x.lower), std::fabs(x.upper));
  const double lo_abs =
      (x.lower <= 0.0 && x.upper >= 0.0) ? 0.0 : std::fmin(std::fabs(x.lower), std::fabs(x.upper));
  const double lo_sq = lo_abs == 0.0 ? 0.0 : std::fmax(next_down(lo_abs * lo_abs), 0.0);
  const double hi_sq = hi_abs == 0.0 ? 0.0 : next_up(hi_abs * hi_abs);
  return {lo_sq, hi_sq};
}

inline double directed_nonneg_mul_down(double a, double b) noexcept {
  if (a == 0.0 || b == 0.0) return 0.0;
  return std::fmax(next_down(a * b), 0.0);
}

inline double directed_nonneg_mul_up(double a, double b) noexcept {
  if (a == 0.0 || b == 0.0) return 0.0;
  return next_up(a * b);
}

inline double directed_nonneg_pow_down(double base, int32_t exponent) noexcept {
  double result = 1.0;
  for (int32_t i = 0; i < exponent; ++i) {
    result = directed_nonneg_mul_down(result, base);
  }
  return result;
}

inline double directed_nonneg_pow_up(double base, int32_t exponent) noexcept {
  double result = 1.0;
  for (int32_t i = 0; i < exponent; ++i) {
    result = directed_nonneg_mul_up(result, base);
  }
  return result;
}

struct ComplexInterval {
  Interval re;
  Interval im;
};

inline ComplexInterval complex_mul(const ComplexInterval& a, const ComplexInterval& b) noexcept {
  const Interval rr = iv_mul_safe(a.re, b.re);
  const Interval ii = iv_mul_safe(a.im, b.im);
  const Interval ri = iv_mul_safe(a.re, b.im);
  const Interval ir = iv_mul_safe(a.im, b.re);
  return {iv_sub_safe(rr, ii), iv_add_safe(ri, ir)};
}

inline ComplexInterval complex_add(const ComplexInterval& a, const ComplexInterval& b) noexcept {
  return {iv_add_safe(a.re, b.re), iv_add_safe(a.im, b.im)};
}

inline ComplexInterval complex_scale(double factor, const ComplexInterval& a) noexcept {
  return {iv_scale(factor, a.re), iv_scale(factor, a.im)};
}

// Compute exact integer P(n, k) = n! / (n - k)! if it fits in binary64 exactly (<= 2^53).
inline bool exact_perm_double(int32_t n, int32_t k, double& out) noexcept {
  constexpr uint64_t kExactDoubleLimit = uint64_t{1} << 53;
  uint64_t acc = 1;
  for (int32_t i = 0; i < k; ++i) {
    const auto factor = static_cast<uint64_t>(n - i);
    if (factor > kExactDoubleLimit / acc) return false;
    acc *= factor;
  }
  out = static_cast<double>(acc);
  return true;
}

inline bool exact_factorial_u64(int32_t n, uint64_t& out) noexcept {
  if (n < 0 || n > 20) return false;
  uint64_t acc = 1;
  for (int32_t i = 2; i <= n; ++i) {
    acc *= static_cast<uint64_t>(i);
  }
  out = acc;
  return true;
}

// Outward-rounded power cache for variable j and exponent e in [0, max_exp[j]].
struct PowerTable {
  std::vector<int32_t> max_exp;
  std::vector<int64_t> offsets;
  std::vector<Interval> table;

  int32_t build(int32_t variable_count, int64_t term_count, const int32_t* exponents,
                const double* box_lo, const double* box_hi) {
    max_exp.assign(static_cast<std::size_t>(variable_count), 0);
    for (int64_t t = 0; t < term_count; ++t) {
      const int32_t* row = exponents + t * variable_count;
      for (int32_t j = 0; j < variable_count; ++j) {
        const int32_t e = row[j];
        if (e < 0 || e > kMaxDegree) return PHX_MC_INVALID_ARGUMENT;
        if (e > max_exp[static_cast<std::size_t>(j)]) {
          max_exp[static_cast<std::size_t>(j)] = e;
        }
      }
    }
    offsets.resize(static_cast<std::size_t>(variable_count) + 1, 0);
    for (int32_t j = 0; j < variable_count; ++j) {
      const int64_t span = static_cast<int64_t>(max_exp[static_cast<std::size_t>(j)]) + 1;
      if (span > kMaxPowerTableEntries - offsets[static_cast<std::size_t>(j)]) {
        return PHX_MC_RANGE_ERROR;
      }
      offsets[static_cast<std::size_t>(j) + 1] = offsets[static_cast<std::size_t>(j)] + span;
    }
    table.resize(static_cast<std::size_t>(offsets.back()));
    for (int32_t j = 0; j < variable_count; ++j) {
      const Interval x{box_lo[j], box_hi[j]};
      const int64_t base = offsets[static_cast<std::size_t>(j)];
      for (int32_t e = 0; e <= max_exp[static_cast<std::size_t>(j)]; ++e) {
        table[static_cast<std::size_t>(base + e)] = interval_power(x, e);
      }
    }
    return PHX_MC_OK;
  }

  Interval get(int32_t j, int32_t e) const noexcept {
    return table[static_cast<std::size_t>(offsets[static_cast<std::size_t>(j)] + e)];
  }
};

}  // namespace

Interval interval_power(const Interval& x, int32_t exponent) noexcept {
  if (exponent == 0) return {1.0, 1.0};
  if (exponent == 1) return sanitize_interval(x);
  if (!finite(x)) return whole_line();
  if (exponent == 2) return iv_square(x);

  const auto power_nonneg = [](double base, int32_t exp, bool upward) noexcept -> double {
    if (base == 0.0) return 0.0;
    if (base == 1.0) return 1.0;
    double result = 1.0;
    double factor = base;
    int32_t e = exp;
    while (e > 0) {
      if ((e & 1) != 0) {
        result = upward ? next_up(result * factor) : std::fmax(next_down(result * factor), 0.0);
      }
      e >>= 1;
      if (e > 0) {
        factor = upward ? next_up(factor * factor) : std::fmax(next_down(factor * factor), 0.0);
      }
    }
    return result;
  };

  if ((exponent & 1) == 0) {
    const double hi_abs = std::fmax(std::fabs(x.lower), std::fabs(x.upper));
    const double lo_abs = (x.lower <= 0.0 && x.upper >= 0.0)
                              ? 0.0
                              : std::fmin(std::fabs(x.lower), std::fabs(x.upper));
    return {power_nonneg(lo_abs, exponent, false), power_nonneg(hi_abs, exponent, true)};
  }

  // Odd exponent is strictly increasing on R.
  const auto odd_end = [&](double v, bool upward) noexcept -> double {
    if (v >= 0.0) return power_nonneg(v, exponent, upward);
    // (-|v|)^odd = -(|v|^odd): upward means smaller magnitude, downward means larger magnitude.
    return -power_nonneg(-v, exponent, !upward);
  };
  return {odd_end(x.lower, false), odd_end(x.upper, true)};
}

void point_times_interval(int32_t rows, int32_t inner, int32_t cols, const double* matrix,
                          const double* b_lo, const double* b_hi, double* out_lo,
                          double* out_hi) noexcept {
  const auto total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
  for (std::size_t idx = 0; idx < total; ++idx) {
    out_lo[idx] = 0.0;
    out_hi[idx] = 0.0;
  }
  for (int32_t i = 0; i < rows; ++i) {
    for (int32_t k = 0; k < inner; ++k) {
      const double w = matrix[static_cast<std::size_t>(i) * inner + k];
      if (w == 0.0) continue;
      const std::size_t b_row = static_cast<std::size_t>(k) * cols;
      const std::size_t o_row = static_cast<std::size_t>(i) * cols;
      if (w > 0.0) {
        for (int32_t j = 0; j < cols; ++j) {
          const double p_lo = next_down(w * b_lo[b_row + j]);
          const double p_hi = next_up(w * b_hi[b_row + j]);
          const double s_lo = out_lo[o_row + j] + p_lo;
          const double s_hi = out_hi[o_row + j] + p_hi;
          out_lo[o_row + j] = std::isnan(s_lo) ? -kInf : next_down(s_lo);
          out_hi[o_row + j] = std::isnan(s_hi) ? kInf : next_up(s_hi);
        }
      } else if (w < 0.0) {
        for (int32_t j = 0; j < cols; ++j) {
          const double p_lo = next_down(w * b_hi[b_row + j]);
          const double p_hi = next_up(w * b_lo[b_row + j]);
          const double s_lo = out_lo[o_row + j] + p_lo;
          const double s_hi = out_hi[o_row + j] + p_hi;
          out_lo[o_row + j] = std::isnan(s_lo) ? -kInf : next_down(s_lo);
          out_hi[o_row + j] = std::isnan(s_hi) ? kInf : next_up(s_hi);
        }
      } else {
        // w is NaN.
        for (int32_t j = 0; j < cols; ++j) {
          out_lo[o_row + j] = -kInf;
          out_hi[o_row + j] = kInf;
        }
      }
    }
  }
}

void interval_matmul(int32_t rows, int32_t inner, int32_t cols, const double* a_lo,
                     const double* a_hi, const double* b_lo, const double* b_hi, double* out_lo,
                     double* out_hi) noexcept {
  for (int32_t i = 0; i < rows; ++i) {
    for (int32_t j = 0; j < cols; ++j) {
      Interval acc{0.0, 0.0};
      for (int32_t k = 0; k < inner; ++k) {
        const std::size_t a_idx = static_cast<std::size_t>(i) * inner + k;
        const std::size_t b_idx = static_cast<std::size_t>(k) * cols + j;
        const Interval term = iv_mul_safe({a_lo[a_idx], a_hi[a_idx]}, {b_lo[b_idx], b_hi[b_idx]});
        acc = iv_add_safe(acc, term);
      }
      const std::size_t o_idx = static_cast<std::size_t>(i) * cols + j;
      out_lo[o_idx] = acc.lower;
      out_hi[o_idx] = acc.upper;
    }
  }
}

bool invert_matrix_deterministic(int32_t dim, const double* matrix, double* inverse) {
  if (dim < 1 || matrix == nullptr || inverse == nullptr) return false;
  if (dim <= deterministic::kMaxSmallMatrixDim) {
    return deterministic::invert_small_matrix(dim, matrix, inverse);
  }
  const auto n = static_cast<std::size_t>(dim);
  const std::size_t width = 2 * n;
  std::vector<double> aug(n * width, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      const double v = matrix[i * n + j];
      if (!std::isfinite(v)) return false;
      aug[i * width + j] = v;
    }
    aug[i * width + n + i] = 1.0;
  }
  for (std::size_t col = 0; col < n; ++col) {
    std::size_t pivot_row = col;
    double best = std::fabs(aug[col * width + col]);
    for (std::size_t row = col + 1; row < n; ++row) {
      const double cand = std::fabs(aug[row * width + col]);
      if (cand > best) {
        best = cand;
        pivot_row = row;
      }
    }
    if (!(best > 0.0) || !std::isfinite(best)) return false;
    if (pivot_row != col) {
      for (std::size_t j = 0; j < width; ++j) {
        std::swap(aug[col * width + j], aug[pivot_row * width + j]);
      }
    }
    const double inv_pivot = 1.0 / aug[col * width + col];
    if (!std::isfinite(inv_pivot)) return false;
    for (std::size_t j = 0; j < width; ++j) {
      aug[col * width + j] *= inv_pivot;
    }
    aug[col * width + col] = 1.0;
    for (std::size_t row = 0; row < n; ++row) {
      if (row == col) continue;
      const double factor = aug[row * width + col];
      if (factor == 0.0) continue;
      for (std::size_t j = 0; j < width; ++j) {
        aug[row * width + j] -= factor * aug[col * width + j];
      }
    }
  }
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      const double val = aug[i * width + n + j];
      if (!std::isfinite(val)) return false;
      inverse[i * n + j] = val;
    }
  }
  return true;
}

int32_t poly_eval_interval(int32_t equation_count, int32_t variable_count, int64_t term_count,
                           const int32_t* equation_indices, const int32_t* exponents,
                           const double* coeff_lower, const double* coeff_upper,
                           const double* value_lower, const double* value_upper,
                           const double* deriv_lower, const double* deriv_upper,
                           double* out_val_lower, double* out_val_upper, double* out_jac_lower,
                           double* out_jac_upper, double* out_hess_lower, double* out_hess_upper) {
  const auto eq_n = static_cast<std::size_t>(equation_count);
  const auto var_n = static_cast<std::size_t>(variable_count);
  for (std::size_t e = 0; e < eq_n; ++e) {
    out_val_lower[e] = 0.0;
    out_val_upper[e] = 0.0;
  }
  const bool want_jac =
      deriv_lower != nullptr && out_jac_lower != nullptr && out_jac_upper != nullptr;
  const bool want_hess =
      deriv_lower != nullptr && out_hess_lower != nullptr && out_hess_upper != nullptr;
  if (want_jac) {
    for (std::size_t idx = 0; idx < eq_n * var_n; ++idx) {
      out_jac_lower[idx] = 0.0;
      out_jac_upper[idx] = 0.0;
    }
  }
  if (want_hess) {
    for (std::size_t idx = 0; idx < eq_n * var_n * var_n; ++idx) {
      out_hess_lower[idx] = 0.0;
      out_hess_upper[idx] = 0.0;
    }
  }
  if (term_count == 0) return PHX_MC_OK;

  PowerTable value_powers;
  const int32_t val_tbl_st =
      value_powers.build(variable_count, term_count, exponents, value_lower, value_upper);
  if (val_tbl_st != PHX_MC_OK) return val_tbl_st;
  PowerTable deriv_powers;
  if (want_jac || want_hess) {
    const int32_t deriv_tbl_st =
        deriv_powers.build(variable_count, term_count, exponents, deriv_lower, deriv_upper);
    if (deriv_tbl_st != PHX_MC_OK) return deriv_tbl_st;
  }

  std::vector<std::pair<int32_t, int32_t>> active;
  std::vector<Interval> factors;
  std::vector<Interval> prefix;
  active.reserve(var_n);
  factors.reserve(var_n);
  prefix.reserve(var_n);

  for (int64_t t = 0; t < term_count; ++t) {
    const Interval coeff{coeff_lower[t], coeff_upper[t]};
    if (coeff.lower == 0.0 && coeff.upper == 0.0) continue;
    const int32_t eq = equation_indices[t];
    const int32_t* exp_row = exponents + t * variable_count;
    active.clear();
    for (int32_t j = 0; j < variable_count; ++j) {
      if (exp_row[j] > 0) active.emplace_back(j, exp_row[j]);
    }

    // Value accumulation.
    Interval val = coeff;
    for (const auto& [var, power] : active) {
      val = iv_mul_safe(val, value_powers.get(var, power));
    }
    const Interval prev_v{out_val_lower[eq], out_val_upper[eq]};
    const Interval sum_v = iv_add_safe(prev_v, val);
    out_val_lower[eq] = sum_v.lower;
    out_val_upper[eq] = sum_v.upper;

    if (!want_jac && !want_hess) continue;
    const std::size_t m = active.size();
    if (m == 0) continue;

    factors.resize(m);
    for (std::size_t p = 0; p < m; ++p) {
      factors[p] = deriv_powers.get(active[p].first, active[p].second);
    }

    if (want_jac) {
      prefix.resize(m);
      prefix[0] = coeff;
      for (std::size_t p = 1; p < m; ++p) {
        prefix[p] = iv_mul_safe(prefix[p - 1], factors[p - 1]);
      }
      Interval suffix{1.0, 1.0};
      for (std::size_t p = m; p-- > 0;) {
        const auto [var, power] = active[p];
        Interval partial = deriv_powers.get(var, power - 1);
        partial = iv_scale(static_cast<double>(power), partial);
        partial = iv_mul_safe(prefix[p], partial);
        if (p + 1 < m) partial = iv_mul_safe(partial, suffix);
        const std::size_t j_idx = static_cast<std::size_t>(eq) * var_n + var;
        const Interval sum_j = iv_add_safe({out_jac_lower[j_idx], out_jac_upper[j_idx]}, partial);
        out_jac_lower[j_idx] = sum_j.lower;
        out_jac_upper[j_idx] = sum_j.upper;
        if (p > 0) suffix = iv_mul_safe(factors[p], suffix);
      }
    }

    if (want_hess) {
      for (std::size_t a = 0; a < m; ++a) {
        const auto [var_a, pow_a] = active[a];
        // Diagonal second derivative d^2 / dx_a^2.
        if (pow_a >= 2) {
          Interval prod = iv_mul_safe(coeff, deriv_powers.get(var_a, pow_a - 2));
          prod = iv_scale(static_cast<double>(pow_a), prod);
          prod = iv_scale(static_cast<double>(pow_a - 1), prod);
          for (std::size_t k = 0; k < m; ++k) {
            if (k != a) prod = iv_mul_safe(prod, factors[k]);
          }
          const std::size_t h_idx = (static_cast<std::size_t>(eq) * var_n + var_a) * var_n + var_a;
          const Interval sum_h = iv_add_safe({out_hess_lower[h_idx], out_hess_upper[h_idx]}, prod);
          out_hess_lower[h_idx] = sum_h.lower;
          out_hess_upper[h_idx] = sum_h.upper;
        }
        // Off-diagonal second derivatives d^2 / (dx_a dx_b), a < b (symmetric).
        for (std::size_t b = a + 1; b < m; ++b) {
          const auto [var_b, pow_b] = active[b];
          Interval prod = iv_scale(static_cast<double>(pow_a), coeff);
          prod = iv_scale(static_cast<double>(pow_b), prod);
          prod = iv_mul_safe(prod, deriv_powers.get(var_a, pow_a - 1));
          prod = iv_mul_safe(prod, deriv_powers.get(var_b, pow_b - 1));
          for (std::size_t k = 0; k < m; ++k) {
            if (k != a && k != b) prod = iv_mul_safe(prod, factors[k]);
          }
          const std::size_t h_ab = (static_cast<std::size_t>(eq) * var_n + var_a) * var_n + var_b;
          const std::size_t h_ba = (static_cast<std::size_t>(eq) * var_n + var_b) * var_n + var_a;
          const Interval sum_h = iv_add_safe({out_hess_lower[h_ab], out_hess_upper[h_ab]}, prod);
          out_hess_lower[h_ab] = sum_h.lower;
          out_hess_upper[h_ab] = sum_h.upper;
          out_hess_lower[h_ba] = sum_h.lower;
          out_hess_upper[h_ba] = sum_h.upper;
        }
      }
    }
  }
  return PHX_MC_OK;
}

int32_t smale_alpha_cert(int32_t n, int64_t term_count, const int32_t* equation_indices,
                         const int32_t* exponents, const double* coeff_real,
                         const double* coeff_imag, const double* point_real,
                         const double* point_imag, int32_t gamma_capacity, int32_t* decision,
                         double* beta_sq_upper, int32_t* gamma_count, int32_t* out_orders,
                         double* out_gamma_power_upper) {
  *decision = PHX_MC_CERT_UNDECIDED;
  *beta_sq_upper = kInf;
  *gamma_count = 0;

  bool is_complex = false;
  if (point_imag != nullptr) {
    for (int32_t j = 0; j < n; ++j) {
      if (point_imag[j] != 0.0) {
        is_complex = true;
        break;
      }
    }
  }
  if (!is_complex && coeff_imag != nullptr) {
    for (int64_t t = 0; t < term_count; ++t) {
      if (coeff_imag[t] != 0.0) {
        is_complex = true;
        break;
      }
    }
  }

  // Compute max exponent per variable and guard derivative expansion work.
  std::vector<int32_t> max_exp(static_cast<std::size_t>(n), 0);
  int64_t total_visits = 0;
  for (int64_t t = 0; t < term_count; ++t) {
    const int32_t* exp_row = exponents + t * n;
    int64_t term_visits = 1;
    int64_t degree = 0;
    for (int32_t j = 0; j < n; ++j) {
      const int32_t e = exp_row[j];
      if (e < 0 || e > kMaxDegree) {
        return PHX_MC_INVALID_ARGUMENT;
      }
      if (e > max_exp[static_cast<std::size_t>(j)]) max_exp[static_cast<std::size_t>(j)] = e;
      if (e > kMaxExactFactorialOrder || degree > kMaxExactFactorialOrder - e) {
        return PHX_MC_OK;  // order!^2 exceeds exact double integer range -> escalate
      }
      degree += e;
      const int64_t choices = static_cast<int64_t>(e) + 1;
      if (choices > kMaxSmaleVisits / term_visits) {
        return PHX_MC_OK;  // UNDECIDED -> escalate to exact rational
      }
      term_visits *= choices;
    }
    total_visits += term_visits;
    if (total_visits > kMaxSmaleVisits) {
      return PHX_MC_OK;  // UNDECIDED -> escalate
    }
  }

  // Precompute outward-rounded powers x_j^p for each variable.
  std::vector<std::vector<ComplexInterval>> powers(static_cast<std::size_t>(n));
  for (int32_t j = 0; j < n; ++j) {
    const int32_t hi = max_exp[static_cast<std::size_t>(j)];
    auto& row = powers[static_cast<std::size_t>(j)];
    row.resize(static_cast<std::size_t>(hi) + 1);
    row[0] = {{1.0, 1.0}, {0.0, 0.0}};
    const double pr = point_real[j];
    const double pi = (point_imag != nullptr) ? point_imag[j] : 0.0;
    const ComplexInterval base{{pr, pr}, {pi, pi}};
    if (hi >= 1) row[1] = base;
    for (int32_t p = 2; p <= hi; ++p) {
      row[static_cast<std::size_t>(p)] = complex_mul(row[static_cast<std::size_t>(p) - 1], base);
    }
  }

  // Map multi-index (sorted vector of (var, order)) -> equation-indexed ComplexInterval vector.
  using MultiIndex = std::vector<std::pair<int32_t, int32_t>>;
  std::map<MultiIndex, std::vector<ComplexInterval>> derivatives;
  const ComplexInterval zero_c{{0.0, 0.0}, {0.0, 0.0}};

  std::vector<std::pair<int32_t, int32_t>> active;
  std::vector<int32_t> orders;
  MultiIndex idx;
  for (int64_t t = 0; t < term_count; ++t) {
    const double cr = coeff_real[t];
    const double ci = (coeff_imag != nullptr) ? coeff_imag[t] : 0.0;
    if (cr == 0.0 && ci == 0.0) continue;
    const ComplexInterval scale{{cr, cr}, {ci, ci}};
    const int32_t eq = equation_indices[t];
    const int32_t* exp_row = exponents + t * n;

    active.clear();
    for (int32_t j = 0; j < n; ++j) {
      if (exp_row[j] > 0) active.emplace_back(j, exp_row[j]);
    }
    const std::size_t active_n = active.size();
    orders.assign(active_n, 0);

    while (true) {
      double weight = 1.0;
      bool weight_ok = true;
      ComplexInterval val = scale;
      idx.clear();
      for (std::size_t p = 0; p < active_n; ++p) {
        const auto [var, power] = active[p];
        const int32_t ord = orders[p];
        if (ord > 0) {
          double perm_val = 1.0;
          if (!exact_perm_double(power, ord, perm_val)) {
            weight_ok = false;
            break;
          }
          // Check weight * perm_val stays exact in double (<= 2^53).
          if (weight > (static_cast<double>(uint64_t{1} << 53) / perm_val)) {
            weight_ok = false;
            break;
          }
          weight *= perm_val;
          idx.emplace_back(var, ord);
        }
        val = complex_mul(
            val, powers[static_cast<std::size_t>(var)][static_cast<std::size_t>(power - ord)]);
      }
      if (!weight_ok) return PHX_MC_OK;  // escalate to exact

      auto it = derivatives.find(idx);
      if (it == derivatives.end()) {
        it = derivatives
                 .emplace(idx, std::vector<ComplexInterval>(static_cast<std::size_t>(n), zero_c))
                 .first;
      }
      it->second[static_cast<std::size_t>(eq)] =
          complex_add(it->second[static_cast<std::size_t>(eq)], complex_scale(weight, val));

      // Advance multi-index counter.
      std::size_t pos = active_n;
      while (pos > 0) {
        --pos;
        if (orders[pos] < active[pos].second) {
          ++orders[pos];
          break;
        }
        orders[pos] = 0;
        if (pos == 0) {
          pos = active_n + 1;
          break;
        }
      }
      if (active_n == 0 || pos == active_n + 1) break;
    }
  }

  // Build realified Jacobian M (m x m) and RHS columns (m x num_cols).
  const int32_t m = is_complex ? 2 * n : n;
  std::vector<double> m_lo(static_cast<std::size_t>(m) * m, 0.0);
  std::vector<double> m_hi(static_cast<std::size_t>(m) * m, 0.0);

  for (int32_t j = 0; j < n; ++j) {
    const MultiIndex key{{j, 1}};
    const auto it = derivatives.find(key);
    if (it == derivatives.end()) continue;
    const auto& col = it->second;
    for (int32_t i = 0; i < n; ++i) {
      const ComplexInterval& entry = col[static_cast<std::size_t>(i)];
      if (!finite(entry.re) || !finite(entry.im)) return PHX_MC_OK;
      if (!is_complex) {
        m_lo[static_cast<std::size_t>(i) * m + j] = entry.re.lower;
        m_hi[static_cast<std::size_t>(i) * m + j] = entry.re.upper;
      } else {
        // [[A, -B], [B, A]]
        m_lo[static_cast<std::size_t>(i) * m + j] = entry.re.lower;
        m_hi[static_cast<std::size_t>(i) * m + j] = entry.re.upper;
        m_lo[static_cast<std::size_t>(i) * m + (n + j)] = -entry.im.upper;
        m_hi[static_cast<std::size_t>(i) * m + (n + j)] = -entry.im.lower;
        m_lo[static_cast<std::size_t>(n + i) * m + j] = entry.im.lower;
        m_hi[static_cast<std::size_t>(n + i) * m + j] = entry.im.upper;
        m_lo[static_cast<std::size_t>(n + i) * m + (n + j)] = entry.re.lower;
        m_hi[static_cast<std::size_t>(n + i) * m + (n + j)] = entry.re.upper;
      }
    }
  }

  // Collect columns: col 0 is residual f(x), later cols are |alpha| >= 2.
  struct HigherMeta {
    int32_t order;
    double multiplicity;
  };
  std::vector<const std::vector<ComplexInterval>*> col_ptrs;
  std::vector<HigherMeta> higher_meta;
  const std::vector<ComplexInterval> zero_col(static_cast<std::size_t>(n), zero_c);

  const auto res_it = derivatives.find(MultiIndex{});
  col_ptrs.push_back(res_it == derivatives.end() ? &zero_col : &res_it->second);

  for (const auto& [key, col] : derivatives) {
    int32_t ord_sum = 0;
    for (const auto& [var, ord] : key) {
      (void)var;
      ord_sum += ord;
    }
    if (ord_sum < 2) continue;
    uint64_t num_fact = 1;
    if (!exact_factorial_u64(ord_sum, num_fact)) return PHX_MC_OK;
    uint64_t den_fact = 1;
    for (const auto& [var, ord] : key) {
      (void)var;
      uint64_t f = 1;
      if (!exact_factorial_u64(ord, f)) return PHX_MC_OK;
      den_fact *= f;
    }
    const uint64_t mult = num_fact / den_fact;
    if (mult > (uint64_t{1} << 53)) return PHX_MC_OK;
    col_ptrs.push_back(&col);
    higher_meta.push_back({ord_sum, static_cast<double>(mult)});
  }

  const auto num_cols = static_cast<int32_t>(col_ptrs.size());
  std::vector<double> r_lo(static_cast<std::size_t>(m) * num_cols, 0.0);
  std::vector<double> r_hi(static_cast<std::size_t>(m) * num_cols, 0.0);
  for (int32_t c = 0; c < num_cols; ++c) {
    const auto& col = *col_ptrs[static_cast<std::size_t>(c)];
    for (int32_t i = 0; i < n; ++i) {
      const ComplexInterval& entry = col[static_cast<std::size_t>(i)];
      if (!finite(entry.re) || !finite(entry.im)) return PHX_MC_OK;
      r_lo[static_cast<std::size_t>(i) * num_cols + c] = entry.re.lower;
      r_hi[static_cast<std::size_t>(i) * num_cols + c] = entry.re.upper;
      if (is_complex) {
        r_lo[static_cast<std::size_t>(n + i) * num_cols + c] = entry.im.lower;
        r_hi[static_cast<std::size_t>(n + i) * num_cols + c] = entry.im.upper;
      }
    }
  }

  // Midpoint inversion Y = inv(mid(M)).
  std::vector<double> m_mid(static_cast<std::size_t>(m) * m, 0.0);
  for (std::size_t idx_m = 0; idx_m < m_mid.size(); ++idx_m) {
    m_mid[idx_m] = 0.5 * m_lo[idx_m] + 0.5 * m_hi[idx_m];
    if (!std::isfinite(m_mid[idx_m])) return PHX_MC_OK;
  }
  std::vector<double> inv_y(static_cast<std::size_t>(m) * m, 0.0);
  if (!invert_matrix_deterministic(m, m_mid.data(), inv_y.data())) {
    return PHX_MC_OK;  // UNDECIDED -> exact decides singularity
  }

  // Certify nonsingularity via q >= ||I - Y [M]||_F < 1.
  std::vector<double> ym_lo(static_cast<std::size_t>(m) * m, 0.0);
  std::vector<double> ym_hi(static_cast<std::size_t>(m) * m, 0.0);
  point_times_interval(m, m, m, inv_y.data(), m_lo.data(), m_hi.data(), ym_lo.data(), ym_hi.data());

  double res_frob_sq_hi = 0.0;
  for (int32_t i = 0; i < m; ++i) {
    for (int32_t j = 0; j < m; ++j) {
      const std::size_t idx_ij = static_cast<std::size_t>(i) * m + j;
      const double id_val = (i == j) ? 1.0 : 0.0;
      const double e_lo = next_down(id_val - ym_hi[idx_ij]);
      const double e_hi = next_up(id_val - ym_lo[idx_ij]);
      if (!std::isfinite(e_lo) || !std::isfinite(e_hi)) return PHX_MC_OK;
      const double mag = std::fmax(std::fabs(e_lo), std::fabs(e_hi));
      const double sq = mag == 0.0 ? 0.0 : next_up(mag * mag);
      res_frob_sq_hi = next_up(res_frob_sq_hi + sq);
    }
  }
  const double contraction = next_up(std::sqrt(res_frob_sq_hi));
  if (!(contraction < 1.0) || !std::isfinite(contraction)) {
    return PHX_MC_OK;  // UNDECIDED
  }
  const double one_minus_q_lo = next_down(1.0 - contraction);
  if (!(one_minus_q_lo > 0.0)) return PHX_MC_OK;

  // Approximate solution center z~ = Y * mid(R), then bound ||M^{-1} v||_2^2 per column.
  std::vector<double> center(static_cast<std::size_t>(m) * num_cols, 0.0);
  for (int32_t i = 0; i < m; ++i) {
    for (int32_t c = 0; c < num_cols; ++c) {
      double s = 0.0;
      for (int32_t k = 0; k < m; ++k) {
        const double r_mid = 0.5 * r_lo[static_cast<std::size_t>(k) * num_cols + c] +
                             0.5 * r_hi[static_cast<std::size_t>(k) * num_cols + c];
        s += inv_y[static_cast<std::size_t>(i) * m + k] * r_mid;
      }
      if (!std::isfinite(s)) return PHX_MC_OK;
      center[static_cast<std::size_t>(i) * num_cols + c] = s;
    }
  }

  // Enclose [M] * center: transpose trick or direct interval_matmul([M], [center, center]).
  std::vector<double> mz_lo(static_cast<std::size_t>(m) * num_cols, 0.0);
  std::vector<double> mz_hi(static_cast<std::size_t>(m) * num_cols, 0.0);
  interval_matmul(m, m, num_cols, m_lo.data(), m_hi.data(), center.data(), center.data(),
                  mz_lo.data(), mz_hi.data());

  std::vector<double> diff_lo(static_cast<std::size_t>(m) * num_cols, 0.0);
  std::vector<double> diff_hi(static_cast<std::size_t>(m) * num_cols, 0.0);
  for (std::size_t idx_d = 0; idx_d < diff_lo.size(); ++idx_d) {
    diff_lo[idx_d] = next_down(r_lo[idx_d] - mz_hi[idx_d]);
    diff_hi[idx_d] = next_up(r_hi[idx_d] - mz_lo[idx_d]);
    if (!std::isfinite(diff_lo[idx_d]) || !std::isfinite(diff_hi[idx_d])) return PHX_MC_OK;
  }

  std::vector<double> corr_lo(static_cast<std::size_t>(m) * num_cols, 0.0);
  std::vector<double> corr_hi(static_cast<std::size_t>(m) * num_cols, 0.0);
  point_times_interval(m, m, num_cols, inv_y.data(), diff_lo.data(), diff_hi.data(), corr_lo.data(),
                       corr_hi.data());

  std::vector<double> sq_lo(static_cast<std::size_t>(num_cols), 0.0);
  std::vector<double> sq_hi(static_cast<std::size_t>(num_cols), 0.0);
  for (int32_t c = 0; c < num_cols; ++c) {
    double corr_sq_hi = 0.0;
    double ctr_sq_lo = 0.0;
    double ctr_sq_hi = 0.0;
    for (int32_t i = 0; i < m; ++i) {
      const std::size_t idx_ic = static_cast<std::size_t>(i) * num_cols + c;
      const double cmag = std::fmax(std::fabs(corr_lo[idx_ic]), std::fabs(corr_hi[idx_ic]));
      if (!std::isfinite(cmag)) return PHX_MC_OK;
      corr_sq_hi = next_up(corr_sq_hi + (cmag == 0.0 ? 0.0 : next_up(cmag * cmag)));

      const double cv = std::fabs(center[idx_ic]);
      const double cv_lo = cv == 0.0 ? 0.0 : std::fmax(next_down(cv * cv), 0.0);
      const double cv_hi = cv == 0.0 ? 0.0 : next_up(cv * cv);
      ctr_sq_lo = std::fmax(next_down(ctr_sq_lo + cv_lo), 0.0);
      ctr_sq_hi = next_up(ctr_sq_hi + cv_hi);
    }
    const double radius = next_up(next_up(std::sqrt(corr_sq_hi)) / one_minus_q_lo);
    const double n_lo = std::fmax(next_down(std::sqrt(ctr_sq_lo)), 0.0);
    const double n_hi = next_up(std::sqrt(ctr_sq_hi));
    const double z_lo = std::fmax(next_down(n_lo - radius), 0.0);
    const double z_hi = next_up(n_hi + radius);
    if (!std::isfinite(z_lo) || !std::isfinite(z_hi)) return PHX_MC_OK;
    sq_lo[static_cast<std::size_t>(c)] = z_lo == 0.0 ? 0.0 : std::fmax(next_down(z_lo * z_lo), 0.0);
    sq_hi[static_cast<std::size_t>(c)] = z_hi == 0.0 ? 0.0 : next_up(z_hi * z_hi);
  }

  // Group higher derivative squared norms by order k >= 2.
  std::map<int32_t, std::pair<double, double>> totals;
  for (std::size_t h = 0; h < higher_meta.size(); ++h) {
    const int32_t ord = higher_meta[h].order;
    const double mult = higher_meta[h].multiplicity;
    const double low = directed_nonneg_mul_down(mult, sq_lo[h + 1]);
    const double high = directed_nonneg_mul_up(mult, sq_hi[h + 1]);
    auto& acc = totals[ord];
    acc.first = std::fmax(next_down(acc.first + low), 0.0);
    acc.second = next_up(acc.second + high);
  }

  const auto distinct_orders = static_cast<int32_t>(totals.size());
  *gamma_count = distinct_orders;
  if (distinct_orders > gamma_capacity) {
    return PHX_MC_CAPACITY_EXCEEDED;
  }

  const double beta_lo = sq_lo[0];
  const double beta_hi = sq_hi[0];
  bool accepted = true;
  bool refused = false;
  int32_t out_pos = 0;

  for (const auto& [ord, pair_bounds] : totals) {
    uint64_t fact = 1;
    if (!exact_factorial_u64(ord, fact)) return PHX_MC_OK;
    // fact <= 12! = 479,001,600; fact^2 <= 2.29e17 may exceed 2^53 for ord >= 10,
    // so bracket fact^2 outward in binary64!
    const double f_d = static_cast<double>(fact);
    const double scale_lo = std::fmax(next_down(f_d * f_d), 1.0);
    const double scale_hi = next_up(f_d * f_d);
    const double gamma_lo = std::fmax(next_down(pair_bounds.first / scale_hi), 0.0);
    const double gamma_hi = next_up(pair_bounds.second / scale_lo);
    if (!std::isfinite(gamma_lo) || !std::isfinite(gamma_hi)) return PHX_MC_OK;

    if (out_orders != nullptr) out_orders[out_pos] = ord;
    if (out_gamma_power_upper != nullptr) out_gamma_power_upper[out_pos] = gamma_hi;
    ++out_pos;

    const int32_t power = 2 * (ord - 1);
    const double val_lo =
        directed_nonneg_mul_down(directed_nonneg_pow_down(beta_lo, ord - 1), gamma_lo);
    const double val_hi =
        directed_nonneg_mul_up(directed_nonneg_pow_up(beta_hi, ord - 1), gamma_hi);
    const double thresh_lo = directed_nonneg_pow_down(kAlpha0Lower, power);
    const double thresh_hi = directed_nonneg_pow_up(kAlpha0Upper, power);

    if (val_lo >= thresh_hi) refused = true;
    if (!(val_hi < thresh_lo)) accepted = false;
  }

  *beta_sq_upper = beta_hi;
  if (refused) {
    *decision = PHX_MC_CERT_FALSE;
  } else if (accepted) {
    *decision = PHX_MC_CERT_TRUE;
  } else {
    *decision = PHX_MC_CERT_UNDECIDED;
  }
  return PHX_MC_OK;
}

int32_t krawczyk_cert(int32_t n, int64_t term_count, const int32_t* equation_indices,
                      const int32_t* exponents, const double* coefficients, const double* center,
                      const double* radius, const double* preconditioner, int32_t* decision,
                      double* out_image_lower, double* out_image_upper) {
  *decision = PHX_MC_CERT_UNDECIDED;
  const auto dim = static_cast<std::size_t>(n);
  for (std::size_t i = 0; i < dim; ++i) {
    out_image_lower[i] = -kInf;
    out_image_upper[i] = kInf;
  }

  // Exact outer and inner binary64 brackets of X_i = [center_i - radius_i, center_i + radius_i].
  std::vector<double> box_lo_outer(dim), box_lo_inner(dim);
  std::vector<double> box_hi_inner(dim), box_hi_outer(dim);
  for (std::size_t i = 0; i < dim; ++i) {
    const Interval left = exact_diff_interval(center[i], radius[i]);
    const Interval right = exact_add_interval(center[i], radius[i]);
    if (!finite(left) || !finite(right)) return PHX_MC_OK;
    box_lo_outer[i] = left.lower;
    box_lo_inner[i] = left.upper;
    box_hi_inner[i] = right.lower;
    box_hi_outer[i] = right.upper;
  }

  // Obtain preconditioner Y.
  std::vector<double> inv_y(dim * dim, 0.0);
  if (preconditioner != nullptr) {
    for (std::size_t idx = 0; idx < dim * dim; ++idx) {
      if (!std::isfinite(preconditioner[idx])) return PHX_MC_OK;
      inv_y[idx] = preconditioner[idx];
    }
  } else {
    std::vector<double> dummy_v_lo(dim), dummy_v_hi(dim);
    std::vector<double> cj_lo(dim * dim), cj_hi(dim * dim);
    const int32_t st =
        poly_eval_interval(n, n, term_count, equation_indices, exponents, coefficients,
                           coefficients, center, center, center, center, dummy_v_lo.data(),
                           dummy_v_hi.data(), cj_lo.data(), cj_hi.data(), nullptr, nullptr);
    if (st != PHX_MC_OK) return st;
    std::vector<double> cj_mid(dim * dim);
    for (std::size_t idx = 0; idx < dim * dim; ++idx) {
      cj_mid[idx] = 0.5 * cj_lo[idx] + 0.5 * cj_hi[idx];
      if (!std::isfinite(cj_mid[idx])) return PHX_MC_OK;
    }
    if (!invert_matrix_deterministic(n, cj_mid.data(), inv_y.data())) {
      return PHX_MC_OK;  // UNDECIDED
    }
  }

  // Evaluate f(center) and [J]([box_lo_outer, box_hi_outer]) with outward rounding.
  std::vector<double> res_lo(dim), res_hi(dim);
  std::vector<double> jac_lo(dim * dim), jac_hi(dim * dim);
  const int32_t eval_status =
      poly_eval_interval(n, n, term_count, equation_indices, exponents, coefficients, coefficients,
                         center, center, box_lo_outer.data(), box_hi_outer.data(), res_lo.data(),
                         res_hi.data(), jac_lo.data(), jac_hi.data(), nullptr, nullptr);
  if (eval_status != PHX_MC_OK) return eval_status;

  std::vector<double> shift_lo(dim), shift_hi(dim);
  point_times_interval(n, n, 1, inv_y.data(), res_lo.data(), res_hi.data(), shift_lo.data(),
                       shift_hi.data());

  std::vector<double> prod_lo(dim * dim), prod_hi(dim * dim);
  point_times_interval(n, n, n, inv_y.data(), jac_lo.data(), jac_hi.data(), prod_lo.data(),
                       prod_hi.data());

  std::vector<double> contraction(dim * dim, 0.0);
  for (std::size_t i = 0; i < dim; ++i) {
    for (std::size_t j = 0; j < dim; ++j) {
      const std::size_t idx = i * dim + j;
      const double id_val = (i == j) ? 1.0 : 0.0;
      const double c_lo = next_down(id_val - prod_hi[idx]);
      const double c_hi = next_up(id_val - prod_lo[idx]);
      if (std::isnan(c_lo) || std::isnan(c_hi)) {
        contraction[idx] = kInf;
      } else {
        contraction[idx] = std::fmax(std::fabs(c_lo), std::fabs(c_hi));
      }
    }
  }

  std::vector<double> spread_lo(dim), spread_hi(dim);
  point_times_interval(n, n, 1, contraction.data(), radius, radius, spread_lo.data(),
                       spread_hi.data());

  bool all_finite = true;
  bool strictly_inside = true;
  bool proven_outside = false;
  for (std::size_t i = 0; i < dim; ++i) {
    if (!std::isfinite(shift_lo[i]) || !std::isfinite(shift_hi[i]) ||
        !std::isfinite(spread_hi[i])) {
      all_finite = false;
      break;
    }
    const double newton_lo = next_down(center[i] - shift_hi[i]);
    const double newton_hi = next_up(center[i] - shift_lo[i]);
    const double img_lo = next_down(newton_lo - spread_hi[i]);
    const double img_hi = next_up(newton_hi + spread_hi[i]);
    if (!std::isfinite(img_lo) || !std::isfinite(img_hi)) {
      all_finite = false;
      break;
    }
    out_image_lower[i] = img_lo;
    out_image_upper[i] = img_hi;
    if (!(img_lo > box_lo_inner[i] && img_hi < box_hi_inner[i])) {
      strictly_inside = false;
    }
    // Center Newton image (y - Y f(y)) always lies inside K(X) since 0 in [-r, r].
    if (newton_hi <= box_lo_outer[i] || newton_lo >= box_hi_outer[i]) {
      proven_outside = true;
    }
  }

  if (!all_finite) {
    for (std::size_t i = 0; i < dim; ++i) {
      out_image_lower[i] = -kInf;
      out_image_upper[i] = kInf;
    }
    *decision = PHX_MC_CERT_UNDECIDED;
    return PHX_MC_OK;
  }

  if (strictly_inside) {
    *decision = PHX_MC_CERT_TRUE;
  } else if (proven_outside) {
    *decision = PHX_MC_CERT_FALSE;
  } else {
    *decision = PHX_MC_CERT_UNDECIDED;
  }
  return PHX_MC_OK;
}

int32_t continuation_tube_enclosed(
    int32_t equation_count, int64_t term_count, const int32_t* equation_indices,
    const int32_t* exponents, const double* coeff_lower, const double* coeff_upper,
    const int32_t* unknown_columns, int32_t param_column, double param_lower, double param_upper,
    const double* box_lower, const double* box_upper, const double* center_lower,
    const double* center_upper, const double* radius_lower, const double* radius_upper,
    const double* weight_lower, const double* weight_upper, const double* precond_lower,
    const double* precond_upper, int32_t* decision, double* theta_lower, double* theta_upper,
    double* out_image_lower, double* out_image_upper) {
  *decision = PHX_MC_CERT_UNDECIDED;
  *theta_lower = 0.0;
  *theta_upper = kInf;
  if (equation_count < 1 || equation_count >= std::numeric_limits<int32_t>::max()) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  const auto n = static_cast<std::size_t>(equation_count);
  const int64_t vars64 = static_cast<int64_t>(equation_count) + 1;
  const auto vars = static_cast<std::size_t>(vars64);
  for (std::size_t i = 0; i < n; ++i) {
    out_image_lower[i] = -kInf;
    out_image_upper[i] = kInf;
  }

  // Enclose center = (lo + hi) / 2, radius = (hi - lo) / 2, and contraction weights
  // (weight = radius if radius > 0 else 1). When caller-supplied exact rational
  // enclosures are provided, use them directly so outward-rounded box endpoints
  // cannot corrupt zero-radius coordinates or narrow rational radii.
  std::vector<double> center_lo(n), center_hi(n);
  std::vector<double> rad_lo(n), rad_hi(n);
  std::vector<double> w_lo(n), w_hi(n);
  if (center_lower != nullptr) {
    for (std::size_t i = 0; i < n; ++i) {
      center_lo[i] = center_lower[i];
      center_hi[i] = center_upper[i];
      rad_lo[i] = radius_lower[i];
      rad_hi[i] = radius_upper[i];
      w_lo[i] = weight_lower[i];
      w_hi[i] = weight_upper[i];
    }
  } else {
    for (std::size_t i = 0; i < n; ++i) {
      if (box_lower[i] == box_upper[i]) {
        center_lo[i] = center_hi[i] = box_lower[i];
        rad_lo[i] = rad_hi[i] = 0.0;
        w_lo[i] = w_hi[i] = 1.0;
      } else {
        const Interval s = exact_add_interval(box_lower[i], box_upper[i]);
        const Interval d = exact_diff_interval(box_upper[i], box_lower[i]);
        center_lo[i] = next_down(0.5 * s.lower);
        center_hi[i] = next_up(0.5 * s.upper);
        rad_lo[i] = std::fmax(next_down(0.5 * d.lower), 0.0);
        rad_hi[i] = next_up(0.5 * d.upper);
        if (!std::isfinite(center_lo[i]) || !std::isfinite(center_hi[i]) ||
            !std::isfinite(rad_hi[i])) {
          return PHX_MC_OK;
        }
        w_lo[i] = rad_lo[i];
        w_hi[i] = rad_hi[i];
      }
    }
  }

  // Assemble variable-ordered boxes for center and state over [param_lower, param_upper].
  std::vector<double> center_var_lo(vars), center_var_hi(vars);
  std::vector<double> state_var_lo(vars), state_var_hi(vars);
  for (std::size_t i = 0; i < n; ++i) {
    const auto col = static_cast<std::size_t>(unknown_columns[i]);
    center_var_lo[col] = center_lo[i];
    center_var_hi[col] = center_hi[i];
    state_var_lo[col] = box_lower[i];
    state_var_hi[col] = box_upper[i];
  }
  center_var_lo[static_cast<std::size_t>(param_column)] = param_lower;
  center_var_hi[static_cast<std::size_t>(param_column)] = param_upper;
  state_var_lo[static_cast<std::size_t>(param_column)] = param_lower;
  state_var_hi[static_cast<std::size_t>(param_column)] = param_upper;

  // Evaluate [F](center, [param_lower, param_upper]) and [J](box, [param_lower, param_upper]).
  std::vector<double> val_lo(n), val_hi(n);
  std::vector<double> full_jac_lo(n * vars), full_jac_hi(n * vars);
  const int32_t st = poly_eval_interval(
      equation_count, static_cast<int32_t>(vars64), term_count, equation_indices, exponents,
      coeff_lower, coeff_upper, center_var_lo.data(), center_var_hi.data(), state_var_lo.data(),
      state_var_hi.data(), val_lo.data(), val_hi.data(), full_jac_lo.data(), full_jac_hi.data(),
      nullptr, nullptr);
  if (st != PHX_MC_OK) return st;

  // Extract unknown Jacobian J_x in unknown_columns order, compute mid and radius upper bound.
  std::vector<double> state_jx_lo(n * n), state_jx_hi(n * n);
  std::vector<double> a_mid(n * n), da_hi(n * n);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      const auto col = static_cast<std::size_t>(unknown_columns[j]);
      const double lo = full_jac_lo[i * vars + col];
      const double hi = full_jac_hi[i * vars + col];
      if (!std::isfinite(lo) || !std::isfinite(hi)) return PHX_MC_OK;
      state_jx_lo[i * n + j] = lo;
      state_jx_hi[i * n + j] = hi;
      const double mid = 0.5 * lo + 0.5 * hi;
      a_mid[i * n + j] = mid;
      da_hi[i * n + j] = std::fmax(next_up(hi - mid), next_up(mid - lo));
    }
  }

  // Outer majorant M_hi >= |I - R A_mid| + |R| dA_hi.
  std::vector<double> ra_lo(n * n), ra_hi(n * n);
  interval_matmul(equation_count, equation_count, equation_count, precond_lower, precond_upper,
                  a_mid.data(), a_mid.data(), ra_lo.data(), ra_hi.data());

  std::vector<double> abs_r_hi(n * n);
  for (std::size_t idx = 0; idx < n * n; ++idx) {
    abs_r_hi[idx] = std::fmax(std::fabs(precond_lower[idx]), std::fabs(precond_upper[idx]));
  }

  std::vector<double> m_upper(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      const std::size_t idx = i * n + j;
      const double id_val = (i == j) ? 1.0 : 0.0;
      const double d_lo = next_down(id_val - ra_hi[idx]);
      const double d_hi = next_up(id_val - ra_lo[idx]);
      double res_mag = std::fmax(std::fabs(d_lo), std::fabs(d_hi));
      double rad_term = 0.0;
      for (std::size_t k = 0; k < n; ++k) {
        rad_term =
            next_up(rad_term + directed_nonneg_mul_up(abs_r_hi[i * n + k], da_hi[k * n + j]));
      }
      m_upper[idx] = next_up(res_mag + rad_term);
    }
  }

  // Outer theta_upper = max_i (M_upper * w_hi)_i / w_lo_i.
  double t_hi = 0.0;
  bool outer_valid = true;
  for (std::size_t i = 0; i < n; ++i) {
    double row_sum = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
      row_sum = next_up(row_sum + directed_nonneg_mul_up(m_upper[i * n + j], w_hi[j]));
    }
    if (!(w_lo[i] > 0.0) || !std::isfinite(row_sum)) {
      outer_valid = false;
      t_hi = kInf;
      break;
    }
    t_hi = std::fmax(t_hi, next_up(row_sum / w_lo[i]));
  }
  *theta_upper = t_hi;

  // Compute outer shift = [R] * [F](center, [param_lower, param_upper]) and outer image.
  std::vector<double> shift_lo(n), shift_hi(n);
  interval_matmul(equation_count, equation_count, 1, precond_lower, precond_upper, val_lo.data(),
                  val_hi.data(), shift_lo.data(), shift_hi.data());

  bool certified_true = outer_valid && (t_hi < 1.0);
  for (std::size_t i = 0; i < n; ++i) {
    double spread_hi = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
      spread_hi = next_up(spread_hi + directed_nonneg_mul_up(m_upper[i * n + j], rad_hi[j]));
    }
    if (!std::isfinite(shift_lo[i]) || !std::isfinite(shift_hi[i]) || !std::isfinite(spread_hi)) {
      certified_true = false;
      out_image_lower[i] = -kInf;
      out_image_upper[i] = kInf;
      continue;
    }
    out_image_lower[i] = next_down(next_down(center_lo[i] - shift_hi[i]) - spread_hi);
    out_image_upper[i] = next_up(next_up(center_hi[i] - shift_lo[i]) + spread_hi);
    const double shift_mag = std::fmax(std::fabs(shift_lo[i]), std::fabs(shift_hi[i]));
    const double total_shift_hi =
        (shift_mag == 0.0 && spread_hi == 0.0) ? 0.0 : next_up(shift_mag + spread_hi);
    if (!(total_shift_hi <= rad_lo[i])) {
      certified_true = false;
    }
  }

  // Rigorous lower bound on exact majorant M_exact over the ENTIRE parameter
  // interval [param_lower, param_upper] (never sampling a midpoint that could
  // fall outside a narrow exact rational interval):
  //   1. Exact midpoint A_mid lies in [J_exact](box, T) <= [J_outer](box, [p_lo, p_hi]),
  //      so M_exact >= |I - R A_mid| >= mignitude(I - [R][J_outer](box, [p_lo, p_hi])).
  //   2. For any exact t* in T <= [p_lo, p_hi], center in box implies
  //      J_x(center, t*) in [J_exact](box, T), so by triangle inequality
  //      M_exact >= |I - R J_x(center, t*)| >= mignitude(I - [R][J_outer](center, [p_lo, p_hi])).
  std::vector<double> ctr_val_lo(n), ctr_val_hi(n);
  std::vector<double> ctr_jac_lo(n * vars), ctr_jac_hi(n * vars);
  const int32_t ctr_st = poly_eval_interval(
      equation_count, static_cast<int32_t>(vars64), term_count, equation_indices, exponents,
      coeff_lower, coeff_upper, center_var_lo.data(), center_var_hi.data(), center_var_lo.data(),
      center_var_hi.data(), ctr_val_lo.data(), ctr_val_hi.data(), ctr_jac_lo.data(),
      ctr_jac_hi.data(), nullptr, nullptr);
  if (ctr_st != PHX_MC_OK) return ctr_st;

  std::vector<double> ctr_jx_lo(n * n), ctr_jx_hi(n * n);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      const auto col = static_cast<std::size_t>(unknown_columns[j]);
      ctr_jx_lo[i * n + j] = ctr_jac_lo[i * vars + col];
      ctr_jx_hi[i * n + j] = ctr_jac_hi[i * vars + col];
    }
  }
  std::vector<double> ctr_rj_lo(n * n), ctr_rj_hi(n * n);
  interval_matmul(equation_count, equation_count, equation_count, precond_lower, precond_upper,
                  ctr_jx_lo.data(), ctr_jx_hi.data(), ctr_rj_lo.data(), ctr_rj_hi.data());
  std::vector<double> state_rj_lo(n * n), state_rj_hi(n * n);
  interval_matmul(equation_count, equation_count, equation_count, precond_lower, precond_upper,
                  state_jx_lo.data(), state_jx_hi.data(), state_rj_lo.data(), state_rj_hi.data());

  std::vector<double> m_lower(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      const std::size_t idx = i * n + j;
      const double id_val = (i == j) ? 1.0 : 0.0;
      const double cd_lo = next_down(id_val - ctr_rj_hi[idx]);
      const double cd_hi = next_up(id_val - ctr_rj_lo[idx]);
      const double cm =
          std::isfinite(cd_lo) && std::isfinite(cd_hi) ? mignitude({cd_lo, cd_hi}) : 0.0;
      const double sd_lo = next_down(id_val - state_rj_hi[idx]);
      const double sd_hi = next_up(id_val - state_rj_lo[idx]);
      const double sm =
          std::isfinite(sd_lo) && std::isfinite(sd_hi) ? mignitude({sd_lo, sd_hi}) : 0.0;
      m_lower[idx] = std::fmax(cm, sm);
    }
  }

  // Lower bound on theta_exact: max_i (M_lower * w_lo)_i / w_hi_i.
  double t_lo = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    double row_sum = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
      const double term = directed_nonneg_mul_down(m_lower[i * n + j], w_lo[j]);
      if (term > 0.0) {
        row_sum = row_sum == 0.0 ? term : std::fmax(next_down(row_sum + term), 0.0);
      }
    }
    if (std::isfinite(w_hi[i]) && w_hi[i] > 0.0 && std::isfinite(row_sum) && row_sum > 0.0) {
      t_lo = std::fmax(t_lo, std::fmax(next_down(row_sum / w_hi[i]), 0.0));
    }
  }
  *theta_lower = t_lo;

  // Rigorous lower bound on |shift_exact| over the ENTIRE parameter interval
  // [param_lower, param_upper]: every element of R * [F_exact](center, T) lies
  // in [shift_lo, shift_hi], so max(|s_lo|, |s_hi|) >= mignitude([shift_lo, shift_hi]).
  bool certified_false = (t_lo >= 1.0);
  for (std::size_t i = 0; i < n && !certified_false; ++i) {
    double spread_lo = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
      const double term = directed_nonneg_mul_down(m_lower[i * n + j], rad_lo[j]);
      if (term > 0.0) {
        spread_lo = spread_lo == 0.0 ? term : std::fmax(next_down(spread_lo + term), 0.0);
      }
    }
    const double shift_mig = std::isfinite(shift_lo[i]) && std::isfinite(shift_hi[i])
                                 ? mignitude({shift_lo[i], shift_hi[i]})
                                 : 0.0;
    const double total_lo =
        (spread_lo == 0.0)
            ? shift_mig
            : (shift_mig == 0.0 ? spread_lo : std::fmax(next_down(shift_mig + spread_lo), 0.0));
    if (std::isfinite(rad_hi[i]) && total_lo > rad_hi[i]) {
      certified_false = true;
    }
  }

  if (certified_false) {
    *decision = PHX_MC_CERT_FALSE;
  } else if (certified_true) {
    *decision = PHX_MC_CERT_TRUE;
  } else {
    *decision = PHX_MC_CERT_UNDECIDED;
  }
  return PHX_MC_OK;
}

int32_t continuation_tube(int32_t equation_count, int64_t term_count,
                          const int32_t* equation_indices, const int32_t* exponents,
                          const double* coeff_lower, const double* coeff_upper,
                          const int32_t* unknown_columns, int32_t param_column, double param_lower,
                          double param_upper, const double* box_lower, const double* box_upper,
                          const double* precond_lower, const double* precond_upper,
                          int32_t* decision, double* theta_lower, double* theta_upper,
                          double* out_image_lower, double* out_image_upper) {
  return continuation_tube_enclosed(
      equation_count, term_count, equation_indices, exponents, coeff_lower, coeff_upper,
      unknown_columns, param_column, param_lower, param_upper, box_lower, box_upper, nullptr,
      nullptr, nullptr, nullptr, nullptr, nullptr, precond_lower, precond_upper, decision,
      theta_lower, theta_upper, out_image_lower, out_image_upper);
}

}  // namespace phx::mc::algebraic
