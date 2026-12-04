// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// B-Spline / NURBS Boehm knot insertion, Bezier extraction (binary64, outward
// interval, and checked bounded-limb exact rational), and tensor Bernstein products.
#include "bspline_extract.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "capi_guard.hpp"
#include "rounding.hpp"

namespace phx::mc::spline {
namespace {

using phx::mc::geometry::next_down;
using phx::mc::geometry::next_up;

// In-place single Boehm knot insertion into a compact local window.
// `knot_offset` maps a local row index `i_val` to its local knot index `i_val + knot_offset`.
void insert_knot_window_f64(double* vals, int64_t& val_count, int64_t width, double* knots,
                            int64_t& knot_count, int32_t degree, double knot, int64_t span_loc,
                            int64_t first_val, int64_t last_val, int64_t knot_offset) noexcept {
  const std::size_t w = static_cast<std::size_t>(width);
  const int64_t tail_rows = val_count - (last_val - 1);
  if (tail_rows > 0) {
    std::memmove(vals + static_cast<std::size_t>(last_val) * w,
                 vals + static_cast<std::size_t>(last_val - 1) * w,
                 static_cast<std::size_t>(tail_rows) * w * sizeof(double));
  }
  ++val_count;
  for (int64_t i = last_val - 1; i >= first_val; --i) {
    const int64_t ik = i + knot_offset;
    const double alpha = (knot - knots[ik]) / (knots[ik + degree] - knots[ik]);
    const double one_minus = 1.0 - alpha;
    double* curr = vals + static_cast<std::size_t>(i) * w;
    const double* prev = vals + static_cast<std::size_t>(i - 1) * w;
    for (int64_t c = 0; c < width; ++c) {
      curr[c] = alpha * curr[c] + one_minus * prev[c];
    }
  }
  const int64_t tail_knots = knot_count - (span_loc + 1);
  if (tail_knots > 0) {
    std::memmove(knots + span_loc + 2, knots + span_loc + 1,
                 static_cast<std::size_t>(tail_knots) * sizeof(double));
  }
  knots[span_loc + 1] = knot;
  ++knot_count;
}

bool insert_knot_window_interval(double* lower, double* upper, int64_t& val_count, int64_t width,
                                 double* knots, int64_t& knot_count, int32_t degree, double knot,
                                 int64_t span_loc, int64_t first_val, int64_t last_val,
                                 int64_t knot_offset) noexcept {
  const std::size_t w = static_cast<std::size_t>(width);
  const int64_t tail_rows = val_count - (last_val - 1);
  if (tail_rows > 0) {
    std::memmove(lower + static_cast<std::size_t>(last_val) * w,
                 lower + static_cast<std::size_t>(last_val - 1) * w,
                 static_cast<std::size_t>(tail_rows) * w * sizeof(double));
    std::memmove(upper + static_cast<std::size_t>(last_val) * w,
                 upper + static_cast<std::size_t>(last_val - 1) * w,
                 static_cast<std::size_t>(tail_rows) * w * sizeof(double));
  }
  ++val_count;
  for (int64_t i = last_val - 1; i >= first_val; --i) {
    const int64_t ik = i + knot_offset;
    const double num = knot - knots[ik];
    const double den = knots[ik + degree] - knots[ik];
    const double den_lo = next_down(den);
    if (!(den_lo > 0.0)) return false;
    double a_lo = next_down(next_down(num) / next_up(den));
    double a_hi = next_up(next_up(num) / den_lo);
    a_lo = std::fmax(0.0, a_lo);
    a_hi = std::fmin(1.0, a_hi);
    const double o_lo = std::fmax(0.0, next_down(1.0 - a_hi));
    const double o_hi = std::fmin(1.0, next_up(1.0 - a_lo));

    double* lo_c = lower + static_cast<std::size_t>(i) * w;
    double* hi_c = upper + static_cast<std::size_t>(i) * w;
    const double* lo_p = lower + static_cast<std::size_t>(i - 1) * w;
    const double* hi_p = upper + static_cast<std::size_t>(i - 1) * w;
    for (int64_t c = 0; c < width; ++c) {
      const double lc = lo_c[c];
      const double hc = hi_c[c];
      const double lp = lo_p[c];
      const double hp = hi_p[c];
      const double f0 = a_lo * lc;
      const double f1 = a_hi * lc;
      const double f2 = a_lo * hc;
      const double f3 = a_hi * hc;
      const double f_min = std::fmin(std::fmin(f0, f1), std::fmin(f2, f3));
      const double f_max = std::fmax(std::fmax(f0, f1), std::fmax(f2, f3));

      const double s0 = o_lo * lp;
      const double s1 = o_hi * lp;
      const double s2 = o_lo * hp;
      const double s3 = o_hi * hp;
      const double s_min = std::fmin(std::fmin(s0, s1), std::fmin(s2, s3));
      const double s_max = std::fmax(std::fmax(s0, s1), std::fmax(s2, s3));

      lo_c[c] = next_down(next_down(f_min) + next_down(s_min));
      hi_c[c] = next_up(next_up(f_max) + next_up(s_max));
    }
  }
  const int64_t tail_knots = knot_count - (span_loc + 1);
  if (tail_knots > 0) {
    std::memmove(knots + span_loc + 2, knots + span_loc + 1,
                 static_cast<std::size_t>(tail_knots) * sizeof(double));
  }
  knots[span_loc + 1] = knot;
  ++knot_count;
  return true;
}

template <std::size_t N>
bool rat_insert_knot_matrix(std::vector<WideRat<N>>& values, int64_t& ctrl_count, int64_t width,
                            std::vector<WideRat<N>>& knots, int32_t degree,
                            const WideRat<N>& knot) {
  int64_t mult = 0;
  int64_t span = -1;
  for (std::size_t i = 0; i < knots.size(); ++i) {
    int cmp = 0;
    if (!rat_compare(knots[i], knot, cmp)) return false;
    if (cmp == 0) ++mult;
    if (cmp <= 0) span = static_cast<int64_t>(i);
  }
  if (span < degree - 1) return false;
  const int64_t next_ctrl = ctrl_count + 1;
  std::vector<WideRat<N>> inserted(static_cast<std::size_t>(next_ctrl) *
                                   static_cast<std::size_t>(width));
  const int64_t first = span - degree + 1;
  const int64_t last = span - mult + 1;
  for (int64_t i = 0; i < first; ++i) {
    for (int64_t c = 0; c < width; ++c) {
      inserted[static_cast<std::size_t>(i) * width + c] =
          values[static_cast<std::size_t>(i) * width + c];
    }
  }
  for (int64_t i = last; i < next_ctrl; ++i) {
    for (int64_t c = 0; c < width; ++c) {
      inserted[static_cast<std::size_t>(i) * width + c] =
          values[static_cast<std::size_t>(i - 1) * width + c];
    }
  }
  const WideRat<N> one = WideRat<N>::from_int64(1);
  for (int64_t i = first; i < last; ++i) {
    WideRat<N> num;
    WideRat<N> den;
    WideRat<N> alpha;
    WideRat<N> one_minus;
    if (!rat_sub(knot, knots[static_cast<std::size_t>(i)], num) ||
        !rat_sub(knots[static_cast<std::size_t>(i + degree)], knots[static_cast<std::size_t>(i)],
                 den) ||
        !rat_div(num, den, alpha) || !rat_sub(one, alpha, one_minus)) {
      return false;
    }
    for (int64_t c = 0; c < width; ++c) {
      WideRat<N> t1;
      WideRat<N> t2;
      if (!rat_mul(alpha, values[static_cast<std::size_t>(i) * width + c], t1) ||
          !rat_mul(one_minus, values[static_cast<std::size_t>(i - 1) * width + c], t2) ||
          !rat_add(t1, t2, inserted[static_cast<std::size_t>(i) * width + c])) {
        return false;
      }
    }
  }
  values = std::move(inserted);
  ctrl_count = next_ctrl;
  knots.insert(knots.begin() + static_cast<std::ptrdiff_t>(span + 1), knot);
  return true;
}

template <std::size_t N>
int32_t span_extract_exact_typed(int32_t degree, const uint8_t* local_knots_num,
                                 const uint8_t* local_knots_den, uint8_t* out_num,
                                 uint8_t* out_den) {
  const std::size_t wb = WideInt<N>::kBytes;
  if (degree == 0) {
    rat_store(WideRat<N>::from_int64(1), out_num, out_den);
    return PHX_MC_OK;
  }
  const int64_t knot_len = static_cast<int64_t>(2) * degree + 2;
  const int64_t width = static_cast<int64_t>(degree) + 1;
  if (!addressable(knot_len, 1, wb) || !addressable(width, width, wb) ||
      !addressable(3 * width, width, sizeof(WideRat<N>))) {
    return PHX_MC_RANGE_ERROR;
  }
  std::vector<WideRat<N>> knots(static_cast<std::size_t>(knot_len));
  for (int64_t i = 0; i < knot_len; ++i) {
    if (!rat_load(local_knots_num + i * wb, local_knots_den + i * wb,
                  knots[static_cast<std::size_t>(i)])) {
      return PHX_MC_RANGE_ERROR;
    }
    if (i > 0) {
      int cmp = 0;
      if (!rat_compare(knots[static_cast<std::size_t>(i - 1)], knots[static_cast<std::size_t>(i)],
                       cmp)) {
        return PHX_MC_RANGE_ERROR;
      }
      if (cmp > 0) return PHX_MC_INVALID_INPUT;
    }
  }
  const WideRat<N> lower = knots[static_cast<std::size_t>(degree)];
  const WideRat<N> upper = knots[static_cast<std::size_t>(degree + 1)];
  int active_cmp = 0;
  if (!rat_compare(lower, upper, active_cmp)) return PHX_MC_RANGE_ERROR;
  if (active_cmp >= 0) return PHX_MC_INVALID_INPUT;

  const int64_t ctrl_count_init = width;
  int64_t ctrl_count = ctrl_count_init;
  std::vector<WideRat<N>> values(static_cast<std::size_t>(ctrl_count * width));
  for (int64_t i = 0; i < ctrl_count; ++i) {
    values[static_cast<std::size_t>(i * width + i)] = WideRat<N>::from_int64(1);
  }

  const auto count_eq = [&](const WideRat<N>& target) -> int64_t {
    int64_t c = 0;
    for (const auto& k : knots) {
      if (rat_equal(k, target)) ++c;
    }
    return c;
  };
  for (const WideRat<N>& endpoint : {lower, upper}) {
    while (count_eq(endpoint) < degree + 1) {
      if (!rat_insert_knot_matrix(values, ctrl_count, width, knots, degree, endpoint)) {
        return PHX_MC_RANGE_ERROR;
      }
    }
  }

  int64_t begin = 0;
  while (begin < static_cast<int64_t>(knots.size())) {
    int cmp = 0;
    if (!rat_compare(knots[static_cast<std::size_t>(begin)], lower, cmp)) {
      return PHX_MC_RANGE_ERROR;
    }
    if (cmp >= 0) break;
    ++begin;
  }
  // Store transposed: out[control, bernstein] = values[begin + bernstein, control].
  for (int64_t control = 0; control <= degree; ++control) {
    for (int64_t bern = 0; bern <= degree; ++bern) {
      const std::size_t dst = static_cast<std::size_t>(control * width + bern);
      const std::size_t src = static_cast<std::size_t>((begin + bern) * width + control);
      rat_store(values[src], out_num + dst * wb, out_den + dst * wb);
    }
  }
  return PHX_MC_OK;
}

template <std::size_t N>
int32_t basis_extract_exact_typed(int64_t knot_count, int32_t degree, int64_t basis_index,
                                  const uint8_t* knots_num, const uint8_t* knots_den,
                                  const uint8_t* lower_num, const uint8_t* lower_den,
                                  const uint8_t* upper_num, const uint8_t* upper_den,
                                  uint8_t* out_num, uint8_t* out_den) {
  const std::size_t wb = WideInt<N>::kBytes;
  const int64_t deg64 = static_cast<int64_t>(degree);
  const int64_t count = knot_count - deg64 - 1;
  if (count <= 0 || basis_index < 0 || basis_index >= count) return PHX_MC_INVALID_ARGUMENT;
  if (!addressable(knot_count, 1, wb) || !addressable(deg64 + 1, 1, wb) ||
      knot_count > std::numeric_limits<int64_t>::max() - 2 * (deg64 + 1) ||
      !addressable(knot_count + 2 * (deg64 + 1), 1, sizeof(WideRat<N>))) {
    return PHX_MC_RANGE_ERROR;
  }

  std::vector<WideRat<N>> knots(static_cast<std::size_t>(knot_count));
  for (int64_t i = 0; i < knot_count; ++i) {
    if (!rat_load(knots_num + i * wb, knots_den + i * wb, knots[static_cast<std::size_t>(i)])) {
      return PHX_MC_RANGE_ERROR;
    }
    if (i > 0) {
      int cmp = 0;
      if (!rat_compare(knots[static_cast<std::size_t>(i - 1)], knots[static_cast<std::size_t>(i)],
                       cmp)) {
        return PHX_MC_RANGE_ERROR;
      }
      if (cmp > 0) return PHX_MC_INVALID_INPUT;
    }
  }
  WideRat<N> lower;
  WideRat<N> upper;
  if (!rat_load(lower_num, lower_den, lower) || !rat_load(upper_num, upper_den, upper)) {
    return PHX_MC_RANGE_ERROR;
  }

  int cmp_lu = 0;
  if (!rat_compare(lower, upper, cmp_lu)) return PHX_MC_RANGE_ERROR;
  if (cmp_lu >= 0) return PHX_MC_INVALID_INPUT;

  // Outside support check: knots[basis_index] >= upper || knots[basis_index + degree + 1] <= lower.
  int cmp_a = 0;
  int cmp_b = 0;
  if (!rat_compare(knots[static_cast<std::size_t>(basis_index)], upper, cmp_a) ||
      !rat_compare(knots[static_cast<std::size_t>(basis_index + degree + 1)], lower, cmp_b)) {
    return PHX_MC_RANGE_ERROR;
  }
  if (cmp_a >= 0 || cmp_b <= 0) {
    const WideRat<N> zero_r{};
    for (int32_t i = 0; i <= degree; ++i) {
      rat_store(zero_r, out_num + static_cast<std::size_t>(i) * wb,
                out_den + static_cast<std::size_t>(i) * wb);
    }
    return PHX_MC_OK;
  }
  for (const auto& k : knots) {
    int c1 = 0;
    int c2 = 0;
    if (!rat_compare(lower, k, c1) || !rat_compare(k, upper, c2)) return PHX_MC_RANGE_ERROR;
    if (c1 < 0 && c2 < 0) return PHX_MC_INVALID_INPUT;
  }

  // Track only the single column for basis_index (identical to full identity matrix Boehm).
  int64_t ctrl_count = count;
  std::vector<WideRat<N>> coeffs(static_cast<std::size_t>(ctrl_count));
  coeffs[static_cast<std::size_t>(basis_index)] = WideRat<N>::from_int64(1);

  const auto count_eq = [&](const WideRat<N>& target) -> int64_t {
    int64_t c = 0;
    for (const auto& k : knots) {
      if (rat_equal(k, target)) ++c;
    }
    return c;
  };
  for (const WideRat<N>& endpoint : {lower, upper}) {
    while (count_eq(endpoint) < degree + 1) {
      if (!rat_insert_knot_matrix(coeffs, ctrl_count, 1, knots, degree, endpoint)) {
        return PHX_MC_RANGE_ERROR;
      }
    }
  }

  WideRat<N> mid;
  WideRat<N> sum_lu;
  if (!rat_add(lower, upper, sum_lu) || !rat_div(sum_lu, WideRat<N>::from_int64(2), mid)) {
    return PHX_MC_RANGE_ERROR;
  }
  int64_t ub_idx = 0;
  while (ub_idx < static_cast<int64_t>(knots.size())) {
    int cmp = 0;
    if (!rat_compare(knots[static_cast<std::size_t>(ub_idx)], mid, cmp)) {
      return PHX_MC_RANGE_ERROR;
    }
    if (cmp > 0) break;
    ++ub_idx;
  }
  const int64_t span = std::min(std::max<int64_t>(ub_idx - 1, degree),
                                static_cast<int64_t>(knots.size()) - degree - 2);
  const int64_t first = span - degree;
  for (int32_t i = 0; i <= degree; ++i) {
    rat_store(coeffs[static_cast<std::size_t>(first + i)],
              out_num + static_cast<std::size_t>(i) * wb,
              out_den + static_cast<std::size_t>(i) * wb);
  }
  return PHX_MC_OK;
}

template <std::size_t N>
bool build_binomial_row(int32_t degree, std::vector<WideInt<N>>& row) {
  row.assign(static_cast<std::size_t>(degree) + 1, WideInt<N>{});
  row[0] = WideInt<N>::from_uint64(1);
  for (int32_t i = 1; i <= degree; ++i) {
    for (int32_t j = i; j >= 1; --j) {
      WideInt<N> sum;
      if (!checked_add(row[static_cast<std::size_t>(j)], row[static_cast<std::size_t>(j - 1)],
                       sum)) {
        return false;
      }
      row[static_cast<std::size_t>(j)] = sum;
    }
  }
  return true;
}

template <std::size_t N>
bool shared_denominator(const std::vector<WideRat<N>>& values, std::vector<WideInt<N>>& nums,
                        WideInt<N>& common_den) {
  common_den = WideInt<N>::from_uint64(1);
  for (const auto& v : values) {
    if (!wide_checked_lcm(common_den, v.den, common_den)) return false;
  }
  nums.resize(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    WideInt<N> scale;
    if (!wide_exact_div_unsigned(common_den, values[i].den, scale) ||
        !checked_multiply(values[i].num, scale, nums[i])) {
      return false;
    }
  }
  return true;
}

template <std::size_t N>
int32_t bernstein_product_1d_typed(int32_t left_deg, int32_t right_deg, const uint8_t* left_num,
                                   const uint8_t* left_den, const uint8_t* right_num,
                                   const uint8_t* right_den, uint8_t* out_num, uint8_t* out_den) {
  const std::size_t wb = WideInt<N>::kBytes;
  if (left_deg > std::numeric_limits<int32_t>::max() - right_deg - 1) return PHX_MC_RANGE_ERROR;
  const int64_t out_len = static_cast<int64_t>(left_deg) + right_deg + 1;
  if (!addressable(out_len, 1, wb) || !addressable(out_len, 1, sizeof(WideRat<N>))) {
    return PHX_MC_RANGE_ERROR;
  }
  std::vector<WideRat<N>> left(static_cast<std::size_t>(left_deg) + 1);
  std::vector<WideRat<N>> right(static_cast<std::size_t>(right_deg) + 1);
  for (std::size_t i = 0; i < left.size(); ++i) {
    if (!rat_load(left_num + i * wb, left_den + i * wb, left[i])) return PHX_MC_RANGE_ERROR;
  }
  for (std::size_t i = 0; i < right.size(); ++i) {
    if (!rat_load(right_num + i * wb, right_den + i * wb, right[i])) return PHX_MC_RANGE_ERROR;
  }
  std::vector<WideInt<N>> ln, rn;
  WideInt<N> ld, rd;
  if (!shared_denominator(left, ln, ld) || !shared_denominator(right, rn, rd)) {
    return PHX_MC_RANGE_ERROR;
  }
  WideInt<N> common_den;
  if (!checked_multiply(ld, rd, common_den)) return PHX_MC_RANGE_ERROR;

  std::vector<WideInt<N>> bin_l, bin_r, bin_out;
  if (!build_binomial_row(left_deg, bin_l) || !build_binomial_row(right_deg, bin_r) ||
      !build_binomial_row(left_deg + right_deg, bin_out)) {
    return PHX_MC_RANGE_ERROR;
  }

  std::vector<WideInt<N>> sums(static_cast<std::size_t>(left_deg + right_deg) + 1);
  for (int32_t i = 0; i <= left_deg; ++i) {
    if (ln[static_cast<std::size_t>(i)].zero()) continue;
    WideInt<N> lw;
    if (!checked_multiply(bin_l[static_cast<std::size_t>(i)], ln[static_cast<std::size_t>(i)],
                          lw)) {
      return PHX_MC_RANGE_ERROR;
    }
    for (int32_t j = 0; j <= right_deg; ++j) {
      if (rn[static_cast<std::size_t>(j)].zero()) continue;
      WideInt<N> rw;
      WideInt<N> prod;
      if (!checked_multiply(bin_r[static_cast<std::size_t>(j)], rn[static_cast<std::size_t>(j)],
                            rw) ||
          !checked_multiply(lw, rw, prod) ||
          !checked_add(sums[static_cast<std::size_t>(i + j)], prod,
                       sums[static_cast<std::size_t>(i + j)])) {
        return PHX_MC_RANGE_ERROR;
      }
    }
  }
  for (std::size_t k = 0; k < sums.size(); ++k) {
    WideInt<N> den;
    WideRat<N> r;
    if (!checked_multiply(bin_out[k], common_den, den) || !rat_normalize(sums[k], den, r)) {
      return PHX_MC_RANGE_ERROR;
    }
    rat_store(r, out_num + k * wb, out_den + k * wb);
  }
  return PHX_MC_OK;
}

template <std::size_t N>
int32_t bernstein_product_2d_typed(int32_t lu, int32_t lv, int32_t ru, int32_t rv,
                                   const uint8_t* left_num, const uint8_t* left_den,
                                   const uint8_t* right_num, const uint8_t* right_den,
                                   uint8_t* out_num, uint8_t* out_den) {
  const std::size_t wb = WideInt<N>::kBytes;
  if (lu > std::numeric_limits<int32_t>::max() - ru - 1 ||
      lv > std::numeric_limits<int32_t>::max() - rv - 1) {
    return PHX_MC_RANGE_ERROR;
  }
  const int64_t l_rows64 = static_cast<int64_t>(lu) + 1;
  const int64_t l_cols64 = static_cast<int64_t>(lv) + 1;
  const int64_t r_rows64 = static_cast<int64_t>(ru) + 1;
  const int64_t r_cols64 = static_cast<int64_t>(rv) + 1;
  const int64_t o_rows64 = static_cast<int64_t>(lu) + ru + 1;
  const int64_t o_cols64 = static_cast<int64_t>(lv) + rv + 1;
  if (!addressable(l_rows64, l_cols64, wb) || !addressable(r_rows64, r_cols64, wb) ||
      !addressable(o_rows64, o_cols64, wb) ||
      !addressable(o_rows64, o_cols64, sizeof(WideRat<N>))) {
    return PHX_MC_RANGE_ERROR;
  }
  const std::size_t l_rows = static_cast<std::size_t>(l_rows64);
  const std::size_t l_cols = static_cast<std::size_t>(l_cols64);
  const std::size_t r_rows = static_cast<std::size_t>(r_rows64);
  const std::size_t r_cols = static_cast<std::size_t>(r_cols64);
  const std::size_t o_rows = static_cast<std::size_t>(o_rows64);
  const std::size_t o_cols = static_cast<std::size_t>(o_cols64);

  std::vector<WideRat<N>> left(l_rows * l_cols);
  std::vector<WideRat<N>> right(r_rows * r_cols);
  for (std::size_t i = 0; i < left.size(); ++i) {
    if (!rat_load(left_num + i * wb, left_den + i * wb, left[i])) return PHX_MC_RANGE_ERROR;
  }
  for (std::size_t i = 0; i < right.size(); ++i) {
    if (!rat_load(right_num + i * wb, right_den + i * wb, right[i])) return PHX_MC_RANGE_ERROR;
  }

  std::vector<WideInt<N>> ln, rn;
  WideInt<N> ld, rd;
  if (!shared_denominator(left, ln, ld) || !shared_denominator(right, rn, rd)) {
    return PHX_MC_RANGE_ERROR;
  }
  WideInt<N> common_den;
  if (!checked_multiply(ld, rd, common_den)) return PHX_MC_RANGE_ERROR;

  std::vector<WideInt<N>> bin_lu, bin_lv, bin_ru, bin_rv, bin_ou, bin_ov;
  if (!build_binomial_row(lu, bin_lu) || !build_binomial_row(lv, bin_lv) ||
      !build_binomial_row(ru, bin_ru) || !build_binomial_row(rv, bin_rv) ||
      !build_binomial_row(lu + ru, bin_ou) || !build_binomial_row(lv + rv, bin_ov)) {
    return PHX_MC_RANGE_ERROR;
  }

  std::vector<WideInt<N>> right_weighted(r_rows * r_cols);
  for (std::size_t ri = 0; ri < r_rows; ++ri) {
    for (std::size_t rj = 0; rj < r_cols; ++rj) {
      WideInt<N> b;
      if (!checked_multiply(bin_ru[ri], bin_rv[rj], b) ||
          !checked_multiply(b, rn[ri * r_cols + rj], right_weighted[ri * r_cols + rj])) {
        return PHX_MC_RANGE_ERROR;
      }
    }
  }

  std::vector<WideInt<N>> sums(o_rows * o_cols);
  for (std::size_t li = 0; li < l_rows; ++li) {
    for (std::size_t lj = 0; lj < l_cols; ++lj) {
      const WideInt<N>& lval = ln[li * l_cols + lj];
      if (lval.zero()) continue;
      WideInt<N> b;
      WideInt<N> lw;
      if (!checked_multiply(bin_lu[li], bin_lv[lj], b) || !checked_multiply(b, lval, lw)) {
        return PHX_MC_RANGE_ERROR;
      }
      for (std::size_t ri = 0; ri < r_rows; ++ri) {
        for (std::size_t rj = 0; rj < r_cols; ++rj) {
          const WideInt<N>& rw = right_weighted[ri * r_cols + rj];
          if (rw.zero()) continue;
          WideInt<N> prod;
          const std::size_t out_idx = (li + ri) * o_cols + (lj + rj);
          if (!checked_multiply(lw, rw, prod) || !checked_add(sums[out_idx], prod, sums[out_idx])) {
            return PHX_MC_RANGE_ERROR;
          }
        }
      }
    }
  }

  for (std::size_t oi = 0; oi < o_rows; ++oi) {
    for (std::size_t oj = 0; oj < o_cols; ++oj) {
      const std::size_t out_idx = oi * o_cols + oj;
      WideInt<N> bin_p;
      WideInt<N> den;
      WideRat<N> r;
      if (!checked_multiply(bin_ou[oi], bin_ov[oj], bin_p) ||
          !checked_multiply(bin_p, common_den, den) || !rat_normalize(sums[out_idx], den, r)) {
        return PHX_MC_RANGE_ERROR;
      }
      rat_store(r, out_num + out_idx * wb, out_den + out_idx * wb);
    }
  }
  return PHX_MC_OK;
}

}  // namespace

int32_t bezier_extract_f64(int64_t control_count, int64_t trailing_width, int32_t degree,
                           const double* knots_in, const double* controls_in, int64_t max_spans,
                           int64_t* out_span_count, double* out_pieces, double* out_span_bounds) {
  if (control_count <= 0 || trailing_width <= 0 || degree < 1 || max_spans < 0 ||
      knots_in == nullptr || controls_in == nullptr || out_span_count == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (max_spans > 0 && (out_pieces == nullptr || out_span_bounds == nullptr)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  const int64_t deg64 = static_cast<int64_t>(degree);
  if (control_count > std::numeric_limits<int64_t>::max() - deg64 - 1) {
    return PHX_MC_RANGE_ERROR;
  }
  if (!addressable(control_count, trailing_width, sizeof(double))) return PHX_MC_RANGE_ERROR;
  const int64_t knot_len = control_count + deg64 + 1;
  if (!addressable(knot_len, 1, sizeof(double)) ||
      !addressable(deg64 + 1, trailing_width, sizeof(double))) {
    return PHX_MC_RANGE_ERROR;
  }
  const int64_t piece_stride_i64 = (deg64 + 1) * trailing_width;
  if (!addressable(max_spans, piece_stride_i64, sizeof(double)) ||
      !addressable(max_spans, 2, sizeof(double))) {
    return PHX_MC_RANGE_ERROR;
  }
  for (int64_t i = 0; i < knot_len; ++i) {
    if (!std::isfinite(knots_in[i])) return PHX_MC_NONFINITE_INPUT;
    if (i > 0 && knots_in[i] < knots_in[i - 1]) return PHX_MC_INVALID_INPUT;
  }
  const std::size_t ctrl_elems =
      static_cast<std::size_t>(control_count) * static_cast<std::size_t>(trailing_width);
  for (std::size_t i = 0; i < ctrl_elems; ++i) {
    if (!std::isfinite(controls_in[i])) return PHX_MC_NONFINITE_INPUT;
  }

  const double lower = knots_in[deg64];
  const double upper = knots_in[knot_len - deg64 - 1];
  if (!(lower < upper)) return PHX_MC_INVALID_INPUT;

  const std::size_t w = static_cast<std::size_t>(trailing_width);

  // Step 1: Clamp left endpoint `lower` locally in O(p^2 * W) and trim prefix.
  const int64_t lo_begin =
      static_cast<int64_t>(std::lower_bound(knots_in, knots_in + knot_len, lower) - knots_in);
  const int64_t lo_end =
      static_cast<int64_t>(std::upper_bound(knots_in, knots_in + knot_len, lower) - knots_in);
  const int64_t m_lo = lo_end - lo_begin;
  const int64_t r_lo = (m_lo < deg64 + 1) ? (deg64 + 1 - m_lo) : 0;

  std::vector<double> active_knots;
  active_knots.reserve(static_cast<std::size_t>(m_lo + r_lo + (knot_len - lo_end)));
  active_knots.assign(static_cast<std::size_t>(m_lo + r_lo), lower);
  active_knots.insert(active_knots.end(), knots_in + lo_end, knots_in + knot_len);

  const int64_t count_after_lo = r_lo + (control_count - lo_begin);
  std::vector<double> active_vals(static_cast<std::size_t>(count_after_lo) * w);
  if (r_lo > 0) {
    int64_t win_v_cnt = lo_begin;
    int64_t win_k_cnt = lo_begin + deg64;
    std::vector<double> win_v(static_cast<std::size_t>(lo_begin + r_lo) * w);
    std::vector<double> win_k(static_cast<std::size_t>(win_k_cnt + r_lo));
    std::memcpy(win_v.data(), controls_in, static_cast<std::size_t>(lo_begin) * w * sizeof(double));
    std::memcpy(win_k.data(), knots_in, static_cast<std::size_t>(win_k_cnt) * sizeof(double));
    int64_t span = lo_end - 1;
    int64_t mult = m_lo;
    for (int64_t t = 0; t < r_lo; ++t) {
      const int64_t first = span - deg64 + 1;
      const int64_t last = span - mult + 1;
      insert_knot_window_f64(win_v.data(), win_v_cnt, trailing_width, win_k.data(), win_k_cnt,
                             degree, lower, span, first, last, 0);
      ++span;
      ++mult;
    }
    std::memcpy(active_vals.data(), win_v.data() + static_cast<std::size_t>(lo_begin) * w,
                static_cast<std::size_t>(r_lo) * w * sizeof(double));
  }
  if (control_count > lo_begin) {
    std::memcpy(active_vals.data() + static_cast<std::size_t>(r_lo) * w,
                controls_in + static_cast<std::size_t>(lo_begin) * w,
                static_cast<std::size_t>(control_count - lo_begin) * w * sizeof(double));
  }

  // Step 2: Clamp right endpoint `upper` locally in O(p^2 * W) and trim suffix.
  const int64_t hi_begin = static_cast<int64_t>(
      std::lower_bound(active_knots.begin(), active_knots.end(), upper) - active_knots.begin());
  const int64_t hi_end = static_cast<int64_t>(
      std::upper_bound(active_knots.begin(), active_knots.end(), upper) - active_knots.begin());
  const int64_t m_hi = hi_end - hi_begin;
  const int64_t r_hi = (m_hi < deg64 + 1) ? (deg64 + 1 - m_hi) : 0;
  const int64_t active_count = (hi_end + r_hi) - deg64 - 1;
  if (r_hi > 0) {
    const int64_t val_base = hi_end - deg64 - 1;
    const int64_t knot_base = hi_end - deg64;
    int64_t win_v_cnt = hi_begin - val_base;
    int64_t win_k_cnt = (hi_begin + deg64) - knot_base;
    std::vector<double> win_v(static_cast<std::size_t>(win_v_cnt + r_hi) * w);
    std::vector<double> win_k(static_cast<std::size_t>(win_k_cnt + r_hi));
    std::memcpy(win_v.data(), active_vals.data() + static_cast<std::size_t>(val_base) * w,
                static_cast<std::size_t>(win_v_cnt) * w * sizeof(double));
    std::memcpy(win_k.data(), active_knots.data() + static_cast<std::size_t>(knot_base),
                static_cast<std::size_t>(win_k_cnt) * sizeof(double));
    int64_t span_loc = (hi_end - 1) - knot_base;
    int64_t mult = m_hi;
    for (int64_t t = 0; t < r_hi; ++t) {
      const int64_t span_glob = span_loc + knot_base;
      const int64_t first_val = (span_glob - deg64 + 1) - val_base;
      const int64_t last_val = (span_glob - mult + 1) - val_base;
      insert_knot_window_f64(win_v.data(), win_v_cnt, trailing_width, win_k.data(), win_k_cnt,
                             degree, upper, span_loc, first_val, last_val, -1);
      ++span_loc;
      ++mult;
    }
    std::memcpy(active_vals.data() + static_cast<std::size_t>(val_base) * w, win_v.data(),
                static_cast<std::size_t>(r_hi) * w * sizeof(double));
    active_knots.resize(static_cast<std::size_t>(hi_end + r_hi));
    std::fill(active_knots.begin() + static_cast<std::ptrdiff_t>(hi_end), active_knots.end(),
              upper);
  } else {
    active_knots.resize(static_cast<std::size_t>(hi_end));
  }
  active_vals.resize(static_cast<std::size_t>(active_count) * w);

  // Step 3: Single linear scan for distinct breakpoints, multiplicities, and capacity check.
  std::vector<double> breaks;
  std::vector<int64_t> break_end;
  std::vector<int64_t> break_mult;
  const int64_t k_active = static_cast<int64_t>(active_knots.size());
  for (int64_t i = 0; i < k_active; ++i) {
    if (breaks.empty() || breaks.back() != active_knots[static_cast<std::size_t>(i)]) {
      breaks.push_back(active_knots[static_cast<std::size_t>(i)]);
      break_end.push_back(i);
      break_mult.push_back(1);
    } else {
      break_end.back() = i;
      ++break_mult.back();
    }
  }
  const int64_t span_count = static_cast<int64_t>(breaks.size()) - 1;
  *out_span_count = span_count;
  if (span_count > max_spans) return PHX_MC_CAPACITY_EXCEEDED;

  int64_t total_insertions = 0;
  int64_t disc_count = 0;
  for (int64_t j = 1; j < span_count; ++j) {
    const int64_t mult = break_mult[static_cast<std::size_t>(j)];
    if (mult < deg64) {
      total_insertions += (deg64 - mult);
    } else if (mult == deg64 + 1) {
      ++disc_count;
    }
  }
  const int64_t final_ctrl_count = active_count + total_insertions;
  const int64_t expected_count = span_count * deg64 + 1 + disc_count;
  if (final_ctrl_count != expected_count) return PHX_MC_INVALID_INPUT;
  if (!addressable(final_ctrl_count, trailing_width, sizeof(double)) ||
      !addressable(k_active + total_insertions, 1, sizeof(double))) {
    return PHX_MC_RANGE_ERROR;
  }

  // Step 4: Streaming local-window internal knot insertion in O(S * p^2 * W).
  std::vector<double> out_vals(static_cast<std::size_t>(final_ctrl_count) * w);
  std::vector<double> out_knots(static_cast<std::size_t>(k_active + total_insertions));
  int64_t src_k = 0;
  int64_t dst_k = 0;
  int64_t src_v = 0;
  int64_t dst_v = 0;
  int64_t inserted_so_far = 0;
  for (int64_t j = 1; j < span_count; ++j) {
    int64_t mult = break_mult[static_cast<std::size_t>(j)];
    if (mult >= deg64) continue;
    const int64_t r = deg64 - mult;
    const double internal = breaks[static_cast<std::size_t>(j)];
    const int64_t orig_span = break_end[static_cast<std::size_t>(j)];
    const int64_t need_k = std::min(k_active, orig_span + deg64 + 1);
    if (need_k > src_k) {
      std::memcpy(out_knots.data() + dst_k, active_knots.data() + src_k,
                  static_cast<std::size_t>(need_k - src_k) * sizeof(double));
      dst_k += (need_k - src_k);
      src_k = need_k;
    }
    const int64_t need_v = orig_span - mult + 1;
    if (need_v > src_v) {
      std::memcpy(out_vals.data() + static_cast<std::size_t>(dst_v) * w,
                  active_vals.data() + static_cast<std::size_t>(src_v) * w,
                  static_cast<std::size_t>(need_v - src_v) * w * sizeof(double));
      dst_v += (need_v - src_v);
      src_v = need_v;
    }
    int64_t span = orig_span + inserted_so_far;
    for (int64_t t = 0; t < r; ++t) {
      const int64_t first = span - deg64 + 1;
      const int64_t last = span - mult + 1;
      insert_knot_window_f64(out_vals.data(), dst_v, trailing_width, out_knots.data(), dst_k,
                             degree, internal, span, first, last, 0);
      ++span;
      ++mult;
      ++inserted_so_far;
    }
  }
  if (active_count > src_v) {
    std::memcpy(out_vals.data() + static_cast<std::size_t>(dst_v) * w,
                active_vals.data() + static_cast<std::size_t>(src_v) * w,
                static_cast<std::size_t>(active_count - src_v) * w * sizeof(double));
  }

  // Step 5: Emit span Bezier pieces and breakpoint bounds.
  const std::size_t piece_stride = static_cast<std::size_t>(piece_stride_i64);
  int64_t disc_before = 0;
  for (int64_t s = 0; s < span_count; ++s) {
    if (s > 0 && break_mult[static_cast<std::size_t>(s)] == deg64 + 1) {
      ++disc_before;
    }
    const int64_t start = s * deg64 + disc_before;
    std::memcpy(out_pieces + static_cast<std::size_t>(s) * piece_stride,
                out_vals.data() + static_cast<std::size_t>(start) * w,
                piece_stride * sizeof(double));
    out_span_bounds[2 * s] = breaks[static_cast<std::size_t>(s)];
    out_span_bounds[2 * s + 1] = breaks[static_cast<std::size_t>(s + 1)];
  }
  return PHX_MC_OK;
}

int32_t bezier_extract_interval(int64_t control_count, int64_t trailing_width, int32_t degree,
                                const double* knots_in, const double* controls_lower,
                                const double* controls_upper, int64_t max_spans,
                                int64_t* out_span_count, double* out_pieces_lower,
                                double* out_pieces_upper, double* out_span_bounds) {
  if (control_count <= 0 || trailing_width <= 0 || degree < 1 || max_spans < 0 ||
      knots_in == nullptr || controls_lower == nullptr || controls_upper == nullptr ||
      out_span_count == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (max_spans > 0 &&
      (out_pieces_lower == nullptr || out_pieces_upper == nullptr || out_span_bounds == nullptr)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  const int64_t deg64 = static_cast<int64_t>(degree);
  if (control_count > std::numeric_limits<int64_t>::max() - deg64 - 1) {
    return PHX_MC_RANGE_ERROR;
  }
  if (!addressable(control_count, trailing_width, sizeof(double))) return PHX_MC_RANGE_ERROR;
  const int64_t knot_len = control_count + deg64 + 1;
  if (!addressable(knot_len, 1, sizeof(double)) ||
      !addressable(deg64 + 1, trailing_width, sizeof(double))) {
    return PHX_MC_RANGE_ERROR;
  }
  const int64_t piece_stride_i64 = (deg64 + 1) * trailing_width;
  if (!addressable(max_spans, piece_stride_i64, sizeof(double)) ||
      !addressable(max_spans, 2, sizeof(double))) {
    return PHX_MC_RANGE_ERROR;
  }
  for (int64_t i = 0; i < knot_len; ++i) {
    if (!std::isfinite(knots_in[i])) return PHX_MC_NONFINITE_INPUT;
    if (i > 0 && knots_in[i] < knots_in[i - 1]) return PHX_MC_INVALID_INPUT;
  }
  const std::size_t ctrl_elems =
      static_cast<std::size_t>(control_count) * static_cast<std::size_t>(trailing_width);
  for (std::size_t i = 0; i < ctrl_elems; ++i) {
    if (!std::isfinite(controls_lower[i]) || !std::isfinite(controls_upper[i])) {
      return PHX_MC_NONFINITE_INPUT;
    }
    if (controls_lower[i] > controls_upper[i]) return PHX_MC_INVALID_INPUT;
  }

  const double lower = knots_in[deg64];
  const double upper = knots_in[knot_len - deg64 - 1];
  if (!(lower < upper)) return PHX_MC_INVALID_INPUT;

  const std::size_t w = static_cast<std::size_t>(trailing_width);

  // Step 1: Clamp left endpoint `lower` locally in O(p^2 * W) and trim prefix.
  const int64_t lo_begin =
      static_cast<int64_t>(std::lower_bound(knots_in, knots_in + knot_len, lower) - knots_in);
  const int64_t lo_end =
      static_cast<int64_t>(std::upper_bound(knots_in, knots_in + knot_len, lower) - knots_in);
  const int64_t m_lo = lo_end - lo_begin;
  const int64_t r_lo = (m_lo < deg64 + 1) ? (deg64 + 1 - m_lo) : 0;

  std::vector<double> active_knots;
  active_knots.reserve(static_cast<std::size_t>(m_lo + r_lo + (knot_len - lo_end)));
  active_knots.assign(static_cast<std::size_t>(m_lo + r_lo), lower);
  active_knots.insert(active_knots.end(), knots_in + lo_end, knots_in + knot_len);

  const int64_t count_after_lo = r_lo + (control_count - lo_begin);
  std::vector<double> active_lo(static_cast<std::size_t>(count_after_lo) * w);
  std::vector<double> active_hi(static_cast<std::size_t>(count_after_lo) * w);
  if (r_lo > 0) {
    int64_t win_v_cnt = lo_begin;
    int64_t win_k_cnt = lo_begin + deg64;
    std::vector<double> win_lo(static_cast<std::size_t>(lo_begin + r_lo) * w);
    std::vector<double> win_hi(static_cast<std::size_t>(lo_begin + r_lo) * w);
    std::vector<double> win_k(static_cast<std::size_t>(win_k_cnt + r_lo));
    std::memcpy(win_lo.data(), controls_lower,
                static_cast<std::size_t>(lo_begin) * w * sizeof(double));
    std::memcpy(win_hi.data(), controls_upper,
                static_cast<std::size_t>(lo_begin) * w * sizeof(double));
    std::memcpy(win_k.data(), knots_in, static_cast<std::size_t>(win_k_cnt) * sizeof(double));
    int64_t span = lo_end - 1;
    int64_t mult = m_lo;
    for (int64_t t = 0; t < r_lo; ++t) {
      const int64_t first = span - deg64 + 1;
      const int64_t last = span - mult + 1;
      if (!insert_knot_window_interval(win_lo.data(), win_hi.data(), win_v_cnt, trailing_width,
                                       win_k.data(), win_k_cnt, degree, lower, span, first, last,
                                       0)) {
        return PHX_MC_DEGENERATE_INPUT;
      }
      ++span;
      ++mult;
    }
    std::memcpy(active_lo.data(), win_lo.data() + static_cast<std::size_t>(lo_begin) * w,
                static_cast<std::size_t>(r_lo) * w * sizeof(double));
    std::memcpy(active_hi.data(), win_hi.data() + static_cast<std::size_t>(lo_begin) * w,
                static_cast<std::size_t>(r_lo) * w * sizeof(double));
  }
  if (control_count > lo_begin) {
    std::memcpy(active_lo.data() + static_cast<std::size_t>(r_lo) * w,
                controls_lower + static_cast<std::size_t>(lo_begin) * w,
                static_cast<std::size_t>(control_count - lo_begin) * w * sizeof(double));
    std::memcpy(active_hi.data() + static_cast<std::size_t>(r_lo) * w,
                controls_upper + static_cast<std::size_t>(lo_begin) * w,
                static_cast<std::size_t>(control_count - lo_begin) * w * sizeof(double));
  }

  // Step 2: Clamp right endpoint `upper` locally in O(p^2 * W) and trim suffix.
  const int64_t hi_begin = static_cast<int64_t>(
      std::lower_bound(active_knots.begin(), active_knots.end(), upper) - active_knots.begin());
  const int64_t hi_end = static_cast<int64_t>(
      std::upper_bound(active_knots.begin(), active_knots.end(), upper) - active_knots.begin());
  const int64_t m_hi = hi_end - hi_begin;
  const int64_t r_hi = (m_hi < deg64 + 1) ? (deg64 + 1 - m_hi) : 0;
  const int64_t active_count = (hi_end + r_hi) - deg64 - 1;
  if (r_hi > 0) {
    const int64_t val_base = hi_end - deg64 - 1;
    const int64_t knot_base = hi_end - deg64;
    int64_t win_v_cnt = hi_begin - val_base;
    int64_t win_k_cnt = (hi_begin + deg64) - knot_base;
    std::vector<double> win_lo(static_cast<std::size_t>(win_v_cnt + r_hi) * w);
    std::vector<double> win_hi(static_cast<std::size_t>(win_v_cnt + r_hi) * w);
    std::vector<double> win_k(static_cast<std::size_t>(win_k_cnt + r_hi));
    std::memcpy(win_lo.data(), active_lo.data() + static_cast<std::size_t>(val_base) * w,
                static_cast<std::size_t>(win_v_cnt) * w * sizeof(double));
    std::memcpy(win_hi.data(), active_hi.data() + static_cast<std::size_t>(val_base) * w,
                static_cast<std::size_t>(win_v_cnt) * w * sizeof(double));
    std::memcpy(win_k.data(), active_knots.data() + static_cast<std::size_t>(knot_base),
                static_cast<std::size_t>(win_k_cnt) * sizeof(double));
    int64_t span_loc = (hi_end - 1) - knot_base;
    int64_t mult = m_hi;
    for (int64_t t = 0; t < r_hi; ++t) {
      const int64_t span_glob = span_loc + knot_base;
      const int64_t first_val = (span_glob - deg64 + 1) - val_base;
      const int64_t last_val = (span_glob - mult + 1) - val_base;
      if (!insert_knot_window_interval(win_lo.data(), win_hi.data(), win_v_cnt, trailing_width,
                                       win_k.data(), win_k_cnt, degree, upper, span_loc, first_val,
                                       last_val, -1)) {
        return PHX_MC_DEGENERATE_INPUT;
      }
      ++span_loc;
      ++mult;
    }
    std::memcpy(active_lo.data() + static_cast<std::size_t>(val_base) * w, win_lo.data(),
                static_cast<std::size_t>(r_hi) * w * sizeof(double));
    std::memcpy(active_hi.data() + static_cast<std::size_t>(val_base) * w, win_hi.data(),
                static_cast<std::size_t>(r_hi) * w * sizeof(double));
    active_knots.resize(static_cast<std::size_t>(hi_end + r_hi));
    std::fill(active_knots.begin() + static_cast<std::ptrdiff_t>(hi_end), active_knots.end(),
              upper);
  } else {
    active_knots.resize(static_cast<std::size_t>(hi_end));
  }
  active_lo.resize(static_cast<std::size_t>(active_count) * w);
  active_hi.resize(static_cast<std::size_t>(active_count) * w);

  // Step 3: Single linear scan for distinct breakpoints, multiplicities, and capacity check.
  std::vector<double> breaks;
  std::vector<int64_t> break_end;
  std::vector<int64_t> break_mult;
  const int64_t k_active = static_cast<int64_t>(active_knots.size());
  for (int64_t i = 0; i < k_active; ++i) {
    if (breaks.empty() || breaks.back() != active_knots[static_cast<std::size_t>(i)]) {
      breaks.push_back(active_knots[static_cast<std::size_t>(i)]);
      break_end.push_back(i);
      break_mult.push_back(1);
    } else {
      break_end.back() = i;
      ++break_mult.back();
    }
  }
  const int64_t span_count = static_cast<int64_t>(breaks.size()) - 1;
  *out_span_count = span_count;
  if (span_count > max_spans) return PHX_MC_CAPACITY_EXCEEDED;

  int64_t total_insertions = 0;
  int64_t disc_count = 0;
  for (int64_t j = 1; j < span_count; ++j) {
    const int64_t mult = break_mult[static_cast<std::size_t>(j)];
    if (mult < deg64) {
      total_insertions += (deg64 - mult);
    } else if (mult == deg64 + 1) {
      ++disc_count;
    }
  }
  const int64_t final_ctrl_count = active_count + total_insertions;
  const int64_t expected_count = span_count * deg64 + 1 + disc_count;
  if (final_ctrl_count != expected_count) return PHX_MC_INVALID_INPUT;
  if (!addressable(final_ctrl_count, trailing_width, sizeof(double)) ||
      !addressable(k_active + total_insertions, 1, sizeof(double))) {
    return PHX_MC_RANGE_ERROR;
  }

  // Step 4: Streaming local-window internal knot insertion in O(S * p^2 * W).
  std::vector<double> out_lo(static_cast<std::size_t>(final_ctrl_count) * w);
  std::vector<double> out_hi(static_cast<std::size_t>(final_ctrl_count) * w);
  std::vector<double> out_knots(static_cast<std::size_t>(k_active + total_insertions));
  int64_t src_k = 0;
  int64_t dst_k = 0;
  int64_t src_v = 0;
  int64_t dst_v = 0;
  int64_t inserted_so_far = 0;
  for (int64_t j = 1; j < span_count; ++j) {
    int64_t mult = break_mult[static_cast<std::size_t>(j)];
    if (mult >= deg64) continue;
    const int64_t r = deg64 - mult;
    const double internal = breaks[static_cast<std::size_t>(j)];
    const int64_t orig_span = break_end[static_cast<std::size_t>(j)];
    const int64_t need_k = std::min(k_active, orig_span + deg64 + 1);
    if (need_k > src_k) {
      std::memcpy(out_knots.data() + dst_k, active_knots.data() + src_k,
                  static_cast<std::size_t>(need_k - src_k) * sizeof(double));
      dst_k += (need_k - src_k);
      src_k = need_k;
    }
    const int64_t need_v = orig_span - mult + 1;
    if (need_v > src_v) {
      std::memcpy(out_lo.data() + static_cast<std::size_t>(dst_v) * w,
                  active_lo.data() + static_cast<std::size_t>(src_v) * w,
                  static_cast<std::size_t>(need_v - src_v) * w * sizeof(double));
      std::memcpy(out_hi.data() + static_cast<std::size_t>(dst_v) * w,
                  active_hi.data() + static_cast<std::size_t>(src_v) * w,
                  static_cast<std::size_t>(need_v - src_v) * w * sizeof(double));
      dst_v += (need_v - src_v);
      src_v = need_v;
    }
    int64_t span = orig_span + inserted_so_far;
    for (int64_t t = 0; t < r; ++t) {
      const int64_t first = span - deg64 + 1;
      const int64_t last = span - mult + 1;
      if (!insert_knot_window_interval(out_lo.data(), out_hi.data(), dst_v, trailing_width,
                                       out_knots.data(), dst_k, degree, internal, span, first, last,
                                       0)) {
        return PHX_MC_DEGENERATE_INPUT;
      }
      ++span;
      ++mult;
      ++inserted_so_far;
    }
  }
  if (active_count > src_v) {
    std::memcpy(out_lo.data() + static_cast<std::size_t>(dst_v) * w,
                active_lo.data() + static_cast<std::size_t>(src_v) * w,
                static_cast<std::size_t>(active_count - src_v) * w * sizeof(double));
    std::memcpy(out_hi.data() + static_cast<std::size_t>(dst_v) * w,
                active_hi.data() + static_cast<std::size_t>(src_v) * w,
                static_cast<std::size_t>(active_count - src_v) * w * sizeof(double));
  }

  // Step 5: Emit span Bezier pieces and breakpoint bounds.
  const std::size_t piece_stride = static_cast<std::size_t>(piece_stride_i64);
  int64_t disc_before = 0;
  for (int64_t s = 0; s < span_count; ++s) {
    if (s > 0 && break_mult[static_cast<std::size_t>(s)] == deg64 + 1) {
      ++disc_before;
    }
    const int64_t start = s * deg64 + disc_before;
    const std::size_t src_off = static_cast<std::size_t>(start) * w;
    const std::size_t dst_off = static_cast<std::size_t>(s) * piece_stride;
    std::memcpy(out_pieces_lower + dst_off, out_lo.data() + src_off, piece_stride * sizeof(double));
    std::memcpy(out_pieces_upper + dst_off, out_hi.data() + src_off, piece_stride * sizeof(double));
    out_span_bounds[2 * s] = breaks[static_cast<std::size_t>(s)];
    out_span_bounds[2 * s + 1] = breaks[static_cast<std::size_t>(s + 1)];
  }
  return PHX_MC_OK;
}

int32_t span_extract_exact(int32_t degree, int32_t word_limbs, const uint8_t* local_knots_num,
                           const uint8_t* local_knots_den, uint8_t* out_num, uint8_t* out_den) {
  if (degree < 0 || local_knots_num == nullptr || local_knots_den == nullptr ||
      out_num == nullptr || out_den == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  switch (word_limbs) {
    case 4:
      return span_extract_exact_typed<4>(degree, local_knots_num, local_knots_den, out_num,
                                         out_den);
    case 8:
      return span_extract_exact_typed<8>(degree, local_knots_num, local_knots_den, out_num,
                                         out_den);
    case 16:
      return span_extract_exact_typed<16>(degree, local_knots_num, local_knots_den, out_num,
                                          out_den);
    default:
      return PHX_MC_INVALID_ARGUMENT;
  }
}

int32_t basis_extract_exact(int64_t knot_count, int32_t degree, int64_t basis_index,
                            int32_t word_limbs, const uint8_t* knots_num, const uint8_t* knots_den,
                            const uint8_t* lower_num, const uint8_t* lower_den,
                            const uint8_t* upper_num, const uint8_t* upper_den, uint8_t* out_num,
                            uint8_t* out_den) {
  if (knot_count <= 0 || degree < 0 || knots_num == nullptr || knots_den == nullptr ||
      lower_num == nullptr || lower_den == nullptr || upper_num == nullptr ||
      upper_den == nullptr || out_num == nullptr || out_den == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  switch (word_limbs) {
    case 4:
      return basis_extract_exact_typed<4>(knot_count, degree, basis_index, knots_num, knots_den,
                                          lower_num, lower_den, upper_num, upper_den, out_num,
                                          out_den);
    case 8:
      return basis_extract_exact_typed<8>(knot_count, degree, basis_index, knots_num, knots_den,
                                          lower_num, lower_den, upper_num, upper_den, out_num,
                                          out_den);
    case 16:
      return basis_extract_exact_typed<16>(knot_count, degree, basis_index, knots_num, knots_den,
                                           lower_num, lower_den, upper_num, upper_den, out_num,
                                           out_den);
    default:
      return PHX_MC_INVALID_ARGUMENT;
  }
}

int32_t bernstein_product_1d_exact(int32_t left_degree, int32_t right_degree, int32_t word_limbs,
                                   const uint8_t* left_num, const uint8_t* left_den,
                                   const uint8_t* right_num, const uint8_t* right_den,
                                   uint8_t* out_num, uint8_t* out_den) {
  if (left_degree < 0 || right_degree < 0 || left_num == nullptr || left_den == nullptr ||
      right_num == nullptr || right_den == nullptr || out_num == nullptr || out_den == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  switch (word_limbs) {
    case 4:
      return bernstein_product_1d_typed<4>(left_degree, right_degree, left_num, left_den, right_num,
                                           right_den, out_num, out_den);
    case 8:
      return bernstein_product_1d_typed<8>(left_degree, right_degree, left_num, left_den, right_num,
                                           right_den, out_num, out_den);
    case 16:
      return bernstein_product_1d_typed<16>(left_degree, right_degree, left_num, left_den,
                                            right_num, right_den, out_num, out_den);
    default:
      return PHX_MC_INVALID_ARGUMENT;
  }
}

int32_t bernstein_product_2d_exact(int32_t left_u, int32_t left_v, int32_t right_u, int32_t right_v,
                                   int32_t word_limbs, const uint8_t* left_num,
                                   const uint8_t* left_den, const uint8_t* right_num,
                                   const uint8_t* right_den, uint8_t* out_num, uint8_t* out_den) {
  if (left_u < 0 || left_v < 0 || right_u < 0 || right_v < 0 || left_num == nullptr ||
      left_den == nullptr || right_num == nullptr || right_den == nullptr || out_num == nullptr ||
      out_den == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  switch (word_limbs) {
    case 4:
      return bernstein_product_2d_typed<4>(left_u, left_v, right_u, right_v, left_num, left_den,
                                           right_num, right_den, out_num, out_den);
    case 8:
      return bernstein_product_2d_typed<8>(left_u, left_v, right_u, right_v, left_num, left_den,
                                           right_num, right_den, out_num, out_den);
    case 16:
      return bernstein_product_2d_typed<16>(left_u, left_v, right_u, right_v, left_num, left_den,
                                            right_num, right_den, out_num, out_den);
    default:
      return PHX_MC_INVALID_ARGUMENT;
  }
}

}  // namespace phx::mc::spline
