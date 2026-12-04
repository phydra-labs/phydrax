// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Internal C++ declarations for B-Spline/NURBS Boehm knot insertion, Bezier
// extraction, checked wide-integer exact rationals, and tensor Bernstein products.
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "phx_tspline.h"
#include "wide_integer.hpp"

namespace phx::mc::spline {

// Checked bounded-limb exact rational p / q with q > 0 and gcd(|p|, q) == 1.
template <std::size_t N>
struct WideRat {
  WideInt<N> num{};
  WideInt<N> den = WideInt<N>::from_uint64(1);

  bool zero() const noexcept { return num.zero(); }
  bool negative() const noexcept { return num.negative(); }
  bool positive() const noexcept { return !num.zero() && !num.negative(); }

  static WideRat from_int64(int64_t value) noexcept {
    WideRat r;
    r.num = WideInt<N>::from_int64(value);
    r.den = WideInt<N>::from_uint64(1);
    return r;
  }
};

template <std::size_t N>
bool wide_checked_negate(const WideInt<N>& v, WideInt<N>& out) noexcept {
  if (v.zero()) {
    out = WideInt<N>{};
    return true;
  }
  const WideInt<N> neg = wrapping_negate(v);
  if (v.negative() && neg.negative()) return false;
  out = neg;
  return true;
}

template <std::size_t N>
bool wide_checked_abs(const WideInt<N>& v, WideInt<N>& out) noexcept {
  if (!v.negative()) {
    out = v;
    return true;
  }
  return wide_checked_negate(v, out);
}

template <std::size_t N>
int wide_compare_unsigned(const WideInt<N>& a, const WideInt<N>& b) noexcept {
  for (std::size_t i = N; i-- > 0;) {
    if (a.limb[i] != b.limb[i]) return a.limb[i] < b.limb[i] ? -1 : 1;
  }
  return 0;
}

template <std::size_t N>
void wide_sub_unsigned_inplace(WideInt<N>& a, const WideInt<N>& b) noexcept {
  std::uint64_t borrow = 0;
  for (std::size_t i = 0; i < N; ++i) {
    const std::uint64_t bi = b.limb[i];
    const std::uint64_t d1 = a.limb[i] - bi;
    const std::uint64_t b1 = a.limb[i] < bi ? 1 : 0;
    const std::uint64_t d2 = d1 - borrow;
    const std::uint64_t b2 = d1 < borrow ? 1 : 0;
    a.limb[i] = d2;
    borrow = b1 + b2;
  }
}

template <std::size_t N>
void wide_shift_right_inplace(WideInt<N>& a, std::size_t shift) noexcept {
  if (shift == 0) return;
  const std::size_t words = shift / 64;
  const unsigned bits = static_cast<unsigned>(shift % 64);
  if (words >= N) {
    a = WideInt<N>{};
    return;
  }
  for (std::size_t i = 0; i < N - words; ++i) {
    std::uint64_t v = a.limb[i + words] >> bits;
    if (bits != 0 && i + words + 1 < N) {
      v |= a.limb[i + words + 1] << (64 - bits);
    }
    a.limb[i] = v;
  }
  for (std::size_t i = N - words; i < N; ++i) {
    a.limb[i] = 0;
  }
}

template <std::size_t N>
std::size_t wide_ctz(const WideInt<N>& a) noexcept {
  for (std::size_t i = 0; i < N; ++i) {
    if (a.limb[i] != 0) return i * 64 + static_cast<std::size_t>(std::countr_zero(a.limb[i]));
  }
  return 64 * N;
}

template <std::size_t N>
void wide_unsigned_divmod(const WideInt<N>& ua, const WideInt<N>& ub, WideInt<N>& uq,
                          WideInt<N>& ur) noexcept {
  uq = WideInt<N>{};
  ur = WideInt<N>{};
  const std::size_t a_used = used_limbs(ua);
  const std::size_t b_used = used_limbs(ub);
  if (a_used == 0 || wide_compare_unsigned(ua, ub) < 0) {
    ur = ua;
    return;
  }
  if (b_used == 1) {
    const std::uint64_t d = ub.limb[0];
    std::uint64_t rem = 0;
    for (std::size_t i = a_used; i-- > 0;) {
      uq.limb[i] = divide_wide(ua.limb[i], d, rem);
    }
    ur.limb[0] = rem;
    return;
  }
  const std::size_t total_bits =
      (a_used - 1) * 64 + static_cast<std::size_t>(64 - std::countl_zero(ua.limb[a_used - 1]));
  for (std::size_t bit = total_bits; bit-- > 0;) {
    std::uint64_t carry = (ua.limb[bit / 64] >> (bit % 64)) & 1u;
    for (std::size_t i = 0; i < N; ++i) {
      const std::uint64_t next_carry = ur.limb[i] >> 63;
      ur.limb[i] = (ur.limb[i] << 1) | carry;
      carry = next_carry;
    }
    if (wide_compare_unsigned(ur, ub) >= 0) {
      wide_sub_unsigned_inplace(ur, ub);
      uq.limb[bit / 64] |= std::uint64_t{1} << (bit % 64);
    }
  }
}

// Binary GCD (Stein's algorithm) on nonnegative WideInt<N> values.
template <std::size_t N>
WideInt<N> wide_gcd_unsigned(WideInt<N> u, WideInt<N> v) noexcept {
  if (u.zero()) return v;
  if (v.zero()) return u;
  const std::size_t u_tz = wide_ctz(u);
  const std::size_t v_tz = wide_ctz(v);
  const std::size_t common = u_tz < v_tz ? u_tz : v_tz;
  wide_shift_right_inplace(u, u_tz);
  wide_shift_right_inplace(v, v_tz);
  while (true) {
    const int cmp = wide_compare_unsigned(u, v);
    if (cmp == 0) break;
    if (cmp > 0) std::swap(u, v);
    wide_sub_unsigned_inplace(v, u);
    wide_shift_right_inplace(v, wide_ctz(v));
  }
  WideInt<N> out;
  // common <= 64*N - 1 since both inputs were nonzero nonnegative signed values.
  (void)checked_shift_left(u, static_cast<int>(common), out);
  return out;
}

template <std::size_t N>
bool wide_exact_div_unsigned(const WideInt<N>& ua, const WideInt<N>& ub,
                             WideInt<N>& uq_out) noexcept {
  if (ub.zero()) return false;
  WideInt<N> ur;
  wide_unsigned_divmod(ua, ub, uq_out, ur);
  return ur.zero();
}

template <std::size_t N>
bool rat_normalize(WideInt<N> num, WideInt<N> den, WideRat<N>& out) noexcept {
  if (den.zero()) return false;
  if (num.zero()) {
    out.num = WideInt<N>{};
    out.den = WideInt<N>::from_uint64(1);
    return true;
  }
  bool neg = num.negative() != den.negative();
  WideInt<N> un;
  WideInt<N> ud;
  if (!wide_checked_abs(num, un) || !wide_checked_abs(den, ud)) return false;
  const WideInt<N> g = wide_gcd_unsigned(un, ud);
  WideInt<N> rn;
  WideInt<N> rd;
  if (!wide_exact_div_unsigned(un, g, rn) || !wide_exact_div_unsigned(ud, g, rd)) return false;
  if (rn.negative() || rd.negative()) return false;
  if (neg) {
    if (!wide_checked_negate(rn, out.num)) return false;
  } else {
    out.num = rn;
  }
  out.den = rd;
  return true;
}

template <std::size_t N>
bool rat_load(const uint8_t* num_ptr, const uint8_t* den_ptr, WideRat<N>& out) noexcept {
  const WideInt<N> n = WideInt<N>::load(num_ptr);
  const WideInt<N> d = WideInt<N>::load(den_ptr);
  if (d.zero() || d.negative()) return false;
  return rat_normalize(n, d, out);
}

template <std::size_t N>
void rat_store(const WideRat<N>& r, uint8_t* num_ptr, uint8_t* den_ptr) noexcept {
  r.num.store(num_ptr);
  r.den.store(den_ptr);
}

template <std::size_t N>
bool rat_add(const WideRat<N>& a, const WideRat<N>& b, WideRat<N>& out) noexcept {
  if (a.zero()) {
    out = b;
    return true;
  }
  if (b.zero()) {
    out = a;
    return true;
  }
  const WideInt<N> g = wide_gcd_unsigned(a.den, b.den);
  WideInt<N> da;
  WideInt<N> db;
  if (!wide_exact_div_unsigned(a.den, g, da) || !wide_exact_div_unsigned(b.den, g, db)) {
    return false;
  }
  WideInt<N> t1;
  WideInt<N> t2;
  WideInt<N> sum_num;
  WideInt<N> new_den;
  if (!checked_multiply(a.num, db, t1) || !checked_multiply(b.num, da, t2) ||
      !checked_add(t1, t2, sum_num) || !checked_multiply(a.den, db, new_den)) {
    return false;
  }
  return rat_normalize(sum_num, new_den, out);
}

template <std::size_t N>
bool rat_sub(const WideRat<N>& a, const WideRat<N>& b, WideRat<N>& out) noexcept {
  if (b.zero()) {
    out = a;
    return true;
  }
  WideRat<N> neg_b;
  if (!wide_checked_negate(b.num, neg_b.num)) return false;
  neg_b.den = b.den;
  return rat_add(a, neg_b, out);
}

template <std::size_t N>
bool rat_mul(const WideRat<N>& a, const WideRat<N>& b, WideRat<N>& out) noexcept {
  if (a.zero() || b.zero()) {
    out = WideRat<N>{};
    return true;
  }
  WideInt<N> ua;
  WideInt<N> ub;
  if (!wide_checked_abs(a.num, ua) || !wide_checked_abs(b.num, ub)) return false;
  const WideInt<N> g1 = wide_gcd_unsigned(ua, b.den);
  const WideInt<N> g2 = wide_gcd_unsigned(ub, a.den);
  WideInt<N> an;
  WideInt<N> bd;
  WideInt<N> bn;
  WideInt<N> ad;
  if (!wide_exact_div_unsigned(ua, g1, an) || !wide_exact_div_unsigned(b.den, g1, bd) ||
      !wide_exact_div_unsigned(ub, g2, bn) || !wide_exact_div_unsigned(a.den, g2, ad)) {
    return false;
  }
  WideInt<N> pn;
  WideInt<N> pd;
  if (!checked_multiply(an, bn, pn) || !checked_multiply(ad, bd, pd)) return false;
  if (pn.negative() || pd.negative()) return false;
  if (a.negative() != b.negative()) {
    if (!wide_checked_negate(pn, out.num)) return false;
  } else {
    out.num = pn;
  }
  out.den = pd;
  return true;
}

template <std::size_t N>
bool rat_div(const WideRat<N>& a, const WideRat<N>& b, WideRat<N>& out) noexcept {
  if (b.zero()) return false;
  WideRat<N> inv_b;
  if (!rat_normalize(b.den, b.num, inv_b)) return false;
  return rat_mul(a, inv_b, out);
}

// Three-way comparison of normalized WideRat<N>: returns false on overflow.
template <std::size_t N>
bool rat_compare(const WideRat<N>& a, const WideRat<N>& b, int& cmp) noexcept {
  if (a.negative() != b.negative()) {
    cmp = a.negative() ? -1 : 1;
    return true;
  }
  if (a.zero()) {
    cmp = b.zero() ? 0 : (b.negative() ? 1 : -1);
    return true;
  }
  if (b.zero()) {
    cmp = a.negative() ? -1 : 1;
    return true;
  }
  WideInt<N> lhs;
  WideInt<N> rhs;
  if (!checked_multiply(a.num, b.den, lhs) || !checked_multiply(b.num, a.den, rhs)) {
    return false;
  }
  cmp = compare(lhs, rhs);
  return true;
}

template <std::size_t N>
bool rat_equal(const WideRat<N>& a, const WideRat<N>& b) noexcept {
  return compare(a.num, b.num) == 0 && compare(a.den, b.den) == 0;
}

template <std::size_t N>
bool wide_checked_lcm(const WideInt<N>& a, const WideInt<N>& b, WideInt<N>& out) noexcept {
  if (a.zero() || b.zero()) {
    out = WideInt<N>{};
    return true;
  }
  WideInt<N> ua;
  WideInt<N> ub;
  if (!wide_checked_abs(a, ua) || !wide_checked_abs(b, ub)) return false;
  const WideInt<N> g = wide_gcd_unsigned(ua, ub);
  WideInt<N> q;
  if (!wide_exact_div_unsigned(ua, g, q)) return false;
  return checked_multiply(q, ub, out);
}

int32_t bezier_extract_f64(int64_t control_count, int64_t trailing_width, int32_t degree,
                           const double* knots, const double* controls, int64_t max_spans,
                           int64_t* out_span_count, double* out_pieces, double* out_span_bounds);

int32_t bezier_extract_interval(int64_t control_count, int64_t trailing_width, int32_t degree,
                                const double* knots, const double* controls_lower,
                                const double* controls_upper, int64_t max_spans,
                                int64_t* out_span_count, double* out_pieces_lower,
                                double* out_pieces_upper, double* out_span_bounds);

int32_t span_extract_exact(int32_t degree, int32_t word_limbs, const uint8_t* local_knots_num,
                           const uint8_t* local_knots_den, uint8_t* out_num, uint8_t* out_den);

int32_t basis_extract_exact(int64_t knot_count, int32_t degree, int64_t basis_index,
                            int32_t word_limbs, const uint8_t* knots_num, const uint8_t* knots_den,
                            const uint8_t* lower_num, const uint8_t* lower_den,
                            const uint8_t* upper_num, const uint8_t* upper_den, uint8_t* out_num,
                            uint8_t* out_den);

int32_t bernstein_product_1d_exact(int32_t left_degree, int32_t right_degree, int32_t word_limbs,
                                   const uint8_t* left_num, const uint8_t* left_den,
                                   const uint8_t* right_num, const uint8_t* right_den,
                                   uint8_t* out_num, uint8_t* out_den);

int32_t bernstein_product_2d_exact(int32_t left_u, int32_t left_v, int32_t right_u, int32_t right_v,
                                   int32_t word_limbs, const uint8_t* left_num,
                                   const uint8_t* left_den, const uint8_t* right_num,
                                   const uint8_t* right_den, uint8_t* out_num, uint8_t* out_den);

}  // namespace phx::mc::spline
