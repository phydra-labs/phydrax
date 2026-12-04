// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Adaptive implicit surface discovery, multi-probe edge bisection, exact binary64-integer
// Newell ear-clipping, orientation certification, and full cell contouring.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "floating_point_mode.hpp"
#include "phx_geom_base.h"
#include "phx_mesh_wave2.h"
#include "rounding.hpp"

namespace phx::mc::implicit_disc {

namespace {

// ------------------------------------------------ Self-contained BigInt

struct BigInt {
  bool neg = false;
  std::vector<uint64_t> limbs;  // little-endian unsigned magnitude

  void trim() noexcept {
    while (!limbs.empty() && limbs.back() == 0)
      limbs.pop_back();
    if (limbs.empty()) neg = false;
  }

  bool is_zero() const noexcept { return limbs.empty(); }

  static BigInt from_int64(int64_t v) {
    BigInt r;
    if (v == 0) return r;
    if (v < 0) {
      r.neg = true;
      const uint64_t mag = static_cast<uint64_t>(-(v + 1)) + 1ULL;
      r.limbs.push_back(mag);
    } else {
      r.limbs.push_back(static_cast<uint64_t>(v));
    }
    return r;
  }

  static BigInt from_uint64(uint64_t v) {
    BigInt r;
    if (v != 0) r.limbs.push_back(v);
    return r;
  }

  int64_t bit_length() const noexcept {
    if (limbs.empty()) return 0;
    const uint64_t top = limbs.back();
    const int top_bits = 64 - std::countl_zero(top);
    return static_cast<int64_t>((limbs.size() - 1) * 64) + top_bits;
  }

  bool test_bit(int64_t bit) const noexcept {
    if (bit < 0) return false;
    const std::size_t idx = static_cast<std::size_t>(bit / 64);
    if (idx >= limbs.size()) return false;
    return ((limbs[idx] >> (bit % 64)) & 1ULL) != 0;
  }

  bool any_bit_below(int64_t limit) const noexcept {
    if (limit <= 0 || limbs.empty()) return false;
    const std::size_t full_words = std::min(static_cast<std::size_t>(limit / 64), limbs.size());
    for (std::size_t i = 0; i < full_words; ++i) {
      if (limbs[i] != 0) return true;
    }
    const int rem = static_cast<int>(limit % 64);
    if (rem > 0 && full_words < limbs.size()) {
      const uint64_t mask = (uint64_t{1} << rem) - 1ULL;
      if ((limbs[full_words] & mask) != 0) return true;
    }
    return false;
  }

  uint64_t extract_shifted_u64(int64_t shift) const noexcept {
    if (limbs.empty()) return 0;
    if (shift <= 0) {
      return limbs[0] << static_cast<int>(-shift);
    }
    const std::size_t word = static_cast<std::size_t>(shift / 64);
    const int rem = static_cast<int>(shift % 64);
    if (word >= limbs.size()) return 0;
    uint64_t v = limbs[word] >> rem;
    if (rem > 0 && word + 1 < limbs.size()) {
      v |= limbs[word + 1] << (64 - rem);
    }
    return v;
  }

  static int cmp_abs(const BigInt& a, const BigInt& b) noexcept {
    if (a.limbs.size() != b.limbs.size()) return a.limbs.size() < b.limbs.size() ? -1 : 1;
    for (std::size_t i = a.limbs.size(); i > 0; --i) {
      if (a.limbs[i - 1] != b.limbs[i - 1]) {
        return a.limbs[i - 1] < b.limbs[i - 1] ? -1 : 1;
      }
    }
    return 0;
  }

  static int cmp(const BigInt& a, const BigInt& b) noexcept {
    if (a.neg != b.neg) return a.neg ? -1 : 1;
    const int c = cmp_abs(a, b);
    return a.neg ? -c : c;
  }

  static std::vector<uint64_t> add_mag(const std::vector<uint64_t>& a,
                                       const std::vector<uint64_t>& b) {
    const std::size_t n = std::max(a.size(), b.size());
    std::vector<uint64_t> out(n, 0);
    unsigned __int128 carry = 0;
    for (std::size_t i = 0; i < n; ++i) {
      const unsigned __int128 av = i < a.size() ? a[i] : 0;
      const unsigned __int128 bv = i < b.size() ? b[i] : 0;
      const unsigned __int128 s = av + bv + carry;
      out[i] = static_cast<uint64_t>(s);
      carry = s >> 64;
    }
    if (carry != 0) out.push_back(static_cast<uint64_t>(carry));
    return out;
  }

  // Assumes |a| >= |b|.
  static std::vector<uint64_t> sub_mag(const std::vector<uint64_t>& a,
                                       const std::vector<uint64_t>& b) {
    std::vector<uint64_t> out(a.size(), 0);
    uint64_t borrow = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
      const uint64_t bv = i < b.size() ? b[i] : 0;
      const unsigned __int128 subtrahend = static_cast<unsigned __int128>(bv) + borrow;
      if (a[i] >= subtrahend) {
        out[i] = static_cast<uint64_t>(a[i] - subtrahend);
        borrow = 0;
      } else {
        out[i] =
            static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 64) + a[i] - subtrahend);
        borrow = 1;
      }
    }
    return out;
  }

  BigInt operator+(const BigInt& o) const {
    BigInt r;
    if (neg == o.neg) {
      r.neg = neg;
      r.limbs = add_mag(limbs, o.limbs);
    } else {
      const int c = cmp_abs(*this, o);
      if (c == 0) return r;
      if (c > 0) {
        r.neg = neg;
        r.limbs = sub_mag(limbs, o.limbs);
      } else {
        r.neg = o.neg;
        r.limbs = sub_mag(o.limbs, limbs);
      }
    }
    r.trim();
    return r;
  }

  BigInt operator-(const BigInt& o) const {
    BigInt neg_o = o;
    if (!neg_o.is_zero()) neg_o.neg = !neg_o.neg;
    return *this + neg_o;
  }

  BigInt operator*(const BigInt& o) const {
    BigInt r;
    if (is_zero() || o.is_zero()) return r;
    r.neg = neg != o.neg;
    r.limbs.assign(limbs.size() + o.limbs.size(), 0);
    for (std::size_t i = 0; i < limbs.size(); ++i) {
      unsigned __int128 carry = 0;
      for (std::size_t j = 0; j < o.limbs.size(); ++j) {
        const unsigned __int128 prod =
            static_cast<unsigned __int128>(limbs[i]) * o.limbs[j] + r.limbs[i + j] + carry;
        r.limbs[i + j] = static_cast<uint64_t>(prod);
        carry = prod >> 64;
      }
      r.limbs[i + o.limbs.size()] += static_cast<uint64_t>(carry);
    }
    r.trim();
    return r;
  }

  BigInt shl(int64_t bits) const {
    if (is_zero() || bits <= 0) return *this;
    const std::size_t word_shift = static_cast<std::size_t>(bits / 64);
    const int bit_shift = static_cast<int>(bits % 64);
    BigInt r;
    r.neg = neg;
    r.limbs.assign(word_shift + limbs.size() + (bit_shift > 0 ? 1 : 0), 0);
    uint64_t carry = 0;
    for (std::size_t i = 0; i < limbs.size(); ++i) {
      r.limbs[word_shift + i] = (limbs[i] << bit_shift) | carry;
      carry = bit_shift > 0 ? (limbs[i] >> (64 - bit_shift)) : 0;
    }
    if (bit_shift > 0) r.limbs[word_shift + limbs.size()] = carry;
    r.trim();
    return r;
  }
};

struct BigVec3 {
  BigInt x;
  BigInt y;
  BigInt z;
};

BigVec3 vec_sub(const BigVec3& a, const BigVec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }

BigVec3 vec_add(const BigVec3& a, const BigVec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }

BigVec3 vec_cross(const BigVec3& a, const BigVec3& b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

BigInt vec_dot(const BigVec3& a, const BigVec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

bool exact_binary64_integers(const double* values, std::size_t count, std::vector<BigInt>& out) {
  out.assign(count, BigInt{});
  std::vector<int64_t> mantissas(count, 0);
  std::vector<int32_t> exps(count, 0);
  bool any_nonzero = false;
  int32_t min_exp = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const double v = values[i];
    if (!std::isfinite(v)) return false;
    if (v == 0.0) continue;
    int e = 0;
    const double frac = std::frexp(v, &e);
    const auto m = static_cast<int64_t>(std::llround(std::ldexp(frac, 53)));
    const int32_t eff_e = e - 53;
    mantissas[i] = m;
    exps[i] = eff_e;
    if (!any_nonzero || eff_e < min_exp) {
      min_exp = eff_e;
      any_nonzero = true;
    }
  }
  if (!any_nonzero) return true;
  for (std::size_t i = 0; i < count; ++i) {
    if (mantissas[i] == 0) continue;
    out[i] = BigInt::from_int64(mantissas[i]).shl(static_cast<int64_t>(exps[i] - min_exp));
  }
  return true;
}

// Convert exact dyadic value `num * 2^exp2` to nearest-even, outward-lower, outward-upper binary64.
void round_dyadic_to_binary64(const BigInt& num, int64_t exp2, double& out_lo, double& out_hi,
                              double& out_nearest) noexcept {
  if (num.is_zero()) {
    out_lo = 0.0;
    out_hi = 0.0;
    out_nearest = 0.0;
    return;
  }
  const int64_t bits = num.bit_length();
  const int64_t msb_exp = exp2 + bits - 1;
  if (msb_exp > 1023) {
    const double inf = std::numeric_limits<double>::infinity();
    const double dmax = std::numeric_limits<double>::max();
    if (!num.neg) {
      out_lo = dmax;
      out_hi = inf;
      out_nearest = inf;
    } else {
      out_lo = -inf;
      out_hi = -dmax;
      out_nearest = -inf;
    }
    return;
  }
  const int64_t shift = (msb_exp < -1022) ? (-1074 - exp2) : (bits - 53);
  if (shift <= 0) {
    const uint64_t q = num.extract_shifted_u64(shift);
    const double mag = std::ldexp(static_cast<double>(q), static_cast<int>(exp2 + shift));
    const double val = num.neg ? -mag : mag;
    out_lo = val;
    out_hi = val;
    out_nearest = val;
    return;
  }
  const uint64_t q = num.extract_shifted_u64(shift);
  const bool rem_nonzero = num.any_bit_below(shift);
  const bool half_bit = num.test_bit(shift - 1);
  const bool sticky = num.any_bit_below(shift - 1);
  const double mag_trunc =
      (q == 0) ? 0.0 : std::ldexp(static_cast<double>(q), static_cast<int>(exp2 + shift));
  const double mag_up = rem_nonzero ? geometry::next_up(mag_trunc) : mag_trunc;
  const bool round_up = half_bit && (sticky || ((q & 1ULL) != 0));
  const double mag_nearest = round_up ? mag_up : mag_trunc;
  if (!num.neg) {
    out_lo = mag_trunc;
    out_hi = mag_up;
    out_nearest = mag_nearest;
  } else {
    out_lo = -mag_up;
    out_hi = -mag_trunc;
    out_nearest = -mag_nearest;
  }
}

void dyadic_grid_coordinate(int64_t index, int32_t level, double lo, double hi, double& out_lo,
                            double& out_hi, double& out_nearest) {
  if (index <= 0) {
    out_lo = lo;
    out_hi = lo;
    out_nearest = lo;
    return;
  }
  const uint64_t denom = uint64_t{1} << level;
  if (level == 0 || static_cast<uint64_t>(index) >= denom) {
    out_lo = hi;
    out_hi = hi;
    out_nearest = hi;
    return;
  }
  int e_lo = 0;
  int e_hi = 0;
  int64_t m_lo = 0;
  int64_t m_hi = 0;
  if (lo != 0.0) {
    const double f = std::frexp(lo, &e_lo);
    m_lo = static_cast<int64_t>(std::llround(std::ldexp(f, 53)));
    e_lo -= 53;
  }
  if (hi != 0.0) {
    const double f = std::frexp(hi, &e_hi);
    m_hi = static_cast<int64_t>(std::llround(std::ldexp(f, 53)));
    e_hi -= 53;
  }
  const int32_t min_e = (m_lo == 0) ? e_hi : ((m_hi == 0) ? e_lo : std::min(e_lo, e_hi));
  const BigInt term_lo = (m_lo == 0)
                             ? BigInt{}
                             : (BigInt::from_uint64(denom - static_cast<uint64_t>(index)) *
                                BigInt::from_int64(m_lo).shl(static_cast<int64_t>(e_lo - min_e)));
  const BigInt term_hi = (m_hi == 0)
                             ? BigInt{}
                             : (BigInt::from_uint64(static_cast<uint64_t>(index)) *
                                BigInt::from_int64(m_hi).shl(static_cast<int64_t>(e_hi - min_e)));
  const BigInt num = term_lo + term_hi;
  round_dyadic_to_binary64(num, static_cast<int64_t>(min_e) - level, out_lo, out_hi, out_nearest);
}

// ------------------------------------------------ Exact ear clipping & certification

bool exact_ear_clip_cycle(const double* vertices, const int64_t* cycle, int64_t k,
                          std::vector<std::array<int64_t, 3>>& out_tris) {
  out_tris.clear();
  if (k < 3) return false;
  if (k == 3) {
    out_tris.push_back({cycle[0], cycle[1], cycle[2]});
    return true;
  }
  std::vector<double> coords(static_cast<std::size_t>(k * 3));
  for (int64_t i = 0; i < k; ++i) {
    const double* p = vertices + cycle[i] * 3;
    coords[static_cast<std::size_t>(i * 3 + 0)] = p[0];
    coords[static_cast<std::size_t>(i * 3 + 1)] = p[1];
    coords[static_cast<std::size_t>(i * 3 + 2)] = p[2];
  }
  std::vector<BigInt> exact_vals;
  if (!exact_binary64_integers(coords.data(), coords.size(), exact_vals)) return false;
  std::vector<BigVec3> pts(static_cast<std::size_t>(k));
  for (int64_t i = 0; i < k; ++i) {
    pts[static_cast<std::size_t>(i)] = {exact_vals[static_cast<std::size_t>(i * 3 + 0)],
                                        exact_vals[static_cast<std::size_t>(i * 3 + 1)],
                                        exact_vals[static_cast<std::size_t>(i * 3 + 2)]};
  }
  auto area_sq = [&](std::size_t a, std::size_t b, std::size_t c) -> BigInt {
    const BigVec3 n = vec_cross(vec_sub(pts[b], pts[a]), vec_sub(pts[c], pts[a]));
    return vec_dot(n, n);
  };

  if (k == 4) {
    const BigInt a012 = area_sq(0, 1, 2);
    const BigInt a023 = area_sq(0, 2, 3);
    const BigInt a013 = area_sq(0, 1, 3);
    const BigInt a123 = area_sq(1, 2, 3);
    const BigInt& min1 = BigInt::cmp(a012, a023) <= 0 ? a012 : a023;
    const BigInt& min2 = BigInt::cmp(a013, a123) <= 0 ? a013 : a123;
    if (BigInt::cmp(min1, min2) >= 0) {
      out_tris.push_back({cycle[0], cycle[1], cycle[2]});
      out_tris.push_back({cycle[0], cycle[2], cycle[3]});
    } else {
      out_tris.push_back({cycle[0], cycle[1], cycle[3]});
      out_tris.push_back({cycle[1], cycle[2], cycle[3]});
    }
    return true;
  }

  BigVec3 normal;
  for (std::size_t i = 0; i < static_cast<std::size_t>(k); ++i) {
    normal = vec_add(normal, vec_cross(pts[i], pts[(i + 1) % static_cast<std::size_t>(k)]));
  }
  if (normal.x.is_zero() && normal.y.is_zero() && normal.z.is_zero()) return false;

  auto orient = [&](std::size_t a, std::size_t b, std::size_t c) -> BigInt {
    return vec_dot(normal, vec_cross(vec_sub(pts[b], pts[a]), vec_sub(pts[c], pts[a])));
  };

  std::vector<std::size_t> remaining(static_cast<std::size_t>(k));
  for (std::size_t i = 0; i < static_cast<std::size_t>(k); ++i)
    remaining[i] = i;

  while (remaining.size() > 3) {
    const std::size_t rem_n = remaining.size();
    bool found = false;
    std::size_t best_pos = 0;
    BigInt best_area;
    int64_t best_vid = std::numeric_limits<int64_t>::min();
    for (std::size_t pos = 0; pos < rem_n; ++pos) {
      const std::size_t prev = remaining[(pos + rem_n - 1) % rem_n];
      const std::size_t curr = remaining[pos];
      const std::size_t next = remaining[(pos + 1) % rem_n];
      const BigInt o = orient(prev, curr, next);
      if (o.is_zero() || o.neg) continue;
      bool contains = false;
      for (std::size_t cand : remaining) {
        if (cand == prev || cand == curr || cand == next) continue;
        if (!orient(prev, curr, cand).neg && !orient(curr, next, cand).neg &&
            !orient(next, prev, cand).neg) {
          contains = true;
          break;
        }
      }
      if (contains) continue;
      const BigInt ar = area_sq(prev, curr, next);
      const int64_t vid = cycle[static_cast<int64_t>(curr)];
      if (!found) {
        found = true;
        best_pos = pos;
        best_area = ar;
        best_vid = vid;
      } else {
        const int c_ar = BigInt::cmp(ar, best_area);
        if (c_ar > 0 || (c_ar == 0 && vid > best_vid)) {
          best_pos = pos;
          best_area = ar;
          best_vid = vid;
        }
      }
    }
    if (!found) return false;
    const std::size_t prev = remaining[(best_pos + rem_n - 1) % rem_n];
    const std::size_t curr = remaining[best_pos];
    const std::size_t next = remaining[(best_pos + 1) % rem_n];
    out_tris.push_back({cycle[static_cast<int64_t>(prev)], cycle[static_cast<int64_t>(curr)],
                        cycle[static_cast<int64_t>(next)]});
    remaining.erase(remaining.begin() + static_cast<std::ptrdiff_t>(best_pos));
  }
  out_tris.push_back({cycle[static_cast<int64_t>(remaining[0])],
                      cycle[static_cast<int64_t>(remaining[1])],
                      cycle[static_cast<int64_t>(remaining[2])]});
  return true;
}

int64_t widest_corner_offset_one(const double c[9]) {
  constexpr double kGap = 0x1.0p-40;
  constexpr double kFloor = 0x1.0p-1000;
  double lens[3];
  bool all_finite = true;
  for (int k = 0; k < 3; ++k) {
    const int a = (k + 1) % 3;
    const int b = (k + 2) % 3;
    const double dx = c[b * 3 + 0] - c[a * 3 + 0];
    const double dy = c[b * 3 + 1] - c[a * 3 + 1];
    const double dz = c[b * 3 + 2] - c[a * 3 + 2];
    lens[k] = (dx * dx + dy * dy) + dz * dz;
    if (!std::isfinite(lens[k])) all_finite = false;
  }
  if (all_finite) {
    double s[3] = {lens[0], lens[1], lens[2]};
    std::sort(s, s + 3);
    if (s[2] > kFloor && (s[2] - s[1]) > kGap * s[2]) {
      int best = 0;
      if (lens[1] > lens[best]) best = 1;
      if (lens[2] > lens[best]) best = 2;
      return best;
    }
  }
  std::vector<BigInt> exact_vals;
  if (!exact_binary64_integers(c, 9, exact_vals)) return 0;
  BigVec3 pts[3];
  for (int k = 0; k < 3; ++k) {
    pts[k] = {exact_vals[static_cast<std::size_t>(k * 3 + 0)],
              exact_vals[static_cast<std::size_t>(k * 3 + 1)],
              exact_vals[static_cast<std::size_t>(k * 3 + 2)]};
  }
  BigInt best_sq;
  int64_t best = 0;
  for (int k = 0; k < 3; ++k) {
    const BigVec3 d = vec_sub(pts[(k + 2) % 3], pts[(k + 1) % 3]);
    const BigInt sq = vec_dot(d, d);
    if (k == 0 || BigInt::cmp(sq, best_sq) > 0) {
      best_sq = sq;
      best = k;
    }
  }
  return best;
}

uint8_t certify_triangle_orientation_one(const double c[9], const double err[3],
                                         const double g[3]) noexcept {
  const double eps = std::numeric_limits<double>::epsilon();
  double widened[3];
  for (int i = 0; i < 3; ++i) {
    const double max_abs =
        std::max({std::fabs(c[i * 3 + 0]), std::fabs(c[i * 3 + 1]), std::fabs(c[i * 3 + 2])});
    widened[i] = err[i] + 4.0 * eps * max_abs;
  }
  const double f[3] = {c[3] - c[0], c[4] - c[1], c[5] - c[2]};
  const double s[3] = {c[6] - c[0], c[7] - c[1], c[8] - c[2]};
  const double n[3] = {f[1] * s[2] - f[2] * s[1], f[2] * s[0] - f[0] * s[2],
                       f[0] * s[1] - f[1] * s[0]};
  const double f_len = std::sqrt((f[0] * f[0] + f[1] * f[1]) + f[2] * f[2]);
  const double s_len = std::sqrt((s[0] * s[0] + s[1] * s[1]) + s[2] * s[2]);
  const double f_err = widened[0] + widened[1];
  const double s_err = widened[0] + widened[2];
  const double pert = f_len * s_err + s_len * f_err + f_err * s_err;
  const double bound = (pert + 64.0 * eps * f_len * s_len) * (1.0 + 64.0 * eps);
  const double ref_len = std::sqrt((g[0] * g[0] + g[1] * g[1]) + g[2] * g[2]);
  const double orient = std::fabs((n[0] * g[0] + n[1] * g[1]) + n[2] * g[2]);
  return (std::isfinite(orient) && std::isfinite(bound) && std::isfinite(ref_len) &&
          ref_len > 0.0 && orient > bound * ref_len)
             ? 1U
             : 0U;
}

// Directed binary64 bounds matching phydrax/geometry/_rational.py bit-for-bit.
double binary64_diff_upper(double a, double b) noexcept {
  const double mag = std::fabs(a - b);
  return mag == 0.0 ? 0.0 : geometry::next_up(mag);
}

double binary64_norm_upper_3(const double comp[3]) noexcept {
  double total = 0.0;
  for (int a = 0; a < 3; ++a) {
    const double v = std::fabs(comp[a]);
    const double sq = (v == 0.0) ? 0.0 : std::max(geometry::next_up(v * v), 0.0);
    const double rounded = total + sq;
    total = (total == 0.0 || sq == 0.0) ? rounded : geometry::next_up(rounded);
  }
  return total == 0.0 ? 0.0 : geometry::next_up(std::sqrt(total));
}

constexpr int kCubeFaces[6][4] = {{0, 1, 2, 3}, {4, 5, 6, 7}, {0, 1, 5, 4},
                                  {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}};
constexpr int kCornerOffsets[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
                                      {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
constexpr int kFaceEdges[6][4] = {{0, 1, 2, 3},  {4, 5, 6, 7},   {0, 9, 4, 8},
                                  {1, 10, 5, 9}, {2, 11, 6, 10}, {3, 8, 7, 11}};

}  // namespace

// ------------------------------------------------ 6a. Octree subdivision

int32_t octree_subdivide(const phx_mc_implicit_octree_request& req,
                         phx_mc_implicit_octree_output& out) {
  GradualNearestScope fp_scope;
  if (!fp_scope.established()) return PHX_MC_INTERNAL_ERROR;

  const double* seeds_lo = req.seeds_lower;
  const double* seeds_hi = req.seeds_upper != nullptr ? req.seeds_upper : req.seeds_lower;
  const bool has_grad = req.grad_output_indices != nullptr;

  struct LeafRec {
    int32_t level = 0;
    int64_t idx[3] = {0, 0, 0};
    double box[6] = {};
    double vlo = 0.0;
    double vhi = 0.0;
    double glo[3] = {};
    double ghi[3] = {};
  };

  std::vector<LeafRec> leaves;
  std::vector<int64_t> surface_rows;
  std::vector<std::array<int64_t, 3>> frontier;
  frontier.push_back({0, 0, 0});

  std::vector<double> ws_lo;
  std::vector<double> ws_hi;
  int32_t deepest_level = 0;
  int32_t status_flags = 0;
  constexpr int64_t kEvalChunk = 2048;

  for (int32_t level = 0; !frontier.empty(); ++level) {
    deepest_level = level;
    std::vector<std::array<int64_t, 3>> next_frontier;
    const int64_t f_count = static_cast<int64_t>(frontier.size());

    for (int64_t start = 0; start < f_count; start += kEvalChunk) {
      const int64_t n = std::min(kEvalChunk, f_count - start);
      std::vector<double> box_lo(static_cast<std::size_t>(n * 3));
      std::vector<double> box_hi(static_cast<std::size_t>(n * 3));
      std::vector<double> lo_near(static_cast<std::size_t>(n * 3));
      std::vector<double> hi_near(static_cast<std::size_t>(n * 3));
      std::vector<uint8_t> valid(static_cast<std::size_t>(n), 1U);
      std::vector<int64_t> valid_rows;
      valid_rows.reserve(static_cast<std::size_t>(n));

      for (int64_t i = 0; i < n; ++i) {
        const auto& idx = frontier[static_cast<std::size_t>(start + i)];
        bool ok = true;
        for (int a = 0; a < 3; ++a) {
          double lo_out = 0.0;
          double lo_up_unused = 0.0;
          double lo_n = 0.0;
          double hi_lo_unused = 0.0;
          double hi_out = 0.0;
          double hi_n = 0.0;
          dyadic_grid_coordinate(idx[static_cast<std::size_t>(a)], level, req.domain_lower[a],
                                 req.domain_upper[a], lo_out, lo_up_unused, lo_n);
          dyadic_grid_coordinate(idx[static_cast<std::size_t>(a)] + 1, level, req.domain_lower[a],
                                 req.domain_upper[a], hi_lo_unused, hi_out, hi_n);
          box_lo[static_cast<std::size_t>(i * 3 + a)] = lo_out;
          box_hi[static_cast<std::size_t>(i * 3 + a)] = hi_out;
          lo_near[static_cast<std::size_t>(i * 3 + a)] = lo_n;
          hi_near[static_cast<std::size_t>(i * 3 + a)] = hi_n;
          if (lo_out >= hi_out) ok = false;
        }
        if (ok) {
          valid_rows.push_back(i);
        } else {
          valid[static_cast<std::size_t>(i)] = 0U;
        }
      }

      const int64_t vn = static_cast<int64_t>(valid_rows.size());
      if (vn > 0) {
        const std::size_t ws_total = static_cast<std::size_t>(vn * req.workspace_size);
        ws_lo.resize(ws_total);
        ws_hi.resize(ws_total);
        for (int64_t k = 0; k < vn; ++k) {
          const int64_t row = valid_rows[static_cast<std::size_t>(k)];
          double* dlo = ws_lo.data() + k * req.workspace_size;
          double* dhi = ws_hi.data() + k * req.workspace_size;
          std::memcpy(dlo, seeds_lo, static_cast<std::size_t>(req.workspace_size) * sizeof(double));
          std::memcpy(dhi, seeds_hi, static_cast<std::size_t>(req.workspace_size) * sizeof(double));
          for (int a = 0; a < 3; ++a) {
            dlo[a] = box_lo[static_cast<std::size_t>(row * 3 + a)];
            dhi[a] = box_hi[static_cast<std::size_t>(row * 3 + a)];
          }
        }
        const int32_t eval_status = phx_mc_interval_program_batch(
            req.instructions, req.instruction_count, req.indices, req.index_count, req.parameters,
            req.parameter_count, ws_lo.data(), ws_hi.data(), req.workspace_size, vn,
            req.parallelism);
        if (eval_status != PHX_MC_OK) return eval_status;
      }

      int64_t vk = 0;
      const double inf = std::numeric_limits<double>::infinity();
      for (int64_t i = 0; i < n; ++i) {
        const auto& idx = frontier[static_cast<std::size_t>(start + i)];
        if (valid[static_cast<std::size_t>(i)] == 0U) {
          LeafRec rec;
          rec.level = level;
          for (int a = 0; a < 3; ++a) {
            rec.idx[a] = idx[static_cast<std::size_t>(a)];
            rec.box[a] = box_lo[static_cast<std::size_t>(i * 3 + a)];
            rec.box[3 + a] = box_hi[static_cast<std::size_t>(i * 3 + a)];
            rec.glo[a] = -inf;
            rec.ghi[a] = inf;
          }
          rec.vlo = -inf;
          rec.vhi = inf;
          leaves.push_back(rec);
          continue;
        }
        const double* dlo = ws_lo.data() + vk * req.workspace_size;
        const double* dhi = ws_hi.data() + vk * req.workspace_size;
        ++vk;
        const double vlo = dlo[req.value_output_idx];
        const double vhi = dhi[req.value_output_idx];
        double glo[3] = {-inf, -inf, -inf};
        double ghi[3] = {inf, inf, inf};
        if (has_grad) {
          for (int a = 0; a < 3; ++a) {
            glo[a] = dlo[req.grad_output_indices[a]];
            ghi[a] = dhi[req.grad_output_indices[a]];
          }
        }
        const bool band = !((vhi < 0.0) || (vlo > 0.0));
        bool subdivide = false;
        bool is_surface = false;
        if (level < req.target_level) {
          bool stalled = false;
          if (band) {
            for (int a = 0; a < 3; ++a) {
              double m_lo = 0.0;
              double m_hi = 0.0;
              double m_near = 0.0;
              dyadic_grid_coordinate(2 * idx[static_cast<std::size_t>(a)] + 1, level + 1,
                                     req.domain_lower[a], req.domain_upper[a], m_lo, m_hi, m_near);
              if (m_near <= lo_near[static_cast<std::size_t>(i * 3 + a)] ||
                  m_near >= hi_near[static_cast<std::size_t>(i * 3 + a)]) {
                stalled = true;
                break;
              }
            }
          }
          if (stalled) {
            status_flags |= 1;
            is_surface = true;
          } else if (band) {
            subdivide = true;
          }
        } else {
          is_surface = band;
        }

        if (subdivide) {
          for (int cx = 0; cx < 2; ++cx) {
            for (int cy = 0; cy < 2; ++cy) {
              for (int cz = 0; cz < 2; ++cz) {
                next_frontier.push_back({2 * idx[0] + cx, 2 * idx[1] + cy, 2 * idx[2] + cz});
              }
            }
          }
        } else {
          const int64_t leaf_row = static_cast<int64_t>(leaves.size());
          LeafRec rec;
          rec.level = level;
          for (int a = 0; a < 3; ++a) {
            rec.idx[a] = idx[static_cast<std::size_t>(a)];
            rec.box[a] = box_lo[static_cast<std::size_t>(i * 3 + a)];
            rec.box[3 + a] = box_hi[static_cast<std::size_t>(i * 3 + a)];
            rec.glo[a] = glo[a];
            rec.ghi[a] = ghi[a];
          }
          rec.vlo = vlo;
          rec.vhi = vhi;
          leaves.push_back(rec);
          if (is_surface) surface_rows.push_back(leaf_row);
        }
      }
    }
    frontier = std::move(next_frontier);
  }

  out.leaf_count = static_cast<int64_t>(leaves.size());
  out.surface_count = static_cast<int64_t>(surface_rows.size());
  out.deepest_level = deepest_level;
  out.status_flags = status_flags;
  if (out.leaf_levels == nullptr) {
    return PHX_MC_OK;
  }
  if (out.leaf_count > out.leaf_capacity || out.surface_count > out.surface_capacity) {
    return PHX_MC_CAPACITY_EXCEEDED;
  }
  for (int64_t i = 0; i < out.leaf_count; ++i) {
    const auto& r = leaves[static_cast<std::size_t>(i)];
    out.leaf_levels[i] = r.level;
    out.leaf_value_lower[i] = r.vlo;
    out.leaf_value_upper[i] = r.vhi;
    for (int a = 0; a < 3; ++a) {
      out.leaf_indices[i * 3 + a] = r.idx[a];
      out.leaf_boxes[i * 6 + a] = r.box[a];
      out.leaf_boxes[i * 6 + 3 + a] = r.box[3 + a];
      if (out.leaf_grad_lower != nullptr) out.leaf_grad_lower[i * 3 + a] = r.glo[a];
      if (out.leaf_grad_upper != nullptr) out.leaf_grad_upper[i * 3 + a] = r.ghi[a];
    }
  }
  for (int64_t i = 0; i < out.surface_count; ++i) {
    out.surface_rows[i] = surface_rows[static_cast<std::size_t>(i)];
  }
  return PHX_MC_OK;
}

// ------------------------------------------------ 6b. Multi-probe edge bisection

int32_t bisect_edges(const int64_t* instructions, int64_t instruction_count, const int64_t* indices,
                     int64_t index_count, const double* parameters, int64_t parameter_count,
                     const double* seeds_lower, const double* seeds_upper, int64_t workspace_size,
                     int64_t value_output_idx, int64_t edge_count, const double* endpoint_bounds,
                     const int8_t* endpoint_signs, double tolerance, int64_t issue_representability,
                     int64_t issue_physical_resolution, int32_t parallelism, double* out_points,
                     double* out_errors, int64_t* out_issues, double* out_brackets,
                     int8_t* out_signs) {
  if (edge_count == 0) return PHX_MC_OK;
  GradualNearestScope fp_scope;
  if (!fp_scope.established()) return PHX_MC_INTERNAL_ERROR;

  const double* seeds_hi = seeds_upper != nullptr ? seeds_upper : seeds_lower;
  std::vector<double> low(static_cast<std::size_t>(edge_count * 3));
  std::vector<double> high(static_cast<std::size_t>(edge_count * 3));
  std::vector<int8_t> sign_low(static_cast<std::size_t>(edge_count));
  std::vector<int8_t> sign_high(static_cast<std::size_t>(edge_count));
  std::vector<int64_t> active;
  active.reserve(static_cast<std::size_t>(edge_count));

  for (int64_t i = 0; i < edge_count; ++i) {
    for (int a = 0; a < 3; ++a) {
      low[static_cast<std::size_t>(i * 3 + a)] = endpoint_bounds[i * 6 + a];
      high[static_cast<std::size_t>(i * 3 + a)] = endpoint_bounds[i * 6 + 3 + a];
    }
    sign_low[static_cast<std::size_t>(i)] = endpoint_signs[i * 2 + 0];
    sign_high[static_cast<std::size_t>(i)] = endpoint_signs[i * 2 + 1];
    out_issues[i] = 0;
    active.push_back(i);
  }

  auto record_row = [&](int64_t row, const double mid[3], double err, int64_t issue) {
    for (int a = 0; a < 3; ++a) {
      out_points[row * 3 + a] = mid[a];
      out_brackets[row * 6 + a] = low[static_cast<std::size_t>(row * 3 + a)];
      out_brackets[row * 6 + 3 + a] = high[static_cast<std::size_t>(row * 3 + a)];
    }
    out_errors[row] = err;
    out_issues[row] = issue;
    out_signs[row * 2 + 0] = sign_low[static_cast<std::size_t>(row)];
    out_signs[row * 2 + 1] = sign_high[static_cast<std::size_t>(row)];
  };

  constexpr double kFractions[5] = {0.5, 1.0 / 3.0, 2.0 / 3.0, 1.0 / 4.0, 3.0 / 4.0};
  std::vector<double> ws_lo;
  std::vector<double> ws_hi;
  std::vector<int64_t> next_active;

  while (!active.empty()) {
    std::vector<int64_t> probe_rows;
    std::vector<std::array<double, 3>> probe_mids;
    std::vector<double> probe_errs;
    probe_rows.reserve(active.size());
    probe_mids.reserve(active.size());
    probe_errs.reserve(active.size());

    for (int64_t row : active) {
      const double* lo = low.data() + row * 3;
      const double* hi = high.data() + row * 3;
      double mid[3];
      double lo_d[3];
      double hi_d[3];
      bool eq_lo = true;
      bool eq_hi = true;
      for (int a = 0; a < 3; ++a) {
        const double span = hi[a] - lo[a];
        mid[a] = std::isfinite(span) ? (lo[a] + 0.5 * span) : (0.5 * lo[a] + 0.5 * hi[a]);
        lo_d[a] = binary64_diff_upper(mid[a], lo[a]);
        hi_d[a] = binary64_diff_upper(hi[a], mid[a]);
        if (mid[a] != lo[a]) eq_lo = false;
        if (mid[a] != hi[a]) eq_hi = false;
      }
      const double err = std::max(binary64_norm_upper_3(lo_d), binary64_norm_upper_3(hi_d));
      if (err <= tolerance) {
        record_row(row, mid, err, 0);
        continue;
      }
      if (eq_lo || eq_hi) {
        record_row(row, mid, err, issue_representability);
        continue;
      }
      probe_rows.push_back(row);
      probe_mids.push_back({mid[0], mid[1], mid[2]});
      probe_errs.push_back(err);
    }

    if (probe_rows.empty()) break;

    const std::size_t pn = probe_rows.size();
    std::vector<std::array<double, 3>> sel_pts(pn);
    std::vector<int8_t> sel_signs(pn, 0);

    for (double frac : kFractions) {
      std::vector<std::size_t> query_idx;
      std::vector<std::array<double, 3>> cand_pts;
      for (std::size_t i = 0; i < pn; ++i) {
        if (sel_signs[i] != 0) continue;
        const int64_t row = probe_rows[i];
        const double* lo = low.data() + row * 3;
        const double* hi = high.data() + row * 3;
        std::array<double, 3> cand{};
        bool diff_lo = false;
        bool diff_hi = false;
        for (int a = 0; a < 3; ++a) {
          cand[static_cast<std::size_t>(a)] = lo[a] + frac * (hi[a] - lo[a]);
          if (cand[static_cast<std::size_t>(a)] != lo[a]) diff_lo = true;
          if (cand[static_cast<std::size_t>(a)] != hi[a]) diff_hi = true;
        }
        if (diff_lo && diff_hi) {
          query_idx.push_back(i);
          cand_pts.push_back(cand);
        }
      }
      if (query_idx.empty()) continue;

      const int64_t qn = static_cast<int64_t>(query_idx.size());
      const std::size_t ws_total = static_cast<std::size_t>(qn * workspace_size);
      ws_lo.resize(ws_total);
      ws_hi.resize(ws_total);
      for (int64_t k = 0; k < qn; ++k) {
        double* dlo = ws_lo.data() + k * workspace_size;
        double* dhi = ws_hi.data() + k * workspace_size;
        std::memcpy(dlo, seeds_lower, static_cast<std::size_t>(workspace_size) * sizeof(double));
        std::memcpy(dhi, seeds_hi, static_cast<std::size_t>(workspace_size) * sizeof(double));
        for (int a = 0; a < 3; ++a) {
          dlo[a] = cand_pts[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)];
          dhi[a] = cand_pts[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)];
        }
      }
      const int32_t eval_status = phx_mc_interval_program_batch(
          instructions, instruction_count, indices, index_count, parameters, parameter_count,
          ws_lo.data(), ws_hi.data(), workspace_size, qn, parallelism);
      if (eval_status != PHX_MC_OK) return eval_status;

      for (int64_t k = 0; k < qn; ++k) {
        const double vlo = ws_lo[static_cast<std::size_t>(k * workspace_size + value_output_idx)];
        const double vhi = ws_hi[static_cast<std::size_t>(k * workspace_size + value_output_idx)];
        int8_t sgn = 0;
        if (vhi < 0.0) {
          sgn = -1;
        } else if (vlo > 0.0) {
          sgn = 1;
        }
        if (sgn != 0) {
          const std::size_t idx = query_idx[static_cast<std::size_t>(k)];
          sel_pts[idx] = cand_pts[static_cast<std::size_t>(k)];
          sel_signs[idx] = sgn;
        }
      }
    }

    next_active.clear();
    for (std::size_t i = 0; i < pn; ++i) {
      const int64_t row = probe_rows[i];
      if (sel_signs[i] == 0) {
        record_row(row, probe_mids[i].data(), probe_errs[i], issue_physical_resolution);
        continue;
      }
      if (sel_signs[i] == sign_low[static_cast<std::size_t>(row)]) {
        for (int a = 0; a < 3; ++a) {
          low[static_cast<std::size_t>(row * 3 + a)] = sel_pts[i][static_cast<std::size_t>(a)];
        }
        sign_low[static_cast<std::size_t>(row)] = sel_signs[i];
      } else {
        for (int a = 0; a < 3; ++a) {
          high[static_cast<std::size_t>(row * 3 + a)] = sel_pts[i][static_cast<std::size_t>(a)];
        }
        sign_high[static_cast<std::size_t>(row)] = sel_signs[i];
      }
      next_active.push_back(row);
    }
    active.swap(next_active);
  }
  return PHX_MC_OK;
}

// ------------------------------------------------ 6c. Batched exact ear clipping

int32_t exact_ear_clip_batch(int64_t vertex_count, const double* vertices, int64_t cycle_count,
                             const int64_t* cycle_offsets, const int64_t* cycle_vertices,
                             int64_t out_tri_capacity, int64_t* out_tri_offsets,
                             int64_t* out_triangles, uint8_t* out_valid,
                             int64_t* out_total_triangles) {
  std::vector<std::array<int64_t, 3>> all_tris;
  std::vector<std::array<int64_t, 3>> local_tris;
  out_tri_offsets[0] = 0;
  for (int64_t c = 0; c < cycle_count; ++c) {
    const int64_t begin = cycle_offsets[c];
    const int64_t end = cycle_offsets[c + 1];
    const int64_t k = end - begin;
    bool ok = (k >= 3);
    if (ok) {
      for (int64_t i = begin; i < end; ++i) {
        if (cycle_vertices[i] < 0 || cycle_vertices[i] >= vertex_count) {
          ok = false;
          break;
        }
      }
    }
    if (ok) {
      ok = exact_ear_clip_cycle(vertices, cycle_vertices + begin, k, local_tris);
    }
    if (ok) {
      out_valid[c] = 1U;
      for (const auto& t : local_tris)
        all_tris.push_back(t);
    } else {
      out_valid[c] = 0U;
    }
    out_tri_offsets[c + 1] = static_cast<int64_t>(all_tris.size());
  }
  const int64_t total = static_cast<int64_t>(all_tris.size());
  *out_total_triangles = total;
  if (out_triangles == nullptr) return PHX_MC_OK;
  if (total > out_tri_capacity) return PHX_MC_CAPACITY_EXCEEDED;
  for (int64_t i = 0; i < total; ++i) {
    out_triangles[i * 3 + 0] = all_tris[static_cast<std::size_t>(i)][0];
    out_triangles[i * 3 + 1] = all_tris[static_cast<std::size_t>(i)][1];
    out_triangles[i * 3 + 2] = all_tris[static_cast<std::size_t>(i)][2];
  }
  return PHX_MC_OK;
}

// ------------------------------------------------ 6d. Batched triangle certification

int32_t certify_triangles_batch(int64_t tri_count, const double* corners, const double* root_errors,
                                const double* gradients, uint8_t* out_certified,
                                int64_t* out_widest_offsets) {
  for (int64_t t = 0; t < tri_count; ++t) {
    const double* c = corners + t * 9;
    if (out_certified != nullptr) {
      out_certified[t] =
          certify_triangle_orientation_one(c, root_errors + t * 3, gradients + t * 3);
    }
    if (out_widest_offsets != nullptr) {
      out_widest_offsets[t] = widest_corner_offset_one(c);
    }
  }
  return PHX_MC_OK;
}

// ------------------------------------------------ 6e. Full cell contouring

int32_t contour_cells_batch(int64_t cell_count, int64_t /*root_count*/, const int8_t* cell_signs,
                            const double* cell_values, const double* cell_boxes,
                            const int64_t* cell_roots, const int8_t* cell_face_center_signs,
                            const int64_t* root_vertices, const double* root_points,
                            const double* root_errors, const int64_t* root_issues,
                            const int64_t* root_order_keys, const int64_t* issue_bits,
                            int8_t* out_tri_counts, int64_t* out_triangles, int64_t* out_issues) {
  const int64_t issue_edge = issue_bits[0];
  const int64_t issue_face = issue_bits[1];
  const int64_t issue_multi = issue_bits[2];
  const int64_t issue_singular = issue_bits[3];

  std::vector<std::array<int64_t, 3>> ear_tris;
  ear_tris.reserve(10);

  for (int64_t row = 0; row < cell_count; ++row) {
    out_tri_counts[row] = 0;
    int64_t issue = 0;
    const int8_t* signs = cell_signs + row * 8;
    const double* vals = cell_values + row * 8;
    const double* box = cell_boxes + row * 6;
    const int64_t* roots = cell_roots + row * 12;
    const int8_t* fc_signs = cell_face_center_signs + row * 6;

    // Collect deduplicated segments in root-index space (each crossing edge maps to a root index).
    std::vector<std::pair<int64_t, int64_t>> segments;
    segments.reserve(12);
    auto connect = [&](int64_t r0, int64_t r1) {
      if (root_vertices[r0] == root_vertices[r1]) {
        issue |= issue_multi;
        return;
      }
      const int64_t a = std::min(r0, r1);
      const int64_t b = std::max(r0, r1);
      for (const auto& s : segments) {
        if (s.first == a && s.second == b) return;
      }
      segments.emplace_back(a, b);
    };

    for (int f = 0; f < 6; ++f) {
      int64_t face_roots[4] = {-1, -1, -1, -1};
      int crossing_pos[4] = {0, 0, 0, 0};
      int nc = 0;
      for (int pos = 0; pos < 4; ++pos) {
        const int c0 = kCubeFaces[f][pos];
        const int c1 = kCubeFaces[f][(pos + 1) % 4];
        if (signs[c0] != signs[c1]) {
          const int e = kFaceEdges[f][pos];
          const int64_t r = roots[e];
          issue |= root_issues[r];
          face_roots[pos] = r;
          crossing_pos[nc++] = pos;
        }
      }
      if (nc == 0) continue;
      if (nc == 2) {
        connect(face_roots[crossing_pos[0]], face_roots[crossing_pos[1]]);
        continue;
      }
      if (nc != 4) {
        issue |= issue_multi;
        continue;
      }
      const int8_t cs = fc_signs[f];
      if (cs != -1 && cs != 1) {
        issue |= issue_edge;
        continue;
      }
      for (int pos = 0; pos < 4; ++pos) {
        if (signs[kCubeFaces[f][pos]] == cs) continue;
        const int prev_edge = (pos + 3) % 4;
        const int next_edge = pos;
        connect(face_roots[prev_edge], face_roots[next_edge]);
      }
    }

    if (segments.empty()) {
      out_issues[row] = issue | issue_edge;
      continue;
    }

    // Build small local vertex adjacency (at most 12 crossing roots per cube).
    int64_t active_roots[12];
    int32_t active_n = 0;
    int32_t deg[12] = {};
    int32_t adj[12][4] = {};
    auto get_local = [&](int64_t r) -> int32_t {
      for (int32_t i = 0; i < active_n; ++i) {
        if (active_roots[i] == r) return i;
      }
      active_roots[active_n] = r;
      return active_n++;
    };
    bool bad_deg = false;
    for (const auto& s : segments) {
      const int32_t u = get_local(s.first);
      const int32_t v = get_local(s.second);
      if (deg[u] >= 4 || deg[v] >= 4) {
        bad_deg = true;
        break;
      }
      adj[u][deg[u]++] = v;
      adj[v][deg[v]++] = u;
    }
    for (int32_t i = 0; i < active_n; ++i) {
      if (deg[i] != 2) bad_deg = true;
    }
    if (bad_deg) {
      out_issues[row] = issue | issue_multi;
      continue;
    }

    // Trace cycles starting from minimum unvisited edge ordered by root_order_keys.
    std::vector<uint8_t> seg_used(segments.size(), 0U);
    auto find_seg = [&](int32_t lu, int32_t lv) -> int32_t {
      const int64_t a = std::min(active_roots[lu], active_roots[lv]);
      const int64_t b = std::max(active_roots[lu], active_roots[lv]);
      for (std::size_t i = 0; i < segments.size(); ++i) {
        if (segments[i].first == a && segments[i].second == b) return static_cast<int32_t>(i);
      }
      return -1;
    };

    std::vector<std::vector<int64_t>> cycles;
    int32_t used_count = 0;
    while (used_count < static_cast<int32_t>(segments.size())) {
      int32_t best_seg = -1;
      int64_t best_k0 = 0;
      int64_t best_k1 = 0;
      for (std::size_t i = 0; i < segments.size(); ++i) {
        if (seg_used[i] != 0U) continue;
        // Match Python's key: (vertex_order(edge[0]), vertex_order(edge[1])) where edge has
        // edge[0] < edge[1] in vertex-ID order.
        int64_t r0 = segments[i].first;
        int64_t r1 = segments[i].second;
        if (root_vertices[r0] > root_vertices[r1]) std::swap(r0, r1);
        const int64_t k0 = root_order_keys[r0];
        const int64_t k1 = root_order_keys[r1];
        if (best_seg < 0 || k0 < best_k0 || (k0 == best_k0 && k1 < best_k1)) {
          best_seg = static_cast<int32_t>(i);
          best_k0 = k0;
          best_k1 = k1;
        }
      }
      seg_used[static_cast<std::size_t>(best_seg)] = 1U;
      ++used_count;
      const int64_t ra = segments[static_cast<std::size_t>(best_seg)].first;
      const int64_t rb = segments[static_cast<std::size_t>(best_seg)].second;
      const int64_t start_r = (root_order_keys[ra] <= root_order_keys[rb]) ? ra : rb;
      const int64_t curr_r = (start_r == ra) ? rb : ra;
      const int32_t start_l = get_local(start_r);
      int32_t prev_l = start_l;
      int32_t curr_l = get_local(curr_r);
      std::vector<int64_t> cycle;
      cycle.push_back(start_r);
      cycle.push_back(curr_r);
      while (curr_l != start_l) {
        const int32_t next_l = (adj[curr_l][0] == prev_l) ? adj[curr_l][1] : adj[curr_l][0];
        const int32_t sidx = find_seg(curr_l, next_l);
        if (sidx < 0 || seg_used[static_cast<std::size_t>(sidx)] != 0U) {
          issue |= issue_multi;
          break;
        }
        seg_used[static_cast<std::size_t>(sidx)] = 1U;
        ++used_count;
        if (next_l != start_l) cycle.push_back(active_roots[next_l]);
        prev_l = curr_l;
        curr_l = next_l;
      }
      if ((issue & issue_multi) != 0) break;
      if (cycle.size() < 3) {
        issue |= issue_edge;
        break;
      }
      cycles.push_back(std::move(cycle));
    }

    if ((issue & issue_multi) != 0) {
      out_issues[row] = issue;
      continue;
    }
    if (cycles.size() != 1) {
      out_issues[row] = issue | issue_multi;
      continue;
    }

    double gradient[3];
    for (int a = 0; a < 3; ++a) {
      double lo_sum = 0.0;
      double hi_sum = 0.0;
      for (int c = 0; c < 8; ++c) {
        if (kCornerOffsets[c][a] == 0) {
          lo_sum += vals[c];
        } else {
          hi_sum += vals[c];
        }
      }
      gradient[a] = (0.25 * hi_sum - 0.25 * lo_sum) / (box[3 + a] - box[a]);
    }
    const double grad_norm = std::sqrt((gradient[0] * gradient[0] + gradient[1] * gradient[1]) +
                                       gradient[2] * gradient[2]);
    if (!std::isfinite(gradient[0]) || !std::isfinite(gradient[1]) || !std::isfinite(gradient[2]) ||
        !std::isfinite(grad_norm) || grad_norm == 0.0) {
      out_issues[row] = issue | issue_singular;
      continue;
    }

    auto& cycle = cycles[0];
    const std::size_t clen = cycle.size();
    std::vector<double> orient_inputs(clen * 3 + 3);
    for (std::size_t i = 0; i < clen; ++i) {
      const double* p = root_points + cycle[i] * 3;
      orient_inputs[i * 3 + 0] = p[0];
      orient_inputs[i * 3 + 1] = p[1];
      orient_inputs[i * 3 + 2] = p[2];
    }
    orient_inputs[clen * 3 + 0] = gradient[0];
    orient_inputs[clen * 3 + 1] = gradient[1];
    orient_inputs[clen * 3 + 2] = gradient[2];
    std::vector<BigInt> exact_vals;
    int orient_sign = 0;
    if (exact_binary64_integers(orient_inputs.data(), orient_inputs.size(), exact_vals)) {
      BigVec3 cyc_normal;
      for (std::size_t i = 0; i < clen; ++i) {
        const std::size_t nxt = (i + 1) % clen;
        const BigVec3 p0{exact_vals[i * 3 + 0], exact_vals[i * 3 + 1], exact_vals[i * 3 + 2]};
        const BigVec3 p1{exact_vals[nxt * 3 + 0], exact_vals[nxt * 3 + 1], exact_vals[nxt * 3 + 2]};
        cyc_normal = vec_add(cyc_normal, vec_cross(p0, p1));
      }
      const BigVec3 gvec{exact_vals[clen * 3 + 0], exact_vals[clen * 3 + 1],
                         exact_vals[clen * 3 + 2]};
      const BigInt dot_val = vec_dot(cyc_normal, gvec);
      if (!dot_val.is_zero()) orient_sign = dot_val.neg ? -1 : 1;
    }
    if (orient_sign == 0) {
      out_issues[row] = issue | issue_singular;
      continue;
    }
    if (orient_sign < 0) {
      std::reverse(cycle.begin(), cycle.end());
    }

    // Ear-clip cycle directly in terms of `root_vertices[cycle[i]]` for exact tie-breaking.
    std::vector<BigVec3> poly_pts(clen);
    std::vector<double> poly_coords(clen * 3);
    for (std::size_t i = 0; i < clen; ++i) {
      const double* p = root_points + cycle[i] * 3;
      poly_coords[i * 3 + 0] = p[0];
      poly_coords[i * 3 + 1] = p[1];
      poly_coords[i * 3 + 2] = p[2];
    }
    ear_tris.clear();
    bool ear_ok = true;
    if (clen == 3) {
      ear_tris.push_back({0, 1, 2});
    } else {
      std::vector<BigInt> pe;
      if (!exact_binary64_integers(poly_coords.data(), poly_coords.size(), pe)) {
        ear_ok = false;
      } else {
        for (std::size_t i = 0; i < clen; ++i) {
          poly_pts[i] = {pe[i * 3 + 0], pe[i * 3 + 1], pe[i * 3 + 2]};
        }
        auto area_sq = [&](std::size_t a, std::size_t b, std::size_t c) -> BigInt {
          const BigVec3 n =
              vec_cross(vec_sub(poly_pts[b], poly_pts[a]), vec_sub(poly_pts[c], poly_pts[a]));
          return vec_dot(n, n);
        };
        if (clen == 4) {
          const BigInt a012 = area_sq(0, 1, 2);
          const BigInt a023 = area_sq(0, 2, 3);
          const BigInt a013 = area_sq(0, 1, 3);
          const BigInt a123 = area_sq(1, 2, 3);
          const BigInt& min1 = BigInt::cmp(a012, a023) <= 0 ? a012 : a023;
          const BigInt& min2 = BigInt::cmp(a013, a123) <= 0 ? a013 : a123;
          if (BigInt::cmp(min1, min2) >= 0) {
            ear_tris.push_back({0, 1, 2});
            ear_tris.push_back({0, 2, 3});
          } else {
            ear_tris.push_back({0, 1, 3});
            ear_tris.push_back({1, 2, 3});
          }
        } else {
          BigVec3 n_poly;
          for (std::size_t i = 0; i < clen; ++i) {
            n_poly = vec_add(n_poly, vec_cross(poly_pts[i], poly_pts[(i + 1) % clen]));
          }
          if (n_poly.x.is_zero() && n_poly.y.is_zero() && n_poly.z.is_zero()) {
            ear_ok = false;
          } else {
            auto orient = [&](std::size_t a, std::size_t b, std::size_t c) -> BigInt {
              return vec_dot(n_poly, vec_cross(vec_sub(poly_pts[b], poly_pts[a]),
                                               vec_sub(poly_pts[c], poly_pts[a])));
            };
            std::vector<std::size_t> rem(clen);
            for (std::size_t i = 0; i < clen; ++i)
              rem[i] = i;
            while (rem.size() > 3) {
              const std::size_t rn = rem.size();
              bool found = false;
              std::size_t best_pos = 0;
              BigInt best_area;
              int64_t best_vid = std::numeric_limits<int64_t>::min();
              for (std::size_t pos = 0; pos < rn; ++pos) {
                const std::size_t prev = rem[(pos + rn - 1) % rn];
                const std::size_t curr = rem[pos];
                const std::size_t next = rem[(pos + 1) % rn];
                const BigInt o = orient(prev, curr, next);
                if (o.is_zero() || o.neg) continue;
                bool contains = false;
                for (std::size_t cand : rem) {
                  if (cand == prev || cand == curr || cand == next) continue;
                  if (!orient(prev, curr, cand).neg && !orient(curr, next, cand).neg &&
                      !orient(next, prev, cand).neg) {
                    contains = true;
                    break;
                  }
                }
                if (contains) continue;
                const BigInt ar = area_sq(prev, curr, next);
                const int64_t vid = root_vertices[cycle[curr]];
                if (!found) {
                  found = true;
                  best_pos = pos;
                  best_area = ar;
                  best_vid = vid;
                } else {
                  const int ca = BigInt::cmp(ar, best_area);
                  if (ca > 0 || (ca == 0 && vid > best_vid)) {
                    best_pos = pos;
                    best_area = ar;
                    best_vid = vid;
                  }
                }
              }
              if (!found) {
                ear_ok = false;
                break;
              }
              ear_tris.push_back({static_cast<int64_t>(rem[(best_pos + rn - 1) % rn]),
                                  static_cast<int64_t>(rem[best_pos]),
                                  static_cast<int64_t>(rem[(best_pos + 1) % rn])});
              rem.erase(rem.begin() + static_cast<std::ptrdiff_t>(best_pos));
            }
            if (ear_ok) {
              ear_tris.push_back({static_cast<int64_t>(rem[0]), static_cast<int64_t>(rem[1]),
                                  static_cast<int64_t>(rem[2])});
            }
          }
        }
      }
    }

    if (!ear_ok) {
      out_issues[row] = issue | issue_multi;
      continue;
    }

    int8_t emitted = 0;
    for (const auto& t : ear_tris) {
      int64_t rtri[3] = {cycle[static_cast<std::size_t>(t[0])],
                         cycle[static_cast<std::size_t>(t[1])],
                         cycle[static_cast<std::size_t>(t[2])]};
      double corners[9];
      double errs[3];
      for (int k = 0; k < 3; ++k) {
        const double* p = root_points + rtri[k] * 3;
        corners[k * 3 + 0] = p[0];
        corners[k * 3 + 1] = p[1];
        corners[k * 3 + 2] = p[2];
        errs[k] = root_errors[rtri[k]];
      }
      if (certify_triangle_orientation_one(corners, errs, gradient) == 0U) {
        issue |= issue_face;
        continue;
      }
      const double f[3] = {corners[3] - corners[0], corners[4] - corners[1],
                           corners[5] - corners[2]};
      const double s[3] = {corners[6] - corners[0], corners[7] - corners[1],
                           corners[8] - corners[2]};
      const double n[3] = {f[1] * s[2] - f[2] * s[1], f[2] * s[0] - f[0] * s[2],
                           f[0] * s[1] - f[1] * s[0]};
      if ((n[0] * gradient[0] + n[1] * gradient[1]) + n[2] * gradient[2] < 0.0) {
        std::swap(rtri[1], rtri[2]);
        for (int a = 0; a < 3; ++a)
          std::swap(corners[3 + a], corners[6 + a]);
      }
      const int64_t offset = widest_corner_offset_one(corners);
      if (emitted < 10) {
        int64_t* dst = out_triangles + row * 30 + static_cast<int64_t>(emitted) * 3;
        dst[0] = root_vertices[rtri[offset]];
        dst[1] = root_vertices[rtri[(offset + 1) % 3]];
        dst[2] = root_vertices[rtri[(offset + 2) % 3]];
        ++emitted;
      }
    }
    out_tri_counts[row] = emitted;
    out_issues[row] = issue;
  }
  return PHX_MC_OK;
}

}  // namespace phx::mc::implicit_disc
