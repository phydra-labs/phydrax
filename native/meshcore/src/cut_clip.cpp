// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Wave 2A-4: Batched simplex level-set clipping, multi-body AMR cut-complex
// extraction, trimmed IGA UV classification & box clipping, exact rational
// tet-halfspace clipping, and fracture halfspace/coplanar interface extraction.
#include "cut_clip.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "expansion.hpp"
#include "predicates.hpp"

namespace phx::mc::cut_clip {

namespace {

constexpr double kEps = std::numeric_limits<double>::epsilon();

// ============================================================================
// Exact Arbitrary-Precision Signed Integer & Reduced Rational (BigInt / BigRat)
// ============================================================================
// Base 2^32 little-endian limbs with explicit sign; zero has empty limbs and
// neg = false. Used for exact rational tet-halfspace clipping and exact 2D
// coplanar polygon intersection, matching Python fractions.Fraction bit-for-bit.

struct BigInt {
  bool neg = false;
  std::vector<uint32_t> limbs;

  BigInt() = default;
  explicit BigInt(int64_t v) {
    if (v == 0) return;
    uint64_t mag = 0;
    if (v < 0) {
      neg = true;
      mag = static_cast<uint64_t>(-(v + 1)) + 1u;
    } else {
      mag = static_cast<uint64_t>(v);
    }
    limbs.push_back(static_cast<uint32_t>(mag & 0xFFFFFFFFu));
    if (mag >> 32) limbs.push_back(static_cast<uint32_t>(mag >> 32));
  }

  static BigInt from_u64(uint64_t mag, bool is_neg = false) {
    BigInt r;
    if (mag == 0) return r;
    r.neg = is_neg;
    r.limbs.push_back(static_cast<uint32_t>(mag & 0xFFFFFFFFu));
    if (mag >> 32) r.limbs.push_back(static_cast<uint32_t>(mag >> 32));
    return r;
  }

  void trim() noexcept {
    while (!limbs.empty() && limbs.back() == 0)
      limbs.pop_back();
    if (limbs.empty()) neg = false;
  }

  [[nodiscard]] bool is_zero() const noexcept { return limbs.empty(); }
  [[nodiscard]] int sign() const noexcept { return limbs.empty() ? 0 : (neg ? -1 : 1); }

  [[nodiscard]] size_t bit_length() const noexcept {
    if (limbs.empty()) return 0;
    uint32_t top = limbs.back();
    size_t bits = (limbs.size() - 1) * 32;
    while (top) {
      ++bits;
      top >>= 1;
    }
    return bits;
  }

  static int cmp_abs(const BigInt& a, const BigInt& b) noexcept {
    if (a.limbs.size() != b.limbs.size()) return a.limbs.size() < b.limbs.size() ? -1 : 1;
    for (size_t i = a.limbs.size(); i-- > 0;) {
      if (a.limbs[i] != b.limbs[i]) return a.limbs[i] < b.limbs[i] ? -1 : 1;
    }
    return 0;
  }

  static int cmp(const BigInt& a, const BigInt& b) noexcept {
    if (a.neg != b.neg) return a.neg ? -1 : 1;
    const int c = cmp_abs(a, b);
    return a.neg ? -c : c;
  }

  static BigInt add_abs(const BigInt& a, const BigInt& b) {
    BigInt r;
    const size_t n = std::max(a.limbs.size(), b.limbs.size());
    r.limbs.resize(n, 0);
    uint64_t carry = 0;
    for (size_t i = 0; i < n; ++i) {
      const uint64_t av = i < a.limbs.size() ? a.limbs[i] : 0;
      const uint64_t bv = i < b.limbs.size() ? b.limbs[i] : 0;
      const uint64_t s = av + bv + carry;
      r.limbs[i] = static_cast<uint32_t>(s & 0xFFFFFFFFu);
      carry = s >> 32;
    }
    if (carry) r.limbs.push_back(static_cast<uint32_t>(carry));
    r.trim();
    return r;
  }

  // Assumes |a| >= |b|.
  static BigInt sub_abs(const BigInt& a, const BigInt& b) {
    BigInt r;
    r.limbs.resize(a.limbs.size(), 0);
    int64_t borrow = 0;
    for (size_t i = 0; i < a.limbs.size(); ++i) {
      const int64_t av = static_cast<int64_t>(a.limbs[i]);
      const int64_t bv = i < b.limbs.size() ? static_cast<int64_t>(b.limbs[i]) : 0;
      int64_t d = av - bv - borrow;
      if (d < 0) {
        d += int64_t{1} << 32;
        borrow = 1;
      } else {
        borrow = 0;
      }
      r.limbs[i] = static_cast<uint32_t>(d);
    }
    r.trim();
    return r;
  }

  BigInt operator-() const {
    BigInt r = *this;
    if (!r.is_zero()) r.neg = !r.neg;
    return r;
  }

  BigInt operator+(const BigInt& o) const {
    if (neg == o.neg) {
      BigInt r = add_abs(*this, o);
      r.neg = !r.is_zero() && neg;
      return r;
    }
    const int c = cmp_abs(*this, o);
    if (c == 0) return BigInt();
    if (c > 0) {
      BigInt r = sub_abs(*this, o);
      r.neg = neg;
      return r;
    }
    BigInt r = sub_abs(o, *this);
    r.neg = o.neg;
    return r;
  }

  BigInt operator-(const BigInt& o) const { return *this + (-o); }

  BigInt operator*(const BigInt& o) const {
    if (is_zero() || o.is_zero()) return BigInt();
    BigInt r;
    r.limbs.assign(limbs.size() + o.limbs.size(), 0);
    for (size_t i = 0; i < limbs.size(); ++i) {
      uint64_t carry = 0;
      const uint64_t ai = limbs[i];
      for (size_t j = 0; j < o.limbs.size(); ++j) {
        const uint64_t cur =
            static_cast<uint64_t>(r.limbs[i + j]) + ai * static_cast<uint64_t>(o.limbs[j]) + carry;
        r.limbs[i + j] = static_cast<uint32_t>(cur & 0xFFFFFFFFu);
        carry = cur >> 32;
      }
      size_t k = i + o.limbs.size();
      while (carry) {
        const uint64_t cur = static_cast<uint64_t>(r.limbs[k]) + carry;
        r.limbs[k] = static_cast<uint32_t>(cur & 0xFFFFFFFFu);
        carry = cur >> 32;
        ++k;
      }
    }
    r.neg = (neg != o.neg);
    r.trim();
    return r;
  }

  void shift_left_bits(size_t bits) {
    if (is_zero() || bits == 0) return;
    const size_t word_shift = bits / 32;
    const size_t bit_shift = bits % 32;
    if (word_shift > 0) limbs.insert(limbs.begin(), word_shift, 0);
    if (bit_shift > 0) {
      uint32_t carry = 0;
      for (size_t i = word_shift; i < limbs.size(); ++i) {
        const uint64_t v = (static_cast<uint64_t>(limbs[i]) << bit_shift) | carry;
        limbs[i] = static_cast<uint32_t>(v & 0xFFFFFFFFu);
        carry = static_cast<uint32_t>(v >> 32);
      }
      if (carry) limbs.push_back(carry);
    }
  }

  void shift_right_bits(size_t bits) {
    if (is_zero() || bits == 0) return;
    const size_t word_shift = bits / 32;
    const size_t bit_shift = bits % 32;
    if (word_shift >= limbs.size()) {
      limbs.clear();
      neg = false;
      return;
    }
    if (word_shift > 0)
      limbs.erase(limbs.begin(), limbs.begin() + static_cast<ptrdiff_t>(word_shift));
    if (bit_shift > 0) {
      uint32_t carry = 0;
      for (size_t i = limbs.size(); i-- > 0;) {
        const uint32_t next_carry = limbs[i] << (32 - bit_shift);
        limbs[i] = (limbs[i] >> bit_shift) | carry;
        carry = next_carry;
      }
    }
    trim();
  }

  [[nodiscard]] size_t count_trailing_zeros() const noexcept {
    if (is_zero()) return 0;
    size_t tz = 0;
    for (uint32_t w : limbs) {
      if (w == 0) {
        tz += 32;
      } else {
        while ((w & 1u) == 0u) {
          ++tz;
          w >>= 1;
        }
        break;
      }
    }
    return tz;
  }

  // Exact unsigned divmod: a = q * b + rem (|b| > 0).
  static void divmod_abs(const BigInt& a, const BigInt& b, BigInt& q, BigInt& rem) {
    q = BigInt();
    rem = BigInt();
    if (a.is_zero()) return;
    const int c = cmp_abs(a, b);
    if (c < 0) {
      rem = a;
      rem.neg = false;
      return;
    }
    if (c == 0) {
      q = BigInt(1);
      return;
    }
    if (b.limbs.size() == 1) {
      const uint64_t dv = b.limbs[0];
      q.limbs.assign(a.limbs.size(), 0);
      uint64_t r = 0;
      for (size_t i = a.limbs.size(); i-- > 0;) {
        const uint64_t cur = (r << 32) | a.limbs[i];
        q.limbs[i] = static_cast<uint32_t>(cur / dv);
        r = cur % dv;
      }
      q.trim();
      if (r != 0) rem.limbs.push_back(static_cast<uint32_t>(r));
      return;
    }
    // Binary long division (exact, clean, zero overflow).
    const size_t nbits = a.bit_length();
    q.limbs.assign((nbits + 31) / 32, 0);
    for (size_t bit = nbits; bit-- > 0;) {
      rem.shift_left_bits(1);
      if ((a.limbs[bit / 32] >> (bit % 32)) & 1u) {
        if (rem.limbs.empty())
          rem.limbs.push_back(1);
        else
          rem.limbs[0] |= 1u;
      }
      if (cmp_abs(rem, b) >= 0) {
        rem = sub_abs(rem, b);
        q.limbs[bit / 32] |= (uint32_t{1} << (bit % 32));
      }
    }
    q.trim();
    rem.trim();
  }

  static BigInt gcd(BigInt a, BigInt b) {
    a.neg = false;
    b.neg = false;
    if (a.is_zero()) return b;
    if (b.is_zero()) return a;
    const size_t shift = std::min(a.count_trailing_zeros(), b.count_trailing_zeros());
    a.shift_right_bits(a.count_trailing_zeros());
    while (!b.is_zero()) {
      b.shift_right_bits(b.count_trailing_zeros());
      if (cmp_abs(a, b) > 0) std::swap(a, b);
      b = sub_abs(b, a);
    }
    a.shift_left_bits(shift);
    return a;
  }

  [[nodiscard]] double to_double() const {
    if (is_zero()) return 0.0;
    double val = 0.0;
    for (size_t i = limbs.size(); i-- > 0;) {
      val = val * 4294967296.0 + static_cast<double>(limbs[i]);
    }
    return neg ? -val : val;
  }

  static BigInt from_twos_complement_le(const uint8_t* bytes, size_t nbytes) {
    if (nbytes == 0) return BigInt();
    const bool is_neg = (bytes[nbytes - 1] & 0x80u) != 0;
    std::vector<uint8_t> mag(nbytes);
    if (!is_neg) {
      std::memcpy(mag.data(), bytes, nbytes);
    } else {
      uint16_t carry = 1;
      for (size_t i = 0; i < nbytes; ++i) {
        const uint16_t s = static_cast<uint16_t>(static_cast<uint8_t>(~bytes[i])) + carry;
        mag[i] = static_cast<uint8_t>(s & 0xFFu);
        carry = s >> 8;
      }
    }
    BigInt r;
    const size_t nlimbs = (nbytes + 3) / 4;
    r.limbs.assign(nlimbs, 0);
    for (size_t i = 0; i < nbytes; ++i) {
      r.limbs[i / 4] |= static_cast<uint32_t>(mag[i]) << ((i % 4) * 8);
    }
    r.neg = is_neg;
    r.trim();
    return r;
  }

  // Returns false if value does not fit in signed two's-complement nbytes.
  bool to_twos_complement_le(uint8_t* out, size_t nbytes) const {
    if (nbytes == 0 || out == nullptr) return false;
    std::memset(out, 0, nbytes);
    if (is_zero()) return true;
    // Signed nbytes holds [-(2^(8*nbytes-1)), 2^(8*nbytes-1) - 1].
    const size_t max_bits = nbytes * 8 - 1;
    const size_t bits = bit_length();
    if (!neg) {
      if (bits > max_bits) return false;
      for (size_t i = 0; i < limbs.size(); ++i) {
        for (size_t b = 0; b < 4; ++b) {
          const size_t idx = 4 * i + b;
          if (idx < nbytes) out[idx] = static_cast<uint8_t>((limbs[i] >> (8 * b)) & 0xFFu);
        }
      }
      return true;
    }
    // Negative: allow exact -2^max_bits.
    if (bits > max_bits + 1) return false;
    if (bits == max_bits + 1 && count_trailing_zeros() != max_bits) return false;
    std::vector<uint8_t> mag(nbytes, 0);
    for (size_t i = 0; i < limbs.size(); ++i) {
      for (size_t b = 0; b < 4; ++b) {
        const size_t idx = 4 * i + b;
        if (idx < nbytes) mag[idx] = static_cast<uint8_t>((limbs[i] >> (8 * b)) & 0xFFu);
      }
    }
    uint16_t carry = 1;
    for (size_t i = 0; i < nbytes; ++i) {
      const uint16_t s = static_cast<uint16_t>(static_cast<uint8_t>(~mag[i])) + carry;
      out[i] = static_cast<uint8_t>(s & 0xFFu);
      carry = s >> 8;
    }
    return (out[nbytes - 1] & 0x80u) != 0;
  }
};

struct BigRat {
  BigInt num;
  BigInt den;

  BigRat() : num(0), den(1) {}
  explicit BigRat(int64_t v) : num(v), den(1) {}
  BigRat(BigInt n, BigInt d) : num(std::move(n)), den(std::move(d)) { normalize(); }

  void normalize() {
    if (num.is_zero()) {
      den = BigInt(1);
      return;
    }
    if (den.neg) {
      num.neg = !num.neg;
      den.neg = false;
    }
    const BigInt g = BigInt::gcd(num, den);
    if (g.limbs.size() > 1 || (g.limbs.size() == 1 && g.limbs[0] > 1)) {
      BigInt qn, rn, qd, rd;
      BigInt::divmod_abs(num, g, qn, rn);
      BigInt::divmod_abs(den, g, qd, rd);
      qn.neg = num.neg;
      num = std::move(qn);
      den = std::move(qd);
    }
  }

  static BigRat from_double(double x) {
    if (x == 0.0) return BigRat();
    int exp = 0;
    const double m = std::frexp(x, &exp);
    const int64_t mant = static_cast<int64_t>(std::ldexp(m, 53));
    const int shift = exp - 53;
    if (shift >= 0) {
      BigInt n(mant);
      n.shift_left_bits(static_cast<size_t>(shift));
      return BigRat(std::move(n), BigInt(1));
    }
    BigInt d(1);
    d.shift_left_bits(static_cast<size_t>(-shift));
    return BigRat(BigInt(mant), std::move(d));
  }

  [[nodiscard]] int sign() const noexcept { return num.sign(); }
  [[nodiscard]] bool is_zero() const noexcept { return num.is_zero(); }

  BigRat operator-() const {
    BigRat r = *this;
    if (!r.num.is_zero()) r.num.neg = !r.num.neg;
    return r;
  }

  BigRat operator+(const BigRat& o) const {
    if (is_zero()) return o;
    if (o.is_zero()) return *this;
    return BigRat(num * o.den + o.num * den, den * o.den);
  }
  BigRat operator-(const BigRat& o) const { return *this + (-o); }
  BigRat operator*(const BigRat& o) const {
    if (is_zero() || o.is_zero()) return BigRat();
    return BigRat(num * o.num, den * o.den);
  }
  BigRat operator/(const BigRat& o) const { return BigRat(num * o.den, den * o.num); }

  static int cmp(const BigRat& a, const BigRat& b) {
    if (a.sign() != b.sign()) return a.sign() < b.sign() ? -1 : 1;
    if (a.is_zero()) return 0;
    return BigInt::cmp(a.num * b.den, b.num * a.den);
  }

  bool operator==(const BigRat& o) const { return cmp(*this, o) == 0; }
  bool operator<(const BigRat& o) const { return cmp(*this, o) < 0; }

  [[nodiscard]] double to_double() const {
    if (is_zero()) return 0.0;
    const size_t nb = num.bit_length();
    const size_t db = den.bit_length();
    const int64_t shift = static_cast<int64_t>(nb) - static_cast<int64_t>(db);
    // Scale both to ~53-64 bits to avoid overflow when converting large exact ratios.
    const size_t nshift = nb > 60 ? nb - 60 : 0;
    const size_t dshift = db > 60 ? db - 60 : 0;
    BigInt ns = num;
    BigInt ds = den;
    ns.shift_right_bits(nshift);
    ds.shift_right_bits(dshift);
    const double approx = ns.to_double() / ds.to_double();
    const int exp_diff =
        static_cast<int>(static_cast<int64_t>(nshift) - static_cast<int64_t>(dshift));
    (void)shift;
    return std::ldexp(approx, exp_diff);
  }
};

// ============================================================================
// 4a. Batched Simplex Clipping Helpers
// ============================================================================

inline double det2(const double e0[2], const double e1[2]) noexcept {
  return e0[0] * e1[1] - e0[1] * e1[0];
}

inline double det3(const double e0[3], const double e1[3], const double e2[3]) noexcept {
  return e0[0] * (e1[1] * e2[2] - e1[2] * e2[1]) - e0[1] * (e1[0] * e2[2] - e1[2] * e2[0]) +
         e0[2] * (e1[0] * e2[1] - e1[1] * e2[0]);
}

bool solve_linear_2x2(const double a[2][2], const double b[2], double x[2]) noexcept {
  const double d = a[0][0] * a[1][1] - a[0][1] * a[1][0];
  if (!(std::fabs(d) > 0.0) || !std::isfinite(d)) return false;
  x[0] = (b[0] * a[1][1] - b[1] * a[0][1]) / d;
  x[1] = (a[0][0] * b[1] - a[1][0] * b[0]) / d;
  return std::isfinite(x[0]) && std::isfinite(x[1]);
}

bool solve_linear_3x3(const double a[3][3], const double b[3], double x[3]) noexcept {
  double m[3][4];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j)
      m[i][j] = a[i][j];
    m[i][3] = b[i];
  }
  for (int col = 0; col < 3; ++col) {
    int piv = col;
    double best = std::fabs(m[col][col]);
    for (int r = col + 1; r < 3; ++r) {
      if (std::fabs(m[r][col]) > best) {
        best = std::fabs(m[r][col]);
        piv = r;
      }
    }
    if (!(best > 0.0) || !std::isfinite(best)) return false;
    if (piv != col) {
      for (int j = col; j < 4; ++j)
        std::swap(m[col][j], m[piv][j]);
    }
    for (int r = col + 1; r < 3; ++r) {
      const double f = m[r][col] / m[col][col];
      for (int j = col + 1; j < 4; ++j)
        m[r][j] -= f * m[col][j];
    }
  }
  for (int i = 2; i >= 0; --i) {
    double s = m[i][3];
    for (int j = i + 1; j < 3; ++j)
      s -= m[i][j] * x[j];
    x[i] = s / m[i][i];
    if (!std::isfinite(x[i])) return false;
  }
  return true;
}

void interp_edge_nd(int dim, const double* ref, const double* phys, const double* phi_eff, int p,
                    int n, double* out_ref, double* out_phys) noexcept {
  const double pp = phi_eff[p];
  const double pn = phi_eff[n];
  const double w = pp / (pp - pn);
  for (int d = 0; d < dim; ++d) {
    out_ref[d] = (1.0 - w) * ref[p * dim + d] + w * ref[n * dim + d];
    out_phys[d] = (1.0 - w) * phys[p * dim + d] + w * phys[n * dim + d];
  }
}

int32_t clip_one_2d(const double* ref, const double* phys, const double* phi, double tol,
                    int32_t& vol_cnt, int32_t& surf_cnt, uint8_t& fully_inside, double* vol_out,
                    double* surf_out, double* norm_out, double& out_vol, double& out_area) {
  vol_cnt = 0;
  surf_cnt = 0;
  fully_inside = 0;
  out_vol = 0.0;
  out_area = 0.0;

  double max_edge = 0.0;
  for (int i = 0; i < 3; ++i) {
    for (int j = i + 1; j < 3; ++j) {
      const double dx = phys[2 * i] - phys[2 * j];
      const double dy = phys[2 * i + 1] - phys[2 * j + 1];
      max_edge = std::max(max_edge, std::sqrt(dx * dx + dy * dy));
    }
  }
  const double e0[2] = {phys[2] - phys[0], phys[3] - phys[1]};
  const double e1[2] = {phys[4] - phys[0], phys[5] - phys[1]};
  const double det_tol = 64.0 * kEps * max_edge * max_edge;
  if (std::fabs(det2(e0, e1)) <= det_tol) return PHX_MC_DEGENERATE_INPUT;

  int pos[3], neg[3], zero[3];
  int npos = 0, nneg = 0, nzero = 0;
  double phi_eff[3];
  for (int i = 0; i < 3; ++i) {
    if (phi[i] > tol) {
      pos[npos++] = i;
      phi_eff[i] = phi[i];
    } else if (phi[i] < -tol) {
      neg[nneg++] = i;
      phi_eff[i] = phi[i];
    } else {
      zero[nzero++] = i;
      phi_eff[i] = 0.0;
    }
  }
  if (nzero == 3) return PHX_MC_INVALID_INPUT;
  if (npos == 0) return PHX_MC_OK;

  double outward[2] = {0.0, 0.0};
  const bool need_normal = (nneg > 0 || nzero == 2);
  if (need_normal) {
    const double mat[2][2] = {{e0[0], e0[1]}, {e1[0], e1[1]}};
    const double rhs[2] = {phi_eff[1] - phi_eff[0], phi_eff[2] - phi_eff[0]};
    double grad[2];
    if (!solve_linear_2x2(mat, rhs, grad)) return PHX_MC_INVALID_INPUT;
    const double gn = std::sqrt(grad[0] * grad[0] + grad[1] * grad[1]);
    if (!(gn > 0.0) || !std::isfinite(gn)) return PHX_MC_INVALID_INPUT;
    outward[0] = -grad[0] / gn;
    outward[1] = -grad[1] / gn;
  }

  double vr[2][3][2], vp[2][3][2];
  double sr[1][2][2], sp[1][2][2];
  int nv = 0, ns = 0;
  auto set_pt = [&](double dst[2], const double* src) {
    dst[0] = src[0];
    dst[1] = src[1];
  };

  if (nneg == 0) {
    nv = 1;
    for (int k = 0; k < 3; ++k) {
      set_pt(vr[0][k], ref + 2 * k);
      set_pt(vp[0][k], phys + 2 * k);
    }
    if (nzero == 2) {
      ns = 1;
      set_pt(sr[0][0], ref + 2 * zero[0]);
      set_pt(sr[0][1], ref + 2 * zero[1]);
      set_pt(sp[0][0], phys + 2 * zero[0]);
      set_pt(sp[0][1], phys + 2 * zero[1]);
    }
  } else if (npos == 1 && nzero == 1 && nneg == 1) {
    double cr[2], cp[2];
    interp_edge_nd(2, ref, phys, phi_eff, pos[0], neg[0], cr, cp);
    nv = 1;
    set_pt(vr[0][0], ref + 2 * pos[0]);
    set_pt(vr[0][1], ref + 2 * zero[0]);
    set_pt(vr[0][2], cr);
    set_pt(vp[0][0], phys + 2 * pos[0]);
    set_pt(vp[0][1], phys + 2 * zero[0]);
    set_pt(vp[0][2], cp);
    ns = 1;
    set_pt(sr[0][0], ref + 2 * zero[0]);
    set_pt(sr[0][1], cr);
    set_pt(sp[0][0], phys + 2 * zero[0]);
    set_pt(sp[0][1], cp);
  } else if (npos == 1 && nneg == 2) {
    double c0r[2], c0p[2], c1r[2], c1p[2];
    interp_edge_nd(2, ref, phys, phi_eff, pos[0], neg[0], c0r, c0p);
    interp_edge_nd(2, ref, phys, phi_eff, pos[0], neg[1], c1r, c1p);
    nv = 1;
    set_pt(vr[0][0], ref + 2 * pos[0]);
    set_pt(vr[0][1], c0r);
    set_pt(vr[0][2], c1r);
    set_pt(vp[0][0], phys + 2 * pos[0]);
    set_pt(vp[0][1], c0p);
    set_pt(vp[0][2], c1p);
    ns = 1;
    set_pt(sr[0][0], c0r);
    set_pt(sr[0][1], c1r);
    set_pt(sp[0][0], c0p);
    set_pt(sp[0][1], c1p);
  } else {
    double c0r[2], c0p[2], c1r[2], c1p[2];
    interp_edge_nd(2, ref, phys, phi_eff, pos[0], neg[0], c0r, c0p);
    interp_edge_nd(2, ref, phys, phi_eff, pos[1], neg[0], c1r, c1p);
    nv = 2;
    set_pt(vr[0][0], ref + 2 * pos[0]);
    set_pt(vr[0][1], ref + 2 * pos[1]);
    set_pt(vr[0][2], c1r);
    set_pt(vp[0][0], phys + 2 * pos[0]);
    set_pt(vp[0][1], phys + 2 * pos[1]);
    set_pt(vp[0][2], c1p);
    set_pt(vr[1][0], ref + 2 * pos[0]);
    set_pt(vr[1][1], c1r);
    set_pt(vr[1][2], c0r);
    set_pt(vp[1][0], phys + 2 * pos[0]);
    set_pt(vp[1][1], c1p);
    set_pt(vp[1][2], c0p);
    ns = 1;
    set_pt(sr[0][0], c0r);
    set_pt(sr[0][1], c1r);
    set_pt(sp[0][0], c0p);
    set_pt(sp[0][1], c1p);
  }

  for (int t = 0; t < nv; ++t) {
    const double u[2] = {vp[t][1][0] - vp[t][0][0], vp[t][1][1] - vp[t][0][1]};
    const double v[2] = {vp[t][2][0] - vp[t][0][0], vp[t][2][1] - vp[t][0][1]};
    double s2 = det2(u, v);
    if (s2 < 0.0) {
      std::swap(vr[t][1][0], vr[t][2][0]);
      std::swap(vr[t][1][1], vr[t][2][1]);
      s2 = -s2;
    }
    if (!(0.5 * s2 > 0.0)) return PHX_MC_DEGENERATE_INPUT;
    out_vol += 0.5 * s2;
    for (int k = 0; k < 3; ++k) {
      vol_out[t * 6 + 2 * k + 0] = vr[t][k][0];
      vol_out[t * 6 + 2 * k + 1] = vr[t][k][1];
    }
  }
  for (int s = 0; s < ns; ++s) {
    const double tx = sp[s][1][0] - sp[s][0][0];
    const double ty = sp[s][1][1] - sp[s][0][1];
    const double len = std::sqrt(tx * tx + ty * ty);
    if (!(len > 0.0)) return PHX_MC_DEGENERATE_INPUT;
    if (ty * outward[0] - tx * outward[1] < 0.0) {
      std::swap(sr[s][0][0], sr[s][1][0]);
      std::swap(sr[s][0][1], sr[s][1][1]);
    }
    out_area += len;
    for (int k = 0; k < 2; ++k) {
      surf_out[s * 4 + 2 * k + 0] = sr[s][k][0];
      surf_out[s * 4 + 2 * k + 1] = sr[s][k][1];
    }
    norm_out[s * 2 + 0] = outward[0];
    norm_out[s * 2 + 1] = outward[1];
  }
  vol_cnt = nv;
  surf_cnt = ns;
  fully_inside = (nneg == 0 && nzero < 2) ? uint8_t{1} : uint8_t{0};
  return PHX_MC_OK;
}

int32_t clip_one_3d(const double* ref, const double* phys, const double* phi, double tol,
                    int32_t& vol_cnt, int32_t& surf_cnt, uint8_t& fully_inside, double* vol_out,
                    double* surf_out, double* norm_out, double& out_vol, double& out_area) {
  vol_cnt = 0;
  surf_cnt = 0;
  fully_inside = 0;
  out_vol = 0.0;
  out_area = 0.0;

  double max_edge = 0.0;
  for (int i = 0; i < 4; ++i) {
    for (int j = i + 1; j < 4; ++j) {
      const double dx = phys[3 * i] - phys[3 * j];
      const double dy = phys[3 * i + 1] - phys[3 * j + 1];
      const double dz = phys[3 * i + 2] - phys[3 * j + 2];
      max_edge = std::max(max_edge, std::sqrt((dx * dx + dy * dy) + dz * dz));
    }
  }
  const double e0[3] = {phys[3] - phys[0], phys[4] - phys[1], phys[5] - phys[2]};
  const double e1[3] = {phys[6] - phys[0], phys[7] - phys[1], phys[8] - phys[2]};
  const double e2[3] = {phys[9] - phys[0], phys[10] - phys[1], phys[11] - phys[2]};
  const double det_tol = 64.0 * kEps * max_edge * max_edge * max_edge;
  if (std::fabs(det3(e0, e1, e2)) <= det_tol) return PHX_MC_DEGENERATE_INPUT;

  int pos[4], neg[4], zero[4];
  int npos = 0, nneg = 0, nzero = 0;
  double phi_eff[4];
  for (int i = 0; i < 4; ++i) {
    if (phi[i] > tol) {
      pos[npos++] = i;
      phi_eff[i] = phi[i];
    } else if (phi[i] < -tol) {
      neg[nneg++] = i;
      phi_eff[i] = phi[i];
    } else {
      zero[nzero++] = i;
      phi_eff[i] = 0.0;
    }
  }
  if (nzero == 4) return PHX_MC_INVALID_INPUT;
  if (npos == 0) return PHX_MC_OK;

  double outward[3] = {0.0, 0.0, 0.0};
  const bool need_normal = (nneg > 0 || nzero == 3);
  if (need_normal) {
    const double mat[3][3] = {{e0[0], e0[1], e0[2]}, {e1[0], e1[1], e1[2]}, {e2[0], e2[1], e2[2]}};
    const double rhs[3] = {phi_eff[1] - phi_eff[0], phi_eff[2] - phi_eff[0],
                           phi_eff[3] - phi_eff[0]};
    double grad[3];
    if (!solve_linear_3x3(mat, rhs, grad)) return PHX_MC_INVALID_INPUT;
    const double gn = std::sqrt((grad[0] * grad[0] + grad[1] * grad[1]) + grad[2] * grad[2]);
    if (!(gn > 0.0) || !std::isfinite(gn)) return PHX_MC_INVALID_INPUT;
    outward[0] = -grad[0] / gn;
    outward[1] = -grad[1] / gn;
    outward[2] = -grad[2] / gn;
  }

  double vr[3][4][3], vp[3][4][3];
  double sr[2][3][3], sp[2][3][3];
  int nv = 0, ns = 0;
  auto set_pt = [](double dst[3], const double* src) {
    dst[0] = src[0];
    dst[1] = src[1];
    dst[2] = src[2];
  };
  auto push_tet = [&](const double* r0, const double* r1, const double* r2, const double* r3,
                      const double* p0, const double* p1, const double* p2, const double* p3) {
    set_pt(vr[nv][0], r0);
    set_pt(vr[nv][1], r1);
    set_pt(vr[nv][2], r2);
    set_pt(vr[nv][3], r3);
    set_pt(vp[nv][0], p0);
    set_pt(vp[nv][1], p1);
    set_pt(vp[nv][2], p2);
    set_pt(vp[nv][3], p3);
    ++nv;
  };
  auto push_tri = [&](const double* r0, const double* r1, const double* r2, const double* p0,
                      const double* p1, const double* p2) {
    set_pt(sr[ns][0], r0);
    set_pt(sr[ns][1], r1);
    set_pt(sr[ns][2], r2);
    set_pt(sp[ns][0], p0);
    set_pt(sp[ns][1], p1);
    set_pt(sp[ns][2], p2);
    ++ns;
  };

  if (nneg == 0) {
    push_tet(ref, ref + 3, ref + 6, ref + 9, phys, phys + 3, phys + 6, phys + 9);
    if (nzero == 3) {
      push_tri(ref + 3 * zero[0], ref + 3 * zero[1], ref + 3 * zero[2], phys + 3 * zero[0],
               phys + 3 * zero[1], phys + 3 * zero[2]);
    }
  } else if (nzero == 0) {
    if (npos == 1) {
      double c0r[3], c0p[3], c1r[3], c1p[3], c2r[3], c2p[3];
      interp_edge_nd(3, ref, phys, phi_eff, pos[0], neg[0], c0r, c0p);
      interp_edge_nd(3, ref, phys, phi_eff, pos[0], neg[1], c1r, c1p);
      interp_edge_nd(3, ref, phys, phi_eff, pos[0], neg[2], c2r, c2p);
      push_tet(ref + 3 * pos[0], c0r, c1r, c2r, phys + 3 * pos[0], c0p, c1p, c2p);
      push_tri(c0r, c1r, c2r, c0p, c1p, c2p);
    } else if (npos == 2) {
      double c00r[3], c00p[3], c01r[3], c01p[3], c10r[3], c10p[3], c11r[3], c11p[3];
      interp_edge_nd(3, ref, phys, phi_eff, pos[0], neg[0], c00r, c00p);
      interp_edge_nd(3, ref, phys, phi_eff, pos[0], neg[1], c01r, c01p);
      interp_edge_nd(3, ref, phys, phi_eff, pos[1], neg[0], c10r, c10p);
      interp_edge_nd(3, ref, phys, phi_eff, pos[1], neg[1], c11r, c11p);
      push_tet(ref + 3 * pos[0], c00r, c01r, ref + 3 * pos[1], phys + 3 * pos[0], c00p, c01p,
               phys + 3 * pos[1]);
      push_tet(ref + 3 * pos[1], c00r, c01r, c11r, phys + 3 * pos[1], c00p, c01p, c11p);
      push_tet(ref + 3 * pos[1], c00r, c10r, c11r, phys + 3 * pos[1], c00p, c10p, c11p);
      push_tri(c00r, c10r, c11r, c00p, c10p, c11p);
      push_tri(c00r, c11r, c01r, c00p, c11p, c01p);
    } else {
      double c0r[3], c0p[3], c1r[3], c1p[3], c2r[3], c2p[3];
      interp_edge_nd(3, ref, phys, phi_eff, pos[0], neg[0], c0r, c0p);
      interp_edge_nd(3, ref, phys, phi_eff, pos[1], neg[0], c1r, c1p);
      interp_edge_nd(3, ref, phys, phi_eff, pos[2], neg[0], c2r, c2p);
      push_tet(ref + 3 * pos[0], ref + 3 * pos[1], ref + 3 * pos[2], c0r, phys + 3 * pos[0],
               phys + 3 * pos[1], phys + 3 * pos[2], c0p);
      push_tet(ref + 3 * pos[1], ref + 3 * pos[2], c0r, c1r, phys + 3 * pos[1], phys + 3 * pos[2],
               c0p, c1p);
      push_tet(ref + 3 * pos[2], c0r, c1r, c2r, phys + 3 * pos[2], c0p, c1p, c2p);
      push_tri(c0r, c1r, c2r, c0p, c1p, c2p);
    }
  } else {
    if (npos == 1 && nzero == 2 && nneg == 1) {
      double cr[3], cp[3];
      interp_edge_nd(3, ref, phys, phi_eff, pos[0], neg[0], cr, cp);
      push_tet(ref + 3 * pos[0], ref + 3 * zero[0], ref + 3 * zero[1], cr, phys + 3 * pos[0],
               phys + 3 * zero[0], phys + 3 * zero[1], cp);
      push_tri(ref + 3 * zero[0], ref + 3 * zero[1], cr, phys + 3 * zero[0], phys + 3 * zero[1],
               cp);
    } else if (npos == 1 && nzero == 1 && nneg == 2) {
      double c0r[3], c0p[3], c1r[3], c1p[3];
      interp_edge_nd(3, ref, phys, phi_eff, pos[0], neg[0], c0r, c0p);
      interp_edge_nd(3, ref, phys, phi_eff, pos[0], neg[1], c1r, c1p);
      push_tet(ref + 3 * pos[0], ref + 3 * zero[0], c0r, c1r, phys + 3 * pos[0], phys + 3 * zero[0],
               c0p, c1p);
      push_tri(ref + 3 * zero[0], c0r, c1r, phys + 3 * zero[0], c0p, c1p);
    } else {
      double c0r[3], c0p[3], c1r[3], c1p[3];
      interp_edge_nd(3, ref, phys, phi_eff, pos[0], neg[0], c0r, c0p);
      interp_edge_nd(3, ref, phys, phi_eff, pos[1], neg[0], c1r, c1p);
      push_tet(ref + 3 * zero[0], ref + 3 * pos[0], ref + 3 * pos[1], c1r, phys + 3 * zero[0],
               phys + 3 * pos[0], phys + 3 * pos[1], c1p);
      push_tet(ref + 3 * zero[0], ref + 3 * pos[0], c1r, c0r, phys + 3 * zero[0], phys + 3 * pos[0],
               c1p, c0p);
      push_tri(ref + 3 * zero[0], c0r, c1r, phys + 3 * zero[0], c0p, c1p);
    }
  }

  for (int t = 0; t < nv; ++t) {
    const double a[3] = {vp[t][1][0] - vp[t][0][0], vp[t][1][1] - vp[t][0][1],
                         vp[t][1][2] - vp[t][0][2]};
    const double b[3] = {vp[t][2][0] - vp[t][0][0], vp[t][2][1] - vp[t][0][1],
                         vp[t][2][2] - vp[t][0][2]};
    const double c[3] = {vp[t][3][0] - vp[t][0][0], vp[t][3][1] - vp[t][0][1],
                         vp[t][3][2] - vp[t][0][2]};
    double s6 = det3(a, b, c);
    if (s6 < 0.0) {
      for (int d = 0; d < 3; ++d)
        std::swap(vr[t][2][d], vr[t][3][d]);
      s6 = -s6;
    }
    if (!(s6 / 6.0 > 0.0)) return PHX_MC_DEGENERATE_INPUT;
    out_vol += s6 / 6.0;
    for (int k = 0; k < 4; ++k) {
      for (int d = 0; d < 3; ++d)
        vol_out[t * 12 + 3 * k + d] = vr[t][k][d];
    }
  }
  for (int s = 0; s < ns; ++s) {
    const double u[3] = {sp[s][1][0] - sp[s][0][0], sp[s][1][1] - sp[s][0][1],
                         sp[s][1][2] - sp[s][0][2]};
    const double v[3] = {sp[s][2][0] - sp[s][0][0], sp[s][2][1] - sp[s][0][1],
                         sp[s][2][2] - sp[s][0][2]};
    const double cx = u[1] * v[2] - u[2] * v[1];
    const double cy = u[2] * v[0] - u[0] * v[2];
    const double cz = u[0] * v[1] - u[1] * v[0];
    const double ar = 0.5 * std::sqrt((cx * cx + cy * cy) + cz * cz);
    if (!(ar > 0.0)) return PHX_MC_DEGENERATE_INPUT;
    if ((cx * outward[0] + cy * outward[1]) + cz * outward[2] < 0.0) {
      for (int d = 0; d < 3; ++d)
        std::swap(sr[s][1][d], sr[s][2][d]);
    }
    out_area += ar;
    for (int k = 0; k < 3; ++k) {
      for (int d = 0; d < 3; ++d)
        surf_out[s * 9 + 3 * k + d] = sr[s][k][d];
    }
    for (int d = 0; d < 3; ++d)
      norm_out[s * 3 + d] = outward[d];
  }
  vol_cnt = nv;
  surf_cnt = ns;
  fully_inside = (nneg == 0 && nzero < 3) ? uint8_t{1} : uint8_t{0};
  return PHX_MC_OK;
}

// ============================================================================
// Exact 2D Orientation Magnitude (Shewchuk Expansion, replacing longdouble)
// ============================================================================

double exact_orient2d_value(const double* a, const double* b, const double* c) noexcept {
  double ax_hi, ax_lo, ay_hi, ay_lo, bx_hi, bx_lo, by_hi, by_lo;
  two_diff(b[0], a[0], ax_hi, ax_lo);
  two_diff(c[1], a[1], ay_hi, ay_lo);
  two_diff(b[1], a[1], bx_hi, bx_lo);
  two_diff(c[0], a[0], by_hi, by_lo);
  double p1[4], p2[4], tmp1[8], tmp2[8], acc1[16], acc2[16], diff[32];
  // Exact product (ax_hi + ax_lo)*(ay_hi + ay_lo)
  double q, hh;
  two_product(ax_hi, ay_hi, q, hh);
  p1[0] = hh;
  p1[1] = q;
  int len1 = 2;
  if (ax_lo != 0.0 || ay_lo != 0.0) {
    double t1, t2, t3, t4;
    two_product(ax_hi, ay_lo, t1, t2);
    double e_a[2] = {t2, t1};
    len1 = fast_expansion_sum_zeroelim(len1, p1, 2, e_a, tmp1);
    two_product(ax_lo, ay_hi, t3, t4);
    double e_b[2] = {t4, t3};
    len1 = fast_expansion_sum_zeroelim(len1, tmp1, 2, e_b, acc1);
    two_product(ax_lo, ay_lo, t1, t2);
    double e_c[2] = {t2, t1};
    len1 = fast_expansion_sum_zeroelim(len1, acc1, 2, e_c, tmp1);
  } else {
    tmp1[0] = p1[0];
    tmp1[1] = p1[1];
  }
  two_product(bx_hi, by_hi, q, hh);
  p2[0] = -hh;
  p2[1] = -q;
  int len2 = 2;
  if (bx_lo != 0.0 || by_lo != 0.0) {
    double t1, t2, t3, t4;
    two_product(bx_hi, by_lo, t1, t2);
    double e_a[2] = {-t2, -t1};
    len2 = fast_expansion_sum_zeroelim(len2, p2, 2, e_a, tmp2);
    two_product(bx_lo, by_hi, t3, t4);
    double e_b[2] = {-t4, -t3};
    len2 = fast_expansion_sum_zeroelim(len2, tmp2, 2, e_b, acc2);
    two_product(bx_lo, by_lo, t1, t2);
    double e_c[2] = {-t2, -t1};
    len2 = fast_expansion_sum_zeroelim(len2, acc2, 2, e_c, tmp2);
  } else {
    tmp2[0] = p2[0];
    tmp2[1] = p2[1];
  }
  const int dlen = fast_expansion_sum_zeroelim(len1, tmp1, len2, tmp2, diff);
  double total = 0.0;
  for (int i = 0; i < dlen; ++i)
    total += diff[i];
  return total;
}

bool point_on_segment_exact(const double* pt, const double* a, const double* b,
                            double tol) noexcept {
  const double dx = b[0] - a[0];
  const double dy = b[1] - a[1];
  const double scale = std::max(1.0, std::sqrt(dx * dx + dy * dy));
  const double o = exact_orient2d_value(a, b, pt);
  if (std::fabs(o) > tol * scale) return false;
  return pt[0] >= std::min(a[0], b[0]) - tol && pt[0] <= std::max(a[0], b[0]) + tol &&
         pt[1] >= std::min(a[1], b[1]) - tol && pt[1] <= std::max(a[1], b[1]) + tol;
}

bool segments_intersect_tol_exact(const double* a, const double* b, const double* c,
                                  const double* d, double tol) noexcept {
  const double o1 = exact_orient2d_value(a, b, c);
  const double o2 = exact_orient2d_value(a, b, d);
  const double o3 = exact_orient2d_value(c, d, a);
  const double o4 = exact_orient2d_value(c, d, b);
  if (((o1 > tol && o2 < -tol) || (o1 < -tol && o2 > tol)) &&
      ((o3 > tol && o4 < -tol) || (o3 < -tol && o4 > tol))) {
    return true;
  }
  if (std::fabs(o1) <= tol && point_on_segment_exact(c, a, b, tol)) return true;
  if (std::fabs(o2) <= tol && point_on_segment_exact(d, a, b, tol)) return true;
  if (std::fabs(o3) <= tol && point_on_segment_exact(a, c, d, tol)) return true;
  if (std::fabs(o4) <= tol && point_on_segment_exact(b, c, d, tol)) return true;
  return false;
}

// ============================================================================
// Union-Find & AMR Canonical Vertex Keying
// ============================================================================

struct UnionFind {
  std::vector<int32_t> parent;
  explicit UnionFind(size_t n) : parent(n) { std::iota(parent.begin(), parent.end(), int32_t{0}); }
  int32_t root(int32_t v) {
    while (parent[static_cast<size_t>(v)] != v) {
      parent[static_cast<size_t>(v)] = parent[static_cast<size_t>(parent[static_cast<size_t>(v)])];
      v = parent[static_cast<size_t>(v)];
    }
    return v;
  }
  void join(int32_t a, int32_t b) {
    const int32_t ra = root(a);
    const int32_t rb = root(b);
    if (ra != rb) parent[static_cast<size_t>(std::max(ra, rb))] = std::min(ra, rb);
  }
};

struct AmrVertKey {
  uint8_t is_cut = 0;
  std::array<int64_t, 6> g{};
  int64_t frac_quant = 0;  // llround(canonical_frac * 1e15)

  bool operator==(const AmrVertKey& o) const noexcept {
    return is_cut == o.is_cut && g == o.g && frac_quant == o.frac_quant;
  }
  bool operator<(const AmrVertKey& o) const noexcept {
    if (is_cut != o.is_cut) return is_cut < o.is_cut;
    if (g != o.g) return g < o.g;
    return frac_quant < o.frac_quant;
  }
};

struct AmrVert {
  AmrVertKey key;
  double ref[3]{};
  double pt[3]{};
  double phi = 0.0;
  double frac = 0.0;
  int32_t body_tag = -1;
};

constexpr int32_t kFaceInternal = 0;
constexpr int32_t kFacePhysical = 1;
constexpr int32_t kFaceEmbedded = 2;

AmrVert make_edge_vert(int dim, const AmrVert& left, const AmrVert& right) {
  const double fraction = left.phi / (left.phi - right.phi);
  AmrVert v{};
  v.key.is_cut = 1;
  bool left_first = true;
  for (int a = 0; a < dim; ++a) {
    if (left.key.g[static_cast<size_t>(a)] != right.key.g[static_cast<size_t>(a)]) {
      left_first = left.key.g[static_cast<size_t>(a)] < right.key.g[static_cast<size_t>(a)];
      break;
    }
  }
  const double canon_frac = left_first ? fraction : (1.0 - fraction);
  for (int a = 0; a < dim; ++a) {
    v.key.g[static_cast<size_t>(a)] =
        left_first ? left.key.g[static_cast<size_t>(a)] : right.key.g[static_cast<size_t>(a)];
    v.key.g[static_cast<size_t>(3 + a)] =
        left_first ? right.key.g[static_cast<size_t>(a)] : left.key.g[static_cast<size_t>(a)];
  }
  v.frac = std::round(canon_frac * 1.0e15) / 1.0e15;
  v.key.frac_quant = static_cast<int64_t>(std::llround(canon_frac * 1.0e15));
  for (int a = 0; a < dim; ++a) {
    v.ref[a] = left.ref[a] + fraction * (right.ref[a] - left.ref[a]);
    v.pt[a] = left.pt[a] + fraction * (right.pt[a] - left.pt[a]);
  }
  v.phi = 0.0;
  v.body_tag = (std::fabs(left.phi) <= std::fabs(right.phi)) ? left.body_tag : right.body_tag;
  return v;
}

// ============================================================================
// Convex Cell Helpers (Fracture Authoring)
// ============================================================================

struct ConvexCell {
  std::vector<std::array<double, 3>> verts;
  std::vector<std::vector<int32_t>> faces;
  std::vector<std::array<double, 3>> normals;
};

double cell_signed_volume(const ConvexCell& cell) noexcept {
  if (cell.faces.empty() || cell.verts.empty()) return 0.0;
  double ref[3] = {0.0, 0.0, 0.0};
  for (const auto& v : cell.verts) {
    ref[0] += v[0];
    ref[1] += v[1];
    ref[2] += v[2];
  }
  const double inv = 1.0 / static_cast<double>(cell.verts.size());
  ref[0] *= inv;
  ref[1] *= inv;
  ref[2] *= inv;
  double total = 0.0;
  for (const auto& f : cell.faces) {
    const auto& p0 = cell.verts[static_cast<size_t>(f[0])];
    const double v0[3] = {p0[0] - ref[0], p0[1] - ref[1], p0[2] - ref[2]};
    for (size_t k = 1; k + 1 < f.size(); ++k) {
      const auto& p1 = cell.verts[static_cast<size_t>(f[k])];
      const auto& p2 = cell.verts[static_cast<size_t>(f[k + 1])];
      const double v1[3] = {p1[0] - ref[0], p1[1] - ref[1], p1[2] - ref[2]};
      const double v2[3] = {p2[0] - ref[0], p2[1] - ref[1], p2[2] - ref[2]};
      total += det3(v0, v1, v2) / 6.0;
    }
  }
  return total;
}

bool clip_convex_cell_inplace(ConvexCell& cell, const double normal_in[3], double offset,
                              double plane_tol) {
  const double nlen = std::sqrt((normal_in[0] * normal_in[0] + normal_in[1] * normal_in[1]) +
                                normal_in[2] * normal_in[2]);
  if (!(nlen > 0.0) || !std::isfinite(nlen)) return false;
  const std::array<double, 3> n = {normal_in[0] / nlen, normal_in[1] / nlen, normal_in[2] / nlen};
  const size_t nv = cell.verts.size();
  std::vector<double> signed_d(nv);
  std::vector<int8_t> side(nv);
  for (size_t i = 0; i < nv; ++i) {
    const double d =
        ((cell.verts[i][0] * n[0] + cell.verts[i][1] * n[1]) + cell.verts[i][2] * n[2]) - offset;
    signed_d[i] = d;
    side[i] = d > plane_tol ? int8_t{1} : (d < -plane_tol ? int8_t{-1} : int8_t{0});
  }
  bool any_pos = false;
  bool any_neg = false;
  for (const auto& f : cell.faces) {
    for (int32_t v : f) {
      if (side[static_cast<size_t>(v)] > 0) any_pos = true;
      if (side[static_cast<size_t>(v)] < 0) any_neg = true;
    }
  }
  if (!any_pos) return true;   // Entirely inside.
  if (!any_neg) return false;  // Entirely outside.

  std::vector<std::array<double, 3>> verts = cell.verts;
  std::map<std::pair<int32_t, int32_t>, int32_t> edge_cut;
  auto cut_vertex = [&](int32_t a, int32_t b) -> int32_t {
    const int32_t lo = std::min(a, b);
    const int32_t hi = std::max(a, b);
    const auto key = std::make_pair(lo, hi);
    auto it = edge_cut.find(key);
    if (it != edge_cut.end()) return it->second;
    const double s_lo = signed_d[static_cast<size_t>(lo)];
    const double s_hi = signed_d[static_cast<size_t>(hi)];
    const double t = -s_lo / (s_hi - s_lo);
    std::array<double, 3> pt{};
    for (int d = 0; d < 3; ++d) {
      pt[static_cast<size_t>(d)] = verts[static_cast<size_t>(lo)][static_cast<size_t>(d)] +
                                   t * (verts[static_cast<size_t>(hi)][static_cast<size_t>(d)] -
                                        verts[static_cast<size_t>(lo)][static_cast<size_t>(d)]);
    }
    const double err = ((n[0] * pt[0] + n[1] * pt[1]) + n[2] * pt[2]) - offset;
    for (int d = 0; d < 3; ++d)
      pt[static_cast<size_t>(d)] -= err * n[static_cast<size_t>(d)];
    const int32_t vid = static_cast<int32_t>(verts.size());
    verts.push_back(pt);
    edge_cut.emplace(key, vid);
    return vid;
  };

  std::vector<std::vector<int32_t>> new_faces;
  std::vector<std::array<double, 3>> new_normals;
  new_faces.reserve(cell.faces.size() + 1);
  new_normals.reserve(cell.faces.size() + 1);

  for (size_t fi = 0; fi < cell.faces.size(); ++fi) {
    const auto& f = cell.faces[fi];
    bool all_ge = true;
    for (int32_t v : f) {
      if (side[static_cast<size_t>(v)] < 0) {
        all_ge = false;
        break;
      }
    }
    if (all_ge) continue;
    std::vector<int32_t> clipped;
    const size_t cnt = f.size();
    for (size_t k = 0; k < cnt; ++k) {
      const int32_t a = f[k];
      const int32_t b = f[(k + 1) % cnt];
      const int8_t sa = side[static_cast<size_t>(a)];
      const int8_t sb = side[static_cast<size_t>(b)];
      if (sa <= 0) clipped.push_back(a);
      if (sa * sb == -1) clipped.push_back(cut_vertex(a, b));
    }
    std::vector<int32_t> dedup;
    for (int32_t vid : clipped) {
      if (dedup.empty() || dedup.back() != vid) dedup.push_back(vid);
    }
    if (dedup.size() > 1 && dedup.front() == dedup.back()) dedup.pop_back();
    if (dedup.size() >= 3) {
      new_faces.push_back(std::move(dedup));
      new_normals.push_back(cell.normals[fi]);
    }
  }
  if (new_faces.empty()) return false;

  // Recover CCW cap cycle from unmatched directed half-edges.
  std::set<std::pair<int32_t, int32_t>> directed;
  for (const auto& f : new_faces) {
    for (size_t k = 0; k < f.size(); ++k) {
      directed.emplace(f[k], f[(k + 1) % f.size()]);
    }
  }
  std::map<int32_t, int32_t> cap_next;
  for (const auto& [u, v] : directed) {
    if (directed.find({v, u}) == directed.end()) cap_next[v] = u;
  }
  if (cap_next.size() < 3) return false;
  const int32_t start = cap_next.begin()->first;
  std::vector<int32_t> cap_cycle;
  cap_cycle.push_back(start);
  std::set<int32_t> visited{start};
  int32_t cursor = cap_next[start];
  while (cursor != start) {
    if (visited.find(cursor) != visited.end() || cap_next.find(cursor) == cap_next.end()) {
      return false;
    }
    visited.insert(cursor);
    cap_cycle.push_back(cursor);
    cursor = cap_next[cursor];
  }
  if (cap_cycle.size() != cap_next.size() || cap_cycle.size() < 3) return false;

  new_faces.push_back(std::move(cap_cycle));
  new_normals.push_back(n);

  // Compact used vertices.
  std::vector<int32_t> remap(verts.size(), -1);
  std::vector<std::array<double, 3>> compact_verts;
  for (const auto& f : new_faces) {
    for (int32_t v : f) {
      if (remap[static_cast<size_t>(v)] < 0) {
        remap[static_cast<size_t>(v)] = static_cast<int32_t>(compact_verts.size());
        compact_verts.push_back(verts[static_cast<size_t>(v)]);
      }
    }
  }
  // Sort compact vertex indices by original order to match Python sorted(used).
  std::vector<int32_t> used;
  for (size_t v = 0; v < verts.size(); ++v) {
    if (remap[v] >= 0) used.push_back(static_cast<int32_t>(v));
  }
  compact_verts.clear();
  for (size_t idx = 0; idx < used.size(); ++idx) {
    remap[static_cast<size_t>(used[idx])] = static_cast<int32_t>(idx);
    compact_verts.push_back(verts[static_cast<size_t>(used[idx])]);
  }
  for (auto& f : new_faces) {
    for (int32_t& v : f)
      v = remap[static_cast<size_t>(v)];
  }
  cell.verts = std::move(compact_verts);
  cell.faces = std::move(new_faces);
  cell.normals = std::move(new_normals);
  return true;
}

using RatPt2 = std::array<BigRat, 2>;
using RatPoly2 = std::vector<RatPt2>;

BigRat rat_cross2(const RatPt2& a, const RatPt2& b, const RatPt2& c) {
  return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
}

RatPoly2 exact_convex_clip_2d(const RatPoly2& subject, const RatPoly2& clip) {
  RatPoly2 out = subject;
  if (out.size() < 3 || clip.size() < 3) return {};
  for (size_t i = 0; i < clip.size(); ++i) {
    const RatPt2& cp1 = clip[i];
    const RatPt2& cp2 = clip[(i + 1) % clip.size()];
    RatPoly2 input = std::move(out);
    out.clear();
    if (input.empty()) break;
    RatPt2 s = input.back();
    BigRat s_side = rat_cross2(cp1, cp2, s);
    for (const RatPt2& e : input) {
      const BigRat e_side = rat_cross2(cp1, cp2, e);
      const bool s_in = s_side.sign() >= 0;
      const bool e_in = e_side.sign() >= 0;
      if (e_in) {
        if (!s_in) {
          const BigRat t = s_side / (s_side - e_side);
          out.push_back({s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1])});
        }
        out.push_back(e);
      } else if (s_in) {
        const BigRat t = s_side / (s_side - e_side);
        out.push_back({s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1])});
      }
      s = e;
      s_side = e_side;
    }
    // Remove consecutive duplicate vertices.
    RatPoly2 dedup;
    for (const auto& pt : out) {
      if (dedup.empty() || !(dedup.back()[0] == pt[0] && dedup.back()[1] == pt[1])) {
        dedup.push_back(pt);
      }
    }
    if (dedup.size() > 1 && dedup.front()[0] == dedup.back()[0] &&
        dedup.front()[1] == dedup.back()[1]) {
      dedup.pop_back();
    }
    out = std::move(dedup);
  }
  return out.size() >= 3 ? out : RatPoly2{};
}

}  // namespace

// ============================================================================
// Public Module Implementations
// ============================================================================

int32_t clip_simplices_batch(int32_t dim, int64_t count, const double* ref_verts,
                             const double* phys_verts, const double* phi,
                             double predicate_tolerance, int32_t* out_vol_counts,
                             int32_t* out_surf_counts, uint8_t* out_fully_inside,
                             double* out_vol_simplices, double* out_surf_simplices,
                             double* out_surf_normals, double* out_volumes,
                             double* out_surface_areas, int32_t* out_item_status) {
  const int64_t vert_stride = static_cast<int64_t>(dim + 1) * dim;
  const int64_t phi_stride = static_cast<int64_t>(dim + 1);
  const int64_t vol_stride = (dim == 2 ? 2 : 3) * vert_stride;
  const int64_t surf_stride = (dim == 2 ? 1 : 2) * static_cast<int64_t>(dim) * dim;
  const int64_t norm_stride = (dim == 2 ? 1 : 2) * static_cast<int64_t>(dim);

  for (int64_t i = 0; i < count; ++i) {
    if (dim == 2) {
      out_item_status[i] = clip_one_2d(
          ref_verts + i * vert_stride, phys_verts + i * vert_stride, phi + i * phi_stride,
          predicate_tolerance, out_vol_counts[i], out_surf_counts[i], out_fully_inside[i],
          out_vol_simplices + i * vol_stride, out_surf_simplices + i * surf_stride,
          out_surf_normals + i * norm_stride, out_volumes[i], out_surface_areas[i]);
    } else {
      out_item_status[i] = clip_one_3d(
          ref_verts + i * vert_stride, phys_verts + i * vert_stride, phi + i * phi_stride,
          predicate_tolerance, out_vol_counts[i], out_surf_counts[i], out_fully_inside[i],
          out_vol_simplices + i * vol_stride, out_surf_simplices + i * surf_stride,
          out_surf_normals + i * norm_stride, out_volumes[i], out_surface_areas[i]);
    }
  }
  return PHX_MC_OK;
}

int32_t amr_cut_cell_2d(const int64_t* cell_coord, int64_t divisions, const double* lower,
                        const double* upper, double tolerance, const double* references,
                        const double* physical, const double* phi, const int32_t* body_tags,
                        phx_mc_amr_cut_cell_output& out) {
  const int64_t stride = divisions + 1;
  auto sample_vert = [&](int64_t ix, int64_t iy) -> AmrVert {
    const int64_t pos = ix * stride + iy;
    AmrVert v{};
    v.key.is_cut = 0;
    v.key.g = {cell_coord[0] * divisions + ix, cell_coord[1] * divisions + iy, 0, 0, 0, 0};
    v.ref[0] = references[2 * pos + 0];
    v.ref[1] = references[2 * pos + 1];
    v.pt[0] = physical[2 * pos + 0];
    v.pt[1] = physical[2 * pos + 1];
    v.phi = phi[pos];
    v.body_tag = body_tags[pos];
    return v;
  };

  struct Edge2D {
    int32_t start;
    int32_t stop;
    int32_t kind;
    int32_t axis;
    int32_t side;
    int32_t tag;
  };
  struct Frag2D {
    std::vector<Edge2D> edges;
    double area = 0.0;
    double centroid[2]{};
  };

  std::map<AmrVertKey, int32_t> vert_lookup;
  std::vector<AmrVert> verts;
  auto intern = [&](const AmrVert& v) -> int32_t {
    auto it = vert_lookup.find(v.key);
    if (it != vert_lookup.end()) return it->second;
    const int32_t id = static_cast<int32_t>(verts.size());
    vert_lookup.emplace(v.key, id);
    verts.push_back(v);
    return id;
  };

  std::vector<Frag2D> frags;
  double full_area = 0.0;
  static constexpr int kPerms2[2][2] = {{0, 1}, {1, 0}};

  for (int64_t sx = 0; sx < divisions; ++sx) {
    for (int64_t sy = 0; sy < divisions; ++sy) {
      for (const auto& perm : kPerms2) {
        int64_t cx = sx, cy = sy;
        AmrVert tri[3];
        tri[0] = sample_vert(cx, cy);
        for (int step = 0; step < 2; ++step) {
          if (perm[step] == 0)
            ++cx;
          else
            ++cy;
          tri[step + 1] = sample_vert(cx, cy);
        }
        const double e0x = tri[1].pt[0] - tri[0].pt[0];
        const double e0y = tri[1].pt[1] - tri[0].pt[1];
        const double e1x = tri[2].pt[0] - tri[0].pt[0];
        const double e1y = tri[2].pt[1] - tri[0].pt[1];
        full_area += 0.5 * std::fabs(e0x * e1y - e0y * e1x);

        // Clip triangle onto phi > 0.
        std::vector<AmrVert> poly;
        for (int k = 0; k < 3; ++k) {
          const AmrVert& a = tri[k];
          const AmrVert& b = tri[(k + 1) % 3];
          const bool a_in = a.phi > 0.0;
          const bool b_in = b.phi > 0.0;
          if (a_in) poly.push_back(a);
          if (a_in != b_in) poly.push_back(make_edge_vert(2, a, b));
        }
        if (poly.size() < 3) continue;

        double signed_area = 0.0;
        for (size_t k = 0; k < poly.size(); ++k) {
          const auto& p0 = poly[k].pt;
          const auto& p1 = poly[(k + 1) % poly.size()].pt;
          signed_area += p0[0] * p1[1] - p1[0] * p0[1];
        }
        signed_area *= 0.5;
        if (signed_area < 0.0) {
          std::reverse(poly.begin(), poly.end());
          signed_area = -signed_area;
        }
        if (signed_area <= tolerance * tolerance) continue;

        double cx_acc = 0.0, cy_acc = 0.0;
        for (size_t k = 0; k < poly.size(); ++k) {
          const auto& p0 = poly[k].pt;
          const auto& p1 = poly[(k + 1) % poly.size()].pt;
          const double cr = p0[0] * p1[1] - p1[0] * p0[1];
          cx_acc += (p0[0] + p1[0]) * cr;
          cy_acc += (p0[1] + p1[1]) * cr;
        }

        Frag2D frag{};
        frag.area = signed_area;
        frag.centroid[0] = cx_acc / (6.0 * signed_area);
        frag.centroid[1] = cy_acc / (6.0 * signed_area);
        for (size_t k = 0; k < poly.size(); ++k) {
          const AmrVert& a = poly[k];
          const AmrVert& b = poly[(k + 1) % poly.size()];
          int32_t kind = kFaceInternal;
          int32_t axis = -1;
          int32_t side = -1;
          int32_t tag = -1;
          for (int ax = 0; ax < 2; ++ax) {
            if (std::fabs(a.ref[ax] - lower[ax]) <= tolerance &&
                std::fabs(b.ref[ax] - lower[ax]) <= tolerance) {
              kind = kFacePhysical;
              axis = ax;
              side = 0;
              break;
            }
            if (std::fabs(a.ref[ax] - upper[ax]) <= tolerance &&
                std::fabs(b.ref[ax] - upper[ax]) <= tolerance) {
              kind = kFacePhysical;
              axis = ax;
              side = 1;
              break;
            }
          }
          if (kind == kFaceInternal && a.phi == 0.0 && b.phi == 0.0) {
            if (a.body_tag != b.body_tag) return PHX_MC_INVALID_INPUT;
            kind = kFaceEmbedded;
            tag = a.body_tag;
          }
          frag.edges.push_back({intern(a), intern(b), kind, axis, side, tag});
        }
        frags.push_back(std::move(frag));
      }
    }
  }

  UnionFind uf(frags.size());
  std::map<std::pair<int32_t, int32_t>, std::vector<int32_t>> internal_inc;
  for (size_t fi = 0; fi < frags.size(); ++fi) {
    for (const auto& e : frags[fi].edges) {
      if (e.kind == kFaceInternal) {
        internal_inc[{std::min(e.start, e.stop), std::max(e.start, e.stop)}].push_back(
            static_cast<int32_t>(fi));
      }
    }
  }
  for (const auto& [k, inc] : internal_inc) {
    if (inc.size() == 2)
      uf.join(inc[0], inc[1]);
    else if (inc.size() != 1)
      return PHX_MC_INVALID_INPUT;
  }

  std::map<int32_t, std::vector<int32_t>> groups;
  for (size_t i = 0; i < frags.size(); ++i) {
    groups[uf.root(static_cast<int32_t>(i))].push_back(static_cast<int32_t>(i));
  }

  double fluid_area = 0.0;
  for (const auto& f : frags)
    fluid_area += f.area;

  struct CompOut2D {
    double area = 0.0;
    double centroid[2]{};
    std::vector<Edge2D> shell;
    std::vector<std::array<double, 6>> tris;
  };
  std::vector<CompOut2D> comps;
  int64_t total_faces = 0;
  int64_t total_tris = 0;

  for (const auto& [root_id, members] : groups) {
    (void)root_id;
    CompOut2D comp{};
    double mom[2] = {0.0, 0.0};
    std::map<std::pair<int32_t, int32_t>, std::vector<Edge2D>> edge_inc;
    for (int32_t fi : members) {
      const auto& f = frags[static_cast<size_t>(fi)];
      comp.area += f.area;
      mom[0] += f.area * f.centroid[0];
      mom[1] += f.area * f.centroid[1];
      const int32_t anchor = f.edges[0].start;
      for (size_t k = 1; k + 1 < f.edges.size(); ++k) {
        const int32_t v1 = f.edges[k].start;
        const int32_t v2 = f.edges[k + 1].start;
        comp.tris.push_back(
            {verts[static_cast<size_t>(anchor)].pt[0], verts[static_cast<size_t>(anchor)].pt[1],
             verts[static_cast<size_t>(v1)].pt[0], verts[static_cast<size_t>(v1)].pt[1],
             verts[static_cast<size_t>(v2)].pt[0], verts[static_cast<size_t>(v2)].pt[1]});
      }
      for (const auto& e : f.edges) {
        edge_inc[{std::min(e.start, e.stop), std::max(e.start, e.stop)}].push_back(e);
      }
    }
    comp.centroid[0] = mom[0] / comp.area;
    comp.centroid[1] = mom[1] / comp.area;
    for (const auto& [k, list] : edge_inc) {
      if (list.size() == 1) {
        if (list[0].kind == kFaceInternal) return PHX_MC_INVALID_INPUT;
        comp.shell.push_back(list[0]);
      } else if (list.size() != 2) {
        return PHX_MC_INVALID_INPUT;
      }
    }
    total_faces += static_cast<int64_t>(comp.shell.size());
    total_tris += static_cast<int64_t>(comp.tris.size());
    comps.push_back(std::move(comp));
  }

  out.component_count = static_cast<int64_t>(comps.size());
  out.vertex_count = static_cast<int64_t>(verts.size());
  out.face_count = total_faces;
  out.face_vertex_count = total_faces * 2;
  out.simplex_count = total_tris;
  out.full_measure = full_area;
  out.fluid_measure = fluid_area;

  if (out.vertex_points == nullptr) return PHX_MC_OK;
  if (out.component_capacity < 0 || out.vertex_capacity < 0 || out.face_capacity < 0 ||
      out.face_vertex_capacity < 0 || out.simplex_capacity < 0 || out.vertex_is_cut == nullptr ||
      out.vertex_grid_keys == nullptr || out.vertex_edge_frac == nullptr ||
      out.vertex_references == nullptr || out.vertex_body_tags == nullptr ||
      out.comp_measures == nullptr || out.comp_centroids == nullptr ||
      out.comp_face_offsets == nullptr || out.comp_simplex_offsets == nullptr ||
      out.face_vertex_offsets == nullptr || out.face_vertices == nullptr ||
      out.face_kinds == nullptr || out.face_axes == nullptr || out.face_sides == nullptr ||
      out.face_body_tags == nullptr || out.simplex_points == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (out.component_count > out.component_capacity || out.vertex_count > out.vertex_capacity ||
      out.face_count > out.face_capacity || out.face_vertex_count > out.face_vertex_capacity ||
      out.simplex_count > out.simplex_capacity) {
    return PHX_MC_CAPACITY_EXCEEDED;
  }

  for (size_t i = 0; i < verts.size(); ++i) {
    out.vertex_is_cut[i] = verts[i].key.is_cut;
    for (int k = 0; k < 6; ++k)
      out.vertex_grid_keys[6 * i + static_cast<size_t>(k)] = verts[i].key.g[static_cast<size_t>(k)];
    out.vertex_edge_frac[i] = verts[i].frac;
    out.vertex_points[2 * i + 0] = verts[i].pt[0];
    out.vertex_points[2 * i + 1] = verts[i].pt[1];
    out.vertex_references[2 * i + 0] = verts[i].ref[0];
    out.vertex_references[2 * i + 1] = verts[i].ref[1];
    out.vertex_body_tags[i] = verts[i].body_tag;
  }

  int64_t f_cur = 0;
  int64_t fv_cur = 0;
  int64_t s_cur = 0;
  out.comp_face_offsets[0] = 0;
  out.comp_simplex_offsets[0] = 0;
  out.face_vertex_offsets[0] = 0;
  for (size_t ci = 0; ci < comps.size(); ++ci) {
    out.comp_measures[ci] = comps[ci].area;
    out.comp_centroids[2 * ci + 0] = comps[ci].centroid[0];
    out.comp_centroids[2 * ci + 1] = comps[ci].centroid[1];
    for (const auto& e : comps[ci].shell) {
      out.face_vertices[fv_cur++] = e.start;
      out.face_vertices[fv_cur++] = e.stop;
      out.face_kinds[f_cur] = e.kind;
      out.face_axes[f_cur] = e.axis;
      out.face_sides[f_cur] = e.side;
      out.face_body_tags[f_cur] = e.tag;
      out.face_vertex_offsets[++f_cur] = fv_cur;
    }
    for (const auto& tri : comps[ci].tris) {
      for (int k = 0; k < 6; ++k)
        out.simplex_points[6 * s_cur + k] = tri[static_cast<size_t>(k)];
      ++s_cur;
    }
    out.comp_face_offsets[ci + 1] = f_cur;
    out.comp_simplex_offsets[ci + 1] = s_cur;
  }
  return PHX_MC_OK;
}

int32_t amr_cut_cell_3d(const int64_t* cell_coord, int64_t divisions, const double* lower,
                        const double* upper, double tolerance, const double* references,
                        const double* physical, const double* phi, const int32_t* body_tags,
                        phx_mc_amr_cut_cell_output& out) {
  const int64_t s1 = divisions + 1;
  const int64_t s2 = s1 * s1;
  auto sample_vert = [&](int64_t ix, int64_t iy, int64_t iz) -> AmrVert {
    const int64_t pos = ix * s2 + iy * s1 + iz;
    AmrVert v{};
    v.key.is_cut = 0;
    v.key.g = {cell_coord[0] * divisions + ix,
               cell_coord[1] * divisions + iy,
               cell_coord[2] * divisions + iz,
               0,
               0,
               0};
    for (int a = 0; a < 3; ++a) {
      v.ref[a] = references[3 * pos + a];
      v.pt[a] = physical[3 * pos + a];
    }
    v.phi = phi[pos];
    v.body_tag = body_tags[pos];
    return v;
  };

  struct Face3D {
    std::vector<int32_t> vids;
    int32_t kind;
    int32_t axis;
    int32_t side;
    int32_t tag;
  };
  struct Frag3D {
    std::vector<Face3D> faces;
    double volume = 0.0;
    double centroid[3]{};
  };

  std::map<AmrVertKey, int32_t> vert_lookup;
  std::vector<AmrVert> verts;
  auto intern = [&](const AmrVert& v) -> int32_t {
    auto it = vert_lookup.find(v.key);
    if (it != vert_lookup.end()) return it->second;
    const int32_t id = static_cast<int32_t>(verts.size());
    vert_lookup.emplace(v.key, id);
    verts.push_back(v);
    return id;
  };

  auto poly_area_vec = [&](const std::vector<AmrVert>& poly) -> std::array<double, 3> {
    double orig[3] = {0.0, 0.0, 0.0};
    for (const auto& v : poly) {
      for (int a = 0; a < 3; ++a)
        orig[a] += v.pt[a];
    }
    const double inv = 1.0 / static_cast<double>(poly.size());
    for (int a = 0; a < 3; ++a)
      orig[a] *= inv;
    std::array<double, 3> area = {0.0, 0.0, 0.0};
    for (size_t k = 0; k < poly.size(); ++k) {
      const auto& p0 = poly[k].pt;
      const auto& p1 = poly[(k + 1) % poly.size()].pt;
      const double u[3] = {p0[0] - orig[0], p0[1] - orig[1], p0[2] - orig[2]};
      const double w[3] = {p1[0] - orig[0], p1[1] - orig[1], p1[2] - orig[2]};
      area[0] += 0.5 * (u[1] * w[2] - u[2] * w[1]);
      area[1] += 0.5 * (u[2] * w[0] - u[0] * w[2]);
      area[2] += 0.5 * (u[0] * w[1] - u[1] * w[0]);
    }
    return area;
  };

  static constexpr int kPerms3[6][3] = {
      {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0},
  };

  std::vector<Frag3D> frags;
  double full_volume = 0.0;

  for (int64_t sx = 0; sx < divisions; ++sx) {
    for (int64_t sy = 0; sy < divisions; ++sy) {
      for (int64_t sz = 0; sz < divisions; ++sz) {
        for (const auto& perm : kPerms3) {
          int64_t cur[3] = {sx, sy, sz};
          AmrVert tet[4];
          tet[0] = sample_vert(cur[0], cur[1], cur[2]);
          for (int step = 0; step < 3; ++step) {
            ++cur[perm[step]];
            tet[step + 1] = sample_vert(cur[0], cur[1], cur[2]);
          }
          const double e0[3] = {tet[1].pt[0] - tet[0].pt[0], tet[1].pt[1] - tet[0].pt[1],
                                tet[1].pt[2] - tet[0].pt[2]};
          const double e1[3] = {tet[2].pt[0] - tet[0].pt[0], tet[2].pt[1] - tet[0].pt[1],
                                tet[2].pt[2] - tet[0].pt[2]};
          const double e2[3] = {tet[3].pt[0] - tet[0].pt[0], tet[3].pt[1] - tet[0].pt[1],
                                tet[3].pt[2] - tet[0].pt[2]};
          double det = det3(e0, e1, e2);
          if (!std::isfinite(det) || std::fabs(det) <= tolerance * tolerance * tolerance) {
            return PHX_MC_DEGENERATE_INPUT;
          }
          if (det < 0.0) {
            std::swap(tet[1], tet[2]);
            det = -det;
          }
          full_volume += det / 6.0;

          int npos = 0;
          for (int k = 0; k < 4; ++k) {
            if (tet[k].phi > 0.0) ++npos;
          }
          if (npos == 0) continue;

          std::vector<Face3D> faces;
          std::vector<std::vector<AmrVert>> face_polys;
          // 4 oriented faces of the tetrahedron.
          for (int omit = 0; omit < 4; ++omit) {
            AmrVert f[3];
            int idx = 0;
            for (int k = 0; k < 4; ++k) {
              if (k != omit) f[idx++] = tet[k];
            }
            const double u[3] = {f[1].pt[0] - f[0].pt[0], f[1].pt[1] - f[0].pt[1],
                                 f[1].pt[2] - f[0].pt[2]};
            const double v[3] = {f[2].pt[0] - f[0].pt[0], f[2].pt[1] - f[0].pt[1],
                                 f[2].pt[2] - f[0].pt[2]};
            const double nrm[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
                                   u[0] * v[1] - u[1] * v[0]};
            const double opp[3] = {tet[omit].pt[0] - f[0].pt[0], tet[omit].pt[1] - f[0].pt[1],
                                   tet[omit].pt[2] - f[0].pt[2]};
            if ((nrm[0] * opp[0] + nrm[1] * opp[1]) + nrm[2] * opp[2] > 0.0) {
              std::swap(f[1], f[2]);
            }

            std::vector<AmrVert> clipped;
            for (int k = 0; k < 3; ++k) {
              const AmrVert& a = f[k];
              const AmrVert& b = f[(k + 1) % 3];
              const bool a_in = a.phi > 0.0;
              const bool b_in = b.phi > 0.0;
              if (a_in) clipped.push_back(a);
              if (a_in != b_in) clipped.push_back(make_edge_vert(3, a, b));
            }
            std::vector<AmrVert> unique;
            for (const auto& vv : clipped) {
              if (unique.empty() || !(unique.back().key == vv.key)) unique.push_back(vv);
            }
            if (unique.size() > 1 && unique.front().key == unique.back().key) unique.pop_back();
            if (unique.size() < 3) continue;
            const auto av = poly_area_vec(unique);
            const double anorm = std::sqrt((av[0] * av[0] + av[1] * av[1]) + av[2] * av[2]);
            if (anorm <= tolerance) continue;

            int32_t kind = kFaceInternal;
            int32_t axis = -1;
            int32_t side = -1;
            for (int ax = 0; ax < 3; ++ax) {
              bool all_lo = true, all_hi = true;
              for (const auto& vv : unique) {
                if (std::fabs(vv.ref[ax] - lower[ax]) > tolerance) all_lo = false;
                if (std::fabs(vv.ref[ax] - upper[ax]) > tolerance) all_hi = false;
              }
              if (all_lo) {
                kind = kFacePhysical;
                axis = ax;
                side = 0;
                break;
              }
              if (all_hi) {
                kind = kFacePhysical;
                axis = ax;
                side = 1;
                break;
              }
            }
            std::vector<int32_t> vids;
            vids.reserve(unique.size());
            for (const auto& vv : unique)
              vids.push_back(intern(vv));
            faces.push_back({std::move(vids), kind, axis, side, -1});
            face_polys.push_back(std::move(unique));
          }

          // Cap face when cut.
          if (npos != 4) {
            std::map<AmrVertKey, AmrVert> isects;
            for (int a = 0; a < 4; ++a) {
              for (int b = a + 1; b < 4; ++b) {
                if ((tet[a].phi > 0.0) != (tet[b].phi > 0.0)) {
                  AmrVert iv = make_edge_vert(3, tet[a], tet[b]);
                  isects[iv.key] = iv;
                }
              }
            }
            if (isects.size() >= 3) {
              std::vector<AmrVert> cap;
              cap.reserve(isects.size());
              for (const auto& [k, vv] : isects)
                cap.push_back(vv);
              const int32_t tag = cap[0].body_tag;
              for (const auto& vv : cap) {
                if (vv.body_tag != tag) return PHX_MC_INVALID_INPUT;
              }
              const double mat[3][3] = {
                  {tet[1].pt[0] - tet[0].pt[0], tet[1].pt[1] - tet[0].pt[1],
                   tet[1].pt[2] - tet[0].pt[2]},
                  {tet[2].pt[0] - tet[0].pt[0], tet[2].pt[1] - tet[0].pt[1],
                   tet[2].pt[2] - tet[0].pt[2]},
                  {tet[3].pt[0] - tet[0].pt[0], tet[3].pt[1] - tet[0].pt[1],
                   tet[3].pt[2] - tet[0].pt[2]},
              };
              const double rhs[3] = {tet[1].phi - tet[0].phi, tet[2].phi - tet[0].phi,
                                     tet[3].phi - tet[0].phi};
              double grad[3];
              if (!solve_linear_3x3(mat, rhs, grad)) return PHX_MC_DEGENERATE_INPUT;
              const double gn =
                  std::sqrt((grad[0] * grad[0] + grad[1] * grad[1]) + grad[2] * grad[2]);
              if (!(gn > 0.0)) return PHX_MC_DEGENERATE_INPUT;
              const double out_n[3] = {-grad[0] / gn, -grad[1] / gn, -grad[2] / gn};
              double ctr[3] = {0.0, 0.0, 0.0};
              for (const auto& vv : cap) {
                for (int a = 0; a < 3; ++a)
                  ctr[a] += vv.pt[a];
              }
              for (int a = 0; a < 3; ++a)
                ctr[a] /= static_cast<double>(cap.size());
              double u0[3] = {cap[0].pt[0] - ctr[0], cap[0].pt[1] - ctr[1], cap[0].pt[2] - ctr[2]};
              const double u0n = std::sqrt((u0[0] * u0[0] + u0[1] * u0[1]) + u0[2] * u0[2]);
              if (!(u0n > 0.0)) return PHX_MC_DEGENERATE_INPUT;
              for (int a = 0; a < 3; ++a)
                u0[a] /= u0n;
              const double u1[3] = {out_n[1] * u0[2] - out_n[2] * u0[1],
                                    out_n[2] * u0[0] - out_n[0] * u0[2],
                                    out_n[0] * u0[1] - out_n[1] * u0[0]};
              std::vector<std::pair<double, size_t>> angles;
              angles.reserve(cap.size());
              for (size_t k = 0; k < cap.size(); ++k) {
                const double dx = cap[k].pt[0] - ctr[0];
                const double dy = cap[k].pt[1] - ctr[1];
                const double dz = cap[k].pt[2] - ctr[2];
                const double ang = std::atan2((dx * u1[0] + dy * u1[1]) + dz * u1[2],
                                              (dx * u0[0] + dy * u0[1]) + dz * u0[2]);
                angles.push_back({ang, k});
              }
              std::stable_sort(angles.begin(), angles.end(),
                               [](const auto& a, const auto& b) { return a.first < b.first; });
              std::vector<AmrVert> ordered;
              ordered.reserve(cap.size());
              for (const auto& [ang, idx] : angles)
                ordered.push_back(cap[idx]);
              const auto av = poly_area_vec(ordered);
              if ((av[0] * out_n[0] + av[1] * out_n[1]) + av[2] * out_n[2] < 0.0) {
                std::reverse(ordered.begin(), ordered.end());
              }
              std::vector<int32_t> vids;
              vids.reserve(ordered.size());
              for (const auto& vv : ordered)
                vids.push_back(intern(vv));
              faces.push_back({std::move(vids), kFaceEmbedded, -1, -1, tag});
              face_polys.push_back(std::move(ordered));
            }
          }

          if (faces.size() < 4) return PHX_MC_DEGENERATE_INPUT;
          // Polyhedron volume & centroid.
          std::map<int32_t, std::array<double, 3>> uniq_pts;
          for (const auto& f : faces) {
            for (int32_t vid : f.vids) {
              uniq_pts[vid] = {verts[static_cast<size_t>(vid)].pt[0],
                               verts[static_cast<size_t>(vid)].pt[1],
                               verts[static_cast<size_t>(vid)].pt[2]};
            }
          }
          double ref_pt[3] = {0.0, 0.0, 0.0};
          for (const auto& [vid, pt] : uniq_pts) {
            for (int a = 0; a < 3; ++a)
              ref_pt[a] += pt[static_cast<size_t>(a)];
          }
          for (int a = 0; a < 3; ++a)
            ref_pt[a] /= static_cast<double>(uniq_pts.size());
          double vol = 0.0;
          double mom[3] = {0.0, 0.0, 0.0};
          for (const auto& f : faces) {
            const double* p0 = verts[static_cast<size_t>(f.vids[0])].pt;
            for (size_t k = 1; k + 1 < f.vids.size(); ++k) {
              const double* p1 = verts[static_cast<size_t>(f.vids[k])].pt;
              const double* p2 = verts[static_cast<size_t>(f.vids[k + 1])].pt;
              const double a[3] = {p0[0] - ref_pt[0], p0[1] - ref_pt[1], p0[2] - ref_pt[2]};
              const double b[3] = {p1[0] - ref_pt[0], p1[1] - ref_pt[1], p1[2] - ref_pt[2]};
              const double c[3] = {p2[0] - ref_pt[0], p2[1] - ref_pt[1], p2[2] - ref_pt[2]};
              const double tv = det3(a, b, c) / 6.0;
              vol += tv;
              for (int d = 0; d < 3; ++d) {
                mom[d] += tv * (ref_pt[d] + p0[d] + p1[d] + p2[d]) * 0.25;
              }
            }
          }
          if (!std::isfinite(vol) || vol <= tolerance) return PHX_MC_DEGENERATE_INPUT;
          Frag3D frag{};
          frag.faces = std::move(faces);
          frag.volume = vol;
          for (int d = 0; d < 3; ++d)
            frag.centroid[d] = mom[d] / vol;
          frags.push_back(std::move(frag));
        }
      }
    }
  }

  auto face_key = [](const std::vector<int32_t>& vids) {
    std::vector<int32_t> k = vids;
    std::sort(k.begin(), k.end());
    return k;
  };

  UnionFind uf(frags.size());
  std::map<std::vector<int32_t>, std::vector<int32_t>> internal_inc;
  for (size_t fi = 0; fi < frags.size(); ++fi) {
    for (const auto& f : frags[fi].faces) {
      if (f.kind == kFaceInternal) {
        internal_inc[face_key(f.vids)].push_back(static_cast<int32_t>(fi));
      }
    }
  }
  for (const auto& [k, inc] : internal_inc) {
    if (inc.size() > 2) return PHX_MC_INVALID_INPUT;
    if (inc.size() == 2) uf.join(inc[0], inc[1]);
  }

  std::map<int32_t, std::vector<int32_t>> groups;
  for (size_t i = 0; i < frags.size(); ++i) {
    groups[uf.root(static_cast<int32_t>(i))].push_back(static_cast<int32_t>(i));
  }

  double fluid_vol = 0.0;
  for (const auto& f : frags)
    fluid_vol += f.volume;

  struct CompOut3D {
    double volume = 0.0;
    double centroid[3]{};
    std::vector<Face3D> shell;
    std::vector<std::array<double, 12>> tets;
  };
  std::vector<CompOut3D> comps;
  int64_t total_faces = 0;
  int64_t total_fv = 0;
  int64_t total_tets = 0;
  const double tol3 = tolerance * tolerance * tolerance;

  for (const auto& [root_id, members] : groups) {
    (void)root_id;
    CompOut3D comp{};
    double mom[3] = {0.0, 0.0, 0.0};
    std::map<std::vector<int32_t>, std::vector<Face3D>> f_inc;
    for (int32_t fi : members) {
      const auto& f = frags[static_cast<size_t>(fi)];
      comp.volume += f.volume;
      for (int a = 0; a < 3; ++a)
        mom[a] += f.volume * f.centroid[a];
      for (const auto& face : f.faces) {
        f_inc[face_key(face.vids)].push_back(face);
        const double* p0 = verts[static_cast<size_t>(face.vids[0])].pt;
        for (size_t k = 1; k + 1 < face.vids.size(); ++k) {
          const double* p1 = verts[static_cast<size_t>(face.vids[k])].pt;
          const double* p2 = verts[static_cast<size_t>(face.vids[k + 1])].pt;
          const double a[3] = {p0[0] - f.centroid[0], p0[1] - f.centroid[1], p0[2] - f.centroid[2]};
          const double b[3] = {p1[0] - f.centroid[0], p1[1] - f.centroid[1], p1[2] - f.centroid[2]};
          const double c[3] = {p2[0] - f.centroid[0], p2[1] - f.centroid[1], p2[2] - f.centroid[2]};
          double d = det3(a, b, c);
          std::array<double, 12> tet_pts{f.centroid[0], f.centroid[1], f.centroid[2], p0[0],
                                         p0[1],         p0[2],         p1[0],         p1[1],
                                         p1[2],         p2[0],         p2[1],         p2[2]};
          if (d < 0.0) {
            for (int ax = 0; ax < 3; ++ax) {
              std::swap(tet_pts[static_cast<size_t>(6 + ax)], tet_pts[static_cast<size_t>(9 + ax)]);
            }
            d = -d;
          }
          if (d > tol3) comp.tets.push_back(tet_pts);
        }
      }
    }
    for (int a = 0; a < 3; ++a)
      comp.centroid[a] = mom[a] / comp.volume;
    for (const auto& [k, list] : f_inc) {
      if (list.size() == 1) {
        if (list[0].kind == kFaceInternal) return PHX_MC_INVALID_INPUT;
        comp.shell.push_back(list[0]);
      } else if (list.size() != 2) {
        return PHX_MC_INVALID_INPUT;
      }
    }
    if (comp.shell.size() < 4 || comp.volume <= tolerance || comp.tets.empty()) {
      return PHX_MC_DEGENERATE_INPUT;
    }
    total_faces += static_cast<int64_t>(comp.shell.size());
    for (const auto& sf : comp.shell)
      total_fv += static_cast<int64_t>(sf.vids.size());
    total_tets += static_cast<int64_t>(comp.tets.size());
    comps.push_back(std::move(comp));
  }

  out.component_count = static_cast<int64_t>(comps.size());
  out.vertex_count = static_cast<int64_t>(verts.size());
  out.face_count = total_faces;
  out.face_vertex_count = total_fv;
  out.simplex_count = total_tets;
  out.full_measure = full_volume;
  out.fluid_measure = fluid_vol;

  if (out.vertex_points == nullptr) return PHX_MC_OK;
  if (out.component_capacity < 0 || out.vertex_capacity < 0 || out.face_capacity < 0 ||
      out.face_vertex_capacity < 0 || out.simplex_capacity < 0 || out.vertex_is_cut == nullptr ||
      out.vertex_grid_keys == nullptr || out.vertex_edge_frac == nullptr ||
      out.vertex_references == nullptr || out.vertex_body_tags == nullptr ||
      out.comp_measures == nullptr || out.comp_centroids == nullptr ||
      out.comp_face_offsets == nullptr || out.comp_simplex_offsets == nullptr ||
      out.face_vertex_offsets == nullptr || out.face_vertices == nullptr ||
      out.face_kinds == nullptr || out.face_axes == nullptr || out.face_sides == nullptr ||
      out.face_body_tags == nullptr || out.simplex_points == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (out.component_count > out.component_capacity || out.vertex_count > out.vertex_capacity ||
      out.face_count > out.face_capacity || out.face_vertex_count > out.face_vertex_capacity ||
      out.simplex_count > out.simplex_capacity) {
    return PHX_MC_CAPACITY_EXCEEDED;
  }

  for (size_t i = 0; i < verts.size(); ++i) {
    out.vertex_is_cut[i] = verts[i].key.is_cut;
    for (int k = 0; k < 6; ++k)
      out.vertex_grid_keys[6 * i + static_cast<size_t>(k)] = verts[i].key.g[static_cast<size_t>(k)];
    out.vertex_edge_frac[i] = verts[i].frac;
    for (int a = 0; a < 3; ++a) {
      out.vertex_points[3 * i + static_cast<size_t>(a)] = verts[i].pt[a];
      out.vertex_references[3 * i + static_cast<size_t>(a)] = verts[i].ref[a];
    }
    out.vertex_body_tags[i] = verts[i].body_tag;
  }

  int64_t f_cur = 0;
  int64_t fv_cur = 0;
  int64_t s_cur = 0;
  out.comp_face_offsets[0] = 0;
  out.comp_simplex_offsets[0] = 0;
  out.face_vertex_offsets[0] = 0;
  for (size_t ci = 0; ci < comps.size(); ++ci) {
    out.comp_measures[ci] = comps[ci].volume;
    for (int a = 0; a < 3; ++a) {
      out.comp_centroids[3 * ci + static_cast<size_t>(a)] = comps[ci].centroid[a];
    }
    for (const auto& sf : comps[ci].shell) {
      for (int32_t vid : sf.vids)
        out.face_vertices[fv_cur++] = vid;
      out.face_kinds[f_cur] = sf.kind;
      out.face_axes[f_cur] = sf.axis;
      out.face_sides[f_cur] = sf.side;
      out.face_body_tags[f_cur] = sf.tag;
      out.face_vertex_offsets[++f_cur] = fv_cur;
    }
    for (const auto& tet : comps[ci].tets) {
      for (int k = 0; k < 12; ++k)
        out.simplex_points[12 * s_cur + k] = tet[static_cast<size_t>(k)];
      ++s_cur;
    }
    out.comp_face_offsets[ci + 1] = f_cur;
    out.comp_simplex_offsets[ci + 1] = s_cur;
  }
  return PHX_MC_OK;
}

int32_t iga_uv_classify_polygon(int64_t poly_vertex_count, const double* poly_vertices,
                                int64_t point_count, const double* points, double tolerance,
                                int8_t* out_labels) {
  for (int64_t p = 0; p < point_count; ++p) {
    const double* pt = points + 2 * p;
    int winding = 0;
    bool on_boundary = false;
    for (int64_t e = 0; e < poly_vertex_count; ++e) {
      const double* a = poly_vertices + 2 * e;
      const double* b = poly_vertices + 2 * ((e + 1) % poly_vertex_count);
      if (point_on_segment_exact(pt, a, b, tolerance)) {
        on_boundary = true;
        break;
      }
      if (a[1] <= pt[1] && pt[1] < b[1]) {
        if (orient2d_filtered(a, b, pt) > 0) ++winding;
      } else if (b[1] <= pt[1] && pt[1] < a[1]) {
        if (orient2d_filtered(a, b, pt) < 0) --winding;
      }
    }
    if (on_boundary)
      out_labels[p] = 0;
    else if (winding != 0)
      out_labels[p] = 1;
    else
      out_labels[p] = -1;
  }
  return PHX_MC_OK;
}

int32_t iga_uv_loops_intersect(int64_t loop_a_count, const double* loop_a, int64_t loop_b_count,
                               const double* loop_b, double tolerance, uint8_t* out_intersects) {
  *out_intersects = 0;
  if (loop_b_count == 0) {
    for (int64_t i = 0; i < loop_a_count; ++i) {
      const double* a = loop_a + 2 * i;
      const double* b = loop_a + 2 * ((i + 1) % loop_a_count);
      for (int64_t j = i + 1; j < loop_a_count; ++j) {
        if (j == (i + 1) % loop_a_count || i == (j + 1) % loop_a_count) continue;
        const double* c = loop_a + 2 * j;
        const double* d = loop_a + 2 * ((j + 1) % loop_a_count);
        if (segments_intersect_tol_exact(a, b, c, d, tolerance)) {
          *out_intersects = 1;
          return PHX_MC_OK;
        }
      }
    }
    return PHX_MC_OK;
  }
  for (int64_t i = 0; i < loop_a_count; ++i) {
    const double* a = loop_a + 2 * i;
    const double* b = loop_a + 2 * ((i + 1) % loop_a_count);
    for (int64_t j = 0; j < loop_b_count; ++j) {
      const double* c = loop_b + 2 * j;
      const double* d = loop_b + 2 * ((j + 1) % loop_b_count);
      if (segments_intersect_tol_exact(a, b, c, d, tolerance)) {
        *out_intersects = 1;
        return PHX_MC_OK;
      }
    }
  }
  return PHX_MC_OK;
}

int32_t iga_uv_clip_polygons_box(int64_t loop_count, const int64_t* loop_offsets,
                                 const double* loop_vertices, int64_t box_count,
                                 const double* box_bounds, int64_t out_vertex_capacity,
                                 int64_t* out_poly_offsets, double* out_vertices,
                                 int64_t* out_total_vertices) {
  auto clip_axis = [](const std::vector<std::array<double, 2>>& poly, int axis, double bound,
                      bool keep_greater) {
    std::vector<std::array<double, 2>> res;
    if (poly.empty()) return res;
    res.reserve(poly.size() + 2);
    auto prev = poly.back();
    bool prev_in = keep_greater ? (prev[static_cast<size_t>(axis)] >= bound)
                                : (prev[static_cast<size_t>(axis)] <= bound);
    for (const auto& cur : poly) {
      const bool cur_in = keep_greater ? (cur[static_cast<size_t>(axis)] >= bound)
                                       : (cur[static_cast<size_t>(axis)] <= bound);
      if (cur_in != prev_in) {
        const double delta = cur[static_cast<size_t>(axis)] - prev[static_cast<size_t>(axis)];
        if (delta != 0.0) {
          const double ratio = (bound - prev[static_cast<size_t>(axis)]) / delta;
          res.push_back(
              {prev[0] + ratio * (cur[0] - prev[0]), prev[1] + ratio * (cur[1] - prev[1])});
        }
      }
      if (cur_in) res.push_back(cur);
      prev = cur;
      prev_in = cur_in;
    }
    return res;
  };

  std::vector<std::array<double, 2>> all_verts;
  out_poly_offsets[0] = 0;
  int64_t pair_idx = 0;
  for (int64_t b = 0; b < box_count; ++b) {
    const double u0 = box_bounds[4 * b + 0];
    const double u1 = box_bounds[4 * b + 1];
    const double v0 = box_bounds[4 * b + 2];
    const double v1 = box_bounds[4 * b + 3];
    for (int64_t l = 0; l < loop_count; ++l) {
      const int64_t start = loop_offsets[l];
      const int64_t stop = loop_offsets[l + 1];
      std::vector<std::array<double, 2>> poly(static_cast<size_t>(stop - start));
      for (int64_t k = start; k < stop; ++k) {
        poly[static_cast<size_t>(k - start)] = {loop_vertices[2 * k + 0], loop_vertices[2 * k + 1]};
      }
      poly = clip_axis(poly, 0, u0, true);
      poly = clip_axis(poly, 0, u1, false);
      poly = clip_axis(poly, 1, v0, true);
      poly = clip_axis(poly, 1, v1, false);
      all_verts.insert(all_verts.end(), poly.begin(), poly.end());
      out_poly_offsets[++pair_idx] = static_cast<int64_t>(all_verts.size());
    }
  }
  const int64_t total = static_cast<int64_t>(all_verts.size());
  if (out_total_vertices != nullptr) *out_total_vertices = total;
  if (out_vertices == nullptr) return PHX_MC_OK;
  if (total > out_vertex_capacity) return PHX_MC_CAPACITY_EXCEEDED;
  for (int64_t i = 0; i < total; ++i) {
    out_vertices[2 * i + 0] = all_verts[static_cast<size_t>(i)][0];
    out_vertices[2 * i + 1] = all_verts[static_cast<size_t>(i)][1];
  }
  return PHX_MC_OK;
}

// ============================================================================
// 4d. Exact Rational Tetrahedron-Halfspace Polytope Clipping
// ============================================================================

int32_t clip_tet_halfspaces_exact(const uint8_t* tet_num, const uint8_t* tet_den,
                                  int32_t input_word_limbs, int32_t plane_count,
                                  const uint8_t* plane_normal_num, const uint8_t* plane_normal_den,
                                  const uint8_t* plane_rhs_num, const uint8_t* plane_rhs_den,
                                  phx_mc_exact_plane_clip_output& out) {
  const size_t in_bytes = static_cast<size_t>(input_word_limbs) * 8;
  auto read_rat = [&](const uint8_t* n_buf, const uint8_t* d_buf, size_t idx, BigRat& dst) -> bool {
    BigInt n = BigInt::from_twos_complement_le(n_buf + idx * in_bytes, in_bytes);
    BigInt d = BigInt::from_twos_complement_le(d_buf + idx * in_bytes, in_bytes);
    if (d.is_zero()) return false;
    dst = BigRat(std::move(n), std::move(d));
    return true;
  };

  using RatPt3 = std::array<BigRat, 3>;
  auto dot3 = [](const RatPt3& a, const RatPt3& b) -> BigRat {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  };
  auto sub3 = [](const RatPt3& a, const RatPt3& b) -> RatPt3 {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
  };
  auto cross3 = [](const RatPt3& a, const RatPt3& b) -> RatPt3 {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
  };

  // Load 4 exact tetrahedron vertices.
  std::vector<RatPt3> verts(4);
  for (size_t v = 0; v < 4; ++v) {
    for (size_t a = 0; a < 3; ++a) {
      if (!read_rat(tet_num, tet_den, 3 * v + a, verts[v][a])) return PHX_MC_INVALID_INPUT;
    }
  }
  // Check positive volume & orient tetrahedron faces outward.
  const BigRat det_tet =
      dot3(sub3(verts[1], verts[0]), cross3(sub3(verts[2], verts[0]), sub3(verts[3], verts[0])));
  if (det_tet.is_zero()) return PHX_MC_DEGENERATE_INPUT;

  // Load all planes (normal . x <= rhs).
  struct ExactPlane {
    RatPt3 normal;
    BigRat rhs;
  };
  std::vector<ExactPlane> planes(static_cast<size_t>(plane_count));
  for (size_t p = 0; p < static_cast<size_t>(plane_count); ++p) {
    for (size_t a = 0; a < 3; ++a) {
      if (!read_rat(plane_normal_num, plane_normal_den, 3 * p + a, planes[p].normal[a])) {
        return PHX_MC_INVALID_INPUT;
      }
    }
    if (!read_rat(plane_rhs_num, plane_rhs_den, p, planes[p].rhs)) return PHX_MC_INVALID_INPUT;
  }

  // Initial polytope faces of the tetrahedron (outward CCW).
  struct ExactFace {
    int32_t plane_idx;
    std::vector<int32_t> loop;
  };
  std::vector<ExactFace> faces;
  static constexpr int kTetFaceIdx[4][4] = {{1, 2, 3, 0}, {0, 3, 2, 1}, {0, 1, 3, 2}, {0, 2, 1, 3}};
  for (int fi = 0; fi < 4; ++fi) {
    int32_t v0 = kTetFaceIdx[fi][0];
    int32_t v1 = kTetFaceIdx[fi][1];
    int32_t v2 = kTetFaceIdx[fi][2];
    const int32_t opp = kTetFaceIdx[fi][3];
    const RatPt3 nrm = cross3(sub3(verts[static_cast<size_t>(v1)], verts[static_cast<size_t>(v0)]),
                              sub3(verts[static_cast<size_t>(v2)], verts[static_cast<size_t>(v0)]));
    if (dot3(nrm, sub3(verts[static_cast<size_t>(opp)], verts[static_cast<size_t>(v0)])).sign() >
        0) {
      std::swap(v1, v2);
    }
    // Find which input plane matches this tet face (or -1).
    int32_t matched_plane = -1;
    for (int32_t p = 0; p < plane_count; ++p) {
      const auto& pl = planes[static_cast<size_t>(p)];
      if (dot3(pl.normal, verts[static_cast<size_t>(v0)]) == pl.rhs &&
          dot3(pl.normal, verts[static_cast<size_t>(v1)]) == pl.rhs &&
          dot3(pl.normal, verts[static_cast<size_t>(v2)]) == pl.rhs &&
          dot3(pl.normal, verts[static_cast<size_t>(opp)]) < pl.rhs) {
        matched_plane = p;
        break;
      }
    }
    faces.push_back({matched_plane, {v0, v1, v2}});
  }

  // Clip incrementally by every plane in [0, plane_count).
  bool empty = false;
  for (int32_t p = 0; p < plane_count; ++p) {
    const auto& pl = planes[static_cast<size_t>(p)];
    const size_t nv = verts.size();
    std::vector<BigRat> val(nv);
    std::vector<int8_t> side(nv);
    bool any_pos = false;
    bool any_neg = false;
    for (size_t i = 0; i < nv; ++i) {
      val[i] = dot3(pl.normal, verts[i]) - pl.rhs;
      const int s = val[i].sign();
      side[i] = static_cast<int8_t>(s);
      if (s > 0) any_pos = true;
      if (s < 0) any_neg = true;
    }
    if (!any_pos) continue;
    if (!any_neg) {
      empty = true;
      break;
    }

    std::map<std::pair<int32_t, int32_t>, int32_t> edge_cut;
    auto cut_v = [&](int32_t a, int32_t b) -> int32_t {
      const int32_t lo = std::min(a, b);
      const int32_t hi = std::max(a, b);
      const auto key = std::make_pair(lo, hi);
      auto it = edge_cut.find(key);
      if (it != edge_cut.end()) return it->second;
      const BigRat t = (-val[static_cast<size_t>(lo)]) /
                       (val[static_cast<size_t>(hi)] - val[static_cast<size_t>(lo)]);
      RatPt3 pt;
      for (size_t ax = 0; ax < 3; ++ax) {
        pt[ax] = verts[static_cast<size_t>(lo)][ax] +
                 t * (verts[static_cast<size_t>(hi)][ax] - verts[static_cast<size_t>(lo)][ax]);
      }
      const int32_t id = static_cast<int32_t>(verts.size());
      verts.push_back(std::move(pt));
      edge_cut.emplace(key, id);
      return id;
    };

    std::vector<ExactFace> next_faces;
    next_faces.reserve(faces.size() + 1);
    for (const auto& f : faces) {
      bool all_ge = true;
      for (int32_t vid : f.loop) {
        if (side[static_cast<size_t>(vid)] < 0) {
          all_ge = false;
          break;
        }
      }
      if (all_ge) continue;
      std::vector<int32_t> clipped;
      const size_t cnt = f.loop.size();
      for (size_t k = 0; k < cnt; ++k) {
        const int32_t a = f.loop[k];
        const int32_t b = f.loop[(k + 1) % cnt];
        const int8_t sa = side[static_cast<size_t>(a)];
        const int8_t sb = side[static_cast<size_t>(b)];
        if (sa <= 0) clipped.push_back(a);
        if (sa * sb == -1) clipped.push_back(cut_v(a, b));
      }
      std::vector<int32_t> dedup;
      for (int32_t vid : clipped) {
        if (dedup.empty() || dedup.back() != vid) dedup.push_back(vid);
      }
      if (dedup.size() > 1 && dedup.front() == dedup.back()) dedup.pop_back();
      if (dedup.size() >= 3) next_faces.push_back({f.plane_idx, std::move(dedup)});
    }
    if (next_faces.empty()) {
      empty = true;
      break;
    }

    // Recover cap cycle from unmatched directed half-edges.
    std::set<std::pair<int32_t, int32_t>> directed;
    for (const auto& f : next_faces) {
      for (size_t k = 0; k < f.loop.size(); ++k) {
        directed.emplace(f.loop[k], f.loop[(k + 1) % f.loop.size()]);
      }
    }
    std::map<int32_t, int32_t> cap_next;
    for (const auto& [u, v] : directed) {
      if (directed.find({v, u}) == directed.end()) cap_next[v] = u;
    }
    if (cap_next.size() < 3) {
      empty = true;
      break;
    }
    const int32_t start = cap_next.begin()->first;
    std::vector<int32_t> cap_loop{start};
    std::set<int32_t> vis{start};
    int32_t cur = cap_next[start];
    bool cap_ok = true;
    while (cur != start) {
      if (vis.find(cur) != vis.end() || cap_next.find(cur) == cap_next.end()) {
        cap_ok = false;
        break;
      }
      vis.insert(cur);
      cap_loop.push_back(cur);
      cur = cap_next[cur];
    }
    if (!cap_ok || cap_loop.size() != cap_next.size() || cap_loop.size() < 3) {
      empty = true;
      break;
    }
    next_faces.push_back({p, std::move(cap_loop)});

    // Compact vertices.
    std::vector<int32_t> remap(verts.size(), -1);
    std::vector<RatPt3> compact;
    for (const auto& f : next_faces) {
      for (int32_t vid : f.loop) {
        if (remap[static_cast<size_t>(vid)] < 0) {
          remap[static_cast<size_t>(vid)] = static_cast<int32_t>(compact.size());
          compact.push_back(verts[static_cast<size_t>(vid)]);
        }
      }
    }
    for (auto& f : next_faces) {
      for (int32_t& vid : f.loop)
        vid = remap[static_cast<size_t>(vid)];
    }
    verts = std::move(compact);
    faces = std::move(next_faces);
  }

  if (empty || verts.size() < 4 || faces.size() < 4) {
    out.vertex_count = 0;
    out.face_count = 0;
    out.face_vertex_count = 0;
    return PHX_MC_OK;
  }

  // Sort vertices lexicographically by exact rational (x, y, z) to match sorted(intersections).
  std::vector<size_t> order(verts.size());
  std::iota(order.begin(), order.end(), size_t{0});
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    for (size_t ax = 0; ax < 3; ++ax) {
      const int c = BigRat::cmp(verts[a][ax], verts[b][ax]);
      if (c != 0) return c < 0;
    }
    return false;
  });
  std::vector<int32_t> inv_order(verts.size());
  std::vector<RatPt3> sorted_verts(verts.size());
  for (size_t i = 0; i < verts.size(); ++i) {
    sorted_verts[i] = verts[order[i]];
    inv_order[order[i]] = static_cast<int32_t>(i);
  }
  for (auto& f : faces) {
    for (int32_t& vid : f.loop)
      vid = inv_order[static_cast<size_t>(vid)];
  }
  verts = std::move(sorted_verts);

  // Determine required word_limbs in {4, 8, 16, 32, 64}.
  size_t max_bits = 1;
  for (const auto& pt : verts) {
    for (size_t ax = 0; ax < 3; ++ax) {
      max_bits = std::max(max_bits, pt[ax].num.bit_length() + 1);
      max_bits = std::max(max_bits, pt[ax].den.bit_length() + 1);
    }
  }
  int32_t needed_limbs = 4;
  if (max_bits > 4 * 64) needed_limbs = 8;
  if (max_bits > 8 * 64) needed_limbs = 16;
  if (max_bits > 16 * 64) needed_limbs = 32;
  if (max_bits > 32 * 64) needed_limbs = 64;
  if (max_bits > 64 * 64) return PHX_MC_RANGE_ERROR;

  int64_t total_fv = 0;
  for (const auto& f : faces)
    total_fv += static_cast<int64_t>(f.loop.size());

  out.vertex_count = static_cast<int64_t>(verts.size());
  out.face_count = static_cast<int64_t>(faces.size());
  out.face_vertex_count = total_fv;
  if (out.coord_num == nullptr) {
    out.word_limbs = needed_limbs;
    return PHX_MC_OK;
  }
  if (out.word_limbs < needed_limbs) {
    out.word_limbs = needed_limbs;
    return PHX_MC_RANGE_ERROR;
  }
  if (out.vertex_count > out.vertex_capacity || out.face_count > out.face_capacity ||
      out.face_vertex_count > out.face_vertex_capacity) {
    return PHX_MC_CAPACITY_EXCEEDED;
  }

  const size_t out_bytes = static_cast<size_t>(out.word_limbs) * 8;
  for (size_t i = 0; i < verts.size(); ++i) {
    for (size_t ax = 0; ax < 3; ++ax) {
      if (!verts[i][ax].num.to_twos_complement_le(out.coord_num + (3 * i + ax) * out_bytes,
                                                  out_bytes) ||
          !verts[i][ax].den.to_twos_complement_le(out.coord_den + (3 * i + ax) * out_bytes,
                                                  out_bytes)) {
        return PHX_MC_RANGE_ERROR;
      }
      out.coord_f64[3 * i + ax] = verts[i][ax].to_double();
    }
    uint64_t mask = 0;
    for (int32_t p = 0; p < plane_count && p < 64; ++p) {
      const auto& pl = planes[static_cast<size_t>(p)];
      if (dot3(pl.normal, verts[i]) == pl.rhs) mask |= (uint64_t{1} << p);
    }
    out.active_plane_mask[i] = mask;
  }

  int64_t fv_cur = 0;
  out.face_offsets[0] = 0;
  for (size_t fi = 0; fi < faces.size(); ++fi) {
    out.face_plane_index[fi] = faces[fi].plane_idx;
    for (int32_t vid : faces[fi].loop)
      out.face_vertices[fv_cur++] = vid;
    out.face_offsets[fi + 1] = fv_cur;
  }
  return PHX_MC_OK;
}

// ============================================================================
// 4e. Convex Fracture Authoring (Half-space Clipping & Coplanar Interfaces)
// ============================================================================

int32_t fracture_clip_cell_plane(int64_t vertex_count, const double* vertices, int64_t face_count,
                                 const int64_t* face_offsets, const int32_t* face_vertices,
                                 const double* face_normals, const double* plane_normal,
                                 double plane_offset, double plane_tol, int64_t out_vertex_capacity,
                                 int64_t out_face_capacity, int64_t out_fv_capacity,
                                 int64_t* out_vertex_count, int64_t* out_face_count,
                                 int64_t* out_fv_count, double* out_vertices,
                                 int64_t* out_face_offsets, int32_t* out_face_vertices,
                                 double* out_face_normals) {
  ConvexCell cell;
  cell.verts.resize(static_cast<size_t>(vertex_count));
  for (int64_t i = 0; i < vertex_count; ++i) {
    cell.verts[static_cast<size_t>(i)] = {vertices[3 * i + 0], vertices[3 * i + 1],
                                          vertices[3 * i + 2]};
  }
  cell.faces.resize(static_cast<size_t>(face_count));
  cell.normals.resize(static_cast<size_t>(face_count));
  for (int64_t f = 0; f < face_count; ++f) {
    const int64_t f0 = face_offsets[f];
    const int64_t f1 = face_offsets[f + 1];
    cell.faces[static_cast<size_t>(f)].assign(face_vertices + f0, face_vertices + f1);
    cell.normals[static_cast<size_t>(f)] = {face_normals[3 * f + 0], face_normals[3 * f + 1],
                                            face_normals[3 * f + 2]};
  }
  if (!clip_convex_cell_inplace(cell, plane_normal, plane_offset, plane_tol)) {
    *out_vertex_count = 0;
    *out_face_count = 0;
    *out_fv_count = 0;
    if (out_face_offsets != nullptr && out_face_capacity >= 0) out_face_offsets[0] = 0;
    return PHX_MC_OK;
  }
  int64_t fv_total = 0;
  for (const auto& f : cell.faces)
    fv_total += static_cast<int64_t>(f.size());
  *out_vertex_count = static_cast<int64_t>(cell.verts.size());
  *out_face_count = static_cast<int64_t>(cell.faces.size());
  *out_fv_count = fv_total;
  if (out_vertices == nullptr) return PHX_MC_OK;
  if (out_vertex_capacity < 0 || out_face_capacity < 0 || out_fv_capacity < 0 ||
      out_face_offsets == nullptr || out_face_vertices == nullptr || out_face_normals == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (*out_vertex_count > out_vertex_capacity || *out_face_count > out_face_capacity ||
      *out_fv_count > out_fv_capacity) {
    return PHX_MC_CAPACITY_EXCEEDED;
  }
  for (size_t i = 0; i < cell.verts.size(); ++i) {
    for (int d = 0; d < 3; ++d)
      out_vertices[3 * i + static_cast<size_t>(d)] = cell.verts[i][static_cast<size_t>(d)];
  }
  int64_t cur = 0;
  out_face_offsets[0] = 0;
  for (size_t f = 0; f < cell.faces.size(); ++f) {
    for (int32_t v : cell.faces[f])
      out_face_vertices[cur++] = v;
    out_face_offsets[f + 1] = cur;
    for (int d = 0; d < 3; ++d)
      out_face_normals[3 * f + static_cast<size_t>(d)] = cell.normals[f][static_cast<size_t>(d)];
  }
  return PHX_MC_OK;
}

int32_t fracture_clip_voronoi_cells(int64_t shell_vertex_count, const double* shell_vertices,
                                    int64_t shell_face_count, const int64_t* shell_face_offsets,
                                    const int32_t* shell_face_vertices,
                                    const double* shell_face_normals, int64_t site_count,
                                    const double* sites, double plane_tol, double min_volume,
                                    phx_mc_fracture_voronoi_output& out) {
  ConvexCell shell;
  shell.verts.resize(static_cast<size_t>(shell_vertex_count));
  double lo[3] = {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
                  std::numeric_limits<double>::infinity()};
  double hi[3] = {-std::numeric_limits<double>::infinity(),
                  -std::numeric_limits<double>::infinity(),
                  -std::numeric_limits<double>::infinity()};
  for (int64_t i = 0; i < shell_vertex_count; ++i) {
    for (int d = 0; d < 3; ++d) {
      const double c = shell_vertices[3 * i + d];
      shell.verts[static_cast<size_t>(i)][static_cast<size_t>(d)] = c;
      lo[d] = std::min(lo[d], c);
      hi[d] = std::max(hi[d], c);
    }
  }
  const double iso_scale = std::max({1.0, hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
  shell.faces.resize(static_cast<size_t>(shell_face_count));
  shell.normals.resize(static_cast<size_t>(shell_face_count));
  for (int64_t f = 0; f < shell_face_count; ++f) {
    shell.faces[static_cast<size_t>(f)].assign(shell_face_vertices + shell_face_offsets[f],
                                               shell_face_vertices + shell_face_offsets[f + 1]);
    shell.normals[static_cast<size_t>(f)] = {shell_face_normals[3 * f + 0],
                                             shell_face_normals[3 * f + 1],
                                             shell_face_normals[3 * f + 2]};
  }

  std::vector<ConvexCell> result_cells;
  result_cells.reserve(static_cast<size_t>(site_count));
  std::vector<std::pair<double, int64_t>> order(static_cast<size_t>(site_count));

  auto compute_max_radius = [](const ConvexCell& c, const double* si) noexcept -> double {
    double max_r_sq = 0.0;
    for (const auto& v : c.verts) {
      const double dx = v[0] - si[0];
      const double dy = v[1] - si[1];
      const double dz = v[2] - si[2];
      const double r_sq = (dx * dx + dy * dy) + dz * dz;
      if (r_sq > max_r_sq) max_r_sq = r_sq;
    }
    return std::sqrt(max_r_sq);
  };

  for (int64_t i = 0; i < site_count; ++i) {
    ConvexCell cell = shell;
    const double* si = sites + 3 * i;
    for (int64_t k = 0; k < site_count; ++k) {
      const double dx = sites[3 * k + 0] - si[0];
      const double dy = sites[3 * k + 1] - si[1];
      const double dz = sites[3 * k + 2] - si[2];
      order[static_cast<size_t>(k)] = {(dx * dx + dy * dy) + dz * dz, k};
    }
    std::stable_sort(order.begin(), order.end(),
                     [](const auto& a, const auto& b) { return a.first < b.first; });
    double r_max = compute_max_radius(cell, si);
    bool alive = true;
    for (const auto& [dist_sq, j] : order) {
      if (j == i) continue;
      const double dist = std::sqrt(dist_sq);
      if (dist <= 1.0e-12 * iso_scale) continue;
      // For every vertex v in cell, (v - mid).n = (v - si).n - dist/2 <= r_max - dist/2.
      // Because `order` is sorted by increasing distance, once dist > 2 * r_max no
      // remaining bisector halfspace can intersect the current clipped cell.
      if (dist > 2.0 * r_max * (1.0 + 1.0e-12)) break;
      const double dx = sites[3 * j + 0] - si[0];
      const double dy = sites[3 * j + 1] - si[1];
      const double dz = sites[3 * j + 2] - si[2];
      const double n[3] = {dx / dist, dy / dist, dz / dist};
      const double mid[3] = {0.5 * (si[0] + sites[3 * j + 0]), 0.5 * (si[1] + sites[3 * j + 1]),
                             0.5 * (si[2] + sites[3 * j + 2])};
      const double offset = (n[0] * mid[0] + n[1] * mid[1]) + n[2] * mid[2];
      double max_d = -std::numeric_limits<double>::infinity();
      for (const auto& v : cell.verts) {
        const double d = ((v[0] * n[0] + v[1] * n[1]) + v[2] * n[2]) - offset;
        if (d > max_d) max_d = d;
      }
      if (max_d <= plane_tol) continue;
      if (!clip_convex_cell_inplace(cell, n, offset, plane_tol)) {
        alive = false;
        break;
      }
      r_max = compute_max_radius(cell, si);
    }
    if (alive && cell_signed_volume(cell) > min_volume) {
      result_cells.push_back(std::move(cell));
    }
  }

  int64_t tot_v = 0, tot_f = 0, tot_fv = 0;
  for (const auto& c : result_cells) {
    tot_v += static_cast<int64_t>(c.verts.size());
    tot_f += static_cast<int64_t>(c.faces.size());
    for (const auto& f : c.faces)
      tot_fv += static_cast<int64_t>(f.size());
  }
  out.cell_count = static_cast<int64_t>(result_cells.size());
  out.vertex_count = tot_v;
  out.face_count = tot_f;
  out.fv_count = tot_fv;
  if (out.vertices == nullptr) return PHX_MC_OK;
  if (out.cell_capacity < 0 || out.vertex_capacity < 0 || out.face_capacity < 0 ||
      out.fv_capacity < 0 || out.cell_vertex_offsets == nullptr ||
      out.cell_face_offsets == nullptr || out.face_vertex_offsets == nullptr ||
      out.face_vertices == nullptr || out.face_normals == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (out.cell_count > out.cell_capacity || out.vertex_count > out.vertex_capacity ||
      out.face_count > out.face_capacity || out.fv_count > out.fv_capacity) {
    return PHX_MC_CAPACITY_EXCEEDED;
  }

  int64_t vc = 0, fc = 0, fvc = 0;
  out.cell_vertex_offsets[0] = 0;
  out.cell_face_offsets[0] = 0;
  out.face_vertex_offsets[0] = 0;
  for (size_t ci = 0; ci < result_cells.size(); ++ci) {
    const auto& c = result_cells[ci];
    for (const auto& v : c.verts) {
      out.vertices[3 * vc + 0] = v[0];
      out.vertices[3 * vc + 1] = v[1];
      out.vertices[3 * vc + 2] = v[2];
      ++vc;
    }
    for (size_t fi = 0; fi < c.faces.size(); ++fi) {
      for (int32_t vid : c.faces[fi])
        out.face_vertices[fvc++] = vid;
      out.face_normals[3 * fc + 0] = c.normals[fi][0];
      out.face_normals[3 * fc + 1] = c.normals[fi][1];
      out.face_normals[3 * fc + 2] = c.normals[fi][2];
      out.face_vertex_offsets[++fc] = fvc;
    }
    out.cell_vertex_offsets[ci + 1] = vc;
    out.cell_face_offsets[ci + 1] = fc;
  }
  return PHX_MC_OK;
}

int32_t fracture_coplanar_interfaces(int64_t cell_count, const int64_t* cell_vertex_offsets,
                                     const double* vertices, const int64_t* cell_face_offsets,
                                     const int64_t* face_vertex_offsets,
                                     const int32_t* face_vertices, const double* face_normals,
                                     const double* centroids, double normal_tol, double plane_tol,
                                     double area_tol, int64_t out_bond_capacity,
                                     int64_t* out_bond_count, int32_t* out_left, int32_t* out_right,
                                     double* out_areas, double* out_normals,
                                     double* out_centroids) {
  if (cell_count < 2) {
    *out_bond_count = 0;
    return PHX_MC_OK;
  }
  std::vector<std::array<double, 6>> aabbs(static_cast<size_t>(cell_count));
  double max_span = 1.0;
  for (int64_t c = 0; c < cell_count; ++c) {
    double lo[3] = {std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity()};
    double hi[3] = {-std::numeric_limits<double>::infinity(),
                    -std::numeric_limits<double>::infinity(),
                    -std::numeric_limits<double>::infinity()};
    for (int64_t v = cell_vertex_offsets[c]; v < cell_vertex_offsets[c + 1]; ++v) {
      for (int d = 0; d < 3; ++d) {
        lo[d] = std::min(lo[d], vertices[3 * v + d]);
        hi[d] = std::max(hi[d], vertices[3 * v + d]);
      }
    }
    aabbs[static_cast<size_t>(c)] = {lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]};
    for (int d = 0; d < 3; ++d)
      max_span = std::max(max_span, hi[d] - lo[d]);
  }
  const double pad = plane_tol * max_span;
  const double min_area = area_tol * max_span * max_span;

  struct BondRec {
    int32_t left;
    int32_t right;
    double area;
    double normal[3];
    double centroid[3];
  };
  std::vector<BondRec> bonds;

  auto orthonormal_basis = [](const double n_in[3], double e1[3], double e2[3]) {
    const double l = std::sqrt((n_in[0] * n_in[0] + n_in[1] * n_in[1]) + n_in[2] * n_in[2]);
    const double n[3] = {n_in[0] / l, n_in[1] / l, n_in[2] / l};
    const double anchor[3] = {std::fabs(n[0]) < 0.9 ? 1.0 : 0.0, std::fabs(n[0]) < 0.9 ? 0.0 : 1.0,
                              0.0};
    const double dn = (anchor[0] * n[0] + anchor[1] * n[1]) + anchor[2] * n[2];
    e1[0] = anchor[0] - dn * n[0];
    e1[1] = anchor[1] - dn * n[1];
    e1[2] = anchor[2] - dn * n[2];
    const double l1 = std::sqrt((e1[0] * e1[0] + e1[1] * e1[1]) + e1[2] * e1[2]);
    e1[0] /= l1;
    e1[1] /= l1;
    e1[2] /= l1;
    e2[0] = n[1] * e1[2] - n[2] * e1[1];
    e2[1] = n[2] * e1[0] - n[0] * e1[2];
    e2[2] = n[0] * e1[1] - n[1] * e1[0];
  };

  const int64_t total_faces = cell_face_offsets[cell_count];
  std::vector<std::array<double, 6>> face_aabbs(static_cast<size_t>(total_faces));
  for (int64_t c = 0; c < cell_count; ++c) {
    const int64_t vc0 = cell_vertex_offsets[c];
    for (int64_t f = cell_face_offsets[c]; f < cell_face_offsets[c + 1]; ++f) {
      double flo[3] = {std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::infinity()};
      double fhi[3] = {-std::numeric_limits<double>::infinity(),
                       -std::numeric_limits<double>::infinity(),
                       -std::numeric_limits<double>::infinity()};
      for (int64_t k = face_vertex_offsets[f]; k < face_vertex_offsets[f + 1]; ++k) {
        const double* pt = vertices + 3 * (vc0 + face_vertices[k]);
        for (int d = 0; d < 3; ++d) {
          flo[d] = std::min(flo[d], pt[d]);
          fhi[d] = std::max(fhi[d], pt[d]);
        }
      }
      face_aabbs[static_cast<size_t>(f)] = {flo[0], flo[1], flo[2], fhi[0], fhi[1], fhi[2]};
    }
  }

  auto boxes_overlap = [pad](const std::array<double, 6>& a,
                             const std::array<double, 6>& b) noexcept -> bool {
    return !(a[3] + pad < b[0] || b[3] + pad < a[0] || a[4] + pad < b[1] || b[4] + pad < a[1] ||
             a[5] + pad < b[2] || b[5] + pad < a[2]);
  };

  // Sweep-and-prune cell order along x; bonds are sorted canonically by (left, right) below.
  std::vector<int64_t> cell_order(static_cast<size_t>(cell_count));
  std::iota(cell_order.begin(), cell_order.end(), int64_t{0});
  std::stable_sort(cell_order.begin(), cell_order.end(), [&](int64_t a, int64_t b) {
    return aabbs[static_cast<size_t>(a)][0] < aabbs[static_cast<size_t>(b)][0];
  });

  for (int64_t oi = 0; oi < cell_count; ++oi) {
    const int64_t ci = cell_order[static_cast<size_t>(oi)];
    const auto& b_ci = aabbs[static_cast<size_t>(ci)];
    for (int64_t oj = oi + 1; oj < cell_count; ++oj) {
      const int64_t cj = cell_order[static_cast<size_t>(oj)];
      const auto& b_cj = aabbs[static_cast<size_t>(cj)];
      if (b_cj[0] > b_ci[3] + pad) break;
      if (!boxes_overlap(b_ci, b_cj)) continue;
      const int64_t i = std::min(ci, cj);
      const int64_t j = std::max(ci, cj);
      const auto& bj = aabbs[static_cast<size_t>(j)];
      const int64_t vi0 = cell_vertex_offsets[i];
      const int64_t vj0 = cell_vertex_offsets[j];
      double pair_area = 0.0;
      double pair_ctr[3] = {0.0, 0.0, 0.0};
      double pair_nrm[3] = {0.0, 0.0, 0.0};

      for (int64_t fi = cell_face_offsets[i]; fi < cell_face_offsets[i + 1]; ++fi) {
        const auto& fbi = face_aabbs[static_cast<size_t>(fi)];
        if (!boxes_overlap(fbi, bj)) continue;
        const double* ni = face_normals + 3 * fi;
        const int64_t fi0 = face_vertex_offsets[fi];
        const int64_t fi1 = face_vertex_offsets[fi + 1];
        const double* p0i = vertices + 3 * (vi0 + face_vertices[fi0]);
        const double di = (ni[0] * p0i[0] + ni[1] * p0i[1]) + ni[2] * p0i[2];

        for (int64_t fj = cell_face_offsets[j]; fj < cell_face_offsets[j + 1]; ++fj) {
          const auto& fbj = face_aabbs[static_cast<size_t>(fj)];
          if (!boxes_overlap(fbi, fbj)) continue;
          const double* nj = face_normals + 3 * fj;
          const double ndot = (ni[0] * nj[0] + ni[1] * nj[1]) + ni[2] * nj[2];
          if (ndot > -1.0 + normal_tol) continue;
          const int64_t fj0 = face_vertex_offsets[fj];
          const int64_t fj1 = face_vertex_offsets[fj + 1];
          const double* p0j = vertices + 3 * (vj0 + face_vertices[fj0]);
          const double dj = (ni[0] * p0j[0] + ni[1] * p0j[1]) + ni[2] * p0j[2];
          if (std::fabs(dj - di) > pad) continue;

          double e1[3], e2[3];
          orthonormal_basis(ni, e1, e2);
          RatPoly2 poly_i, poly_j;
          poly_i.reserve(static_cast<size_t>(fi1 - fi0));
          for (int64_t k = fi0; k < fi1; ++k) {
            const double* pt = vertices + 3 * (vi0 + face_vertices[k]);
            const double dx = pt[0] - p0i[0], dy = pt[1] - p0i[1], dz = pt[2] - p0i[2];
            poly_i.push_back({BigRat::from_double((dx * e1[0] + dy * e1[1]) + dz * e1[2]),
                              BigRat::from_double((dx * e2[0] + dy * e2[1]) + dz * e2[2])});
          }
          poly_j.reserve(static_cast<size_t>(fj1 - fj0));
          for (int64_t k = fj1; k-- > fj0;) {
            const double* pt = vertices + 3 * (vj0 + face_vertices[k]);
            const double dx = pt[0] - p0i[0], dy = pt[1] - p0i[1], dz = pt[2] - p0i[2];
            poly_j.push_back({BigRat::from_double((dx * e1[0] + dy * e1[1]) + dz * e1[2]),
                              BigRat::from_double((dx * e2[0] + dy * e2[1]) + dz * e2[2])});
          }
          const RatPoly2 overlap = exact_convex_clip_2d(poly_i, poly_j);
          if (overlap.size() < 3) continue;
          BigRat area2(0);
          BigRat cx_num(0);
          BigRat cy_num(0);
          for (size_t k = 0; k < overlap.size(); ++k) {
            const auto& a = overlap[k];
            const auto& b = overlap[(k + 1) % overlap.size()];
            const BigRat cr = a[0] * b[1] - b[0] * a[1];
            area2 = area2 + cr;
            cx_num = cx_num + (a[0] + b[0]) * cr;
            cy_num = cy_num + (a[1] + b[1]) * cr;
          }
          const double area = 0.5 * area2.to_double();
          if (area <= min_area) continue;
          const BigRat denom = BigRat(3) * area2;
          const double uc = (cx_num / denom).to_double();
          const double vc = (cy_num / denom).to_double();
          pair_area += area;
          for (int d = 0; d < 3; ++d) {
            pair_ctr[d] += area * (p0i[d] + uc * e1[d] + vc * e2[d]);
            pair_nrm[d] += area * ni[d];
          }
        }
      }
      if (pair_area <= min_area) continue;
      const double nlen = std::sqrt((pair_nrm[0] * pair_nrm[0] + pair_nrm[1] * pair_nrm[1]) +
                                    pair_nrm[2] * pair_nrm[2]);
      if (!(nlen > 0.0)) continue;
      double un[3] = {pair_nrm[0] / nlen, pair_nrm[1] / nlen, pair_nrm[2] / nlen};
      const double cdx = centroids[3 * j + 0] - centroids[3 * i + 0];
      const double cdy = centroids[3 * j + 1] - centroids[3 * i + 1];
      const double cdz = centroids[3 * j + 2] - centroids[3 * i + 2];
      if ((un[0] * cdx + un[1] * cdy) + un[2] * cdz < 0.0) {
        un[0] = -un[0];
        un[1] = -un[1];
        un[2] = -un[2];
      }
      bonds.push_back(
          {static_cast<int32_t>(i),
           static_cast<int32_t>(j),
           pair_area,
           {un[0], un[1], un[2]},
           {pair_ctr[0] / pair_area, pair_ctr[1] / pair_area, pair_ctr[2] / pair_area}});
    }
  }

  std::sort(bonds.begin(), bonds.end(), [](const BondRec& a, const BondRec& b) {
    return a.left != b.left ? a.left < b.left : a.right < b.right;
  });

  *out_bond_count = static_cast<int64_t>(bonds.size());
  if (out_left == nullptr) return PHX_MC_OK;
  if (out_bond_capacity < 0 || out_right == nullptr || out_areas == nullptr ||
      out_normals == nullptr || out_centroids == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (*out_bond_count > out_bond_capacity) return PHX_MC_CAPACITY_EXCEEDED;
  for (size_t k = 0; k < bonds.size(); ++k) {
    out_left[k] = bonds[k].left;
    out_right[k] = bonds[k].right;
    out_areas[k] = bonds[k].area;
    for (int d = 0; d < 3; ++d) {
      out_normals[3 * k + static_cast<size_t>(d)] = bonds[k].normal[d];
      out_centroids[3 * k + static_cast<size_t>(d)] = bonds[k].centroid[d];
    }
  }
  return PHX_MC_OK;
}

}  // namespace phx::mc::cut_clip
