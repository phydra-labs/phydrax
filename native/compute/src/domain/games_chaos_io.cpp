//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Sub-Slice 6.5: Finite-state common-information game DP, exact multinomial
// finite-population master equation solver, tiled RQA & Grassberger-Procaccia
// correlation dimension, streaming Wannier90 HR/MMN, CIF 1.1, ExtendedXYZ
// parsers, and ragged HEP event packing.
#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <locale.h>
#include <numeric>
#include <string>
#include <utility>
#include <vector>
#if defined(__APPLE__)
#include <xlocale.h>
#endif

#include "base/capi_guard.hpp"
#include "base/flat_hash.hpp"
#include "phx_domain_cpu.h"

namespace {

using phx::compute::addressable;
using phx::compute::checked_mul_size;
using phx::compute::flat_hash_combine;
using phx::compute::flat_hash_mix64;
using phx::compute::FlatHashMap;
using phx::compute::guarded;

bool addressable_factors(std::initializer_list<int64_t> factors, std::size_t item_bytes) noexcept {
  if (item_bytes == 0) return false;
  const std::size_t limit =
      static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / item_bytes;
  std::size_t prod = 1;
  for (int64_t f : factors) {
    if (f < 0) return false;
    if (f == 0) return true;
    if (!checked_mul_size(prod, static_cast<std::size_t>(f), prod)) return false;
    if (prod > limit) return false;
  }
  return true;
}

bool checked_binomial(int64_t n, int64_t k, std::size_t& out) noexcept {
  if (n < 0 || k < 0 || k > n) return false;
  if (k > n - k) k = n - k;
  std::size_t res = 1;
  for (int64_t i = 1; i <= k; ++i) {
    std::size_t num = static_cast<std::size_t>(n - k + i);
    std::size_t den = static_cast<std::size_t>(i);
    const std::size_t g = std::gcd(num, den);
    num /= g;
    den /= g;
    res /= den;
    if (!checked_mul_size(res, num, res)) return false;
  }
  out = res;
  return true;
}

// ============================================================================
// Weak compositions and single-agent simplex transfer tables (Master Equation)
// ============================================================================

struct CompKey {
  const int32_t* data = nullptr;
  std::size_t len = 0;
  std::size_t hash = 0;

  static std::size_t compute_hash(const int32_t* ptr, std::size_t n) noexcept {
    std::size_t h = flat_hash_mix64(static_cast<uint64_t>(n));
    for (std::size_t i = 0; i < n; ++i) {
      h = flat_hash_combine(h,
                            flat_hash_mix64(static_cast<uint64_t>(static_cast<uint32_t>(ptr[i]))));
    }
    return h;
  }

  bool operator==(const CompKey& other) const noexcept {
    return len == other.len && hash == other.hash &&
           (len == 0 || std::memcmp(data, other.data, len * sizeof(int32_t)) == 0);
  }
};

struct CompKeyHash {
  std::size_t operator()(const CompKey& k) const noexcept { return k.hash; }
};

void gen_compositions_rec(int32_t total, int32_t parts, std::vector<int32_t>& cur,
                          std::vector<int32_t>& flat_out) {
  if (parts == 1) {
    cur.push_back(total);
    flat_out.insert(flat_out.end(), cur.begin(), cur.end());
    cur.pop_back();
    return;
  }
  for (int32_t first = 0; first <= total; ++first) {
    cur.push_back(first);
    gen_compositions_rec(total - first, parts - 1, cur, flat_out);
    cur.pop_back();
  }
}

// ============================================================================
// Strict ASCII token & numeric parsing helpers (Wannier90 / ExtendedXYZ)
// ============================================================================

inline bool is_ascii_space(uint8_t c) noexcept {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

inline bool is_line_space(uint8_t c) noexcept {
  return c == ' ' || c == '\t' || c == '\v' || c == '\f';
}

struct LineSpan {
  int64_t start;
  int64_t end;
};

// Matches Python `str.splitlines()` on UTF-8/ASCII bytes (\r\n, \n, \r).
std::vector<LineSpan> split_lines_py(const uint8_t* data, int64_t len) {
  std::vector<LineSpan> lines;
  int64_t pos = 0;
  while (pos < len) {
    const int64_t start = pos;
    while (pos < len && data[pos] != '\n' && data[pos] != '\r')
      ++pos;
    lines.push_back({start, pos});
    if (pos < len) {
      if (data[pos] == '\r' && pos + 1 < len && data[pos + 1] == '\n') {
        pos += 2;
      } else {
        ++pos;
      }
    }
  }
  return lines;
}

struct TokenSpan {
  int64_t start;
  int64_t end;
};

void split_tokens_line(const uint8_t* data, int64_t start, int64_t end,
                       std::vector<TokenSpan>& out) {
  out.clear();
  int64_t pos = start;
  while (pos < end) {
    while (pos < end && is_ascii_space(data[pos]))
      ++pos;
    if (pos >= end) break;
    const int64_t ts = pos;
    while (pos < end && !is_ascii_space(data[pos]))
      ++pos;
    out.push_back({ts, pos});
  }
}

bool parse_strict_i32(const uint8_t* data, int64_t start, int64_t end, int32_t& out) noexcept {
  if (start >= end) return false;
  int64_t pos = start;
  bool neg = false;
  if (data[pos] == '+' || data[pos] == '-') {
    neg = (data[pos] == '-');
    ++pos;
  }
  if (pos >= end) return false;
  int64_t acc = 0;
  for (; pos < end; ++pos) {
    const uint8_t ch = data[pos];
    if (ch < '0' || ch > '9') return false;
    acc = acc * 10 + (ch - '0');
    if (acc > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1) return false;
  }
  const int64_t val = neg ? -acc : acc;
  if (val < std::numeric_limits<int32_t>::min() || val > std::numeric_limits<int32_t>::max()) {
    return false;
  }
  out = static_cast<int32_t>(val);
  return true;
}

// Distinguishes underflow (-1) from overflow (+1) when std::from_chars reports
// std::errc::result_out_of_range on a fully consumed decimal string.
int classify_decimal_out_of_range(const char* first, const char* last) noexcept {
  const char* p = first;
  if (p < last && (*p == '-' || *p == '+')) ++p;
  bool seen_dot = false;
  bool found_nz = false;
  int64_t int_after_nz = 0;
  int64_t frac_zeros_before_nz = 0;
  while (p < last && *p != 'e' && *p != 'E') {
    if (*p == '.') {
      seen_dot = true;
    } else if (*p >= '0' && *p <= '9') {
      if (!found_nz) {
        if (*p != '0') {
          found_nz = true;
          if (!seen_dot) int_after_nz = 1;
        } else if (seen_dot && frac_zeros_before_nz < 1000000000LL) {
          ++frac_zeros_before_nz;
        }
      } else if (!seen_dot && int_after_nz < 1000000000LL) {
        ++int_after_nz;
      }
    }
    ++p;
  }
  if (!found_nz) return -1;
  const int64_t lead_exp10 =
      seen_dot && int_after_nz == 0 ? -(frac_zeros_before_nz + 1) : (int_after_nz - 1);
  int64_t exp_val = 0;
  if (p < last && (*p == 'e' || *p == 'E')) {
    ++p;
    bool exp_neg = false;
    if (p < last && (*p == '+' || *p == '-')) {
      exp_neg = (*p == '-');
      ++p;
    }
    int64_t mag = 0;
    while (p < last && *p >= '0' && *p <= '9') {
      if (mag < 1000000000LL) mag = mag * 10 + (*p - '0');
      ++p;
    }
    exp_val = exp_neg ? -mag : mag;
  }
  return (lead_exp10 + exp_val < 0) ? -1 : 1;
}

bool parse_c_locale_f64_span(const char* first, const char* last, double& out,
                             bool allow_nonfinite) {
  if (first >= last) return false;
  const bool neg = (*first == '-');
#if !defined(__APPLE__) && !defined(_WIN32) && defined(__cpp_lib_to_chars) && \
    __cpp_lib_to_chars >= 201611L
  double v = 0.0;
  const auto res = std::from_chars(first, last, v, std::chars_format::general);
  if (res.ptr != last) return false;
  if (res.ec == std::errc::result_out_of_range) {
    if (classify_decimal_out_of_range(first, last) < 0) {
      out = neg ? -0.0 : 0.0;
      return true;
    }
    if (!allow_nonfinite) return false;
    out = neg ? -std::numeric_limits<double>::infinity() : std::numeric_limits<double>::infinity();
    return true;
  }
  if (res.ec != std::errc{}) return false;
  if (!allow_nonfinite && !std::isfinite(v)) return false;
  out = v;
  return true;
#else
  const std::size_t n = static_cast<std::size_t>(last - first);
  auto parse_z = [&](const char* zbuf) -> bool {
    errno = 0;
    char* endptr = nullptr;
#if defined(_WIN32)
    static _locale_t c_loc = _create_locale(LC_NUMERIC, "C");
    const double v =
        (c_loc != nullptr) ? _strtod_l(zbuf, &endptr, c_loc) : std::strtod(zbuf, &endptr);
#else
    static locale_t c_loc = newlocale(LC_NUMERIC_MASK, "C", static_cast<locale_t>(nullptr));
    const double v =
        (c_loc != nullptr) ? strtod_l(zbuf, &endptr, c_loc) : std::strtod(zbuf, &endptr);
#endif
    if (endptr != zbuf + n) return false;
    if (errno == ERANGE) {
      if (std::fabs(v) == 0.0 || classify_decimal_out_of_range(first, last) < 0) {
        out = neg ? -0.0 : 0.0;
        return true;
      }
      if (!allow_nonfinite) return false;
      out =
          neg ? -std::numeric_limits<double>::infinity() : std::numeric_limits<double>::infinity();
      return true;
    }
    if (!allow_nonfinite && !std::isfinite(v)) return false;
    out = v;
    return true;
  };
  if (n <= 127) {
    char zbuf[128];
    std::memcpy(zbuf, first, n);
    zbuf[n] = '\0';
    return parse_z(zbuf);
  }
  std::string dyn(first, n);
  return parse_z(dyn.c_str());
#endif
}

// Locale-independent strict Fortran float parser:
// Matches regex: [+-]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))(?:[EeDd][+-]?\d+)?
// Uses locale-independent C parsing with dynamic std::string fallback for
// len > 127 and explicit rejection of C99 hex prefixes.
bool parse_strict_fortran_f64(const uint8_t* data, int64_t start, int64_t end, double& out) {
  if (start >= end) return false;
  const int64_t len = end - start;
  int64_t pos = start;
  if (data[pos] == '+' || data[pos] == '-') ++pos;
  if (pos >= end) return false;

  // Reject C99 hex prefixes explicitly.
  if (pos + 1 < end && data[pos] == '0' && (data[pos + 1] == 'x' || data[pos + 1] == 'X')) {
    return false;
  }

  bool has_int = false;
  while (pos < end && data[pos] >= '0' && data[pos] <= '9') {
    has_int = true;
    ++pos;
  }
  bool has_frac = false;
  if (pos < end && data[pos] == '.') {
    ++pos;
    while (pos < end && data[pos] >= '0' && data[pos] <= '9') {
      has_frac = true;
      ++pos;
    }
  }
  if (!has_int && !has_frac) return false;

  if (pos < end) {
    const uint8_t e = data[pos];
    if (e != 'e' && e != 'E' && e != 'd' && e != 'D') return false;
    ++pos;
    if (pos < end && (data[pos] == '+' || data[pos] == '-')) ++pos;
    bool has_exp = false;
    while (pos < end && data[pos] >= '0' && data[pos] <= '9') {
      has_exp = true;
      ++pos;
    }
    if (!has_exp || pos != end) return false;
  }

  auto parse_normalized = [&](const char* ptr, std::size_t n) -> bool {
    const char* first = ptr;
    const char* last = ptr + n;
    if (first < last && *first == '+') ++first;
    return parse_c_locale_f64_span(first, last, out, /*allow_nonfinite=*/false);
  };

  if (len <= 127) {
    char buf[128];
    for (int64_t k = 0; k < len; ++k) {
      char c = static_cast<char>(data[start + k]);
      if (c == 'D' || c == 'd') c = 'e';
      buf[k] = c;
    }
    return parse_normalized(buf, static_cast<std::size_t>(len));
  }
  std::string dyn(static_cast<std::size_t>(len), '\0');
  for (int64_t k = 0; k < len; ++k) {
    char c = static_cast<char>(data[start + k]);
    if (c == 'D' || c == 'd') c = 'e';
    dyn[static_cast<std::size_t>(k)] = c;
  }
  return parse_normalized(dyn.data(), dyn.size());
}

// Locale-independent ExtendedXYZ ASCII float parser matching Python float()
// (accepts finite decimal/scientific floats and inf/nan, rejects C99 hex 0x/0X).
bool parse_strict_extxyz_f64(const uint8_t* data, int64_t start, int64_t end, double& out) {
  if (start >= end) return false;
  const char* first = reinterpret_cast<const char*>(data + start);
  const char* last = reinterpret_cast<const char*>(data + end);
  if (*first == '+') {
    ++first;
    if (first >= last || *first == '+' || *first == '-') return false;
  }
  const bool neg = (*first == '-');
  const char* body = neg ? (first + 1) : first;
  if (body >= last) return false;
  if (body + 1 < last && body[0] == '0' && (body[1] == 'x' || body[1] == 'X')) return false;
  for (const char* p = body; p < last; ++p) {
    if (*p == '(' || *p == ')') return false;  // reject C nan(payload) syntax
  }
  return parse_c_locale_f64_span(first, last, out, /*allow_nonfinite=*/true);
}

inline double chaos_pair_dist(const double* a, const double* b, std::size_t dim,
                              int32_t metric) noexcept {
  if (metric == 0) {
    double s = 0.0;
    for (std::size_t d = 0; d < dim; ++d) {
      const double diff = a[d] - b[d];
      s += diff * diff;
    }
    return std::sqrt(s);
  }
  double mx = 0.0;
  for (std::size_t d = 0; d < dim; ++d) {
    const double ad = std::abs(a[d] - b[d]);
    if (std::isnan(ad)) return ad;
    if (ad > mx) mx = ad;
  }
  return mx;
}

}  // namespace

extern "C" {

// ============================================================================
// 1. Finite-state common-information game backward Q-values & stage Nash/Bayes
// ============================================================================

PHX_COMPUTE_API int32_t phx_compute_common_info_stage_eval(
    int32_t num_players, int32_t num_common_states, int32_t num_joint_types,
    int32_t num_joint_actions, int32_t candidate_count, const int32_t* type_counts,
    const int32_t* action_counts, const int32_t* joint_types, const double* belief,
    const double* next_beliefs, const double* stage_cost_slice, const double* next_values,
    const double* type_trans_slice, const double* obs_trans_slice,
    const int32_t* flat_prescriptions, const int32_t* prescription_offsets,
    const int32_t* profile_actions, double incentive_tol, double bayes_tol, double* out_q_values,
    double* out_expected_costs, double* out_cond_costs_flat, double* out_inc_gains_flat,
    double* out_priv_probs_flat, double* out_bayes_consistency, uint8_t* out_nash,
    uint8_t* out_bayes_consistent, uint8_t* out_q_finite) {
  return guarded([&]() -> int32_t {
    if (num_players <= 0 || num_common_states <= 0 || num_joint_types <= 0 ||
        num_joint_actions <= 0 || candidate_count <= 0 || !std::isfinite(incentive_tol) ||
        incentive_tol < 0.0 || !std::isfinite(bayes_tol) || bayes_tol < 0.0 ||
        type_counts == nullptr || action_counts == nullptr || joint_types == nullptr ||
        belief == nullptr || next_beliefs == nullptr || stage_cost_slice == nullptr ||
        next_values == nullptr || type_trans_slice == nullptr || obs_trans_slice == nullptr ||
        flat_prescriptions == nullptr || prescription_offsets == nullptr ||
        profile_actions == nullptr || out_q_values == nullptr || out_expected_costs == nullptr ||
        out_cond_costs_flat == nullptr || out_inc_gains_flat == nullptr ||
        out_priv_probs_flat == nullptr || out_bayes_consistency == nullptr || out_nash == nullptr ||
        out_bayes_consistent == nullptr || out_q_finite == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }

    const std::size_t P = static_cast<std::size_t>(num_players);
    const std::size_t C = static_cast<std::size_t>(num_common_states);
    const std::size_t T = static_cast<std::size_t>(num_joint_types);
    const std::size_t A = static_cast<std::size_t>(num_joint_actions);
    const std::size_t K = static_cast<std::size_t>(candidate_count);

    // Pre-validate positive type/action counts, action product, and all index arrays.
    std::size_t action_prod = 1;
    for (std::size_t p = 0; p < P; ++p) {
      if (type_counts[p] <= 0 || action_counts[p] <= 0) {
        return PHX_COMPUTE_INVALID_ARGUMENT;
      }
      if (!checked_mul_size(action_prod, static_cast<std::size_t>(action_counts[p]), action_prod)) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
    }
    if (action_prod != A) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (prescription_offsets[0] < 0) return PHX_COMPUTE_INVALID_ARGUMENT;
    for (std::size_t p = 0; p < P; ++p) {
      const std::size_t tc = static_cast<std::size_t>(type_counts[p]);
      std::size_t needed = 0;
      if (!checked_mul_size(K, tc, needed)) return PHX_COMPUTE_INDEX_RANGE_ERROR;
      if (prescription_offsets[p + 1] < prescription_offsets[p] ||
          static_cast<std::size_t>(prescription_offsets[p + 1] - prescription_offsets[p]) <
              needed) {
        return PHX_COMPUTE_INVALID_ARGUMENT;
      }
    }
    for (std::size_t t = 0; t < T; ++t) {
      for (std::size_t p = 0; p < P; ++p) {
        const int32_t jt = joint_types[t * P + p];
        if (jt < 0 || jt >= type_counts[p]) return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
    }
    for (std::size_t k = 0; k < K; ++k) {
      for (std::size_t t = 0; t < T; ++t) {
        const int32_t act = profile_actions[k * T + t];
        if (act < 0 || act >= num_joint_actions) return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
    }
    for (std::size_t p = 0; p < P; ++p) {
      const std::size_t tc = static_cast<std::size_t>(type_counts[p]);
      const int32_t ac = action_counts[p];
      const int32_t* p_base =
          flat_prescriptions + static_cast<std::size_t>(prescription_offsets[p]);
      for (std::size_t idx = 0; idx < K * tc; ++idx) {
        if (p_base[idx] < 0 || p_base[idx] >= ac) return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
    }

    // Step 1: Compute backward Q-values (T, A, P).
    bool q_finite = true;
    for (std::size_t t = 0; t < T; ++t) {
      for (std::size_t a = 0; a < A; ++a) {
        double* q_ptr = out_q_values + (t * A + a) * P;
        const double* sc_ptr = stage_cost_slice + (t * A + a) * P;
        for (std::size_t p = 0; p < P; ++p)
          q_ptr[p] = sc_ptr[p];

        for (std::size_t t2 = 0; t2 < T; ++t2) {
          const double tp = type_trans_slice[(t * A + a) * T + t2];
          if (tp == 0.0) continue;
          const double* obs_row = obs_trans_slice + ((t * A + a) * T + t2) * C;
          for (std::size_t c2 = 0; c2 < C; ++c2) {
            const double prob = tp * obs_row[c2];
            const double* nv = next_values + (c2 * T + t2) * P;
            for (std::size_t p = 0; p < P; ++p) {
              q_ptr[p] += prob * nv[p];
            }
          }
        }
        for (std::size_t p = 0; p < P; ++p) {
          if (!std::isfinite(q_ptr[p])) q_finite = false;
        }
      }
    }
    *out_q_finite = q_finite ? uint8_t{1} : uint8_t{0};
    if (!q_finite) return PHX_COMPUTE_OK;

    // Step 2: Action strides and private type marginals.
    std::vector<std::size_t> act_stride(P, 1);
    for (std::size_t p = P - 1; p > 0; --p) {
      act_stride[p - 1] = act_stride[p] * static_cast<std::size_t>(action_counts[p]);
    }
    std::vector<std::size_t> cond_offsets(P + 1, 0);
    std::vector<std::size_t> gain_offsets(P + 1, 0);
    std::vector<std::size_t> priv_offsets(P + 1, 0);
    for (std::size_t p = 0; p < P; ++p) {
      const std::size_t tc = static_cast<std::size_t>(type_counts[p]);
      const std::size_t ac = static_cast<std::size_t>(action_counts[p]);
      priv_offsets[p + 1] = priv_offsets[p] + tc;
      cond_offsets[p + 1] = cond_offsets[p] + K * tc;
      gain_offsets[p + 1] = gain_offsets[p] + K * tc * ac;
    }
    std::fill(out_priv_probs_flat, out_priv_probs_flat + priv_offsets[P], 0.0);
    std::fill(out_cond_costs_flat, out_cond_costs_flat + cond_offsets[P], 0.0);
    std::fill(out_inc_gains_flat, out_inc_gains_flat + gain_offsets[P], 0.0);

    for (std::size_t p = 0; p < P; ++p) {
      double* pp = out_priv_probs_flat + priv_offsets[p];
      for (std::size_t t = 0; t < T; ++t) {
        pp[joint_types[t * P + p]] += belief[t];
      }
    }

    // Step 3: Evaluate all candidate profiles for Bayesian Nash & Bayes consistency.
    std::vector<double> mass(T * C);
    std::vector<double> dev_costs;

    for (std::size_t k = 0; k < K; ++k) {
      const int32_t* act_row = profile_actions + k * T;
      double* exp_row = out_expected_costs + k * P;
      std::fill(exp_row, exp_row + P, 0.0);
      for (std::size_t t = 0; t < T; ++t) {
        const double bt = belief[t];
        const double* q_ta = out_q_values + (t * A + static_cast<std::size_t>(act_row[t])) * P;
        for (std::size_t p = 0; p < P; ++p) {
          exp_row[p] += bt * q_ta[p];
        }
      }

      uint8_t is_nash = 1;
      for (std::size_t p = 0; p < P; ++p) {
        const std::size_t tc = static_cast<std::size_t>(type_counts[p]);
        const std::size_t ac = static_cast<std::size_t>(action_counts[p]);
        const std::size_t stride = act_stride[p];
        const double* pp = out_priv_probs_flat + priv_offsets[p];
        const int32_t* presc_p =
            flat_prescriptions + static_cast<std::size_t>(prescription_offsets[p]) + k * tc;
        double* cond_p = out_cond_costs_flat + cond_offsets[p] + k * tc;
        double* gain_p = out_inc_gains_flat + gain_offsets[p] + k * tc * ac;
        dev_costs.resize(ac);

        for (std::size_t pt = 0; pt < tc; ++pt) {
          const double prob = pp[pt];
          if (prob == 0.0) continue;
          double chosen = 0.0;
          std::fill(dev_costs.begin(), dev_costs.end(), 0.0);
          const std::size_t chosen_act_p = static_cast<std::size_t>(presc_p[pt]);
          for (std::size_t t = 0; t < T; ++t) {
            if (static_cast<std::size_t>(joint_types[t * P + p]) != pt) continue;
            const double cw = belief[t] / prob;
            const std::size_t base_act = static_cast<std::size_t>(act_row[t]);
            chosen += cw * out_q_values[(t * A + base_act) * P + p];
            const std::size_t cur_act_p = (base_act / stride) % ac;
            if (cur_act_p != chosen_act_p) return PHX_COMPUTE_INVALID_INPUT;
            const std::size_t zero_act = base_act - chosen_act_p * stride;
            for (std::size_t d = 0; d < ac; ++d) {
              const std::size_t dev_act = zero_act + d * stride;
              dev_costs[d] += cw * out_q_values[(t * A + dev_act) * P + p];
            }
          }
          cond_p[pt] = chosen;
          double max_gain = -std::numeric_limits<double>::infinity();
          bool gain_nan = false;
          for (std::size_t d = 0; d < ac; ++d) {
            const double g = chosen - dev_costs[d];
            gain_p[pt * ac + d] = g;
            if (std::isnan(g)) {
              gain_nan = true;
            } else if (g > max_gain) {
              max_gain = g;
            }
          }
          if (gain_nan || !(max_gain <= incentive_tol)) is_nash = 0;
        }
      }
      out_nash[k] = is_nash;

      // Exact Bayes consistency check.
      std::fill(mass.begin(), mass.end(), 0.0);
      for (std::size_t t = 0; t < T; ++t) {
        const double bt = belief[t];
        const std::size_t a = static_cast<std::size_t>(act_row[t]);
        for (std::size_t t2 = 0; t2 < T; ++t2) {
          const double w = bt * type_trans_slice[(t * A + a) * T + t2];
          if (w == 0.0) continue;
          const double* obs = obs_trans_slice + ((t * A + a) * T + t2) * C;
          for (std::size_t c2 = 0; c2 < C; ++c2) {
            mass[t2 * C + c2] += w * obs[c2];
          }
        }
      }
      uint8_t bc = 1;
      for (std::size_t c2 = 0; c2 < C; ++c2) {
        double norm = 0.0;
        for (std::size_t t2 = 0; t2 < T; ++t2)
          norm += mass[t2 * C + c2];
        double res = 0.0;
        if (norm > 0.0) {
          bool diff_nan = false;
          for (std::size_t t2 = 0; t2 < T; ++t2) {
            const double post = mass[t2 * C + c2] / norm;
            const double diff = std::abs(post - next_beliefs[c2 * T + t2]);
            if (std::isnan(diff)) {
              diff_nan = true;
            } else if (diff > res) {
              res = diff;
            }
          }
          if (diff_nan) res = std::numeric_limits<double>::quiet_NaN();
          if (!(res <= bayes_tol)) bc = 0;
        } else if (!std::isfinite(norm)) {
          res = std::numeric_limits<double>::quiet_NaN();
          bc = 0;
        }
        out_bayes_consistency[k * C + c2] = res;
      }
      out_bayes_consistent[k] = bc;
    }

    return PHX_COMPUTE_OK;
  });
}

// ============================================================================
// 2. Finite-state, finite-population exact multinomial master equation solver
// ============================================================================

PHX_COMPUTE_API int32_t phx_compute_master_eq_solve(
    int32_t horizon, int32_t num_states, int32_t num_actions, int32_t num_laws,
    int32_t population_size, const int32_t* lattice_counts, const double* terminal_values,
    const double* running_costs, const double* physical_transitions, double probability_tolerance,
    double* out_values, double* out_action_values, int32_t* out_selectors,
    double* out_law_transitions, double* out_law_simplex_residuals, int32_t* out_status) {
  return guarded([&]() -> int32_t {
    if (horizon < 0 || num_states <= 0 || num_actions <= 0 || num_laws <= 0 ||
        population_size <= 0 || !std::isfinite(probability_tolerance) ||
        probability_tolerance < 0.0 || lattice_counts == nullptr || terminal_values == nullptr ||
        out_values == nullptr || out_status == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (horizon > 0 && (running_costs == nullptr || physical_transitions == nullptr ||
                        out_action_values == nullptr || out_selectors == nullptr ||
                        out_law_transitions == nullptr || out_law_simplex_residuals == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }

    const std::size_t H = static_cast<std::size_t>(horizon);
    const std::size_t S = static_cast<std::size_t>(num_states);
    const std::size_t A = static_cast<std::size_t>(num_actions);
    const std::size_t L = static_cast<std::size_t>(num_laws);
    const std::size_t N = static_cast<std::size_t>(population_size);

    // H8: Verify exact binomial count C(N + S - 1, S - 1) == L BEFORE touching buffers or
    // materializing compositions.
    if (horizon > 0) {
      const int64_t n_plus_s_m1 =
          static_cast<int64_t>(population_size) + static_cast<int64_t>(num_states) - 1;
      std::size_t expected_l = 0;
      if (!checked_binomial(n_plus_s_m1, static_cast<int64_t>(num_states) - 1, expected_l)) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
      if (expected_l != L) return PHX_COMPUTE_INVALID_INPUT;
      if (L > static_cast<std::size_t>(std::numeric_limits<int32_t>::max())) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
    }
    if (!addressable_factors({static_cast<int64_t>(horizon) + 1, num_states, num_laws},
                             sizeof(double))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }

    // Copy terminal values into out_values[H, :, :].
    std::copy(terminal_values, terminal_values + S * L, out_values + H * S * L);
    if (horizon == 0) {
      *out_status = 0;
      return PHX_COMPUTE_OK;
    }

    // Precompute simplex levels 0..N and exact single-agent transition index tables.
    std::vector<std::vector<int32_t>> level_comps(N + 1);
    std::vector<std::size_t> level_sizes(N + 1, 0);
    std::vector<int32_t> tmp_cur;
    tmp_cur.reserve(S);
    for (std::size_t k = 0; k <= N; ++k) {
      gen_compositions_rec(static_cast<int32_t>(k), num_states, tmp_cur, level_comps[k]);
      level_sizes[k] = level_comps[k].size() / S;
    }
    if (level_sizes[N] != L) return PHX_COMPUTE_INVALID_INPUT;

    // Build step_to[k][idx * S + dst] = index in level k + 1.
    std::vector<std::vector<int32_t>> step_to(N);
    std::vector<int32_t> scratch(S);
    for (std::size_t k = 0; k < N; ++k) {
      const auto& next_flat = level_comps[k + 1];
      const std::size_t next_sz = level_sizes[k + 1];
      FlatHashMap<CompKey, int32_t, CompKeyHash> next_map;
      for (std::size_t j = 0; j < next_sz; ++j) {
        const int32_t* row = next_flat.data() + j * S;
        next_map.emplace(CompKey{row, S, CompKey::compute_hash(row, S)}, static_cast<int32_t>(j));
      }
      const auto& cur_flat = level_comps[k];
      const std::size_t cur_sz = level_sizes[k];
      step_to[k].resize(cur_sz * S);
      for (std::size_t i = 0; i < cur_sz; ++i) {
        const int32_t* row = cur_flat.data() + i * S;
        std::copy(row, row + S, scratch.begin());
        for (std::size_t dst = 0; dst < S; ++dst) {
          scratch[dst] += 1;
          const CompKey key{scratch.data(), S, CompKey::compute_hash(scratch.data(), S)};
          step_to[k][i * S + dst] = next_map[key];
          scratch[dst] -= 1;
        }
      }
    }

    // Verify lattice_counts order matches level_comps[N]; build permutation if needed.
    std::vector<int32_t> comp_to_lattice(L);
    {
      FlatHashMap<CompKey, int32_t, CompKeyHash> lat_map;
      for (std::size_t l = 0; l < L; ++l) {
        const int32_t* row = lattice_counts + l * S;
        lat_map.emplace(CompKey{row, S, CompKey::compute_hash(row, S)}, static_cast<int32_t>(l));
      }
      for (std::size_t j = 0; j < L; ++j) {
        const int32_t* row = level_comps[N].data() + j * S;
        const CompKey key{row, S, CompKey::compute_hash(row, S)};
        auto it = lat_map.find(key);
        if (it == lat_map.end()) return PHX_COMPUTE_INVALID_INPUT;
        comp_to_lattice[j] = it->second;
      }
    }

    // Precompute total number of profiles A^S (overflow-checked).
    std::size_t num_profiles = 1;
    for (std::size_t s = 0; s < S; ++s) {
      if (num_profiles > std::numeric_limits<std::size_t>::max() / A) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
      num_profiles *= A;
    }

    std::vector<double> dist_a(L, 0.0);
    std::vector<double> dist_b(L, 0.0);
    std::vector<double> law_probs(L, 0.0);
    std::vector<double> cont_by_state(S, 0.0);
    std::vector<double> q_mat(S * A, 0.0);
    std::vector<int32_t> profile(S, 0);

    for (std::size_t t = H; t-- > 0;) {
      const double* next_v = out_values + (t + 1) * S * L;
      for (std::size_t law = 0; law < L; ++law) {
        const int32_t* src_counts = lattice_counts + law * S;
        const double* rc_slice = running_costs + (t * L + law) * S * A;
        const double* pt_slice = physical_transitions + (t * L + law) * S * A * S;

        bool found_fixed = false;
        std::fill(profile.begin(), profile.end(), 0);

        for (std::size_t prof_idx = 0; prof_idx < num_profiles; ++prof_idx) {
          // Exact single-agent-at-a-time multinomial convolution.
          std::size_t cur_k = 0;
          dist_a[0] = 1.0;
          for (std::size_t s = 0; s < S; ++s) {
            const int32_t cnt = src_counts[s];
            const double* p_row = pt_slice + (s * A + static_cast<std::size_t>(profile[s])) * S;
            for (int32_t agent = 0; agent < cnt; ++agent) {
              const std::size_t cur_sz = level_sizes[cur_k];
              const std::size_t nxt_sz = level_sizes[cur_k + 1];
              const int32_t* st_tab = step_to[cur_k].data();
              std::fill(dist_b.begin(), dist_b.begin() + static_cast<std::ptrdiff_t>(nxt_sz), 0.0);
              for (std::size_t i = 0; i < cur_sz; ++i) {
                const double w = dist_a[i];
                if (w == 0.0) continue;
                for (std::size_t dst = 0; dst < S; ++dst) {
                  dist_b[static_cast<std::size_t>(st_tab[i * S + dst])] += w * p_row[dst];
                }
              }
              dist_a.swap(dist_b);
              ++cur_k;
            }
          }
          for (std::size_t j = 0; j < L; ++j) {
            law_probs[static_cast<std::size_t>(comp_to_lattice[j])] = dist_a[j];
          }

          // Simplex residual check.
          double sum_p = 0.0;
          double min_p = std::numeric_limits<double>::infinity();
          double max_p = -std::numeric_limits<double>::infinity();
          bool all_fin = true;
          for (std::size_t l = 0; l < L; ++l) {
            const double v = law_probs[l];
            if (!std::isfinite(v)) {
              all_fin = false;
              break;
            }
            sum_p += v;
            if (v < min_p) min_p = v;
            if (v > max_p) max_p = v;
          }
          const double law_res = all_fin ? std::max(std::abs(sum_p - 1.0), std::max(0.0, -min_p))
                                         : std::numeric_limits<double>::infinity();
          out_law_simplex_residuals[t * L + law] = law_res;
          if (!all_fin || !(law_res <= probability_tolerance) || !(min_p >= 0.0) ||
              !(max_p <= 1.0)) {
            *out_status = 4;  // INVALID_AGGREGATE_LAW_TRANSITION
            return PHX_COMPUTE_OK;
          }

          // Continuation by state and Q(s, a).
          for (std::size_t s = 0; s < S; ++s) {
            const double* nv_row = next_v + s * L;
            double acc = 0.0;
            for (std::size_t l = 0; l < L; ++l)
              acc += nv_row[l] * law_probs[l];
            cont_by_state[s] = acc;
          }

          bool q_ok = true;
          bool matches = true;
          for (std::size_t s = 0; s < S; ++s) {
            double best_q = std::numeric_limits<double>::infinity();
            int32_t best_a = 0;
            for (std::size_t a = 0; a < A; ++a) {
              const double* p_row = pt_slice + (s * A + a) * S;
              double dot = 0.0;
              for (std::size_t s2 = 0; s2 < S; ++s2)
                dot += p_row[s2] * cont_by_state[s2];
              const double qv = rc_slice[s * A + a] + dot;
              if (!std::isfinite(qv)) q_ok = false;
              q_mat[s * A + a] = qv;
              if (qv < best_q) {
                best_q = qv;
                best_a = static_cast<int32_t>(a);
              }
            }
            if (best_a != profile[s]) matches = false;
          }
          if (!q_ok) {
            *out_status = 6;  // NONFINITE_BELLMAN_VALUE
            return PHX_COMPUTE_OK;
          }
          if (matches) {
            found_fixed = true;
            std::copy(law_probs.begin(), law_probs.end(), out_law_transitions + (t * L + law) * L);
            for (std::size_t s = 0; s < S; ++s) {
              const int32_t a = profile[s];
              out_selectors[(t * S + s) * L + law] = a;
              out_values[(t * S + s) * L + law] = q_mat[s * A + static_cast<std::size_t>(a)];
              double* av_dst = out_action_values + ((t * S + s) * L + law) * A;
              for (std::size_t act = 0; act < A; ++act) {
                av_dst[act] = q_mat[s * A + act];
              }
            }
            break;
          }

          // Advance lexicographic profile.
          for (std::size_t s = S; s-- > 0;) {
            profile[s] += 1;
            if (static_cast<std::size_t>(profile[s]) < A) break;
            profile[s] = 0;
          }
        }

        if (!found_fixed) {
          *out_status = 5;  // NO_DETERMINISTIC_SELECTOR_FIXED_POINT
          return PHX_COMPUTE_OK;
        }
      }
    }

    *out_status = 0;  // SUCCESS
    return PHX_COMPUTE_OK;
  });
}

// ============================================================================
// 3. Tiled Recurrence Quantification Analysis (RQA) & Correlation Dimension
// ============================================================================

PHX_COMPUTE_API int32_t phx_compute_chaos_rqa(
    int64_t case_count, int64_t n_samples, int64_t state_dim, int32_t metric,
    int32_t theiler_window, int32_t min_diag_len, int32_t min_vert_len, const double* states,
    const uint8_t* sample_valid, const double* radii, uint8_t* out_recurrence,
    uint8_t* out_eligible, double* out_distances, double* out_scalars, int32_t* out_diag_hist,
    int32_t* out_vert_hist, uint8_t* out_valid, int32_t* out_status) {
  return guarded([&]() -> int32_t {
    if (case_count < 0 || n_samples <= 0 || state_dim <= 0 || (metric != 0 && metric != 1) ||
        theiler_window < 0 || min_diag_len < 1 || min_vert_len < 1 || states == nullptr ||
        sample_valid == nullptr || radii == nullptr || out_scalars == nullptr ||
        out_diag_hist == nullptr || out_vert_hist == nullptr || out_valid == nullptr ||
        out_status == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (case_count == 0) return PHX_COMPUTE_OK;
    if (n_samples > std::numeric_limits<int32_t>::max() ||
        !addressable_factors({case_count, n_samples, state_dim}, sizeof(double)) ||
        !addressable_factors({case_count, n_samples + 1}, sizeof(int32_t)) ||
        ((out_recurrence != nullptr || out_eligible != nullptr || out_distances != nullptr) &&
         !addressable_factors({case_count, n_samples, n_samples}, sizeof(double)))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    const std::size_t C = static_cast<std::size_t>(case_count);
    const std::size_t N = static_cast<std::size_t>(n_samples);
    const std::size_t D = static_cast<std::size_t>(state_dim);
    for (std::size_t c = 0; c < C; ++c) {
      if (!std::isfinite(radii[c])) return PHX_COMPUTE_NONFINITE_INPUT;
      if (!(radii[c] > 0.0)) return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    const double nan_val = std::numeric_limits<double>::quiet_NaN();

    std::vector<int32_t> diag_run(2 * N, 0);
    std::vector<int32_t> vert_run(N, 0);

    auto inc_hist = [](int32_t& slot) noexcept -> bool {
      if (slot == std::numeric_limits<int32_t>::max()) return false;
      slot += 1;
      return true;
    };

    for (std::size_t c = 0; c < C; ++c) {
      const double* st = states + c * N * D;
      const uint8_t* sv = sample_valid + c * N;
      const double rad = radii[c];
      uint8_t* rec_out = (out_recurrence != nullptr) ? (out_recurrence + c * N * N) : nullptr;
      uint8_t* elg_out = (out_eligible != nullptr) ? (out_eligible + c * N * N) : nullptr;
      double* dst_out = (out_distances != nullptr) ? (out_distances + c * N * N) : nullptr;
      int32_t* dhist = out_diag_hist + c * (N + 1);
      int32_t* vhist = out_vert_hist + c * (N + 1);
      std::fill(dhist, dhist + N + 1, 0);
      std::fill(vhist, vhist + N + 1, 0);
      std::fill(diag_run.begin(), diag_run.end(), 0);
      std::fill(vert_run.begin(), vert_run.end(), 0);

      int64_t rec_pts = 0;
      int64_t elg_pts = 0;

      // Stream row by row in O(N) auxiliary working RAM.
      for (std::size_t i = 0; i < N; ++i) {
        const uint8_t vi = sv[i];
        const double* si = st + i * D;
        for (std::size_t j = 0; j < N; ++j) {
          const int64_t diff_ij = static_cast<int64_t>(j) - static_cast<int64_t>(i);
          const int64_t abs_diff = diff_ij >= 0 ? diff_ij : -diff_ij;
          const bool pv = (vi != 0) && (sv[j] != 0);
          const double d = pv ? chaos_pair_dist(si, st + j * D, D, metric) : nan_val;
          const bool elg = pv && (abs_diff > theiler_window);
          const bool rec = elg && (d <= rad);
          if (dst_out != nullptr) dst_out[i * N + j] = pv ? d : nan_val;
          if (elg_out != nullptr) elg_out[i * N + j] = elg ? uint8_t{1} : uint8_t{0};
          if (rec_out != nullptr) rec_out[i * N + j] = rec ? uint8_t{1} : uint8_t{0};

          if (elg) ++elg_pts;
          if (rec) ++rec_pts;

          // Diagonal index k = (j - i) + (N - 1) in [0, 2N - 2].
          const std::size_t d_idx = static_cast<std::size_t>(diff_ij + static_cast<int64_t>(N) - 1);
          if (rec) {
            diag_run[d_idx] += 1;
            vert_run[j] += 1;
          } else {
            if (diag_run[d_idx] > 0) {
              if (!inc_hist(dhist[diag_run[d_idx]])) return PHX_COMPUTE_INDEX_RANGE_ERROR;
              diag_run[d_idx] = 0;
            }
            if (vert_run[j] > 0) {
              if (!inc_hist(vhist[vert_run[j]])) return PHX_COMPUTE_INDEX_RANGE_ERROR;
              vert_run[j] = 0;
            }
          }
          // Flush diagonal terminating at right boundary (j == N - 1) or bottom (i == N - 1).
          if ((j + 1 == N || i + 1 == N) && diag_run[d_idx] > 0) {
            if (!inc_hist(dhist[diag_run[d_idx]])) return PHX_COMPUTE_INDEX_RANGE_ERROR;
            diag_run[d_idx] = 0;
          }
        }
      }
      // Flush remaining vertical runs at bottom boundary.
      for (std::size_t j = 0; j < N; ++j) {
        if (vert_run[j] > 0) {
          if (!inc_hist(vhist[vert_run[j]])) return PHX_COMPUTE_INDEX_RANGE_ERROR;
          vert_run[j] = 0;
        }
      }

      int64_t long_diag_cnt = 0;
      int64_t diag_pts = 0;
      int32_t longest_diag = 0;
      for (std::size_t l = static_cast<std::size_t>(min_diag_len); l <= N; ++l) {
        const int32_t cnt = dhist[l];
        if (cnt > 0) {
          long_diag_cnt += cnt;
          diag_pts += static_cast<int64_t>(cnt) * static_cast<int64_t>(l);
          longest_diag = static_cast<int32_t>(l);
        }
      }
      int64_t long_vert_cnt = 0;
      int64_t vert_pts = 0;
      int32_t longest_vert = 0;
      for (std::size_t l = static_cast<std::size_t>(min_vert_len); l <= N; ++l) {
        const int32_t cnt = vhist[l];
        if (cnt > 0) {
          long_vert_cnt += cnt;
          vert_pts += static_cast<int64_t>(cnt) * static_cast<int64_t>(l);
          longest_vert = static_cast<int32_t>(l);
        }
      }

      double entropy = nan_val;
      if (long_diag_cnt > 0) {
        entropy = 0.0;
        const double inv_cnt = 1.0 / static_cast<double>(long_diag_cnt);
        for (std::size_t l = static_cast<std::size_t>(min_diag_len); l <= N; ++l) {
          if (dhist[l] > 0) {
            const double p = static_cast<double>(dhist[l]) * inv_cnt;
            entropy -= p * std::log(p);
          }
        }
      }

      double* sc = out_scalars + c * 10;
      sc[0] =
          (elg_pts > 0) ? (static_cast<double>(rec_pts) / static_cast<double>(elg_pts)) : nan_val;
      sc[1] =
          (rec_pts > 0) ? (static_cast<double>(diag_pts) / static_cast<double>(rec_pts)) : nan_val;
      sc[2] =
          (rec_pts > 0) ? (static_cast<double>(vert_pts) / static_cast<double>(rec_pts)) : nan_val;
      sc[3] = (long_diag_cnt > 0)
                  ? (static_cast<double>(diag_pts) / static_cast<double>(long_diag_cnt))
                  : nan_val;
      sc[4] = static_cast<double>(longest_diag);
      sc[5] = entropy;
      sc[6] = (long_vert_cnt > 0)
                  ? (static_cast<double>(vert_pts) / static_cast<double>(long_vert_cnt))
                  : nan_val;
      sc[7] = static_cast<double>(longest_vert);
      sc[8] = (longest_diag > 0) ? (1.0 / static_cast<double>(longest_diag)) : nan_val;
      sc[9] = static_cast<double>(rec_pts);

      const bool ok = (elg_pts > 0) && (rec_pts > 0);
      out_valid[c] = ok ? uint8_t{1} : uint8_t{0};
      out_status[c] = ok ? 0 : 1;  // CHAOS_DIAGNOSTIC_SUCCESS : INSUFFICIENT_SAMPLES
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_chaos_corr_sum(int64_t case_count, int64_t n_samples,
                                                   int64_t state_dim, int32_t metric,
                                                   int32_t theiler_window, int64_t n_radii,
                                                   const double* states,
                                                   const uint8_t* sample_valid, const double* radii,
                                                   int64_t* out_pair_counts, double* out_corr_sum) {
  return guarded([&]() -> int32_t {
    if (case_count < 0 || n_samples <= 0 || state_dim <= 0 || (metric != 0 && metric != 1) ||
        theiler_window < 0 || n_radii <= 0 || states == nullptr || sample_valid == nullptr ||
        radii == nullptr || out_pair_counts == nullptr || out_corr_sum == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (case_count == 0) return PHX_COMPUTE_OK;
    if (!addressable_factors({case_count, n_samples, state_dim}, sizeof(double)) ||
        !addressable(case_count, n_radii, sizeof(double))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    const std::size_t C = static_cast<std::size_t>(case_count);
    const std::size_t N = static_cast<std::size_t>(n_samples);
    const std::size_t D = static_cast<std::size_t>(state_dim);
    const std::size_t R = static_cast<std::size_t>(n_radii);
    for (std::size_t r = 0; r < R; ++r) {
      if (!std::isfinite(radii[r])) return PHX_COMPUTE_NONFINITE_INPUT;
      if (radii[r] < 0.0 || (r > 0 && radii[r] < radii[r - 1])) {
        return PHX_COMPUTE_INVALID_ARGUMENT;
      }
    }
    const double nan_val = std::numeric_limits<double>::quiet_NaN();
    std::vector<int64_t> hist(R + 1, 0);

    for (std::size_t c = 0; c < C; ++c) {
      const double* st = states + c * N * D;
      const uint8_t* sv = sample_valid + c * N;
      double* csum = out_corr_sum + c * R;
      std::fill(hist.begin(), hist.end(), 0);
      int64_t pairs = 0;

      // Tiled O(1)-RAM upper-triangular scan with binary-search radius bucketing.
      constexpr std::size_t kTile = 64;
      for (std::size_t ib = 0; ib < N; ib += kTile) {
        const std::size_t ie = std::min(ib + kTile, N);
        for (std::size_t jb = ib; jb < N; jb += kTile) {
          const std::size_t je = std::min(jb + kTile, N);
          for (std::size_t i = ib; i < ie; ++i) {
            if (sv[i] == 0) continue;
            const double* si = st + i * D;
            const std::size_t j_start =
                std::max(jb, i + static_cast<std::size_t>(theiler_window) + 1);
            for (std::size_t j = j_start; j < je; ++j) {
              if (sv[j] == 0) continue;
              const double d = chaos_pair_dist(si, st + j * D, D, metric);
              if (!std::isfinite(d)) continue;
              ++pairs;
              const double* it = std::lower_bound(radii, radii + R, d);
              hist[static_cast<std::size_t>(it - radii)] += 1;
            }
          }
        }
      }

      out_pair_counts[c] = pairs;
      if (pairs < 3) {
        std::fill(csum, csum + R, nan_val);
      } else {
        int64_t running = 0;
        const double inv_p = 1.0 / static_cast<double>(pairs);
        for (std::size_t r = 0; r < R; ++r) {
          running += hist[r];
          csum[r] = static_cast<double>(running) * inv_p;
        }
      }
    }
    return PHX_COMPUTE_OK;
  });
}

// ============================================================================
// 4. Streaming Wannier90 HR & MMN ASCII parsers (with Fortran D/d exponents)
// ============================================================================

PHX_COMPUTE_API int32_t phx_compute_parse_wannier90_hr_header(const uint8_t* data, int64_t length,
                                                              int32_t* out_orbital_count,
                                                              int32_t* out_translation_count,
                                                              int64_t* out_body_offset,
                                                              int32_t* out_err_code) {
  return guarded([&]() -> int32_t {
    if (length < 0 || (length > 0 && data == nullptr) || out_orbital_count == nullptr ||
        out_translation_count == nullptr || out_body_offset == nullptr || out_err_code == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    *out_err_code = 0;
    *out_orbital_count = 0;
    *out_translation_count = 0;
    *out_body_offset = 0;

    // Extract first 3 lines streaming without scanning entire file.
    LineSpan hdr[3];
    int64_t pos = 0;
    int got = 0;
    while (pos < length && got < 3) {
      const int64_t start = pos;
      while (pos < length && data[pos] != '\n' && data[pos] != '\r')
        ++pos;
      hdr[got++] = {start, pos};
      if (pos < length) {
        if (data[pos] == '\r' && pos + 1 < length && data[pos + 1] == '\n') {
          pos += 2;
        } else {
          ++pos;
        }
      }
    }
    if (got < 3 || pos >= length) {
      *out_err_code = 1;  // requires >= 4 lines
      return PHX_COMPUTE_OK;
    }
    // Check line 0 is non-whitespace.
    bool line0_nonempty = false;
    for (int64_t i = hdr[0].start; i < hdr[0].end; ++i) {
      if (!is_ascii_space(data[i])) {
        line0_nonempty = true;
        break;
      }
    }
    if (!line0_nonempty) {
      *out_err_code = 1;
      return PHX_COMPUTE_OK;
    }

    auto strip_parse = [&](const LineSpan& sp, int32_t& out) -> bool {
      int64_t s = sp.start;
      int64_t e = sp.end;
      while (s < e && is_ascii_space(data[s]))
        ++s;
      while (e > s && is_ascii_space(data[e - 1]))
        --e;
      return parse_strict_i32(data, s, e, out);
    };

    if (!strip_parse(hdr[1], *out_orbital_count)) {
      *out_err_code = 2;  // orbital count not integer
      return PHX_COMPUTE_OK;
    }
    if (!strip_parse(hdr[2], *out_translation_count)) {
      *out_err_code = 3;  // translation count not integer
      return PHX_COMPUTE_OK;
    }
    *out_body_offset = pos;
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_parse_wannier90_hr_body(
    const uint8_t* data, int64_t length, int64_t body_offset, int32_t orbital_count,
    int32_t translation_count, int32_t cell_rank, int32_t* out_degeneracies,
    int32_t* out_translations, double* out_blocks_c128, int32_t* out_err_code) {
  return guarded([&]() -> int32_t {
    if (length < 0 || body_offset < 0 || body_offset > length || orbital_count <= 0 ||
        translation_count <= 0 || cell_rank < 1 || cell_rank > 3 || data == nullptr ||
        out_degeneracies == nullptr || out_translations == nullptr || out_blocks_c128 == nullptr ||
        out_err_code == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    *out_err_code = 0;
    if (!addressable_factors({translation_count, orbital_count, orbital_count, 2},
                             sizeof(double)) ||
        !addressable_factors({translation_count, 3}, sizeof(int32_t))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    const int64_t deg_lines = (static_cast<int64_t>(translation_count) + 14) / 15;
    const int64_t rec_count = static_cast<int64_t>(translation_count) *
                              static_cast<int64_t>(orbital_count) *
                              static_cast<int64_t>(orbital_count);
    const auto lines = split_lines_py(data + body_offset, length - body_offset);
    if (static_cast<int64_t>(lines.size()) < deg_lines + rec_count) {
      *out_err_code = 1;  // truncated
      return PHX_COMPUTE_OK;
    }

    const uint8_t* base = data + body_offset;
    std::vector<TokenSpan> toks;
    int64_t deg_pos = 0;
    for (int64_t li = 0; li < deg_lines; ++li) {
      split_tokens_line(base, lines[static_cast<std::size_t>(li)].start,
                        lines[static_cast<std::size_t>(li)].end, toks);
      for (const auto& t : toks) {
        if (deg_pos >= translation_count) {
          *out_err_code = 2;  // degeneracy overfull
          return PHX_COMPUTE_OK;
        }
        int32_t val = 0;
        if (!parse_strict_i32(base, t.start, t.end, val)) {
          *out_err_code = 3;  // degeneracy not integer
          return PHX_COMPUTE_OK;
        }
        if (val <= 0) {
          *out_err_code = 4;  // degeneracy non-positive
          return PHX_COMPUTE_OK;
        }
        out_degeneracies[deg_pos++] = val;
      }
    }
    if (deg_pos != translation_count) {
      *out_err_code = 2;  // degeneracy incomplete
      return PHX_COMPUTE_OK;
    }

    if (static_cast<int64_t>(lines.size()) - deg_lines != rec_count) {
      *out_err_code = 5;  // record line count mismatch
      return PHX_COMPUTE_OK;
    }

    const std::size_t T = static_cast<std::size_t>(translation_count);
    const std::size_t M = static_cast<std::size_t>(orbital_count);
    std::vector<uint8_t> filled(T * M * M, 0);
    FlatHashMap<std::array<int32_t, 3>, int32_t> trans_to_idx;
    int32_t seen_trans = 0;

    for (int64_t ri = 0; ri < rec_count; ++ri) {
      const auto& ln = lines[static_cast<std::size_t>(deg_lines + ri)];
      split_tokens_line(base, ln.start, ln.end, toks);
      if (toks.size() != 7) {
        *out_err_code = 6;  // record arity != 7
        return PHX_COMPUTE_OK;
      }
      int32_t t0 = 0, t1 = 0, t2 = 0, row = 0, col = 0;
      if (!parse_strict_i32(base, toks[0].start, toks[0].end, t0) ||
          !parse_strict_i32(base, toks[1].start, toks[1].end, t1) ||
          !parse_strict_i32(base, toks[2].start, toks[2].end, t2) ||
          !parse_strict_i32(base, toks[3].start, toks[3].end, row) ||
          !parse_strict_i32(base, toks[4].start, toks[4].end, col)) {
        *out_err_code = 7;  // integer parse failure
        return PHX_COMPUTE_OK;
      }
      if (row <= 0 || row > orbital_count || col <= 0 || col > orbital_count) {
        *out_err_code = 8;  // orbital index out of bounds
        return PHX_COMPUTE_OK;
      }
      row -= 1;
      col -= 1;
      double re = 0.0, im = 0.0;
      if (!parse_strict_fortran_f64(base, toks[5].start, toks[5].end, re) ||
          !parse_strict_fortran_f64(base, toks[6].start, toks[6].end, im)) {
        *out_err_code = 9;  // float parse failure
        return PHX_COMPUTE_OK;
      }

      const std::array<int32_t, 3> lat{t0, t1, t2};
      auto it = trans_to_idx.find(lat);
      int32_t t_idx = 0;
      if (it == trans_to_idx.end()) {
        if (seen_trans >= translation_count) {
          *out_err_code = 11;  // translation coverage mismatch
          return PHX_COMPUTE_OK;
        }
        t_idx = seen_trans++;
        trans_to_idx.emplace(lat, t_idx);
        const std::size_t t_off = static_cast<std::size_t>(t_idx) * 3;
        out_translations[t_off + 0] = t0;
        out_translations[t_off + 1] = t1;
        out_translations[t_off + 2] = t2;
      } else {
        t_idx = it->second;
      }
      const std::size_t cell_idx =
          (static_cast<std::size_t>(t_idx) * M + static_cast<std::size_t>(row)) * M +
          static_cast<std::size_t>(col);
      if (filled[cell_idx]) {
        *out_err_code = 10;  // duplicate record
        return PHX_COMPUTE_OK;
      }
      filled[cell_idx] = 1;
      out_blocks_c128[cell_idx * 2 + 0] = re;
      out_blocks_c128[cell_idx * 2 + 1] = im;
    }

    if (seen_trans != translation_count) {
      *out_err_code = 11;  // translation coverage mismatch
      return PHX_COMPUTE_OK;
    }
    for (int32_t t_idx = 0; t_idx < translation_count; ++t_idx) {
      const std::size_t t_off = static_cast<std::size_t>(t_idx) * 3;
      for (int32_t axis = cell_rank; axis < 3; ++axis) {
        if (out_translations[t_off + static_cast<std::size_t>(axis)] != 0) {
          *out_err_code = 12;  // outside cell rank
          return PHX_COMPUTE_OK;
        }
      }
    }
    for (uint8_t f : filled) {
      if (!f) {
        *out_err_code = 13;  // missing matrix record
        return PHX_COMPUTE_OK;
      }
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_parse_wannier90_mmn_header(
    const uint8_t* data, int64_t length, int32_t* out_band_count, int32_t* out_point_count,
    int32_t* out_neighbors_per_point, int64_t* out_body_offset, int32_t* out_err_code) {
  return guarded([&]() -> int32_t {
    if (length < 0 || (length > 0 && data == nullptr) || out_band_count == nullptr ||
        out_point_count == nullptr || out_neighbors_per_point == nullptr ||
        out_body_offset == nullptr || out_err_code == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    *out_err_code = 0;
    LineSpan hdr[2];
    int64_t pos = 0;
    int got = 0;
    while (pos < length && got < 2) {
      const int64_t start = pos;
      while (pos < length && data[pos] != '\n' && data[pos] != '\r')
        ++pos;
      hdr[got++] = {start, pos};
      if (pos < length) {
        if (data[pos] == '\r' && pos + 1 < length && data[pos + 1] == '\n') {
          pos += 2;
        } else {
          ++pos;
        }
      }
    }
    if (got < 2 || pos >= length) {
      *out_err_code = 1;  // requires >= 3 lines
      return PHX_COMPUTE_OK;
    }
    bool line0_nonempty = false;
    for (int64_t i = hdr[0].start; i < hdr[0].end; ++i) {
      if (!is_ascii_space(data[i])) {
        line0_nonempty = true;
        break;
      }
    }
    if (!line0_nonempty) {
      *out_err_code = 1;
      return PHX_COMPUTE_OK;
    }
    std::vector<TokenSpan> toks;
    split_tokens_line(data, hdr[1].start, hdr[1].end, toks);
    if (toks.size() != 3) {
      *out_err_code = 2;  // dimension line requires 3 ints
      return PHX_COMPUTE_OK;
    }
    if (!parse_strict_i32(data, toks[0].start, toks[0].end, *out_band_count) ||
        !parse_strict_i32(data, toks[1].start, toks[1].end, *out_point_count) ||
        !parse_strict_i32(data, toks[2].start, toks[2].end, *out_neighbors_per_point)) {
      *out_err_code = 3;  // dimension not integer
      return PHX_COMPUTE_OK;
    }
    *out_body_offset = pos;
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_parse_wannier90_mmn_body(
    const uint8_t* data, int64_t length, int64_t body_offset, int32_t band_count,
    int32_t edge_count, int32_t cell_rank, const int32_t* edge_sources, const int32_t* edge_targets,
    const int32_t* edge_shifts, double* out_overlaps_c128, int32_t* out_err_code) {
  return guarded([&]() -> int32_t {
    if (length < 0 || body_offset < 0 || body_offset > length || band_count <= 0 ||
        edge_count <= 0 || cell_rank < 1 || cell_rank > 3 || data == nullptr ||
        edge_sources == nullptr || edge_targets == nullptr || edge_shifts == nullptr ||
        out_overlaps_c128 == nullptr || out_err_code == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    *out_err_code = 0;
    if (!addressable_factors({edge_count, band_count, band_count, 2}, sizeof(double)) ||
        !addressable_factors({edge_count, cell_rank}, sizeof(int32_t))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    const std::size_t B = static_cast<std::size_t>(band_count);
    const std::size_t b2 = B * B;
    std::size_t expected_lines = 0;
    if (!checked_mul_size(static_cast<std::size_t>(edge_count), 1 + b2, expected_lines)) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    const auto lines = split_lines_py(data + body_offset, length - body_offset);
    if (lines.size() != expected_lines) {
      *out_err_code = 1;  // truncated or extra records
      return PHX_COMPUTE_OK;
    }

    FlatHashMap<std::array<int32_t, 5>, int32_t> edge_map;
    for (int32_t e = 0; e < edge_count; ++e) {
      std::array<int32_t, 5> key{edge_sources[e], edge_targets[e], 0, 0, 0};
      const std::size_t sh_base = static_cast<std::size_t>(e) * static_cast<std::size_t>(cell_rank);
      for (int32_t d = 0; d < cell_rank; ++d) {
        key[2 + static_cast<std::size_t>(d)] = edge_shifts[sh_base + static_cast<std::size_t>(d)];
      }
      edge_map.emplace(key, e);
    }

    std::vector<uint8_t> covered(static_cast<std::size_t>(edge_count), 0);
    const uint8_t* base = data + body_offset;
    std::vector<TokenSpan> toks;
    std::size_t cursor = 0;

    for (int32_t ei = 0; ei < edge_count; ++ei) {
      const auto& hln = lines[cursor++];
      split_tokens_line(base, hln.start, hln.end, toks);
      if (toks.size() != 5) {
        *out_err_code = 2;  // neighbor header arity != 5
        return PHX_COMPUTE_OK;
      }
      int32_t src = 0, tgt = 0, s0 = 0, s1 = 0, s2 = 0;
      if (!parse_strict_i32(base, toks[0].start, toks[0].end, src) ||
          !parse_strict_i32(base, toks[1].start, toks[1].end, tgt) ||
          !parse_strict_i32(base, toks[2].start, toks[2].end, s0) ||
          !parse_strict_i32(base, toks[3].start, toks[3].end, s1) ||
          !parse_strict_i32(base, toks[4].start, toks[4].end, s2)) {
        *out_err_code = 3;  // header integer parse failure
        return PHX_COMPUTE_OK;
      }
      const int32_t sh[3] = {s0, s1, s2};
      for (int32_t axis = cell_rank; axis < 3; ++axis) {
        if (sh[axis] != 0) {
          *out_err_code = 4;  // shift outside cell rank
          return PHX_COMPUTE_OK;
        }
      }
      if (src <= 0 || tgt <= 0) {
        *out_err_code = 5;  // absent from connectivity (and avoids INT32_MIN - 1 UB)
        return PHX_COMPUTE_OK;
      }
      std::array<int32_t, 5> key{src - 1, tgt - 1, 0, 0, 0};
      for (int32_t d = 0; d < cell_rank; ++d)
        key[2 + static_cast<std::size_t>(d)] = sh[d];
      auto it = edge_map.find(key);
      if (it == edge_map.end()) {
        *out_err_code = 5;  // absent from connectivity
        return PHX_COMPUTE_OK;
      }
      const int32_t edge = it->second;
      if (covered[static_cast<std::size_t>(edge)]) {
        *out_err_code = 6;  // duplicate edge
        return PHX_COMPUTE_OK;
      }
      covered[static_cast<std::size_t>(edge)] = 1;

      double* dst = out_overlaps_c128 + static_cast<std::size_t>(edge) * B * B * 2;
      for (std::size_t k = 0; k < B * B; ++k) {
        const auto& rln = lines[cursor++];
        split_tokens_line(base, rln.start, rln.end, toks);
        if (toks.size() != 2) {
          *out_err_code = 7;  // overlap arity != 2
          return PHX_COMPUTE_OK;
        }
        double re = 0.0, im = 0.0;
        if (!parse_strict_fortran_f64(base, toks[0].start, toks[0].end, re) ||
            !parse_strict_fortran_f64(base, toks[1].start, toks[1].end, im)) {
          *out_err_code = 8;  // overlap float parse failure
          return PHX_COMPUTE_OK;
        }
        dst[k * 2 + 0] = re;
        dst[k * 2 + 1] = im;
      }
    }

    for (uint8_t c : covered) {
      if (!c) {
        *out_err_code = 9;  // incomplete coverage
        return PHX_COMPUTE_OK;
      }
    }
    return PHX_COMPUTE_OK;
  });
}

// ============================================================================
// 5. CIF 1.1 streaming tokenizer & minimum-image symmetry expansion
// ============================================================================

PHX_COMPUTE_API int32_t phx_compute_cif_tokenize(const uint8_t* data, int64_t length,
                                                 int64_t token_capacity, int64_t* out_starts,
                                                 int64_t* out_ends, uint8_t* out_quoted,
                                                 int64_t* out_num_tokens, int32_t* out_err_code) {
  return guarded([&]() -> int32_t {
    if (length < 0 || (length > 0 && data == nullptr) || token_capacity < 0 ||
        out_num_tokens == nullptr || out_err_code == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    const bool write_out = (out_starts != nullptr);
    if (write_out && (out_ends == nullptr || out_quoted == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    *out_err_code = 0;
    *out_num_tokens = 0;

    const auto lines = split_lines_py(data, length);
    int64_t count = 0;
    auto emit = [&](int64_t s, int64_t e, uint8_t q) -> bool {
      if (write_out) {
        if (count >= token_capacity) return false;
        out_starts[count] = s;
        out_ends[count] = e;
        out_quoted[count] = q;
      }
      ++count;
      return true;
    };

    std::size_t idx = 0;
    while (idx < lines.size()) {
      const int64_t ls = lines[idx].start;
      const int64_t le = lines[idx].end;
      if (ls < le && data[ls] == ';') {
        const int64_t field_start = ls + 1;
        ++idx;
        while (idx < lines.size() &&
               !(lines[idx].start < lines[idx].end && data[lines[idx].start] == ';')) {
          ++idx;
        }
        if (idx == lines.size()) {
          *out_err_code = 1;  // unterminated text field
          return PHX_COMPUTE_OK;
        }
        const int64_t field_end = lines[idx - 1].end;
        if (!emit(field_start, field_end, uint8_t{2})) {
          *out_num_tokens = count;
          return PHX_COMPUTE_CAPACITY_EXCEEDED;
        }
        ++idx;
        continue;
      }

      int64_t pos = ls;
      while (pos < le) {
        const uint8_t ch = data[pos];
        if (is_line_space(ch)) {
          ++pos;
        } else if (ch == '#') {
          break;
        } else if (ch == '\'' || ch == '"') {
          int64_t end = pos + 1;
          while (end < le &&
                 !(data[end] == ch && (end + 1 == le || is_line_space(data[end + 1])))) {
            ++end;
          }
          if (end >= le) {
            *out_err_code = 2;  // unterminated quoted value
            return PHX_COMPUTE_OK;
          }
          if (!emit(pos + 1, end, uint8_t{1})) {
            *out_num_tokens = count;
            return PHX_COMPUTE_CAPACITY_EXCEEDED;
          }
          pos = end + 1;
        } else {
          int64_t end = pos;
          while (end < le && !is_line_space(data[end]))
            ++end;
          if (!emit(pos, end, uint8_t{0})) {
            *out_num_tokens = count;
            return PHX_COMPUTE_CAPACITY_EXCEEDED;
          }
          pos = end;
        }
      }
      ++idx;
    }

    *out_num_tokens = count;
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_cif_expand(int64_t n_sites, int64_t n_ops,
                                               const double* site_frac, const double* op_rotations,
                                               const double* op_translations,
                                               const double* cell_vectors, double tolerance,
                                               double* out_expanded_frac, int64_t* out_site_indices,
                                               int64_t* out_op_indices, int32_t* out_multiplicities,
                                               int64_t* out_total_expanded, int64_t* out_err_site) {
  return guarded([&]() -> int32_t {
    if (n_sites <= 0 || n_ops <= 0 || !std::isfinite(tolerance) || tolerance <= 0.0 ||
        site_frac == nullptr || op_rotations == nullptr || op_translations == nullptr ||
        cell_vectors == nullptr || out_expanded_frac == nullptr || out_site_indices == nullptr ||
        out_op_indices == nullptr || out_multiplicities == nullptr ||
        out_total_expanded == nullptr || out_err_site == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!addressable_factors({n_sites, n_ops, 3}, sizeof(double)) ||
        !addressable_factors({n_ops, 9}, sizeof(double)) ||
        !addressable_factors({n_sites, 3}, sizeof(double))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    for (int i = 0; i < 9; ++i) {
      if (!std::isfinite(cell_vectors[i])) return PHX_COMPUTE_NONFINITE_INPUT;
    }
    for (int64_t i = 0; i < n_sites * 3; ++i) {
      if (!std::isfinite(site_frac[i])) return PHX_COMPUTE_NONFINITE_INPUT;
    }
    for (int64_t i = 0; i < n_ops * 9; ++i) {
      if (!std::isfinite(op_rotations[i])) return PHX_COMPUTE_NONFINITE_INPUT;
    }
    for (int64_t i = 0; i < n_ops * 3; ++i) {
      if (!std::isfinite(op_translations[i])) return PHX_COMPUTE_NONFINITE_INPUT;
    }

    *out_err_site = -1;
    *out_total_expanded = 0;

    const double tol_sq = tolerance * tolerance;
    auto min_dist_sq = [&](const double a[3], const double b[3]) noexcept -> double {
      double d0 = a[0] - b[0];
      double d1 = a[1] - b[1];
      double d2 = a[2] - b[2];
      d0 -= std::nearbyint(d0);
      d1 -= std::nearbyint(d1);
      d2 -= std::nearbyint(d2);
      double best = std::numeric_limits<double>::infinity();
      for (int s0 = -1; s0 <= 1; ++s0) {
        const double f0 = d0 + static_cast<double>(s0);
        for (int s1 = -1; s1 <= 1; ++s1) {
          const double f1 = d1 + static_cast<double>(s1);
          for (int s2 = -1; s2 <= 1; ++s2) {
            const double f2 = d2 + static_cast<double>(s2);
            const double cx = f0 * cell_vectors[0] + f1 * cell_vectors[3] + f2 * cell_vectors[6];
            const double cy = f0 * cell_vectors[1] + f1 * cell_vectors[4] + f2 * cell_vectors[7];
            const double cz = f0 * cell_vectors[2] + f1 * cell_vectors[5] + f2 * cell_vectors[8];
            const double sq = cx * cx + cy * cy + cz * cz;
            if (sq < best) best = sq;
          }
        }
      }
      return best;
    };

    const std::size_t no = static_cast<std::size_t>(n_ops);
    std::vector<double> images(no * 3);
    std::vector<int64_t> kept;
    kept.reserve(no);
    int64_t total = 0;

    for (int64_t s = 0; s < n_sites; ++s) {
      const double* coord = site_frac + s * 3;
      for (std::size_t o = 0; o < no; ++o) {
        const double* r = op_rotations + o * 9;
        const double* t = op_translations + o * 3;
        for (int axis = 0; axis < 3; ++axis) {
          double v = r[axis * 3 + 0] * coord[0] + r[axis * 3 + 1] * coord[1] +
                     r[axis * 3 + 2] * coord[2] + t[axis];
          if (!std::isfinite(v)) return PHX_COMPUTE_NONFINITE_INPUT;
          v -= std::floor(v);
          if (v >= 1.0) v -= 1.0;
          images[o * 3 + static_cast<std::size_t>(axis)] = v;
        }
      }

      kept.clear();
      for (std::size_t o = 0; o < no; ++o) {
        const double* img = images.data() + o * 3;
        bool dup = false;
        for (int64_t prev_o : kept) {
          if (min_dist_sq(img, images.data() + static_cast<std::size_t>(prev_o) * 3) <= tol_sq) {
            dup = true;
            break;
          }
        }
        if (!dup) kept.push_back(static_cast<int64_t>(o));
      }

      if (kept.size() > static_cast<std::size_t>(std::numeric_limits<int32_t>::max())) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }

      // Check overlap with all previously expanded atoms.
      for (int64_t ko : kept) {
        const double* img = images.data() + static_cast<std::size_t>(ko) * 3;
        for (int64_t e = 0; e < total; ++e) {
          if (min_dist_sq(img, out_expanded_frac + e * 3) <= tol_sq) {
            *out_err_site = s;
            return PHX_COMPUTE_OK;
          }
        }
      }

      for (int64_t ko : kept) {
        const double* img = images.data() + static_cast<std::size_t>(ko) * 3;
        out_expanded_frac[total * 3 + 0] = img[0];
        out_expanded_frac[total * 3 + 1] = img[1];
        out_expanded_frac[total * 3 + 2] = img[2];
        out_site_indices[total] = s;
        out_op_indices[total] = ko;
        ++total;
      }
      out_multiplicities[s] = static_cast<int32_t>(kept.size());
    }

    *out_total_expanded = total;
    return PHX_COMPUTE_OK;
  });
}

// ============================================================================
// 6. Streaming ExtendedXYZ coordinate block parser
// ============================================================================

PHX_COMPUTE_API int32_t phx_compute_parse_extxyz_coords(const uint8_t* data, int64_t length,
                                                        int64_t count, double* out_positions,
                                                        int32_t* out_err_code) {
  return guarded([&]() -> int32_t {
    if (length < 0 || count < 0 || (length > 0 && data == nullptr) ||
        (count > 0 && out_positions == nullptr) || out_err_code == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    *out_err_code = 0;
    if (count == 0) return PHX_COMPUTE_OK;
    if (!addressable(count, 3, sizeof(double))) return PHX_COMPUTE_INDEX_RANGE_ERROR;

    int64_t pos = 0;
    std::vector<TokenSpan> toks;
    for (int64_t row = 0; row < count; ++row) {
      if (pos >= length) {
        *out_err_code = 1;  // truncated / wrong arity
        return PHX_COMPUTE_OK;
      }
      const int64_t ls = pos;
      while (pos < length && data[pos] != '\n' && data[pos] != '\r')
        ++pos;
      const int64_t le = pos;
      if (pos < length) {
        if (data[pos] == '\r' && pos + 1 < length && data[pos + 1] == '\n') {
          pos += 2;
        } else {
          ++pos;
        }
      }
      split_tokens_line(data, ls, le, toks);
      if (toks.size() != 4) {
        *out_err_code = 1;  // wrong arity
        return PHX_COMPUTE_OK;
      }
      for (int axis = 0; axis < 3; ++axis) {
        const auto& tk = toks[static_cast<std::size_t>(axis + 1)];
        double v = 0.0;
        if (!parse_strict_extxyz_f64(data, tk.start, tk.end, v)) {
          *out_err_code = 2;  // invalid float
          return PHX_COMPUTE_OK;
        }
        out_positions[row * 3 + axis] = v;
      }
    }
    return PHX_COMPUTE_OK;
  });
}

// ============================================================================
// 7. Ragged HEP host event packing
// ============================================================================

PHX_COMPUTE_API int32_t phx_compute_hep_pack_events(const phx_hep_pack_inputs* in,
                                                    const phx_hep_pack_outputs* out) {
  return guarded([&]() -> int32_t {
    if (in == nullptr || out == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (in->n_admitted_events < 0 || in->event_capacity < in->n_admitted_events ||
        in->particle_capacity <= 0 || in->vertex_capacity <= 0) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (in->n_admitted_events == 0) return PHX_COMPUTE_OK;
    if (in->event_particle_offsets == nullptr || in->event_vertex_offsets == nullptr ||
        out->particle_ids == nullptr || out->pdg_ids == nullptr || out->roles == nullptr ||
        out->provider_status == nullptr || out->momenta == nullptr ||
        out->rest_energies == nullptr || out->particle_active == nullptr ||
        out->mother_indices == nullptr || out->prod_vtx_indices == nullptr ||
        out->end_vtx_indices == nullptr || out->color_flow == nullptr || out->vertices == nullptr ||
        out->vertex_ids == nullptr || out->vertex_active == nullptr || out->overflow == nullptr ||
        out->event_statuses == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!addressable_factors({in->event_capacity, in->particle_capacity, 4}, sizeof(double)) ||
        !addressable_factors({in->event_capacity, in->vertex_capacity, 4}, sizeof(double))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }

    // Pre-validate non-negative monotonic event offsets and non-empty input buffers.
    if (in->event_particle_offsets[0] < 0 || in->event_vertex_offsets[0] < 0) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    for (int64_t e = 0; e < in->n_admitted_events; ++e) {
      if (in->event_particle_offsets[e + 1] < in->event_particle_offsets[e] ||
          in->event_vertex_offsets[e + 1] < in->event_vertex_offsets[e]) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
    }
    const int64_t p_start = in->event_particle_offsets[0];
    const int64_t total_p = in->event_particle_offsets[in->n_admitted_events];
    const int64_t v_start = in->event_vertex_offsets[0];
    const int64_t total_v = in->event_vertex_offsets[in->n_admitted_events];
    if (!addressable_factors({total_p, 4}, sizeof(double)) ||
        !addressable_factors({total_v, 4}, sizeof(double))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (total_p > p_start) {
      if (in->in_particle_ids == nullptr || in->in_pdg_ids == nullptr || in->in_roles == nullptr ||
          in->in_provider_status == nullptr || in->in_momenta == nullptr ||
          in->in_rest_energies == nullptr || in->in_color_flow == nullptr ||
          in->in_prod_vtx_id == nullptr || in->in_end_vtx_id == nullptr) {
        return PHX_COMPUTE_INVALID_ARGUMENT;
      }
    }
    if (total_v > v_start) {
      if (in->in_vertex_ids == nullptr || in->in_vertex_pos == nullptr ||
          in->in_vtx_incoming_offsets == nullptr) {
        return PHX_COMPUTE_INVALID_ARGUMENT;
      }
      if (in->in_vtx_incoming_offsets[v_start] < 0) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
      for (int64_t vi = v_start; vi < total_v; ++vi) {
        if (in->in_vtx_incoming_offsets[vi + 1] < in->in_vtx_incoming_offsets[vi]) {
          return PHX_COMPUTE_INDEX_RANGE_ERROR;
        }
      }
      const int64_t inc_end = in->in_vtx_incoming_offsets[total_v];
      if (!addressable(inc_end, 1, sizeof(int64_t))) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
      if (inc_end > in->in_vtx_incoming_offsets[v_start] && in->in_vtx_incoming_ids == nullptr) {
        return PHX_COMPUTE_INVALID_ARGUMENT;
      }
    }

    const std::size_t P_cap = static_cast<std::size_t>(in->particle_capacity);
    const std::size_t V_cap = static_cast<std::size_t>(in->vertex_capacity);

    std::vector<int64_t> p_order;
    std::vector<int64_t> v_order;
    FlatHashMap<int64_t, int32_t> p_slots;
    FlatHashMap<int64_t, int32_t> v_slots;

    for (int64_t e = 0; e < in->n_admitted_events; ++e) {
      const std::size_t eu = static_cast<std::size_t>(e);
      const int64_t p_beg = in->event_particle_offsets[e];
      const int64_t p_end = in->event_particle_offsets[e + 1];
      const int64_t v_beg = in->event_vertex_offsets[e];
      const int64_t v_end = in->event_vertex_offsets[e + 1];
      const std::size_t n_p = static_cast<std::size_t>(p_end - p_beg);
      const std::size_t n_v = static_cast<std::size_t>(v_end - v_beg);

      p_order.resize(n_p);
      for (std::size_t i = 0; i < n_p; ++i)
        p_order[i] = p_beg + static_cast<int64_t>(i);
      std::stable_sort(p_order.begin(), p_order.end(), [&](int64_t a, int64_t b) {
        return in->in_particle_ids[a] < in->in_particle_ids[b];
      });

      v_order.resize(n_v);
      for (std::size_t i = 0; i < n_v; ++i)
        v_order[i] = v_beg + static_cast<int64_t>(i);
      std::stable_sort(v_order.begin(), v_order.end(), [&](int64_t a, int64_t b) {
        return in->in_vertex_ids[a] < in->in_vertex_ids[b];
      });

      const bool p_over = n_p > P_cap;
      const bool v_over = n_v > V_cap;
      const std::size_t kept_p = std::min(n_p, P_cap);
      const std::size_t kept_v = std::min(n_v, V_cap);
      if (kept_p > static_cast<std::size_t>(std::numeric_limits<int32_t>::max()) ||
          kept_v > static_cast<std::size_t>(std::numeric_limits<int32_t>::max())) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }

      p_slots.clear();
      for (std::size_t slot = 0; slot < kept_p; ++slot) {
        p_slots.emplace(in->in_particle_ids[p_order[slot]], static_cast<int32_t>(slot));
      }
      v_slots.clear();
      for (std::size_t slot = 0; slot < kept_v; ++slot) {
        v_slots.emplace(in->in_vertex_ids[v_order[slot]], static_cast<int32_t>(slot));
      }

      bool rel_over = false;
      for (std::size_t slot = 0; slot < kept_v; ++slot) {
        const int64_t vi = v_order[slot];
        const int64_t inc_cnt =
            in->in_vtx_incoming_offsets[vi + 1] - in->in_vtx_incoming_offsets[vi];
        if (inc_cnt > 2) rel_over = true;
      }

      for (std::size_t slot = 0; slot < kept_p; ++slot) {
        const std::size_t pi = static_cast<std::size_t>(p_order[slot]);
        const std::size_t dst = eu * P_cap + slot;
        out->particle_ids[dst] = in->in_particle_ids[pi];
        out->pdg_ids[dst] = in->in_pdg_ids[pi];
        out->roles[dst] = in->in_roles[pi];
        out->provider_status[dst] = in->in_provider_status[pi];
        for (std::size_t k = 0; k < 4; ++k)
          out->momenta[dst * 4 + k] = in->in_momenta[pi * 4 + k];
        out->rest_energies[dst] = in->in_rest_energies[pi];
        out->particle_active[dst] = 1;
        out->color_flow[dst * 2 + 0] = in->in_color_flow[pi * 2 + 0];
        out->color_flow[dst * 2 + 1] = in->in_color_flow[pi * 2 + 1];

        const int64_t pv_id = in->in_prod_vtx_id[pi];
        if (pv_id >= 0) {
          auto vit = v_slots.find(pv_id);
          if (vit == v_slots.end()) {
            rel_over = true;
          } else {
            const int32_t vslot = vit->second;
            out->prod_vtx_indices[dst] = vslot;
            const int64_t vi = v_order[static_cast<std::size_t>(vslot)];
            const int64_t ib = in->in_vtx_incoming_offsets[vi];
            const int64_t ie = in->in_vtx_incoming_offsets[vi + 1];
            const int64_t inc_len = ie - ib;
            int32_t inc_slots[2] = {-1, -1};
            int64_t matched = 0;
            for (int64_t k = ib; k < ie; ++k) {
              auto pit = p_slots.find(in->in_vtx_incoming_ids[k]);
              if (pit != p_slots.end()) {
                if (matched < 2) inc_slots[matched] = pit->second;
                ++matched;
              }
            }
            if (matched != inc_len || matched > 2) {
              rel_over = true;
            } else {
              for (int64_t m = 0; m < matched; ++m) {
                out->mother_indices[dst * 2 + static_cast<std::size_t>(m)] = inc_slots[m];
              }
            }
          }
        }

        const int64_t ev_id = in->in_end_vtx_id[pi];
        if (ev_id >= 0) {
          auto vit = v_slots.find(ev_id);
          if (vit == v_slots.end()) {
            rel_over = true;
          } else {
            out->end_vtx_indices[dst] = vit->second;
          }
        }
      }

      for (std::size_t slot = 0; slot < kept_v; ++slot) {
        const std::size_t vi = static_cast<std::size_t>(v_order[slot]);
        const std::size_t dst = eu * V_cap + slot;
        out->vertex_ids[dst] = in->in_vertex_ids[vi];
        for (std::size_t k = 0; k < 4; ++k)
          out->vertices[dst * 4 + k] = in->in_vertex_pos[vi * 4 + k];
        out->vertex_active[dst] = 1;
      }

      const bool any_over = p_over || v_over || rel_over;
      out->overflow[eu] = any_over ? uint8_t{1} : uint8_t{0};
      if (p_over) {
        out->event_statuses[eu] = 1;  // PARTICLE_OVERFLOW
      } else if (v_over) {
        out->event_statuses[eu] = 2;  // VERTEX_OVERFLOW
      } else if (rel_over) {
        out->event_statuses[eu] = 3;  // RELATION_OVERFLOW
      } else {
        out->event_statuses[eu] = 0;  // ADMITTED
      }
    }
    return PHX_COMPUTE_OK;
  });
}

}  // extern "C"
