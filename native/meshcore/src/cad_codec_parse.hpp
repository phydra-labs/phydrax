// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Shared zero-copy Span slice, strict ASCII integer/binary64 parsing, and CSR
// reference-graph extraction helpers for STEP and IGES codecs.
#pragma once

#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#if defined(__APPLE__)
#include <xlocale.h>
#else
#include <locale.h>
#endif

#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L &&                    \
    (!defined(__APPLE__) || (defined(__ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__) && \
                             __ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__ >= 260000))
#define PHX_MC_CODEC_HAS_DOUBLE_FROM_CHARS 1
#else
#define PHX_MC_CODEC_HAS_DOUBLE_FROM_CHARS 0
#endif

namespace phx::mc::codec {

// Byte slice [offset, offset + length) into a caller-owned or document-owned
// contiguous ASCII buffer.
struct Span {
  uint32_t offset = 0;
  uint32_t length = 0;

  constexpr bool empty() const noexcept { return length == 0; }

  std::string_view slice(const char* buffer) const noexcept {
    if (length == 0 || buffer == nullptr) {
      return {};
    }
    return std::string_view(buffer + offset, length);
  }
};
static_assert(std::is_trivially_copyable_v<Span>);

namespace detail {

constexpr bool is_ascii_space(unsigned char c) noexcept {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
}

constexpr bool is_ascii_digit(unsigned char c) noexcept { return c >= '0' && c <= '9'; }

inline bool parse_int64_strict(const char* first, const char* last, int64_t& out) noexcept {
  if (first >= last) {
    return false;
  }
  if (*first == '+') {
    ++first;
    if (first >= last || *first == '-') {
      return false;
    }
  }
  int64_t value = 0;
  const auto res = std::from_chars(first, last, value);
  if (res.ec != std::errc() || res.ptr != last) {
    return false;
  }
  out = value;
  return true;
}

inline bool parse_int64_strict(std::string_view sv, int64_t& out) noexcept {
  if (sv.empty()) {
    return false;
  }
  return parse_int64_strict(sv.data(), sv.data() + sv.size(), out);
}

inline bool parse_double_fallback(const char* first, const char* last, double& out) {
  const std::size_t len = static_cast<std::size_t>(last - first);
  if (len == 0) {
    return false;
  }
  char stack_buf[128];
  std::string heap_buf;
  const char* cstr = nullptr;
  if (len < sizeof(stack_buf)) {
    std::memcpy(stack_buf, first, len);
    stack_buf[len] = '\0';
    cstr = stack_buf;
  } else {
    heap_buf.assign(first, len);
    cstr = heap_buf.c_str();
  }
  char* end = nullptr;
  errno = 0;
#if defined(_WIN32)
  static _locale_t c_loc = _create_locale(LC_NUMERIC, "C");
  const double value = (c_loc != nullptr) ? _strtod_l(cstr, &end, c_loc) : std::strtod(cstr, &end);
#elif defined(__APPLE__) || defined(__unix__) || defined(__linux__) || defined(_POSIX_VERSION)
  static locale_t c_loc = newlocale(LC_NUMERIC_MASK, "C", static_cast<locale_t>(nullptr));
  const double value = (c_loc != nullptr) ? strtod_l(cstr, &end, c_loc) : std::strtod(cstr, &end);
#else
  const double value = std::strtod(cstr, &end);
#endif
  if (end != cstr + len || !std::isfinite(value)) {
    return false;
  }
  out = value;
  return true;
}

// Clinger (1990) single-rounding exact IEEE-754 binary64 fast path:
// mantissa <= 2^53 - 1 and |exp10| <= 22 are both exact in binary64, so one
// multiply or divide produces the exact correctly-rounded binary64 value.
inline bool try_parse_double_clinger(const char* first, const char* last, double& out) noexcept {
  static constexpr double kPow10[23] = {1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,
                                        1e8,  1e9,  1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
                                        1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};
  const char* p = first;
  bool neg = false;
  if (p < last && *p == '-') {
    neg = true;
    ++p;
  }
  uint64_t mantissa = 0;
  int sig_digits = 0;
  int frac_digits = 0;
  bool seen_dot = false;
  while (p < last) {
    const unsigned char c = static_cast<unsigned char>(*p);
    if (is_ascii_digit(c)) {
      const uint32_t d = static_cast<uint32_t>(c - '0');
      if (mantissa != 0 || d != 0) {
        if (sig_digits >= 15) {
          return false;
        }
        mantissa = mantissa * 10ULL + d;
        ++sig_digits;
      }
      if (seen_dot) {
        if (frac_digits >= 1000) {
          return false;
        }
        ++frac_digits;
      }
      ++p;
    } else if (c == '.' && !seen_dot) {
      seen_dot = true;
      ++p;
    } else {
      break;
    }
  }
  int exp10 = -frac_digits;
  if (p < last && (*p == 'E' || *p == 'e')) {
    ++p;
    bool exp_neg = false;
    if (p < last && (*p == '+' || *p == '-')) {
      exp_neg = (*p == '-');
      ++p;
    }
    int exp_val = 0;
    while (p < last && is_ascii_digit(static_cast<unsigned char>(*p))) {
      if (exp_val >= 1000) {
        return false;
      }
      exp_val = exp_val * 10 + static_cast<int>(*p - '0');
      ++p;
    }
    exp10 += exp_neg ? -exp_val : exp_val;
  }
  if (p != last) {
    return false;
  }
  if (mantissa == 0) {
    out = neg ? -0.0 : 0.0;
    return true;
  }
  if (exp10 < -22 || exp10 > 22) {
    return false;
  }
  double val = static_cast<double>(mantissa);
  if (exp10 > 0) {
    val *= kPow10[exp10];
  } else if (exp10 < 0) {
    val /= kPow10[-exp10];
  }
  out = neg ? -val : val;
  return true;
}

inline bool parse_double_strict_ascii(const char* first, const char* last, double& out) {
  if (first >= last) {
    return false;
  }
  if (*first == '+') {
    ++first;
    if (first >= last || *first == '-') {
      return false;
    }
  }
#if PHX_MC_CODEC_HAS_DOUBLE_FROM_CHARS
  double value = 0.0;
  const auto res = std::from_chars(first, last, value);
  if (res.ec == std::errc() && res.ptr == last) {
    if (!std::isfinite(value)) {
      return false;
    }
    out = value;
    return true;
  }
  if (res.ec == std::errc::result_out_of_range && res.ptr == last) {
    return parse_double_fallback(first, last, out);
  }
  return false;
#else
  if (try_parse_double_clinger(first, last, out)) {
    return true;
  }
  return parse_double_fallback(first, last, out);
#endif
}

template <class IdType, class RowIdFn, class CollectRowFn>
void extract_reference_graph_csr(uint32_t n, const std::vector<uint32_t>& cached_offsets,
                                 const std::vector<uint32_t>& cached_target_rows,
                                 std::vector<uint32_t>& out_offsets,
                                 std::vector<uint32_t>& out_target_rows,
                                 std::vector<IdType>& out_target_ids, RowIdFn&& row_id_fn,
                                 CollectRowFn&& collect_row_fn) {
  if (cached_offsets.size() == static_cast<std::size_t>(n) + 1U) {
    out_offsets = cached_offsets;
    out_target_rows = cached_target_rows;
    out_target_ids.resize(cached_target_rows.size());
    for (std::size_t i = 0; i < cached_target_rows.size(); ++i) {
      const uint32_t row = cached_target_rows[i];
      out_target_ids[i] = (row < n) ? row_id_fn(row) : static_cast<IdType>(0);
    }
    return;
  }
  out_offsets.assign(static_cast<std::size_t>(n) + 1U, 0U);
  for (uint32_t row = 0; row < n; ++row) {
    out_offsets[row] = static_cast<uint32_t>(out_target_ids.size());
    collect_row_fn(row);
  }
  out_offsets[n] = static_cast<uint32_t>(out_target_ids.size());
}

}  // namespace detail

}  // namespace phx::mc::codec
