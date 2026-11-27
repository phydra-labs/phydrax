// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#include "iges_codec.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unordered_set>
#include <utility>

#if defined(__APPLE__)
#include <xlocale.h>
#else
#include <locale.h>
#endif

#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L && \
    (!defined(__APPLE__) ||                                          \
     (defined(__ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__) &&      \
      __ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__ >= 260000))
#define PHX_MC_IGES_HAS_DOUBLE_FROM_CHARS 1
#else
#define PHX_MC_IGES_HAS_DOUBLE_FROM_CHARS 0
#endif

namespace phx::mc::codec {
namespace {

inline constexpr uint32_t kIgesInvalidRow = std::numeric_limits<uint32_t>::max();

constexpr bool is_ascii_space(unsigned char c) noexcept {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
}

constexpr bool is_ascii_digit(unsigned char c) noexcept {
  return c >= '0' && c <= '9';
}

std::string_view trim_spaces(std::string_view sv) noexcept {
  std::size_t b = 0;
  std::size_t e = sv.size();
  while (b < e && is_ascii_space(static_cast<unsigned char>(sv[b]))) {
    ++b;
  }
  while (e > b && is_ascii_space(static_cast<unsigned char>(sv[e - 1]))) {
    --e;
  }
  return sv.substr(b, e - b);
}

bool parse_int64_strict(std::string_view sv, int64_t& out) noexcept {
  if (sv.empty()) {
    return false;
  }
  const char* first = sv.data();
  const char* last = first + sv.size();
  if (*first == '+') {
    ++first;
    if (first >= last || *first == '-') {
      return false;
    }
  }
  int64_t val = 0;
  const auto res = std::from_chars(first, last, val);
  if (res.ec != std::errc() || res.ptr != last) {
    return false;
  }
  out = val;
  return true;
}

bool parse_int32_field(std::string_view field, int32_t& out, bool has_default,
                       int32_t default_value) noexcept {
  const std::string_view trimmed = trim_spaces(field);
  if (trimmed.empty()) {
    if (has_default) {
      out = default_value;
      return true;
    }
    return false;
  }
  int64_t val = 0;
  if (!parse_int64_strict(trimmed, val)) {
    return false;
  }
  if (val < static_cast<int64_t>(std::numeric_limits<int32_t>::min()) ||
      val > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    return false;
  }
  out = static_cast<int32_t>(val);
  return true;
}

bool parse_uint32_digits(std::string_view field, uint32_t& out) noexcept {
  const std::string_view trimmed = trim_spaces(field);
  if (trimmed.empty()) {
    return false;
  }
  for (char c : trimmed) {
    if (!is_ascii_digit(static_cast<unsigned char>(c))) {
      return false;
    }
  }
  uint32_t val = 0;
  const auto res = std::from_chars(trimmed.data(), trimmed.data() + trimmed.size(), val);
  if (res.ec != std::errc() || res.ptr != trimmed.data() + trimmed.size()) {
    return false;
  }
  out = val;
  return true;
}

bool parse_double_fallback(const char* first, const char* last, double& out) {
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
  static const _locale_t c_loc = _create_locale(LC_NUMERIC, "C");
  const double value = (c_loc != nullptr) ? _strtod_l(cstr, &end, c_loc)
                                          : std::strtod(cstr, &end);
#elif defined(__APPLE__) || defined(__unix__) || defined(__linux__) || defined(_POSIX_VERSION)
  static const locale_t c_loc = newlocale(LC_NUMERIC_MASK, "C", static_cast<locale_t>(0));
  const double value = (c_loc != nullptr) ? strtod_l(cstr, &end, c_loc)
                                          : std::strtod(cstr, &end);
#else
  const double value = std::strtod(cstr, &end);
#endif
  if (end != cstr + len || !std::isfinite(value)) {
    return false;
  }
  out = value;
  return true;
}

bool try_parse_double_clinger(const char* first, const char* last, double& out) noexcept {
  static constexpr double kPow10[23] = {
      1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
      1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};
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

bool parse_double_normalized(const char* first, const char* last, double& out) {
  if (first >= last) {
    return false;
  }
  if (*first == '+') {
    ++first;
    if (first >= last || *first == '-') {
      return false;
    }
  }
#if PHX_MC_IGES_HAS_DOUBLE_FROM_CHARS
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

enum class NumericClassify : uint8_t {
  kNotNumeric,
  kInt,
  kReal,
  kMalformedNumeric,
};

// Classify and parse a trimmed non-Hollerith IGES token (handling Fortran D/d).
NumericClassify classify_and_parse_token(std::string_view tok, int64_t& out_int,
                                         double& out_real) {
  if (tok.empty()) {
    return NumericClassify::kNotNumeric;
  }
  std::size_t pos = 0;
  const std::size_t n = tok.size();
  if (tok[pos] == '+' || tok[pos] == '-') {
    ++pos;
  }
  const std::size_t int_start = pos;
  while (pos < n && is_ascii_digit(static_cast<unsigned char>(tok[pos]))) {
    ++pos;
  }
  const bool has_int_digits = (pos > int_start);
  bool has_dot = false;
  bool has_frac_digits = false;
  if (pos < n && tok[pos] == '.') {
    has_dot = true;
    ++pos;
    const std::size_t frac_start = pos;
    while (pos < n && is_ascii_digit(static_cast<unsigned char>(tok[pos]))) {
      ++pos;
    }
    has_frac_digits = (pos > frac_start);
  }
  if (!has_int_digits && !has_frac_digits) {
    return NumericClassify::kNotNumeric;
  }
  bool has_exp = false;
  std::size_t exp_pos = n;
  if (pos < n && (tok[pos] == 'E' || tok[pos] == 'e' || tok[pos] == 'D' || tok[pos] == 'd')) {
    has_exp = true;
    exp_pos = pos;
    ++pos;
    if (pos < n && (tok[pos] == '+' || tok[pos] == '-')) {
      ++pos;
    }
    const std::size_t exp_digits_start = pos;
    while (pos < n && is_ascii_digit(static_cast<unsigned char>(tok[pos]))) {
      ++pos;
    }
    if (pos == exp_digits_start) {
      return NumericClassify::kMalformedNumeric;
    }
  }
  if (pos != n) {
    return NumericClassify::kNotNumeric;
  }

  if (!has_dot && !has_exp) {
    if (!parse_int64_strict(tok, out_int)) {
      return NumericClassify::kMalformedNumeric;
    }
    out_real = static_cast<double>(out_int);
    return NumericClassify::kInt;
  }

  // Real number: replace Fortran D/d with E in a stack buffer if needed.
  if (has_exp && (tok[exp_pos] == 'D' || tok[exp_pos] == 'd')) {
    char stack_buf[128];
    std::string heap_buf;
    char* buf = nullptr;
    if (n < sizeof(stack_buf)) {
      std::memcpy(stack_buf, tok.data(), n);
      buf = stack_buf;
    } else {
      heap_buf.assign(tok.data(), n);
      buf = heap_buf.data();
    }
    buf[exp_pos] = 'E';
    if (!parse_double_normalized(buf, buf + n, out_real)) {
      return NumericClassify::kMalformedNumeric;
    }
    return NumericClassify::kReal;
  }

  if (!parse_double_normalized(tok.data(), tok.data() + n, out_real)) {
    return NumericClassify::kMalformedNumeric;
  }
  return NumericClassify::kReal;
}

int section_rank(char letter) noexcept {
  switch (letter) {
    case 'S':
      return 0;
    case 'G':
      return 1;
    case 'D':
      return 2;
    case 'P':
      return 3;
    case 'T':
      return 4;
    default:
      return -1;
  }
}

// Split free-format IGES parameters from doc.param_arena[base .. base + len)
// until record_delimiter, pushing parsed IgesParam records into doc.params.
bool split_iges_parameters(IgesDocument& doc, uint32_t base, uint32_t len,
                           char param_delim, char record_delim, int32_t de_pointer,
                           uint32_t line_hint, IgesParseError& error) {
  const char* arena = doc.param_arena.data();
  uint32_t pos = 0;

  while (true) {
    while (pos < len && arena[base + pos] == ' ') {
      ++pos;
    }
    const uint32_t start = pos;
    while (pos < len && is_ascii_digit(static_cast<unsigned char>(arena[base + pos]))) {
      ++pos;
    }

    IgesParam param{};
    if (pos < len && pos > start && arena[base + pos] == 'H') {
      uint64_t count = 0;
      const auto res = std::from_chars(arena + base + start, arena + base + pos, count);
      const uint32_t value_start = pos + 1U;
      if (res.ec != std::errc() || count > static_cast<uint64_t>(len - value_start)) {
        error.kind = IgesErrorKind::kTruncatedHollerith;
        error.de_pointer = de_pointer;
        error.line_number = line_hint;
        error.message = "IGES Hollerith string length exceeds available record payload.";
        return false;
      }
      const uint32_t count32 = static_cast<uint32_t>(count);
      param.kind = IgesParamKind::kString;
      param.raw_span = Span{base + value_start, count32};
      pos = value_start + count32;
      while (pos < len && arena[base + pos] == ' ') {
        ++pos;
      }
    } else {
      pos = start;
      while (pos < len && arena[base + pos] != param_delim &&
             arena[base + pos] != record_delim) {
        ++pos;
      }
      uint32_t tok_start = start;
      uint32_t tok_end = pos;
      while (tok_start < tok_end &&
             is_ascii_space(static_cast<unsigned char>(arena[base + tok_start]))) {
        ++tok_start;
      }
      while (tok_end > tok_start &&
             is_ascii_space(static_cast<unsigned char>(arena[base + tok_end - 1U]))) {
        --tok_end;
      }
      if (tok_start == tok_end) {
        param.kind = IgesParamKind::kEmpty;
        param.raw_span = Span{base + tok_start, 0U};
      } else {
        const Span span{base + tok_start, tok_end - tok_start};
        const std::string_view sv = span.slice(arena);
        int64_t iv = 0;
        double rv = 0.0;
        switch (classify_and_parse_token(sv, iv, rv)) {
          case NumericClassify::kInt:
            param.kind = IgesParamKind::kInt;
            param.int_val = iv;
            param.real_val = rv;
            param.raw_span = span;
            break;
          case NumericClassify::kReal:
            param.kind = IgesParamKind::kReal;
            param.real_val = rv;
            param.raw_span = span;
            break;
          case NumericClassify::kNotNumeric:
            param.kind = IgesParamKind::kString;
            param.raw_span = span;
            break;
          case NumericClassify::kMalformedNumeric:
            error.kind = IgesErrorKind::kMalformedNumber;
            error.de_pointer = de_pointer;
            error.line_number = line_hint;
            error.message = "Malformed or non-finite numeric parameter in IGES record.";
            return false;
        }
      }
    }

    doc.params.push_back(param);

    if (pos >= len) {
      error.kind = IgesErrorKind::kUnterminatedRecord;
      error.de_pointer = de_pointer;
      error.line_number = line_hint;
      error.message = "IGES parameter record is missing its terminating record delimiter.";
      return false;
    }
    const char delim = arena[base + pos];
    ++pos;
    if (delim == record_delim) {
      return true;
    }
    if (delim != param_delim) {
      error.kind = IgesErrorKind::kInvalidDelimiter;
      error.de_pointer = de_pointer;
      error.line_number = line_hint;
      error.message = "Unexpected delimiter character in IGES parameter record.";
      return false;
    }
  }
}

bool get_param_int(const IgesDocument& doc, const IgesEntry& entry, uint32_t idx,
                   int64_t& out, bool has_default, int64_t default_val,
                   IgesParseError& error) {
  if (idx >= entry.param_count) {
    if (has_default) {
      out = default_val;
      return true;
    }
    error.kind = IgesErrorKind::kMalformedParameterData;
    error.de_pointer = entry.de_pointer;
    error.message = "Missing required integer parameter in IGES entity D" +
                    std::to_string(entry.de_pointer) + ".";
    return false;
  }
  const IgesParam& p = doc.params[entry.param_offset + idx];
  if (p.kind == IgesParamKind::kEmpty) {
    if (has_default) {
      out = default_val;
      return true;
    }
    error.kind = IgesErrorKind::kMalformedParameterData;
    error.de_pointer = entry.de_pointer;
    error.message = "Empty required integer parameter in IGES entity D" +
                    std::to_string(entry.de_pointer) + ".";
    return false;
  }
  if (p.kind != IgesParamKind::kInt) {
    error.kind = IgesErrorKind::kMalformedParameterData;
    error.de_pointer = entry.de_pointer;
    error.message = "Expected integer parameter in IGES entity D" +
                    std::to_string(entry.de_pointer) + ".";
    return false;
  }
  out = p.int_val;
  return true;
}

bool get_param_count(const IgesDocument& doc, const IgesEntry& entry, uint32_t idx,
                     uint32_t& out, IgesParseError& error) {
  int64_t raw = 0;
  if (!get_param_int(doc, entry, idx, raw, false, 0, error)) {
    return false;
  }
  if (raw < 0 || static_cast<uint64_t>(raw) > static_cast<uint64_t>(entry.param_count)) {
    error.kind = IgesErrorKind::kMalformedParameterData;
    error.de_pointer = entry.de_pointer;
    error.message = "Invalid parameter count in IGES entity D" +
                    std::to_string(entry.de_pointer) + ".";
    return false;
  }
  out = static_cast<uint32_t>(raw);
  return true;
}

uint32_t de_to_row(const IgesDocument& doc, int32_t de_pointer) noexcept {
  if (de_pointer <= 0 || (de_pointer & 1) == 0) {
    return kIgesInvalidRow;
  }
  const uint32_t row = static_cast<uint32_t>((de_pointer - 1) / 2);
  return (row < doc.entries.size()) ? row : kIgesInvalidRow;
}

void push_unique_de(const IgesDocument& doc, uint32_t gen,
                    std::vector<uint32_t>& seen_gen,
                    std::unordered_set<int32_t>& dangling_seen,
                    std::vector<uint32_t>& out_rows,
                    std::vector<int32_t>& out_des, int64_t ptr) {
  int32_t de = -1;
  if (ptr >= static_cast<int64_t>(std::numeric_limits<int32_t>::min()) &&
      ptr <= static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    de = static_cast<int32_t>(ptr);
  }
  const uint32_t target_row = de_to_row(doc, de);
  if (target_row != kIgesInvalidRow) {
    if (seen_gen[target_row] != gen) {
      seen_gen[target_row] = gen;
      out_rows.push_back(target_row);
      out_des.push_back(de);
    }
  } else if (dangling_seen.insert(de).second) {
    out_rows.push_back(kIgesInvalidRow);
    out_des.push_back(de);
  }
}

// Collect all outgoing DE pointer references for one IGES entry (DE header
// transform/structure/color pointers + entity-type-specific PD pointers) in
// O(1) deduplication per valid or dangling reference.
bool collect_entry_refs(const IgesDocument& doc, const IgesEntry& entry,
                        uint32_t gen, std::vector<uint32_t>& seen_gen,
                        std::unordered_set<int32_t>& dangling_seen,
                        std::vector<uint32_t>& out_rows,
                        std::vector<int32_t>& out_des, IgesParseError& error) {
  dangling_seen.clear();

  // DE header pointers: transformation matrix, negated structure pointer, and
  // negated color number (Type 314 Color Definition DE pointer).
  if (entry.transform_ptr != 0) {
    push_unique_de(doc, gen, seen_gen, dangling_seen, out_rows, out_des,
                   entry.transform_ptr);
  }
  if (entry.structure_ptr < 0) {
    const int64_t target = -static_cast<int64_t>(entry.structure_ptr);
    push_unique_de(doc, gen, seen_gen, dangling_seen, out_rows, out_des, target);
  }
  if (entry.color_number < 0) {
    const int64_t target = -static_cast<int64_t>(entry.color_number);
    push_unique_de(doc, gen, seen_gen, dangling_seen, out_rows, out_des, target);
  }

  auto checked_idx = [&](uint64_t idx, uint32_t& out_idx) -> bool {
    if (idx >= static_cast<uint64_t>(entry.param_count)) {
      error.kind = IgesErrorKind::kMalformedParameterData;
      error.de_pointer = entry.de_pointer;
      error.message = "Missing required integer parameter in IGES entity D" +
                      std::to_string(entry.de_pointer) + ".";
      return false;
    }
    out_idx = static_cast<uint32_t>(idx);
    return true;
  };

  auto add_req_ptr = [&](uint64_t idx64) -> bool {
    uint32_t idx = 0U;
    if (!checked_idx(idx64, idx)) {
      return false;
    }
    int64_t ptr = 0;
    if (!get_param_int(doc, entry, idx, ptr, false, 0, error)) {
      return false;
    }
    push_unique_de(doc, gen, seen_gen, dangling_seen, out_rows, out_des, ptr);
    return true;
  };

  auto add_opt_ptr = [&](uint64_t idx64) -> bool {
    if (idx64 >= static_cast<uint64_t>(entry.param_count)) {
      return true;
    }
    int64_t ptr = 0;
    if (!get_param_int(doc, entry, static_cast<uint32_t>(idx64), ptr, true, 0, error)) {
      return false;
    }
    if (ptr != 0) {
      push_unique_de(doc, gen, seen_gen, dangling_seen, out_rows, out_des, ptr);
    }
    return true;
  };

  auto get_count64 = [&](uint64_t idx64, uint32_t& out_count) -> bool {
    uint32_t idx = 0U;
    if (!checked_idx(idx64, idx)) {
      return false;
    }
    return get_param_count(doc, entry, idx, out_count, error);
  };

  switch (entry.entity_type) {
    case 102: {  // Composite Curve: P0 = N, P1..PN = curve DEs
      uint32_t n = 0;
      if (!get_count64(0U, n)) {
        return false;
      }
      for (uint64_t k = 0; k < n; ++k) {
        if (!add_req_ptr(1ULL + k)) {
          return false;
        }
      }
      break;
    }
    case 108: {  // Plane: P4 = optional bounding curve DE
      if (entry.param_count > 4U && !add_opt_ptr(4U)) {
        return false;
      }
      break;
    }
    case 118: {  // Ruled Surface: P0 = curve 1 DE, P1 = curve 2 DE
      if (!add_req_ptr(0U) || !add_req_ptr(1U)) {
        return false;
      }
      break;
    }
    case 120: {  // Surface of Revolution: P0 = axis line DE, P1 = generatrix DE
      if (!add_req_ptr(0U) || !add_req_ptr(1U)) {
        return false;
      }
      break;
    }
    case 122: {  // Tabulated Cylinder: P0 = directrix curve DE
      if (!add_req_ptr(0U)) {
        return false;
      }
      break;
    }
    case 130: {  // Offset Curve: P0 = base curve DE, P1 = flag, P2 = function curve DE (flag 2/3)
      if (!add_req_ptr(0U)) {
        return false;
      }
      int64_t flag = 0;
      if (!get_param_int(doc, entry, 1U, flag, false, 0, error)) {
        return false;
      }
      if (flag == 2 || flag == 3) {
        if (!add_req_ptr(2U)) {
          return false;
        }
      }
      break;
    }
    case 140: {  // Offset Surface: P4 = base surface DE
      if (!add_req_ptr(4U)) {
        return false;
      }
      break;
    }
    case 141: {  // Boundary Entity: P2 = surface DE, P3 = N, loops of (crv, sense, k, pcrvs...)
      if (!add_opt_ptr(2U)) {
        return false;
      }
      uint32_t n = 0;
      if (!get_count64(3U, n)) {
        return false;
      }
      uint64_t pos = 4ULL;
      for (uint32_t i = 0; i < n; ++i) {
        if (!add_req_ptr(pos)) {
          return false;
        }
        uint32_t k = 0;
        if (!get_count64(pos + 2ULL, k)) {
          return false;
        }
        for (uint64_t j = 0; j < k; ++j) {
          if (!add_req_ptr(pos + 3ULL + j)) {
            return false;
          }
        }
        pos += 3ULL + static_cast<uint64_t>(k);
      }
      break;
    }
    case 142: {  // Curve on Parametric Surface: P1 = surf DE, P2 = pcurve DE, P3 = mcurve DE
      if (!add_opt_ptr(1U) || !add_opt_ptr(2U) || !add_opt_ptr(3U)) {
        return false;
      }
      break;
    }
    case 143: {  // Bounded Surface: P1 = surf DE, P2 = N, P3.. = boundary 141 DEs
      if (!add_req_ptr(1U)) {
        return false;
      }
      uint32_t n = 0;
      if (!get_count64(2U, n)) {
        return false;
      }
      for (uint64_t k = 0; k < n; ++k) {
        if (!add_req_ptr(3ULL + k)) {
          return false;
        }
      }
      break;
    }
    case 144: {  // Trimmed Parametric Surface: P0 = surf, P1 = N1, P2 = N2, P3 = outer, P4.. = inner
      if (!add_req_ptr(0U)) {
        return false;
      }
      int64_t n1 = 0;
      if (!get_param_int(doc, entry, 1U, n1, false, 0, error)) {
        return false;
      }
      uint32_t n2 = 0;
      if (!get_count64(2U, n2)) {
        return false;
      }
      if (n1 != 0) {
        if (!add_req_ptr(3U)) {
          return false;
        }
      }
      for (uint64_t k = 0; k < n2; ++k) {
        if (!add_req_ptr(4ULL + k)) {
          return false;
        }
      }
      break;
    }
    case 186: {  // Manifold Solid B-Rep: P0 = outer shell, P2 = void count, P3+2k = void shell
      if (!add_req_ptr(0U)) {
        return false;
      }
      uint32_t voids = 0;
      if (!get_count64(2U, voids)) {
        return false;
      }
      for (uint64_t k = 0; k < voids; ++k) {
        if (!add_req_ptr(3ULL + 2ULL * k)) {
          return false;
        }
      }
      break;
    }
    case 190: {  // Plane Surface: P0 = point, P1 = normal dir; Form 1 adds P2 = ref dir
      if (!add_req_ptr(0U) || !add_req_ptr(1U)) {
        return false;
      }
      if (entry.form == 1 && !add_opt_ptr(2U)) {
        return false;
      }
      break;
    }
    case 192: {  // Right Circular Cylindrical Surface: P0 = pt, P1 = axis; Form 1 adds P3 = ref dir
      if (!add_req_ptr(0U) || !add_req_ptr(1U)) {
        return false;
      }
      if (entry.form == 1 && !add_opt_ptr(3U)) {
        return false;
      }
      break;
    }
    case 194: {  // Right Circular Conical Surface: P0 = pt, P1 = axis; Form 1 adds P4 = ref dir
      if (!add_req_ptr(0U) || !add_req_ptr(1U)) {
        return false;
      }
      if (entry.form == 1 && !add_opt_ptr(4U)) {
        return false;
      }
      break;
    }
    case 196: {  // Spherical Surface: P0 = center pt; Form 1 adds P2 = axis dir, P3 = ref dir
      if (!add_req_ptr(0U)) {
        return false;
      }
      if (entry.form == 1 && (!add_opt_ptr(2U) || !add_opt_ptr(3U))) {
        return false;
      }
      break;
    }
    case 198: {  // Toroidal Surface: P0 = center pt, P1 = axis dir; Form 1 adds P4 = ref dir
      if (!add_req_ptr(0U) || !add_req_ptr(1U)) {
        return false;
      }
      if (entry.form == 1 && !add_opt_ptr(4U)) {
        return false;
      }
      break;
    }
    case 308: {  // Subfigure Definition: P2 = N, P3.. = child DEs
      uint32_t n = 0;
      if (!get_count64(2U, n)) {
        return false;
      }
      for (uint64_t k = 0; k < n; ++k) {
        if (!add_req_ptr(3ULL + k)) {
          return false;
        }
      }
      break;
    }
    case 402: {  // Associativity Instance: Forms 1/7/14/15 (Groups): P0 = N, P1..PN = member DEs
      if (entry.form == 1 || entry.form == 7 || entry.form == 14 || entry.form == 15) {
        uint32_t n = 0;
        if (!get_count64(0U, n)) {
          return false;
        }
        for (uint64_t k = 0; k < n; ++k) {
          if (!add_req_ptr(1ULL + k)) {
            return false;
          }
        }
      } else if (entry.form == 9) {  // Single Parent: P0 = NP (1), P1 = NC, P2 = parent, P3.. = children
        uint32_t np = 0;
        uint32_t nc = 0;
        if (!get_count64(0U, np) || !get_count64(1U, nc)) {
          return false;
        }
        for (uint64_t k = 0; k < static_cast<uint64_t>(np) + static_cast<uint64_t>(nc); ++k) {
          if (!add_req_ptr(2ULL + k)) {
            return false;
          }
        }
      }
      break;
    }
    case 408: {  // Singular Subfigure Instance: P0 = 308 definition DE
      if (!add_req_ptr(0U)) {
        return false;
      }
      break;
    }
    case 504: {  // Edge List: P0 = N, per edge: (curve DE, start 502 DE, idx, end 502 DE, idx)
      uint32_t n = 0;
      if (!get_count64(0U, n)) {
        return false;
      }
      for (uint64_t k = 0; k < n; ++k) {
        const uint64_t base = 1ULL + 5ULL * k;
        if (!add_req_ptr(base) || !add_req_ptr(base + 1ULL) || !add_req_ptr(base + 3ULL)) {
          return false;
        }
      }
      break;
    }
    case 508: {  // Loop: P0 = N, per tuple: (kind, list DE, idx, orient, K, [iso, pcurve DE]...)
      uint32_t n = 0;
      if (!get_count64(0U, n)) {
        return false;
      }
      uint64_t pos = 1ULL;
      for (uint32_t k = 0; k < n; ++k) {
        if (!add_req_ptr(pos + 1ULL)) {
          return false;
        }
        uint32_t curves = 0;
        if (!get_count64(pos + 4ULL, curves)) {
          return false;
        }
        for (uint64_t c = 0; c < curves; ++c) {
          if (!add_req_ptr(pos + 6ULL + 2ULL * c)) {
            return false;
          }
        }
        pos += 5ULL + 2ULL * static_cast<uint64_t>(curves);
      }
      break;
    }
    case 510: {  // Face: P0 = surface DE, P1 = N loops, P3.. = loop 508 DEs
      if (!add_req_ptr(0U)) {
        return false;
      }
      uint32_t n = 0;
      if (!get_count64(1U, n)) {
        return false;
      }
      for (uint64_t k = 0; k < n; ++k) {
        if (!add_req_ptr(3ULL + k)) {
          return false;
        }
      }
      break;
    }
    case 514: {  // Shell: P0 = N faces, P1+2k = face 510 DE
      uint32_t n = 0;
      if (!get_count64(0U, n)) {
        return false;
      }
      for (uint64_t k = 0; k < n; ++k) {
        if (!add_req_ptr(1ULL + 2ULL * k)) {
          return false;
        }
      }
      break;
    }
    default:
      break;
  }

  return true;
}

bool validate_iges_graph(IgesDocument& doc, IgesParseError& error) {
  const uint32_t n = static_cast<uint32_t>(doc.entries.size());
  doc.ref_offsets.assign(static_cast<std::size_t>(n) + 1U, 0U);
  doc.ref_target_rows.clear();
  doc.ref_target_rows.reserve(static_cast<std::size_t>(n) * 2U);

  std::vector<int32_t> all_target_des;
  all_target_des.reserve(static_cast<std::size_t>(n) * 2U);
  std::vector<uint32_t> seen_gen(n, 0U);
  std::unordered_set<int32_t> dangling_seen;

  for (uint32_t row = 0; row < n; ++row) {
    doc.ref_offsets[row] = static_cast<uint32_t>(doc.ref_target_rows.size());
    if (!collect_entry_refs(doc, doc.entries[row], row + 1U, seen_gen, dangling_seen,
                            doc.ref_target_rows, all_target_des, error)) {
      return false;
    }
  }
  doc.ref_offsets[n] = static_cast<uint32_t>(doc.ref_target_rows.size());

  // Iterative 3-color DFS in deterministic ascending DE order (row 0 .. n-1).
  std::vector<uint8_t> state(n, 0U);
  struct DfsFrame {
    uint32_t row;
    uint32_t edge_cursor;
  };
  std::vector<DfsFrame> stack;
  stack.reserve(128);

  for (uint32_t root = 0; root < n; ++root) {
    if (state[root] == 2U) {
      continue;
    }
    state[root] = 1U;
    stack.push_back(DfsFrame{root, doc.ref_offsets[root]});

    while (!stack.empty()) {
      DfsFrame& top = stack.back();
      const uint32_t edge_end = doc.ref_offsets[top.row + 1U];
      if (top.edge_cursor < edge_end) {
        const uint32_t edge_idx = top.edge_cursor++;
        const uint32_t target_row = doc.ref_target_rows[edge_idx];
        const int32_t target_de = all_target_des[edge_idx];

        if (target_row == kIgesInvalidRow) {
          error.kind = IgesErrorKind::kDanglingReference;
          error.de_pointer = target_de;
          error.ref_chain.clear();
          error.ref_chain.reserve(stack.size() + 1U);
          for (const DfsFrame& f : stack) {
            error.ref_chain.push_back(doc.entries[f.row].de_pointer);
          }
          error.ref_chain.push_back(target_de);
          error.message = "Dangling IGES directory pointer D" + std::to_string(target_de) + ".";
          return false;
        }

        if (state[target_row] == 1U) {
          error.kind = IgesErrorKind::kCyclicReference;
          error.de_pointer = target_de;
          error.ref_chain.clear();
          std::size_t cycle_start = 0;
          while (cycle_start < stack.size() && stack[cycle_start].row != target_row) {
            ++cycle_start;
          }
          error.ref_chain.reserve((stack.size() - cycle_start) + 1U);
          for (std::size_t k = cycle_start; k < stack.size(); ++k) {
            error.ref_chain.push_back(doc.entries[stack[k].row].de_pointer);
          }
          error.ref_chain.push_back(target_de);
          error.message = "Cyclic IGES reference involving D" + std::to_string(target_de) + ".";
          return false;
        }

        if (state[target_row] == 0U) {
          state[target_row] = 1U;
          stack.push_back(DfsFrame{target_row, doc.ref_offsets[target_row]});
        }
        continue;
      }

      state[top.row] = 2U;
      stack.pop_back();
    }
  }
  return true;
}

}  // namespace

void IgesDocument::clear() {
  param_arena.clear();
  global = IgesGlobalInfo{};
  entries.clear();
  params.clear();
  start_line_count = 0;
  global_line_count = 0;
  directory_line_count = 0;
  parameter_line_count = 0;
  terminate_line_count = 0;
  ref_offsets.clear();
  ref_target_rows.clear();
}

bool parse_iges(const char* data, int64_t length, IgesDocument& out, IgesParseError& error,
                IgesParseOptions options) {
  out.clear();
  error.clear();

  if (length < 0 || (data == nullptr && length > 0)) {
    error.kind = IgesErrorKind::kInvalidInput;
    error.message = "Invalid IGES input buffer pointer or negative length.";
    return false;
  }
  if (static_cast<uint64_t>(length) >
      static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
    error.kind = IgesErrorKind::kInvalidInput;
    error.message = "IGES input exceeds 4 GiB Span addressing limit.";
    return false;
  }

  const uint32_t total_len = static_cast<uint32_t>(length);
  std::vector<uint32_t> g_lines;
  std::vector<uint32_t> d_lines;
  std::vector<uint32_t> p_lines;
  uint32_t t_line_offset = 0;
  bool seen_section[5] = {false, false, false, false, false};
  uint32_t counts[5] = {0, 0, 0, 0, 0};
  int last_rank = -1;

  // Phase 1: zero-copy scan of 80-column ASCII records.
  uint32_t offset = 0;
  uint32_t line_number = 0;
  while (offset < total_len) {
    const uint32_t line_start = offset;
    uint32_t line_end = offset;
    while (line_end < total_len && data[line_end] != '\n') {
      ++line_end;
    }
    offset = (line_end < total_len) ? (line_end + 1U) : total_len;
    ++line_number;

    uint32_t raw_len = line_end - line_start;
    if (raw_len > 0U && data[line_start + raw_len - 1U] == '\r') {
      --raw_len;
    }

    // Verify ASCII and check if blank.
    bool all_blank = true;
    for (uint32_t i = 0; i < raw_len; ++i) {
      const unsigned char ch = static_cast<unsigned char>(data[line_start + i]);
      if (ch >= 0x80U) {
        error.kind = IgesErrorKind::kNonAscii;
        error.line_number = line_number;
        error.message = "IGES file must use ASCII encoding; found non-ASCII byte.";
        return false;
      }
      if (!is_ascii_space(ch)) {
        all_blank = false;
      }
    }
    if (all_blank) {
      continue;
    }

    if (raw_len != 80U) {
      error.kind = IgesErrorKind::kInvalidLineLength;
      error.line_number = line_number;
      error.message = "IGES record must contain exactly 80 columns; got " +
                      std::to_string(raw_len) + ".";
      return false;
    }

    const char letter = data[line_start + 72U];
    if (letter == 'B' || letter == 'C') {
      error.kind = IgesErrorKind::kUnsupportedFormat;
      error.line_number = line_number;
      error.message = "Compressed or binary IGES formats ('B'/'C') are not supported.";
      return false;
    }
    const int rank = section_rank(letter);
    if (rank < 0) {
      error.kind = IgesErrorKind::kInvalidSection;
      error.line_number = line_number;
      error.message = "IGES section code must be one of S/G/D/P/T.";
      return false;
    }

    if (rank != last_rank) {
      if (seen_section[rank] || rank < last_rank) {
        error.kind = IgesErrorKind::kInvalidSectionOrder;
        error.line_number = line_number;
        error.message = "IGES sections must appear in strict S/G/D/P/T order.";
        return false;
      }
      seen_section[rank] = true;
      last_rank = rank;
    }

    uint32_t seq = 0;
    const std::string_view seq_field(data + line_start + 73U, 7U);
    if (!parse_uint32_digits(seq_field, seq) || seq != counts[rank] + 1U) {
      error.kind = IgesErrorKind::kInvalidSequence;
      error.line_number = line_number;
      error.message = "IGES sequence numbers must be consecutive starting at 1 within each section.";
      return false;
    }
    ++counts[rank];

    if (letter == 'G') {
      g_lines.push_back(line_start);
    } else if (letter == 'D') {
      d_lines.push_back(line_start);
    } else if (letter == 'P') {
      p_lines.push_back(line_start);
    } else if (letter == 'T') {
      t_line_offset = line_start;
    }
  }

  if (!seen_section[0] || !seen_section[1] || !seen_section[2] || !seen_section[3]) {
    error.kind = IgesErrorKind::kMissingSection;
    error.message = "IGES file must include S, G, D, and P sections.";
    return false;
  }
  if (last_rank != 4 || counts[4] != 1U) {
    error.kind = IgesErrorKind::kInvalidTermination;
    error.message = "IGES file must end with exactly one Terminate (T) record.";
    return false;
  }

  // Validate Terminate section counts against actual S/G/D/P record counts.
  const char expected_letters[4] = {'S', 'G', 'D', 'P'};
  for (uint32_t i = 0; i < 4U; ++i) {
    const char prefix = data[t_line_offset + 8U * i];
    uint32_t term_count = 0;
    const std::string_view field(data + t_line_offset + 8U * i + 1U, 7U);
    if (prefix != expected_letters[i] || !parse_uint32_digits(field, term_count) ||
        term_count != counts[i]) {
      error.kind = IgesErrorKind::kTerminateCountMismatch;
      error.line_number = line_number;
      error.message = "IGES Terminate section counts do not match actual S/G/D/P line counts.";
      return false;
    }
  }

  out.start_line_count = counts[0];
  out.global_line_count = counts[1];
  out.directory_line_count = counts[2];
  out.parameter_line_count = counts[3];
  out.terminate_line_count = counts[4];

  if ((d_lines.size() & 1U) != 0U) {
    error.kind = IgesErrorKind::kMalformedDirectory;
    error.message = "IGES Directory Entry section must contain an even number of lines.";
    return false;
  }

  // Single upfront allocation for all reassembled Global + Parameter Data text.
  const std::size_t arena_bytes = g_lines.size() * 72U + p_lines.size() * 64U;
  if (arena_bytes > static_cast<std::size_t>(std::numeric_limits<uint32_t>::max())) {
    error.kind = IgesErrorKind::kInvalidInput;
    error.message = "IGES reassembled parameter arena exceeds 4 GiB limit.";
    return false;
  }
  out.param_arena.reserve(arena_bytes);

  // Phase 2: Global section (G1..G26).
  const uint32_t g_base = static_cast<uint32_t>(out.param_arena.size());
  for (uint32_t line_off : g_lines) {
    out.param_arena.append(data + line_off, 72U);
  }
  const uint32_t g_len = static_cast<uint32_t>(out.param_arena.size()) - g_base;

  char param_delim = ',';
  char record_delim = ';';
  uint32_t g_pos = 0;
  const char* g_text = out.param_arena.data() + g_base;

  auto is_valid_iges_delimiter = [](char c) noexcept -> bool {
    const unsigned char uc = static_cast<unsigned char>(c);
    if (uc <= 0x20U || uc >= 0x7FU) {
      return false;
    }
    if (is_ascii_digit(uc)) {
      return false;
    }
    return c != 'H' && c != '+' && c != '-' && c != '.' && c != 'D' && c != 'E' && c != 'd' &&
           c != 'e';
  };

  while (g_pos < g_len && g_text[g_pos] == ' ') {
    ++g_pos;
  }
  if (g_pos + 3U <= g_len && g_text[g_pos] == '1' && g_text[g_pos + 1U] == 'H') {
    param_delim = g_text[g_pos + 2U];
    g_pos += 3U;
    while (g_pos < g_len && g_text[g_pos] == ' ') {
      ++g_pos;
    }
  }
  if (!is_valid_iges_delimiter(param_delim)) {
    error.kind = IgesErrorKind::kMalformedGlobal;
    error.message = "IGES Global G1 parameter delimiter is a forbidden character.";
    return false;
  }
  if (g_pos >= g_len || g_text[g_pos] != param_delim) {
    error.kind = IgesErrorKind::kMalformedGlobal;
    error.message = "IGES Global G1 parameter delimiter declaration is malformed.";
    return false;
  }
  ++g_pos;

  while (g_pos < g_len && g_text[g_pos] == ' ') {
    ++g_pos;
  }
  if (g_pos + 3U <= g_len && g_text[g_pos] == '1' && g_text[g_pos + 1U] == 'H') {
    record_delim = g_text[g_pos + 2U];
    g_pos += 3U;
    while (g_pos < g_len && g_text[g_pos] == ' ') {
      ++g_pos;
    }
  }
  if (!is_valid_iges_delimiter(record_delim)) {
    error.kind = IgesErrorKind::kMalformedGlobal;
    error.message = "IGES Global G2 record delimiter is a forbidden character.";
    return false;
  }
  if (g_pos >= g_len || g_text[g_pos] != param_delim) {
    error.kind = IgesErrorKind::kMalformedGlobal;
    error.message = "IGES Global G2 record delimiter declaration is malformed.";
    return false;
  }
  ++g_pos;

  if (param_delim == record_delim) {
    error.kind = IgesErrorKind::kMalformedGlobal;
    error.message = "IGES parameter delimiter and record delimiter must be distinct.";
    return false;
  }

  out.global.param_delimiter = param_delim;
  out.global.record_delimiter = record_delim;
  out.global.param_offset = static_cast<uint32_t>(out.params.size());

  // Placeholder slots for G1 and G2 so index k maps directly to G(k+1).
  IgesParam g1{};
  g1.kind = IgesParamKind::kEmpty;
  out.params.push_back(g1);
  out.params.push_back(g1);

  if (!split_iges_parameters(out, g_base + g_pos, g_len - g_pos, param_delim, record_delim, 0,
                             counts[0] + 1U, error)) {
    return false;
  }
  out.global.param_count = static_cast<uint32_t>(out.params.size()) - out.global.param_offset;

  // Populate structured Global metadata: G13 scale, G14 unit flag, G15 unit name, G19 min res.
  auto global_param = [&](uint32_t index) -> const IgesParam* {
    if (index >= out.global.param_count) {
      return nullptr;
    }
    return &out.params[out.global.param_offset + index];
  };

  if (const IgesParam* g13 = global_param(12U);
      g13 != nullptr && g13->kind != IgesParamKind::kEmpty) {
    if (g13->kind == IgesParamKind::kReal) {
      out.global.model_scale = g13->real_val;
    } else if (g13->kind == IgesParamKind::kInt) {
      out.global.model_scale = static_cast<double>(g13->int_val);
    } else {
      error.kind = IgesErrorKind::kMalformedGlobal;
      error.message = "IGES Global G13 model space scale must be numeric.";
      return false;
    }
  }
  if (const IgesParam* g14 = global_param(13U);
      g14 != nullptr && g14->kind != IgesParamKind::kEmpty) {
    if (g14->kind != IgesParamKind::kInt ||
        g14->int_val < static_cast<int64_t>(std::numeric_limits<int32_t>::min()) ||
        g14->int_val > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
      error.kind = IgesErrorKind::kMalformedGlobal;
      error.message = "IGES Global G14 unit flag must be an integer.";
      return false;
    }
    out.global.unit_flag = static_cast<int32_t>(g14->int_val);
  }
  if (const IgesParam* g15 = global_param(14U);
      g15 != nullptr && g15->kind != IgesParamKind::kEmpty) {
    out.global.unit_name = std::string(out.slice(g15->raw_span));
  }
  if (const IgesParam* g19 = global_param(18U);
      g19 != nullptr && g19->kind != IgesParamKind::kEmpty) {
    if (g19->kind == IgesParamKind::kReal) {
      out.global.min_resolution = g19->real_val;
      out.global.has_min_resolution = true;
      out.global.min_resolution_span = g19->raw_span;
    } else if (g19->kind == IgesParamKind::kInt) {
      out.global.min_resolution = static_cast<double>(g19->int_val);
      out.global.has_min_resolution = true;
      out.global.min_resolution_span = g19->raw_span;
    } else {
      error.kind = IgesErrorKind::kMalformedGlobal;
      error.message = "IGES Global G19 minimum resolution must be numeric.";
      return false;
    }
  }

  // Phase 3: Directory Entry pairing and Parameter Data reassembly.
  const uint32_t entry_count = static_cast<uint32_t>(d_lines.size() / 2U);
  out.entries.reserve(entry_count);

  for (uint32_t row = 0; row < entry_count; ++row) {
    const uint32_t d1_off = d_lines[2U * row];
    const uint32_t d2_off = d_lines[2U * row + 1U];
    const int32_t de_pointer = static_cast<int32_t>(2U * row + 1U);
    const char* l1 = data + d1_off;
    const char* l2 = data + d2_off;

    IgesEntry entry{};
    entry.de_pointer = de_pointer;

    int32_t entity_type_2 = 0;
    if (!parse_int32_field(std::string_view(l1 + 0, 8), entry.entity_type, false, 0) ||
        !parse_int32_field(std::string_view(l2 + 0, 8), entity_type_2, false, 0) ||
        entry.entity_type != entity_type_2) {
      error.kind = IgesErrorKind::kMalformedDirectory;
      error.de_pointer = de_pointer;
      error.message = "IGES Directory Entry D" + std::to_string(de_pointer) +
                      " entity type is missing or disagrees across its two lines.";
      return false;
    }

    if (!parse_int32_field(std::string_view(l1 + 8, 8), entry.param_data_ptr, false, 0) ||
        !parse_int32_field(std::string_view(l1 + 16, 8), entry.structure_ptr, true, 0) ||
        !parse_int32_field(std::string_view(l1 + 48, 8), entry.transform_ptr, true, 0) ||
        !parse_int32_field(std::string_view(l1 + 64, 8), entry.status_number, true, 0) ||
        !parse_int32_field(std::string_view(l2 + 16, 8), entry.color_number, true, 0) ||
        !parse_int32_field(std::string_view(l2 + 24, 8), entry.param_line_count, false, 0) ||
        !parse_int32_field(std::string_view(l2 + 32, 8), entry.form, true, 0) ||
        !parse_int32_field(std::string_view(l2 + 64, 8), entry.subscript, true, 0)) {
      error.kind = IgesErrorKind::kMalformedDirectory;
      error.de_pointer = de_pointer;
      error.message = "Malformed integer field in IGES Directory Entry D" +
                      std::to_string(de_pointer) + ".";
      return false;
    }

    // Copy trimmed 8-char entity label into NUL-terminated char[9].
    const std::string_view raw_label = trim_spaces(std::string_view(l2 + 56, 8));
    const std::size_t copy_len = std::min<std::size_t>(raw_label.size(), 8U);
    std::memcpy(entry.label, raw_label.data(), copy_len);
    entry.label[copy_len] = '\0';

    if (entry.param_data_ptr < 1 || entry.param_line_count < 1 ||
        static_cast<int64_t>(entry.param_data_ptr) +
                static_cast<int64_t>(entry.param_line_count) - 1 >
            static_cast<int64_t>(p_lines.size())) {
      error.kind = IgesErrorKind::kDanglingReference;
      error.de_pointer = de_pointer;
      error.ref_chain = {de_pointer};
      error.message = "IGES Directory Entry D" + std::to_string(de_pointer) +
                      " parameter range lies outside the P section.";
      return false;
    }

    // Reassemble PD lines and validate exact DE back-pointer on every P line.
    const uint32_t p_start = static_cast<uint32_t>(entry.param_data_ptr - 1);
    const uint32_t p_count = static_cast<uint32_t>(entry.param_line_count);
    if (out.param_arena.size() + static_cast<std::size_t>(p_count) * 64U >
        static_cast<std::size_t>(std::numeric_limits<uint32_t>::max())) {
      error.kind = IgesErrorKind::kInvalidInput;
      error.de_pointer = de_pointer;
      error.message = "IGES reassembled parameter arena exceeds 4 GiB limit.";
      return false;
    }
    const uint32_t pd_base = static_cast<uint32_t>(out.param_arena.size());
    for (uint32_t k = 0; k < p_count; ++k) {
      const char* pl = data + p_lines[p_start + k];
      uint32_t back_ptr = 0;
      if (!parse_uint32_digits(std::string_view(pl + 64, 8), back_ptr) ||
          back_ptr != static_cast<uint32_t>(de_pointer)) {
        error.kind = IgesErrorKind::kBadParameterBackPointer;
        error.de_pointer = de_pointer;
        error.message = "IGES Parameter Data back-pointer does not match Directory Entry D" +
                        std::to_string(de_pointer) + ".";
        return false;
      }
      out.param_arena.append(pl, 64U);
    }
    const uint32_t pd_len = static_cast<uint32_t>(out.param_arena.size()) - pd_base;

    const uint32_t raw_param_start = static_cast<uint32_t>(out.params.size());
    if (!split_iges_parameters(out, pd_base, pd_len, param_delim, record_delim, de_pointer,
                               0U, error)) {
      return false;
    }
    const uint32_t raw_param_count =
        static_cast<uint32_t>(out.params.size()) - raw_param_start;

    if (raw_param_count == 0U ||
        out.params[raw_param_start].kind != IgesParamKind::kInt ||
        out.params[raw_param_start].int_val != static_cast<int64_t>(entry.entity_type)) {
      error.kind = IgesErrorKind::kEntityTypeMismatch;
      error.de_pointer = de_pointer;
      error.message = "IGES Parameter Data leading entity type does not match Directory Entry D" +
                      std::to_string(de_pointer) + ".";
      return false;
    }

    // Store slice starting at P1 (excluding verified leading entity_type P0).
    entry.param_offset = raw_param_start + 1U;
    entry.param_count = raw_param_count - 1U;
    out.entries.push_back(entry);
  }

  // Phase 4: iterative non-recursive reference graph validation.
  if (options.validate_graph && !validate_iges_graph(out, error)) {
    return false;
  }

  return true;
}

std::vector<IgesTypeCount> count_entries_by_type(const IgesDocument& doc) {
  std::vector<int32_t> types;
  types.reserve(doc.entries.size());
  for (const IgesEntry& e : doc.entries) {
    types.push_back(e.entity_type);
  }
  std::sort(types.begin(), types.end());
  std::vector<IgesTypeCount> result;
  std::size_t i = 0;
  while (i < types.size()) {
    std::size_t j = i + 1U;
    while (j < types.size() && types[j] == types[i]) {
      ++j;
    }
    result.push_back(IgesTypeCount{types[i], static_cast<uint32_t>(j - i)});
    i = j;
  }
  return result;
}

IgesCsrGraph extract_reference_graph(const IgesDocument& doc) {
  IgesCsrGraph graph;
  const uint32_t n = static_cast<uint32_t>(doc.entries.size());
  if (doc.ref_offsets.size() == static_cast<std::size_t>(n) + 1U) {
    graph.offsets = doc.ref_offsets;
    graph.target_rows = doc.ref_target_rows;
    graph.target_de_pointers.resize(doc.ref_target_rows.size());
    for (std::size_t i = 0; i < doc.ref_target_rows.size(); ++i) {
      const uint32_t row = doc.ref_target_rows[i];
      graph.target_de_pointers[i] = (row < n) ? doc.entries[row].de_pointer : 0;
    }
    return graph;
  }

  graph.offsets.assign(static_cast<std::size_t>(n) + 1U, 0U);
  std::vector<uint32_t> seen_gen(n, 0U);
  std::unordered_set<int32_t> dangling_seen;
  IgesParseError dummy_err{};
  for (uint32_t row = 0; row < n; ++row) {
    graph.offsets[row] = static_cast<uint32_t>(graph.target_de_pointers.size());
    collect_entry_refs(doc, doc.entries[row], row + 1U, seen_gen, dangling_seen,
                       graph.target_rows, graph.target_de_pointers, dummy_err);
  }
  graph.offsets[n] = static_cast<uint32_t>(graph.target_de_pointers.size());
  return graph;
}

}  // namespace phx::mc::codec
