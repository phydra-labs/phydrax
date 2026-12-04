// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Layer 1 (phx_cadcore): OCCT BRep text (.brep / .brp) V1/V2/V3 lexical scanner,
// curve/surface/topology parser, iterative topology analyzer, deterministic
// serializer, and C ABI entry points.

#include "brep_text_codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "cad_codec_parse.hpp"
#include "capi_guard.hpp"
#include "floating_point_mode.hpp"

namespace phx::mc::codec {

namespace {

constexpr int64_t kMinimumTShapeBytes = 12;  // len("Co 0000000 *")

inline bool checked_mul_i64(int64_t a, int64_t b, int64_t& out) noexcept {
  if (a < 0 || b < 0) return false;
  if (a == 0 || b == 0) {
    out = 0;
    return true;
  }
  if (a > std::numeric_limits<int64_t>::max() / b) return false;
  out = a * b;
  return true;
}

inline bool checked_add_i64(int64_t a, int64_t b, int64_t& out) noexcept {
  if (a < 0 || b < 0) return false;
  if (a > std::numeric_limits<int64_t>::max() - b) return false;
  out = a + b;
  return true;
}

inline int32_t shape_kind_code(std::string_view kind) noexcept {
  if (kind == "Ve") return 0;
  if (kind == "Ed") return 1;
  if (kind == "Wi") return 2;
  if (kind == "Fa") return 3;
  if (kind == "Sh") return 4;
  if (kind == "So") return 5;
  if (kind == "CS") return 6;
  if (kind == "Co") return 7;
  return -1;
}

inline const char* shape_kind_name(int32_t code) noexcept {
  static constexpr const char* kNames[8] = {"Ve", "Ed", "Wi", "Fa", "Sh", "So", "CS", "Co"};
  if (code < 0 || code >= 8) return nullptr;
  return kNames[code];
}

inline int32_t orientation_code(char ch) noexcept {
  switch (ch) {
    case '+':
      return 0;
    case '-':
      return 1;
    case 'i':
      return 2;
    case 'e':
      return 3;
    default:
      return -1;
  }
}

inline char orientation_char(int32_t code) noexcept {
  static constexpr char kChars[4] = {'+', '-', 'i', 'e'};
  if (code < 0 || code >= 4) return '\0';
  return kChars[code];
}

class BrepScanner {
 public:
  BrepScanner(const char* data, int64_t length, BrepTextParseError& err) noexcept
      : data_(data), length_(length), err_(err) {}

  void set_label(std::string label) { label_ = std::move(label); }
  const std::string& label() const noexcept { return label_; }
  int64_t position() const noexcept { return pos_; }
  int64_t remaining() const noexcept { return length_ - pos_; }

  bool fail(int32_t kind, const std::string& msg) {
    err_.kind = kind;
    err_.byte_offset = pos_;
    err_.entity = label_;
    if (kind == PHX_MC_IO_ERR_MALFORMED) {
      err_.message = msg + " at byte " + std::to_string(pos_);
    } else {
      err_.message = msg;
    }
    return false;
  }

  bool fail_malformed(const std::string& msg) { return fail(PHX_MC_IO_ERR_MALFORMED, msg); }

  void skip_ws() noexcept {
    while (pos_ < length_ && detail::is_ascii_space(static_cast<unsigned char>(data_[pos_]))) {
      ++pos_;
    }
  }

  std::string_view peek_word() const noexcept {
    int64_t p = pos_;
    while (p < length_ && detail::is_ascii_space(static_cast<unsigned char>(data_[p])))
      ++p;
    const int64_t start = p;
    while (p < length_ && !detail::is_ascii_space(static_cast<unsigned char>(data_[p])))
      ++p;
    return std::string_view(data_ + start, static_cast<std::size_t>(p - start));
  }

  bool read_line(std::string_view& out_line) noexcept {
    if (pos_ > length_) {
      out_line = {};
      return false;
    }
    int64_t end = pos_;
    while (end < length_ && data_[end] != '\n')
      ++end;
    int64_t s = pos_;
    int64_t e = end;
    while (s < e && detail::is_ascii_space(static_cast<unsigned char>(data_[s])))
      ++s;
    while (e > s && detail::is_ascii_space(static_cast<unsigned char>(data_[e - 1])))
      --e;
    pos_ = (end < length_) ? end + 1 : length_ + 1;
    out_line = std::string_view(data_ + s, static_cast<std::size_t>(e - s));
    return true;
  }

  bool read_word(std::string_view& out_word) {
    skip_ws();
    if (pos_ >= length_) {
      return fail_malformed(label_ + ".token must parse as a token; got ''");
    }
    const int64_t start = pos_;
    while (pos_ < length_ && !detail::is_ascii_space(static_cast<unsigned char>(data_[pos_]))) {
      ++pos_;
    }
    out_word = std::string_view(data_ + start, static_cast<std::size_t>(pos_ - start));
    return true;
  }

  bool expect_keyword(std::string_view expected) {
    std::string_view found;
    if (!read_word(found)) return false;
    if (found != expected) {
      return fail_malformed(label_ + ".keyword must equal '" + std::string(expected) + "'; got '" +
                            std::string(found) + "'");
    }
    return true;
  }

  // Exact match to Python regex `\s*([+-]?\d+)`.
  bool read_integer(int64_t& out) {
    const int64_t saved = pos_;
    skip_ws();
    int64_t p = pos_;
    if (p < length_ && (data_[p] == '+' || data_[p] == '-')) ++p;
    const int64_t digits_start = p;
    while (p < length_ && detail::is_ascii_digit(static_cast<unsigned char>(data_[p])))
      ++p;
    if (p == digits_start) {
      pos_ = saved;
      return fail_malformed(label_ + ".token must parse as an integer; got '" +
                            std::string(peek_word()) + "'");
    }
    if (!detail::parse_int64_strict(data_ + pos_, data_ + p, out)) {
      pos_ = saved;
      return fail_malformed(label_ + ".token must parse as an integer; got '" +
                            std::string(peek_word()) + "'");
    }
    pos_ = p;
    return true;
  }

  // Exact match to Python regex `\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)`.
  bool read_real(double& out) {
    const int64_t saved = pos_;
    skip_ws();
    const int64_t tok_start = pos_;
    int64_t p = pos_;
    if (p < length_ && (data_[p] == '+' || data_[p] == '-')) ++p;
    const int64_t num_start = p;
    int64_t int_digits = 0;
    while (p < length_ && detail::is_ascii_digit(static_cast<unsigned char>(data_[p]))) {
      ++p;
      ++int_digits;
    }
    int64_t frac_digits = 0;
    if (p < length_ && data_[p] == '.') {
      ++p;
      while (p < length_ && detail::is_ascii_digit(static_cast<unsigned char>(data_[p]))) {
        ++p;
        ++frac_digits;
      }
    }
    if (int_digits == 0 && frac_digits == 0) {
      pos_ = saved;
      return fail_malformed(label_ + ".token must parse as a real number; got '" +
                            std::string(peek_word()) + "'");
    }
    (void)num_start;
    if (p < length_ && (data_[p] == 'e' || data_[p] == 'E')) {
      int64_t ep = p + 1;
      if (ep < length_ && (data_[ep] == '+' || data_[ep] == '-')) ++ep;
      const int64_t ed_start = ep;
      while (ep < length_ && detail::is_ascii_digit(static_cast<unsigned char>(data_[ep])))
        ++ep;
      if (ep > ed_start) {
        p = ep;
      }
    }
    double val = 0.0;
    if (!detail::parse_double_strict_ascii(data_ + tok_start, data_ + p, val)) {
      pos_ = p;
      return fail_malformed(label_ + ".number must be finite");
    }
    if (!std::isfinite(val)) {
      pos_ = p;
      return fail_malformed(label_ + ".number must be finite");
    }
    pos_ = p;
    out = val;
    return true;
  }

  bool read_boolean(int32_t& out) {
    int64_t v = 0;
    if (!read_integer(v)) return false;
    if (v != 0 && v != 1) {
      return fail_malformed(label_ + ".flag must be 0 or 1; got " + std::to_string(v));
    }
    out = static_cast<int32_t>(v);
    return true;
  }

  bool read_regularity() {
    const int64_t saved = pos_;
    skip_ws();
    if (length_ - pos_ >= 2) {
      const char a = data_[pos_];
      const char b = data_[pos_ + 1];
      const bool ok = (a == 'C' && (b == '0' || b == '1' || b == '2' || b == '3' || b == 'N')) ||
                      (a == 'G' && (b == '1' || b == '2'));
      if (ok) {
        pos_ += 2;
        return true;
      }
    }
    pos_ = saved;
    return fail_malformed(label_ + ".regularity must be one of C0..CN; got '" +
                          std::string(peek_word()) + "'");
  }

  bool require_payload(int64_t count, std::string_view name) {
    const int64_t rem = remaining();
    if (count < 0 || count > rem) {
      return fail_malformed(std::string(name) +
                            ".count must fit the remaining source payload before traversal; got "
                            "count=" +
                            std::to_string(count) + ", remaining_bytes=" + std::to_string(rem));
    }
    return true;
  }

  bool read_count(std::string_view name, int64_t& out) {
    if (!expect_keyword(name)) return false;
    int64_t v = 0;
    if (!read_integer(v)) return false;
    if (v < 0) {
      return fail_malformed(std::string(name) + ".count must be nonnegative; got " +
                            std::to_string(v));
    }
    const int64_t rem = remaining();
    if (v > rem) {
      return fail_malformed(std::string(name) +
                            ".count must fit the remaining source payload before allocation; got "
                            "count=" +
                            std::to_string(v) + ", remaining_bytes=" + std::to_string(rem));
    }
    out = v;
    return true;
  }

  bool read_reals_into(int64_t count, std::vector<double>& arena) {
    const int64_t rem = remaining();
    if (count < 0 || count > rem) {
      return fail_malformed(label_ +
                            ".numeric_count must fit the remaining source payload; got count=" +
                            std::to_string(count) + ", remaining_bytes=" + std::to_string(rem));
    }
    for (int64_t i = 0; i < count; ++i) {
      double v = 0.0;
      if (!read_real(v)) return false;
      arena.push_back(v);
    }
    return true;
  }

  bool skip_reals(int64_t count) {
    const int64_t rem = remaining();
    if (count < 0 || count > rem) {
      return fail_malformed(label_ +
                            ".numeric_count must fit the remaining source payload; got count=" +
                            std::to_string(count) + ", remaining_bytes=" + std::to_string(rem));
    }
    for (int64_t i = 0; i < count; ++i) {
      double v = 0.0;
      if (!read_real(v)) return false;
    }
    return true;
  }

 private:
  const char* data_ = nullptr;
  int64_t length_ = 0;
  int64_t pos_ = 0;
  std::string label_ = "header";
  BrepTextParseError& err_;
};

bool read_spline_poles(BrepScanner& sc, int64_t count, int32_t dim, bool rational,
                       std::vector<double>& real_arena) {
  int64_t stride = static_cast<int64_t>(dim) + (rational ? 1 : 0);
  int64_t need = 0;
  if (!checked_mul_i64(count, stride, need) || !sc.require_payload(need, sc.label())) {
    return false;
  }
  for (int64_t i = 0; i < count; ++i) {
    for (int32_t d = 0; d < dim; ++d) {
      double c = 0.0;
      if (!sc.read_real(c)) return false;
      real_arena.push_back(c);
    }
    if (rational) {
      double w = 0.0;
      if (!sc.read_real(w)) return false;
      if (w <= 0.0) {
        return sc.fail_malformed(sc.label() + ".weights must be positive");
      }
      real_arena.push_back(w);
    }
  }
  return true;
}

bool read_knots(BrepScanner& sc, int64_t count, std::vector<double>& real_arena,
                std::vector<int32_t>& int_arena) {
  int64_t need = 0;
  if (!checked_mul_i64(count, 2, need) || !sc.require_payload(need, sc.label())) {
    return false;
  }
  int64_t mult_sum = 0;
  for (int64_t i = 0; i < count; ++i) {
    double kv = 0.0;
    int64_t km = 0;
    if (!sc.read_real(kv) || !sc.read_integer(km)) return false;
    if (km < 1 || km > std::numeric_limits<int32_t>::max()) {
      return sc.fail_malformed(sc.label() + ".multiplicities must be positive");
    }
    if (!checked_add_i64(mult_sum, km, mult_sum)) {
      return sc.fail_malformed(sc.label() + ".multiplicities sum overflow");
    }
    real_arena.push_back(kv);
    int_arena.push_back(static_cast<int32_t>(km));
  }
  if (!sc.require_payload(mult_sum, sc.label())) return false;
  return true;
}

bool parse_curve_entry(BrepScanner& sc, int32_t dim, BrepTextDocument& doc,
                       phx_mc_brep_text_curve_row& row) {
  row = phx_mc_brep_text_curve_row{};
  row.dimension = dim;
  row.wrapper_offset = static_cast<int64_t>(doc.curve_wrappers.size());

  // Iterative wrapper parsing (NO recursion over untrusted input).
  int64_t wrapper_guard = sc.remaining() + 1;
  int64_t kind = 0;
  while (true) {
    if (--wrapper_guard < 0) {
      return sc.fail_malformed(sc.label() + ".curve wrapper depth exceeds payload");
    }
    if (!sc.read_integer(kind)) return false;
    if (kind == 8) {
      phx_mc_brep_text_curve_wrapper_row w{};
      w.kind = 8;
      if (!sc.read_real(w.param0) || !sc.read_real(w.param1)) return false;
      doc.curve_wrappers.push_back(w);
      continue;
    }
    if (kind == 9) {
      phx_mc_brep_text_curve_wrapper_row w{};
      w.kind = 9;
      if (!sc.read_real(w.param0)) return false;
      if (dim == 3) {
        w.has_direction = 1;
        if (!sc.read_real(w.direction[0]) || !sc.read_real(w.direction[1]) ||
            !sc.read_real(w.direction[2])) {
          return false;
        }
      }
      doc.curve_wrappers.push_back(w);
      continue;
    }
    break;
  }
  row.wrapper_count = static_cast<int64_t>(doc.curve_wrappers.size()) - row.wrapper_offset;
  row.kind = static_cast<int32_t>(kind);
  row.real_offset = static_cast<int64_t>(doc.real_arena.size());
  row.int_offset = static_cast<int64_t>(doc.int_arena.size());

  switch (kind) {
    case 1:  // Line: point(dim) + direction(dim)
      if (!sc.read_reals_into(dim * 2, doc.real_arena)) return false;
      break;
    case 2:
    case 3:
    case 4:
    case 5: {
      // Conic: center(dim), [normal(3) if 3D], first(dim), second(dim), params(1 or 2)
      const int64_t frame_reals = (dim == 3) ? 12 : 6;
      const int64_t param_reals = (kind == 2 || kind == 4) ? 1 : 2;
      if (!sc.read_reals_into(frame_reals + param_reals, doc.real_arena)) return false;
      break;
    }
    case 6: {  // Bezier
      int32_t rational = 0;
      int64_t degree = 0;
      if (!sc.read_boolean(rational) || !sc.read_integer(degree)) return false;
      if (degree < 1 || degree > 25) {
        return sc.fail_malformed(sc.label() + ".degree must be between 1 and 25; got " +
                                 std::to_string(degree));
      }
      row.rational = rational;
      row.degree = static_cast<int32_t>(degree);
      row.pole_count = static_cast<int32_t>(degree + 1);
      if (!read_spline_poles(sc, degree + 1, dim, rational != 0, doc.real_arena)) return false;
      break;
    }
    case 7: {  // BSpline
      int32_t rational = 0;
      int32_t periodic = 0;
      int64_t degree = 0;
      int64_t poles = 0;
      int64_t knots = 0;
      if (!sc.read_boolean(rational) || !sc.read_boolean(periodic) || !sc.read_integer(degree) ||
          !sc.read_integer(poles) || !sc.read_integer(knots)) {
        return false;
      }
      if (degree < 1 || degree > 25 || poles <= degree || knots < 2) {
        return sc.fail_malformed(
            sc.label() +
            ".spline_header must have degree in [1, 25], poles greater than degree and at least "
            "two distinct knots");
      }
      int64_t p_req = 0;
      int64_t k_req = 0;
      int64_t total_req = 0;
      if (!checked_mul_i64(poles, static_cast<int64_t>(dim + 1), p_req) ||
          !checked_mul_i64(knots, 2, k_req) || !checked_add_i64(p_req, k_req, total_req) ||
          !sc.require_payload(total_req, sc.label())) {
        return false;
      }
      if (poles > std::numeric_limits<int32_t>::max() ||
          knots > std::numeric_limits<int32_t>::max()) {
        return sc.fail_malformed(sc.label() + ".spline_header count overflow");
      }
      row.rational = rational;
      row.periodic = periodic;
      row.degree = static_cast<int32_t>(degree);
      row.pole_count = static_cast<int32_t>(poles);
      row.knot_count = static_cast<int32_t>(knots);
      if (!read_spline_poles(sc, poles, dim, rational != 0, doc.real_arena)) return false;
      if (!read_knots(sc, knots, doc.real_arena, doc.int_arena)) return false;
      break;
    }
    default:
      return sc.fail_malformed(sc.label() + ".curve_kind must be between 1 and 9; got " +
                               std::to_string(kind));
  }

  row.real_count = static_cast<int64_t>(doc.real_arena.size()) - row.real_offset;
  row.int_count = static_cast<int64_t>(doc.int_arena.size()) - row.int_offset;
  return true;
}

bool parse_surface_entry(BrepScanner& sc, BrepTextDocument& doc,
                         phx_mc_brep_text_surface_row& row) {
  row = phx_mc_brep_text_surface_row{};
  row.swept_curve_index = -1;
  row.wrapper_offset = static_cast<int64_t>(doc.surface_wrappers.size());

  int64_t wrapper_guard = sc.remaining() + 1;
  int64_t kind = 0;
  while (true) {
    if (--wrapper_guard < 0) {
      return sc.fail_malformed(sc.label() + ".surface wrapper depth exceeds payload");
    }
    if (!sc.read_integer(kind)) return false;
    if (kind == 10) {
      phx_mc_brep_text_surface_wrapper_row w{};
      w.kind = 10;
      for (int i = 0; i < 4; ++i) {
        if (!sc.read_real(w.params[i])) return false;
      }
      doc.surface_wrappers.push_back(w);
      continue;
    }
    if (kind == 11) {
      phx_mc_brep_text_surface_wrapper_row w{};
      w.kind = 11;
      if (!sc.read_real(w.params[0])) return false;
      doc.surface_wrappers.push_back(w);
      continue;
    }
    break;
  }
  row.wrapper_count = static_cast<int64_t>(doc.surface_wrappers.size()) - row.wrapper_offset;
  row.kind = static_cast<int32_t>(kind);
  row.real_offset = static_cast<int64_t>(doc.real_arena.size());
  row.int_offset = static_cast<int64_t>(doc.int_arena.size());

  switch (kind) {
    case 1:  // Plane: origin(3), axis(3), first(3), second(3)
      if (!sc.read_reals_into(12, doc.real_arena)) return false;
      break;
    case 2:
    case 4:  // Cylinder / Sphere: frame(12) + radius(1)
      if (!sc.read_reals_into(13, doc.real_arena)) return false;
      break;
    case 3:
    case 5:  // Cone / Torus: frame(12) + 2 params
      if (!sc.read_reals_into(14, doc.real_arena)) return false;
      break;
    case 6: {  // Extrusion: direction(3) + 3D curve
      if (!sc.read_reals_into(3, doc.real_arena)) return false;
      row.real_count = static_cast<int64_t>(doc.real_arena.size()) - row.real_offset;
      phx_mc_brep_text_curve_row basis{};
      if (!parse_curve_entry(sc, 3, doc, basis)) return false;
      row.swept_curve_index = static_cast<int32_t>(doc.swept_curves.size());
      doc.swept_curves.push_back(basis);
      return true;
    }
    case 7: {  // Revolution: origin(3), direction(3) + 3D curve
      if (!sc.read_reals_into(6, doc.real_arena)) return false;
      row.real_count = static_cast<int64_t>(doc.real_arena.size()) - row.real_offset;
      phx_mc_brep_text_curve_row basis{};
      if (!parse_curve_entry(sc, 3, doc, basis)) return false;
      row.swept_curve_index = static_cast<int32_t>(doc.swept_curves.size());
      doc.swept_curves.push_back(basis);
      return true;
    }
    case 8: {  // Bezier surface
      int32_t u_rat = 0;
      int32_t v_rat = 0;
      int64_t u_deg = 0;
      int64_t v_deg = 0;
      if (!sc.read_boolean(u_rat) || !sc.read_boolean(v_rat) || !sc.read_integer(u_deg) ||
          !sc.read_integer(v_deg)) {
        return false;
      }
      if (u_deg < 1 || u_deg > 25 || v_deg < 1 || v_deg > 25) {
        return sc.fail_malformed(sc.label() + ".degrees must each be between 1 and 25");
      }
      row.u_rational = u_rat;
      row.v_rational = v_rat;
      row.u_degree = static_cast<int32_t>(u_deg);
      row.v_degree = static_cast<int32_t>(v_deg);
      row.u_poles = static_cast<int32_t>(u_deg + 1);
      row.v_poles = static_cast<int32_t>(v_deg + 1);
      const int64_t count = (u_deg + 1) * (v_deg + 1);
      if (!read_spline_poles(sc, count, 3, (u_rat != 0 || v_rat != 0), doc.real_arena)) {
        return false;
      }
      break;
    }
    case 9: {  // BSpline surface
      int32_t u_rat = 0;
      int32_t v_rat = 0;
      int32_t u_per = 0;
      int32_t v_per = 0;
      int64_t u_deg = 0;
      int64_t v_deg = 0;
      int64_t u_poles = 0;
      int64_t v_poles = 0;
      int64_t u_knots = 0;
      int64_t v_knots = 0;
      if (!sc.read_boolean(u_rat) || !sc.read_boolean(v_rat) || !sc.read_boolean(u_per) ||
          !sc.read_boolean(v_per) || !sc.read_integer(u_deg) || !sc.read_integer(v_deg) ||
          !sc.read_integer(u_poles) || !sc.read_integer(v_poles) || !sc.read_integer(u_knots) ||
          !sc.read_integer(v_knots)) {
        return false;
      }
      if (u_deg < 1 || u_deg > 25 || v_deg < 1 || v_deg > 25 || u_poles <= u_deg ||
          v_poles <= v_deg || u_knots < 2 || v_knots < 2) {
        return sc.fail_malformed(
            sc.label() +
            ".spline_header must have degrees in [1, 25], pole counts above degrees and at least "
            "two distinct knots per axis");
      }
      int64_t pole_count = 0;
      int64_t pole_req = 0;
      int64_t knot_sum = 0;
      int64_t knot_req = 0;
      int64_t total_req = 0;
      if (!checked_mul_i64(u_poles, v_poles, pole_count) ||
          !checked_mul_i64(pole_count, 4, pole_req) ||
          !checked_add_i64(u_knots, v_knots, knot_sum) || !checked_mul_i64(knot_sum, 2, knot_req) ||
          !checked_add_i64(pole_req, knot_req, total_req) ||
          !sc.require_payload(total_req, sc.label())) {
        return false;
      }
      if (u_poles > std::numeric_limits<int32_t>::max() ||
          v_poles > std::numeric_limits<int32_t>::max() ||
          u_knots > std::numeric_limits<int32_t>::max() ||
          v_knots > std::numeric_limits<int32_t>::max()) {
        return sc.fail_malformed(sc.label() + ".spline_header count overflow");
      }
      row.u_rational = u_rat;
      row.v_rational = v_rat;
      row.u_periodic = u_per;
      row.v_periodic = v_per;
      row.u_degree = static_cast<int32_t>(u_deg);
      row.v_degree = static_cast<int32_t>(v_deg);
      row.u_poles = static_cast<int32_t>(u_poles);
      row.v_poles = static_cast<int32_t>(v_poles);
      row.u_knots = static_cast<int32_t>(u_knots);
      row.v_knots = static_cast<int32_t>(v_knots);
      if (!read_spline_poles(sc, pole_count, 3, (u_rat != 0 || v_rat != 0), doc.real_arena)) {
        return false;
      }
      if (!read_knots(sc, u_knots, doc.real_arena, doc.int_arena)) return false;
      if (!read_knots(sc, v_knots, doc.real_arena, doc.int_arena)) return false;
      break;
    }
    default:
      return sc.fail_malformed(sc.label() + ".surface_kind must be between 1 and 11; got " +
                               std::to_string(kind));
  }

  row.real_count = static_cast<int64_t>(doc.real_arena.size()) - row.real_offset;
  row.int_count = static_cast<int64_t>(doc.int_arena.size()) - row.int_offset;
  return true;
}

bool read_tolerance(BrepScanner& sc, double& out) {
  if (!sc.read_real(out)) return false;
  if (out < 0.0) {
    return sc.fail_malformed(sc.label() + ".tolerance must be nonnegative");
  }
  return true;
}

bool read_reference(BrepScanner& sc, int64_t count, int64_t owner,
                    phx_mc_brep_text_ref_row& out_ref) {
  std::string_view token;
  if (!sc.read_word(token)) return false;
  if (token.size() < 2U) {
    return sc.fail_malformed(sc.label() +
                             ".reference must contain an orientation and unsigned shape number; "
                             "got '" +
                             std::string(token) + "'");
  }
  const int32_t orient = orientation_code(token[0]);
  if (orient < 0) {
    return sc.fail_malformed(sc.label() +
                             ".reference must contain an orientation and unsigned shape number; "
                             "got '" +
                             std::string(token) + "'");
  }
  for (std::size_t i = 1; i < token.size(); ++i) {
    if (!detail::is_ascii_digit(static_cast<unsigned char>(token[i]))) {
      return sc.fail_malformed(sc.label() +
                               ".reference must contain an orientation and unsigned shape number; "
                               "got '" +
                               std::string(token) + "'");
    }
  }
  int64_t number = 0;
  if (!detail::parse_int64_strict(token.substr(1), number)) {
    return sc.fail_malformed(sc.label() + ".reference shape number overflow");
  }
  int64_t loc = 0;
  if (!sc.read_integer(loc)) return false;
  if (number <= 0 || number > count) {
    return sc.fail(PHX_MC_IO_ERR_DANGLING_REF,
                   sc.label() + ".shape_reference must lie between 1 and " + std::to_string(count) +
                       "; got " + std::to_string(number));
  }
  if (owner > 0 && number <= owner) {
    return sc.fail(PHX_MC_IO_ERR_CYCLIC_REF,
                   sc.label() +
                       ".shape_reference must be greater than owner=" + std::to_string(owner) +
                       " in reverse declaration order; got " + std::to_string(number));
  }
  out_ref = phx_mc_brep_text_ref_row{orient, 0, number, loc};
  return true;
}

}  // namespace

bool parse_brep_text(const char* data, int64_t length, BrepTextDocument& doc,
                     BrepTextParseError& err) {
  doc = BrepTextDocument{};
  err = BrepTextParseError{};
  const GradualNearestScope fp_mode;
  if (!fp_mode.established()) {
    err.kind = PHX_MC_IO_ERR_MALFORMED;
    err.entity = "header";
    err.message = "Failed to establish binary64 mode.";
    return false;
  }

  BrepScanner sc(data, length, err);
  std::string_view header;
  if (!sc.read_line(header)) {
    return sc.fail_malformed("brep.header missing");
  }
  while (header.empty() && sc.position() < length) {
    sc.read_line(header);
  }
  if (header == "DBRep_DrawableShape") {
    sc.read_line(header);
    while (header.empty() && sc.position() < length) {
      sc.read_line(header);
    }
  }
  if (header == "CASCADE Topology V1, (c) Matra-Datavision") {
    doc.version = 1;
  } else if (header == "CASCADE Topology V2, (c) Matra-Datavision") {
    doc.version = 2;
  } else if (header == "CASCADE Topology V3, (c) Open Cascade") {
    doc.version = 3;
  } else {
    err.kind = PHX_MC_IO_ERR_MALFORMED;
    err.byte_offset = sc.position();
    err.entity = "header";
    err.message = "brep.header must equal a supported CASCADE Topology header; got '" +
                  std::string(header) + "'";
    return false;
  }

  // 1. Locations
  int64_t loc_count = 0;
  if (!sc.read_count("Locations", loc_count)) return false;
  doc.locations.reserve(static_cast<std::size_t>(loc_count));
  for (int64_t idx = 1; idx <= loc_count; ++idx) {
    sc.set_label("Locations#" + std::to_string(idx));
    int64_t kind = 0;
    if (!sc.read_integer(kind)) return false;
    phx_mc_brep_text_location_row row{};
    row.kind = static_cast<int32_t>(kind);
    if (kind == 1) {
      for (int m = 0; m < 12; ++m) {
        if (!sc.read_real(row.matrix[m])) return false;
      }
    } else if (kind == 2) {
      row.factor_offset = static_cast<int64_t>(doc.location_factors.size());
      int64_t factor_idx = 0;
      if (!sc.read_integer(factor_idx)) return false;
      while (factor_idx != 0) {
        int64_t power = 0;
        if (!sc.read_integer(power)) return false;
        if (factor_idx <= 0 || factor_idx >= idx) {
          return sc.fail(PHX_MC_IO_ERR_DANGLING_REF,
                         sc.label() + ".factor_reference must lie between 1 and " +
                             std::to_string(idx - 1) + "; got " + std::to_string(factor_idx));
        }
        doc.location_factors.push_back(phx_mc_brep_text_loc_factor_row{factor_idx, power});
        if (!sc.read_integer(factor_idx)) return false;
      }
      row.factor_count = static_cast<int64_t>(doc.location_factors.size()) - row.factor_offset;
    } else {
      return sc.fail_malformed(sc.label() + ".location_kind must be 1 or 2; got " +
                               std::to_string(kind));
    }
    doc.locations.push_back(row);
  }

  // 2. Curve2ds
  int64_t c2_count = 0;
  if (!sc.read_count("Curve2ds", c2_count)) return false;
  doc.curves2d.reserve(static_cast<std::size_t>(c2_count));
  for (int64_t i = 0; i < c2_count; ++i) {
    sc.set_label("Curve2ds#" + std::to_string(i + 1));
    phx_mc_brep_text_curve_row row{};
    if (!parse_curve_entry(sc, 2, doc, row)) return false;
    doc.curves2d.push_back(row);
  }

  // 3. Curves (3D)
  int64_t c3_count = 0;
  if (!sc.read_count("Curves", c3_count)) return false;
  doc.curves3d.reserve(static_cast<std::size_t>(c3_count));
  for (int64_t i = 0; i < c3_count; ++i) {
    sc.set_label("Curves#" + std::to_string(i + 1));
    phx_mc_brep_text_curve_row row{};
    if (!parse_curve_entry(sc, 3, doc, row)) return false;
    doc.curves3d.push_back(row);
  }

  // 4. Polygon3D & PolygonOnTriangulations (skipped with strict bounds validation)
  int64_t p3_count = 0;
  if (!sc.read_count("Polygon3D", p3_count)) return false;
  for (int64_t i = 0; i < p3_count; ++i) {
    sc.set_label("Polygon3D#" + std::to_string(i + 1));
    int64_t nodes = 0;
    int32_t has_params = 0;
    if (!sc.read_integer(nodes) || !sc.read_boolean(has_params)) return false;
    if (nodes < 0) return sc.fail_malformed(sc.label() + ".nodes must be nonnegative");
    double defl = 0.0;
    if (!sc.read_real(defl)) return false;
    int64_t reals_need = 0;
    if (!checked_mul_i64(nodes, has_params != 0 ? 4 : 3, reals_need)) {
      return sc.fail_malformed(sc.label() + ".nodes overflow");
    }
    if (!sc.skip_reals(reals_need)) return false;
  }
  doc.derived_polygon3d = p3_count;

  int64_t pot_count = 0;
  if (!sc.read_count("PolygonOnTriangulations", pot_count)) return false;
  for (int64_t i = 0; i < pot_count; ++i) {
    sc.set_label("PolygonOnTriangulations#" + std::to_string(i + 1));
    int64_t nodes = 0;
    if (!sc.read_integer(nodes)) return false;
    if (nodes < 0) return sc.fail_malformed(sc.label() + ".nodes must be nonnegative");
    if (!sc.require_payload(nodes, sc.label())) return false;
    for (int64_t k = 0; k < nodes; ++k) {
      int64_t dummy = 0;
      if (!sc.read_integer(dummy)) return false;
    }
    if (!sc.expect_keyword("p")) return false;
    double defl = 0.0;
    int32_t has_params = 0;
    if (!sc.read_real(defl) || !sc.read_boolean(has_params)) return false;
    if (has_params != 0 && !sc.skip_reals(nodes)) return false;
  }
  doc.derived_polygon_on_tri = pot_count;

  // 5. Surfaces
  int64_t surf_count = 0;
  if (!sc.read_count("Surfaces", surf_count)) return false;
  doc.surfaces.reserve(static_cast<std::size_t>(surf_count));
  for (int64_t i = 0; i < surf_count; ++i) {
    sc.set_label("Surfaces#" + std::to_string(i + 1));
    phx_mc_brep_text_surface_row row{};
    if (!parse_surface_entry(sc, doc, row)) return false;
    doc.surfaces.push_back(row);
  }

  // 6. Triangulations (skipped with strict bounds validation)
  int64_t tri_count = 0;
  if (!sc.read_count("Triangulations", tri_count)) return false;
  for (int64_t i = 0; i < tri_count; ++i) {
    sc.set_label("Triangulations#" + std::to_string(i + 1));
    int64_t nodes = 0;
    int64_t tris = 0;
    int32_t has_uv = 0;
    int32_t has_normals = 0;
    if (!sc.read_integer(nodes) || !sc.read_integer(tris) || !sc.read_boolean(has_uv)) {
      return false;
    }
    if (doc.version == 3 && !sc.read_boolean(has_normals)) return false;
    if (nodes < 0 || tris < 0) return sc.fail_malformed(sc.label() + ".sizes must be nonnegative");
    int64_t tri_ints = 0;
    int64_t node_reals = 0;
    if (!checked_mul_i64(tris, 3, tri_ints) || !sc.require_payload(tri_ints, sc.label()) ||
        !checked_mul_i64(nodes, has_uv != 0 ? 5 : 3, node_reals)) {
      return sc.fail_malformed(sc.label() + ".sizes exceed remaining payload");
    }
    double defl = 0.0;
    if (!sc.read_real(defl) || !sc.skip_reals(node_reals)) return false;
    for (int64_t k = 0; k < tri_ints; ++k) {
      int64_t dummy = 0;
      if (!sc.read_integer(dummy)) return false;
    }
    if (has_normals != 0) {
      int64_t norm_reals = 0;
      if (!checked_mul_i64(nodes, 3, norm_reals) || !sc.skip_reals(norm_reals)) return false;
    }
  }
  doc.derived_triangulations = tri_count;

  // 7. TShapes
  int64_t ts_count = 0;
  if (!sc.read_count("TShapes", ts_count)) return false;
  int64_t min_ts_bytes = 0;
  if (!checked_mul_i64(ts_count, kMinimumTShapeBytes, min_ts_bytes) ||
      !sc.require_payload(min_ts_bytes, "TShapes")) {
    return false;
  }
  doc.tshapes.reserve(static_cast<std::size_t>(ts_count));

  for (int64_t position = 0; position < ts_count; ++position) {
    const int64_t number = ts_count - position;
    sc.set_label("TShapes#" + std::to_string(number));
    std::string_view kind_sv;
    if (!sc.read_word(kind_sv)) return false;
    const int32_t kind_code = shape_kind_code(kind_sv);
    if (kind_code < 0) {
      return sc.fail_malformed(sc.label() + ".shape_kind must be one of Ve..Co; got '" +
                               std::string(kind_sv) + "'");
    }
    sc.set_label("TShapes#" + std::to_string(number) + " " + std::string(kind_sv));
    phx_mc_brep_text_tshape_row ts{};
    ts.kind = kind_code;
    ts.number = number;
    ts.same_parameter = 1;
    ts.same_range = 1;
    ts.degenerated = 0;
    ts.rep_offset = static_cast<int64_t>(doc.reps.size());

    if (kind_code == 0) {  // Ve
      if (!read_tolerance(sc, ts.tolerance)) return false;
      ts.has_tolerance = 1;
      if (!sc.read_real(ts.point[0]) || !sc.read_real(ts.point[1]) || !sc.read_real(ts.point[2])) {
        return false;
      }
      ts.has_point = 1;
      while (true) {
        double pval = 0.0;
        int64_t rkind = 0;
        if (!sc.read_real(pval) || !sc.read_integer(rkind)) return false;
        if (rkind == 0) break;
        int64_t d1 = 0;
        int64_t d2 = 0;
        double dr = 0.0;
        if (rkind == 1) {
          if (!sc.read_integer(d1)) return false;
        } else if (rkind == 2) {
          if (!sc.read_integer(d1) || !sc.read_integer(d2)) return false;
        } else if (rkind == 3) {
          if (!sc.read_real(dr) || !sc.read_integer(d1)) return false;
        } else {
          return sc.fail_malformed(sc.label() +
                                   ".representation_kind must be between 0 and 3; got " +
                                   std::to_string(rkind));
        }
        int64_t loc_dummy = 0;
        if (!sc.read_integer(loc_dummy)) return false;
      }
    } else if (kind_code == 1) {  // Ed
      if (!read_tolerance(sc, ts.tolerance)) return false;
      ts.has_tolerance = 1;
      if (!sc.read_boolean(ts.same_parameter) || !sc.read_boolean(ts.same_range) ||
          !sc.read_boolean(ts.degenerated)) {
        return false;
      }
      while (true) {
        int64_t rkind = 0;
        if (!sc.read_integer(rkind)) return false;
        if (rkind == 0) break;
        if (rkind == 1) {
          phx_mc_brep_text_rep_row rep{};
          rep.kind = 1;
          if (!sc.read_integer(rep.curve) || !sc.read_integer(rep.location) ||
              !sc.read_real(rep.first) || !sc.read_real(rep.last)) {
            return false;
          }
          doc.reps.push_back(rep);
        } else if (rkind == 2 || rkind == 3) {
          phx_mc_brep_text_rep_row rep{};
          rep.kind = static_cast<int32_t>(rkind);
          if (!sc.read_integer(rep.curve)) return false;
          if (rkind == 3) {
            if (!sc.read_integer(rep.second) || !sc.read_regularity()) return false;
          }
          if (!sc.read_integer(rep.surface) || !sc.read_integer(rep.location) ||
              !sc.read_real(rep.first) || !sc.read_real(rep.last)) {
            return false;
          }
          if (doc.version == 2 && !sc.skip_reals(4)) return false;
          doc.reps.push_back(rep);
        } else if (rkind == 4) {
          int64_t d = 0;
          if (!sc.read_regularity() || !sc.read_integer(d) || !sc.read_integer(d) ||
              !sc.read_integer(d) || !sc.read_integer(d)) {
            return false;
          }
        } else if (rkind == 5) {
          int64_t d = 0;
          if (!sc.read_integer(d) || !sc.read_integer(d)) return false;
        } else if (rkind == 6 || rkind == 7) {
          int64_t d = 0;
          if (!sc.read_integer(d)) return false;
          if (rkind == 7 && !sc.read_integer(d)) return false;
          if (!sc.read_integer(d) || !sc.read_integer(d)) return false;
        } else {
          return sc.fail_malformed(sc.label() +
                                   ".representation_kind must be between 0 and 7; got " +
                                   std::to_string(rkind));
        }
      }
    } else if (kind_code == 3) {  // Fa
      int32_t natural = 0;
      if (!sc.read_boolean(natural) || !read_tolerance(sc, ts.tolerance)) return false;
      ts.has_tolerance = 1;
      if (!sc.read_integer(ts.surface) || !sc.read_integer(ts.surface_location)) return false;
      if (sc.peek_word() == "2") {
        int64_t d = 0;
        if (!sc.read_integer(d) || !sc.read_integer(d)) return false;
      }
    }
    ts.rep_count = static_cast<int64_t>(doc.reps.size()) - ts.rep_offset;

    std::string_view flags_sv;
    if (!sc.read_word(flags_sv)) return false;
    bool flags_ok = (flags_sv.size() == 7U);
    for (std::size_t fi = 0; flags_ok && fi < 7U; ++fi) {
      if (flags_sv[fi] != '0' && flags_sv[fi] != '1') flags_ok = false;
    }
    if (!flags_ok) {
      return sc.fail_malformed(sc.label() + ".flags must contain seven binary digits; got '" +
                               std::string(flags_sv) + "'");
    }

    ts.child_offset = static_cast<int64_t>(doc.children.size());
    while (sc.peek_word() != "*") {
      phx_mc_brep_text_ref_row child{};
      if (!read_reference(sc, ts_count, number, child)) return false;
      doc.children.push_back(child);
    }
    if (!sc.expect_keyword("*")) return false;
    ts.child_count = static_cast<int64_t>(doc.children.size()) - ts.child_offset;
    doc.tshapes.push_back(ts);
  }

  // 8. Root reference + EOF check
  sc.set_label("root");
  phx_mc_brep_text_ref_row root_ref{};
  if (!read_reference(sc, ts_count, 0, root_ref)) return false;
  doc.root_orientation = root_ref.orientation;
  doc.root_number = root_ref.number;
  doc.root_location = root_ref.location;

  const std::string_view trailing = sc.peek_word();
  if (!trailing.empty()) {
    return sc.fail_malformed("brep.trailing_content must be empty after the root reference; got '" +
                             std::string(trailing) + "'");
  }
  return true;
}

bool analyze_brep_text_topology(const BrepTextDocument& doc, std::vector<uint8_t>& out_reachable,
                                std::vector<uint8_t>& out_free_shape) {
  const int64_t n = static_cast<int64_t>(doc.tshapes.size());
  out_reachable.assign(static_cast<std::size_t>(n), uint8_t{0});
  out_free_shape.assign(static_cast<std::size_t>(n), uint8_t{0});
  if (n == 0 || doc.root_number <= 0 || doc.root_number > n) return false;

  // TShape number `num` (1..N) sits at index `n - num` in doc.tshapes.
  auto shape_at = [&](int64_t num) -> const phx_mc_brep_text_tshape_row& {
    return doc.tshapes[static_cast<std::size_t>(n - num)];
  };

  // 1. Iterative reachability from root.
  std::vector<int64_t> pending;
  pending.push_back(doc.root_number);
  while (!pending.empty()) {
    const int64_t num = pending.back();
    pending.pop_back();
    if (num <= 0 || num > n) return false;
    if (out_reachable[static_cast<std::size_t>(num - 1)] != 0) continue;
    out_reachable[static_cast<std::size_t>(num - 1)] = 1;
    const auto& ts = shape_at(num);
    for (int64_t k = ts.child_count - 1; k >= 0; --k) {
      pending.push_back(doc.children[static_cast<std::size_t>(ts.child_offset + k)].number);
    }
  }

  // 2. Body members: reachable descendants of any reachable Solid (kind == 5).
  std::vector<uint8_t> body_members(static_cast<std::size_t>(n), uint8_t{0});
  for (int64_t num = 1; num <= n; ++num) {
    if (out_reachable[static_cast<std::size_t>(num - 1)] == 0) continue;
    const auto& ts = shape_at(num);
    if (ts.kind == 5) {
      for (int64_t k = 0; k < ts.child_count; ++k) {
        pending.push_back(doc.children[static_cast<std::size_t>(ts.child_offset + k)].number);
      }
    }
  }
  while (!pending.empty()) {
    const int64_t num = pending.back();
    pending.pop_back();
    if (num <= 0 || num > n) return false;
    if (body_members[static_cast<std::size_t>(num - 1)] != 0) continue;
    body_members[static_cast<std::size_t>(num - 1)] = 1;
    const auto& ts = shape_at(num);
    for (int64_t k = 0; k < ts.child_count; ++k) {
      pending.push_back(doc.children[static_cast<std::size_t>(ts.child_offset + k)].number);
    }
  }

  // 3. Free shapes in descending number order (children always have number > parent).
  for (int64_t num = n; num >= 1; --num) {
    if (out_reachable[static_cast<std::size_t>(num - 1)] == 0) continue;
    const auto& ts = shape_at(num);
    if (body_members[static_cast<std::size_t>(num - 1)] != 0 || ts.kind == 5) {
      out_free_shape[static_cast<std::size_t>(num - 1)] = 0;
    } else if (ts.kind == 6 || ts.kind == 7) {  // CS or Co
      uint8_t any_free = 0;
      for (int64_t k = 0; k < ts.child_count; ++k) {
        const int64_t cnum = doc.children[static_cast<std::size_t>(ts.child_offset + k)].number;
        if (out_free_shape[static_cast<std::size_t>(cnum - 1)] != 0) {
          any_free = 1;
          break;
        }
      }
      out_free_shape[static_cast<std::size_t>(num - 1)] = any_free;
    } else {
      out_free_shape[static_cast<std::size_t>(num - 1)] = 1;
    }
  }
  return true;
}

int32_t serialize_brep_text(const phx_mc_brep_text_serialize_request& req, std::string& out) {
  const char* header = nullptr;
  if (req.version == 1) {
    header = "CASCADE Topology V1, (c) Matra-Datavision";
  } else if (req.version == 2) {
    header = "CASCADE Topology V2, (c) Matra-Datavision";
  } else if (req.version == 3) {
    header = "CASCADE Topology V3, (c) Open Cascade";
  } else {
    return PHX_MC_INVALID_ARGUMENT;
  }
  const char root_oc = orientation_char(req.root_orientation);
  if (root_oc == '\0' || req.location_count < 0 || req.curve2d_count < 0 || req.curve3d_count < 0 ||
      req.surface_count < 0 || req.record_count <= 0 || req.root_record_index < 0 ||
      req.root_record_index >= req.record_count) {
    return PHX_MC_INVALID_ARGUMENT;
  }

  auto validate_csr = [](int64_t count, const int64_t* offsets, const char* bytes) -> bool {
    if (count == 0) return true;
    if (offsets == nullptr || offsets[0] != 0) return false;
    for (int64_t i = 0; i < count; ++i) {
      if (offsets[i + 1] < offsets[i]) return false;
    }
    return offsets[count] == 0 || bytes != nullptr;
  };
  if (!validate_csr(req.location_count, req.location_offsets, req.location_bytes) ||
      !validate_csr(req.curve2d_count, req.curve2d_offsets, req.curve2d_bytes) ||
      !validate_csr(req.curve3d_count, req.curve3d_offsets, req.curve3d_bytes) ||
      !validate_csr(req.surface_count, req.surface_offsets, req.surface_bytes) ||
      !validate_csr(req.record_count, req.record_geom_offsets, req.record_geom_bytes) ||
      req.record_kinds == nullptr || req.record_flags_7 == nullptr ||
      req.record_child_offsets == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (req.record_child_offsets[0] != 0) return PHX_MC_INVALID_INPUT;
  const int64_t total_children = req.record_child_offsets[req.record_count];
  if (total_children < 0 || (total_children > 0 && (req.child_orientations == nullptr ||
                                                    req.child_record_indices == nullptr ||
                                                    req.child_locations == nullptr))) {
    return PHX_MC_INVALID_ARGUMENT;
  }

  auto append_i64 = [&](int64_t v) {
    char buf[32];
    const auto r = std::to_chars(buf, buf + sizeof(buf), v);
    if (r.ec == std::errc()) out.append(buf, static_cast<std::size_t>(r.ptr - buf));
  };

  auto append_section = [&](const char* title, int64_t count, const int64_t* offs,
                            const char* bytes) {
    out.append(title);
    out.push_back(' ');
    append_i64(count);
    out.push_back('\n');
    for (int64_t i = 0; i < count; ++i) {
      const int64_t b = offs[i];
      const int64_t e = offs[i + 1];
      if (e > b) out.append(bytes + b, static_cast<std::size_t>(e - b));
      out.push_back('\n');
    }
  };

  out.clear();
  out.reserve(static_cast<std::size_t>(req.record_count) * 64U + 256U);
  out.append("DBRep_DrawableShape\n\n");
  out.append(header);
  out.push_back('\n');
  append_section("Locations", req.location_count, req.location_offsets, req.location_bytes);
  append_section("Curve2ds", req.curve2d_count, req.curve2d_offsets, req.curve2d_bytes);
  append_section("Curves", req.curve3d_count, req.curve3d_offsets, req.curve3d_bytes);
  out.append("Polygon3D 0\nPolygonOnTriangulations 0\n");
  append_section("Surfaces", req.surface_count, req.surface_offsets, req.surface_bytes);
  out.append("Triangulations 0\n\nTShapes ");
  append_i64(req.record_count);
  out.push_back('\n');

  const int64_t count = req.record_count;
  for (int64_t i = 0; i < count; ++i) {
    const char* kname = shape_kind_name(req.record_kinds[i]);
    if (kname == nullptr) return PHX_MC_INVALID_INPUT;
    out.append(kname);
    out.push_back('\n');
    const int64_t gb = req.record_geom_offsets[i];
    const int64_t ge = req.record_geom_offsets[i + 1];
    if (ge > gb) out.append(req.record_geom_bytes + gb, static_cast<std::size_t>(ge - gb));
    out.append("\n\n");
    out.append(req.record_flags_7 + i * 7, 7U);
    out.push_back('\n');

    const int64_t cb = req.record_child_offsets[i];
    const int64_t ce = req.record_child_offsets[i + 1];
    if (ce < cb) return PHX_MC_INVALID_INPUT;
    for (int64_t c = cb; c < ce; ++c) {
      const char oc = orientation_char(req.child_orientations[c]);
      if (oc == '\0') return PHX_MC_INVALID_INPUT;
      if (c > cb) out.push_back(' ');
      out.push_back(oc);
      append_i64(count - req.child_record_indices[c]);
      out.push_back(' ');
      append_i64(req.child_locations[c]);
    }
    if (ce > cb) out.push_back(' ');
    out.append("*\n");
  }
  out.push_back('\n');
  out.push_back(root_oc);
  append_i64(count - req.root_record_index);
  out.push_back(' ');
  append_i64(req.root_location);
  out.push_back('\n');
  return PHX_MC_OK;
}

}  // namespace phx::mc::codec

// ============================================================================
// Layer 1 (phx_cadcore) C ABI Entry Points
// ============================================================================

struct phx_mc_brep_text_doc {
  phx::mc::codec::BrepTextDocument doc;
  phx::mc::codec::BrepTextParseError err;
  bool ok = false;
};

struct phx_mc_brep_text_bytes {
  std::string data;
};

extern "C" {

int32_t phx_mc_brep_text_parse(const char* data, int64_t length, phx_mc_brep_text_doc** out_doc,
                               phx_mc_brep_text_summary* summary) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_doc != nullptr) *out_doc = nullptr;
    if (summary == nullptr) return PHX_MC_INVALID_ARGUMENT;
    std::memset(summary, 0, sizeof(*summary));
    if (length < 0 || (length > 0 && data == nullptr)) return PHX_MC_INVALID_ARGUMENT;

    auto handle = std::make_unique<phx_mc_brep_text_doc>();
    handle->ok = phx::mc::codec::parse_brep_text(data, length, handle->doc, handle->err);

    summary->version = handle->doc.version;
    summary->error_kind = handle->err.kind;
    summary->error_byte_offset = handle->err.byte_offset;
    summary->derived_polygon3d = handle->doc.derived_polygon3d;
    summary->derived_polygon_on_tri = handle->doc.derived_polygon_on_tri;
    summary->derived_triangulations = handle->doc.derived_triangulations;
    summary->location_count = static_cast<int64_t>(handle->doc.locations.size());
    summary->location_factor_count = static_cast<int64_t>(handle->doc.location_factors.size());
    summary->curve2d_count = static_cast<int64_t>(handle->doc.curves2d.size());
    summary->curve3d_count = static_cast<int64_t>(handle->doc.curves3d.size());
    summary->swept_curve_count = static_cast<int64_t>(handle->doc.swept_curves.size());
    summary->curve_wrapper_count = static_cast<int64_t>(handle->doc.curve_wrappers.size());
    summary->surface_count = static_cast<int64_t>(handle->doc.surfaces.size());
    summary->surface_wrapper_count = static_cast<int64_t>(handle->doc.surface_wrappers.size());
    summary->real_arena_count = static_cast<int64_t>(handle->doc.real_arena.size());
    summary->int_arena_count = static_cast<int64_t>(handle->doc.int_arena.size());
    summary->tshape_count = static_cast<int64_t>(handle->doc.tshapes.size());
    summary->rep_count = static_cast<int64_t>(handle->doc.reps.size());
    summary->child_count = static_cast<int64_t>(handle->doc.children.size());
    summary->root_orientation = handle->doc.root_orientation;
    summary->root_number = handle->doc.root_number;
    summary->root_location = handle->doc.root_location;
    summary->error_entity_length = static_cast<int64_t>(handle->err.entity.size());
    summary->error_message_length = static_cast<int64_t>(handle->err.message.size());

    const bool ok = handle->ok;
    if (out_doc != nullptr) {
      *out_doc = handle.release();
    }
    return ok ? PHX_MC_OK : PHX_MC_INVALID_INPUT;
  });
}

int32_t phx_mc_brep_text_error_detail(const phx_mc_brep_text_doc* doc, int64_t entity_capacity,
                                      char* entity, int64_t message_capacity, char* message) {
  return phx::mc::guarded([&]() -> int32_t {
    if (doc == nullptr || entity_capacity < 0 || message_capacity < 0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const auto ent_len = static_cast<int64_t>(doc->err.entity.size());
    const auto msg_len = static_cast<int64_t>(doc->err.message.size());
    if (entity_capacity < ent_len || message_capacity < msg_len) {
      return PHX_MC_CAPACITY_EXCEEDED;
    }
    if ((ent_len > 0 && entity == nullptr) || (msg_len > 0 && message == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (ent_len > 0) std::memcpy(entity, doc->err.entity.data(), static_cast<std::size_t>(ent_len));
    if (msg_len > 0) {
      std::memcpy(message, doc->err.message.data(), static_cast<std::size_t>(msg_len));
    }
    return PHX_MC_OK;
  });
}

int32_t phx_mc_brep_text_export(const phx_mc_brep_text_doc* doc,
                                const phx_mc_brep_text_export_arrays* arrays) {
  return phx::mc::guarded([&]() -> int32_t {
    if (doc == nullptr || !doc->ok || arrays == nullptr) return PHX_MC_INVALID_ARGUMENT;
    const auto& d = doc->doc;
    if (arrays->location_capacity < static_cast<int64_t>(d.locations.size()) ||
        arrays->location_factor_capacity < static_cast<int64_t>(d.location_factors.size()) ||
        arrays->curve2d_capacity < static_cast<int64_t>(d.curves2d.size()) ||
        arrays->curve3d_capacity < static_cast<int64_t>(d.curves3d.size()) ||
        arrays->swept_curve_capacity < static_cast<int64_t>(d.swept_curves.size()) ||
        arrays->curve_wrapper_capacity < static_cast<int64_t>(d.curve_wrappers.size()) ||
        arrays->surface_capacity < static_cast<int64_t>(d.surfaces.size()) ||
        arrays->surface_wrapper_capacity < static_cast<int64_t>(d.surface_wrappers.size()) ||
        arrays->real_arena_capacity < static_cast<int64_t>(d.real_arena.size()) ||
        arrays->int_arena_capacity < static_cast<int64_t>(d.int_arena.size()) ||
        arrays->tshape_capacity < static_cast<int64_t>(d.tshapes.size()) ||
        arrays->rep_capacity < static_cast<int64_t>(d.reps.size()) ||
        arrays->child_capacity < static_cast<int64_t>(d.children.size())) {
      return PHX_MC_CAPACITY_EXCEEDED;
    }
    if (!phx::mc::output_bank_valid(d.locations, arrays->locations) ||
        !phx::mc::output_bank_valid(d.location_factors, arrays->location_factors) ||
        !phx::mc::output_bank_valid(d.curves2d, arrays->curves2d) ||
        !phx::mc::output_bank_valid(d.curves3d, arrays->curves3d) ||
        !phx::mc::output_bank_valid(d.swept_curves, arrays->swept_curves) ||
        !phx::mc::output_bank_valid(d.curve_wrappers, arrays->curve_wrappers) ||
        !phx::mc::output_bank_valid(d.surfaces, arrays->surfaces) ||
        !phx::mc::output_bank_valid(d.surface_wrappers, arrays->surface_wrappers) ||
        !phx::mc::output_bank_valid(d.real_arena, arrays->real_arena) ||
        !phx::mc::output_bank_valid(d.int_arena, arrays->int_arena) ||
        !phx::mc::output_bank_valid(d.tshapes, arrays->tshapes) ||
        !phx::mc::output_bank_valid(d.reps, arrays->reps) ||
        !phx::mc::output_bank_valid(d.children, arrays->children)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    phx::mc::copy_output_bank(d.locations, arrays->locations);
    phx::mc::copy_output_bank(d.location_factors, arrays->location_factors);
    phx::mc::copy_output_bank(d.curves2d, arrays->curves2d);
    phx::mc::copy_output_bank(d.curves3d, arrays->curves3d);
    phx::mc::copy_output_bank(d.swept_curves, arrays->swept_curves);
    phx::mc::copy_output_bank(d.curve_wrappers, arrays->curve_wrappers);
    phx::mc::copy_output_bank(d.surfaces, arrays->surfaces);
    phx::mc::copy_output_bank(d.surface_wrappers, arrays->surface_wrappers);
    phx::mc::copy_output_bank(d.real_arena, arrays->real_arena);
    phx::mc::copy_output_bank(d.int_arena, arrays->int_arena);
    phx::mc::copy_output_bank(d.tshapes, arrays->tshapes);
    phx::mc::copy_output_bank(d.reps, arrays->reps);
    phx::mc::copy_output_bank(d.children, arrays->children);
    return PHX_MC_OK;
  });
}

int32_t phx_mc_brep_text_analyze_topology(const phx_mc_brep_text_doc* doc, int64_t tshape_capacity,
                                          uint8_t* out_reachable, uint8_t* out_free_shape) {
  return phx::mc::guarded([&]() -> int32_t {
    if (doc == nullptr || !doc->ok || tshape_capacity < 0) return PHX_MC_INVALID_ARGUMENT;
    const auto n = static_cast<int64_t>(doc->doc.tshapes.size());
    if (tshape_capacity < n) return PHX_MC_CAPACITY_EXCEEDED;
    if (n > 0 && (out_reachable == nullptr || out_free_shape == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    std::vector<uint8_t> reachable;
    std::vector<uint8_t> free_shape;
    if (!phx::mc::codec::analyze_brep_text_topology(doc->doc, reachable, free_shape)) {
      return PHX_MC_INVALID_INPUT;
    }
    phx::mc::copy_output_bank(reachable, out_reachable);
    phx::mc::copy_output_bank(free_shape, out_free_shape);
    return PHX_MC_OK;
  });
}

void phx_mc_brep_text_free(phx_mc_brep_text_doc* doc) { delete doc; }

int32_t phx_mc_brep_text_serialize(const phx_mc_brep_text_serialize_request* request,
                                   phx_mc_brep_text_bytes** out_bytes) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_bytes != nullptr) *out_bytes = nullptr;
    if (request == nullptr || out_bytes == nullptr) return PHX_MC_INVALID_ARGUMENT;
    auto handle = std::make_unique<phx_mc_brep_text_bytes>();
    const int32_t rc = phx::mc::codec::serialize_brep_text(*request, handle->data);
    if (rc != PHX_MC_OK) return rc;
    *out_bytes = handle.release();
    return PHX_MC_OK;
  });
}

int64_t phx_mc_brep_text_bytes_size(const phx_mc_brep_text_bytes* buf) {
  return (buf == nullptr) ? -1 : static_cast<int64_t>(buf->data.size());
}

int32_t phx_mc_brep_text_bytes_copy(const phx_mc_brep_text_bytes* buf, int64_t capacity,
                                    char* out_data) {
  return phx::mc::guarded([&]() -> int32_t {
    if (buf == nullptr || capacity < 0) return PHX_MC_INVALID_ARGUMENT;
    const auto sz = static_cast<int64_t>(buf->data.size());
    if (capacity < sz) return PHX_MC_CAPACITY_EXCEEDED;
    if (sz > 0 && out_data == nullptr) return PHX_MC_INVALID_ARGUMENT;
    if (sz > 0) std::memcpy(out_data, buf->data.data(), static_cast<std::size_t>(sz));
    return PHX_MC_OK;
  });
}

void phx_mc_brep_text_bytes_free(phx_mc_brep_text_bytes* buf) { delete buf; }

}  // extern "C"
