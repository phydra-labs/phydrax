// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Fast overflow-checked C++20 parser and ASCII serializer for OpenFOAM polyMesh.

#include "mesh_io_codecs.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "floating_point_mode.hpp"

namespace phx::mc::mesh_io {

namespace {

inline bool is_of_ws(unsigned char c) noexcept {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

bool set_of_err(OpenFoamResult& out, int32_t kind, std::string msg) {
  out.error_kind = kind;
  out.error_message = std::move(msg);
  return false;
}

bool skip_ws_and_comments(const char* data, int64_t length, int64_t& pos, OpenFoamResult& out) {
  while (pos < length) {
    const unsigned char ch = static_cast<unsigned char>(data[pos]);
    if (is_of_ws(ch)) {
      ++pos;
    } else if (ch == '/' && pos + 1 < length && data[pos + 1] == '/') {
      pos += 2;
      while (pos < length && data[pos] != '\n')
        ++pos;
      if (pos < length) ++pos;
    } else if (ch == '/' && pos + 1 < length && data[pos + 1] == '*') {
      pos += 2;
      bool found = false;
      while (pos + 1 < length) {
        if (data[pos] == '*' && data[pos + 1] == '/') {
          pos += 2;
          found = true;
          break;
        }
        ++pos;
      }
      if (!found) {
        return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "Unterminated OpenFOAM /* comment.");
      }
    } else {
      break;
    }
  }
  return true;
}

std::string_view trim_ws(std::string_view sv) noexcept {
  while (!sv.empty() && is_of_ws(static_cast<unsigned char>(sv.front())))
    sv.remove_prefix(1);
  while (!sv.empty() && is_of_ws(static_cast<unsigned char>(sv.back())))
    sv.remove_suffix(1);
  return sv;
}

bool strip_comments_to_string(const char* data, int64_t start, int64_t end, std::string& dst,
                              OpenFoamResult& out) {
  dst.clear();
  dst.reserve(static_cast<std::size_t>(end - start));
  int64_t pos = start;
  while (pos < end) {
    if (data[pos] == '/' && pos + 1 < end && data[pos + 1] == '/') {
      pos += 2;
      while (pos < end && data[pos] != '\n')
        ++pos;
      dst.push_back(' ');
    } else if (data[pos] == '/' && pos + 1 < end && data[pos + 1] == '*') {
      pos += 2;
      bool closed = false;
      while (pos + 1 < end) {
        if (data[pos] == '*' && data[pos + 1] == '/') {
          pos += 2;
          closed = true;
          break;
        }
        ++pos;
      }
      if (!closed) {
        return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "Unterminated OpenFOAM /* comment.");
      }
      dst.push_back(' ');
    } else {
      dst.push_back(data[pos]);
      ++pos;
    }
  }
  return true;
}

// Parse FoamFile { ... } header, extracting `format` (default "ascii") and body start position.
bool parse_foam_header(const char* data, int64_t length, int64_t& body_pos, OpenFoamResult& out) {
  int64_t pos = 0;
  if (!skip_ws_and_comments(data, length, pos, out)) return false;
  if (length - pos < 8 || std::memcmp(data + pos, "FoamFile", 8) != 0) {
    return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "OpenFOAM file is missing FoamFile header.");
  }
  pos += 8;
  if (!skip_ws_and_comments(data, length, pos, out)) return false;
  if (pos >= length || data[pos] != '{') {
    return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "FoamFile header must open with '{'.");
  }
  const int64_t start = pos + 1;
  int64_t cursor = start;
  int64_t depth = 1;
  while (cursor < length && depth > 0) {
    if (!skip_ws_and_comments(data, length, cursor, out)) return false;
    if (cursor >= length) break;
    if (data[cursor] == '{') {
      ++depth;
    } else if (data[cursor] == '}') {
      --depth;
      if (depth == 0) break;
    }
    ++cursor;
  }
  if (depth != 0) {
    return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "Unterminated FoamFile header block.");
  }
  if (!is_valid_utf8(data + start, cursor - start)) {
    return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "FoamFile header is not valid UTF-8.");
  }
  std::string cleaned;
  if (!strip_comments_to_string(data, start, cursor, cleaned, out)) return false;

  std::string fmt = "ascii";
  std::size_t stmt_pos = 0;
  while (stmt_pos < cleaned.size()) {
    std::size_t semi = cleaned.find(';', stmt_pos);
    if (semi == std::string::npos) semi = cleaned.size();
    const std::string_view stmt =
        trim_ws(std::string_view(cleaned).substr(stmt_pos, semi - stmt_pos));
    stmt_pos = (semi < cleaned.size()) ? semi + 1U : cleaned.size();
    if (stmt.empty()) continue;
    std::size_t sp = 0;
    while (sp < stmt.size() && !is_of_ws(static_cast<unsigned char>(stmt[sp])))
      ++sp;
    if (sp < stmt.size()) {
      const std::string_view key = stmt.substr(0, sp);
      std::string_view val = trim_ws(stmt.substr(sp));
      if (val.size() >= 2U && val.front() == '"' && val.back() == '"') {
        val = val.substr(1, val.size() - 2U);
      }
      if (key == "format") {
        fmt.assign(val.data(), val.size());
      }
    }
  }
  if (fmt == "ascii") {
    out.format_kind = 0;
  } else if (fmt == "binary") {
    out.format_kind = 1;
  } else {
    out.format_kind = 2;
    return set_of_err(out, PHX_MC_IO_ERR_INVALID_FORMAT, "Unsupported OpenFOAM format: " + fmt);
  }
  body_pos = cursor + 1;
  return true;
}

bool read_ascii_count_and_open_paren(const char* data, int64_t length, int64_t& pos,
                                     int64_t& out_count, OpenFoamResult& out) {
  if (!skip_ws_and_comments(data, length, pos, out)) return false;
  const int64_t start = pos;
  while (pos < length && data[pos] >= '0' && data[pos] <= '9')
    ++pos;
  if (pos == start) {
    return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "Expected integer count in OpenFOAM list.");
  }
  int64_t cnt = 0;
  if (!phx::mc::codec::detail::parse_int64_strict(data + start, data + pos, cnt) || cnt < 0) {
    return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "Invalid integer count in OpenFOAM list.");
  }
  if (!skip_ws_and_comments(data, length, pos, out)) return false;
  if (pos >= length || data[pos] != '(') {
    return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "Expected '(' opening OpenFOAM list.");
  }
  ++pos;
  out_count = cnt;
  return true;
}

bool read_token(const char* data, int64_t length, int64_t& pos, const char*& tok_begin,
                const char*& tok_end, OpenFoamResult& out) {
  if (!skip_ws_and_comments(data, length, pos, out)) return false;
  if (pos >= length) return false;
  tok_begin = data + pos;
  while (pos < length) {
    const unsigned char c = static_cast<unsigned char>(data[pos]);
    if (is_of_ws(c) || c == '(' || c == ')' || c == '{' || c == '}' || c == ';') break;
    if (c == '/' && pos + 1 < length && (data[pos + 1] == '/' || data[pos + 1] == '*')) break;
    ++pos;
  }
  tok_end = data + pos;
  return tok_end > tok_begin;
}

int64_t append_arena_str(std::string& arena, std::string_view sv) {
  const int64_t off = static_cast<int64_t>(arena.size());
  arena.append(sv.data(), sv.size());
  return off;
}

}  // namespace

bool of_parse_points(const char* data, int64_t length, int64_t max_vertices, OpenFoamResult& out) {
  out = OpenFoamResult{};
  if (max_vertices <= 0) {
    return set_of_err(out, PHX_MC_IO_ERR_LIMIT, "OpenFOAM max_vertices must be positive.");
  }
  const GradualNearestScope fp_mode;
  if (!fp_mode.established()) {
    return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "Failed to establish binary64 mode.");
  }

  int64_t pos = 0;
  if (!parse_foam_header(data, length, pos, out)) return false;

  if (out.format_kind == 1) {
    int64_t count = 0;
    if (!read_ascii_count_and_open_paren(data, length, pos, count, out)) return false;
    int64_t comps = 0;
    int64_t nbytes = 0;
    if (!checked_mul_i64(count, 3, comps) || !checked_mul_i64(comps, 8, nbytes) ||
        nbytes >= length - pos) {
      return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "Truncated OpenFOAM binary list.");
    }
    if (data[pos + nbytes] != ')') {
      return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "OpenFOAM binary list missing closing ')'.");
    }
    if (count <= 0 || count > max_vertices) {
      return set_of_err(out, PHX_MC_IO_ERR_LIMIT, "OpenFOAM points count out of bounds.");
    }
    out.points.resize(static_cast<std::size_t>(comps));
    std::memcpy(out.points.data(), data + pos, static_cast<std::size_t>(nbytes));
    for (const double v : out.points) {
      if (!std::isfinite(v)) {
        out.points.clear();
        return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "OpenFOAM points must be finite.");
      }
    }
    return true;
  }

  // ASCII points
  if (!is_valid_ascii(data + pos, length - pos)) {
    return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "OpenFOAM ASCII points contains non-ASCII.");
  }
  int64_t count = 0;
  if (!read_ascii_count_and_open_paren(data, length, pos, count, out)) {
    return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "Invalid ASCII OpenFOAM points list.");
  }
  if (count <= 0 || count > max_vertices) {
    return set_of_err(out, PHX_MC_IO_ERR_LIMIT, "OpenFOAM points count out of bounds.");
  }
  // Each ASCII triple `(x y z)` requires at least 7 bytes `(0 0 0)`.
  int64_t min_bytes = 0;
  if (!checked_mul_i64(count, 7, min_bytes) || min_bytes > length - pos) {
    return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "OpenFOAM points count mismatch.");
  }
  int64_t comps = 0;
  if (!checked_mul_i64(count, 3, comps)) {
    return set_of_err(out, PHX_MC_IO_ERR_LIMIT, "OpenFOAM points count overflow.");
  }
  out.points.resize(static_cast<std::size_t>(comps));
  for (int64_t i = 0; i < count; ++i) {
    if (!skip_ws_and_comments(data, length, pos, out)) return false;
    if (pos >= length || data[pos] != '(') {
      return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "OpenFOAM points count mismatch.");
    }
    ++pos;
    for (int c = 0; c < 3; ++c) {
      const char* tb = nullptr;
      const char* te = nullptr;
      if (!read_token(data, length, pos, tb, te, out)) {
        return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "OpenFOAM point must have 3 coordinates.");
      }
      double val = 0.0;
      if (!parse_ascii_real_token(tb, te, val) || !std::isfinite(val)) {
        return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "OpenFOAM points must be finite.");
      }
      out.points[static_cast<std::size_t>(i * 3 + c)] = val;
    }
    if (!skip_ws_and_comments(data, length, pos, out)) return false;
    if (pos >= length || data[pos] != ')') {
      return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "OpenFOAM point must have 3 coordinates.");
    }
    ++pos;
  }
  if (!skip_ws_and_comments(data, length, pos, out)) return false;
  if (pos >= length || data[pos] != ')') {
    return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "OpenFOAM points count mismatch.");
  }
  return true;
}

bool of_parse_label_list(const char* data, int64_t length, int64_t max_count, bool allow_empty,
                         OpenFoamResult& out) {
  out = OpenFoamResult{};
  if (max_count <= 0) {
    return set_of_err(out, PHX_MC_IO_ERR_LIMIT, "OpenFOAM max_count must be positive.");
  }
  int64_t pos = 0;
  if (!parse_foam_header(data, length, pos, out)) return false;

  if (out.format_kind == 1) {
    int64_t count = 0;
    if (!read_ascii_count_and_open_paren(data, length, pos, count, out)) return false;
    int64_t nbytes = 0;
    if (!checked_mul_i64(count, 4, nbytes) || nbytes >= length - pos) {
      return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "Truncated OpenFOAM binary list.");
    }
    if (data[pos + nbytes] != ')') {
      return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "OpenFOAM binary list missing closing ')'.");
    }
    if ((!allow_empty && count == 0) || count > max_count) {
      return set_of_err(out, PHX_MC_IO_ERR_LIMIT, "OpenFOAM labelList count out of bounds.");
    }
    out.labels.resize(static_cast<std::size_t>(count));
    if (nbytes > 0) {
      std::memcpy(out.labels.data(), data + pos, static_cast<std::size_t>(nbytes));
    }
    return true;
  }

  // ASCII labelList
  if (!is_valid_ascii(data + pos, length - pos)) {
    return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "OpenFOAM ASCII labelList contains non-ASCII.");
  }
  int64_t count = 0;
  if (!read_ascii_count_and_open_paren(data, length, pos, count, out)) {
    return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "Invalid ASCII OpenFOAM labelList.");
  }
  if ((!allow_empty && count == 0) || count > max_count) {
    return set_of_err(out, PHX_MC_IO_ERR_LIMIT, "OpenFOAM labelList count out of bounds.");
  }
  if (count > length - pos) {
    return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "OpenFOAM labelList entry count mismatch.");
  }
  out.labels.resize(static_cast<std::size_t>(count));
  for (int64_t i = 0; i < count; ++i) {
    const char* tb = nullptr;
    const char* te = nullptr;
    if (!read_token(data, length, pos, tb, te, out)) {
      return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "OpenFOAM labelList entry count mismatch.");
    }
    int64_t val = 0;
    if (!phx::mc::codec::detail::parse_int64_strict(tb, te, val) ||
        val < std::numeric_limits<int32_t>::min() || val > std::numeric_limits<int32_t>::max()) {
      return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "Invalid integer in OpenFOAM labelList.");
    }
    out.labels[static_cast<std::size_t>(i)] = static_cast<int32_t>(val);
  }
  if (!skip_ws_and_comments(data, length, pos, out)) return false;
  if (pos >= length || data[pos] != ')') {
    return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "OpenFOAM labelList entry count mismatch.");
  }
  return true;
}

bool of_parse_faces(const char* data, int64_t length, int64_t max_faces, OpenFoamResult& out) {
  out = OpenFoamResult{};
  if (max_faces <= 0) {
    return set_of_err(out, PHX_MC_IO_ERR_LIMIT, "OpenFOAM max_faces must be positive.");
  }
  int64_t pos = 0;
  if (!parse_foam_header(data, length, pos, out)) return false;

  if (out.format_kind == 1) {
    int64_t off_count = 0;
    if (!read_ascii_count_and_open_paren(data, length, pos, off_count, out)) return false;
    int64_t off_bytes = 0;
    if (!checked_mul_i64(off_count, 4, off_bytes) || off_bytes >= length - pos) {
      return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "Truncated OpenFOAM binary list.");
    }
    if (data[pos + off_bytes] != ')') {
      return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "OpenFOAM binary list missing closing ')'.");
    }
    const char* off_ptr = data + pos;
    pos += off_bytes + 1;

    int64_t vert_count = 0;
    if (!read_ascii_count_and_open_paren(data, length, pos, vert_count, out)) return false;
    int64_t vert_bytes = 0;
    if (!checked_mul_i64(vert_count, 4, vert_bytes) || vert_bytes >= length - pos) {
      return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "Truncated OpenFOAM binary list.");
    }
    if (data[pos + vert_bytes] != ')') {
      return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "OpenFOAM binary list missing closing ')'.");
    }
    if (off_count < 2) {
      return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "Invalid binary OpenFOAM faces CSR offsets.");
    }
    const int64_t n_faces = off_count - 1;
    if (n_faces > max_faces) {
      return set_of_err(out, PHX_MC_IO_ERR_LIMIT, "OpenFOAM face count exceeds maximum_faces.");
    }
    out.face_offsets.resize(static_cast<std::size_t>(off_count));
    for (int64_t i = 0; i < off_count; ++i) {
      out.face_offsets[static_cast<std::size_t>(i)] =
          static_cast<int64_t>(read_le<int32_t>(off_ptr + i * 4));
    }
    if (out.face_offsets.front() != 0 || out.face_offsets.back() != vert_count) {
      out.face_offsets.clear();
      return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "Invalid binary OpenFOAM faces CSR offsets.");
    }
    for (int64_t i = 0; i < n_faces; ++i) {
      if (out.face_offsets[static_cast<std::size_t>(i + 1)] -
              out.face_offsets[static_cast<std::size_t>(i)] <
          3) {
        out.face_offsets.clear();
        return set_of_err(out, PHX_MC_IO_ERR_MALFORMED,
                          "OpenFOAM faces must have at least 3 vertices.");
      }
    }
    out.face_vertices.resize(static_cast<std::size_t>(vert_count));
    if (vert_bytes > 0) {
      std::memcpy(out.face_vertices.data(), data + pos, static_cast<std::size_t>(vert_bytes));
    }
    return true;
  }

  // ASCII faces
  if (!is_valid_ascii(data + pos, length - pos)) {
    return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "OpenFOAM ASCII faces contains non-ASCII.");
  }
  int64_t count = 0;
  if (!read_ascii_count_and_open_paren(data, length, pos, count, out)) {
    return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "Invalid ASCII OpenFOAM faces list.");
  }
  if (count <= 0 || count > max_faces) {
    return set_of_err(out, PHX_MC_IO_ERR_LIMIT, "OpenFOAM face count out of bounds.");
  }
  // Each ASCII face `3(0 1 2)` requires at least 8 bytes.
  int64_t min_bytes = 0;
  if (!checked_mul_i64(count, 8, min_bytes) || min_bytes > length - pos) {
    return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "OpenFOAM faces count mismatch.");
  }
  out.face_offsets.reserve(static_cast<std::size_t>(count) + 1U);
  out.face_offsets.push_back(0);
  out.face_vertices.reserve(static_cast<std::size_t>(count) * 4U);

  for (int64_t fi = 0; fi < count; ++fi) {
    int64_t k = 0;
    if (!read_ascii_count_and_open_paren(data, length, pos, k, out)) {
      return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "OpenFOAM faces count mismatch.");
    }
    if (k < 3 || k > length - pos) {
      return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "OpenFOAM face vertex count mismatch.");
    }
    for (int64_t j = 0; j < k; ++j) {
      const char* tb = nullptr;
      const char* te = nullptr;
      if (!read_token(data, length, pos, tb, te, out)) {
        return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "OpenFOAM face vertex count mismatch.");
      }
      int64_t val = 0;
      if (!phx::mc::codec::detail::parse_int64_strict(tb, te, val) ||
          val < std::numeric_limits<int32_t>::min() || val > std::numeric_limits<int32_t>::max()) {
        return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "Invalid vertex index in OpenFOAM face.");
      }
      out.face_vertices.push_back(static_cast<int32_t>(val));
    }
    if (!skip_ws_and_comments(data, length, pos, out)) return false;
    if (pos >= length || data[pos] != ')') {
      return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "OpenFOAM face vertex count mismatch.");
    }
    ++pos;
    out.face_offsets.push_back(static_cast<int64_t>(out.face_vertices.size()));
  }
  if (!skip_ws_and_comments(data, length, pos, out)) return false;
  if (pos >= length || data[pos] != ')') {
    return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "OpenFOAM faces count mismatch.");
  }
  return true;
}

bool of_parse_boundary(const char* data, int64_t length, OpenFoamResult& out) {
  out = OpenFoamResult{};
  int64_t pos = 0;
  if (!parse_foam_header(data, length, pos, out)) return false;
  if (!is_valid_utf8(data + pos, length - pos)) {
    return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "OpenFOAM boundary file is not valid UTF-8.");
  }

  int64_t count = 0;
  if (!read_ascii_count_and_open_paren(data, length, pos, count, out)) {
    return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "Invalid OpenFOAM named dictionary list.");
  }
  if (count > length - pos) {
    return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "OpenFOAM boundary count exceeds payload.");
  }
  out.patches.reserve(static_cast<std::size_t>(count));

  for (int64_t pi = 0; pi < count; ++pi) {
    if (!skip_ws_and_comments(data, length, pos, out)) return false;
    if (pos >= length || data[pos] == ')') {
      return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "OpenFOAM boundary entry count mismatch.");
    }
    const int64_t name_start = pos;
    while (pos < length && !is_of_ws(static_cast<unsigned char>(data[pos])) && data[pos] != '{') {
      ++pos;
    }
    const std::string_view name =
        trim_ws(std::string_view(data + name_start, static_cast<std::size_t>(pos - name_start)));
    if (!skip_ws_and_comments(data, length, pos, out)) return false;
    if (pos >= length || data[pos] != '{') {
      return set_of_err(out, PHX_MC_IO_ERR_MALFORMED,
                        "Expected '{' after OpenFOAM boundary entry.");
    }
    const int64_t body_start = pos + 1;
    ++pos;
    int64_t depth = 1;
    while (pos < length && depth > 0) {
      if (!skip_ws_and_comments(data, length, pos, out)) return false;
      if (pos >= length) break;
      if (data[pos] == '{') {
        ++depth;
      } else if (data[pos] == '}') {
        --depth;
        if (depth == 0) break;
      }
      ++pos;
    }
    if (depth != 0) {
      return set_of_err(out, PHX_MC_IO_ERR_MALFORMED,
                        "Unterminated dictionary for OpenFOAM patch.");
    }
    std::string body_clean;
    if (!strip_comments_to_string(data, body_start, pos, body_clean, out)) return false;
    ++pos;  // consume '}'

    std::string p_type;
    std::string p_nb;
    bool has_type = false;
    bool has_nfaces = false;
    bool has_start = false;
    bool has_nb = false;
    int64_t n_faces = 0;
    int64_t start_face = 0;
    std::vector<std::pair<std::string, std::string>> extras;

    std::size_t sp = 0;
    while (sp < body_clean.size()) {
      std::size_t semi = body_clean.find(';', sp);
      if (semi == std::string::npos) semi = body_clean.size();
      const std::string_view stmt = trim_ws(std::string_view(body_clean).substr(sp, semi - sp));
      sp = (semi < body_clean.size()) ? semi + 1U : body_clean.size();
      if (stmt.empty()) continue;
      std::size_t k_end = 0;
      while (k_end < stmt.size() && !is_of_ws(static_cast<unsigned char>(stmt[k_end])))
        ++k_end;
      if (k_end >= stmt.size()) continue;
      const std::string_view key = stmt.substr(0, k_end);
      const std::string_view val = trim_ws(stmt.substr(k_end));
      if (key == "type") {
        p_type.assign(val.data(), val.size());
        has_type = true;
      } else if (key == "nFaces") {
        if (!phx::mc::codec::detail::parse_int64_strict(val, n_faces) || n_faces < 0) {
          return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "Invalid nFaces in OpenFOAM boundary.");
        }
        has_nfaces = true;
      } else if (key == "startFace") {
        if (!phx::mc::codec::detail::parse_int64_strict(val, start_face) || start_face < 0) {
          return set_of_err(out, PHX_MC_IO_ERR_MALFORMED,
                            "Invalid startFace in OpenFOAM boundary.");
        }
        has_start = true;
      } else if (key == "neighbourPatch") {
        p_nb.assign(val.data(), val.size());
        has_nb = true;
      } else {
        // Match Python dict overwrite semantics if duplicate extra key occurs.
        bool replaced = false;
        for (auto& kv : extras) {
          if (kv.first == key) {
            kv.second.assign(val.data(), val.size());
            replaced = true;
            break;
          }
        }
        if (!replaced) {
          extras.emplace_back(std::string(key), std::string(val));
        }
      }
    }
    if (!has_type || !has_nfaces || !has_start) {
      return set_of_err(out, PHX_MC_IO_ERR_MALFORMED,
                        "OpenFOAM boundary patch missing required fields.");
    }
    std::sort(extras.begin(), extras.end());
    phx_mc_of_patch_row row{};
    row.name_offset = append_arena_str(out.string_arena, name);
    row.name_length = static_cast<int64_t>(name.size());
    row.type_offset = append_arena_str(out.string_arena, p_type);
    row.type_length = static_cast<int64_t>(p_type.size());
    if (has_nb) {
      row.neighbour_offset = append_arena_str(out.string_arena, p_nb);
      row.neighbour_length = static_cast<int64_t>(p_nb.size());
    } else {
      row.neighbour_offset = 0;
      row.neighbour_length = -1;
    }
    row.n_faces = n_faces;
    row.start_face = start_face;
    row.extra_offset = static_cast<int64_t>(out.kvs.size());
    row.extra_count = static_cast<int64_t>(extras.size());
    for (const auto& kv : extras) {
      phx_mc_of_kv_row kv_row{};
      kv_row.key_offset = append_arena_str(out.string_arena, kv.first);
      kv_row.key_length = static_cast<int64_t>(kv.first.size());
      kv_row.val_offset = append_arena_str(out.string_arena, kv.second);
      kv_row.val_length = static_cast<int64_t>(kv.second.size());
      out.kvs.push_back(kv_row);
    }
    out.patches.push_back(row);
  }
  if (!skip_ws_and_comments(data, length, pos, out)) return false;
  if (pos >= length || data[pos] != ')') {
    return set_of_err(out, PHX_MC_IO_ERR_MALFORMED, "OpenFOAM boundary entry count mismatch.");
  }
  return true;
}

int32_t of_encode_ascii_points(int64_t point_count, const double* points, std::string& out) {
  if (point_count < 0 || (point_count > 0 && points == nullptr)) return PHX_MC_INVALID_ARGUMENT;
  const GradualNearestScope fp_mode;
  if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;
  out.clear();
  out.reserve(static_cast<std::size_t>(point_count) * 48U + 16U);
  append_int64(out, point_count);
  out.append("\n(\n");
  for (int64_t i = 0; i < point_count; ++i) {
    out.push_back('(');
    append_double_g17(out, points[i * 3 + 0]);
    out.push_back(' ');
    append_double_g17(out, points[i * 3 + 1]);
    out.push_back(' ');
    append_double_g17(out, points[i * 3 + 2]);
    out.append(")\n");
  }
  out.append(")\n");
  return PHX_MC_OK;
}

int32_t of_encode_ascii_faces(int64_t face_count, const int64_t* face_offsets,
                              const int32_t* face_vertices, std::string& out) {
  if (face_count < 0 || face_offsets == nullptr) return PHX_MC_INVALID_ARGUMENT;
  if (face_offsets[0] != 0) return PHX_MC_INVALID_INPUT;
  for (int64_t f = 0; f < face_count; ++f) {
    if (face_offsets[f + 1] < face_offsets[f]) return PHX_MC_INVALID_INPUT;
  }
  const int64_t total_v = face_offsets[face_count];
  if (total_v > 0 && face_vertices == nullptr) return PHX_MC_INVALID_ARGUMENT;
  out.clear();
  out.reserve(static_cast<std::size_t>(face_count) * 24U + 16U);
  append_int64(out, face_count);
  out.append("\n(\n");
  for (int64_t f = 0; f < face_count; ++f) {
    const int64_t b = face_offsets[f];
    const int64_t e = face_offsets[f + 1];
    if (e < b) return PHX_MC_INVALID_INPUT;
    append_int64(out, e - b);
    out.push_back('(');
    for (int64_t p = b; p < e; ++p) {
      if (p > b) out.push_back(' ');
      append_int64(out, static_cast<int64_t>(face_vertices[p]));
    }
    out.append(")\n");
  }
  out.append(")\n");
  return PHX_MC_OK;
}

int32_t of_encode_ascii_labels(int64_t label_count, const int32_t* labels, std::string& out) {
  if (label_count < 0 || (label_count > 0 && labels == nullptr)) return PHX_MC_INVALID_ARGUMENT;
  out.clear();
  out.reserve(static_cast<std::size_t>(label_count) * 8U + 16U);
  append_int64(out, label_count);
  out.append("\n(\n");
  for (int64_t i = 0; i < label_count; ++i) {
    append_int64(out, static_cast<int64_t>(labels[i]));
    out.push_back('\n');
  }
  out.append(")\n");
  return PHX_MC_OK;
}

}  // namespace phx::mc::mesh_io
