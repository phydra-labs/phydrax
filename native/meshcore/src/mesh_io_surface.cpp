// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Fast overflow-checked C++20 parsers & serializers for ASCII/Binary STL,
// Wavefront OBJ, Geomview OFF, and Stanford PLY surface mesh formats.

#include "mesh_io_codecs.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "flat_hash.hpp"
#include "floating_point_mode.hpp"

namespace phx::mc::mesh_io {

namespace {

bool set_surf_err(SurfaceIoResult& out, std::string msg) {
  out.error_kind = PHX_MC_IO_ERR_MALFORMED;
  out.error_message = std::move(msg);
  return false;
}

inline int32_t polygon_cell_kind(int64_t width) noexcept {
  if (width == 3) return PHX_MC_SURF_CELL_TRIANGLE;
  if (width == 4) return PHX_MC_SURF_CELL_QUAD;
  return PHX_MC_SURF_CELL_POLYGON;
}

inline std::string_view trim_ascii(std::string_view sv) noexcept {
  while (!sv.empty() &&
         phx::mc::codec::detail::is_ascii_space(static_cast<unsigned char>(sv.front()))) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() &&
         phx::mc::codec::detail::is_ascii_space(static_cast<unsigned char>(sv.back()))) {
    sv.remove_suffix(1);
  }
  return sv;
}

inline bool starts_with_ci(std::string_view sv, std::string_view prefix) noexcept {
  if (sv.size() < prefix.size()) return false;
  for (std::size_t i = 0; i < prefix.size(); ++i) {
    const unsigned char a = static_cast<unsigned char>(sv[i]);
    const unsigned char b = static_cast<unsigned char>(prefix[i]);
    const unsigned char la = (a >= 'A' && a <= 'Z') ? static_cast<unsigned char>(a + 32) : a;
    if (la != b) return false;
  }
  return true;
}

inline bool starts_with_word_ci(std::string_view sv, std::string_view word) noexcept {
  if (!starts_with_ci(sv, word)) return false;
  return sv.size() == word.size() ||
         phx::mc::codec::detail::is_ascii_space(static_cast<unsigned char>(sv[word.size()]));
}

inline bool ends_with_ci(std::string_view sv, std::string_view suffix) noexcept {
  if (sv.size() < suffix.size()) return false;
  const std::size_t off = sv.size() - suffix.size();
  for (std::size_t i = 0; i < suffix.size(); ++i) {
    const unsigned char a = static_cast<unsigned char>(sv[off + i]);
    const unsigned char b = static_cast<unsigned char>(suffix[i]);
    const unsigned char la = (a >= 'A' && a <= 'Z') ? static_cast<unsigned char>(a + 32) : a;
    if (la != b) return false;
  }
  return true;
}

void split_ws(std::string_view line, std::vector<std::string_view>& tokens) {
  tokens.clear();
  std::size_t i = 0;
  const std::size_t n = line.size();
  while (i < n) {
    while (i < n && phx::mc::codec::detail::is_ascii_space(static_cast<unsigned char>(line[i]))) {
      ++i;
    }
    if (i >= n) break;
    const std::size_t start = i;
    while (i < n && !phx::mc::codec::detail::is_ascii_space(static_cast<unsigned char>(line[i]))) {
      ++i;
    }
    tokens.push_back(line.substr(start, i - start));
  }
}

inline uint64_t canonical_f64_bits(double v) noexcept {
  if (v == 0.0) v = 0.0;  // normalize -0.0 to +0.0 to match np.unique equality
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

inline uint32_t canonical_f32_bits(float v) noexcept {
  if (v == 0.0f) v = 0.0f;
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

int32_t dtype_byte_size(int32_t code) noexcept {
  switch (code) {
    case PHX_MC_IO_DTYPE_INT8:
    case PHX_MC_IO_DTYPE_UINT8:
      return 1;
    case PHX_MC_IO_DTYPE_INT16:
    case PHX_MC_IO_DTYPE_UINT16:
      return 2;
    case PHX_MC_IO_DTYPE_INT32:
    case PHX_MC_IO_DTYPE_UINT32:
    case PHX_MC_IO_DTYPE_FLOAT32:
      return 4;
    case PHX_MC_IO_DTYPE_INT64:
    case PHX_MC_IO_DTYPE_UINT64:
    case PHX_MC_IO_DTYPE_FLOAT64:
      return 8;
    default:
      return -1;
  }
}

bool read_typed_binary_as_double(const char* p, int32_t dtype_code, bool big_endian,
                                 double& out) noexcept {
  switch (dtype_code) {
    case PHX_MC_IO_DTYPE_INT8:
      out = static_cast<double>(read_endian<int8_t>(p, big_endian));
      return true;
    case PHX_MC_IO_DTYPE_UINT8:
      out = static_cast<double>(read_endian<uint8_t>(p, big_endian));
      return true;
    case PHX_MC_IO_DTYPE_INT16:
      out = static_cast<double>(read_endian<int16_t>(p, big_endian));
      return true;
    case PHX_MC_IO_DTYPE_UINT16:
      out = static_cast<double>(read_endian<uint16_t>(p, big_endian));
      return true;
    case PHX_MC_IO_DTYPE_INT32:
      out = static_cast<double>(read_endian<int32_t>(p, big_endian));
      return true;
    case PHX_MC_IO_DTYPE_UINT32:
      out = static_cast<double>(read_endian<uint32_t>(p, big_endian));
      return true;
    case PHX_MC_IO_DTYPE_INT64:
      out = static_cast<double>(read_endian<int64_t>(p, big_endian));
      return true;
    case PHX_MC_IO_DTYPE_UINT64:
      out = static_cast<double>(read_endian<uint64_t>(p, big_endian));
      return true;
    case PHX_MC_IO_DTYPE_FLOAT32:
      out = static_cast<double>(read_endian<float>(p, big_endian));
      return true;
    case PHX_MC_IO_DTYPE_FLOAT64:
      out = read_endian<double>(p, big_endian);
      return true;
    default:
      return false;
  }
}

bool read_typed_binary_as_i64(const char* p, int32_t dtype_code, bool big_endian,
                              int64_t& out) noexcept {
  switch (dtype_code) {
    case PHX_MC_IO_DTYPE_INT8:
      out = static_cast<int64_t>(read_endian<int8_t>(p, big_endian));
      return true;
    case PHX_MC_IO_DTYPE_UINT8:
      out = static_cast<int64_t>(read_endian<uint8_t>(p, big_endian));
      return true;
    case PHX_MC_IO_DTYPE_INT16:
      out = static_cast<int64_t>(read_endian<int16_t>(p, big_endian));
      return true;
    case PHX_MC_IO_DTYPE_UINT16:
      out = static_cast<int64_t>(read_endian<uint16_t>(p, big_endian));
      return true;
    case PHX_MC_IO_DTYPE_INT32:
      out = static_cast<int64_t>(read_endian<int32_t>(p, big_endian));
      return true;
    case PHX_MC_IO_DTYPE_UINT32:
      out = static_cast<int64_t>(read_endian<uint32_t>(p, big_endian));
      return true;
    case PHX_MC_IO_DTYPE_INT64:
      out = read_endian<int64_t>(p, big_endian);
      return true;
    case PHX_MC_IO_DTYPE_UINT64: {
      const uint64_t u = read_endian<uint64_t>(p, big_endian);
      if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
      out = static_cast<int64_t>(u);
      return true;
    }
    default:
      return false;
  }
}

// Group consecutive polygon faces of equal width into SurfaceIoResult blocks.
void group_polygon_faces(const std::vector<int64_t>& face_offsets,
                         const std::vector<int64_t>& face_verts, SurfaceIoResult& out) {
  const int64_t n_faces = face_offsets.empty() ? 0 : static_cast<int64_t>(face_offsets.size()) - 1;
  out.cell_indices = face_verts;
  int64_t idx = 0;
  while (idx < n_faces) {
    const int64_t width = face_offsets[static_cast<std::size_t>(idx + 1)] -
                          face_offsets[static_cast<std::size_t>(idx)];
    int64_t end = idx + 1;
    while (end < n_faces && (face_offsets[static_cast<std::size_t>(end + 1)] -
                             face_offsets[static_cast<std::size_t>(end)]) == width) {
      ++end;
    }
    phx_mc_surf_block_row blk{};
    blk.cell_kind = polygon_cell_kind(width);
    blk.width = static_cast<int32_t>(width);
    blk.cell_count = end - idx;
    blk.index_offset = face_offsets[static_cast<std::size_t>(idx)];
    blk.global_cell_start = idx;
    out.blocks.push_back(blk);
    idx = end;
  }
}

bool resolve_obj_index(std::string_view token, int64_t vertex_count, int64_t& resolved,
                       SurfaceIoResult& out) {
  const std::size_t slash = token.find('/');
  const std::string_view head = (slash == std::string_view::npos) ? token : token.substr(0, slash);
  int64_t raw = 0;
  if (!phx::mc::codec::detail::parse_int64_strict(head, raw)) {
    return set_surf_err(out, "Malformed Wavefront OBJ vertex index.");
  }
  if (raw == 0) {
    return set_surf_err(out, "Wavefront OBJ vertex index 0 is invalid.");
  }
  resolved = (raw > 0) ? (raw - 1) : (vertex_count + raw);
  if (resolved < 0 || resolved >= vertex_count) {
    return set_surf_err(out, "Wavefront OBJ vertex index is out of range.");
  }
  return true;
}

}  // namespace

// ------------------------------------------------------------------ STL

bool stl_decode_ascii(const char* data, int64_t length, SurfaceIoResult& out) {
  out = SurfaceIoResult{};
  const GradualNearestScope fp_mode;
  if (!fp_mode.established()) return set_surf_err(out, "Failed to establish binary64 mode.");
  if (!is_valid_utf8(data, length)) {
    return set_surf_err(out, "ASCII STL payload is not valid UTF-8.");
  }

  FlatHashMap<std::array<uint64_t, 3>, int64_t> vert_map;
  std::vector<int64_t> tri_indices;
  bool in_facet = false;
  int facet_verts = 0;
  bool saw_solid = false;
  bool saw_endsolid = false;
  std::vector<std::string_view> tokens;

  int64_t pos = 0;
  while (pos < length) {
    int64_t nl = pos;
    while (nl < length && data[nl] != '\n')
      ++nl;
    const std::string_view raw_line(data + pos, static_cast<std::size_t>(nl - pos));
    pos = (nl < length) ? nl + 1 : length;
    const std::string_view line = trim_ascii(raw_line);
    if (line.empty()) continue;

    if (starts_with_word_ci(line, "solid")) {
      if (in_facet) return set_surf_err(out, "Malformed ASCII STL solid block.");
      saw_solid = true;
      saw_endsolid = false;
      const std::string_view sname = trim_ascii(line.substr(5));
      out.solid_name.assign(sname.data(), sname.size());
    } else if (starts_with_word_ci(line, "endsolid")) {
      if (!saw_solid || saw_endsolid || in_facet) {
        return set_surf_err(out, "Malformed ASCII STL endsolid record.");
      }
      saw_endsolid = true;
    } else if (starts_with_word_ci(line, "facet")) {
      if (!saw_solid || saw_endsolid || in_facet) {
        return set_surf_err(out, "Malformed ASCII STL facet block.");
      }
      in_facet = true;
      facet_verts = 0;
    } else if (starts_with_word_ci(line, "vertex")) {
      if (!in_facet) return set_surf_err(out, "STL vertex appeared outside facet block.");
      split_ws(line, tokens);
      if (tokens.size() < 4U) return set_surf_err(out, "Malformed ASCII STL vertex line.");
      double x = 0.0;
      double y = 0.0;
      double z = 0.0;
      if (!parse_ascii_real_token(tokens[1].data(), tokens[1].data() + tokens[1].size(), x) ||
          !parse_ascii_real_token(tokens[2].data(), tokens[2].data() + tokens[2].size(), y) ||
          !parse_ascii_real_token(tokens[3].data(), tokens[3].data() + tokens[3].size(), z) ||
          !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
        return set_surf_err(out, "ASCII STL contains non-finite vertex coordinates.");
      }
      const std::array<uint64_t, 3> key{canonical_f64_bits(x), canonical_f64_bits(y),
                                        canonical_f64_bits(z)};
      auto it = vert_map.find(key);
      int64_t vid = 0;
      if (it == vert_map.end()) {
        vid = static_cast<int64_t>(out.points_f64.size() / 3U);
        vert_map.emplace(key, vid);
        out.points_f64.push_back(x);
        out.points_f64.push_back(y);
        out.points_f64.push_back(z);
      } else {
        vid = it->second;
      }
      tri_indices.push_back(vid);
      ++facet_verts;
    } else if (starts_with_word_ci(line, "endfacet")) {
      if (!in_facet || facet_verts != 3) {
        return set_surf_err(out, "ASCII STL facet must contain exactly 3 vertices.");
      }
      in_facet = false;
    }
  }
  if (!saw_solid || !saw_endsolid || in_facet) {
    return set_surf_err(out, "Malformed ASCII STL payload.");
  }
  if (!tri_indices.empty()) {
    phx_mc_surf_block_row blk{};
    blk.cell_kind = PHX_MC_SURF_CELL_TRIANGLE;
    blk.width = 3;
    blk.cell_count = static_cast<int64_t>(tri_indices.size() / 3U);
    blk.index_offset = 0;
    blk.global_cell_start = 0;
    out.blocks.push_back(blk);
    out.cell_indices = std::move(tri_indices);
  }
  return true;
}

bool stl_deduplicate_f32(int64_t tri_count, const float* raw_vertices_f32, SurfaceIoResult& out) {
  out = SurfaceIoResult{};
  out.point_is_f32 = 1;
  if (tri_count < 0 || (tri_count > 0 && raw_vertices_f32 == nullptr)) {
    return set_surf_err(out, "Invalid binary STL triangle count.");
  }
  if (tri_count == 0) return true;
  int64_t n_raw = 0;
  if (!checked_mul_i64(tri_count, 3, n_raw)) {
    return set_surf_err(out, "Binary STL vertex count overflow.");
  }

  FlatHashMap<std::array<uint32_t, 3>, int64_t> vert_map;
  vert_map.reserve(static_cast<std::size_t>(tri_count));
  out.points_f32.reserve(static_cast<std::size_t>(tri_count) * 3U);
  out.cell_indices.resize(static_cast<std::size_t>(n_raw));

  for (int64_t i = 0; i < n_raw; ++i) {
    const float x = raw_vertices_f32[i * 3 + 0];
    const float y = raw_vertices_f32[i * 3 + 1];
    const float z = raw_vertices_f32[i * 3 + 2];
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
      return set_surf_err(out, "Binary STL contains non-finite vertex coordinates.");
    }
    const std::array<uint32_t, 3> key{canonical_f32_bits(x), canonical_f32_bits(y),
                                      canonical_f32_bits(z)};
    auto it = vert_map.find(key);
    int64_t vid = 0;
    if (it == vert_map.end()) {
      vid = static_cast<int64_t>(out.points_f32.size() / 3U);
      vert_map.emplace(key, vid);
      out.points_f32.push_back(x);
      out.points_f32.push_back(y);
      out.points_f32.push_back(z);
    } else {
      vid = it->second;
    }
    out.cell_indices[static_cast<std::size_t>(i)] = vid;
  }

  phx_mc_surf_block_row blk{};
  blk.cell_kind = PHX_MC_SURF_CELL_TRIANGLE;
  blk.width = 3;
  blk.cell_count = tri_count;
  blk.index_offset = 0;
  blk.global_cell_start = 0;
  out.blocks.push_back(blk);
  return true;
}

int32_t stl_encode_ascii(int64_t point_count, const double* points, int64_t tri_count,
                         const int64_t* triangles, std::string& out) {
  if (point_count < 0 || tri_count < 0 || (point_count > 0 && points == nullptr) ||
      (tri_count > 0 && triangles == nullptr)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  const GradualNearestScope fp_mode;
  if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;

  out.clear();
  out.reserve(static_cast<std::size_t>(tri_count) * 192U + 32U);
  out.append("solid phydrax\n");
  for (int64_t t = 0; t < tri_count; ++t) {
    const int64_t i0 = triangles[t * 3 + 0];
    const int64_t i1 = triangles[t * 3 + 1];
    const int64_t i2 = triangles[t * 3 + 2];
    if (i0 < 0 || i0 >= point_count || i1 < 0 || i1 >= point_count || i2 < 0 || i2 >= point_count) {
      return PHX_MC_INVALID_INPUT;
    }
    const double* p0 = points + i0 * 3;
    const double* p1 = points + i1 * 3;
    const double* p2 = points + i2 * 3;
    const double ax = p1[0] - p0[0];
    const double ay = p1[1] - p0[1];
    const double az = p1[2] - p0[2];
    const double bx = p2[0] - p0[0];
    const double by = p2[1] - p0[1];
    const double bz = p2[2] - p0[2];
    double nx = ay * bz - az * by;
    double ny = az * bx - ax * bz;
    double nz = ax * by - ay * bx;
    const double norm = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (norm > 0.0) {
      nx /= norm;
      ny /= norm;
      nz /= norm;
    } else {
      nx = 0.0;
      ny = 0.0;
      nz = 0.0;
    }
    out.append("  facet normal ");
    append_double_g17(out, nx);
    out.push_back(' ');
    append_double_g17(out, ny);
    out.push_back(' ');
    append_double_g17(out, nz);
    out.append("\n    outer loop\n");
    const double* vs[3] = {p0, p1, p2};
    for (int k = 0; k < 3; ++k) {
      out.append("      vertex ");
      append_double_g17(out, vs[k][0]);
      out.push_back(' ');
      append_double_g17(out, vs[k][1]);
      out.push_back(' ');
      append_double_g17(out, vs[k][2]);
      out.push_back('\n');
    }
    out.append("    endloop\n  endfacet\n");
  }
  out.append("endsolid phydrax\n");
  return PHX_MC_OK;
}

// ------------------------------------------------------------------ Wavefront OBJ

bool obj_decode(const char* data, int64_t length, SurfaceIoResult& out) {
  out = SurfaceIoResult{};
  const GradualNearestScope fp_mode;
  if (!fp_mode.established()) return set_surf_err(out, "Failed to establish binary64 mode.");
  if (!is_valid_utf8(data, length)) {
    return set_surf_err(out, "OBJ payload is not valid UTF-8.");
  }

  struct RawCell {
    int32_t kind = 0;
    int32_t width = 0;
    int64_t idx_off = 0;
    int64_t grp_off = 0;
    int64_t grp_cnt = 0;
  };

  std::vector<RawCell> raw_cells;
  std::vector<int64_t> flat_indices;
  std::vector<std::string> group_names;
  FlatHashMap<std::string, int64_t> group_name_to_id;
  std::vector<int64_t> active_group_ids;
  FlatHashSet<int64_t> active_group_set;
  std::vector<int64_t> cell_group_ids;

  std::string line_buf;
  std::vector<std::string_view> tokens;

  auto process_line = [&](std::string_view line) -> bool {
    split_ws(line, tokens);
    if (tokens.empty()) return true;
    const std::string_view tag = tokens[0];
    if (tag == "v") {
      if (tokens.size() < 4U) return set_surf_err(out, "Malformed OBJ vertex line.");
      double x = 0.0;
      double y = 0.0;
      double z = 0.0;
      if (!parse_ascii_real_token(tokens[1].data(), tokens[1].data() + tokens[1].size(), x) ||
          !parse_ascii_real_token(tokens[2].data(), tokens[2].data() + tokens[2].size(), y) ||
          !parse_ascii_real_token(tokens[3].data(), tokens[3].data() + tokens[3].size(), z) ||
          !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
        return set_surf_err(out, "Malformed OBJ vertex coordinates.");
      }
      out.points_f64.push_back(x);
      out.points_f64.push_back(y);
      out.points_f64.push_back(z);
    } else if (tag == "g" || tag == "o") {
      active_group_ids.clear();
      active_group_set.clear();
      for (std::size_t i = 1; i < tokens.size(); ++i) {
        std::string gname(tokens[i]);
        int64_t gid = 0;
        auto it = group_name_to_id.find(gname);
        if (it == group_name_to_id.end()) {
          gid = static_cast<int64_t>(group_names.size());
          group_name_to_id.emplace(gname, gid);
          group_names.push_back(std::move(gname));
        } else {
          gid = it->second;
        }
        if (active_group_set.insert(gid).second) {
          active_group_ids.push_back(gid);
        }
      }
    } else if (tag == "f") {
      if (tokens.size() < 4U) return set_surf_err(out, "OBJ face requires at least 3 vertices.");
      const int64_t n_verts = static_cast<int64_t>(out.points_f64.size() / 3U);
      const int64_t idx_off = static_cast<int64_t>(flat_indices.size());
      const int64_t w = static_cast<int64_t>(tokens.size() - 1U);
      for (std::size_t i = 1; i < tokens.size(); ++i) {
        int64_t resolved = 0;
        if (!resolve_obj_index(tokens[i], n_verts, resolved, out)) return false;
        flat_indices.push_back(resolved);
      }
      const int64_t g_off = static_cast<int64_t>(cell_group_ids.size());
      cell_group_ids.insert(cell_group_ids.end(), active_group_ids.begin(), active_group_ids.end());
      raw_cells.push_back(RawCell{polygon_cell_kind(w), static_cast<int32_t>(w), idx_off, g_off,
                                  static_cast<int64_t>(active_group_ids.size())});
    } else if (tag == "l") {
      const int64_t n_verts = static_cast<int64_t>(out.points_f64.size() / 3U);
      std::vector<int64_t> lidx;
      lidx.reserve(tokens.size() - 1U);
      for (std::size_t i = 1; i < tokens.size(); ++i) {
        int64_t resolved = 0;
        if (!resolve_obj_index(tokens[i], n_verts, resolved, out)) return false;
        lidx.push_back(resolved);
      }
      for (std::size_t i = 0; i + 1U < lidx.size(); ++i) {
        const int64_t idx_off = static_cast<int64_t>(flat_indices.size());
        flat_indices.push_back(lidx[i]);
        flat_indices.push_back(lidx[i + 1U]);
        const int64_t g_off = static_cast<int64_t>(cell_group_ids.size());
        cell_group_ids.insert(cell_group_ids.end(), active_group_ids.begin(),
                              active_group_ids.end());
        raw_cells.push_back(RawCell{PHX_MC_SURF_CELL_LINE, 2, idx_off, g_off,
                                    static_cast<int64_t>(active_group_ids.size())});
      }
    } else if (tag == "p") {
      const int64_t n_verts = static_cast<int64_t>(out.points_f64.size() / 3U);
      for (std::size_t i = 1; i < tokens.size(); ++i) {
        int64_t resolved = 0;
        if (!resolve_obj_index(tokens[i], n_verts, resolved, out)) return false;
        const int64_t idx_off = static_cast<int64_t>(flat_indices.size());
        flat_indices.push_back(resolved);
        const int64_t g_off = static_cast<int64_t>(cell_group_ids.size());
        cell_group_ids.insert(cell_group_ids.end(), active_group_ids.begin(),
                              active_group_ids.end());
        raw_cells.push_back(RawCell{PHX_MC_SURF_CELL_VERTEX, 1, idx_off, g_off,
                                    static_cast<int64_t>(active_group_ids.size())});
      }
    }
    return true;
  };

  int64_t pos = 0;
  while (pos < length) {
    int64_t nl = pos;
    while (nl < length && data[nl] != '\n')
      ++nl;
    std::string_view raw_line(data + pos, static_cast<std::size_t>(nl - pos));
    pos = (nl < length) ? nl + 1 : length;
    const std::size_t hash_pos = raw_line.find('#');
    if (hash_pos != std::string_view::npos) raw_line = raw_line.substr(0, hash_pos);
    const std::string_view stripped = trim_ascii(raw_line);
    if (stripped.empty()) continue;
    if (stripped.back() == '\\') {
      const std::string_view head = stripped.substr(0, stripped.size() - 1U);
      if (!line_buf.empty()) line_buf.push_back(' ');
      line_buf.append(head.data(), head.size());
      const std::string_view trimmed = trim_ascii(line_buf);
      line_buf.assign(trimmed.data(), trimmed.size());
      continue;
    }
    if (!line_buf.empty()) {
      line_buf.push_back(' ');
      line_buf.append(stripped.data(), stripped.size());
      if (!process_line(trim_ascii(line_buf))) return false;
      line_buf.clear();
    } else {
      if (!process_line(stripped)) return false;
    }
  }
  if (!line_buf.empty()) {
    if (!process_line(trim_ascii(line_buf))) return false;
  }

  // Group consecutive equal (kind, width) cells into blocks and collect group hits.
  out.cell_indices = std::move(flat_indices);
  std::vector<std::vector<int64_t>> group_hits(group_names.size());
  std::vector<int64_t> emitted_group_order;
  std::vector<uint8_t> group_seen(group_names.size(), uint8_t{0});

  const int64_t n_raw = static_cast<int64_t>(raw_cells.size());
  int64_t idx = 0;
  while (idx < n_raw) {
    const int32_t kind = raw_cells[static_cast<std::size_t>(idx)].kind;
    const int32_t width = raw_cells[static_cast<std::size_t>(idx)].width;
    int64_t end = idx + 1;
    while (end < n_raw && raw_cells[static_cast<std::size_t>(end)].kind == kind &&
           raw_cells[static_cast<std::size_t>(end)].width == width) {
      ++end;
    }
    const int64_t block_idx = static_cast<int64_t>(out.blocks.size());
    phx_mc_surf_block_row blk{};
    blk.cell_kind = kind;
    blk.width = width;
    blk.cell_count = end - idx;
    blk.index_offset = raw_cells[static_cast<std::size_t>(idx)].idx_off;
    blk.global_cell_start = idx;
    out.blocks.push_back(blk);

    for (int64_t r = idx; r < end; ++r) {
      const RawCell& rc = raw_cells[static_cast<std::size_t>(r)];
      const int64_t local_idx = r - idx;
      for (int64_t g = 0; g < rc.grp_cnt; ++g) {
        const int64_t gid = cell_group_ids[static_cast<std::size_t>(rc.grp_off + g)];
        if (group_seen[static_cast<std::size_t>(gid)] == 0) {
          group_seen[static_cast<std::size_t>(gid)] = 1;
          emitted_group_order.push_back(gid);
        }
        group_hits[static_cast<std::size_t>(gid)].push_back(block_idx);
        group_hits[static_cast<std::size_t>(gid)].push_back(local_idx);
      }
    }
    idx = end;
  }

  for (const int64_t gid : emitted_group_order) {
    const std::string& gname = group_names[static_cast<std::size_t>(gid)];
    const auto& entries = group_hits[static_cast<std::size_t>(gid)];
    phx_mc_surf_group_row grow{};
    grow.name_offset = static_cast<int64_t>(out.group_name_arena.size());
    grow.name_length = static_cast<int64_t>(gname.size());
    out.group_name_arena.append(gname);
    grow.entry_offset = static_cast<int64_t>(out.group_entries.size() / 2U);
    grow.entry_count = static_cast<int64_t>(entries.size() / 2U);
    out.group_entries.insert(out.group_entries.end(), entries.begin(), entries.end());
    out.groups.push_back(grow);
  }
  return true;
}

int32_t obj_encode(int64_t point_count, const double* points, int64_t cell_count,
                   const int32_t* cell_prefixes, const int64_t* cell_offsets,
                   const int64_t* cell_vertices, int64_t group_line_count,
                   const int64_t* group_line_cell_idx, const int64_t* group_line_offsets,
                   const char* group_line_bytes, std::string& out) {
  if (point_count < 0 || cell_count < 0 || group_line_count < 0 ||
      (point_count > 0 && points == nullptr) ||
      (cell_count > 0 && (cell_prefixes == nullptr || cell_offsets == nullptr)) ||
      (group_line_count > 0 && (group_line_cell_idx == nullptr || group_line_offsets == nullptr))) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  const GradualNearestScope fp_mode;
  if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;

  if (cell_count > 0) {
    if (cell_offsets[0] != 0) return PHX_MC_INVALID_INPUT;
    for (int64_t c = 0; c < cell_count; ++c) {
      if (cell_offsets[c + 1] < cell_offsets[c]) return PHX_MC_INVALID_INPUT;
    }
    const int64_t total_cv = cell_offsets[cell_count];
    if (total_cv > 0 && cell_vertices == nullptr) return PHX_MC_INVALID_ARGUMENT;
    for (int64_t p = 0; p < total_cv; ++p) {
      const int64_t v = cell_vertices[p];
      if (v < 0 || v >= point_count || v == std::numeric_limits<int64_t>::max()) {
        return PHX_MC_INVALID_INPUT;
      }
    }
  }
  if (group_line_count > 0) {
    if (group_line_offsets[0] != 0) return PHX_MC_INVALID_INPUT;
    for (int64_t g = 0; g < group_line_count; ++g) {
      if (group_line_offsets[g + 1] < group_line_offsets[g]) return PHX_MC_INVALID_INPUT;
    }
    const int64_t group_line_bytes_len = group_line_offsets[group_line_count];
    if (group_line_bytes_len > 0 && group_line_bytes == nullptr) {
      return PHX_MC_INVALID_ARGUMENT;
    }
  }

  out.clear();
  out.reserve(static_cast<std::size_t>(point_count) * 48U +
              static_cast<std::size_t>(cell_count) * 24U + 32U);
  out.append("# phydrax native obj\n");
  for (int64_t i = 0; i < point_count; ++i) {
    out.append("v ");
    append_double_g17(out, points[i * 3 + 0]);
    out.push_back(' ');
    append_double_g17(out, points[i * 3 + 1]);
    out.push_back(' ');
    append_double_g17(out, points[i * 3 + 2]);
    out.push_back('\n');
  }
  int64_t g_pos = 0;
  for (int64_t c = 0; c < cell_count; ++c) {
    while (g_pos < group_line_count && group_line_cell_idx[g_pos] == c) {
      const int64_t gb = group_line_offsets[g_pos];
      const int64_t ge = group_line_offsets[g_pos + 1];
      out.append("g ");
      if (ge > gb) {
        out.append(group_line_bytes + gb, static_cast<std::size_t>(ge - gb));
      }
      out.push_back('\n');
      ++g_pos;
    }
    const char prefix = (cell_prefixes[c] == 0) ? 'f' : (cell_prefixes[c] == 1 ? 'l' : 'p');
    out.push_back(prefix);
    const int64_t b = cell_offsets[c];
    const int64_t e = cell_offsets[c + 1];
    for (int64_t p = b; p < e; ++p) {
      out.push_back(' ');
      append_int64(out, cell_vertices[p] + 1);
    }
    out.push_back('\n');
  }
  return PHX_MC_OK;
}

// ------------------------------------------------------------------ Geomview OFF

bool off_decode(const char* data, int64_t length, SurfaceIoResult& out) {
  out = SurfaceIoResult{};
  const GradualNearestScope fp_mode;
  if (!fp_mode.established()) return set_surf_err(out, "Failed to establish binary64 mode.");
  if (!is_valid_utf8(data, length)) {
    return set_surf_err(out, "OFF payload is not valid UTF-8.");
  }

  std::vector<std::string_view> non_empty;
  int64_t pos = 0;
  while (pos < length) {
    int64_t nl = pos;
    while (nl < length && data[nl] != '\n')
      ++nl;
    std::string_view raw_line(data + pos, static_cast<std::size_t>(nl - pos));
    pos = (nl < length) ? nl + 1 : length;
    const std::size_t hash_pos = raw_line.find('#');
    if (hash_pos != std::string_view::npos) raw_line = raw_line.substr(0, hash_pos);
    const std::string_view trimmed = trim_ascii(raw_line);
    if (!trimmed.empty()) non_empty.push_back(trimmed);
  }
  if (non_empty.empty()) return set_surf_err(out, "Empty OFF payload.");

  std::vector<std::string_view> tokens;
  split_ws(non_empty[0], tokens);
  if (tokens.empty() || !ends_with_ci(tokens[0], "off")) {
    return set_surf_err(out, "Invalid OFF header.");
  }
  std::size_t cursor = 1;
  int64_t n_verts = 0;
  int64_t n_faces = 0;
  if (tokens.size() >= 4U) {
    if (!phx::mc::codec::detail::parse_int64_strict(tokens[1], n_verts) ||
        !phx::mc::codec::detail::parse_int64_strict(tokens[2], n_faces) || n_verts < 0 ||
        n_faces < 0) {
      return set_surf_err(out, "Malformed OFF vertex/face count line.");
    }
  } else {
    if (cursor >= non_empty.size()) return set_surf_err(out, "Truncated OFF count line.");
    split_ws(non_empty[cursor++], tokens);
    if (tokens.size() < 2U || !phx::mc::codec::detail::parse_int64_strict(tokens[0], n_verts) ||
        !phx::mc::codec::detail::parse_int64_strict(tokens[1], n_faces) || n_verts < 0 ||
        n_faces < 0) {
      return set_surf_err(out, "Malformed OFF vertex/face count line.");
    }
  }
  int64_t need_lines = 0;
  if (!checked_add_i64(n_verts, n_faces, need_lines) ||
      static_cast<int64_t>(non_empty.size() - cursor) < need_lines) {
    return set_surf_err(out, "Truncated OFF vertex or face records.");
  }

  out.points_f64.reserve(static_cast<std::size_t>(n_verts) * 3U);
  for (int64_t i = 0; i < n_verts; ++i) {
    split_ws(non_empty[cursor++], tokens);
    if (tokens.size() < 3U) return set_surf_err(out, "Malformed OFF vertex record.");
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    if (!parse_ascii_real_token(tokens[0].data(), tokens[0].data() + tokens[0].size(), x) ||
        !parse_ascii_real_token(tokens[1].data(), tokens[1].data() + tokens[1].size(), y) ||
        !parse_ascii_real_token(tokens[2].data(), tokens[2].data() + tokens[2].size(), z) ||
        !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
      return set_surf_err(out, "Malformed OFF vertex coordinates.");
    }
    out.points_f64.push_back(x);
    out.points_f64.push_back(y);
    out.points_f64.push_back(z);
  }

  std::vector<int64_t> face_offsets;
  face_offsets.reserve(static_cast<std::size_t>(n_faces) + 1U);
  face_offsets.push_back(0);
  std::vector<int64_t> face_verts;
  face_verts.reserve(static_cast<std::size_t>(n_faces) * 3U);

  for (int64_t i = 0; i < n_faces; ++i) {
    split_ws(non_empty[cursor++], tokens);
    int64_t k = 0;
    if (tokens.empty() || !phx::mc::codec::detail::parse_int64_strict(tokens[0], k) || k < 3 ||
        static_cast<int64_t>(tokens.size()) < 1 + k) {
      return set_surf_err(out, "Malformed OFF face record.");
    }
    for (int64_t j = 0; j < k; ++j) {
      int64_t v = 0;
      if (!phx::mc::codec::detail::parse_int64_strict(tokens[static_cast<std::size_t>(1 + j)], v) ||
          v < 0 || v >= n_verts) {
        return set_surf_err(out, "OFF face contains out-of-range vertex index.");
      }
      face_verts.push_back(v);
    }
    face_offsets.push_back(static_cast<int64_t>(face_verts.size()));
  }
  group_polygon_faces(face_offsets, face_verts, out);
  return true;
}

int32_t off_encode(int64_t point_count, const double* points, int64_t face_count,
                   const int64_t* face_offsets, const int64_t* face_vertices, std::string& out) {
  if (point_count < 0 || face_count < 0 || (point_count > 0 && points == nullptr) ||
      face_offsets == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  const GradualNearestScope fp_mode;
  if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;

  if (face_offsets[0] != 0) return PHX_MC_INVALID_INPUT;
  for (int64_t f = 0; f < face_count; ++f) {
    if (face_offsets[f + 1] < face_offsets[f]) return PHX_MC_INVALID_INPUT;
  }
  const int64_t total_v = face_offsets[face_count];
  if (total_v > 0 && face_vertices == nullptr) return PHX_MC_INVALID_ARGUMENT;

  out.clear();
  out.reserve(static_cast<std::size_t>(point_count) * 48U +
              static_cast<std::size_t>(face_count) * 20U + 32U);
  out.append("OFF\n");
  append_int64(out, point_count);
  out.push_back(' ');
  append_int64(out, face_count);
  out.append(" 0\n");
  for (int64_t i = 0; i < point_count; ++i) {
    append_double_g17(out, points[i * 3 + 0]);
    out.push_back(' ');
    append_double_g17(out, points[i * 3 + 1]);
    out.push_back(' ');
    append_double_g17(out, points[i * 3 + 2]);
    out.push_back('\n');
  }
  for (int64_t f = 0; f < face_count; ++f) {
    const int64_t b = face_offsets[f];
    const int64_t e = face_offsets[f + 1];
    if (e < b) return PHX_MC_INVALID_INPUT;
    append_int64(out, e - b);
    for (int64_t p = b; p < e; ++p) {
      out.push_back(' ');
      append_int64(out, face_vertices[p]);
    }
    out.push_back('\n');
  }
  return PHX_MC_OK;
}

// ------------------------------------------------------------------ Stanford PLY

bool ply_decode_faces(const char* data, int64_t length, int64_t start_offset, bool binary,
                      bool big_endian, int64_t face_count, int32_t prop_count,
                      const int32_t* prop_kinds, const int32_t* prop_type1,
                      const int32_t* prop_type2, int32_t target_list_prop, SurfaceIoResult& out,
                      int64_t& out_next_offset) {
  out = SurfaceIoResult{};
  out_next_offset = start_offset;
  if (start_offset < 0 || start_offset > length || face_count < 0 || prop_count < 0 ||
      (prop_count > 0 &&
       (prop_kinds == nullptr || prop_type1 == nullptr || prop_type2 == nullptr))) {
    return set_surf_err(out, "Invalid PLY face stream arguments.");
  }
  const GradualNearestScope fp_mode;
  if (!fp_mode.established()) return set_surf_err(out, "Failed to establish binary64 mode.");

  std::vector<int32_t> scalar_prop_map(static_cast<std::size_t>(prop_count), -1);
  int64_t n_scalar_cols = 0;
  for (int32_t p = 0; p < prop_count; ++p) {
    if (prop_kinds[p] == 0) {
      scalar_prop_map[static_cast<std::size_t>(p)] = static_cast<int32_t>(n_scalar_cols++);
    } else if (prop_kinds[p] != 1) {
      return set_surf_err(out, "Invalid PLY face property kind; expected 0 (scalar) or 1 (list).");
    }
  }
  int64_t total_scalars = 0;
  if (!checked_mul_i64(n_scalar_cols, face_count, total_scalars)) {
    return set_surf_err(out, "PLY face scalar buffer size overflow.");
  }
  // Check minimum bytes before allocating scalar buffer.
  if (face_count > length - start_offset) {
    return set_surf_err(out, "Truncated PLY face block.");
  }
  out.scalar_column_count = n_scalar_cols;
  out.scalar_value_count = face_count;
  out.scalars.resize(static_cast<std::size_t>(total_scalars));

  std::vector<int64_t> face_offsets;
  std::vector<int64_t> face_verts;
  if (target_list_prop >= 0) {
    face_offsets.reserve(static_cast<std::size_t>(face_count) + 1U);
    face_offsets.push_back(0);
    face_verts.reserve(static_cast<std::size_t>(face_count) * 3U);
  }

  int64_t pos = start_offset;
  if (binary) {
    for (int64_t f = 0; f < face_count; ++f) {
      for (int32_t p = 0; p < prop_count; ++p) {
        if (prop_kinds[p] == 1) {
          const int32_t c_sz = dtype_byte_size(prop_type1[p]);
          const int32_t v_sz = dtype_byte_size(prop_type2[p]);
          if (c_sz <= 0 || v_sz <= 0 || c_sz > length - pos) {
            return set_surf_err(out, "Truncated binary PLY face list count.");
          }
          int64_t k = 0;
          if (!read_typed_binary_as_i64(data + pos, prop_type1[p], big_endian, k) || k < 0) {
            return set_surf_err(out, "Invalid binary PLY face list count.");
          }
          pos += c_sz;
          int64_t v_bytes = 0;
          if (!checked_mul_i64(k, v_sz, v_bytes) || v_bytes > length - pos) {
            return set_surf_err(out, "Truncated binary PLY face vertex list.");
          }
          if (p == target_list_prop) {
            for (int64_t j = 0; j < k; ++j) {
              int64_t v = 0;
              if (!read_typed_binary_as_i64(data + pos + j * v_sz, prop_type2[p], big_endian, v)) {
                return set_surf_err(out, "Invalid binary PLY face vertex index.");
              }
              face_verts.push_back(v);
            }
            face_offsets.push_back(static_cast<int64_t>(face_verts.size()));
          }
          pos += v_bytes;
        } else {
          const int32_t s_sz = dtype_byte_size(prop_type1[p]);
          if (s_sz <= 0 || s_sz > length - pos) {
            return set_surf_err(out, "Truncated binary PLY face scalar property.");
          }
          double val = 0.0;
          if (!read_typed_binary_as_double(data + pos, prop_type1[p], big_endian, val)) {
            return set_surf_err(out, "Invalid binary PLY face scalar property.");
          }
          pos += s_sz;
          const int32_t col = scalar_prop_map[static_cast<std::size_t>(p)];
          out.scalars[static_cast<std::size_t>(col) * static_cast<std::size_t>(face_count) +
                      static_cast<std::size_t>(f)] = val;
        }
      }
    }
  } else {
    std::vector<std::string_view> tokens;
    for (int64_t f = 0; f < face_count; ++f) {
      // Read next non-empty line.
      std::string_view line;
      bool got_line = false;
      while (pos < length) {
        int64_t nl = pos;
        while (nl < length && data[nl] != '\n')
          ++nl;
        const std::string_view trimmed =
            trim_ascii(std::string_view(data + pos, static_cast<std::size_t>(nl - pos)));
        pos = (nl < length) ? nl + 1 : length;
        if (!trimmed.empty()) {
          line = trimmed;
          got_line = true;
          break;
        }
      }
      if (!got_line) return set_surf_err(out, "Truncated ASCII PLY face block.");
      split_ws(line, tokens);
      std::size_t t_idx = 0;
      for (int32_t p = 0; p < prop_count; ++p) {
        if (prop_kinds[p] == 1) {
          if (t_idx >= tokens.size()) return set_surf_err(out, "Truncated ASCII PLY face row.");
          const std::string_view k_tok = tokens[t_idx];
          ++t_idx;
          int64_t k = 0;
          if (!phx::mc::codec::detail::parse_int64_strict(k_tok, k) || k < 0 ||
              static_cast<int64_t>(tokens.size() - t_idx) < k) {
            return set_surf_err(out, "Malformed ASCII PLY face vertex list.");
          }
          if (p == target_list_prop) {
            for (int64_t j = 0; j < k; ++j) {
              int64_t v = 0;
              if (!phx::mc::codec::detail::parse_int64_strict(
                      tokens[t_idx + static_cast<std::size_t>(j)], v)) {
                return set_surf_err(out, "Malformed ASCII PLY face vertex index.");
              }
              face_verts.push_back(v);
            }
            face_offsets.push_back(static_cast<int64_t>(face_verts.size()));
          }
          t_idx += static_cast<std::size_t>(k);
        } else {
          if (t_idx >= tokens.size()) return set_surf_err(out, "Truncated ASCII PLY face scalar.");
          const std::string_view tok = tokens[t_idx++];
          double val = 0.0;
          if (!parse_ascii_real_token(tok.data(), tok.data() + tok.size(), val)) {
            return set_surf_err(out, "Malformed ASCII PLY face scalar value.");
          }
          const int32_t col = scalar_prop_map[static_cast<std::size_t>(p)];
          out.scalars[static_cast<std::size_t>(col) * static_cast<std::size_t>(face_count) +
                      static_cast<std::size_t>(f)] = val;
        }
      }
    }
  }
  out_next_offset = pos;
  if (target_list_prop >= 0) {
    group_polygon_faces(face_offsets, face_verts, out);
  }
  return true;
}

int32_t ply_decode_ascii_vertices(const char* data, int64_t length, int64_t start_offset,
                                  int64_t vertex_count, int32_t col_count,
                                  double* out_columns_rowmajor, int64_t& out_next_offset) {
  out_next_offset = start_offset;
  if (start_offset < 0 || start_offset > length || vertex_count < 0 || col_count < 0) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  int64_t total_vals = 0;
  if (!checked_mul_i64(vertex_count, col_count, total_vals)) return PHX_MC_INVALID_ARGUMENT;
  if (total_vals > 0 && out_columns_rowmajor == nullptr) return PHX_MC_INVALID_ARGUMENT;
  if (vertex_count == 0) return PHX_MC_OK;

  const GradualNearestScope fp_mode;
  if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;

  int64_t pos = start_offset;
  std::vector<std::string_view> tokens;
  for (int64_t r = 0; r < vertex_count; ++r) {
    std::string_view line;
    bool got_line = false;
    while (pos < length) {
      int64_t nl = pos;
      while (nl < length && data[nl] != '\n')
        ++nl;
      const std::string_view trimmed =
          trim_ascii(std::string_view(data + pos, static_cast<std::size_t>(nl - pos)));
      pos = (nl < length) ? nl + 1 : length;
      if (!trimmed.empty()) {
        line = trimmed;
        got_line = true;
        break;
      }
    }
    if (!got_line) return PHX_MC_INVALID_INPUT;
    split_ws(line, tokens);
    if (static_cast<int32_t>(tokens.size()) < col_count) return PHX_MC_INVALID_INPUT;
    for (int32_t c = 0; c < col_count; ++c) {
      const std::string_view tok = tokens[static_cast<std::size_t>(c)];
      double val = 0.0;
      if (!parse_ascii_real_token(tok.data(), tok.data() + tok.size(), val)) {
        return PHX_MC_INVALID_INPUT;
      }
      out_columns_rowmajor[r * col_count + c] = val;
    }
  }
  out_next_offset = pos;
  return PHX_MC_OK;
}

}  // namespace phx::mc::mesh_io
