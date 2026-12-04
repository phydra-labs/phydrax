// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Fast overflow-checked C++20 parser & serializer for VTK Legacy 4.2 ASCII/binary
// cell lists, numeric arrays, and VTK/VTKHDF polyhedron face streams.

#include "mesh_io_codecs.hpp"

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

bool set_vtk_err(VtkPolyResult& out, std::string msg) {
  out.error_kind = PHX_MC_IO_ERR_MALFORMED;
  out.error_message = std::move(msg);
  return false;
}

template <class T>
bool parse_signed_int(const char* b, const char* e, T& out) noexcept {
  int64_t v = 0;
  if (!phx::mc::codec::detail::parse_int64_strict(b, e, v)) return false;
  if (v < static_cast<int64_t>(std::numeric_limits<T>::min()) ||
      v > static_cast<int64_t>(std::numeric_limits<T>::max())) {
    return false;
  }
  out = static_cast<T>(v);
  return true;
}

template <class T>
bool parse_unsigned_int(const char* b, const char* e, T& out) noexcept {
  if (b >= e) return false;
  if (*b == '+') {
    ++b;
    if (b >= e || *b == '-') return false;
  }
  uint64_t v = 0;
  const auto res = std::from_chars(b, e, v);
  if (res.ec != std::errc() || res.ptr != e) return false;
  if (v > static_cast<uint64_t>(std::numeric_limits<T>::max())) return false;
  out = static_cast<T>(v);
  return true;
}

}  // namespace

int32_t vtk_split_legacy_cells(int64_t n_entries, int64_t total_size, const int64_t* raw_cells,
                               int64_t conn_capacity, int64_t* out_conn, int64_t* out_offsets,
                               int64_t* out_conn_count) {
  if (out_conn_count != nullptr) *out_conn_count = 0;
  if (n_entries < 0 || total_size < 0 || out_conn_count == nullptr ||
      (total_size > 0 && raw_cells == nullptr) || conn_capacity < 0) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (n_entries == 0) return PHX_MC_OK;

  // Validate entire stream and compute exact connectivity count before writing.
  int64_t pos = 0;
  int64_t total_conn = 0;
  for (int64_t i = 0; i < n_entries; ++i) {
    if (pos >= total_size) return PHX_MC_INVALID_INPUT;
    const int64_t k = raw_cells[pos];
    ++pos;
    if (k < 0 || k > total_size - pos) return PHX_MC_INVALID_INPUT;
    pos += k;
    total_conn += k;
  }
  *out_conn_count = total_conn;
  if (conn_capacity == 0 && out_conn == nullptr && out_offsets == nullptr) {
    return PHX_MC_OK;
  }
  if (conn_capacity < total_conn) return PHX_MC_CAPACITY_EXCEEDED;
  if (out_offsets == nullptr || (total_conn > 0 && out_conn == nullptr)) {
    return PHX_MC_INVALID_ARGUMENT;
  }

  pos = 0;
  int64_t running = 0;
  for (int64_t i = 0; i < n_entries; ++i) {
    const int64_t k = raw_cells[pos++];
    if (k > 0) {
      std::memcpy(out_conn + running, raw_cells + pos,
                  static_cast<std::size_t>(k) * sizeof(int64_t));
      pos += k;
      running += k;
    }
    out_offsets[i] = running;
  }
  return PHX_MC_OK;
}

int32_t vtk_parse_ascii_array(const char* data, int64_t length, int64_t start_offset, int64_t count,
                              int32_t dtype_code, void* out_buffer, int64_t* out_next_offset) {
  if (out_next_offset != nullptr) *out_next_offset = start_offset;
  if (start_offset < 0 || start_offset > length || count < 0 || out_next_offset == nullptr ||
      (count > 0 && (data == nullptr || out_buffer == nullptr))) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (count == 0) return PHX_MC_OK;

  const GradualNearestScope fp_mode;
  if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;

  int64_t pos = start_offset;
  int64_t parsed = 0;
  auto store_token = [&](const char* b, const char* e) -> bool {
    switch (dtype_code) {
      case PHX_MC_IO_DTYPE_INT8:
        return parse_signed_int(b, e, static_cast<int8_t*>(out_buffer)[parsed]);
      case PHX_MC_IO_DTYPE_UINT8:
        return parse_unsigned_int(b, e, static_cast<uint8_t*>(out_buffer)[parsed]);
      case PHX_MC_IO_DTYPE_INT16:
        return parse_signed_int(b, e, static_cast<int16_t*>(out_buffer)[parsed]);
      case PHX_MC_IO_DTYPE_UINT16:
        return parse_unsigned_int(b, e, static_cast<uint16_t*>(out_buffer)[parsed]);
      case PHX_MC_IO_DTYPE_INT32:
        return parse_signed_int(b, e, static_cast<int32_t*>(out_buffer)[parsed]);
      case PHX_MC_IO_DTYPE_UINT32:
        return parse_unsigned_int(b, e, static_cast<uint32_t*>(out_buffer)[parsed]);
      case PHX_MC_IO_DTYPE_INT64:
        return parse_signed_int(b, e, static_cast<int64_t*>(out_buffer)[parsed]);
      case PHX_MC_IO_DTYPE_UINT64:
        return parse_unsigned_int(b, e, static_cast<uint64_t*>(out_buffer)[parsed]);
      case PHX_MC_IO_DTYPE_FLOAT32: {
        double v = 0.0;
        if (!parse_ascii_real_token(b, e, v) || !std::isfinite(v)) return false;
        if (std::fabs(v) > static_cast<double>(std::numeric_limits<float>::max())) return false;
        const float vf = static_cast<float>(v);
        if (!std::isfinite(vf)) return false;
        static_cast<float*>(out_buffer)[parsed] = vf;
        return true;
      }
      case PHX_MC_IO_DTYPE_FLOAT64: {
        double v = 0.0;
        if (!parse_ascii_real_token(b, e, v) || !std::isfinite(v)) return false;
        static_cast<double*>(out_buffer)[parsed] = v;
        return true;
      }
      default:
        return false;
    }
  };

  // Match `_LegacyVtkCursor._read_ascii_values`: consume whole non-empty lines until
  // `parsed >= count`; fail if EOF reached early or extra tokens exist on final line.
  while (parsed < count) {
    if (pos >= length) return PHX_MC_INVALID_INPUT;
    int64_t nl = pos;
    while (nl < length && data[nl] != '\n')
      ++nl;
    int64_t lp = pos;
    const int64_t le = nl;
    pos = (nl < length) ? nl + 1 : length;
    while (lp < le) {
      while (lp < le &&
             phx::mc::codec::detail::is_ascii_space(static_cast<unsigned char>(data[lp]))) {
        ++lp;
      }
      if (lp >= le) break;
      const int64_t tb = lp;
      while (lp < le &&
             !phx::mc::codec::detail::is_ascii_space(static_cast<unsigned char>(data[lp]))) {
        ++lp;
      }
      if (parsed >= count) {
        return PHX_MC_INVALID_INPUT;  // Unexpected extra tokens on line.
      }
      if (!store_token(data + tb, data + lp)) {
        return PHX_MC_INVALID_INPUT;
      }
      ++parsed;
    }
  }
  *out_next_offset = pos;
  return PHX_MC_OK;
}

int32_t vtk_format_ascii_array(int64_t count, int32_t dtype_code, const void* in_buffer,
                               std::string& out) {
  if (count < 0 || (count > 0 && in_buffer == nullptr)) return PHX_MC_INVALID_ARGUMENT;
  const GradualNearestScope fp_mode;
  if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;
  out.clear();
  out.reserve(static_cast<std::size_t>(count) * 12U + 2U);
  for (int64_t i = 0; i < count; ++i) {
    if (i > 0) out.push_back(' ');
    switch (dtype_code) {
      case PHX_MC_IO_DTYPE_INT8:
        append_int64(out, static_cast<int64_t>(static_cast<const int8_t*>(in_buffer)[i]));
        break;
      case PHX_MC_IO_DTYPE_UINT8:
        append_uint64(out, static_cast<uint64_t>(static_cast<const uint8_t*>(in_buffer)[i]));
        break;
      case PHX_MC_IO_DTYPE_INT16:
        append_int64(out, static_cast<int64_t>(static_cast<const int16_t*>(in_buffer)[i]));
        break;
      case PHX_MC_IO_DTYPE_UINT16:
        append_uint64(out, static_cast<uint64_t>(static_cast<const uint16_t*>(in_buffer)[i]));
        break;
      case PHX_MC_IO_DTYPE_INT32:
        append_int64(out, static_cast<int64_t>(static_cast<const int32_t*>(in_buffer)[i]));
        break;
      case PHX_MC_IO_DTYPE_UINT32:
        append_uint64(out, static_cast<uint64_t>(static_cast<const uint32_t*>(in_buffer)[i]));
        break;
      case PHX_MC_IO_DTYPE_INT64:
        append_int64(out, static_cast<const int64_t*>(in_buffer)[i]);
        break;
      case PHX_MC_IO_DTYPE_UINT64:
        append_uint64(out, static_cast<const uint64_t*>(in_buffer)[i]);
        break;
      case PHX_MC_IO_DTYPE_FLOAT32:
        append_double_g17(out, static_cast<double>(static_cast<const float*>(in_buffer)[i]));
        break;
      case PHX_MC_IO_DTYPE_FLOAT64:
        append_double_g17(out, static_cast<const double*>(in_buffer)[i]);
        break;
      default:
        return PHX_MC_INVALID_ARGUMENT;
    }
  }
  out.push_back('\n');
  return PHX_MC_OK;
}

bool vtk_decode_polyhedron_streams(int64_t cell_count, const int64_t* stream_offsets,
                                   const int64_t* stream_data, int64_t point_offset,
                                   int64_t point_remap_count, const int64_t* point_remap,
                                   bool strict_min_faces, VtkPolyResult& out) {
  out = VtkPolyResult{};
  if (cell_count < 0 || stream_offsets == nullptr || (point_remap_count < 0) ||
      (point_remap_count > 0 && point_remap == nullptr)) {
    return set_vtk_err(out, "Invalid polyhedron stream arguments.");
  }
  if (stream_offsets[0] != 0) {
    return set_vtk_err(out, "Polyhedron stream offsets must start at zero.");
  }
  for (int64_t c = 0; c < cell_count; ++c) {
    if (stream_offsets[c + 1] < stream_offsets[c]) {
      return set_vtk_err(out, "Polyhedron stream offsets must be nondecreasing.");
    }
  }
  const int64_t total_stream = stream_offsets[cell_count];
  if (total_stream > 0 && stream_data == nullptr) {
    return set_vtk_err(out, "Invalid polyhedron stream length.");
  }

  out.cell_face_offsets.reserve(static_cast<std::size_t>(cell_count) + 1U);
  out.cell_unique_offsets.reserve(static_cast<std::size_t>(cell_count) + 1U);
  out.cell_face_offsets.push_back(0);
  out.cell_unique_offsets.push_back(0);
  out.face_vertex_offsets.push_back(0);

  FlatHashSet<int64_t> seen;
  for (int64_t c = 0; c < cell_count; ++c) {
    const int64_t s_beg = stream_offsets[c];
    const int64_t s_end = stream_offsets[c + 1];
    if (s_end < s_beg) return set_vtk_err(out, "Polyhedron stream offsets must be nondecreasing.");
    const int64_t s_len = s_end - s_beg;
    if (s_len == 0) {
      if (strict_min_faces) {
        return set_vtk_err(out, "VTK_POLYHEDRON face stream is truncated.");
      }
      out.cell_face_offsets.push_back(static_cast<int64_t>(out.face_vertex_offsets.size()) - 1);
      out.cell_unique_offsets.push_back(static_cast<int64_t>(out.unique_vertices.size()));
      continue;
    }
    if (strict_min_faces && s_len < 5) {
      return set_vtk_err(out, "VTK_POLYHEDRON face stream is truncated.");
    }
    const int64_t n_faces = stream_data[s_beg];
    if (n_faces < 0 || (strict_min_faces && n_faces < 4)) {
      return set_vtk_err(out, "VTK_POLYHEDRON requires at least four faces.");
    }
    int64_t cursor = s_beg + 1;
    seen.clear();
    for (int64_t fi = 0; fi < n_faces; ++fi) {
      if (cursor >= s_end) {
        return set_vtk_err(out, "VTK_POLYHEDRON face stream is truncated.");
      }
      const int64_t arity = stream_data[cursor++];
      if (arity < 0 || (strict_min_faces && arity < 3) || arity > s_end - cursor) {
        return set_vtk_err(out, "VTK_POLYHEDRON face loop is malformed.");
      }
      for (int64_t j = 0; j < arity; ++j) {
        int64_t vid = stream_data[cursor + j] + point_offset;
        if (point_remap != nullptr) {
          if (vid < 0 || vid >= point_remap_count) {
            return set_vtk_err(out, "VTK_POLYHEDRON vertex index out of remap range.");
          }
          vid = point_remap[vid];
        }
        if (vid < std::numeric_limits<int32_t>::min() ||
            vid > std::numeric_limits<int32_t>::max()) {
          return set_vtk_err(out, "VTK_POLYHEDRON vertex index overflows int32.");
        }
        out.face_vertices.push_back(static_cast<int32_t>(vid));
        if (seen.insert(vid).second) {
          out.unique_vertices.push_back(vid);
        }
      }
      cursor += arity;
      out.face_vertex_offsets.push_back(static_cast<int64_t>(out.face_vertices.size()));
    }
    if (strict_min_faces && cursor != s_end) {
      return set_vtk_err(out, "VTK_POLYHEDRON face stream has trailing data.");
    }
    out.cell_face_offsets.push_back(static_cast<int64_t>(out.face_vertex_offsets.size()) - 1);
    out.cell_unique_offsets.push_back(static_cast<int64_t>(out.unique_vertices.size()));
  }
  return true;
}

int32_t vtk_encode_polyhedron_streams(int64_t cell_count, const int64_t* cell_face_offsets,
                                      const int64_t* face_vertex_offsets,
                                      const int64_t* face_vertices, int64_t stream_capacity,
                                      int64_t* out_stream_offsets, int64_t* out_stream_data,
                                      int64_t* out_total_stream_len) {
  if (out_total_stream_len != nullptr) *out_total_stream_len = 0;
  if (cell_count < 0 || cell_face_offsets == nullptr || face_vertex_offsets == nullptr ||
      out_total_stream_len == nullptr || stream_capacity < 0) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (cell_face_offsets[0] != 0 || face_vertex_offsets[0] != 0) return PHX_MC_INVALID_INPUT;
  for (int64_t c = 0; c < cell_count; ++c) {
    if (cell_face_offsets[c + 1] < cell_face_offsets[c]) return PHX_MC_INVALID_INPUT;
  }
  const int64_t total_faces = cell_face_offsets[cell_count];
  for (int64_t f = 0; f < total_faces; ++f) {
    if (face_vertex_offsets[f + 1] < face_vertex_offsets[f]) return PHX_MC_INVALID_INPUT;
  }
  const int64_t total_fv = face_vertex_offsets[total_faces];
  if (total_fv > 0 && face_vertices == nullptr) return PHX_MC_INVALID_ARGUMENT;

  int64_t needed = 0;
  for (int64_t c = 0; c < cell_count; ++c) {
    const int64_t fb = cell_face_offsets[c];
    const int64_t fe = cell_face_offsets[c + 1];
    int64_t cell_len = 1;  // n_faces
    for (int64_t f = fb; f < fe; ++f) {
      const int64_t vb = face_vertex_offsets[f];
      const int64_t ve = face_vertex_offsets[f + 1];
      int64_t face_len = 0;
      if (!checked_add_i64(1, ve - vb, face_len) ||
          !checked_add_i64(cell_len, face_len, cell_len)) {
        return PHX_MC_INDEX_RANGE_ERROR;
      }
    }
    if (!checked_add_i64(needed, cell_len, needed)) return PHX_MC_INDEX_RANGE_ERROR;
  }
  *out_total_stream_len = needed;
  if (stream_capacity == 0 && out_stream_offsets == nullptr && out_stream_data == nullptr) {
    return PHX_MC_OK;
  }
  if (stream_capacity < needed) return PHX_MC_CAPACITY_EXCEEDED;
  if (out_stream_offsets == nullptr || (needed > 0 && out_stream_data == nullptr)) {
    return PHX_MC_INVALID_ARGUMENT;
  }

  int64_t pos = 0;
  out_stream_offsets[0] = 0;
  for (int64_t c = 0; c < cell_count; ++c) {
    const int64_t fb = cell_face_offsets[c];
    const int64_t fe = cell_face_offsets[c + 1];
    out_stream_data[pos++] = fe - fb;
    for (int64_t f = fb; f < fe; ++f) {
      const int64_t vb = face_vertex_offsets[f];
      const int64_t ve = face_vertex_offsets[f + 1];
      const int64_t k = ve - vb;
      out_stream_data[pos++] = k;
      if (k > 0) {
        std::memcpy(out_stream_data + pos, face_vertices + vb,
                    static_cast<std::size_t>(k) * sizeof(int64_t));
        pos += k;
      }
    }
    out_stream_offsets[c + 1] = pos;
  }
  return PHX_MC_OK;
}

}  // namespace phx::mc::mesh_io
