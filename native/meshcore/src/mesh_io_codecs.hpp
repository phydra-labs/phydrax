// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Internal C++ structures and overflow-checked helpers shared across Layer 2
// mesh, voxel, and GIS codecs.
#pragma once

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#if defined(__APPLE__)
#include <xlocale.h>
#else
#include <locale.h>
#endif

#include "cad_codec_parse.hpp"
#include "phx_mesh_io.h"

namespace phx::mc::mesh_io {

// --------------------------------------------------------- Checked arithmetic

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

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a == 0 || b == 0) {
    out = 0;
    return true;
  }
  if (a > std::numeric_limits<uint64_t>::max() / b) return false;
  out = a * b;
  return true;
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a > std::numeric_limits<uint64_t>::max() - b) return false;
  out = a + b;
  return true;
}

// Strict UTF-8 validation matching Python's `.decode("utf-8", errors="strict")`.
inline bool is_valid_utf8(const char* data, int64_t length) noexcept {
  const auto* p = reinterpret_cast<const uint8_t*>(data);
  int64_t i = 0;
  while (i < length) {
    const uint8_t c = p[i];
    if (c < 0x80U) {
      ++i;
      continue;
    }
    if ((c & 0xE0U) == 0xC0U) {
      if (i + 1 >= length) return false;
      const uint8_t c1 = p[i + 1];
      if ((c1 & 0xC0U) != 0x80U) return false;
      const uint32_t cp = ((static_cast<uint32_t>(c & 0x1FU)) << 6) | (c1 & 0x3FU);
      if (cp < 0x80U) return false;
      i += 2;
    } else if ((c & 0xF0U) == 0xE0U) {
      if (i + 2 >= length) return false;
      const uint8_t c1 = p[i + 1];
      const uint8_t c2 = p[i + 2];
      if ((c1 & 0xC0U) != 0x80U || (c2 & 0xC0U) != 0x80U) return false;
      const uint32_t cp = ((static_cast<uint32_t>(c & 0x0FU)) << 12) |
                          ((static_cast<uint32_t>(c1 & 0x3FU)) << 6) | (c2 & 0x3FU);
      if (cp < 0x800U || (cp >= 0xD800U && cp <= 0xDFFFU)) return false;
      i += 3;
    } else if ((c & 0xF8U) == 0xF0U) {
      if (i + 3 >= length) return false;
      const uint8_t c1 = p[i + 1];
      const uint8_t c2 = p[i + 2];
      const uint8_t c3 = p[i + 3];
      if ((c1 & 0xC0U) != 0x80U || (c2 & 0xC0U) != 0x80U || (c3 & 0xC0U) != 0x80U) return false;
      const uint32_t cp = ((static_cast<uint32_t>(c & 0x07U)) << 18) |
                          ((static_cast<uint32_t>(c1 & 0x3FU)) << 12) |
                          ((static_cast<uint32_t>(c2 & 0x3FU)) << 6) | (c3 & 0x3FU);
      if (cp < 0x10000U || cp > 0x10FFFFU) return false;
      i += 4;
    } else {
      return false;
    }
  }
  return true;
}

inline bool is_valid_ascii(const char* data, int64_t length) noexcept {
  for (int64_t i = 0; i < length; ++i) {
    if (static_cast<unsigned char>(data[i]) >= 0x80U) return false;
  }
  return true;
}

inline void append_double_g17(std::string& out, double value) {
  char buf[64];
#if defined(_WIN32)
  static _locale_t c_loc = _create_locale(LC_NUMERIC, "C");
  const int n = (c_loc != nullptr) ? _snprintf_l(buf, sizeof(buf), "%.17g", c_loc, value)
                                   : std::snprintf(buf, sizeof(buf), "%.17g", value);
  if (n > 0) {
    out.append(buf, std::min<std::size_t>(static_cast<std::size_t>(n), sizeof(buf) - 1U));
  }
#elif defined(__APPLE__)
  static locale_t c_loc = newlocale(LC_NUMERIC_MASK, "C", static_cast<locale_t>(nullptr));
  const int n = (c_loc != nullptr) ? snprintf_l(buf, sizeof(buf), c_loc, "%.17g", value)
                                   : std::snprintf(buf, sizeof(buf), "%.17g", value);
  if (n > 0) {
    out.append(buf, std::min<std::size_t>(static_cast<std::size_t>(n), sizeof(buf) - 1U));
  }
#elif defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
  const auto res = std::to_chars(buf, buf + sizeof(buf), value, std::chars_format::general, 17);
  if (res.ec == std::errc()) {
    out.append(buf, static_cast<std::size_t>(res.ptr - buf));
  }
#else
  static locale_t c_loc = newlocale(LC_NUMERIC_MASK, "C", static_cast<locale_t>(nullptr));
  locale_t prev_loc = (c_loc != nullptr) ? uselocale(c_loc) : static_cast<locale_t>(nullptr);
  const int n = std::snprintf(buf, sizeof(buf), "%.17g", value);
  if (prev_loc != static_cast<locale_t>(nullptr)) {
    uselocale(prev_loc);
  }
  if (n > 0) {
    out.append(buf, std::min<std::size_t>(static_cast<std::size_t>(n), sizeof(buf) - 1U));
  }
#endif
}

inline void append_int64(std::string& out, int64_t value) {
  char buf[32];
  const auto res = std::to_chars(buf, buf + sizeof(buf), value);
  if (res.ec == std::errc()) {
    out.append(buf, static_cast<std::size_t>(res.ptr - buf));
  }
}

inline void append_uint64(std::string& out, uint64_t value) {
  char buf[32];
  const auto res = std::to_chars(buf, buf + sizeof(buf), value);
  if (res.ec == std::errc()) {
    out.append(buf, static_cast<std::size_t>(res.ptr - buf));
  }
}

inline bool parse_ascii_real_token(const char* first, const char* last, double& out) {
  // Accept standard decimal / scientific numbers (reject hex floats like 0x1p0).
  if (first >= last) return false;
  const char* p = first;
  if (*p == '+' || *p == '-') ++p;
  if (p >= last) return false;
  // Reject "inf", "nan", "0x..." by verifying digits or leading dot + digit.
  const unsigned char c0 = static_cast<unsigned char>(*p);
  if (c0 == '0' && p + 1 < last && (p[1] == 'x' || p[1] == 'X')) return false;
  if (!(c0 >= '0' && c0 <= '9') && c0 != '.') return false;
  return phx::mc::codec::detail::parse_double_strict_ascii(first, last, out);
}

inline uint16_t bswap16(uint16_t v) noexcept { return static_cast<uint16_t>((v >> 8) | (v << 8)); }

inline uint32_t bswap32(uint32_t v) noexcept {
  return ((v & 0x000000FFU) << 24) | ((v & 0x0000FF00U) << 8) | ((v & 0x00FF0000U) >> 8) |
         ((v & 0xFF000000U) >> 24);
}

inline uint64_t bswap64(uint64_t v) noexcept {
  return ((v & 0x00000000000000FFULL) << 56) | ((v & 0x000000000000FF00ULL) << 40) |
         ((v & 0x0000000000FF0000ULL) << 24) | ((v & 0x00000000FF000000ULL) << 8) |
         ((v & 0x000000FF00000000ULL) >> 8) | ((v & 0x0000FF0000000000ULL) >> 24) |
         ((v & 0x00FF000000000000ULL) >> 40) | ((v & 0xFF00000000000000ULL) >> 56);
}

template <class T>
inline T read_le(const char* p) noexcept {
  T val{};
  std::memcpy(&val, p, sizeof(T));
  return val;
}

template <class T>
inline T read_endian(const char* p, bool big_endian) noexcept {
  if constexpr (sizeof(T) == 1) {
    return read_le<T>(p);
  } else if constexpr (sizeof(T) == 2) {
    uint16_t u = read_le<uint16_t>(p);
    if (big_endian) u = bswap16(u);
    T val{};
    std::memcpy(&val, &u, sizeof(T));
    return val;
  } else if constexpr (sizeof(T) == 4) {
    uint32_t u = read_le<uint32_t>(p);
    if (big_endian) u = bswap32(u);
    T val{};
    std::memcpy(&val, &u, sizeof(T));
    return val;
  } else if constexpr (sizeof(T) == 8) {
    uint64_t u = read_le<uint64_t>(p);
    if (big_endian) u = bswap64(u);
    T val{};
    std::memcpy(&val, &u, sizeof(T));
    return val;
  }
}

// --------------------------------------------------------- OpenFOAM structs

struct OpenFoamResult {
  int32_t error_kind = PHX_MC_IO_ERR_NONE;
  int32_t format_kind = 0;  // 0=ascii, 1=binary, 2=unknown
  std::string error_message;
  std::vector<double> points;
  std::vector<int64_t> face_offsets;
  std::vector<int32_t> face_vertices;
  std::vector<int32_t> labels;
  std::vector<phx_mc_of_patch_row> patches;
  std::vector<phx_mc_of_kv_row> kvs;
  std::string string_arena;
};

bool of_parse_points(const char* data, int64_t length, int64_t max_vertices, OpenFoamResult& out);
bool of_parse_faces(const char* data, int64_t length, int64_t max_faces, OpenFoamResult& out);
bool of_parse_label_list(const char* data, int64_t length, int64_t max_count, bool allow_empty,
                         OpenFoamResult& out);
bool of_parse_boundary(const char* data, int64_t length, OpenFoamResult& out);
int32_t of_encode_ascii_points(int64_t point_count, const double* points, std::string& out);
int32_t of_encode_ascii_faces(int64_t face_count, const int64_t* face_offsets,
                              const int32_t* face_vertices, std::string& out);
int32_t of_encode_ascii_labels(int64_t label_count, const int32_t* labels, std::string& out);

// --------------------------------------------------------- Gmsh structs

struct GmshResult {
  int32_t error_kind = PHX_MC_IO_ERR_NONE;
  std::string error_message;
  std::vector<int64_t> node_tags;
  std::vector<double> node_coords;
  std::vector<phx_mc_gmsh_param_block_row> param_blocks;
  std::vector<int64_t> param_tags;
  std::vector<double> param_values;
  std::vector<phx_mc_gmsh_elem_block_row> elem_blocks;
  std::vector<int64_t> elem_tags;
  std::vector<int64_t> elem_nodes;
  std::vector<phx_mc_gmsh_entity_row> entities;
  std::vector<int32_t> phys_tags;
  std::vector<int32_t> bnd_tags;
};

bool gmsh_parse_nodes_msh4(const char* data, int64_t length, bool binary, bool big_endian,
                           int64_t max_vertices, GmshResult& out);
bool gmsh_parse_nodes_msh2(const char* data, int64_t length, bool binary, bool big_endian,
                           int64_t max_vertices, GmshResult& out);
bool gmsh_parse_elements_msh4(const char* data, int64_t length, bool binary, bool big_endian,
                              int64_t max_elems, GmshResult& out);
bool gmsh_parse_elements_msh2(const char* data, int64_t length, bool binary, bool big_endian,
                              int64_t max_elems, GmshResult& out);
bool gmsh_parse_entities_msh4(const char* data, int64_t length, bool binary, bool big_endian,
                              GmshResult& out);

// --------------------------------------------------------- Surface IO structs

struct SurfaceIoResult {
  int32_t error_kind = PHX_MC_IO_ERR_NONE;
  int32_t point_is_f32 = 0;
  std::string error_message;
  std::string solid_name;
  std::vector<double> points_f64;
  std::vector<float> points_f32;
  std::vector<phx_mc_surf_block_row> blocks;
  std::vector<int64_t> cell_indices;
  std::vector<phx_mc_surf_group_row> groups;
  std::vector<int64_t> group_entries;  // pairs (block_idx, local_cell_idx)
  std::string group_name_arena;
  int64_t scalar_column_count = 0;
  int64_t scalar_value_count = 0;
  std::vector<double> scalars;  // column-major: col * scalar_value_count + row
};

bool stl_decode_ascii(const char* data, int64_t length, SurfaceIoResult& out);
bool stl_deduplicate_f32(int64_t tri_count, const float* raw_vertices_f32, SurfaceIoResult& out);
int32_t stl_encode_ascii(int64_t point_count, const double* points, int64_t tri_count,
                         const int64_t* triangles, std::string& out);
bool obj_decode(const char* data, int64_t length, SurfaceIoResult& out);
int32_t obj_encode(int64_t point_count, const double* points, int64_t cell_count,
                   const int32_t* cell_prefixes, const int64_t* cell_offsets,
                   const int64_t* cell_vertices, int64_t group_line_count,
                   const int64_t* group_line_cell_idx, const int64_t* group_line_offsets,
                   const char* group_line_bytes, std::string& out);
bool off_decode(const char* data, int64_t length, SurfaceIoResult& out);
int32_t off_encode(int64_t point_count, const double* points, int64_t face_count,
                   const int64_t* face_offsets, const int64_t* face_vertices, std::string& out);
bool ply_decode_faces(const char* data, int64_t length, int64_t start_offset, bool binary,
                      bool big_endian, int64_t face_count, int32_t prop_count,
                      const int32_t* prop_kinds, const int32_t* prop_type1,
                      const int32_t* prop_type2, int32_t target_list_prop, SurfaceIoResult& out,
                      int64_t& out_next_offset);
int32_t ply_decode_ascii_vertices(const char* data, int64_t length, int64_t start_offset,
                                  int64_t vertex_count, int32_t col_count,
                                  double* out_columns_rowmajor, int64_t& out_next_offset);

// --------------------------------------------------------- VTK structs

struct VtkPolyResult {
  int32_t error_kind = PHX_MC_IO_ERR_NONE;
  std::string error_message;
  std::vector<int64_t> cell_face_offsets;
  std::vector<int64_t> cell_unique_offsets;
  std::vector<int64_t> face_vertex_offsets;
  std::vector<int32_t> face_vertices;
  std::vector<int64_t> unique_vertices;
};

int32_t vtk_split_legacy_cells(int64_t n_entries, int64_t total_size, const int64_t* raw_cells,
                               int64_t conn_capacity, int64_t* out_conn, int64_t* out_offsets,
                               int64_t* out_conn_count);
int32_t vtk_parse_ascii_array(const char* data, int64_t length, int64_t start_offset, int64_t count,
                              int32_t dtype_code, void* out_buffer, int64_t* out_next_offset);
int32_t vtk_format_ascii_array(int64_t count, int32_t dtype_code, const void* in_buffer,
                               std::string& out);
bool vtk_decode_polyhedron_streams(int64_t cell_count, const int64_t* stream_offsets,
                                   const int64_t* stream_data, int64_t point_offset,
                                   int64_t point_remap_count, const int64_t* point_remap,
                                   bool strict_min_faces, VtkPolyResult& out);
int32_t vtk_encode_polyhedron_streams(int64_t cell_count, const int64_t* cell_face_offsets,
                                      const int64_t* face_vertex_offsets,
                                      const int64_t* face_vertices, int64_t stream_capacity,
                                      int64_t* out_stream_offsets, int64_t* out_stream_data,
                                      int64_t* out_total_stream_len);

// --------------------------------------------------------- NanoVDB

int32_t nanovdb_encode(const char* name, int64_t name_length, uint32_t grid_type,
                       uint32_t grid_class, int32_t checksum_mode, const double voxel_size[3],
                       const double origin[3], const double background[3], int64_t voxel_count,
                       const int32_t* coords_i32, const void* values_raw, int64_t max_bytes,
                       std::string& out_bytes, std::string& out_err);
int32_t nanovdb_decode_header(const char* data, int64_t length, phx_mc_nanovdb_header_info& info,
                              std::string& out_name, std::string& out_err);
int32_t nanovdb_sample_voxels(const char* data, int64_t length, int64_t query_count,
                              const int32_t* ijk_i32, uint8_t* out_active, double* out_values_3,
                              std::string& out_err);

// --------------------------------------------------------- Urban GIS

struct UrbanLod2Result {
  int32_t error_kind = PHX_MC_IO_ERR_NONE;
  std::string error_message;
  std::vector<double> vertices;
  std::vector<int32_t> triangles;
  std::vector<int32_t> tri_surface_ids;
};

int32_t urban_prune_polygon_corners(int64_t point_count, const double* poly_xy,
                                    double duplicate_tol_m, double collinear_tol_deg,
                                    int64_t out_capacity, double* out_xy, int64_t* out_count);
int32_t urban_ear_clip_2d(int64_t point_count, const double* poly_xy, int64_t tri_capacity,
                          int32_t* out_tris, int64_t* out_tri_count);
int32_t urban_triangulate_lod2(int64_t ring_count, const int64_t* ring_offsets,
                               const double* ring_xyz, double weld_tol, UrbanLod2Result& out);

}  // namespace phx::mc::mesh_io
