// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Layer 2 (phx_meshcore) C ABI adapter with capi_guard exception firewall and
// handle/buffer lifetime management for all mesh, voxel, and GIS codecs.

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>

#include "capi_guard.hpp"
#include "mesh_io_codecs.hpp"
#include "mesh_io_polyhedral.hpp"
#include "phx_mesh_io.h"

struct phx_mc_io_bytes {
  std::string data;
};

struct phx_mc_of_result {
  phx::mc::mesh_io::OpenFoamResult res;
  bool ok = false;
};

struct phx_mc_gmsh_result {
  phx::mc::mesh_io::GmshResult res;
  bool ok = false;
};

struct phx_mc_surface_io_result {
  phx::mc::mesh_io::SurfaceIoResult res;
  bool ok = false;
};

struct phx_mc_vtk_poly_result {
  phx::mc::mesh_io::VtkPolyResult res;
  bool ok = false;
};

struct phx_mc_urban_lod2_result {
  phx::mc::mesh_io::UrbanLod2Result res;
  bool ok = false;
};

namespace {

void copy_err_string(const std::string& src, int64_t capacity, char* dst) noexcept {
  if (dst == nullptr || capacity <= 0) return;
  const int64_t copy_len = std::min<int64_t>(static_cast<int64_t>(src.size()), capacity - 1);
  if (copy_len > 0) std::memcpy(dst, src.data(), static_cast<std::size_t>(copy_len));
  dst[copy_len] = '\0';
}

void fill_of_summary(const phx::mc::mesh_io::OpenFoamResult& r, phx_mc_of_summary& s) noexcept {
  std::memset(&s, 0, sizeof(s));
  s.error_kind = r.error_kind;
  s.format_kind = r.format_kind;
  s.point_count = static_cast<int64_t>(r.points.size() / 3U);
  s.face_count = r.face_offsets.empty() ? 0 : static_cast<int64_t>(r.face_offsets.size()) - 1;
  s.total_face_vertices = static_cast<int64_t>(r.face_vertices.size());
  s.label_count = static_cast<int64_t>(r.labels.size());
  s.patch_count = static_cast<int64_t>(r.patches.size());
  s.kv_count = static_cast<int64_t>(r.kvs.size());
  s.string_bytes = static_cast<int64_t>(r.string_arena.size());
  s.error_message_length = static_cast<int64_t>(r.error_message.size());
}

void fill_gmsh_summary(const phx::mc::mesh_io::GmshResult& r, phx_mc_gmsh_summary& s) noexcept {
  std::memset(&s, 0, sizeof(s));
  s.error_kind = r.error_kind;
  s.node_count = static_cast<int64_t>(r.node_tags.size());
  s.param_block_count = static_cast<int64_t>(r.param_blocks.size());
  s.total_param_nodes = static_cast<int64_t>(r.param_tags.size());
  s.total_param_values = static_cast<int64_t>(r.param_values.size());
  s.elem_block_count = static_cast<int64_t>(r.elem_blocks.size());
  s.total_elems = static_cast<int64_t>(r.elem_tags.size());
  s.total_elem_nodes = static_cast<int64_t>(r.elem_nodes.size());
  s.entity_count = static_cast<int64_t>(r.entities.size());
  s.total_phys_tags = static_cast<int64_t>(r.phys_tags.size());
  s.total_bnd_tags = static_cast<int64_t>(r.bnd_tags.size());
  s.error_message_length = static_cast<int64_t>(r.error_message.size());
}

void fill_surface_summary(const phx::mc::mesh_io::SurfaceIoResult& r,
                          phx_mc_surface_io_summary& s) noexcept {
  std::memset(&s, 0, sizeof(s));
  s.error_kind = r.error_kind;
  s.point_is_f32 = r.point_is_f32;
  s.point_count = (r.point_is_f32 != 0) ? static_cast<int64_t>(r.points_f32.size() / 3U)
                                        : static_cast<int64_t>(r.points_f64.size() / 3U);
  s.block_count = static_cast<int64_t>(r.blocks.size());
  s.total_cell_indices = static_cast<int64_t>(r.cell_indices.size());
  s.group_count = static_cast<int64_t>(r.groups.size());
  s.total_group_entries = static_cast<int64_t>(r.group_entries.size() / 2U);
  s.group_name_bytes = static_cast<int64_t>(r.group_name_arena.size());
  s.solid_name_length = static_cast<int64_t>(r.solid_name.size());
  s.scalar_column_count = r.scalar_column_count;
  s.scalar_value_count = r.scalar_value_count;
  s.error_message_length = static_cast<int64_t>(r.error_message.size());
}

}  // namespace

extern "C" {

// --------------------------------------------------------- Generic byte buffer

int64_t phx_mc_io_bytes_size(const phx_mc_io_bytes* buf) {
  return (buf == nullptr) ? -1 : static_cast<int64_t>(buf->data.size());
}

int32_t phx_mc_io_bytes_copy(const phx_mc_io_bytes* buf, int64_t capacity, char* out_data) {
  return phx::mc::guarded([&]() -> int32_t {
    if (buf == nullptr || capacity < 0) return PHX_MC_INVALID_ARGUMENT;
    const auto sz = static_cast<int64_t>(buf->data.size());
    if (capacity < sz) return PHX_MC_CAPACITY_EXCEEDED;
    if (sz > 0 && out_data == nullptr) return PHX_MC_INVALID_ARGUMENT;
    if (sz > 0) std::memcpy(out_data, buf->data.data(), static_cast<std::size_t>(sz));
    return PHX_MC_OK;
  });
}

void phx_mc_io_bytes_free(phx_mc_io_bytes* buf) { delete buf; }

// --------------------------------------------------------- Polyhedral & Facet Lookup

int32_t phx_mc_orient_polyhedra_batch(int64_t point_count, const double* coordinates,
                                      int64_t cell_count, const int64_t* cell_face_offsets,
                                      int64_t face_count, const int64_t* face_vertex_offsets,
                                      const int32_t* face_vertices, int8_t* out_face_flips,
                                      int32_t* out_oriented_vertices) {
  return phx::mc::guarded([&]() -> int32_t {
    return phx::mc::mesh_io::orient_polyhedra_batch(
        point_count, coordinates, cell_count, cell_face_offsets, face_count, face_vertex_offsets,
        face_vertices, out_face_flips, out_oriented_vertices);
  });
}

int32_t phx_mc_polyhedra_signed_volumes6(int64_t point_count, const double* coordinates,
                                         int64_t cell_count, const int64_t* cell_face_offsets,
                                         int64_t face_count, const int64_t* face_vertex_offsets,
                                         const int32_t* face_vertices, double* out_volumes6) {
  return phx::mc::guarded([&]() -> int32_t {
    return phx::mc::mesh_io::polyhedra_signed_volumes6(
        point_count, coordinates, cell_count, cell_face_offsets, face_count, face_vertex_offsets,
        face_vertices, out_volumes6);
  });
}

int32_t phx_mc_facet_lookup_match(int32_t mode, int64_t haystack_count,
                                  const int64_t* haystack_offsets, const int32_t* haystack_vertices,
                                  const int64_t* haystack_ids, int64_t query_count,
                                  const int64_t* query_offsets, const int32_t* query_vertices,
                                  int64_t not_found_id, int64_t* out_matched_ids,
                                  int64_t* out_matched_rows) {
  return phx::mc::guarded([&]() -> int32_t {
    return phx::mc::mesh_io::facet_lookup_match(
        mode, haystack_count, haystack_offsets, haystack_vertices, haystack_ids, query_count,
        query_offsets, query_vertices, not_found_id, out_matched_ids, out_matched_rows);
  });
}

// --------------------------------------------------------- OpenFOAM

int32_t phx_mc_of_parse_points(const char* data, int64_t length, int64_t max_vertices,
                               phx_mc_of_result** out_res, phx_mc_of_summary* summary) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_res != nullptr) *out_res = nullptr;
    if (summary == nullptr || length < 0 || (length > 0 && data == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    auto handle = std::make_unique<phx_mc_of_result>();
    handle->ok = phx::mc::mesh_io::of_parse_points(data, length, max_vertices, handle->res);
    fill_of_summary(handle->res, *summary);
    const bool ok = handle->ok;
    if (out_res != nullptr) *out_res = handle.release();
    return ok ? PHX_MC_OK : PHX_MC_INVALID_INPUT;
  });
}

int32_t phx_mc_of_parse_faces(const char* data, int64_t length, int64_t max_faces,
                              phx_mc_of_result** out_res, phx_mc_of_summary* summary) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_res != nullptr) *out_res = nullptr;
    if (summary == nullptr || length < 0 || (length > 0 && data == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    auto handle = std::make_unique<phx_mc_of_result>();
    handle->ok = phx::mc::mesh_io::of_parse_faces(data, length, max_faces, handle->res);
    fill_of_summary(handle->res, *summary);
    const bool ok = handle->ok;
    if (out_res != nullptr) *out_res = handle.release();
    return ok ? PHX_MC_OK : PHX_MC_INVALID_INPUT;
  });
}

int32_t phx_mc_of_parse_label_list(const char* data, int64_t length, int64_t max_count,
                                   int32_t allow_empty, phx_mc_of_result** out_res,
                                   phx_mc_of_summary* summary) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_res != nullptr) *out_res = nullptr;
    if (summary == nullptr || length < 0 || (length > 0 && data == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    auto handle = std::make_unique<phx_mc_of_result>();
    handle->ok = phx::mc::mesh_io::of_parse_label_list(data, length, max_count, allow_empty != 0,
                                                       handle->res);
    fill_of_summary(handle->res, *summary);
    const bool ok = handle->ok;
    if (out_res != nullptr) *out_res = handle.release();
    return ok ? PHX_MC_OK : PHX_MC_INVALID_INPUT;
  });
}

int32_t phx_mc_of_parse_boundary(const char* data, int64_t length, phx_mc_of_result** out_res,
                                 phx_mc_of_summary* summary) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_res != nullptr) *out_res = nullptr;
    if (summary == nullptr || length < 0 || (length > 0 && data == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    auto handle = std::make_unique<phx_mc_of_result>();
    handle->ok = phx::mc::mesh_io::of_parse_boundary(data, length, handle->res);
    fill_of_summary(handle->res, *summary);
    const bool ok = handle->ok;
    if (out_res != nullptr) *out_res = handle.release();
    return ok ? PHX_MC_OK : PHX_MC_INVALID_INPUT;
  });
}

int32_t phx_mc_of_export_points(const phx_mc_of_result* res, int64_t point_capacity,
                                double* out_points) {
  return phx::mc::guarded([&]() -> int32_t {
    if (res == nullptr || !res->ok || point_capacity < 0) return PHX_MC_INVALID_ARGUMENT;
    const auto n = static_cast<int64_t>(res->res.points.size() / 3U);
    if (point_capacity < n) return PHX_MC_CAPACITY_EXCEEDED;
    if (!phx::mc::output_bank_valid(res->res.points, out_points)) return PHX_MC_INVALID_ARGUMENT;
    phx::mc::copy_output_bank(res->res.points, out_points);
    return PHX_MC_OK;
  });
}

int32_t phx_mc_of_export_faces(const phx_mc_of_result* res, int64_t face_offset_capacity,
                               int64_t* out_face_offsets, int64_t vertex_capacity,
                               int32_t* out_face_vertices) {
  return phx::mc::guarded([&]() -> int32_t {
    if (res == nullptr || !res->ok || face_offset_capacity < 0 || vertex_capacity < 0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (face_offset_capacity < static_cast<int64_t>(res->res.face_offsets.size()) ||
        vertex_capacity < static_cast<int64_t>(res->res.face_vertices.size())) {
      return PHX_MC_CAPACITY_EXCEEDED;
    }
    if (!phx::mc::output_bank_valid(res->res.face_offsets, out_face_offsets) ||
        !phx::mc::output_bank_valid(res->res.face_vertices, out_face_vertices)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    phx::mc::copy_output_bank(res->res.face_offsets, out_face_offsets);
    phx::mc::copy_output_bank(res->res.face_vertices, out_face_vertices);
    return PHX_MC_OK;
  });
}

int32_t phx_mc_of_export_labels(const phx_mc_of_result* res, int64_t label_capacity,
                                int32_t* out_labels) {
  return phx::mc::guarded([&]() -> int32_t {
    if (res == nullptr || !res->ok || label_capacity < 0) return PHX_MC_INVALID_ARGUMENT;
    if (label_capacity < static_cast<int64_t>(res->res.labels.size())) {
      return PHX_MC_CAPACITY_EXCEEDED;
    }
    if (!phx::mc::output_bank_valid(res->res.labels, out_labels)) return PHX_MC_INVALID_ARGUMENT;
    phx::mc::copy_output_bank(res->res.labels, out_labels);
    return PHX_MC_OK;
  });
}

int32_t phx_mc_of_export_boundary(const phx_mc_of_result* res, int64_t patch_capacity,
                                  phx_mc_of_patch_row* out_patches, int64_t kv_capacity,
                                  phx_mc_of_kv_row* out_kvs, int64_t string_capacity,
                                  char* out_strings) {
  return phx::mc::guarded([&]() -> int32_t {
    if (res == nullptr || !res->ok || patch_capacity < 0 || kv_capacity < 0 ||
        string_capacity < 0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (patch_capacity < static_cast<int64_t>(res->res.patches.size()) ||
        kv_capacity < static_cast<int64_t>(res->res.kvs.size()) ||
        string_capacity < static_cast<int64_t>(res->res.string_arena.size())) {
      return PHX_MC_CAPACITY_EXCEEDED;
    }
    if (!phx::mc::output_bank_valid(res->res.patches, out_patches) ||
        !phx::mc::output_bank_valid(res->res.kvs, out_kvs) ||
        (!res->res.string_arena.empty() && out_strings == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    phx::mc::copy_output_bank(res->res.patches, out_patches);
    phx::mc::copy_output_bank(res->res.kvs, out_kvs);
    if (!res->res.string_arena.empty()) {
      std::copy_n(res->res.string_arena.data(), res->res.string_arena.size(), out_strings);
    }
    return PHX_MC_OK;
  });
}

int32_t phx_mc_of_error_message(const phx_mc_of_result* res, int64_t capacity, char* out_message) {
  return phx::mc::guarded([&]() -> int32_t {
    if (res == nullptr || capacity < 0) return PHX_MC_INVALID_ARGUMENT;
    const auto len = static_cast<int64_t>(res->res.error_message.size());
    if (capacity < len) return PHX_MC_CAPACITY_EXCEEDED;
    if (len > 0 && out_message == nullptr) return PHX_MC_INVALID_ARGUMENT;
    if (len > 0)
      std::memcpy(out_message, res->res.error_message.data(), static_cast<std::size_t>(len));
    return PHX_MC_OK;
  });
}

void phx_mc_of_free(phx_mc_of_result* res) { delete res; }

int32_t phx_mc_of_encode_ascii_points(int64_t point_count, const double* points,
                                      phx_mc_io_bytes** out_bytes) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_bytes != nullptr) *out_bytes = nullptr;
    if (out_bytes == nullptr) return PHX_MC_INVALID_ARGUMENT;
    auto handle = std::make_unique<phx_mc_io_bytes>();
    const int32_t rc = phx::mc::mesh_io::of_encode_ascii_points(point_count, points, handle->data);
    if (rc != PHX_MC_OK) return rc;
    *out_bytes = handle.release();
    return PHX_MC_OK;
  });
}

int32_t phx_mc_of_encode_ascii_faces(int64_t face_count, const int64_t* face_offsets,
                                     const int32_t* face_vertices, phx_mc_io_bytes** out_bytes) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_bytes != nullptr) *out_bytes = nullptr;
    if (out_bytes == nullptr) return PHX_MC_INVALID_ARGUMENT;
    auto handle = std::make_unique<phx_mc_io_bytes>();
    const int32_t rc = phx::mc::mesh_io::of_encode_ascii_faces(face_count, face_offsets,
                                                               face_vertices, handle->data);
    if (rc != PHX_MC_OK) return rc;
    *out_bytes = handle.release();
    return PHX_MC_OK;
  });
}

int32_t phx_mc_of_encode_ascii_labels(int64_t label_count, const int32_t* labels,
                                      phx_mc_io_bytes** out_bytes) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_bytes != nullptr) *out_bytes = nullptr;
    if (out_bytes == nullptr) return PHX_MC_INVALID_ARGUMENT;
    auto handle = std::make_unique<phx_mc_io_bytes>();
    const int32_t rc = phx::mc::mesh_io::of_encode_ascii_labels(label_count, labels, handle->data);
    if (rc != PHX_MC_OK) return rc;
    *out_bytes = handle.release();
    return PHX_MC_OK;
  });
}

// --------------------------------------------------------- Gmsh

int32_t phx_mc_gmsh_parse_nodes_msh4(const char* data, int64_t length, int32_t binary,
                                     int32_t big_endian, int64_t max_vertices,
                                     phx_mc_gmsh_result** out_res, phx_mc_gmsh_summary* summary) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_res != nullptr) *out_res = nullptr;
    if (summary == nullptr || length < 0 || (length > 0 && data == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    auto handle = std::make_unique<phx_mc_gmsh_result>();
    handle->ok = phx::mc::mesh_io::gmsh_parse_nodes_msh4(data, length, binary != 0, big_endian != 0,
                                                         max_vertices, handle->res);
    fill_gmsh_summary(handle->res, *summary);
    const bool ok = handle->ok;
    if (out_res != nullptr) *out_res = handle.release();
    return ok ? PHX_MC_OK : PHX_MC_INVALID_INPUT;
  });
}

int32_t phx_mc_gmsh_parse_nodes_msh2(const char* data, int64_t length, int32_t binary,
                                     int32_t big_endian, int64_t max_vertices,
                                     phx_mc_gmsh_result** out_res, phx_mc_gmsh_summary* summary) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_res != nullptr) *out_res = nullptr;
    if (summary == nullptr || length < 0 || (length > 0 && data == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    auto handle = std::make_unique<phx_mc_gmsh_result>();
    handle->ok = phx::mc::mesh_io::gmsh_parse_nodes_msh2(data, length, binary != 0, big_endian != 0,
                                                         max_vertices, handle->res);
    fill_gmsh_summary(handle->res, *summary);
    const bool ok = handle->ok;
    if (out_res != nullptr) *out_res = handle.release();
    return ok ? PHX_MC_OK : PHX_MC_INVALID_INPUT;
  });
}

int32_t phx_mc_gmsh_parse_elements_msh4(const char* data, int64_t length, int32_t binary,
                                        int32_t big_endian, int64_t max_elems,
                                        phx_mc_gmsh_result** out_res,
                                        phx_mc_gmsh_summary* summary) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_res != nullptr) *out_res = nullptr;
    if (summary == nullptr || length < 0 || (length > 0 && data == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    auto handle = std::make_unique<phx_mc_gmsh_result>();
    handle->ok = phx::mc::mesh_io::gmsh_parse_elements_msh4(
        data, length, binary != 0, big_endian != 0, max_elems, handle->res);
    fill_gmsh_summary(handle->res, *summary);
    const bool ok = handle->ok;
    if (out_res != nullptr) *out_res = handle.release();
    return ok ? PHX_MC_OK : PHX_MC_INVALID_INPUT;
  });
}

int32_t phx_mc_gmsh_parse_elements_msh2(const char* data, int64_t length, int32_t binary,
                                        int32_t big_endian, int64_t max_elems,
                                        phx_mc_gmsh_result** out_res,
                                        phx_mc_gmsh_summary* summary) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_res != nullptr) *out_res = nullptr;
    if (summary == nullptr || length < 0 || (length > 0 && data == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    auto handle = std::make_unique<phx_mc_gmsh_result>();
    handle->ok = phx::mc::mesh_io::gmsh_parse_elements_msh2(
        data, length, binary != 0, big_endian != 0, max_elems, handle->res);
    fill_gmsh_summary(handle->res, *summary);
    const bool ok = handle->ok;
    if (out_res != nullptr) *out_res = handle.release();
    return ok ? PHX_MC_OK : PHX_MC_INVALID_INPUT;
  });
}

int32_t phx_mc_gmsh_parse_entities_msh4(const char* data, int64_t length, int32_t binary,
                                        int32_t big_endian, phx_mc_gmsh_result** out_res,
                                        phx_mc_gmsh_summary* summary) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_res != nullptr) *out_res = nullptr;
    if (summary == nullptr || length < 0 || (length > 0 && data == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    auto handle = std::make_unique<phx_mc_gmsh_result>();
    handle->ok = phx::mc::mesh_io::gmsh_parse_entities_msh4(data, length, binary != 0,
                                                            big_endian != 0, handle->res);
    fill_gmsh_summary(handle->res, *summary);
    const bool ok = handle->ok;
    if (out_res != nullptr) *out_res = handle.release();
    return ok ? PHX_MC_OK : PHX_MC_INVALID_INPUT;
  });
}

int32_t phx_mc_gmsh_export_nodes(const phx_mc_gmsh_result* res, int64_t node_capacity,
                                 int64_t* out_tags, double* out_coords, int64_t pblock_capacity,
                                 phx_mc_gmsh_param_block_row* out_pblocks, int64_t pnode_capacity,
                                 int64_t* out_ptags, int64_t pval_capacity, double* out_pvals) {
  return phx::mc::guarded([&]() -> int32_t {
    if (res == nullptr || !res->ok || node_capacity < 0 || pblock_capacity < 0 ||
        pnode_capacity < 0 || pval_capacity < 0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const auto& r = res->res;
    if (node_capacity < static_cast<int64_t>(r.node_tags.size()) ||
        pblock_capacity < static_cast<int64_t>(r.param_blocks.size()) ||
        pnode_capacity < static_cast<int64_t>(r.param_tags.size()) ||
        pval_capacity < static_cast<int64_t>(r.param_values.size())) {
      return PHX_MC_CAPACITY_EXCEEDED;
    }
    if (!phx::mc::output_bank_valid(r.node_tags, out_tags) ||
        !phx::mc::output_bank_valid(r.node_coords, out_coords) ||
        !phx::mc::output_bank_valid(r.param_blocks, out_pblocks) ||
        !phx::mc::output_bank_valid(r.param_tags, out_ptags) ||
        !phx::mc::output_bank_valid(r.param_values, out_pvals)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    phx::mc::copy_output_bank(r.node_tags, out_tags);
    phx::mc::copy_output_bank(r.node_coords, out_coords);
    phx::mc::copy_output_bank(r.param_blocks, out_pblocks);
    phx::mc::copy_output_bank(r.param_tags, out_ptags);
    phx::mc::copy_output_bank(r.param_values, out_pvals);
    return PHX_MC_OK;
  });
}

int32_t phx_mc_gmsh_export_elements(const phx_mc_gmsh_result* res, int64_t block_capacity,
                                    phx_mc_gmsh_elem_block_row* out_blocks, int64_t elem_capacity,
                                    int64_t* out_elem_tags, int64_t node_capacity,
                                    int64_t* out_elem_nodes) {
  return phx::mc::guarded([&]() -> int32_t {
    if (res == nullptr || !res->ok || block_capacity < 0 || elem_capacity < 0 ||
        node_capacity < 0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const auto& r = res->res;
    if (block_capacity < static_cast<int64_t>(r.elem_blocks.size()) ||
        elem_capacity < static_cast<int64_t>(r.elem_tags.size()) ||
        node_capacity < static_cast<int64_t>(r.elem_nodes.size())) {
      return PHX_MC_CAPACITY_EXCEEDED;
    }
    if (!phx::mc::output_bank_valid(r.elem_blocks, out_blocks) ||
        !phx::mc::output_bank_valid(r.elem_tags, out_elem_tags) ||
        !phx::mc::output_bank_valid(r.elem_nodes, out_elem_nodes)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    phx::mc::copy_output_bank(r.elem_blocks, out_blocks);
    phx::mc::copy_output_bank(r.elem_tags, out_elem_tags);
    phx::mc::copy_output_bank(r.elem_nodes, out_elem_nodes);
    return PHX_MC_OK;
  });
}

int32_t phx_mc_gmsh_export_entities(const phx_mc_gmsh_result* res, int64_t entity_capacity,
                                    phx_mc_gmsh_entity_row* out_entities, int64_t phys_capacity,
                                    int32_t* out_phys_tags, int64_t bnd_capacity,
                                    int32_t* out_bnd_tags) {
  return phx::mc::guarded([&]() -> int32_t {
    if (res == nullptr || !res->ok || entity_capacity < 0 || phys_capacity < 0 ||
        bnd_capacity < 0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const auto& r = res->res;
    if (entity_capacity < static_cast<int64_t>(r.entities.size()) ||
        phys_capacity < static_cast<int64_t>(r.phys_tags.size()) ||
        bnd_capacity < static_cast<int64_t>(r.bnd_tags.size())) {
      return PHX_MC_CAPACITY_EXCEEDED;
    }
    if (!phx::mc::output_bank_valid(r.entities, out_entities) ||
        !phx::mc::output_bank_valid(r.phys_tags, out_phys_tags) ||
        !phx::mc::output_bank_valid(r.bnd_tags, out_bnd_tags)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    phx::mc::copy_output_bank(r.entities, out_entities);
    phx::mc::copy_output_bank(r.phys_tags, out_phys_tags);
    phx::mc::copy_output_bank(r.bnd_tags, out_bnd_tags);
    return PHX_MC_OK;
  });
}

int32_t phx_mc_gmsh_error_message(const phx_mc_gmsh_result* res, int64_t capacity,
                                  char* out_message) {
  return phx::mc::guarded([&]() -> int32_t {
    if (res == nullptr || capacity < 0) return PHX_MC_INVALID_ARGUMENT;
    const auto len = static_cast<int64_t>(res->res.error_message.size());
    if (capacity < len) return PHX_MC_CAPACITY_EXCEEDED;
    if (len > 0 && out_message == nullptr) return PHX_MC_INVALID_ARGUMENT;
    if (len > 0)
      std::memcpy(out_message, res->res.error_message.data(), static_cast<std::size_t>(len));
    return PHX_MC_OK;
  });
}

void phx_mc_gmsh_free(phx_mc_gmsh_result* res) { delete res; }

// --------------------------------------------------------- Surface Formats

int32_t phx_mc_stl_decode_ascii(const char* data, int64_t length,
                                phx_mc_surface_io_result** out_res,
                                phx_mc_surface_io_summary* summary) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_res != nullptr) *out_res = nullptr;
    if (summary == nullptr || length < 0 || (length > 0 && data == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    auto handle = std::make_unique<phx_mc_surface_io_result>();
    handle->ok = phx::mc::mesh_io::stl_decode_ascii(data, length, handle->res);
    fill_surface_summary(handle->res, *summary);
    const bool ok = handle->ok;
    if (out_res != nullptr) *out_res = handle.release();
    return ok ? PHX_MC_OK : PHX_MC_INVALID_INPUT;
  });
}

int32_t phx_mc_stl_deduplicate_f32(int64_t tri_count, const float* raw_vertices_f32,
                                   phx_mc_surface_io_result** out_res,
                                   phx_mc_surface_io_summary* summary) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_res != nullptr) *out_res = nullptr;
    if (summary == nullptr || tri_count < 0 || (tri_count > 0 && raw_vertices_f32 == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    auto handle = std::make_unique<phx_mc_surface_io_result>();
    handle->ok = phx::mc::mesh_io::stl_deduplicate_f32(tri_count, raw_vertices_f32, handle->res);
    fill_surface_summary(handle->res, *summary);
    const bool ok = handle->ok;
    if (out_res != nullptr) *out_res = handle.release();
    return ok ? PHX_MC_OK : PHX_MC_INVALID_INPUT;
  });
}

int32_t phx_mc_stl_encode_ascii(int64_t point_count, const double* points, int64_t tri_count,
                                const int64_t* triangles, phx_mc_io_bytes** out_bytes) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_bytes != nullptr) *out_bytes = nullptr;
    if (out_bytes == nullptr) return PHX_MC_INVALID_ARGUMENT;
    auto handle = std::make_unique<phx_mc_io_bytes>();
    const int32_t rc =
        phx::mc::mesh_io::stl_encode_ascii(point_count, points, tri_count, triangles, handle->data);
    if (rc != PHX_MC_OK) return rc;
    *out_bytes = handle.release();
    return PHX_MC_OK;
  });
}

int32_t phx_mc_obj_decode(const char* data, int64_t length, phx_mc_surface_io_result** out_res,
                          phx_mc_surface_io_summary* summary) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_res != nullptr) *out_res = nullptr;
    if (summary == nullptr || length < 0 || (length > 0 && data == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    auto handle = std::make_unique<phx_mc_surface_io_result>();
    handle->ok = phx::mc::mesh_io::obj_decode(data, length, handle->res);
    fill_surface_summary(handle->res, *summary);
    const bool ok = handle->ok;
    if (out_res != nullptr) *out_res = handle.release();
    return ok ? PHX_MC_OK : PHX_MC_INVALID_INPUT;
  });
}

int32_t phx_mc_obj_encode(int64_t point_count, const double* points, int64_t cell_count,
                          const int32_t* cell_prefixes, const int64_t* cell_offsets,
                          const int64_t* cell_vertices, int64_t group_line_count,
                          const int64_t* group_line_cell_idx, const int64_t* group_line_offsets,
                          const char* group_line_bytes, phx_mc_io_bytes** out_bytes) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_bytes != nullptr) *out_bytes = nullptr;
    if (out_bytes == nullptr) return PHX_MC_INVALID_ARGUMENT;
    auto handle = std::make_unique<phx_mc_io_bytes>();
    const int32_t rc = phx::mc::mesh_io::obj_encode(
        point_count, points, cell_count, cell_prefixes, cell_offsets, cell_vertices,
        group_line_count, group_line_cell_idx, group_line_offsets, group_line_bytes, handle->data);
    if (rc != PHX_MC_OK) return rc;
    *out_bytes = handle.release();
    return PHX_MC_OK;
  });
}

int32_t phx_mc_off_decode(const char* data, int64_t length, phx_mc_surface_io_result** out_res,
                          phx_mc_surface_io_summary* summary) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_res != nullptr) *out_res = nullptr;
    if (summary == nullptr || length < 0 || (length > 0 && data == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    auto handle = std::make_unique<phx_mc_surface_io_result>();
    handle->ok = phx::mc::mesh_io::off_decode(data, length, handle->res);
    fill_surface_summary(handle->res, *summary);
    const bool ok = handle->ok;
    if (out_res != nullptr) *out_res = handle.release();
    return ok ? PHX_MC_OK : PHX_MC_INVALID_INPUT;
  });
}

int32_t phx_mc_off_encode(int64_t point_count, const double* points, int64_t face_count,
                          const int64_t* face_offsets, const int64_t* face_vertices,
                          phx_mc_io_bytes** out_bytes) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_bytes != nullptr) *out_bytes = nullptr;
    if (out_bytes == nullptr) return PHX_MC_INVALID_ARGUMENT;
    auto handle = std::make_unique<phx_mc_io_bytes>();
    const int32_t rc = phx::mc::mesh_io::off_encode(point_count, points, face_count, face_offsets,
                                                    face_vertices, handle->data);
    if (rc != PHX_MC_OK) return rc;
    *out_bytes = handle.release();
    return PHX_MC_OK;
  });
}

int32_t phx_mc_ply_decode_faces(const char* data, int64_t length, int64_t start_offset,
                                int32_t binary, int32_t big_endian, int64_t face_count,
                                int32_t prop_count, const int32_t* prop_kinds,
                                const int32_t* prop_type1, const int32_t* prop_type2,
                                int32_t target_list_prop, phx_mc_surface_io_result** out_res,
                                phx_mc_surface_io_summary* summary, int64_t* out_next_offset) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_res != nullptr) *out_res = nullptr;
    if (out_next_offset != nullptr) *out_next_offset = start_offset;
    if (summary == nullptr || out_next_offset == nullptr || length < 0 ||
        (length > 0 && data == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    auto handle = std::make_unique<phx_mc_surface_io_result>();
    int64_t next_off = start_offset;
    handle->ok = phx::mc::mesh_io::ply_decode_faces(
        data, length, start_offset, binary != 0, big_endian != 0, face_count, prop_count,
        prop_kinds, prop_type1, prop_type2, target_list_prop, handle->res, next_off);
    *out_next_offset = next_off;
    fill_surface_summary(handle->res, *summary);
    const bool ok = handle->ok;
    if (out_res != nullptr) *out_res = handle.release();
    return ok ? PHX_MC_OK : PHX_MC_INVALID_INPUT;
  });
}

int32_t phx_mc_ply_decode_ascii_vertices(const char* data, int64_t length, int64_t start_offset,
                                         int64_t vertex_count, int32_t col_count,
                                         double* out_columns_rowmajor, int64_t* out_next_offset) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_next_offset == nullptr || length < 0 || (length > 0 && data == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    int64_t next_off = start_offset;
    const int32_t rc = phx::mc::mesh_io::ply_decode_ascii_vertices(
        data, length, start_offset, vertex_count, col_count, out_columns_rowmajor, next_off);
    *out_next_offset = next_off;
    return rc;
  });
}

int32_t phx_mc_surface_io_export(const phx_mc_surface_io_result* res, int64_t point_capacity,
                                 double* out_points_f64, float* out_points_f32,
                                 int64_t block_capacity, phx_mc_surf_block_row* out_blocks,
                                 int64_t index_capacity, int64_t* out_cell_indices,
                                 int64_t group_capacity, phx_mc_surf_group_row* out_groups,
                                 int64_t group_entry_capacity, int64_t* out_group_entries,
                                 int64_t group_name_capacity, char* out_group_names,
                                 int64_t solid_name_capacity, char* out_solid_name,
                                 int64_t scalar_capacity, double* out_scalars) {
  return phx::mc::guarded([&]() -> int32_t {
    if (res == nullptr || !res->ok || point_capacity < 0 || block_capacity < 0 ||
        index_capacity < 0 || group_capacity < 0 || group_entry_capacity < 0 ||
        group_name_capacity < 0 || solid_name_capacity < 0 || scalar_capacity < 0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const auto& r = res->res;
    const int64_t n_pts = (r.point_is_f32 != 0) ? static_cast<int64_t>(r.points_f32.size() / 3U)
                                                : static_cast<int64_t>(r.points_f64.size() / 3U);
    if (point_capacity < n_pts || block_capacity < static_cast<int64_t>(r.blocks.size()) ||
        index_capacity < static_cast<int64_t>(r.cell_indices.size()) ||
        group_capacity < static_cast<int64_t>(r.groups.size()) ||
        group_entry_capacity < static_cast<int64_t>(r.group_entries.size() / 2U) ||
        group_name_capacity < static_cast<int64_t>(r.group_name_arena.size()) ||
        solid_name_capacity < static_cast<int64_t>(r.solid_name.size()) ||
        scalar_capacity < static_cast<int64_t>(r.scalars.size())) {
      return PHX_MC_CAPACITY_EXCEEDED;
    }
    if (r.point_is_f32 != 0) {
      if (!phx::mc::output_bank_valid(r.points_f32, out_points_f32)) return PHX_MC_INVALID_ARGUMENT;
    } else {
      if (!phx::mc::output_bank_valid(r.points_f64, out_points_f64)) return PHX_MC_INVALID_ARGUMENT;
    }
    if (!phx::mc::output_bank_valid(r.blocks, out_blocks) ||
        !phx::mc::output_bank_valid(r.cell_indices, out_cell_indices) ||
        !phx::mc::output_bank_valid(r.groups, out_groups) ||
        !phx::mc::output_bank_valid(r.group_entries, out_group_entries) ||
        (!r.group_name_arena.empty() && out_group_names == nullptr) ||
        (!r.solid_name.empty() && out_solid_name == nullptr) ||
        !phx::mc::output_bank_valid(r.scalars, out_scalars)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (r.point_is_f32 != 0) {
      phx::mc::copy_output_bank(r.points_f32, out_points_f32);
    } else {
      phx::mc::copy_output_bank(r.points_f64, out_points_f64);
    }
    phx::mc::copy_output_bank(r.blocks, out_blocks);
    phx::mc::copy_output_bank(r.cell_indices, out_cell_indices);
    phx::mc::copy_output_bank(r.groups, out_groups);
    phx::mc::copy_output_bank(r.group_entries, out_group_entries);
    if (!r.group_name_arena.empty()) {
      std::copy_n(r.group_name_arena.data(), r.group_name_arena.size(), out_group_names);
    }
    if (!r.solid_name.empty()) {
      std::copy_n(r.solid_name.data(), r.solid_name.size(), out_solid_name);
    }
    phx::mc::copy_output_bank(r.scalars, out_scalars);
    return PHX_MC_OK;
  });
}

int32_t phx_mc_surface_io_error_message(const phx_mc_surface_io_result* res, int64_t capacity,
                                        char* out_message) {
  return phx::mc::guarded([&]() -> int32_t {
    if (res == nullptr || capacity < 0) return PHX_MC_INVALID_ARGUMENT;
    const auto len = static_cast<int64_t>(res->res.error_message.size());
    if (capacity < len) return PHX_MC_CAPACITY_EXCEEDED;
    if (len > 0 && out_message == nullptr) return PHX_MC_INVALID_ARGUMENT;
    if (len > 0)
      std::memcpy(out_message, res->res.error_message.data(), static_cast<std::size_t>(len));
    return PHX_MC_OK;
  });
}

void phx_mc_surface_io_free(phx_mc_surface_io_result* res) { delete res; }

// --------------------------------------------------------- VTK Legacy & Polyhedron Streams

int32_t phx_mc_vtk_split_legacy_cells(int64_t n_entries, int64_t total_size,
                                      const int64_t* raw_cells, int64_t conn_capacity,
                                      int64_t* out_conn, int64_t* out_offsets,
                                      int64_t* out_conn_count) {
  return phx::mc::guarded([&]() -> int32_t {
    return phx::mc::mesh_io::vtk_split_legacy_cells(n_entries, total_size, raw_cells, conn_capacity,
                                                    out_conn, out_offsets, out_conn_count);
  });
}

int32_t phx_mc_vtk_parse_ascii_array(const char* data, int64_t length, int64_t start_offset,
                                     int64_t count, int32_t dtype_code, void* out_buffer,
                                     int64_t* out_next_offset) {
  return phx::mc::guarded([&]() -> int32_t {
    return phx::mc::mesh_io::vtk_parse_ascii_array(data, length, start_offset, count, dtype_code,
                                                   out_buffer, out_next_offset);
  });
}

int32_t phx_mc_vtk_format_ascii_array(int64_t count, int32_t dtype_code, const void* in_buffer,
                                      phx_mc_io_bytes** out_bytes) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_bytes != nullptr) *out_bytes = nullptr;
    if (out_bytes == nullptr) return PHX_MC_INVALID_ARGUMENT;
    auto handle = std::make_unique<phx_mc_io_bytes>();
    const int32_t rc =
        phx::mc::mesh_io::vtk_format_ascii_array(count, dtype_code, in_buffer, handle->data);
    if (rc != PHX_MC_OK) return rc;
    *out_bytes = handle.release();
    return PHX_MC_OK;
  });
}

int32_t phx_mc_vtk_decode_polyhedron_streams(int64_t cell_count, const int64_t* stream_offsets,
                                             const int64_t* stream_data, int64_t point_offset,
                                             int64_t point_remap_count, const int64_t* point_remap,
                                             int32_t strict_min_faces,
                                             phx_mc_vtk_poly_result** out_res,
                                             phx_mc_vtk_poly_summary* summary) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_res != nullptr) *out_res = nullptr;
    if (summary == nullptr) return PHX_MC_INVALID_ARGUMENT;
    std::memset(summary, 0, sizeof(*summary));
    auto handle = std::make_unique<phx_mc_vtk_poly_result>();
    handle->ok = phx::mc::mesh_io::vtk_decode_polyhedron_streams(
        cell_count, stream_offsets, stream_data, point_offset, point_remap_count, point_remap,
        strict_min_faces != 0, handle->res);
    summary->error_kind = handle->res.error_kind;
    summary->cell_count = cell_count;
    summary->total_faces = handle->res.face_vertex_offsets.empty()
                               ? 0
                               : static_cast<int64_t>(handle->res.face_vertex_offsets.size()) - 1;
    summary->total_face_vertices = static_cast<int64_t>(handle->res.face_vertices.size());
    summary->total_unique_vertices = static_cast<int64_t>(handle->res.unique_vertices.size());
    summary->error_message_length = static_cast<int64_t>(handle->res.error_message.size());
    const bool ok = handle->ok;
    if (out_res != nullptr) *out_res = handle.release();
    return ok ? PHX_MC_OK : PHX_MC_INVALID_INPUT;
  });
}

int32_t phx_mc_vtk_poly_export(const phx_mc_vtk_poly_result* res, int64_t cell_capacity,
                               int64_t* out_cell_face_offsets, int64_t* out_cell_unique_offsets,
                               int64_t face_capacity, int64_t* out_face_vertex_offsets,
                               int64_t face_vert_capacity, int32_t* out_face_vertices,
                               int64_t unique_vert_capacity, int64_t* out_unique_vertices) {
  return phx::mc::guarded([&]() -> int32_t {
    if (res == nullptr || !res->ok || cell_capacity < 0 || face_capacity < 0 ||
        face_vert_capacity < 0 || unique_vert_capacity < 0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const auto& r = res->res;
    const int64_t n_cells =
        r.cell_face_offsets.empty() ? 0 : static_cast<int64_t>(r.cell_face_offsets.size()) - 1;
    const int64_t n_faces =
        r.face_vertex_offsets.empty() ? 0 : static_cast<int64_t>(r.face_vertex_offsets.size()) - 1;
    if (cell_capacity < n_cells || face_capacity < n_faces ||
        face_vert_capacity < static_cast<int64_t>(r.face_vertices.size()) ||
        unique_vert_capacity < static_cast<int64_t>(r.unique_vertices.size())) {
      return PHX_MC_CAPACITY_EXCEEDED;
    }
    if (!phx::mc::output_bank_valid(r.cell_face_offsets, out_cell_face_offsets) ||
        !phx::mc::output_bank_valid(r.cell_unique_offsets, out_cell_unique_offsets) ||
        !phx::mc::output_bank_valid(r.face_vertex_offsets, out_face_vertex_offsets) ||
        !phx::mc::output_bank_valid(r.face_vertices, out_face_vertices) ||
        !phx::mc::output_bank_valid(r.unique_vertices, out_unique_vertices)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    phx::mc::copy_output_bank(r.cell_face_offsets, out_cell_face_offsets);
    phx::mc::copy_output_bank(r.cell_unique_offsets, out_cell_unique_offsets);
    phx::mc::copy_output_bank(r.face_vertex_offsets, out_face_vertex_offsets);
    phx::mc::copy_output_bank(r.face_vertices, out_face_vertices);
    phx::mc::copy_output_bank(r.unique_vertices, out_unique_vertices);
    return PHX_MC_OK;
  });
}

int32_t phx_mc_vtk_poly_error_message(const phx_mc_vtk_poly_result* res, int64_t capacity,
                                      char* out_message) {
  return phx::mc::guarded([&]() -> int32_t {
    if (res == nullptr || capacity < 0) return PHX_MC_INVALID_ARGUMENT;
    const auto len = static_cast<int64_t>(res->res.error_message.size());
    if (capacity < len) return PHX_MC_CAPACITY_EXCEEDED;
    if (len > 0 && out_message == nullptr) return PHX_MC_INVALID_ARGUMENT;
    if (len > 0)
      std::memcpy(out_message, res->res.error_message.data(), static_cast<std::size_t>(len));
    return PHX_MC_OK;
  });
}

void phx_mc_vtk_poly_free(phx_mc_vtk_poly_result* res) { delete res; }

int32_t phx_mc_vtk_encode_polyhedron_streams(int64_t cell_count, const int64_t* cell_face_offsets,
                                             const int64_t* face_vertex_offsets,
                                             const int64_t* face_vertices, int64_t stream_capacity,
                                             int64_t* out_stream_offsets, int64_t* out_stream_data,
                                             int64_t* out_total_stream_len) {
  return phx::mc::guarded([&]() -> int32_t {
    return phx::mc::mesh_io::vtk_encode_polyhedron_streams(
        cell_count, cell_face_offsets, face_vertex_offsets, face_vertices, stream_capacity,
        out_stream_offsets, out_stream_data, out_total_stream_len);
  });
}

// --------------------------------------------------------- NanoVDB

int32_t phx_mc_nanovdb_encode(const char* name, int64_t name_length, uint32_t grid_type,
                              uint32_t grid_class, int32_t checksum_mode,
                              const double voxel_size[3], const double origin[3],
                              const double background[3], int64_t voxel_count,
                              const int32_t* coords_i32, const void* values_raw, int64_t max_bytes,
                              phx_mc_io_bytes** out_bytes, int64_t err_capacity, char* out_err) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_bytes != nullptr) *out_bytes = nullptr;
    if (out_err != nullptr && err_capacity > 0) out_err[0] = '\0';
    if (out_bytes == nullptr) return PHX_MC_INVALID_ARGUMENT;
    auto handle = std::make_unique<phx_mc_io_bytes>();
    std::string err;
    const int32_t rc = phx::mc::mesh_io::nanovdb_encode(
        name, name_length, grid_type, grid_class, checksum_mode, voxel_size, origin, background,
        voxel_count, coords_i32, values_raw, max_bytes, handle->data, err);
    if (rc != PHX_MC_OK) {
      copy_err_string(err, err_capacity, out_err);
      return rc;
    }
    *out_bytes = handle.release();
    return PHX_MC_OK;
  });
}

int32_t phx_mc_nanovdb_decode_header(const char* data, int64_t length,
                                     phx_mc_nanovdb_header_info* out_info, int64_t name_capacity,
                                     char* out_name, int64_t err_capacity, char* out_err) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_err != nullptr && err_capacity > 0) out_err[0] = '\0';
    if (out_info == nullptr || name_capacity < 0) return PHX_MC_INVALID_ARGUMENT;
    std::string name;
    std::string err;
    const int32_t rc = phx::mc::mesh_io::nanovdb_decode_header(data, length, *out_info, name, err);
    if (rc != PHX_MC_OK) {
      copy_err_string(err, err_capacity, out_err);
      return rc;
    }
    if (name_capacity < static_cast<int64_t>(name.size())) return PHX_MC_CAPACITY_EXCEEDED;
    if (!name.empty()) {
      if (out_name == nullptr) return PHX_MC_INVALID_ARGUMENT;
      std::copy_n(name.data(), name.size(), out_name);
    }
    return PHX_MC_OK;
  });
}

int32_t phx_mc_nanovdb_sample_voxels(const char* data, int64_t length, int64_t query_count,
                                     const int32_t* ijk_i32, uint8_t* out_active,
                                     double* out_values_3, int64_t err_capacity, char* out_err) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_err != nullptr && err_capacity > 0) out_err[0] = '\0';
    std::string err;
    const int32_t rc = phx::mc::mesh_io::nanovdb_sample_voxels(data, length, query_count, ijk_i32,
                                                               out_active, out_values_3, err);
    if (rc != PHX_MC_OK) copy_err_string(err, err_capacity, out_err);
    return rc;
  });
}

// --------------------------------------------------------- Urban GIS

int32_t phx_mc_urban_prune_polygon_corners(int64_t point_count, const double* poly_xy,
                                           double duplicate_tol_m, double collinear_tol_deg,
                                           int64_t out_capacity, double* out_xy,
                                           int64_t* out_count) {
  return phx::mc::guarded([&]() -> int32_t {
    return phx::mc::mesh_io::urban_prune_polygon_corners(
        point_count, poly_xy, duplicate_tol_m, collinear_tol_deg, out_capacity, out_xy, out_count);
  });
}

int32_t phx_mc_urban_ear_clip_2d(int64_t point_count, const double* poly_xy, int64_t tri_capacity,
                                 int32_t* out_tris, int64_t* out_tri_count) {
  return phx::mc::guarded([&]() -> int32_t {
    return phx::mc::mesh_io::urban_ear_clip_2d(point_count, poly_xy, tri_capacity, out_tris,
                                               out_tri_count);
  });
}

int32_t phx_mc_urban_triangulate_lod2(int64_t ring_count, const int64_t* ring_offsets,
                                      const double* ring_xyz, double weld_tol,
                                      phx_mc_urban_lod2_result** out_res,
                                      phx_mc_urban_lod2_summary* summary) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_res != nullptr) *out_res = nullptr;
    if (summary == nullptr) return PHX_MC_INVALID_ARGUMENT;
    std::memset(summary, 0, sizeof(*summary));
    auto handle = std::make_unique<phx_mc_urban_lod2_result>();
    handle->ok = phx::mc::mesh_io::urban_triangulate_lod2(ring_count, ring_offsets, ring_xyz,
                                                          weld_tol, handle->res);
    summary->error_kind = handle->res.error_kind;
    summary->vertex_count = static_cast<int64_t>(handle->res.vertices.size() / 3U);
    summary->triangle_count = static_cast<int64_t>(handle->res.triangles.size() / 3U);
    summary->error_message_length = static_cast<int64_t>(handle->res.error_message.size());
    const bool ok = handle->ok;
    if (out_res != nullptr) *out_res = handle.release();
    return ok ? PHX_MC_OK : PHX_MC_INVALID_INPUT;
  });
}

int32_t phx_mc_urban_lod2_export(const phx_mc_urban_lod2_result* res, int64_t vertex_capacity,
                                 double* out_vertices, int64_t tri_capacity, int32_t* out_tris,
                                 int32_t* out_tri_surface_ids) {
  return phx::mc::guarded([&]() -> int32_t {
    if (res == nullptr || !res->ok || vertex_capacity < 0 || tri_capacity < 0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const auto& r = res->res;
    const auto n_v = static_cast<int64_t>(r.vertices.size() / 3U);
    const auto n_t = static_cast<int64_t>(r.triangles.size() / 3U);
    if (vertex_capacity < n_v || tri_capacity < n_t) return PHX_MC_CAPACITY_EXCEEDED;
    if (!phx::mc::output_bank_valid(r.vertices, out_vertices) ||
        !phx::mc::output_bank_valid(r.triangles, out_tris) ||
        !phx::mc::output_bank_valid(r.tri_surface_ids, out_tri_surface_ids)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    phx::mc::copy_output_bank(r.vertices, out_vertices);
    phx::mc::copy_output_bank(r.triangles, out_tris);
    phx::mc::copy_output_bank(r.tri_surface_ids, out_tri_surface_ids);
    return PHX_MC_OK;
  });
}

int32_t phx_mc_urban_lod2_error_message(const phx_mc_urban_lod2_result* res, int64_t capacity,
                                        char* out_message) {
  return phx::mc::guarded([&]() -> int32_t {
    if (res == nullptr || capacity < 0) return PHX_MC_INVALID_ARGUMENT;
    const auto len = static_cast<int64_t>(res->res.error_message.size());
    if (capacity < len) return PHX_MC_CAPACITY_EXCEEDED;
    if (len > 0 && out_message == nullptr) return PHX_MC_INVALID_ARGUMENT;
    if (len > 0)
      std::memcpy(out_message, res->res.error_message.data(), static_cast<std::size_t>(len));
    return PHX_MC_OK;
  });
}

void phx_mc_urban_lod2_free(phx_mc_urban_lod2_result* res) { delete res; }

}  // extern "C"
