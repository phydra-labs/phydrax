// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Guarded plain C ABI entry points for 3D voxel compartment extraction.
#include <cstdint>

#include "capi_guard.hpp"
#include "floating_point_mode.hpp"
#include "phx_multiregion.h"

namespace phx::mc::multiregion {

int32_t voxel_observed_pairs(int64_t nx, int64_t ny, int64_t nz, const int32_t* compartment_code,
                             const uint8_t* valid_mask, int64_t max_pairs, int64_t* out_pair_count,
                             int32_t* out_pairs);

int32_t voxel_compartment_extract(int64_t nx, int64_t ny, int64_t nz,
                                  const int32_t* compartment_code, const uint8_t* valid_mask,
                                  int64_t interface_count, const int32_t* interface_first_code,
                                  const int32_t* interface_second_code,
                                  int32_t reflected_world_frame, int64_t max_vertices,
                                  int64_t max_triangles, int64_t* out_total_vertices,
                                  int64_t* out_total_triangles, int64_t* out_vertex_offsets,
                                  int64_t* out_triangle_offsets, int64_t* out_lower_face_counts,
                                  double* out_index_coords, int64_t* out_triangles);

}  // namespace phx::mc::multiregion

extern "C" {

PHX_MC_API int32_t phx_mc_voxel_observed_pairs(int64_t nx, int64_t ny, int64_t nz,
                                               const int32_t* compartment_code,
                                               const uint8_t* valid_mask, int64_t max_pairs,
                                               int64_t* out_pair_count, int32_t* out_pairs) {
  return phx::mc::guarded([&]() -> int32_t {
    return phx::mc::multiregion::voxel_observed_pairs(nx, ny, nz, compartment_code, valid_mask,
                                                      max_pairs, out_pair_count, out_pairs);
  });
}

PHX_MC_API int32_t phx_mc_voxel_compartment_extract(
    int64_t nx, int64_t ny, int64_t nz, const int32_t* compartment_code, const uint8_t* valid_mask,
    int64_t interface_count, const int32_t* interface_first_code,
    const int32_t* interface_second_code, int32_t reflected_world_frame, int64_t max_vertices,
    int64_t max_triangles, int64_t* out_total_vertices, int64_t* out_total_triangles,
    int64_t* out_vertex_offsets, int64_t* out_triangle_offsets, int64_t* out_lower_face_counts,
    double* out_index_coords, int64_t* out_triangles) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_mode;
    if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;
    return phx::mc::multiregion::voxel_compartment_extract(
        nx, ny, nz, compartment_code, valid_mask, interface_count, interface_first_code,
        interface_second_code, reflected_world_frame, max_vertices, max_triangles,
        out_total_vertices, out_total_triangles, out_vertex_offsets, out_triangle_offsets,
        out_lower_face_counts, out_index_coords, out_triangles);
  });
}

}  // extern "C"
