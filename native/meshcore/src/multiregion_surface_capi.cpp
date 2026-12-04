// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Guarded plain C ABI entry points for multi-region surface remeshing,
// validation, label extraction, and topology transitions.
#include <cstdint>

#include "capi_guard.hpp"
#include "floating_point_mode.hpp"
#include "multiregion_surface.hpp"
#include "phx_multiregion.h"

extern "C" {

PHX_MC_API int32_t phx_mc_multiregion_freudenthal_extract(
    int64_t nx, int64_t ny, int64_t nz, const int64_t* labels, const double* affine_3x4,
    const int64_t* lattice_offset, int64_t max_vertices, int64_t max_faces, int64_t max_key_data,
    int64_t* out_ambiguous_cells, int64_t* out_multi_label_tets, int64_t* out_vertex_count,
    int64_t* out_face_count, int64_t* out_key_data_len, double* out_positions, int64_t* out_faces,
    int64_t* out_face_labels, int64_t* out_source_key_offsets, int64_t* out_source_key_data) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_mode;
    if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;
    return phx::mc::multiregion::freudenthal_extract(
        nx, ny, nz, labels, affine_3x4, lattice_offset, max_vertices, max_faces, max_key_data,
        out_ambiguous_cells, out_multi_label_tets, out_vertex_count, out_face_count,
        out_key_data_len, out_positions, out_faces, out_face_labels, out_source_key_offsets,
        out_source_key_data);
  });
}

PHX_MC_API int32_t phx_mc_multiregion_region_cycles(
    int64_t face_count, int64_t edge_count, int64_t region_count, const int64_t* labels,
    const int64_t* face_edges, const int64_t* face_edge_signs, const uint8_t* region_finite,
    int64_t* out_inconsistent_edges, int64_t* out_open_edges) {
  return phx::mc::guarded([&]() -> int32_t {
    return phx::mc::multiregion::region_cycles(face_count, edge_count, region_count, labels,
                                               face_edges, face_edge_signs, region_finite,
                                               out_inconsistent_edges, out_open_edges);
  });
}

PHX_MC_API int32_t phx_mc_multiregion_edge_wedges(
    int64_t vertex_count, int64_t face_count, int64_t edge_count, int64_t edge_width,
    int64_t region_count, const double* points, const int64_t* faces, const int64_t* labels,
    const int64_t* edges, const int64_t* edge_faces, const int64_t* edge_signs,
    const uint8_t* region_finite, int64_t max_links, int64_t* out_inconsistent_edges,
    int64_t* out_uncertain_edges, uint8_t* out_border, int64_t* out_link_count,
    int64_t* out_links) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_mode;
    if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;
    return phx::mc::multiregion::edge_wedges(
        vertex_count, face_count, edge_count, edge_width, region_count, points, faces, labels,
        edges, edge_faces, edge_signs, region_finite, max_links, out_inconsistent_edges,
        out_uncertain_edges, out_border, out_link_count, out_links);
  });
}

PHX_MC_API int32_t phx_mc_multiregion_vertex_stars(int64_t vertex_count, int64_t face_count,
                                                   int64_t edge_count, int64_t edge_width,
                                                   int64_t region_count, const int64_t* faces,
                                                   const int64_t* labels, const int64_t* edges,
                                                   const int64_t* edge_faces, const uint8_t* border,
                                                   uint8_t* out_singular, uint8_t* out_incomplete) {
  return phx::mc::guarded([&]() -> int32_t {
    return phx::mc::multiregion::vertex_stars(vertex_count, face_count, edge_count, edge_width,
                                              region_count, faces, labels, edges, edge_faces,
                                              border, out_singular, out_incomplete);
  });
}

PHX_MC_API int32_t phx_mc_multiregion_degenerate_faces(int64_t vertex_count, int64_t face_count,
                                                       const double* points, const int64_t* faces,
                                                       uint8_t* out_degenerate,
                                                       uint8_t* out_certain) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_mode;
    if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;
    return phx::mc::multiregion::degenerate_faces(vertex_count, face_count, points, faces,
                                                  out_degenerate, out_certain);
  });
}

PHX_MC_API int32_t phx_mc_multiregion_shell_nesting(
    int64_t vertex_count, int64_t face_count, int64_t edge_count, int64_t region_count,
    const double* points, const int64_t* faces, const int64_t* labels, const uint8_t* region_finite,
    const int64_t* face_side_components, int32_t* out_consistent) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_mode;
    if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;
    return phx::mc::multiregion::shell_nesting(vertex_count, face_count, edge_count, region_count,
                                               points, faces, labels, region_finite,
                                               face_side_components, out_consistent);
  });
}

PHX_MC_API int32_t phx_mc_multiregion_triangle_distances(int64_t pair_count,
                                                         const double* first_tris,
                                                         const double* second_tris,
                                                         double* out_distance,
                                                         double* out_roundoff) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_mode;
    if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;
    return phx::mc::multiregion::triangle_distances(pair_count, first_tris, second_tris,
                                                    out_distance, out_roundoff);
  });
}

PHX_MC_API int32_t phx_mc_multiregion_certify_diameter(int64_t point_count, const double* points,
                                                       double limit, int32_t* out_below,
                                                       int64_t* out_examined) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_mode;
    if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;
    return phx::mc::multiregion::certify_diameter(point_count, points, limit, out_below,
                                                  out_examined);
  });
}

PHX_MC_API int32_t phx_mc_multiregion_find_neck_loops(int64_t vertex_count, int64_t face_count,
                                                      const double* points, const int64_t* faces,
                                                      double max_perimeter, int64_t max_loops,
                                                      int64_t* out_loop_count, int64_t* out_loops,
                                                      double* out_perimeters) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_mode;
    if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;
    return phx::mc::multiregion::find_neck_loops(vertex_count, face_count, points, faces,
                                                 max_perimeter, max_loops, out_loop_count,
                                                 out_loops, out_perimeters);
  });
}

PHX_MC_API int32_t phx_mc_multiregion_local_intersections(
    int64_t vertex_count, int64_t face_count, const double* points, const int64_t* faces,
    int64_t changed_count, const int64_t* changed, int64_t others_count, const int64_t* others,
    int32_t* out_hit_or_uncertain) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_mode;
    if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;
    return phx::mc::multiregion::local_intersections(vertex_count, face_count, points, faces,
                                                     changed_count, changed, others_count, others,
                                                     out_hit_or_uncertain);
  });
}

PHX_MC_API int32_t phx_mc_multiregion_face_aabb_query(
    int64_t vertex_count, int64_t face_count, const double* positions, const int64_t* faces,
    const uint8_t* face_alive, const double* box_low, const double* box_high,
    int64_t excluded_count, const int64_t* excluded_sorted, int64_t max_out, int64_t* out_count,
    int64_t* out_faces) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_mode;
    if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;
    return phx::mc::multiregion::face_aabb_query(vertex_count, face_count, positions, faces,
                                                 face_alive, box_low, box_high, excluded_count,
                                                 excluded_sorted, max_out, out_count, out_faces);
  });
}

PHX_MC_API int32_t phx_mc_multiregion_independent_set_2ring(
    int64_t vertex_count, int64_t face_count, const int64_t* faces, const uint8_t* face_alive,
    int64_t proposal_count, const int64_t* prop_offsets, const int64_t* prop_vertices,
    uint8_t* out_selected) {
  return phx::mc::guarded([&]() -> int32_t {
    return phx::mc::multiregion::independent_set_2ring(vertex_count, face_count, faces, face_alive,
                                                       proposal_count, prop_offsets, prop_vertices,
                                                       out_selected);
  });
}

PHX_MC_API int32_t phx_mc_multiregion_restore_volumes(
    int64_t point_count, int64_t new_face_count, int64_t region_count, int64_t active_region_count,
    int64_t core_count, int64_t ring_count, const int64_t* new_faces, const int64_t* new_labels,
    const uint8_t* region_finite, const int64_t* active_regions, const double* reference,
    const double* base_volumes, double tolerance, double volume_scale, const int64_t* core_free,
    const int64_t* ring_free, double* points_inout, double* out_relative_residual,
    int32_t* out_restored) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_mode;
    if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;
    return phx::mc::multiregion::restore_volumes(
        point_count, new_face_count, region_count, active_region_count, core_count, ring_count,
        new_faces, new_labels, region_finite, active_regions, reference, base_volumes, tolerance,
        volume_scale, core_free, ring_free, points_inout, out_relative_residual, out_restored);
  });
}

}  // extern "C"
