// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Wave 2A-4: C ABI entry points for cut_clip kernels.
#include <cmath>
#include <cstdint>

#include "capi_guard.hpp"
#include "cut_clip.hpp"
#include "floating_point_mode.hpp"
#include "phx_mesh_wave2.h"
#include "predicates.hpp"

namespace {

bool valid_word_limbs(int32_t w) noexcept {
  return w == 4 || w == 8 || w == 16 || w == 32 || w == 64;
}

bool normal_nonzero(const double* n) noexcept {
  const double len_sq = (n[0] * n[0] + n[1] * n[1]) + n[2] * n[2];
  return std::isfinite(len_sq) && len_sq > 0.0;
}

bool valid_amr_fill_output(const phx_mc_amr_cut_cell_output* output) noexcept {
  if (output->component_capacity < 0 || output->vertex_capacity < 0 || output->face_capacity < 0 ||
      output->face_vertex_capacity < 0 || output->simplex_capacity < 0) {
    return false;
  }
  if (output->vertex_points == nullptr) return true;
  return output->vertex_is_cut != nullptr && output->vertex_grid_keys != nullptr &&
         output->vertex_edge_frac != nullptr && output->vertex_references != nullptr &&
         output->vertex_body_tags != nullptr && output->comp_measures != nullptr &&
         output->comp_centroids != nullptr && output->comp_face_offsets != nullptr &&
         output->comp_simplex_offsets != nullptr && output->face_vertex_offsets != nullptr &&
         output->face_vertices != nullptr && output->face_kinds != nullptr &&
         output->face_axes != nullptr && output->face_sides != nullptr &&
         output->face_body_tags != nullptr && output->simplex_points != nullptr;
}

}  // namespace

extern "C" {

int32_t phx_mc_clip_simplices_batch(int32_t dim, int64_t count, const double* ref_verts,
                                    const double* phys_verts, const double* phi,
                                    double predicate_tolerance, int32_t* out_vol_counts,
                                    int32_t* out_surf_counts, uint8_t* out_fully_inside,
                                    double* out_vol_simplices, double* out_surf_simplices,
                                    double* out_surf_normals, double* out_volumes,
                                    double* out_surface_areas, int32_t* out_item_status) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_scope;
    if (!fp_scope.established()) return PHX_MC_INTERNAL_ERROR;
    if ((dim != 2 && dim != 3) || count < 0 || !std::isfinite(predicate_tolerance) ||
        predicate_tolerance < 0.0 ||
        !phx::mc::addressable(count, static_cast<int64_t>(dim == 2 ? 12 : 36), sizeof(double)) ||
        (count > 0 &&
         (ref_verts == nullptr || phys_verts == nullptr || phi == nullptr ||
          out_vol_counts == nullptr || out_surf_counts == nullptr || out_fully_inside == nullptr ||
          out_vol_simplices == nullptr || out_surf_simplices == nullptr ||
          out_surf_normals == nullptr || out_volumes == nullptr || out_surface_areas == nullptr ||
          out_item_status == nullptr))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const int64_t v_total = count * static_cast<int64_t>(dim + 1) * dim;
    for (int64_t i = 0; i < v_total; ++i) {
      if (!std::isfinite(ref_verts[i]) || !std::isfinite(phys_verts[i])) {
        return PHX_MC_NONFINITE_INPUT;
      }
    }
    for (int64_t i = 0; i < count * static_cast<int64_t>(dim + 1); ++i) {
      if (!std::isfinite(phi[i])) return PHX_MC_NONFINITE_INPUT;
    }
    return phx::mc::cut_clip::clip_simplices_batch(
        dim, count, ref_verts, phys_verts, phi, predicate_tolerance, out_vol_counts,
        out_surf_counts, out_fully_inside, out_vol_simplices, out_surf_simplices, out_surf_normals,
        out_volumes, out_surface_areas, out_item_status);
  });
}

int32_t phx_mc_amr_cut_cell_2d(const int64_t* cell_coord, int64_t divisions, const double* lower,
                               const double* upper, double tolerance, const double* references,
                               const double* physical, const double* phi, const int32_t* body_tags,
                               phx_mc_amr_cut_cell_output* output) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_scope;
    if (!fp_scope.established()) return PHX_MC_INTERNAL_ERROR;
    if (cell_coord == nullptr || lower == nullptr || upper == nullptr || references == nullptr ||
        physical == nullptr || phi == nullptr || body_tags == nullptr || output == nullptr ||
        divisions < 1 || !std::isfinite(tolerance) || tolerance <= 0.0 || divisions > 4096 ||
        !valid_amr_fill_output(output)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int d = 0; d < 2; ++d) {
      if (!std::isfinite(lower[d]) || !std::isfinite(upper[d])) return PHX_MC_NONFINITE_INPUT;
      if (!(lower[d] < upper[d])) return PHX_MC_INVALID_ARGUMENT;
    }
    const int64_t samples = (divisions + 1) * (divisions + 1);
    for (int64_t i = 0; i < 2 * samples; ++i) {
      if (!std::isfinite(references[i]) || !std::isfinite(physical[i])) {
        return PHX_MC_NONFINITE_INPUT;
      }
    }
    for (int64_t i = 0; i < samples; ++i) {
      if (!std::isfinite(phi[i])) return PHX_MC_NONFINITE_INPUT;
    }
    return phx::mc::cut_clip::amr_cut_cell_2d(cell_coord, divisions, lower, upper, tolerance,
                                              references, physical, phi, body_tags, *output);
  });
}

int32_t phx_mc_amr_cut_cell_3d(const int64_t* cell_coord, int64_t divisions, const double* lower,
                               const double* upper, double tolerance, const double* references,
                               const double* physical, const double* phi, const int32_t* body_tags,
                               phx_mc_amr_cut_cell_output* output) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_scope;
    if (!fp_scope.established()) return PHX_MC_INTERNAL_ERROR;
    if (cell_coord == nullptr || lower == nullptr || upper == nullptr || references == nullptr ||
        physical == nullptr || phi == nullptr || body_tags == nullptr || output == nullptr ||
        divisions < 1 || !std::isfinite(tolerance) || tolerance <= 0.0 || divisions > 256 ||
        !valid_amr_fill_output(output)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int d = 0; d < 3; ++d) {
      if (!std::isfinite(lower[d]) || !std::isfinite(upper[d])) return PHX_MC_NONFINITE_INPUT;
      if (!(lower[d] < upper[d])) return PHX_MC_INVALID_ARGUMENT;
    }
    const int64_t samples = (divisions + 1) * (divisions + 1) * (divisions + 1);
    for (int64_t i = 0; i < 3 * samples; ++i) {
      if (!std::isfinite(references[i]) || !std::isfinite(physical[i])) {
        return PHX_MC_NONFINITE_INPUT;
      }
    }
    for (int64_t i = 0; i < samples; ++i) {
      if (!std::isfinite(phi[i])) return PHX_MC_NONFINITE_INPUT;
    }
    return phx::mc::cut_clip::amr_cut_cell_3d(cell_coord, divisions, lower, upper, tolerance,
                                              references, physical, phi, body_tags, *output);
  });
}

int32_t phx_mc_iga_uv_classify_polygon(int64_t poly_vertex_count, const double* poly_vertices,
                                       int64_t point_count, const double* points, double tolerance,
                                       int8_t* out_labels) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_scope;
    if (!fp_scope.established()) return PHX_MC_INTERNAL_ERROR;
    if (poly_vertex_count < 3 || point_count < 0 || poly_vertices == nullptr ||
        !std::isfinite(tolerance) || tolerance < 0.0 ||
        !phx::mc::addressable(poly_vertex_count, 2, sizeof(double)) ||
        !phx::mc::addressable(point_count, 2, sizeof(double)) ||
        (point_count > 0 && (points == nullptr || out_labels == nullptr))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int64_t i = 0; i < 2 * poly_vertex_count; ++i) {
      if (!std::isfinite(poly_vertices[i])) return PHX_MC_NONFINITE_INPUT;
      if (!phx::mc::coordinate_in_domain(poly_vertices[i])) return PHX_MC_RANGE_ERROR;
    }
    for (int64_t i = 0; i < 2 * point_count; ++i) {
      if (!std::isfinite(points[i])) return PHX_MC_NONFINITE_INPUT;
      if (!phx::mc::coordinate_in_domain(points[i])) return PHX_MC_RANGE_ERROR;
    }
    return phx::mc::cut_clip::iga_uv_classify_polygon(poly_vertex_count, poly_vertices, point_count,
                                                      points, tolerance, out_labels);
  });
}

int32_t phx_mc_iga_uv_loops_intersect(int64_t loop_a_count, const double* loop_a,
                                      int64_t loop_b_count, const double* loop_b, double tolerance,
                                      uint8_t* out_intersects) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_scope;
    if (!fp_scope.established()) return PHX_MC_INTERNAL_ERROR;
    if (loop_a_count < 3 || loop_b_count < 0 || loop_a == nullptr || out_intersects == nullptr ||
        !std::isfinite(tolerance) || tolerance < 0.0 ||
        !phx::mc::addressable(loop_a_count, 2, sizeof(double)) ||
        !phx::mc::addressable(loop_b_count, 2, sizeof(double)) ||
        (loop_b_count > 0 && (loop_b_count < 3 || loop_b == nullptr))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int64_t i = 0; i < 2 * loop_a_count; ++i) {
      if (!std::isfinite(loop_a[i])) return PHX_MC_NONFINITE_INPUT;
      if (!phx::mc::coordinate_in_domain(loop_a[i])) return PHX_MC_RANGE_ERROR;
    }
    for (int64_t i = 0; i < 2 * loop_b_count; ++i) {
      if (!std::isfinite(loop_b[i])) return PHX_MC_NONFINITE_INPUT;
      if (!phx::mc::coordinate_in_domain(loop_b[i])) return PHX_MC_RANGE_ERROR;
    }
    return phx::mc::cut_clip::iga_uv_loops_intersect(loop_a_count, loop_a, loop_b_count, loop_b,
                                                     tolerance, out_intersects);
  });
}

int32_t phx_mc_iga_uv_clip_polygons_box(int64_t loop_count, const int64_t* loop_offsets,
                                        const double* loop_vertices, int64_t box_count,
                                        const double* box_bounds, int64_t out_vertex_capacity,
                                        int64_t* out_poly_offsets, double* out_vertices,
                                        int64_t* out_total_vertices) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_scope;
    if (!fp_scope.established()) return PHX_MC_INTERNAL_ERROR;
    if (loop_count < 0 || box_count < 0 || out_vertex_capacity < 0 || out_poly_offsets == nullptr ||
        (loop_count > 0 && (loop_offsets == nullptr || loop_vertices == nullptr)) ||
        (box_count > 0 && box_bounds == nullptr) ||
        !phx::mc::addressable(box_count, 4, sizeof(double))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (loop_count > 0) {
      if (loop_offsets[0] != 0) return PHX_MC_INVALID_ARGUMENT;
      for (int64_t l = 0; l < loop_count; ++l) {
        if (loop_offsets[l + 1] < loop_offsets[l]) return PHX_MC_INVALID_ARGUMENT;
      }
      const int64_t total_lv = loop_offsets[loop_count];
      for (int64_t i = 0; i < 2 * total_lv; ++i) {
        if (!std::isfinite(loop_vertices[i])) return PHX_MC_NONFINITE_INPUT;
      }
    }
    for (int64_t i = 0; i < 4 * box_count; ++i) {
      if (!std::isfinite(box_bounds[i])) return PHX_MC_NONFINITE_INPUT;
    }
    return phx::mc::cut_clip::iga_uv_clip_polygons_box(
        loop_count, loop_offsets, loop_vertices, box_count, box_bounds, out_vertex_capacity,
        out_poly_offsets, out_vertices, out_total_vertices);
  });
}

int32_t phx_mc_clip_tet_halfspaces_exact(const uint8_t* tet_num, const uint8_t* tet_den,
                                         int32_t input_word_limbs, int32_t plane_count,
                                         const uint8_t* plane_normal_num,
                                         const uint8_t* plane_normal_den,
                                         const uint8_t* plane_rhs_num, const uint8_t* plane_rhs_den,
                                         phx_mc_exact_plane_clip_output* output) {
  return phx::mc::guarded([&]() -> int32_t {
    if (tet_num == nullptr || tet_den == nullptr || plane_normal_num == nullptr ||
        plane_normal_den == nullptr || plane_rhs_num == nullptr || plane_rhs_den == nullptr ||
        output == nullptr || !valid_word_limbs(input_word_limbs) || plane_count < 4 ||
        plane_count > 64) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (output->coord_num != nullptr &&
        (!valid_word_limbs(output->word_limbs) || output->coord_den == nullptr ||
         output->coord_f64 == nullptr || output->active_plane_mask == nullptr ||
         output->face_plane_index == nullptr || output->face_offsets == nullptr ||
         output->face_vertices == nullptr || output->vertex_capacity < 0 ||
         output->face_capacity < 0 || output->face_vertex_capacity < 0)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    return phx::mc::cut_clip::clip_tet_halfspaces_exact(
        tet_num, tet_den, input_word_limbs, plane_count, plane_normal_num, plane_normal_den,
        plane_rhs_num, plane_rhs_den, *output);
  });
}

int32_t phx_mc_fracture_clip_cell_plane(
    int64_t vertex_count, const double* vertices, int64_t face_count, const int64_t* face_offsets,
    const int32_t* face_vertices, const double* face_normals, const double* plane_normal,
    double plane_offset, double plane_tol, int64_t out_vertex_capacity, int64_t out_face_capacity,
    int64_t out_fv_capacity, int64_t* out_vertex_count, int64_t* out_face_count,
    int64_t* out_fv_count, double* out_vertices, int64_t* out_face_offsets,
    int32_t* out_face_vertices, double* out_face_normals) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_scope;
    if (!fp_scope.established()) return PHX_MC_INTERNAL_ERROR;
    if (vertex_count < 4 || face_count < 4 || vertices == nullptr || face_offsets == nullptr ||
        face_vertices == nullptr || face_normals == nullptr || plane_normal == nullptr ||
        out_vertex_count == nullptr || out_face_count == nullptr || out_fv_count == nullptr ||
        out_vertex_capacity < 0 || out_face_capacity < 0 || out_fv_capacity < 0 ||
        (out_vertices != nullptr && (out_face_offsets == nullptr || out_face_vertices == nullptr ||
                                     out_face_normals == nullptr)) ||
        !phx::mc::addressable(vertex_count, 3, sizeof(double)) ||
        !phx::mc::addressable(face_count, 3, sizeof(double)) || !std::isfinite(plane_offset) ||
        !std::isfinite(plane_tol) || plane_tol < 0.0 || face_offsets[0] != 0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int64_t i = 0; i < 3 * vertex_count; ++i) {
      if (!std::isfinite(vertices[i])) return PHX_MC_NONFINITE_INPUT;
    }
    for (int64_t i = 0; i < 3 * face_count; ++i) {
      if (!std::isfinite(face_normals[i])) return PHX_MC_NONFINITE_INPUT;
    }
    for (int i = 0; i < 3; ++i) {
      if (!std::isfinite(plane_normal[i])) return PHX_MC_NONFINITE_INPUT;
    }
    if (!normal_nonzero(plane_normal)) return PHX_MC_INVALID_INPUT;
    for (int64_t f = 0; f < face_count; ++f) {
      if (!normal_nonzero(face_normals + 3 * f)) return PHX_MC_INVALID_INPUT;
      if (face_offsets[f + 1] < face_offsets[f] || face_offsets[f + 1] - face_offsets[f] < 3) {
        return PHX_MC_INVALID_INPUT;
      }
    }
    for (int64_t k = 0; k < face_offsets[face_count]; ++k) {
      if (face_vertices[k] < 0 || face_vertices[k] >= vertex_count) return PHX_MC_INVALID_INPUT;
    }
    return phx::mc::cut_clip::fracture_clip_cell_plane(
        vertex_count, vertices, face_count, face_offsets, face_vertices, face_normals, plane_normal,
        plane_offset, plane_tol, out_vertex_capacity, out_face_capacity, out_fv_capacity,
        out_vertex_count, out_face_count, out_fv_count, out_vertices, out_face_offsets,
        out_face_vertices, out_face_normals);
  });
}

int32_t phx_mc_fracture_clip_voronoi_cells(int64_t shell_vertex_count, const double* shell_vertices,
                                           int64_t shell_face_count,
                                           const int64_t* shell_face_offsets,
                                           const int32_t* shell_face_vertices,
                                           const double* shell_face_normals, int64_t site_count,
                                           const double* sites, double plane_tol, double min_volume,
                                           phx_mc_fracture_voronoi_output* output) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_scope;
    if (!fp_scope.established()) return PHX_MC_INTERNAL_ERROR;
    if (shell_vertex_count < 4 || shell_face_count < 4 || site_count < 1 ||
        shell_vertices == nullptr || shell_face_offsets == nullptr ||
        shell_face_vertices == nullptr || shell_face_normals == nullptr || sites == nullptr ||
        output == nullptr || output->cell_capacity < 0 || output->vertex_capacity < 0 ||
        output->face_capacity < 0 || output->fv_capacity < 0 ||
        (output->vertices != nullptr &&
         (output->cell_vertex_offsets == nullptr || output->cell_face_offsets == nullptr ||
          output->face_vertex_offsets == nullptr || output->face_vertices == nullptr ||
          output->face_normals == nullptr)) ||
        !phx::mc::addressable(shell_vertex_count, 3, sizeof(double)) ||
        !phx::mc::addressable(shell_face_count, 3, sizeof(double)) ||
        !phx::mc::addressable(site_count, 3, sizeof(double)) || !std::isfinite(plane_tol) ||
        plane_tol < 0.0 || !std::isfinite(min_volume) || min_volume < 0.0 ||
        shell_face_offsets[0] != 0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int64_t i = 0; i < 3 * shell_vertex_count; ++i) {
      if (!std::isfinite(shell_vertices[i])) return PHX_MC_NONFINITE_INPUT;
    }
    for (int64_t i = 0; i < 3 * shell_face_count; ++i) {
      if (!std::isfinite(shell_face_normals[i])) return PHX_MC_NONFINITE_INPUT;
    }
    for (int64_t i = 0; i < 3 * site_count; ++i) {
      if (!std::isfinite(sites[i])) return PHX_MC_NONFINITE_INPUT;
    }
    for (int64_t f = 0; f < shell_face_count; ++f) {
      if (!normal_nonzero(shell_face_normals + 3 * f)) return PHX_MC_INVALID_INPUT;
      if (shell_face_offsets[f + 1] < shell_face_offsets[f] ||
          shell_face_offsets[f + 1] - shell_face_offsets[f] < 3) {
        return PHX_MC_INVALID_INPUT;
      }
    }
    for (int64_t k = 0; k < shell_face_offsets[shell_face_count]; ++k) {
      if (shell_face_vertices[k] < 0 || shell_face_vertices[k] >= shell_vertex_count) {
        return PHX_MC_INVALID_INPUT;
      }
    }
    return phx::mc::cut_clip::fracture_clip_voronoi_cells(
        shell_vertex_count, shell_vertices, shell_face_count, shell_face_offsets,
        shell_face_vertices, shell_face_normals, site_count, sites, plane_tol, min_volume, *output);
  });
}

int32_t phx_mc_fracture_coplanar_interfaces(
    int64_t cell_count, const int64_t* cell_vertex_offsets, const double* vertices,
    const int64_t* cell_face_offsets, const int64_t* face_vertex_offsets,
    const int32_t* face_vertices, const double* face_normals, const double* centroids,
    double normal_tol, double plane_tol, double area_tol, int64_t out_bond_capacity,
    int64_t* out_bond_count, int32_t* out_left, int32_t* out_right, double* out_areas,
    double* out_normals, double* out_centroids) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_scope;
    if (!fp_scope.established()) return PHX_MC_INTERNAL_ERROR;
    if (cell_count < 0 || out_bond_capacity < 0 || out_bond_count == nullptr ||
        (out_left != nullptr && (out_right == nullptr || out_areas == nullptr ||
                                 out_normals == nullptr || out_centroids == nullptr)) ||
        !std::isfinite(normal_tol) || normal_tol < 0.0 || !std::isfinite(plane_tol) ||
        plane_tol < 0.0 || !std::isfinite(area_tol) || area_tol < 0.0 ||
        (cell_count > 0 &&
         (cell_vertex_offsets == nullptr || vertices == nullptr || cell_face_offsets == nullptr ||
          face_vertex_offsets == nullptr || face_vertices == nullptr || face_normals == nullptr ||
          centroids == nullptr))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (cell_count == 0) {
      *out_bond_count = 0;
      return PHX_MC_OK;
    }
    if (!phx::mc::addressable(cell_count, 3, sizeof(double)) || cell_vertex_offsets[0] != 0 ||
        cell_face_offsets[0] != 0 || face_vertex_offsets[0] != 0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int64_t c = 0; c < cell_count; ++c) {
      if (cell_vertex_offsets[c + 1] < cell_vertex_offsets[c] ||
          cell_face_offsets[c + 1] < cell_face_offsets[c]) {
        return PHX_MC_INVALID_INPUT;
      }
    }
    const int64_t total_v = cell_vertex_offsets[cell_count];
    const int64_t total_f = cell_face_offsets[cell_count];
    if (!phx::mc::addressable(total_v, 3, sizeof(double)) ||
        !phx::mc::addressable(total_f, 3, sizeof(double))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int64_t i = 0; i < 3 * total_v; ++i) {
      if (!std::isfinite(vertices[i])) return PHX_MC_NONFINITE_INPUT;
    }
    for (int64_t i = 0; i < 3 * total_f; ++i) {
      if (!std::isfinite(face_normals[i])) return PHX_MC_NONFINITE_INPUT;
    }
    for (int64_t f = 0; f < total_f; ++f) {
      if (!normal_nonzero(face_normals + 3 * f)) return PHX_MC_INVALID_INPUT;
      if (face_vertex_offsets[f + 1] <= face_vertex_offsets[f]) {
        return PHX_MC_INVALID_INPUT;
      }
    }
    for (int64_t c = 0; c < cell_count; ++c) {
      const int64_t cell_v_count = cell_vertex_offsets[c + 1] - cell_vertex_offsets[c];
      for (int64_t f = cell_face_offsets[c]; f < cell_face_offsets[c + 1]; ++f) {
        for (int64_t k = face_vertex_offsets[f]; k < face_vertex_offsets[f + 1]; ++k) {
          if (face_vertices[k] < 0 || face_vertices[k] >= cell_v_count) {
            return PHX_MC_INVALID_INPUT;
          }
        }
      }
    }
    for (int64_t i = 0; i < 3 * cell_count; ++i) {
      if (!std::isfinite(centroids[i])) return PHX_MC_NONFINITE_INPUT;
    }
    return phx::mc::cut_clip::fracture_coplanar_interfaces(
        cell_count, cell_vertex_offsets, vertices, cell_face_offsets, face_vertex_offsets,
        face_vertices, face_normals, centroids, normal_tol, plane_tol, area_tol, out_bond_capacity,
        out_bond_count, out_left, out_right, out_areas, out_normals, out_centroids);
  });
}

}  // extern "C"
