// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// C ABI validation boundary for adaptive implicit discovery, bisection, exact ear-clipping,
// orientation certification, and full cell contouring.

#include <cmath>
#include <cstdint>
#include <limits>

#include "capi_guard.hpp"
#include "floating_point_mode.hpp"
#include "phx_mesh_wave2.h"

namespace phx::mc::implicit_disc {
int32_t octree_subdivide(const phx_mc_implicit_octree_request& req,
                         phx_mc_implicit_octree_output& out);
int32_t bisect_edges(const int64_t* instructions, int64_t instruction_count, const int64_t* indices,
                     int64_t index_count, const double* parameters, int64_t parameter_count,
                     const double* seeds_lower, const double* seeds_upper, int64_t workspace_size,
                     int64_t value_output_idx, int64_t edge_count, const double* endpoint_bounds,
                     const int8_t* endpoint_signs, double tolerance, int64_t issue_representability,
                     int64_t issue_physical_resolution, int32_t parallelism, double* out_points,
                     double* out_errors, int64_t* out_issues, double* out_brackets,
                     int8_t* out_signs);
int32_t exact_ear_clip_batch(int64_t vertex_count, const double* vertices, int64_t cycle_count,
                             const int64_t* cycle_offsets, const int64_t* cycle_vertices,
                             int64_t out_tri_capacity, int64_t* out_tri_offsets,
                             int64_t* out_triangles, uint8_t* out_valid,
                             int64_t* out_total_triangles);
int32_t certify_triangles_batch(int64_t tri_count, const double* corners, const double* root_errors,
                                const double* gradients, uint8_t* out_certified,
                                int64_t* out_widest_offsets);
int32_t contour_cells_batch(int64_t cell_count, int64_t root_count, const int8_t* cell_signs,
                            const double* cell_values, const double* cell_boxes,
                            const int64_t* cell_roots, const int8_t* cell_face_center_signs,
                            const int64_t* root_vertices, const double* root_points,
                            const double* root_errors, const int64_t* root_issues,
                            const int64_t* root_order_keys, const int64_t* issue_bits,
                            int8_t* out_tri_counts, int64_t* out_triangles, int64_t* out_issues);
}  // namespace phx::mc::implicit_disc

namespace {
constexpr int kCubeEdges[12][2] = {{0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6},
                                   {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
}  // namespace

extern "C" PHX_MC_API int32_t phx_mc_implicit_octree_subdivide(
    const phx_mc_implicit_octree_request* request, phx_mc_implicit_octree_output* output) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_mode;
    if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (request == nullptr || output == nullptr) return PHX_MC_INVALID_ARGUMENT;
    if (request->instruction_count < 0 || request->index_count < 0 ||
        request->parameter_count < 0 || request->workspace_size < 3 ||
        request->value_output_idx < 0 || request->value_output_idx >= request->workspace_size ||
        request->target_level < 0 || request->target_level > 62 || request->parallelism < 1 ||
        request->seeds_lower == nullptr ||
        (request->instruction_count > 0 && request->instructions == nullptr) ||
        (request->index_count > 0 && request->indices == nullptr) ||
        (request->parameter_count > 0 && request->parameters == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (request->grad_output_indices != nullptr) {
      for (int a = 0; a < 3; ++a) {
        if (request->grad_output_indices[a] < 0 ||
            request->grad_output_indices[a] >= request->workspace_size) {
          return PHX_MC_INVALID_ARGUMENT;
        }
      }
    }
    for (int a = 0; a < 3; ++a) {
      if (!std::isfinite(request->domain_lower[a]) || !std::isfinite(request->domain_upper[a]) ||
          !(request->domain_lower[a] < request->domain_upper[a])) {
        return PHX_MC_INVALID_ARGUMENT;
      }
    }
    if (output->leaf_levels != nullptr) {
      if (output->leaf_capacity < 0 || output->surface_capacity < 0) {
        return PHX_MC_INVALID_ARGUMENT;
      }
      if (output->leaf_capacity > 0 &&
          (output->leaf_indices == nullptr || output->leaf_boxes == nullptr ||
           output->leaf_value_lower == nullptr || output->leaf_value_upper == nullptr)) {
        return PHX_MC_INVALID_ARGUMENT;
      }
      if (output->surface_capacity > 0 && output->surface_rows == nullptr) {
        return PHX_MC_INVALID_ARGUMENT;
      }
    }
    return phx::mc::implicit_disc::octree_subdivide(*request, *output);
  });
}

extern "C" PHX_MC_API int32_t phx_mc_implicit_bisect_edges(
    const int64_t* instructions, int64_t instruction_count, const int64_t* indices,
    int64_t index_count, const double* parameters, int64_t parameter_count,
    const double* seeds_lower, const double* seeds_upper, int64_t workspace_size,
    int64_t value_output_idx, int64_t edge_count, const double* endpoint_bounds,
    const int8_t* endpoint_signs, double tolerance, int64_t issue_representability,
    int64_t issue_physical_resolution, int32_t parallelism, double* out_points, double* out_errors,
    int64_t* out_issues, double* out_brackets, int8_t* out_signs) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_mode;
    if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (instruction_count < 0 || index_count < 0 || parameter_count < 0 || workspace_size < 3 ||
        value_output_idx < 0 || value_output_idx >= workspace_size || edge_count < 0 ||
        !std::isfinite(tolerance) || tolerance < 0.0 || parallelism < 1 || seeds_lower == nullptr ||
        (instruction_count > 0 && instructions == nullptr) ||
        (index_count > 0 && indices == nullptr) || (parameter_count > 0 && parameters == nullptr) ||
        !phx::mc::addressable(edge_count, 6, sizeof(double))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (edge_count == 0) return PHX_MC_OK;
    if (endpoint_bounds == nullptr || endpoint_signs == nullptr || out_points == nullptr ||
        out_errors == nullptr || out_issues == nullptr || out_brackets == nullptr ||
        out_signs == nullptr) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int64_t i = 0; i < edge_count; ++i) {
      const int8_t s0 = endpoint_signs[i * 2 + 0];
      const int8_t s1 = endpoint_signs[i * 2 + 1];
      if ((s0 != -1 && s0 != 1) || (s1 != -1 && s1 != 1) || s0 == s1) {
        return PHX_MC_INVALID_ARGUMENT;
      }
      for (int k = 0; k < 6; ++k) {
        if (!std::isfinite(endpoint_bounds[i * 6 + k])) return PHX_MC_INVALID_ARGUMENT;
      }
    }
    return phx::mc::implicit_disc::bisect_edges(
        instructions, instruction_count, indices, index_count, parameters, parameter_count,
        seeds_lower, seeds_upper, workspace_size, value_output_idx, edge_count, endpoint_bounds,
        endpoint_signs, tolerance, issue_representability, issue_physical_resolution, parallelism,
        out_points, out_errors, out_issues, out_brackets, out_signs);
  });
}

extern "C" PHX_MC_API int32_t phx_mc_implicit_exact_ear_clip(
    int64_t vertex_count, const double* vertices, int64_t cycle_count, const int64_t* cycle_offsets,
    const int64_t* cycle_vertices, int64_t out_tri_capacity, int64_t* out_tri_offsets,
    int64_t* out_triangles, uint8_t* out_valid, int64_t* out_total_triangles) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_mode;
    if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (vertex_count < 0 || cycle_count < 0 || cycle_count == std::numeric_limits<int64_t>::max() ||
        out_tri_capacity < 0 || !phx::mc::addressable(vertex_count, 3, sizeof(double)) ||
        !phx::mc::addressable(cycle_count + 1, 1, sizeof(int64_t)) ||
        !phx::mc::addressable(out_tri_capacity, 3, sizeof(int64_t)) ||
        (vertex_count > 0 && vertices == nullptr) || cycle_offsets == nullptr ||
        out_tri_offsets == nullptr || (out_tri_capacity > 0 && out_triangles == nullptr) ||
        (cycle_count > 0 && out_valid == nullptr) || out_total_triangles == nullptr) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int64_t i = 0; i < 3 * vertex_count; ++i) {
      if (!std::isfinite(vertices[i])) return PHX_MC_NONFINITE_INPUT;
    }
    if (cycle_offsets[0] != 0) return PHX_MC_INVALID_ARGUMENT;
    for (int64_t c = 0; c < cycle_count; ++c) {
      if (cycle_offsets[c + 1] < cycle_offsets[c]) return PHX_MC_INVALID_ARGUMENT;
    }
    const int64_t total_cv = cycle_offsets[cycle_count];
    if (!phx::mc::addressable(total_cv, 1, sizeof(int64_t)) ||
        (total_cv > 0 && cycle_vertices == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int64_t i = 0; i < total_cv; ++i) {
      if (cycle_vertices[i] < 0 || cycle_vertices[i] >= vertex_count) {
        return PHX_MC_INVALID_INPUT;
      }
    }
    return phx::mc::implicit_disc::exact_ear_clip_batch(
        vertex_count, vertices, cycle_count, cycle_offsets, cycle_vertices, out_tri_capacity,
        out_tri_offsets, out_triangles, out_valid, out_total_triangles);
  });
}

extern "C" PHX_MC_API int32_t phx_mc_implicit_certify_triangles(
    int64_t tri_count, const double* corners, const double* root_errors, const double* gradients,
    uint8_t* out_certified, int64_t* out_widest_offsets) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_mode;
    if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (tri_count < 0 || !phx::mc::addressable(tri_count, 9, sizeof(double))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (tri_count == 0) return PHX_MC_OK;
    if (corners == nullptr) return PHX_MC_INVALID_ARGUMENT;
    if (out_certified != nullptr && (root_errors == nullptr || gradients == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    return phx::mc::implicit_disc::certify_triangles_batch(
        tri_count, corners, root_errors, gradients, out_certified, out_widest_offsets);
  });
}

extern "C" PHX_MC_API int32_t phx_mc_implicit_contour_cells(
    int64_t cell_count, int64_t root_count, const int8_t* cell_signs, const double* cell_values,
    const double* cell_boxes, const int64_t* cell_roots, const int8_t* cell_face_center_signs,
    const int64_t* root_vertices, const double* root_points, const double* root_errors,
    const int64_t* root_issues, const int64_t* root_order_keys, const int64_t* issue_bits,
    int8_t* out_tri_counts, int64_t* out_triangles, int64_t* out_issues) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_mode;
    if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (cell_count < 0 || root_count < 0 ||
        !phx::mc::addressable(cell_count, 30, sizeof(int64_t)) ||
        !phx::mc::addressable(root_count, 3, sizeof(double)) || issue_bits == nullptr ||
        (cell_count > 0 &&
         (cell_signs == nullptr || cell_values == nullptr || cell_boxes == nullptr ||
          cell_roots == nullptr || cell_face_center_signs == nullptr || out_tri_counts == nullptr ||
          out_triangles == nullptr || out_issues == nullptr)) ||
        (root_count > 0 &&
         (root_vertices == nullptr || root_points == nullptr || root_errors == nullptr ||
          root_issues == nullptr || root_order_keys == nullptr))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int64_t i = 0; i < cell_count * 8; ++i) {
      if (cell_signs[i] != -1 && cell_signs[i] != 1) return PHX_MC_INVALID_ARGUMENT;
    }
    for (int64_t i = 0; i < cell_count * 6; ++i) {
      if (cell_face_center_signs[i] < -1 || cell_face_center_signs[i] > 1) {
        return PHX_MC_INVALID_ARGUMENT;
      }
    }
    for (int64_t row = 0; row < cell_count; ++row) {
      for (int e = 0; e < 12; ++e) {
        const int64_t r = cell_roots[row * 12 + e];
        const bool crossing =
            cell_signs[row * 8 + kCubeEdges[e][0]] != cell_signs[row * 8 + kCubeEdges[e][1]];
        if (r < -1 || r >= root_count || (r >= 0) != crossing) {
          return PHX_MC_INVALID_ARGUMENT;
        }
        if (r >= 0 && root_vertices[r] < 0) return PHX_MC_INVALID_ARGUMENT;
      }
    }
    return phx::mc::implicit_disc::contour_cells_batch(
        cell_count, root_count, cell_signs, cell_values, cell_boxes, cell_roots,
        cell_face_center_signs, root_vertices, root_points, root_errors, root_issues,
        root_order_keys, issue_bits, out_tri_counts, out_triangles, out_issues);
  });
}
