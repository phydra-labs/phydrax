//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// C entries of the BVH point queries: argument validation and dispatch.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>

#include "bvh_query.hpp"
#include "capi_guard.hpp"
#include "floating_point_mode.hpp"
#include "phx_geom_base.h"

struct phx_mc_affine_tet_locator {
  phx::mc::bvh::LocateTree nodes;
  phx::mc::bvh::LocateItems items;
  const double* vertices;
  const int32_t* cells;
  double tolerance;
};

struct phx_mc_polyhedral_locator {
  phx::mc::bvh::PolyhedralLocator impl;
};

namespace {

// Every index of `rows` x `width` entries lies in [0, bound).
bool indices_valid(const int32_t* indices, int64_t rows, int64_t width, int64_t bound) noexcept {
  const int64_t entries = rows * width;
  // As unsigned values, negative indices lie above the highest possible
  // nonnegative int32 index. Check one unsigned maximum per bounded block.
  const auto limit = static_cast<uint32_t>(
      std::min<int64_t>(bound, static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1));
  constexpr int64_t kBlock = 1024;
  for (int64_t first = 0; first < entries;) {
    const int64_t last = first + std::min(kBlock, entries - first);
    uint32_t largest = 0;
    for (; first < last; ++first) {
      largest = std::max(largest, static_cast<uint32_t>(indices[first]));
    }
    if (largest >= limit) return false;
  }
  return true;
}

bool query_points_valid(int64_t vertex_count, int64_t count, const double* points) {
  return vertex_count >= 0 && count >= 0 && phx::mc::addressable(vertex_count, 3, sizeof(double)) &&
         phx::mc::addressable(count, 3, sizeof(double)) && (count == 0 || points != nullptr);
}

bool simplex_indices_valid(int64_t item_count, int64_t vertex_count, const double* vertices,
                           const int32_t* simplices, int64_t corners) {
  if (item_count == 0) return true;
  return vertices != nullptr && simplices != nullptr &&
         phx::mc::addressable(item_count, corners, sizeof(int32_t)) &&
         indices_valid(simplices, item_count, corners, vertex_count);
}

bool simplex_queries_valid(const phx_mc_bvh_tree_view* tree, int64_t vertex_count,
                           const double* vertices, const int32_t* simplices, int64_t corners,
                           int64_t count, const double* points) {
  return query_points_valid(vertex_count, count, points) && phx::mc::bvh::tree_valid(tree, 3) &&
         simplex_indices_valid(tree->item_count, vertex_count, vertices, simplices, corners);
}

}  // namespace

extern "C" {

int32_t phx_mc_bvh_query_nearest_triangles(const phx_mc_bvh_tree_view* tree, int64_t vertex_count,
                                           const double* vertices, const int32_t* faces,
                                           int64_t count, const double* points, int32_t k,
                                           int32_t* faces_out, double* distance_squared,
                                           double* closest, int8_t* features, int32_t parallelism) {
  if (parallelism < 1) return PHX_MC_INVALID_ARGUMENT;
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (k < 1 || !simplex_queries_valid(tree, vertex_count, vertices, faces, 3, count, points) ||
        !phx::mc::addressable(count, int64_t{k} * 3, sizeof(double)) ||
        (count > 0 && (faces_out == nullptr || distance_squared == nullptr || closest == nullptr ||
                       features == nullptr))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    return phx::mc::bvh::triangle_nearest(*tree, {vertices, faces}, count, points, k,
                                          {faces_out, distance_squared, closest, features},
                                          parallelism);
  });
}

int32_t phx_mc_bvh_query_signed_distance(const phx_mc_bvh_tree_view* tree, int64_t vertex_count,
                                         const double* vertices, const int32_t* faces,
                                         const double* feature_normals, int64_t count,
                                         const double* points, double* distance, int32_t* faces_out,
                                         double* closest, int32_t parallelism) {
  if (parallelism < 1) return PHX_MC_INVALID_ARGUMENT;
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (!simplex_queries_valid(tree, vertex_count, vertices, faces, 3, count, points) ||
        (tree->item_count > 0 &&
         (feature_normals == nullptr ||
          !phx::mc::addressable(tree->item_count, 3 * PHX_MC_BVH_FEATURE_COUNT, sizeof(double)))) ||
        (count > 0 && (distance == nullptr || faces_out == nullptr || closest == nullptr))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    return phx::mc::bvh::triangle_signed_distance(*tree, {vertices, faces}, feature_normals, count,
                                                  points, distance, faces_out, closest,
                                                  parallelism);
  });
}

int32_t phx_mc_bvh_query_winding(const phx_mc_bvh_tree_view* tree, int64_t vertex_count,
                                 const double* vertices, const int32_t* faces, int32_t route,
                                 const int64_t* boundary_offsets, int64_t boundary_edge_count,
                                 const int32_t* boundary_edges, const double* dipoles,
                                 double opening_angle, int64_t count, const double* points,
                                 double* values, int32_t parallelism) {
  if (parallelism < 1) return PHX_MC_INVALID_ARGUMENT;
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (!simplex_queries_valid(tree, vertex_count, vertices, faces, 3, count, points) ||
        (count > 0 && values == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const phx::mc::bvh::TriangleSoup soup{vertices, faces};
    switch (route) {
      case PHX_MC_WINDING_EXACT: {
        if (boundary_offsets == nullptr || boundary_edge_count < 0 ||
            !phx::mc::addressable(boundary_edge_count, 2, sizeof(int32_t)) ||
            (boundary_edge_count > 0 && boundary_edges == nullptr) || boundary_offsets[0] != 0 ||
            boundary_offsets[tree->node_count] != boundary_edge_count ||
            !indices_valid(boundary_edges, boundary_edge_count, 2, vertex_count)) {
          return PHX_MC_INVALID_ARGUMENT;
        }
        for (int64_t node = 0; node < tree->node_count; ++node) {
          if (boundary_offsets[node + 1] < boundary_offsets[node]) return PHX_MC_INVALID_ARGUMENT;
        }
        return phx::mc::bvh::triangle_winding_exact(*tree, soup, {boundary_offsets, boundary_edges},
                                                    count, points, values, parallelism);
      }
      case PHX_MC_WINDING_FAST_DIPOLE:
        if (dipoles == nullptr || !std::isfinite(opening_angle) || !(opening_angle > 0.0) ||
            !phx::mc::addressable(tree->node_count, 7, sizeof(double))) {
          return PHX_MC_INVALID_ARGUMENT;
        }
        return phx::mc::bvh::triangle_winding_dipole(*tree, soup, dipoles, opening_angle, count,
                                                     points, values, parallelism);
      default:
        return PHX_MC_INVALID_ARGUMENT;
    }
  });
}

int32_t phx_mc_affine_tet_locator_prepare(const phx_mc_bvh_tree_view* tree, int64_t vertex_count,
                                          const double* vertices, const int32_t* cells,
                                          double tolerance, phx_mc_affine_tet_locator** locator) {
  if (locator == nullptr) return PHX_MC_INVALID_ARGUMENT;
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (!std::isfinite(tolerance) || tolerance < 0.0 ||
        !phx::mc::addressable(vertex_count, 3, sizeof(double))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    auto nodes = phx::mc::bvh::prepare_locate_tree(tree, tolerance);
    if (!nodes.nodes ||
        !simplex_indices_valid(tree->item_count, vertex_count, vertices, cells, 4)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    *locator = new phx_mc_affine_tet_locator{
        std::move(nodes),
        {tree->item_count, tree->leaf_width, tree->leaf_items, tree->item_min, tree->item_max},
        vertices,
        cells,
        tolerance};
    return PHX_MC_OK;
  });
}

void phx_mc_affine_tet_locator_free(phx_mc_affine_tet_locator* locator) { delete locator; }

int32_t phx_mc_affine_tet_locator_query(const phx_mc_affine_tet_locator* locator,
                                        const uint8_t* cell_mask, int64_t count,
                                        const double* points, int32_t capacity, int32_t* cells_out,
                                        double* reference, double* residual, double* condition,
                                        int32_t* status, int32_t* containing, int32_t* candidates,
                                        double* candidate_reference, int32_t parallelism) {
  if (locator == nullptr || parallelism < 1) return PHX_MC_INVALID_ARGUMENT;
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (capacity < 1 || !phx::mc::addressable(count, 3, sizeof(double)) ||
        !phx::mc::addressable(count, int64_t{capacity} * 3, sizeof(double)) ||
        (count > 0 &&
         (points == nullptr || cells_out == nullptr || reference == nullptr ||
          residual == nullptr || condition == nullptr || status == nullptr ||
          containing == nullptr || candidates == nullptr || candidate_reference == nullptr))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    return phx::mc::bvh::tetrahedron_locate(locator->items, locator->nodes, locator->vertices,
                                            locator->cells, cell_mask, locator->tolerance, count,
                                            points, capacity,
                                            {cells_out, reference, residual, condition, status,
                                             containing, candidates, candidate_reference},
                                            parallelism);
  });
}

int32_t phx_mc_bvh_query_rays(
    const phx_mc_bvh_tree_view* tree, int64_t vertex_count, const double* vertices,
    const int32_t* faces, const int32_t* entity_ids, int64_t count, const double* origins,
    const double* directions, const double* max_distances, int32_t any_hit, int32_t stack_capacity,
    int32_t max_traversal_steps, double determinant_tolerance, double barycentric_tolerance,
    double forward_tolerance, double tie_tolerance, int32_t* triangles_out, int32_t* entity_ids_out,
    double* distances_out, double* points_out, double* barycentric_out, double* normals_out,
    uint8_t* front_facing_out, int32_t* tie_count_out, double* uniqueness_margin_out,
    int32_t* traversal_steps_out, int32_t* triangle_tests_out, int32_t* status_out,
    int32_t parallelism) {
  if (parallelism < 1) return PHX_MC_INVALID_ARGUMENT;
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    if ((any_hit != 0 && any_hit != 1) || stack_capacity < 1 || max_traversal_steps < 0 ||
        !std::isfinite(determinant_tolerance) || !(determinant_tolerance > 0.0) ||
        !std::isfinite(barycentric_tolerance) || barycentric_tolerance < 0.0 ||
        !std::isfinite(forward_tolerance) || forward_tolerance < 0.0 ||
        !std::isfinite(tie_tolerance) || tie_tolerance < 0.0 ||
        !simplex_queries_valid(tree, vertex_count, vertices, faces, 3, count, origins) ||
        (count > 0 &&
         (directions == nullptr || triangles_out == nullptr || entity_ids_out == nullptr ||
          distances_out == nullptr || points_out == nullptr || barycentric_out == nullptr ||
          normals_out == nullptr || front_facing_out == nullptr || tie_count_out == nullptr ||
          uniqueness_margin_out == nullptr || traversal_steps_out == nullptr ||
          triangle_tests_out == nullptr || status_out == nullptr))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (entity_ids != nullptr && tree->item_count > 0) {
      for (int64_t item = 0; item < tree->item_count; ++item) {
        if (entity_ids[item] < 0) return PHX_MC_INVALID_ARGUMENT;
      }
    }
    const phx::mc::bvh::RayQueryConfig config{
        any_hit != 0,          stack_capacity,    max_traversal_steps, determinant_tolerance,
        barycentric_tolerance, forward_tolerance, tie_tolerance,
    };
    const phx::mc::bvh::RayOutput output{
        triangles_out,         entity_ids_out,      distances_out,      points_out,
        barycentric_out,       normals_out,         front_facing_out,   tie_count_out,
        uniqueness_margin_out, traversal_steps_out, triangle_tests_out, status_out,
    };
    return phx::mc::bvh::triangle_ray_intersect(*tree, {vertices, faces}, entity_ids, count,
                                                origins, directions, max_distances, config, output,
                                                parallelism);
  });
}

int32_t phx_mc_bvh_query_nearest_points(const phx_mc_bvh_tree_view* tree, int64_t point_count,
                                        const double* points, int64_t query_count,
                                        const double* queries, int32_t k,
                                        int32_t exclude_self_index, int32_t parallelism,
                                        int64_t* out_indices, double* out_dist_sq) {
  if (parallelism < 1) return PHX_MC_INVALID_ARGUMENT;
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (k < 1 || point_count < 0 || query_count < 0 || !phx::mc::bvh::tree_valid(tree, 3) ||
        point_count < tree->item_count || !phx::mc::addressable(point_count, 3, sizeof(double)) ||
        !phx::mc::addressable(query_count, 3, sizeof(double)) ||
        !phx::mc::addressable(query_count, k, sizeof(int64_t)) ||
        !phx::mc::addressable(query_count, k, sizeof(double)) ||
        (tree->item_count > 0 && points == nullptr) ||
        (query_count > 0 &&
         (queries == nullptr || out_indices == nullptr || out_dist_sq == nullptr))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    return phx::mc::bvh::point_nearest(*tree, points, query_count, queries, k,
                                       exclude_self_index != 0, out_indices, out_dist_sq,
                                       parallelism);
  });
}

int32_t phx_mc_polyhedral_locator_prepare(int64_t vertex_count, const double* vertices,
                                          int64_t cell_count, const int64_t* cell_tri_offsets,
                                          int64_t tri_count, const int32_t* tri_vertices,
                                          const double* cell_lower, const double* cell_upper,
                                          int64_t leaf_size,
                                          phx_mc_polyhedral_locator** out_locator) {
  if (out_locator != nullptr) *out_locator = nullptr;
  if (out_locator == nullptr) return PHX_MC_INVALID_ARGUMENT;
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (vertex_count < 0 || cell_count < 0 || tri_count < 0 || leaf_size < 0 ||
        !phx::mc::addressable(vertex_count, 3, sizeof(double)) ||
        !phx::mc::addressable(cell_count, 3, sizeof(double)) ||
        !phx::mc::addressable(tri_count, 3, sizeof(int32_t)) ||
        (vertex_count > 0 && vertices == nullptr) ||
        (cell_count > 0 && cell_tri_offsets == nullptr) ||
        (tri_count > 0 && tri_vertices == nullptr) ||
        ((cell_lower == nullptr) != (cell_upper == nullptr)) ||
        (cell_count == 0 && tri_count > 0) ||
        (cell_count == 0 && cell_tri_offsets != nullptr && cell_tri_offsets[0] != 0)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    auto handle = std::make_unique<phx_mc_polyhedral_locator>();
    const int32_t rc = phx::mc::bvh::prepare_polyhedral_locator(
        vertex_count, vertices, cell_count, cell_tri_offsets, tri_count, tri_vertices, cell_lower,
        cell_upper, leaf_size, handle->impl);
    if (rc != PHX_MC_OK) return rc;
    *out_locator = handle.release();
    return PHX_MC_OK;
  });
}

int32_t phx_mc_polyhedral_locator_query(const phx_mc_polyhedral_locator* locator,
                                        const uint8_t* cell_mask, int64_t query_count,
                                        const double* points, int32_t max_cells_per_query,
                                        int32_t parallelism, int32_t* out_counts,
                                        int32_t* out_cells, int32_t* out_statuses) {
  if (locator == nullptr || parallelism < 1) return PHX_MC_INVALID_ARGUMENT;
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (query_count < 0 || max_cells_per_query < 0 ||
        !phx::mc::addressable(query_count, 3, sizeof(double)) ||
        !phx::mc::addressable(query_count, max_cells_per_query, sizeof(int32_t)) ||
        (query_count > 0 &&
         (points == nullptr || out_counts == nullptr || out_statuses == nullptr ||
          (max_cells_per_query > 0 && out_cells == nullptr)))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    return phx::mc::bvh::polyhedral_locate(locator->impl, cell_mask, query_count, points,
                                           max_cells_per_query, parallelism, out_counts, out_cells,
                                           out_statuses);
  });
}

void phx_mc_polyhedral_locator_free(phx_mc_polyhedral_locator* locator) { delete locator; }

int32_t phx_mc_bvh_exact_triangle_distance_bounds(
    const phx_mc_bvh_tree_view* tree, int64_t vertex_count, const double* vertices,
    const int32_t* faces, int32_t query_mode, int64_t query_count, const double* queries,
    const int32_t* hint_faces, const double* cutoff_lower, int32_t parallelism, double* out_lower,
    double* out_upper, int32_t* out_nearest_faces, int32_t* out_item_status) {
  if (parallelism < 1) return PHX_MC_INVALID_ARGUMENT;
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (vertex_count < 0 || query_count < 0 ||
        (query_mode != PHX_MC_EXACT_DIST_POINTS &&
         query_mode != PHX_MC_EXACT_DIST_TRIANGLE_CENTROIDS)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const int64_t q_stride = query_mode == PHX_MC_EXACT_DIST_TRIANGLE_CENTROIDS ? 9 : 3;
    if (!phx::mc::addressable(vertex_count, 3, sizeof(double)) ||
        !phx::mc::addressable(query_count, q_stride, sizeof(double)) ||
        !phx::mc::bvh::tree_valid(tree, 3) ||
        !simplex_indices_valid(tree->item_count, vertex_count, vertices, faces, 3) ||
        (query_count > 0 && (queries == nullptr || out_lower == nullptr || out_upper == nullptr ||
                             out_item_status == nullptr))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (tree->item_count > 0) {
      for (int64_t i = 0; i < 3 * vertex_count; ++i) {
        if (!std::isfinite(vertices[i])) return PHX_MC_NONFINITE_INPUT;
      }
    }
    if (hint_faces != nullptr) {
      for (int64_t q = 0; q < query_count; ++q) {
        if (hint_faces[q] < -1 || static_cast<int64_t>(hint_faces[q]) >= tree->item_count) {
          return PHX_MC_INVALID_ARGUMENT;
        }
      }
    }
    return phx::mc::bvh::exact_triangle_distance_bounds(
        *tree, {vertices, faces}, query_mode, query_count, queries, hint_faces, cutoff_lower,
        parallelism, out_lower, out_upper, out_nearest_faces, out_item_status);
  });
}

int32_t phx_mc_bvh_sbr_keller_discover(const phx_mc_sbr_keller_request* request,
                                       phx_mc_sbr_keller_output* output) {
  return phx::mc::guarded([&]() -> int32_t {
    if (output != nullptr) {
      output->valid_path_count = 0;
      output->total_discovered_count = 0;
      output->discovery_overflow = 0;
      output->unresolved_ray_status = 0;
    }
    if (request == nullptr || output == nullptr) return PHX_MC_INVALID_ARGUMENT;
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;

    if (request->parallelism < 1 || request->max_bounces < 0 || request->max_paths < 1 ||
        request->num_rays < 0 || request->edge_count < 0 ||
        (request->include_los != 0 && request->include_los != 1) ||
        (request->include_specular != 0 && request->include_specular != 1) ||
        (request->include_diffraction != 0 && request->include_diffraction != 1) ||
        !std::isfinite(request->visibility_tolerance) || !(request->visibility_tolerance > 0.0) ||
        request->stack_capacity < 1 || request->max_traversal_steps < 0 ||
        !std::isfinite(request->determinant_tolerance) || !(request->determinant_tolerance > 0.0) ||
        !std::isfinite(request->barycentric_tolerance) || request->barycentric_tolerance < 0.0 ||
        !std::isfinite(request->forward_tolerance) || request->forward_tolerance < 0.0 ||
        !std::isfinite(request->tie_tolerance) || request->tie_tolerance < 0.0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int axis = 0; axis < 3; ++axis) {
      if (!std::isfinite(request->tx[axis]) || !std::isfinite(request->rx[axis])) {
        return PHX_MC_NONFINITE_INPUT;
      }
    }
    if (request->vertex_count < 0 ||
        !phx::mc::addressable(request->vertex_count, 3, sizeof(double)) ||
        !phx::mc::bvh::tree_valid(request->tree, 3) ||
        !simplex_indices_valid(request->tree->item_count, request->vertex_count, request->vertices,
                               request->faces, 3)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (request->entity_ids != nullptr && request->tree->item_count > 0) {
      for (int64_t i = 0; i < request->tree->item_count; ++i) {
        if (request->entity_ids[i] < 0) return PHX_MC_INVALID_ARGUMENT;
      }
    }
    if (request->face_normals != nullptr &&
        !phx::mc::addressable(request->tree->item_count, 3, sizeof(double))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (request->include_specular != 0) {
      if (!phx::mc::addressable(request->num_rays, 3, sizeof(double)) ||
          (request->max_bounces > 0 &&
           !phx::mc::addressable(request->num_rays, request->max_bounces, sizeof(int32_t)))) {
        return PHX_MC_INVALID_ARGUMENT;
      }
    } else if (request->ray_directions != nullptr &&
               !phx::mc::addressable(request->num_rays, 3, sizeof(double))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (request->edge_count > 0) {
      if (!phx::mc::addressable(request->edge_count, 3, sizeof(double)) ||
          request->edge_starts == nullptr || request->edge_axes == nullptr ||
          request->edge_lengths == nullptr || request->edge_normal_zero == nullptr ||
          request->edge_normal_n == nullptr || request->edge_is_free == nullptr ||
          request->edge_face_zero == nullptr) {
        return PHX_MC_INVALID_ARGUMENT;
      }
    }
    const int64_t vert_stride = (static_cast<int64_t>(request->max_bounces) + 2) * 3;
    if (!phx::mc::addressable(request->max_paths, vert_stride, sizeof(double)) ||
        output->vertices == nullptr || output->valid_mask == nullptr ||
        output->bounce_counts == nullptr || output->path_hashes == nullptr) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (request->max_bounces > 0 &&
        (output->normals == nullptr || output->face_indices == nullptr ||
         output->edge_indices == nullptr || output->interaction_kinds == nullptr ||
         output->object_indices == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    return phx::mc::bvh::sbr_keller_discover(*request, *output);
  });
}

}  // extern "C"
