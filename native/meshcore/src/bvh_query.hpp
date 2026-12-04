//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// The single native owner of traversals over a caller-built packed BVH
// (phx_mc_bvh_tree_view): view validation shared with the pair stream, and the
// batched point queries (nearest faces with their closest feature, pseudonormal
// signed distance, hierarchical winding numbers, affine tetrahedron location).
// Kernels assume validated arguments and gradual round-to-nearest on entry;
// the C entries in bvh_query_capi.cpp establish both. Each query writes its
// original row, independent of worker count, and the kernel returns pool status.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "phx_geom_base.h"

namespace phx::mc::bvh {

// Whether the view is addressable, its reachable nodes form a rooted tree, and
// its leaf items index its item bounds.
bool tree_valid(const phx_mc_bvh_tree_view* tree, int32_t dimension);

struct TriangleSoup {
  const double* vertices;
  const int32_t* faces;
};

struct NearestOutput {
  int32_t* faces;
  double* distance_squared;
  double* closest;
  int8_t* features;
};

int32_t triangle_nearest(const phx_mc_bvh_tree_view& tree, const TriangleSoup& soup, int64_t count,
                         const double* points, int32_t k, const NearestOutput& output,
                         int32_t parallelism);

int32_t triangle_signed_distance(const phx_mc_bvh_tree_view& tree, const TriangleSoup& soup,
                                 const double* feature_normals, int64_t count, const double* points,
                                 double* distance, int32_t* faces, double* closest,
                                 int32_t parallelism);

struct ClosingFans {
  const int64_t* offsets;
  const int32_t* edges;
};

int32_t triangle_winding_exact(const phx_mc_bvh_tree_view& tree, const TriangleSoup& soup,
                               const ClosingFans& fans, int64_t count, const double* points,
                               double* values, int32_t parallelism);

int32_t triangle_winding_dipole(const phx_mc_bvh_tree_view& tree, const TriangleSoup& soup,
                                const double* dipoles, double opening_angle, int64_t count,
                                const double* points, double* values, int32_t parallelism);

// The validated reachable nodes in preorder. A rejected node's escape
// skips its entire subtree without a per-query stack.
struct alignas(64) LocateNode {
  double lower[3];
  double upper[3];
  std::size_t escape;
  int64_t leaf;
};

struct LocateTree {
  std::unique_ptr<LocateNode[]> nodes;
  std::size_t size = 0;
};

LocateTree prepare_locate_tree(const phx_mc_bvh_tree_view* tree, double tolerance);

struct LocateItems {
  int64_t item_count;
  int64_t leaf_width;
  const int64_t* leaf_items;
  const double* item_min;
  const double* item_max;
};

struct LocateOutput {
  int32_t* cells;
  double* reference;
  double* residual;
  double* condition;
  int32_t* status;
  int32_t* containing;
  int32_t* candidates;
  double* candidate_reference;
};

int32_t tetrahedron_locate(const LocateItems& tree, const LocateTree& nodes, const double* vertices,
                           const int32_t* cells, const uint8_t* cell_mask, double tolerance,
                           int64_t count, const double* points, int32_t capacity,
                           const LocateOutput& output, int32_t parallelism);

struct RayQueryConfig {
  bool any_hit;
  int32_t stack_capacity;
  int32_t max_traversal_steps;
  double determinant_tolerance;
  double barycentric_tolerance;
  double forward_tolerance;
  double tie_tolerance;
};

struct RayOutput {
  int32_t* triangles;
  int32_t* entity_ids;
  double* distances;
  double* points;
  double* barycentric;
  double* normals;
  uint8_t* front_facing;
  int32_t* tie_count;
  double* uniqueness_margin;
  int32_t* traversal_steps;
  int32_t* triangle_tests;
  int32_t* status;
};

int32_t triangle_ray_intersect(const phx_mc_bvh_tree_view& tree, const TriangleSoup& soup,
                               const int32_t* entity_ids, int64_t count, const double* origins,
                               const double* directions, const double* max_distances,
                               const RayQueryConfig& config, const RayOutput& output,
                               int32_t parallelism);

int32_t point_nearest(const phx_mc_bvh_tree_view& tree, const double* points, int64_t query_count,
                      const double* queries, int32_t k, bool exclude_self_index,
                      int64_t* out_indices, double* out_dist_sq, int32_t parallelism);

struct PolyhedralTriangle {
  int32_t v0;
  int32_t v1;
  int32_t v2;
  int8_t keep0;
  int8_t keep1;
  int8_t orient_keep;
  int8_t orient_yz;
  double min_y;
  double max_y;
  double min_z;
  double max_z;
  double max_x;
};

struct PolyhedralLocator {
  std::vector<double> vertices;
  std::vector<int64_t> cell_tri_offsets;
  std::vector<PolyhedralTriangle> triangles;
  std::vector<double> cell_min;
  std::vector<double> cell_max;
  std::vector<int64_t> leaf_items;
  LocateTree nodes;
  int64_t cell_count = 0;
  int64_t leaf_width = 8;
  bool mesh_in_exact_domain = true;
};

int32_t prepare_polyhedral_locator(int64_t vertex_count, const double* vertices, int64_t cell_count,
                                   const int64_t* cell_tri_offsets, int64_t tri_count,
                                   const int32_t* tri_vertices, const double* cell_lower,
                                   const double* cell_upper, int64_t leaf_size,
                                   PolyhedralLocator& out);

int32_t polyhedral_locate(const PolyhedralLocator& locator, const uint8_t* cell_mask,
                          int64_t query_count, const double* points, int32_t max_cells_per_query,
                          int32_t parallelism, int32_t* out_counts, int32_t* out_cells,
                          int32_t* out_statuses);

int32_t exact_triangle_distance_bounds(const phx_mc_bvh_tree_view& tree, const TriangleSoup& soup,
                                       int32_t query_mode, int64_t query_count,
                                       const double* queries, const int32_t* hint_faces,
                                       const double* cutoff_lower, int32_t parallelism,
                                       double* out_lower, double* out_upper,
                                       int32_t* out_nearest_faces, int32_t* out_item_status);

int32_t sbr_keller_discover(const phx_mc_sbr_keller_request& request,
                            phx_mc_sbr_keller_output& output);

}  // namespace phx::mc::bvh
