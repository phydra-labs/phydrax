// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// 2D UV trim-loop arrangement engine: periodic sheet lifting, BVH-accelerated
// exact Shewchuk orient2d segment splitting, collinear overlap deduplication,
// exact angular-sorted planar DCEL, and minimal cell/hole extraction.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace phx::mc::brep {

enum class TrimArrangeStatus : int32_t {
  kOk = 0,
  kOpenLoop = 1,
  kSelfIntersecting = 2,
  kUnresolved = 3,
  kInvalidInput = 4,
};

struct TrimArc2D {
  int32_t source_arc_id = -1;
  int32_t curve_id = -1;
  int32_t start_vertex_id = -1;
  int32_t end_vertex_id = -1;
  double t0 = 0.0;
  double t1 = 1.0;
  std::vector<std::array<double, 2>> uv_points;
  int32_t loop_id = -1;
  bool is_pole = false;
};

struct TrimArrangeInput {
  // Oriented face boundary loops in standard 2D convention (CCW outer, CW holes).
  std::vector<TrimArc2D> boundary_arcs;
  // Incoming intersection p-curve polylines (undirected splitting curves).
  std::vector<TrimArc2D> intersection_arcs;
  // Surface periods (Pu, Pv); 0.0 denotes non-periodic along that axis.
  double periods[2] = {0.0, 0.0};
  // Surface pole flags on parameter boundaries.
  bool pole_u_min = false;
  bool pole_u_max = false;
  bool pole_v_min = false;
  bool pole_v_max = false;
  // Geometric snapping tolerance in UV space.
  double snap_tolerance = 1e-11;
  // Reject proper interior crossings between boundary trim arcs.
  bool reject_boundary_self_intersection = true;
};

struct ArrangedHalfEdgeRef {
  int32_t v0 = -1;
  int32_t v1 = -1;
  int32_t source_arc_id = -1;
  int32_t curve_id = -1;
  double t0 = 0.0;
  double t1 = 1.0;
  bool from_boundary = false;
  bool reversed = false;
};

struct ArrangedLoop2D {
  std::vector<ArrangedHalfEdgeRef> edges;
  double signed_area = 0.0;
  bool is_outer = true;
};

struct ArrangedCell2D {
  ArrangedLoop2D outer_loop;
  std::vector<ArrangedLoop2D> hole_loops;
  std::array<double, 2> interior_point = {0.0, 0.0};
  double signed_area = 0.0;
  std::vector<int32_t> parent_arc_ids;
};

struct TrimArrangeResult {
  TrimArrangeStatus status = TrimArrangeStatus::kOk;
  std::vector<std::array<double, 2>> vertices;
  std::vector<int32_t> vertex_source_ids;
  std::vector<ArrangedCell2D> cells;
};

// Exact 2D winding number of `point` against a closed polyline loop.
// Returns 0 if outside, +1 for CCW enclosure, -1 for CW enclosure.
int32_t exact_winding_number_2d(const double point[2],
                                const std::vector<std::array<double, 2>>& loop_pts);

class TrimArrangement2D final {
 public:
  static TrimArrangeResult arrange(const TrimArrangeInput& input);
};

}  // namespace phx::mc::brep
