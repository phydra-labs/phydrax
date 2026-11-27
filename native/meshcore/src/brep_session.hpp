// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Compact SoA B-Rep session, deterministic SAH BVH spatial index, exact ray
// parity point-in-solid location, and radial half-face shell/solid assembly.
#pragma once

#include <array>
#include <compare>
#include <cstdint>
#include <vector>

#include "phydrax_meshcore.h"

namespace phx::mc::cad {
class CadGeometry;
}  // namespace phx::mc::cad

namespace phx::mc::brep {

struct FacePair {
  int32_t a = -1;
  int32_t b = -1;

  bool operator==(const FacePair&) const noexcept = default;
  auto operator<=>(const FacePair&) const noexcept = default;
};

enum class PointSolidStatus : int8_t {
  kOutside = 0,
  kInside = 1,
  kOnBoundary = 2,
  kUnresolved = 3,
};

struct PointLocationResult {
  int32_t solid_id = -1;
  int32_t face_id = -1;
  PointSolidStatus status = PointSolidStatus::kOutside;

  bool operator==(const PointLocationResult&) const noexcept = default;
};

// Canonical right-handed orthonormal frame of a supporting plane n . x = offset.
struct PlaneFrame {
  double origin[3] = {0.0, 0.0, 0.0};
  double normal[3] = {0.0, 0.0, 1.0};
  double u_axis[3] = {1.0, 0.0, 0.0};
  double v_axis[3] = {0.0, 1.0, 0.0};
  double offset = 0.0;
};

// Derive the unique canonical PlaneFrame from a plane normal and offset.
// Normalizes `normal` (scaling `offset` accordingly); returns false if zero/nonfinite.
bool make_plane_frame(const double normal[3], double offset, PlaneFrame& out) noexcept;

// Project a 3D point onto a PlaneFrame's (u, v) coordinates.
std::array<double, 2> project_to_plane(const PlaneFrame& frame, const double p[3]) noexcept;

// Map 2D (u, v) coordinates back to 3D on the supporting plane.
std::array<double, 3> unproject_from_plane(const PlaneFrame& frame, double u, double v) noexcept;

// Deterministic flat 3D BVH built via phx_mc_bvh_build (SAH) and exposing a
// validated phx_mc_bvh_tree_view.
class FlatBvh3D {
 public:
  void clear();
  // Build over `item_count` 3D AABBs (row-major item_count x 3).
  int32_t build(int64_t item_count, const double* item_min, const double* item_max,
                int64_t leaf_size = 4, int32_t sah_bins = 16);

  bool empty() const noexcept { return item_count_ == 0; }
  int64_t item_count() const noexcept { return item_count_; }
  int64_t node_count() const noexcept { return node_count_; }
  phx_mc_bvh_tree_view view() const noexcept;

  // All overlapping (a, b) item pairs with `other`, canonically sorted by (a, b).
  // Bit-identical across parallelism = 1..N.
  std::vector<FacePair> overlap_pairs(const FlatBvh3D& other, double tolerance,
                                      int32_t parallelism = 1) const;

  // All self-overlapping (a, b) item pairs with a < b, canonically sorted by (a, b).
  // Bit-identical across parallelism = 1..N.
  std::vector<FacePair> self_overlap_pairs(double tolerance, int32_t parallelism = 1) const;

  // All item indices whose AABBs overlap [box_min, box_max] padded by tolerance,
  // sorted ascending.
  void query_box(const double box_min[3], const double box_max[3], double tolerance,
                 std::vector<int32_t>& out) const;

  // All item indices whose AABBs intersect a +X ray starting at `origin` within tolerance.
  void query_ray_plus_x(const double origin[3], double tolerance,
                        std::vector<int32_t>& out) const;

  // Direct read-only accessors for bitwise determinism checks.
  const std::vector<double>& node_min() const noexcept { return node_min_; }
  const std::vector<double>& node_max() const noexcept { return node_max_; }
  const std::vector<int64_t>& order() const noexcept { return order_; }

 private:
  int64_t item_count_ = 0;
  int64_t node_count_ = 0;
  int64_t leaf_count_ = 0;
  int64_t leaf_width_ = 4;
  std::vector<double> item_min_;
  std::vector<double> item_max_;
  std::vector<double> node_min_;
  std::vector<double> node_max_;
  std::vector<double> node_size_;
  std::vector<int64_t> order_;
  std::vector<int64_t> start_;
  std::vector<int64_t> stop_;
  std::vector<int64_t> left_;
  std::vector<int64_t> right_;
  std::vector<int64_t> leaf_;
  std::vector<int64_t> leaf_items_;
};

// Optional owned CadGeometry node graph backing a phx_mc_cad_model export.
struct OwnedCadNodes {
  std::vector<int32_t> node_kinds;
  std::vector<int64_t> node_integer_offsets{0};
  std::vector<int64_t> node_integers;
  std::vector<int64_t> node_real_offsets{0};
  std::vector<double> node_reals;

  void clear() {
    node_kinds.clear();
    node_integer_offsets.assign(1, 0);
    node_integers.clear();
    node_real_offsets.assign(1, 0);
    node_reals.clear();
  }
  int32_t node_count() const noexcept { return static_cast<int32_t>(node_kinds.size()); }
};

// Owned storage backing a flat phx_mc_cad_model view exported from a BrepSession.
struct ExportedCadModel {
  std::vector<int32_t> node_kinds;
  std::vector<int64_t> node_integer_offsets;
  std::vector<int64_t> node_integers;
  std::vector<int64_t> node_real_offsets;
  std::vector<double> node_reals;
  std::vector<double> corner_points;
  std::vector<int32_t> surface_nodes;
  std::vector<int8_t> surface_orientations;
  std::vector<double> surface_periods;
  std::vector<double> surface_parameter_domains;
  std::vector<int32_t> curve_nodes;
  std::vector<int32_t> curve_corners;
  std::vector<double> curve_ranges;
  std::vector<int64_t> loop_use_offsets;
  std::vector<int32_t> loop_surfaces;
  std::vector<int8_t> use_kinds;
  std::vector<int32_t> use_entities;
  std::vector<int8_t> use_senses;
  std::vector<double> use_ranges;
  std::vector<int32_t> use_pcurve_nodes;
  std::vector<int64_t> region_surface_offsets;
  std::vector<int32_t> region_surfaces;
  std::vector<int8_t> region_orientations;

  phx_mc_cad_model view() const noexcept;
};

// Output of standalone or in-place shell reconstruction & solid nesting.
struct ReconstructedShells {
  std::vector<int64_t> shell_face_offset;
  std::vector<int32_t> shell_face_count;
  std::vector<int32_t> shell_faces;
  std::vector<int8_t> shell_face_orientations;
  std::vector<uint8_t> shell_is_closed;
  std::vector<int8_t> shell_signed_volume_sign;
  std::vector<double> shell_signed_volume;

  std::vector<int64_t> solid_shell_offset;
  std::vector<int32_t> solid_shell_count;
  std::vector<int32_t> solid_shells;
};

// Compact Structure-of-Arrays B-Rep session ready to back opaque phx_mc_brep_session.
//
// Orientation invariants:
// - Supporting plane (when planar): face_plane_normal . x = face_plane_offset.
// - Outward face normal: face_orientation * face_plane_normal.
// - Every loop's coedges traverse the boundary in 3D outward orientation
//   (CCW around outward normal for outer loops, CW around outward normal for holes).
// - Every coedge's UV polyline runs in the coedge's traversal direction.
class BrepSession final {
 public:
  BrepSession() = default;

  uint64_t generation() const noexcept { return generation_; }
  void clear();

  // Entity counts.
  int32_t vertex_count() const noexcept { return static_cast<int32_t>(vertex_tolerances_.size()); }
  int32_t edge_count() const noexcept { return static_cast<int32_t>(edge_v0_.size()); }
  int32_t coedge_count() const noexcept { return static_cast<int32_t>(coedge_edge_.size()); }
  int32_t loop_count() const noexcept { return static_cast<int32_t>(loop_face_.size()); }
  int32_t face_count() const noexcept { return static_cast<int32_t>(face_surface_node_.size()); }
  int32_t shell_count() const noexcept { return static_cast<int32_t>(shell_face_count_.size()); }
  int32_t solid_count() const noexcept { return static_cast<int32_t>(solid_shell_count_.size()); }

  // Mutators (uncommitted until commit() is called).
  int32_t add_vertex(const double point[3], double tolerance_bound = 1e-9);
  int32_t add_edge(int32_t v0, int32_t v1, int32_t curve_node = -1, double t0 = 0.0,
                   double t1 = 1.0, bool degenerate = false,
                   const double* explicit_bbox_min = nullptr,
                   const double* explicit_bbox_max = nullptr);
  int32_t add_coedge(int32_t edge_id, int8_t sense, const double* uv_points, int32_t uv_count,
                     int32_t pcurve_node = -1, double t0 = 0.0, double t1 = 1.0,
                     double periodic_shift_u = 0.0, double periodic_shift_v = 0.0);
  int32_t add_loop(int32_t face_id, int64_t coedge_offset, int32_t coedge_count, bool is_outer);
  int32_t add_face(int32_t surface_node, int8_t orientation, const double periods[2],
                   const double uv_domain[4], int64_t loop_offset, int32_t loop_count,
                   bool is_planar, const double* plane_normal = nullptr, double plane_offset = 0.0,
                   const double* explicit_bbox_min = nullptr,
                   const double* explicit_bbox_max = nullptr);
  void set_face_loops(int32_t face_id, int64_t loop_offset, int32_t loop_count);
  int32_t add_shell(const int32_t* faces, const int8_t* orientations, int32_t count,
                    bool is_closed, int8_t signed_volume_sign, double signed_volume);
  int32_t add_solid(const int32_t* shells, int32_t count);

  // Replace shell and solid banks from reconstructed topology.
  void set_shells_and_solids(const ReconstructedShells& reconstructed);

  // Optional owned CadGeometry nodes.
  OwnedCadNodes& cad_nodes() noexcept { return cad_nodes_; }
  const OwnedCadNodes& cad_nodes() const noexcept { return cad_nodes_; }

  // Finalize bounding boxes, triangulations, solid-face incidences, deterministic
  // face/edge BVHs, and increment monotonic generation_.
  int32_t commit();

  // Reconstruct shells & solids from current oriented faces using exact radial
  // half-face sorting and BVH ray-parity nesting, then commit().
  // `double_sided_faces` (optional, size face_count()) marks interface faces
  // emitted with both (+1) and (-1) half-faces (e.g. cellular partitions).
  int32_t reconstruct_shells(const uint8_t* double_sided_faces = nullptr, int32_t parallelism = 1);

  // Spatial queries (const and thread-safe after commit()).
  std::vector<FacePair> broad_phase_face_pairs(const BrepSession& other, int32_t parallelism = 1,
                                               double tolerance = 0.0) const;
  std::vector<FacePair> broad_phase_self_face_pairs(int32_t parallelism = 1,
                                                    double tolerance = 0.0) const;
  std::vector<int32_t> query_faces_near_box(const double box_min[3], const double box_max[3],
                                            double tolerance = 0.0) const;
  std::vector<int32_t> query_faces_near_point(const double point[3], double radius) const;

  // Batched point-in-solid classification using BVH-accelerated exact SoS +X ray parity
  // and exact/tolerant boundary detection. Bit-identical across parallelism = 1..N.
  std::vector<PointLocationResult> locate_point_in_solids(const double* points, int64_t count,
                                                          int32_t parallelism = 1,
                                                          double boundary_tolerance = 1e-9) const;

  // Single-point classification helper (no parallel dispatch overhead; safe inside parallel_for).
  PointLocationResult locate_single_point(const double point[3],
                                          double boundary_tolerance = 1e-9,
                                          const double* required_coplanar_normal = nullptr,
                                          double coplanar_cos_threshold = 0.0) const;

  // Total signed volume of a solid (outer shell + cavity shells) or of all solids.
  double solid_volume(int32_t solid_id) const noexcept;
  double total_volume() const noexcept;

  // Compute outward unit normal of planar face `face_id` (false if non-planar).
  bool face_outward_normal(int32_t face_id, double out_normal[3]) const noexcept;
  // Compute canonical supporting PlaneFrame of planar face `face_id`.
  bool face_supporting_plane_frame(int32_t face_id, PlaneFrame& out) const noexcept;

  // Export flat CAD model banks backing a phx_mc_cad_model view.
  int32_t export_cad_model(ExportedCadModel& out) const;

  // Read-only SoA bank accessors.
  const double* vertex_point(int32_t v) const noexcept {
    return &vertex_points_[static_cast<std::size_t>(v) * 3];
  }
  const std::vector<double>& vertex_points() const noexcept { return vertex_points_; }
  const std::vector<double>& vertex_tolerances() const noexcept { return vertex_tolerances_; }

  const std::vector<int32_t>& edge_v0() const noexcept { return edge_v0_; }
  const std::vector<int32_t>& edge_v1() const noexcept { return edge_v1_; }
  const std::vector<int32_t>& edge_curve_node() const noexcept { return edge_curve_node_; }
  const std::vector<double>& edge_t0() const noexcept { return edge_t0_; }
  const std::vector<double>& edge_t1() const noexcept { return edge_t1_; }
  const std::vector<double>& edge_bbox_min() const noexcept { return edge_bbox_min_; }
  const std::vector<double>& edge_bbox_max() const noexcept { return edge_bbox_max_; }
  const std::vector<uint8_t>& edge_degenerate() const noexcept { return edge_degenerate_; }

  const std::vector<int32_t>& coedge_edge() const noexcept { return coedge_edge_; }
  const std::vector<int8_t>& coedge_sense() const noexcept { return coedge_sense_; }
  const std::vector<int32_t>& coedge_pcurve_node() const noexcept { return coedge_pcurve_node_; }
  const std::vector<double>& coedge_t0() const noexcept { return coedge_t0_; }
  const std::vector<double>& coedge_t1() const noexcept { return coedge_t1_; }
  const std::vector<int64_t>& coedge_uv_offset() const noexcept { return coedge_uv_offset_; }
  const std::vector<int32_t>& coedge_uv_count() const noexcept { return coedge_uv_count_; }
  const std::vector<double>& coedge_uv_points() const noexcept { return coedge_uv_points_; }
  const std::vector<double>& coedge_periodic_shift() const noexcept {
    return coedge_periodic_shift_;
  }

  const std::vector<int32_t>& loop_face() const noexcept { return loop_face_; }
  const std::vector<int64_t>& loop_coedge_offset() const noexcept { return loop_coedge_offset_; }
  const std::vector<int32_t>& loop_coedge_count() const noexcept { return loop_coedge_count_; }
  const std::vector<uint8_t>& loop_is_outer() const noexcept { return loop_is_outer_; }

  const std::vector<int32_t>& face_surface_node() const noexcept { return face_surface_node_; }
  const std::vector<int8_t>& face_orientation() const noexcept { return face_orientation_; }
  const std::vector<double>& face_periods() const noexcept { return face_periods_; }
  const std::vector<double>& face_uv_domain() const noexcept { return face_uv_domain_; }
  const std::vector<double>& face_bbox_min() const noexcept { return face_bbox_min_; }
  const std::vector<double>& face_bbox_max() const noexcept { return face_bbox_max_; }
  const std::vector<int64_t>& face_loop_offset() const noexcept { return face_loop_offset_; }
  const std::vector<int32_t>& face_loop_count() const noexcept { return face_loop_count_; }
  const std::vector<double>& face_plane_normal() const noexcept { return face_plane_normal_; }
  const std::vector<double>& face_plane_offset() const noexcept { return face_plane_offset_; }
  const std::vector<uint8_t>& face_is_planar() const noexcept { return face_is_planar_; }

  const std::vector<int64_t>& shell_face_offset() const noexcept { return shell_face_offset_; }
  const std::vector<int32_t>& shell_face_count() const noexcept { return shell_face_count_; }
  const std::vector<int32_t>& shell_faces() const noexcept { return shell_faces_; }
  const std::vector<int8_t>& shell_face_orientations() const noexcept {
    return shell_face_orientations_;
  }
  const std::vector<uint8_t>& shell_is_closed() const noexcept { return shell_is_closed_; }
  const std::vector<int8_t>& shell_signed_volume_sign() const noexcept {
    return shell_signed_volume_sign_;
  }
  const std::vector<double>& shell_signed_volume() const noexcept { return shell_signed_volume_; }

  const std::vector<int64_t>& solid_shell_offset() const noexcept { return solid_shell_offset_; }
  const std::vector<int32_t>& solid_shell_count() const noexcept { return solid_shell_count_; }
  const std::vector<int32_t>& solid_shells() const noexcept { return solid_shells_; }

  const FlatBvh3D& face_bvh() const noexcept { return face_bvh_; }
  const FlatBvh3D& edge_bvh() const noexcept { return edge_bvh_; }

  // Cached per-face vertex-index triangles (populated by commit(), CCW around outward normal).
  const std::vector<int64_t>& face_triangle_offsets() const noexcept {
    return face_triangle_offsets_;
  }
  const std::vector<std::array<int32_t, 3>>& face_triangles() const noexcept {
    return face_triangles_;
  }

  // Cached per-face 3D triangle coordinates (populated by commit() for all triangulatable
  // faces including <3-coedge loops, bowed planar trims, and curved faces with cad_nodes).
  const std::vector<int64_t>& face_tri_coord_offsets() const noexcept {
    return face_tri_coord_offsets_;
  }
  const std::vector<std::array<double, 9>>& face_tri_coords() const noexcept {
    return face_tri_coords_;
  }

  // Optional vertex provenance IDs (e.g. surviving source vertex IDs after healing compaction).
  const std::vector<int32_t>& vertex_source_ids() const noexcept { return vertex_source_ids_; }
  void set_vertex_source_ids(std::vector<int32_t> source_ids) {
    vertex_source_ids_ = std::move(source_ids);
  }

  // Compute an interior 3D sample point on face `face_id` (uses cached face triangles / carrier).
  bool face_interior_sample(int32_t face_id, double out_point[3]) const noexcept;

 private:
  struct FaceSolidUse {
    int32_t solid_id = -1;
    int8_t orientation = 1;
  };

  void rebuild_face_triangulations();
  void rebuild_face_solid_uses();

  uint64_t generation_ = 0;

  // Vertices
  std::vector<double> vertex_points_;
  std::vector<double> vertex_tolerances_;

  // Edges
  std::vector<int32_t> edge_v0_;
  std::vector<int32_t> edge_v1_;
  std::vector<int32_t> edge_curve_node_;
  std::vector<double> edge_t0_;
  std::vector<double> edge_t1_;
  std::vector<double> edge_bbox_min_;
  std::vector<double> edge_bbox_max_;
  std::vector<uint8_t> edge_degenerate_;

  // Coedges
  std::vector<int32_t> coedge_edge_;
  std::vector<int8_t> coedge_sense_;
  std::vector<int32_t> coedge_pcurve_node_;
  std::vector<double> coedge_t0_;
  std::vector<double> coedge_t1_;
  std::vector<int64_t> coedge_uv_offset_;
  std::vector<int32_t> coedge_uv_count_;
  std::vector<double> coedge_uv_points_;
  std::vector<double> coedge_periodic_shift_;

  // Loops
  std::vector<int32_t> loop_face_;
  std::vector<int64_t> loop_coedge_offset_;
  std::vector<int32_t> loop_coedge_count_;
  std::vector<uint8_t> loop_is_outer_;

  // Faces
  std::vector<int32_t> face_surface_node_;
  std::vector<int8_t> face_orientation_;
  std::vector<double> face_periods_;
  std::vector<double> face_uv_domain_;
  std::vector<double> face_bbox_min_;
  std::vector<double> face_bbox_max_;
  std::vector<int64_t> face_loop_offset_;
  std::vector<int32_t> face_loop_count_;
  std::vector<double> face_plane_normal_;
  std::vector<double> face_plane_offset_;
  std::vector<uint8_t> face_is_planar_;

  // Shells
  std::vector<int64_t> shell_face_offset_;
  std::vector<int32_t> shell_face_count_;
  std::vector<int32_t> shell_faces_;
  std::vector<int8_t> shell_face_orientations_;
  std::vector<uint8_t> shell_is_closed_;
  std::vector<int8_t> shell_signed_volume_sign_;
  std::vector<double> shell_signed_volume_;

  // Solids
  std::vector<int64_t> solid_shell_offset_;
  std::vector<int32_t> solid_shell_count_;
  std::vector<int32_t> solid_shells_;

  // Optional CadGeometry nodes
  OwnedCadNodes cad_nodes_;

  // Committed spatial & triangulation acceleration structures
  FlatBvh3D face_bvh_;
  FlatBvh3D edge_bvh_;
  std::vector<int64_t> face_triangle_offsets_;
  std::vector<std::array<int32_t, 3>> face_triangles_;
  std::vector<int64_t> face_tri_coord_offsets_;
  std::vector<std::array<double, 9>> face_tri_coords_;
  std::vector<double> face_sample_points_;
  std::vector<uint8_t> face_has_sample_;
  std::vector<int32_t> vertex_source_ids_;
  std::vector<int64_t> face_solid_use_offsets_;
  std::vector<FaceSolidUse> face_solid_uses_;
};

// Exact watertight +X SoS ray-triangle winding contribution.
// Returns +1 if ray exits (N_x > 0), -1 if ray enters (N_x < 0), 0 if miss.
int32_t ray_plus_x_triangle_winding(const double q[3], const double a[3], const double b[3],
                                    const double c[3]) noexcept;

// Trimmed curved face signed volume contribution (1/3 * int_D (S - ref) . (eff_s * Su x Sv) du dv)
// integrated over the UV trim polygon(s) defined by `face_id`'s loops.
// Returns false if the face has no valid UV trim loops or if surface evaluation fails.
bool curved_face_trimmed_signed_volume(const BrepSession& session, int32_t face_id,
                                       int8_t half_face_orientation, const double ref[3],
                                       const cad::CadGeometry& geom, double& out_vol);

// Standalone shell reconstruction & cavity nesting over an existing session's
// oriented faces (using exact radial half-face sorting and BVH ray-parity nesting).
ReconstructedShells reconstruct_shells_from_oriented_faces(
    const BrepSession& session, const uint8_t* double_sided_faces = nullptr,
    int32_t parallelism = 1);

// 2D polygon-with-holes ear-clipping triangulation helper using exact orient2d_filtered.
// `outer` must be CCW; each loop in `holes` must be CW. Returns vertex index triples
// referencing `points`.
std::vector<std::array<int32_t, 3>> triangulate_polygon_with_holes_2d(
    const std::vector<std::array<double, 2>>& points, const std::vector<int32_t>& outer,
    const std::vector<std::vector<int32_t>>& holes);

// Convenience constructor for an axis-aligned planar B-Rep box [min_pt, max_pt].
BrepSession make_box_session(const double min_pt[3], const double max_pt[3]);

// Convenience constructor for a planar extruded prism along Z from a CCW 2D polygon
// with optional CW hole polygons.
BrepSession make_extruded_prism_session(
    const std::vector<std::array<double, 2>>& outer_ccw,
    const std::vector<std::vector<std::array<double, 2>>>& holes_cw, double z_min, double z_max);

}  // namespace phx::mc::brep
