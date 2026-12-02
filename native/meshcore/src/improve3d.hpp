//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Source-preserving interior reconnection, insertion, collapse, and
// relocation improvement with unmet-quality reporting.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "refine3d.hpp"
#include "tet_mesh.hpp"

namespace phx::mc {

// Each cell scores the worse of its dihedral and radius-edge target fractions,
// floored to multiples of kTetScoreQuantum. Every edit (reconnection,
// collapse, relocation, circumsphere-cavity or edge-ring vertex insertion) is
// accepted only if its affected cells' worst-first sorted scores strictly
// improve and the residual strictly drops (cells below the determinant floor,
// then the mesh's lowest score and its multiplicity, then total score
// deficit, then cell count), with the determinant floor
// and source constraints as hard gates
// (a relocation must also meet the target at, or close at least an eighth of
// the gap to it of, the first sorted score it changes);
// no created cell may exceed its circumradius size target by more than the
// largest excess among the removed cells (at all, where they were within
// target), except in an edit that removes a degenerate cell (below the
// determinant floor or scoring 0), whose repair takes precedence. The residual
// bounds the accepted edits (improve_mesh). Final checks of the radius-edge, dihedral,
// and determinant targets, not the score, set status, and unmet cells are
// reported individually.
inline constexpr double kTetScoreQuantum = 0x1p-20;

// Smallest relative determinant (|det(E)| over the largest product of the
// three edge lengths at a vertex) improvement accepts, whatever floor is
// requested. Downstream consumers evaluate a cell's metric determinant
// det(E^T E) = det(E)^2 in binary64; for edges of comparable length its
// absolute error is a small multiple of u * prod |e_i|^2 (u = 2^-53), so
// its sign is certain only when the squared relative determinant clears
// that by a margin. At 2^-22 the square is 2^-44 = 2^9 u. Cells below it
// are flat beyond any meaningful quality (dihedral angles of order 1e-5
// degrees) and score 0, so improvement repairs them first; residuals are
// reported as VALIDITY records.
inline constexpr double kMetricDeterminantFloor = 0x1p-22;

struct TetQualityRequest {
  double radius_edge_bound;
  double minimum_dihedral_degrees;
  double minimum_relative_determinant;
  // Circumradius size target per local vertex slot (0: unconstrained); set by
  // improve_mesh from the mesh's retained size field.
  const std::vector<double>* slot_sizes = nullptr;
  // Lowest score among the live cells above the determinant floor (1 when
  // every such cell meets the score target); set by improve_mesh before each
  // edit is judged, for its residual order.
  double minimum_score = 1.0;
  // A hard size request may not be waived while recovering below-floor cells.
  bool absolute_size_limit = false;
  // Cosine of the largest allowed interior dihedral; -1 disables the cap.
  double upper_angle_cosine = -1.0;
  std::uint64_t max_ring_workspace_bytes = 64ULL << 20;
  std::uint64_t* required_ring_workspace_bytes = nullptr;
};
// Logical peak for initially empty reconnection scratch; false denotes index overflow.
bool edge_ring_workspace_bytes(std::size_t valence, std::uint64_t& bytes);
// Assess current cells without changing the mesh or its stored unmet records.
std::int32_t evaluate_mesh_quality(const TetMesh& mesh, const TetQualityRequest& request,
                                   std::vector<TetUnmetRecord>& records,
                                   std::span<const double> snapshot_points = {});

// `vertex_sizes` (one per current vertex, snapshot order) replaces the mesh's
// retained size field when nonempty; otherwise the retained field applies.
std::int32_t improve_mesh(TetMesh& mesh, const TetQualityRequest& request,
                          std::span<const double> vertex_sizes, std::int64_t& inserted_vertices,
                          std::int64_t& collapsed_vertices, std::int64_t& relocated_vertices,
                          std::int64_t& unmet_cells);

// Transactionally try generated, unprotected facet-vertex collapses followed
// by ordinary quality improvement. Original PLC vertices are explicit and
// must bind the mesh's complete source-point bank in source order.
std::int32_t repair_boundary_quality(TetMesh& mesh, const TetQualityRequest& request,
                                     std::span<const double> vertex_sizes,
                                     std::span<const std::uint64_t> original_vertex_ids,
                                     std::int64_t& inserted_vertices,
                                     std::int64_t& collapsed_vertices,
                                     std::int64_t& relocated_vertices, std::int64_t& unmet_cells,
                                     bool& applied);

// Lawson flips from the faces of the cells `seeds` (2-3 across a face whose
// neighbor's apex lies strictly inside the cell's circumsphere when the union
// is convex, else 3-2 around an edge of that face with three cells, which may
// not be a segment by `is_segment` on vertex IDs) over unconstrained,
// same-region faces; the faces of flipped cells are revisited. Each flip
// lowers the triangulation lifted to the paraboloid, so none repeats and the
// pass terminates; faces whose flip is not available stay non-Delaunay.
// Created cell IDs are appended to `created`.
std::int32_t flip_to_constrained_delaunay(
    TetMesh& mesh, detail::LocalIncidence& incidence, std::span<const std::uint64_t> seeds,
    const std::function<bool(std::uint64_t, std::uint64_t)>& is_segment,
    std::vector<std::uint64_t>& created);

namespace geometry {
// Caches only operands independent of one moving corner; candidate pivot and
// reduction order, exact orientation, and quality comparisons are recomputed.
struct RelocationMetricCache {
  std::int32_t moved_corner = -1;
  std::int32_t opposite_face = -1;
  std::array<std::array<double, 4>, 3> fixed_shape_rows{};
  std::array<std::array<double, 4>, 4> fixed_edge_squared{};
  std::array<std::array<double, 3>, 3> fixed_relative_vectors{};
  std::array<std::array<double, 4>, 4> fixed_directed_edge_lengths{};
  std::array<double, 3> opposite_face_unit_normal{};
  bool opposite_face_valid = false;
  bool prepared = false;
};

bool prepare_relocation_metric_cache(const double* const points[4], std::int32_t moved_corner,
                                     RelocationMetricCache& cache) noexcept;
bool relocation_tetrahedron_shape(const double* const points[4], const RelocationMetricCache& cache,
                                  TetrahedronShape& shape) noexcept;
double relocation_minimum_dihedral_degrees(const double* const points[4],
                                           const RelocationMetricCache& cache,
                                           double* minimum_cosine = nullptr) noexcept;
double relocation_relative_determinant(const double* const points[4],
                                       const RelocationMetricCache& cache) noexcept;
double minimum_dihedral_degrees(const double* const points[4],
                                double* minimum_cosine = nullptr) noexcept;
double relative_determinant(const double* const points[4]) noexcept;
}  // namespace geometry

}  // namespace phx::mc
