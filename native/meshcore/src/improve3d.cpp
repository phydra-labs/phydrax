//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Local constrained flips/reconnections, collapse, and relocation. Radius-edge
// and dihedral targets guide edits; determinant and source constraints are hard.
#include "improve3d.hpp"
#include "local_incidence.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <new>
#include <numbers>
#include <queue>
#include <utility>
#include <vector>

#include "angle.hpp"
#include "cavity.hpp"
#include "dyadic.hpp"
#include "exact_scalar.hpp"
#include "flat_hash.hpp"
#include "geometry3.hpp"
#include "intersections.hpp"
#include "phydrax_meshcore.h"
#include "predicates.hpp"
#include "refine3d.hpp"

namespace phx::mc {
namespace detail {

LocalEdgeKey sorted_local_edge(std::int32_t first, std::int32_t second) noexcept {
  if (second < first) std::swap(first, second);
  return {first, second};
}

bool LocalIncidence::initialize(const TetMesh& mesh) {
  mesh_ = &mesh;
  ++topology_revision_;
  boundary_index_ready_ = false;
  prepared_declared_groups_.reset();
  const std::size_t vertex_count = mesh.vertex_ids_.size();
  vertex_cell_.assign(vertex_count, -1);
  vertex_degree_.assign(vertex_count, 0);
  const std::vector<Tetrahedron>& tets = mesh.complex().tets;
  for (std::size_t slot = 0; slot < tets.size(); ++slot) {
    const Tetrahedron& tet = tets[slot];
    if (tet.v[0] == kDeadVertex || is_ghost(tet)) continue;
    for (std::int32_t vertex : tet.v) {
      if (vertex < 0 || static_cast<std::size_t>(vertex) >= vertex_count) return false;
      vertex_cell_[static_cast<std::size_t>(vertex)] = static_cast<std::int32_t>(slot);
      ++vertex_degree_[static_cast<std::size_t>(vertex)];
    }
  }
  return true;
}

bool LocalIncidence::insert_logical(const TetMesh& mesh, std::int32_t cell,
                                    const LocalCell& vertices) {
  if (mesh_ != &mesh) return false;
  for (std::int32_t vertex : vertices) {
    if (vertex < 0) return false;
    if (static_cast<std::size_t>(vertex) >= vertex_degree_.size()) {
      vertex_degree_.resize(static_cast<std::size_t>(vertex) + 1, 0);
      vertex_cell_.resize(static_cast<std::size_t>(vertex) + 1, -1);
    }
    vertex_cell_[static_cast<std::size_t>(vertex)] = cell;
    ++vertex_degree_[static_cast<std::size_t>(vertex)];
  }
  ++topology_revision_;
  return true;
}

bool LocalIncidence::erase(std::int32_t cell, const LocalCell& vertices) {
  (void)cell;
  for (std::int32_t vertex : vertices) {
    if (vertex < 0 || static_cast<std::size_t>(vertex) >= vertex_degree_.size() ||
        vertex_degree_[static_cast<std::size_t>(vertex)] == 0) {
      return false;
    }
    --vertex_degree_[static_cast<std::size_t>(vertex)];
  }
  ++topology_revision_;
  return true;
}

void LocalIncidence::collect_star(std::int32_t vertex, std::vector<std::int32_t>& cells) const {
  cells.clear();
  if (mesh_ == nullptr || vertex < 0 || static_cast<std::size_t>(vertex) >= vertex_degree_.size()) {
    return;
  }
  const std::size_t expected =
      static_cast<std::size_t>(vertex_degree_[static_cast<std::size_t>(vertex)]);
  if (expected == 0) return;
  const TetrahedralComplex& complex = mesh_->complex();
  const std::int32_t seed = vertex_cell_[static_cast<std::size_t>(vertex)];
  if (complex.live(seed) &&
      vertex_slot(complex.tets[static_cast<std::size_t>(seed)], vertex) >= 0) {
    if (visited_.size() < complex.tets.size()) visited_.resize(complex.tets.size(), 0);
    if (++visit_ == 0) {
      std::fill(visited_.begin(), visited_.end(), 0);
      visit_ = 1;
    }
    stack_.assign(1, seed);
    visited_[static_cast<std::size_t>(seed)] = visit_;
    while (!stack_.empty()) {
      const std::int32_t cell = stack_.back();
      stack_.pop_back();
      const Tetrahedron& tet = complex.tets[static_cast<std::size_t>(cell)];
      if (!is_ghost(tet)) cells.push_back(cell);
      for (int face = 0; face < 4; ++face) {
        if (tet.v[face] == vertex) continue;
        const std::int32_t next = tet.n[face];
        if (next < 0 || visited_[static_cast<std::size_t>(next)] == visit_) continue;
        visited_[static_cast<std::size_t>(next)] = visit_;
        stack_.push_back(next);
      }
    }
    if (cells.size() == expected) return;
  }
  // A pinched star (its cells not face-connected around the vertex) or a
  // stale hint: scan every cell.
  cells.clear();
  for (std::size_t slot = 0; slot < complex.tets.size(); ++slot) {
    const Tetrahedron& tet = complex.tets[slot];
    if (tet.v[0] == kDeadVertex || is_ghost(tet)) continue;
    if (vertex_slot(tet, vertex) >= 0) cells.push_back(static_cast<std::int32_t>(slot));
  }
  if (!cells.empty()) vertex_cell_[static_cast<std::size_t>(vertex)] = cells.front();
}

void LocalIncidence::collect_edge(std::int32_t first, std::int32_t second,
                                  std::vector<std::int32_t>& cells) const {
  collect_star(first, cells);
  if (mesh_ == nullptr) return;
  const TetrahedralComplex& complex = mesh_->complex();
  std::size_t kept = 0;
  for (std::int32_t cell : cells) {
    if (vertex_slot(complex.tets[static_cast<std::size_t>(cell)], second) >= 0) {
      cells[kept++] = cell;
    }
  }
  cells.resize(kept);
  std::sort(cells.begin(), cells.end());
}

LocalIncidence::Star LocalIncidence::vertex_star(std::int32_t vertex) const {
  std::vector<std::int32_t> result;
  collect_star(vertex, result);
  std::sort(result.begin(), result.end(),
            [&](std::int32_t a, std::int32_t b) { return mesh_->cell_id(a) < mesh_->cell_id(b); });
  return Star(this, vertex, topology_revision_, std::move(result));
}

std::size_t LocalIncidence::edge_valence(std::int32_t first, std::int32_t second) const {
  if (first == second || mesh_ == nullptr) return 0;
  collect_star(first, star_scratch_);
  const TetrahedralComplex& complex = mesh_->complex();
  std::size_t count = 0;
  for (std::int32_t cell : star_scratch_) {
    count += vertex_slot(complex.tets[static_cast<std::size_t>(cell)], second) >= 0;
  }
  return count;
}

std::size_t LocalIncidence::edge_valence(std::int32_t first, std::int32_t second,
                                         std::int32_t seed) const {
  if (first == second || mesh_ == nullptr) return 0;
  const TetrahedralComplex& complex = mesh_->complex();
  if (!complex.live(seed) || vertex_slot(complex.tets[static_cast<std::size_t>(seed)], first) < 0 ||
      vertex_slot(complex.tets[static_cast<std::size_t>(seed)], second) < 0) {
    return edge_valence(first, second);
  }
  // The cells around an edge of the closed (ghost-completed) complex form one
  // cycle: each step leaves through the face holding the edge that it did not
  // enter by. A broken cycle falls back to the star.
  std::size_t count = 0;
  std::int32_t previous = -1;
  std::int32_t current = seed;
  for (std::size_t step = 0; step <= complex.tets.size(); ++step) {
    const Tetrahedron& tet = complex.tets[static_cast<std::size_t>(current)];
    if (!is_ghost(tet)) ++count;
    std::int32_t next = -1;
    for (int face = 0; face < 4; ++face) {
      if (tet.v[face] == first || tet.v[face] == second) continue;
      if (tet.n[face] != previous) {
        next = tet.n[face];
        break;
      }
    }
    if (!complex.live(next)) return edge_valence(first, second);
    if (next == seed) return count;
    previous = current;
    current = next;
  }
  return edge_valence(first, second);
}

std::span<const std::int32_t> LocalIncidence::edge_star(std::int32_t first,
                                                        std::int32_t second) const {
  if (first == second || mesh_ == nullptr) return {};
  collect_edge(first, second, edge_scratch_);
  return edge_scratch_;
}

std::int32_t LocalIncidence::edge_cell_outside(const TetMesh& mesh, std::int32_t first,
                                               std::int32_t second,
                                               std::span<const std::int32_t> removed_slots,
                                               std::int32_t seed) const {
  if (first == second || mesh_ != &mesh) return -1;
  const TetrahedralComplex& complex = mesh.complex();
  std::int32_t result = -1;
  std::uint64_t result_id = std::numeric_limits<std::uint64_t>::max();
  const auto consider = [&](std::int32_t cell) {
    if (std::find(removed_slots.begin(), removed_slots.end(), cell) != removed_slots.end()) return;
    const std::uint64_t cell_id = mesh.cell_id(cell);
    if (cell_id < result_id) {
      result = cell;
      result_id = cell_id;
    }
  };
  if (complex.live(seed) && vertex_slot(mesh.tet(seed), first) >= 0 &&
      vertex_slot(mesh.tet(seed), second) >= 0) {
    // The cells around an edge of the closed complex form one cycle (see
    // edge_valence); a broken cycle falls back to a star.
    std::int32_t previous = -1;
    std::int32_t current = seed;
    for (std::size_t step = 0; step <= complex.tets.size(); ++step) {
      const Tetrahedron& tet = mesh.tet(current);
      if (!is_ghost(tet)) consider(current);
      std::int32_t next = -1;
      for (int face = 0; face < 4; ++face) {
        if (tet.v[face] == first || tet.v[face] == second) continue;
        if (tet.n[face] != previous) {
          next = tet.n[face];
          break;
        }
      }
      if (!complex.live(next)) break;
      if (next == seed) return result;
      previous = current;
      current = next;
    }
    result = -1;
    result_id = std::numeric_limits<std::uint64_t>::max();
  }
  // The cells holding the edge, from the smaller of its ends' stars.
  const bool by_second = static_cast<std::size_t>(second) < vertex_degree_.size() &&
                         static_cast<std::size_t>(first) < vertex_degree_.size() &&
                         vertex_degree_[static_cast<std::size_t>(second)] <
                             vertex_degree_[static_cast<std::size_t>(first)];
  collect_star(by_second ? second : first, star_scratch_);
  const std::int32_t other = by_second ? first : second;
  for (std::int32_t cell : star_scratch_) {
    if (vertex_slot(mesh.tet(cell), other) >= 0) consider(cell);
  }
  return result;
}

TetEditStatus LocalIncidence::relocate(TetMesh& mesh, std::span<const TetEditVertex> moved_vertices,
                                       const Star& star, const SourceStencil* moved_stencil) {
  if (mesh.periodic_identity_.bound || moved_vertices.empty()) {
    return TetEditStatus::kRejectedTopology;
  }
  for (const TetEditVertex& vertex : moved_vertices) {
    for (const TetVertexAncestry& ancestor : vertex.ancestry) {
      if (ancestor.source_winding[0] != 0 || ancestor.source_winding[1] != 0 ||
          ancestor.source_winding[2] != 0) {
        return TetEditStatus::kRejectedTopology;
      }
    }
  }
  for (const TetPeriodicOrbit& orbit : mesh.periodic_orbits_) {
    for (const TetPeriodicVertexMember& member : orbit.members) {
      if (std::any_of(moved_vertices.begin(), moved_vertices.end(),
                      [&](const TetEditVertex& vertex) { return vertex.id == member.vertex_id; })) {
        return TetEditStatus::kRejectedTopology;
      }
    }
  }
  if (moved_vertices.size() != 1) return TetEditStatus::kRejectedTopology;
  const TetEditVertex& moved = moved_vertices.front();
  const std::int32_t slot = mesh.vertex_slot(moved.id);
  if (slot < 0 || mesh_ != &mesh || star.owner_ != this || star.vertex_ != slot ||
      star.revision_ != topology_revision_ ||
      static_cast<std::size_t>(slot) >= vertex_degree_.size() ||
      static_cast<std::size_t>(vertex_degree_[static_cast<std::size_t>(slot)]) !=
          star.cells_.size()) {
    return TetEditStatus::kRejectedTopology;
  }
  std::uint64_t previous_cell_id = 0;
  bool has_previous_cell = false;
  for (std::int32_t cell : star.cells_) {
    if (!mesh.complex().live(cell) || is_ghost(mesh.tet(cell))) {
      return TetEditStatus::kRejectedTopology;
    }
    const std::uint64_t cell_id = mesh.cell_id(cell);
    if (has_previous_cell && cell_id <= previous_cell_id) {
      return TetEditStatus::kRejectedTopology;
    }
    if (vertex_slot(mesh.tet(cell), slot) < 0) return TetEditStatus::kRejectedTopology;
    previous_cell_id = cell_id;
    has_previous_cell = true;
  }
  const std::int8_t dimension = mesh.vertex_dimension(slot);
  if (dimension == 1 || dimension == 2) {
    return relocate_boundary(mesh, moved, star, moved_stencil);
  }
  if (moved_stencil != nullptr) return TetEditStatus::kRejectedTopology;
  // Exact positivity of every moved star cell excludes a move onto another
  // vertex, so no position index is kept. A relocation moves a point, not
  // the topology: the star stays current.
  return mesh.relocate_with_complete_star(moved_vertices, star.cells());
}

TetEditStatus LocalIncidence::replace_cavity(TetMesh& mesh, const TetEdit& operation,
                                             const Star* collapsed_star,
                                             const Star* survivor_star) {
  try {
    const bool collapse = operation.kind == TetEditKind::kCollapse;
    const bool moved = !operation.changed_vertices.empty();
    if (collapse != (collapsed_star != nullptr) || mesh_ != &mesh ||
        (collapse && moved) != (survivor_star != nullptr)) {
      return TetEditStatus::kRejectedTopology;
    }
    std::vector<std::int32_t> removed_slots;
    std::vector<LocalCell> removed_cells;
    removed_slots.reserve(operation.removed_cell_ids.size());
    removed_cells.reserve(operation.removed_cell_ids.size());
    for (std::uint64_t id : operation.removed_cell_ids) {
      const std::int32_t slot = mesh.cell_slot(id);
      if (!mesh.complex().live(slot) || is_ghost(mesh.tet(slot))) {
        return TetEditStatus::kRejectedTopology;
      }
      removed_slots.push_back(slot);
      LocalCell vertices{};
      std::copy_n(mesh.tet(slot).v, 4, vertices.begin());
      removed_cells.push_back(vertices);
    }
    if (collapse) {
      if (operation.removed_vertex_ids.size() != 1 ||
          (moved && operation.collapse_pairs.size() != 1)) {
        return TetEditStatus::kRejectedTopology;
      }
      const auto current = [&](const Star& star, std::int32_t vertex) {
        return vertex >= 0 && star.owner_ == this && star.vertex_ == vertex &&
               star.revision_ == topology_revision_;
      };
      const Star& star = *collapsed_star;
      if (!current(star, mesh.vertex_slot(operation.removed_vertex_ids.front()))) {
        return TetEditStatus::kRejectedTopology;
      }
      std::vector<std::int32_t> star_sorted = star.cells_;
      if (moved) {
        // The survivor's whole star changes geometry, so all of it is cavity.
        const std::int32_t survivor =
            mesh.vertex_slot(operation.collapse_pairs.front().survivor_vertex_id);
        if (!current(*survivor_star, survivor)) return TetEditStatus::kRejectedTopology;
        star_sorted.insert(star_sorted.end(), survivor_star->cells_.begin(),
                           survivor_star->cells_.end());
      }
      std::vector<std::int32_t> removed_sorted = removed_slots;
      std::sort(removed_sorted.begin(), removed_sorted.end());
      std::sort(star_sorted.begin(), star_sorted.end());
      star_sorted.erase(std::unique(star_sorted.begin(), star_sorted.end()), star_sorted.end());
      if (removed_sorted != star_sorted) return TetEditStatus::kRejectedTopology;
    }
    const TetEditStatus status = mesh.replace_local_cavity(operation, segment_index_);
    if (status != TetEditStatus::kApplied) return status;
    for (std::size_t index = 0; index < removed_slots.size(); ++index) {
      if (!erase(removed_slots[index], removed_cells[index])) {
        return TetEditStatus::kStaleGeneration;
      }
    }
    for (const TetEditCell& cell : operation.replacement_cells) {
      const std::int32_t slot = mesh.cell_slot(cell.id);
      if (!mesh.complex().live(slot) || is_ghost(mesh.tet(slot))) {
        return TetEditStatus::kStaleGeneration;
      }
      LocalCell vertices{};
      std::copy_n(mesh.tet(slot).v, 4, vertices.begin());
      if (!insert_logical(mesh, slot, vertices)) return TetEditStatus::kStaleGeneration;
    }
    return TetEditStatus::kApplied;
  } catch (const std::bad_alloc&) {
    return TetEditStatus::kAllocationFailure;
  }
}

TetEditStatus LocalIncidence::insert_cone(TetMesh& mesh, const TetEditVertex& vertex,
                                          std::span<const std::int32_t> cavity,
                                          std::span<const std::int32_t> removed_vertices,
                                          std::vector<std::uint64_t>& created_cells) {
  try {
    if (mesh_ != &mesh) return TetEditStatus::kRejectedTopology;
    std::vector<LocalCell> removed_cells;
    removed_cells.reserve(cavity.size());
    for (std::int32_t slot : cavity) {
      if (!mesh.complex().live(slot) || is_ghost(mesh.tet(slot))) {
        return TetEditStatus::kRejectedTopology;
      }
      LocalCell vertices{};
      std::copy_n(mesh.tet(slot).v, 4, vertices.begin());
      removed_cells.push_back(vertices);
    }
    for (std::int32_t removed : removed_vertices) {
      if (!mesh.live_vertex(removed)) return TetEditStatus::kRejectedTopology;
    }
    const TetEditStatus status =
        mesh.insert_local_cone(vertex, cavity, removed_vertices, created_cells, segment_index_);
    if (status != TetEditStatus::kApplied) return status;
    for (std::size_t index = 0; index < cavity.size(); ++index) {
      if (!erase(cavity[index], removed_cells[index])) return TetEditStatus::kStaleGeneration;
    }
    for (std::uint64_t id : created_cells) {
      const std::int32_t slot = mesh.cell_slot(id);
      if (!mesh.complex().live(slot) || is_ghost(mesh.tet(slot))) {
        return TetEditStatus::kStaleGeneration;
      }
      LocalCell vertices{};
      std::copy_n(mesh.tet(slot).v, 4, vertices.begin());
      if (!insert_logical(mesh, slot, vertices)) return TetEditStatus::kStaleGeneration;
    }
    return TetEditStatus::kApplied;
  } catch (const std::bad_alloc&) {
    return TetEditStatus::kAllocationFailure;
  }
}

TetEditStatus LocalIncidence::insert_boundary_point(TetMesh& mesh, const TetEditVertex& vertex,
                                                    std::span<const std::int32_t> cavity,
                                                    std::span<const std::size_t> facet_rows,
                                                    std::span<const std::size_t> segment_rows,
                                                    std::vector<std::uint64_t>& created_cells) {
  try {
    if (mesh_ != &mesh) return TetEditStatus::kRejectedTopology;
    std::vector<std::int32_t> removed_slots;
    std::vector<LocalCell> removed_cells;
    removed_slots.reserve(cavity.size());
    removed_cells.reserve(cavity.size());
    for (std::int32_t slot : cavity) {
      if (!mesh.complex().live(slot)) return TetEditStatus::kRejectedTopology;
      if (is_ghost(mesh.tet(slot))) continue;
      LocalCell vertices{};
      std::copy_n(mesh.tet(slot).v, 4, vertices.begin());
      removed_slots.push_back(slot);
      removed_cells.push_back(vertices);
    }
    // The bank rows this insertion rewrites, by their current keys.
    std::vector<std::array<std::uint64_t, 3>> old_facets;
    std::array<std::uint64_t, 2> old_segment{};
    const std::size_t facet_count = mesh.facets_.size();
    const std::size_t segment_count = mesh.segments_.size();
    if (boundary_index_ready_) {
      for (std::size_t row : facet_rows) {
        if (row >= facet_count) return TetEditStatus::kRejectedTopology;
        std::array<std::uint64_t, 3> key = mesh.facets_[row].vertices;
        std::sort(key.begin(), key.end());
        old_facets.push_back(key);
      }
      if (!segment_rows.empty()) {
        if (segment_rows.front() >= segment_count) return TetEditStatus::kRejectedTopology;
        const auto& ends = mesh.segments_[segment_rows.front()].vertices;
        old_segment = {std::min(ends[0], ends[1]), std::max(ends[0], ends[1])};
      }
    }
    const TetEditStatus status = mesh.insert_local_boundary_point(
        vertex, cavity, facet_rows, segment_rows, created_cells, segment_index_);
    if (status != TetEditStatus::kApplied) return status;
    if (boundary_index_ready_) {
      try {
        for (const auto& key : old_facets)
          boundary_index_.facets.erase(key);
        if (!segment_rows.empty()) boundary_index_.segments.erase(old_segment);
        const auto index_facet = [&](std::size_t row) {
          std::array<std::uint64_t, 3> key = mesh.facets_[row].vertices;
          std::sort(key.begin(), key.end());
          boundary_index_.facets[key] = row;
        };
        for (std::size_t row : facet_rows)
          index_facet(row);
        for (std::size_t row = facet_count; row < mesh.facets_.size(); ++row)
          index_facet(row);
        const auto index_segment = [&](std::size_t row) {
          const auto& ends = mesh.segments_[row].vertices;
          boundary_index_.segments[{std::min(ends[0], ends[1]), std::max(ends[0], ends[1])}] = row;
        };
        if (!segment_rows.empty()) index_segment(segment_rows.front());
        for (std::size_t row = segment_count; row < mesh.segments_.size(); ++row) {
          index_segment(row);
        }
      } catch (const std::bad_alloc&) {
        // The bank indexes are a cache: rebuilt by the next boundary edit.
        boundary_index_ready_ = false;
      }
    }
    for (std::size_t index = 0; index < removed_slots.size(); ++index) {
      if (!erase(removed_slots[index], removed_cells[index])) {
        return TetEditStatus::kStaleGeneration;
      }
    }
    for (std::uint64_t id : created_cells) {
      const std::int32_t slot = mesh.cell_slot(id);
      if (!mesh.complex().live(slot) || is_ghost(mesh.tet(slot))) {
        return TetEditStatus::kStaleGeneration;
      }
      LocalCell vertices{};
      std::copy_n(mesh.tet(slot).v, 4, vertices.begin());
      if (!insert_logical(mesh, slot, vertices)) return TetEditStatus::kStaleGeneration;
    }
    return TetEditStatus::kApplied;
  } catch (const std::bad_alloc&) {
    return TetEditStatus::kAllocationFailure;
  }
}

}  // namespace detail

namespace {

struct CellMeasure {
  double minimum_angle = 0.0;
  double minimum_cosine = 1.0;
  double radius_edge_ratio = 0.0;
  double relative_determinant = 0.0;
  double circumradius = std::numeric_limits<double>::infinity();
  double size_target = std::numeric_limits<double>::infinity();
};
struct PreparedRelocationCell {
  std::array<const double*, 4> fixed_points{};
  std::int32_t moved_corner = -1;
  double size_target = std::numeric_limits<double>::infinity();
  geometry::RelocationMetricCache metric_cache;
};
using detail::LocalCell;
using detail::LocalEdgeKey;
using detail::LocalIncidence;
using detail::sorted_local_edge;
using FaceKey = std::array<std::int32_t, 3>;
using LogicalEdgeKey = std::pair<std::uint64_t, std::uint64_t>;
// The constrained segments' edges (looked up, never iterated).
using LogicalEdgeSet = FlatHashSet<LogicalEdgeKey>;
// Validity classes of a measured cell (-1: not measurable).
constexpr std::int8_t kBelowDeterminantFloor = 0;
constexpr std::int8_t kAboveDeterminantFloor = 1;
struct FlipQuality {
  std::int8_t validity_class = -1;
  double primary = -std::numeric_limits<double>::infinity();
  // Circumradius over the cell's size target (0 without a target, +inf for
  // an unrepresentable circumsphere); above 1 the cell is beyond its size.
  double size_excess = 0.0;
};
using QualityVector = std::vector<FlipQuality>;
void sort_quality_vector(QualityVector& quality);

// The single cell score is the worse of the dihedral and radius-edge target
// fractions, 1 when both targets hold. It is resolved downward to multiples of
// kTetScoreQuantum = 2^-20 of the target (an exact power-of-two scaling and
// floor), far coarser than the score's floating evaluation error and far finer
// than any meaningful quality difference. The finite score alphabet is what
// bounds the number of accepted edits; without it a smoothing sequence can
// keep making strictly smaller improvements. Target attainment (score 1) and
// the final per-criterion residual records use the unresolved measures.
// The validity class separates cells below the determinant floor from the
// rest, and such a cell scores 0 whatever its angles and radius-edge ratio:
// the score orders every edit, and a flat cell can have target angles and
// ratio (a cocircular boundary quad split by its diagonal has a finite
// circumsphere), so its removal would otherwise not count as an improvement
// and the vertex phase would skip its star. The size excess is gated
// separately (admissible_size_excess).
FlipQuality quality_from_measure(const CellMeasure& measure, const TetQualityRequest& request) {
  const double angle_score = request.minimum_dihedral_degrees == 0.0 ||
                                     measure.minimum_angle >= request.minimum_dihedral_degrees
                                 ? 1.0
                                 : measure.minimum_angle / request.minimum_dihedral_degrees;
  const double radius_score =
      request.radius_edge_bound == 0.0 || measure.radius_edge_ratio <= request.radius_edge_bound
          ? 1.0
          : request.radius_edge_bound / measure.radius_edge_ratio;
  // cos decreases with the interior angle; the shift keeps the deficit in [0, 1].
  const double upper_score =
      measure.minimum_cosine >= request.upper_angle_cosine
          ? 1.0
          : (1.0 + measure.minimum_cosine) / (1.0 + request.upper_angle_cosine);
  const double unresolved = std::min({angle_score, radius_score, upper_score});
  const std::int8_t validity =
      !(measure.relative_determinant > request.minimum_relative_determinant) ||
              (request.radius_edge_bound == 0.0 && !std::isfinite(measure.radius_edge_ratio)) ||
              (request.minimum_dihedral_degrees == 0.0 && !std::isfinite(measure.minimum_angle))
          ? kBelowDeterminantFloor
          : kAboveDeterminantFloor;
  const double quality_score = validity == kBelowDeterminantFloor
                                   ? 0.0
                                   : std::floor(unresolved / kTetScoreQuantum) * kTetScoreQuantum;
  const double size_excess =
      std::isinf(measure.size_target) ? 0.0 : measure.circumradius / measure.size_target;
  return {validity, quality_score, size_excess};
}

double vertex_size(const TetQualityRequest& request, std::int32_t slot) {
  if (request.slot_sizes == nullptr || slot < 0 ||
      static_cast<std::size_t>(slot) >= request.slot_sizes->size()) {
    return 0.0;
  }
  return (*request.slot_sizes)[static_cast<std::size_t>(slot)];
}
double slots_size_target(const TetQualityRequest& request, const std::int32_t* slots) {
  return cell_size_target({vertex_size(request, slots[0]), vertex_size(request, slots[1]),
                           vertex_size(request, slots[2]), vertex_size(request, slots[3])});
}

// Measures an exactly positive cell. A positive cell whose circumsphere is not
// representable in floating point (the circumcenter solve meets a zero pivot,
// as for a rounded cocircular sliver) has a radius-edge ratio above every
// representable bound, so it is measured as +inf (score 0) rather than refused;
// the exact orientation keeps its validity beyond doubt.
bool measure_cell(const TetMesh& mesh, const std::array<const double*, 4>& points,
                  double size_target, CellMeasure& result, double upper_cosine = -1.0) {
  if (orient3d(points[0], points[1], points[2], points[3]) <= 0) return false;
  std::array<std::array<double, 3>, 4> physical{};
  std::array<const double*, 4> measured = points;
  if (mesh.metric_active()) {
    for (int corner = 0; corner < 4; ++corner) {
      const std::array<double, 3> delta{points[corner][0] - points[0][0],
                                        points[corner][1] - points[0][1],
                                        points[corner][2] - points[0][2]};
      physical[corner] = mesh.metric_transform(delta);
      measured[corner] = physical[corner].data();
    }
  }
  geometry::TetrahedronShape shape;
  if (geometry::tetrahedron_shape(measured.data(), shape)) {
    result.radius_edge_ratio = shape.radius_edge_ratio;
    result.circumradius = shape.circumradius;
  } else {
    result.radius_edge_ratio = std::numeric_limits<double>::infinity();
    result.circumradius = std::numeric_limits<double>::infinity();
  }
  result.size_target = size_target;
  result.minimum_angle = geometry::minimum_dihedral_degrees(
      measured.data(), upper_cosine > -1.0 ? &result.minimum_cosine : nullptr);
  result.relative_determinant = geometry::relative_determinant(measured.data());
  return std::isfinite(result.minimum_angle) && std::isfinite(result.relative_determinant);
}
bool measure_relocated_cell(const std::array<const double*, 4>& points,
                            const geometry::RelocationMetricCache& metric_cache, double size_target,
                            CellMeasure& result, double upper_cosine) {
  if (orient3d(points[0], points[1], points[2], points[3]) <= 0) return false;
  geometry::TetrahedronShape shape;
  if (geometry::relocation_tetrahedron_shape(points.data(), metric_cache, shape)) {
    result.radius_edge_ratio = shape.radius_edge_ratio;
    result.circumradius = shape.circumradius;
  } else {
    result.radius_edge_ratio = std::numeric_limits<double>::infinity();
    result.circumradius = std::numeric_limits<double>::infinity();
  }
  result.size_target = size_target;
  result.minimum_angle = geometry::relocation_minimum_dihedral_degrees(
      points.data(), metric_cache, upper_cosine > -1.0 ? &result.minimum_cosine : nullptr);
  result.relative_determinant =
      geometry::relocation_relative_determinant(points.data(), metric_cache);
  return std::isfinite(result.minimum_angle) && std::isfinite(result.relative_determinant);
}

bool cell_measure(const TetMesh& mesh, const Tetrahedron& tet, const TetQualityRequest& request,
                  CellMeasure& result) {
  std::array<const double*, 4> points{};
  for (int corner = 0; corner < 4; ++corner) {
    points[corner] = mesh.point(tet.v[corner]);
    if (points[corner] == nullptr) return false;
  }
  return measure_cell(mesh, points, slots_size_target(request, tet.v), result,
                      request.upper_angle_cosine);
}

bool interior_quality(const TetMesh& mesh, std::span<const std::int32_t> star,
                      const TetQualityRequest& request, QualityVector& quality) {
  quality.clear();
  quality.reserve(star.size());
  for (std::int32_t slot : star) {
    CellMeasure measure;
    if (!cell_measure(mesh, mesh.tet(slot), request, measure)) return false;
    quality.push_back(quality_from_measure(measure, request));
  }
  sort_quality_vector(quality);
  return !quality.empty();
}

bool collapsed_quality(const TetMesh& mesh, std::span<const std::int32_t> star,
                       std::int32_t removed, std::int32_t survivor,
                       const TetQualityRequest& request, QualityVector& quality,
                       std::vector<TetEditCell>& replacement_cells) {
  quality.clear();
  quality.reserve(star.size());
  replacement_cells.clear();
  for (std::int32_t slot : star) {
    const Tetrahedron& old = mesh.tet(slot);
    int removed_corner = -1;
    bool contains_survivor = false;
    for (int corner = 0; corner < 4; ++corner) {
      if (old.v[corner] == removed) removed_corner = corner;
      if (old.v[corner] == survivor) contains_survivor = true;
    }
    if (removed_corner < 0) return false;
    if (contains_survivor) continue;

    LocalCell local{};
    TetEditCell candidate;
    candidate.id = 0;
    candidate.region = mesh.complex().region(slot);
    candidate.ancestor_cell_ids.push_back(mesh.cell_id(slot));
    for (int corner = 0; corner < 4; ++corner) {
      const std::int32_t vertex = old.v[corner] == removed ? survivor : old.v[corner];
      local[corner] = vertex;
      candidate.vertices[corner] = mesh.vertex_id(vertex);
      const std::int32_t source = mesh.complex().constraint(slot, corner);
      if (corner == removed_corner) {
        candidate.facet_sources[corner] = source;
      } else if (source != kNoConstraint) {
        return false;
      }
    }
    if (!mesh.positive(local.data())) return false;
    std::array<const double*, 4> points{};
    for (int corner = 0; corner < 4; ++corner) {
      points[corner] = mesh.point(local[corner]);
      if (points[corner] == nullptr) return false;
    }
    CellMeasure measure;
    if (!measure_cell(mesh, points, slots_size_target(request, local.data()), measure,
                      request.upper_angle_cosine)) {
      return false;
    }
    quality.push_back(quality_from_measure(measure, request));
    replacement_cells.push_back(candidate);
  }
  sort_quality_vector(quality);
  return !replacement_cells.empty() && quality.size() == replacement_cells.size();
}

bool prepare_relocation_plan(const TetMesh& mesh, std::span<const std::int32_t> star,
                             std::int32_t moved, std::int32_t first_probe,
                             const TetQualityRequest& request,
                             std::vector<PreparedRelocationCell>& plan) {
  plan.clear();
  if (star.empty()) return false;
  plan.reserve(star.size());
  for (std::int32_t slot : star) {
    const Tetrahedron& tet = mesh.tet(slot);
    plan.emplace_back();
    PreparedRelocationCell& cell = plan.back();
    for (int corner = 0; corner < 4; ++corner) {
      if (tet.v[corner] == moved) {
        if (cell.moved_corner >= 0) return false;
        cell.moved_corner = corner;
      }
      cell.fixed_points[static_cast<std::size_t>(corner)] = mesh.point(tet.v[corner]);
      if (cell.fixed_points[static_cast<std::size_t>(corner)] == nullptr) {
        return false;
      }
    }
    // A relocated vertex keeps its own size target.
    cell.size_target = slots_size_target(request, tet.v);
    if (cell.moved_corner < 0 ||
        (!mesh.metric_active() &&
         !geometry::prepare_relocation_metric_cache(cell.fixed_points.data(), cell.moved_corner,
                                                    cell.metric_cache))) {
      return false;
    }
    // A known violating cell is the most likely to reject a trial. Passing
    // trials still measure the whole star and sort its scores before use.
    if (slot == first_probe && &cell != plan.data()) std::swap(plan.front(), cell);
  }
  return true;
}

bool admissible_cell(const FlipQuality& quality, double size_excess_bound) noexcept;

// Scores the star with `candidate` in place of its moved vertex. Stops at the
// first cell that is not measurable, not admissible under `size_excess_bound`
// or scores below `score_floor`: no relocation creating such a cell can be
// accepted against a sorted vector that starts at `score_floor`.
bool relocated_quality(const TetMesh& mesh, std::span<const PreparedRelocationCell> plan,
                       const double* candidate, const TetQualityRequest& request,
                       double score_floor, double size_excess_bound, QualityVector& quality) {
  quality.clear();
  quality.reserve(plan.size());
  if (plan.empty()) return false;
  for (const PreparedRelocationCell& cell : plan) {
    std::array<const double*, 4> points = cell.fixed_points;
    points[static_cast<std::size_t>(cell.moved_corner)] = candidate;
    CellMeasure measure;
    if (!(mesh.metric_active()
              ? measure_cell(mesh, points, cell.size_target, measure, request.upper_angle_cosine)
              : measure_relocated_cell(points, cell.metric_cache, cell.size_target, measure,
                                       request.upper_angle_cosine))) {
      return false;
    }
    const FlipQuality quality_of_cell = quality_from_measure(measure, request);
    if (quality_of_cell.primary < score_floor ||
        !admissible_cell(quality_of_cell, size_excess_bound)) {
      return false;
    }
    quality.push_back(quality_of_cell);
  }
  sort_quality_vector(quality);
  return true;
}

FaceKey sorted_face_key(const std::int32_t* vertices) {
  FaceKey key{vertices[0], vertices[1], vertices[2]};
  std::sort(key.begin(), key.end());
  return key;
}

LogicalEdgeKey sorted_logical_edge(std::uint64_t first, std::uint64_t second) {
  if (second < first) std::swap(first, second);
  return {first, second};
}
bool make_positive_cell(const TetMesh& mesh, LocalCell& cell) {
  if (mesh.positive(cell.data())) return true;
  std::swap(cell[0], cell[1]);
  return mesh.positive(cell.data());
}

FlipQuality local_flip_quality(const TetMesh& mesh, const LocalCell& vertices,
                               const TetQualityRequest& request) {
  std::array<const double*, 4> points{};
  for (int corner = 0; corner < 4; ++corner) {
    if (!mesh.live_vertex(vertices[static_cast<std::size_t>(corner)])) return {};
    points[static_cast<std::size_t>(corner)] =
        mesh.point(vertices[static_cast<std::size_t>(corner)]);
  }
  CellMeasure measure;
  if (!measure_cell(mesh, points, slots_size_target(request, vertices.data()), measure,
                    request.upper_angle_cosine) ||
      measure.relative_determinant < 0.0) {
    return {};
  }
  return quality_from_measure(measure, request);
}

bool flip_quality_less(const FlipQuality& first, const FlipQuality& second) {
  return first.primary < second.primary;
}

void sort_quality_vector(QualityVector& quality) {
  std::sort(quality.begin(), quality.end(), flip_quality_less);
}

// Strict order on worst-first sorted score vectors: at the first unequal
// position the smaller score is worse, and a vector that ends first is padded
// with +inf. Equivalently, at the smallest score whose multiplicity differs,
// the multiset holding more copies is worse. Adding the same unchanged cells to
// both sides never changes that score or the multiplicity comparison, so an
// edit that improves its affected cells improves the sorted score vector of the
// whole mesh. std::lexicographical_compare is not this order: it ranks a proper
// prefix below its extension and would accept edits that only add cells.
bool quality_vector_less(std::span<const FlipQuality> worse, std::span<const FlipQuality> better) {
  const std::size_t common = std::min(worse.size(), better.size());
  for (std::size_t index = 0; index < common; ++index) {
    if (flip_quality_less(worse[index], better[index])) return true;
    if (flip_quality_less(better[index], worse[index])) return false;
  }
  return worse.size() > better.size();
}

// Cells whose replacement takes precedence over the size field: below the
// determinant floor, or with score 0 (a ratio beyond 2^20 times its target,
// including unrepresentable circumspheres).
bool degenerate_cell(const FlipQuality& quality) noexcept {
  return quality.validity_class == kBelowDeterminantFloor || quality.primary <= 0.0;
}

// Largest size excess a cell created by an edit replacing `before` may have.
// The size field binds improvement relative to the cells an edit removes: an
// edit never creates a cell beyond its target where the removed cells were all
// within theirs (bound 1), and where refinement left cells beyond size (fixed
// boundary, refused or separation-guarded insertions) it may not exceed the
// worst excess it removes, so the mesh's largest excess never grows. An edit
// that removes a degenerate cell is not size-bound: repairing degeneracy takes
// precedence. The determinant floor binds every edit (admissible_cell).
double admissible_size_excess(std::span<const FlipQuality> before,
                              const TetQualityRequest& request) {
  if (request.absolute_size_limit) return 1.0;
  double bound = 1.0;
  for (const FlipQuality& quality : before) {
    if (degenerate_cell(quality)) return std::numeric_limits<double>::infinity();
    bound = std::max(bound, quality.size_excess);
  }
  return bound;
}
bool admissible_cell(const FlipQuality& quality, double size_excess_bound) noexcept {
  return quality.validity_class == kAboveDeterminantFloor &&
         quality.size_excess <= size_excess_bound;
}

// The residual measure every accepted edit strictly lowers, lexicographically:
// (B, -m, c, D, N), B the cells below the determinant floor, m the lowest
// score among the cells above it (the mesh minimum, `minimum_score`; 1 when
// all meet the target), c the cells scoring m, D the total score deficit
// sum(1 - min(s, 1)) of the cells above the floor, N the cell count. Over
// the affected cells (all replacements admissible, so above the floor, and
// none worse than the worst cell they replace, since the edit also improves
// the worst-first order): an edit removing a below-floor cell lowers B; one
// whose affected cells include the mesh minimum and leave fewer cells at it
// raises m or lowers c; any other edit leaves (B, m, c) and must lower D, or
// keep D and lower N. Scores are multiples of kTetScoreQuantum q = 2^-20 in
// [0, 1], so each deficit is an exact multiple of q, the sums (below 2^33
// terms) are exact in binary64, and a lowered D drops by at least q. The
// worst-first order alone (quality_vector_less) admits, anywhere in the mesh,
// an edit replacing one poor cell by many slightly better ones; on a hostile
// boundary insertions and collapses then traded such cells back and forth
// for tens of thousands of edits. The residual keeps that freedom only for
// the mesh's worst cells (a cone clearing a fold may raise D) and requires
// every other edit to lower D.
bool reduces_residual(std::span<const FlipQuality> before, std::span<const FlipQuality> after,
                      double minimum_score) {
  std::size_t before_at_minimum = 0;
  double before_deficit = 0.0;
  for (const FlipQuality& quality : before) {
    if (quality.validity_class == kBelowDeterminantFloor) return true;
    if (quality.primary == minimum_score) ++before_at_minimum;
    before_deficit += 1.0 - std::min(quality.primary, 1.0);
  }
  std::size_t after_at_minimum = 0;
  double after_deficit = 0.0;
  for (const FlipQuality& quality : after) {
    if (quality.primary == minimum_score) ++after_at_minimum;
    after_deficit += 1.0 - std::min(quality.primary, 1.0);
  }
  if (minimum_score < 1.0 && after_at_minimum < before_at_minimum) return true;
  if (after_deficit != before_deficit) return after_deficit < before_deficit;
  return after.size() < before.size();
}

// The single acceptance rule for every topology and vertex edit: all
// replacement cells are admissible under `size_excess_bound`, the affected
// cells' sorted score vector strictly increases in quality_vector_less, and
// the residual measure strictly decreases (reduces_residual) for the mesh
// minimum `minimum_score`.
bool improves_quality_vector(std::span<const FlipQuality> before,
                             std::span<const FlipQuality> after, double size_excess_bound,
                             double minimum_score) {
  if (before.empty() || after.empty()) return false;
  if (std::any_of(after.begin(), after.end(), [&](const FlipQuality& quality) {
        return !admissible_cell(quality, size_excess_bound);
      })) {
    return false;
  }
  return quality_vector_less(before, after) && reduces_residual(before, after, minimum_score);
}
// Local edits: the gates admissible for the edit (above).
bool improves_quality_vector(std::span<const FlipQuality> before,
                             std::span<const FlipQuality> after, const TetQualityRequest& request) {
  return improves_quality_vector(before, after, admissible_size_excess(before, request),
                                 request.minimum_score);
}

// A relocation is continuous: an arbitrarily small move can carry a score
// across a grid line, so relocations accepted on any strict improvement could
// step through the score alphabet one quantum at a time while the geometry
// barely changes. A relocation must instead make sufficient progress toward
// the target: at the first position k where the star's worst-first sorted
// scores before and after differ, the after score must be larger and either
// meet the target (1) or close at least kRelocationGapFraction of the
// remaining gap 1 - s_k, rounded up to a whole quantum. Earlier positions are
// unchanged and position k rises, so the sorted vector strictly increases in
// quality_vector_less (the star's worst-first sorted score never drops) and an
// accepted relocation is accepted by the general rule too. For k = 0 (the
// usual case) the star's worst score s gains at least max(quantum,
// kRelocationGapFraction * (1 - s)): its gap shrinks geometrically, by the
// factor 1 - kRelocationGapFraction per accepted relocation, so it reaches
// the target after O(log(gap / quantum)) such relocations instead of up to
// gap / quantum.
constexpr double kRelocationGapFraction = 0x1p-3;
bool relocation_makes_progress(std::span<const FlipQuality> before,
                               std::span<const FlipQuality> after) {
  if (before.size() != after.size()) return false;
  for (std::size_t index = 0; index < before.size(); ++index) {
    const double score = before[index].primary;
    const double moved = after[index].primary;
    if (moved == score) continue;
    if (moved < score) return false;
    if (moved >= 1.0) return true;
    const double gain =
        std::ceil(kRelocationGapFraction * (1.0 - score) / kTetScoreQuantum) * kTetScoreQuantum;
    return moved >= score + gain;
  }
  return false;
}

// Improvement's targets are the score and the determinant floor; the size
// field constrains its edits but is not one of its targets.
bool cell_quality_meets_target(const FlipQuality& quality) noexcept {
  return quality.validity_class == kAboveDeterminantFloor && quality.primary >= 1.0;
}
bool quality_vector_meets_target(std::span<const FlipQuality> quality) {
  return !quality.empty() && std::all_of(quality.begin(), quality.end(), cell_quality_meets_target);
}

bool quality_vector_for_cells(const TetMesh& mesh, std::span<const LocalCell> cells,
                              const TetQualityRequest& request, QualityVector& quality) {
  quality.clear();
  quality.reserve(cells.size());
  for (const LocalCell& cell : cells) {
    const FlipQuality measure = local_flip_quality(mesh, cell, request);
    if (measure.validity_class < 0) return false;
    quality.push_back(measure);
  }
  sort_quality_vector(quality);
  return !quality.empty();
}

// True when the cell `points` (identity metric) clearly meets the score
// targets and the determinant floor, so its local_flip_quality meets the
// target (cell_quality_meets_target): orientation positive by the floating
// stage of orient3d; with 6 V = D from the edge vectors a, b, c of corner 0
// and D^2 above 1e-8 |a|^2 |b|^2 |c|^2 (every binary64 term within a relative
// 1e-9 of its value), circumradius R^2 = |N|^2 / (4 D^2),
// N = |a|^2 (b x c) + |b|^2 (c x a) + |c|^2 (a x b), at most the radius-edge
// bound times the shortest edge; every dihedral angle within [target,
// 180 - target] by sin^2 theta_ij = D^2 |e_ij|^2 / (|n_k|^2 |n_l|^2) (face
// normals n_k opposite corner k); and |D| above the relative determinant
// floor times the largest product of three edges at a corner. Every limit
// keeps a relative margin of 1e-6. A radius-edge ratio at most B bounds every
// face angle phi by sin phi >= 1 / (2 B) (law of sines, R at least the face's
// circumradius), so the face normals are well conditioned. Without a
// radius-edge bound the screen decides nothing. `sine_squared` is the squared
// sine of the dihedral target.
bool clearly_meets_targets(const std::array<const double*, 4>& p, const TetQualityRequest& request,
                           double sine_squared) noexcept {
  const double bound = request.radius_edge_bound;
  if (!(bound > 0.0)) return false;
  const double* o = p[0];
  double edges[3][3];
  double lengths[3];
  for (int row = 0; row < 3; ++row) {
    for (int axis = 0; axis < 3; ++axis)
      edges[row][axis] = p[row + 1][axis] - o[axis];
    lengths[row] = edges[row][0] * edges[row][0] + edges[row][1] * edges[row][1] +
                   edges[row][2] * edges[row][2];
  }
  const auto cross = [](const double* u, const double* v, double* out) {
    out[0] = u[1] * v[2] - u[2] * v[1];
    out[1] = u[2] * v[0] - u[0] * v[2];
    out[2] = u[0] * v[1] - u[1] * v[0];
  };
  double bc[3], ca[3], ab[3];
  cross(edges[1], edges[2], bc);
  cross(edges[2], edges[0], ca);
  cross(edges[0], edges[1], ab);
  const double det = edges[0][0] * bc[0] + edges[0][1] * bc[1] + edges[0][2] * bc[2];
  // orient3d is positive for a negative D here (the negated Shewchuk
  // determinant of (p0 - p3, p1 - p3, p2 - p3)); its floating stage decides.
  {
    const double* d = p[3];
    const double adx = p[0][0] - d[0], bdx = p[1][0] - d[0], cdx = p[2][0] - d[0];
    const double ady = p[0][1] - d[1], bdy = p[1][1] - d[1], cdy = p[2][1] - d[1];
    const double adz = p[0][2] - d[2], bdz = p[1][2] - d[2], cdz = p[2][2] - d[2];
    const double bdxcdy = bdx * cdy, cdxbdy = cdx * bdy;
    const double cdxady = cdx * ady, adxcdy = adx * cdy;
    const double adxbdy = adx * bdy, bdxady = bdx * ady;
    const double shewchuk =
        adz * (bdxcdy - cdxbdy) + bdz * (cdxady - adxcdy) + cdz * (adxbdy - bdxady);
    const double permanent = (std::fabs(bdxcdy) + std::fabs(cdxbdy)) * std::fabs(adz) +
                             (std::fabs(cdxady) + std::fabs(adxcdy)) * std::fabs(bdz) +
                             (std::fabs(adxbdy) + std::fabs(bdxady)) * std::fabs(cdz);
    constexpr double kEpsilon = 0x1p-53;
    if (!(-shewchuk > (7.0 + 56.0 * kEpsilon) * kEpsilon * permanent)) return false;
  }
  const double det_squared = det * det;
  if (!(det_squared > 1e-8 * (lengths[0] * lengths[1] * lengths[2])) ||
      !std::isfinite(det_squared)) {
    return false;
  }
  constexpr double kMargin = 1.0 - 1e-6;
  double squared[4][4]{};
  double shortest = std::numeric_limits<double>::infinity();
  for (int first = 0; first < 4; ++first) {
    for (int second = first + 1; second < 4; ++second) {
      double length = 0.0;
      for (int axis = 0; axis < 3; ++axis) {
        const double delta = p[first][axis] - p[second][axis];
        length += delta * delta;
      }
      squared[first][second] = squared[second][first] = length;
      shortest = std::min(shortest, length);
    }
  }
  double numerator = 0.0;
  for (int axis = 0; axis < 3; ++axis) {
    const double component = lengths[0] * bc[axis] + lengths[1] * ca[axis] + lengths[2] * ab[axis];
    numerator += component * component;
  }
  if (!(numerator <= 4.0 * det_squared * (bound * bound) * shortest * kMargin)) return false;
  const double floor = request.minimum_relative_determinant;
  double largest_product = 0.0;
  for (int origin = 0; origin < 4; ++origin) {
    double product = 1.0;
    for (int other = 0; other < 4; ++other) {
      if (other != origin) product *= squared[origin][other];
    }
    largest_product = std::max(largest_product, product);
  }
  if (!(det_squared * kMargin > floor * floor * largest_product)) return false;
  const double upper_cosine = request.upper_angle_cosine;
  if (request.minimum_dihedral_degrees == 0.0 && upper_cosine == -1.0) return true;
  double normals[4][3];
  double normal_squared[4];
  for (int opposite = 0; opposite < 4; ++opposite) {
    const double* m = p[static_cast<std::size_t>((opposite + 1) & 3)];
    const double* l = p[static_cast<std::size_t>((opposite + 2) & 3)];
    const double* n = p[static_cast<std::size_t>((opposite + 3) & 3)];
    const double u[3]{l[0] - m[0], l[1] - m[1], l[2] - m[2]};
    const double v[3]{n[0] - m[0], n[1] - m[1], n[2] - m[2]};
    double* normal = normals[opposite];
    cross(u, v, normal);
    normal_squared[opposite] =
        normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
  }
  for (int first = 0; first < 4; ++first) {
    for (int second = first + 1; second < 4; ++second) {
      int others[2]{};
      for (int corner = 0, count = 0; corner < 4; ++corner) {
        if (corner != first && corner != second) others[count++] = corner;
      }
      const double normal_product = normal_squared[others[0]] * normal_squared[others[1]];
      if (!(det_squared * squared[first][second] * kMargin > sine_squared * normal_product)) {
        return false;
      }
      if (upper_cosine > -1.0) {
        if (!(normal_product > 0.0) || !std::isfinite(normal_product)) return false;
        // Cyclic face normals have alternate orientation. For outward normals,
        // dot / sqrt(normal_product) = -cos(theta), so cos(theta) >= upper_cosine
        // with a conservative additive cosine margin of 1e-6 (including at 90 deg
        // and for acute upper bounds).
        const auto* a = normals[others[0]];
        const auto* b = normals[others[1]];
        const double dot =
            (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) * ((others[0] + others[1]) % 2 ? -1.0 : 1.0);
        if (!std::isfinite(dot)) return false;
        const double target = upper_cosine + 1e-6;
        if (target >= 1.0) return false;
        if (target >= 0.0) {
          if (!(dot < 0.0 && dot * dot > target * target * normal_product)) return false;
        } else {
          if (dot > 0.0 && !(dot * dot < target * target * normal_product)) return false;
        }
      }
    }
  }
  return true;
}

// Validity class of a cell whose local_flip_quality is not yet taken.
constexpr std::int8_t kUnmeasured = -2;

// The current local_flip_quality of every live cell by slot. improve_mesh
// measures a cell when it is created or moved, unless clearly_meets_targets
// decides it meets the target: then the measurement is taken when an edit
// first reads it, and is the same.
class CellQualities {
 public:
  CellQualities(const TetMesh& mesh, const TetQualityRequest& request)
      : mesh_(&mesh), request_(&request) {}

  std::size_t size() const noexcept { return values_.size(); }
  void assign(std::size_t count) { values_.assign(count, FlipQuality{}); }
  void resize(std::size_t count) { values_.resize(count); }
  void set(std::size_t slot, const FlipQuality& quality) { values_[slot] = quality; }
  void defer(std::size_t slot) {
    values_[slot] = FlipQuality{};
    values_[slot].validity_class = kUnmeasured;
  }
  const FlipQuality& operator[](std::size_t slot) const {
    FlipQuality& value = values_[slot];
    if (value.validity_class == kUnmeasured) {
      LocalCell vertices{};
      std::copy_n(mesh_->tet(static_cast<std::int32_t>(slot)).v, 4, vertices.begin());
      value = local_flip_quality(*mesh_, vertices, *request_);
    }
    return value;
  }

 private:
  const TetMesh* mesh_;
  const TetQualityRequest* request_;
  mutable std::vector<FlipQuality> values_;
};

// Sorted score vector of live cells, read from `cell_quality` (improve_mesh
// measures each cell when it is created or moved and keeps the measurement
// until then).
bool quality_vector_for_slots(const TetMesh& mesh, std::span<const std::int32_t> cell_slots,
                              const CellQualities& cell_quality, QualityVector& quality) {
  quality.clear();
  quality.reserve(cell_slots.size());
  for (std::int32_t slot : cell_slots) {
    if (!mesh.complex().live(slot) || is_ghost(mesh.tet(slot)) ||
        static_cast<std::size_t>(slot) >= cell_quality.size()) {
      return false;
    }
    const FlipQuality& measure = cell_quality[static_cast<std::size_t>(slot)];
    if (measure.validity_class < 0) return false;
    quality.push_back(measure);
  }
  sort_quality_vector(quality);
  return !quality.empty();
}

struct EdgeRemovalScratch {
  std::vector<std::int32_t> removed_slots;
  std::vector<std::int32_t> ring;
  std::vector<LocalCell> replacement_cells;
  std::vector<std::size_t> quality_offsets;
  std::vector<std::int32_t> choices;
  std::vector<FlipQuality> best_quality;
  std::vector<FlipQuality> candidate_quality;
  std::vector<std::pair<std::size_t, std::size_t>> pending;
  std::vector<LocalEdgeKey> ring_edges;
  // Per ring vertex pair (i, j): -1 not yet tested, else whether the edge
  // exists outside the ring's cells.
  std::vector<std::int8_t> exterior_edges;
  std::array<FlipQuality, 2> triangle_quality{};
  QualityVector before_quality;
  QualityVector reconstructed_quality;
};

struct RingStorage {
  std::size_t count, table, replacements, scores;
  template <class F>
  void each(EdgeRemovalScratch& s, F operation) const {
    operation(s.removed_slots, count);
    operation(s.ring, count);
    operation(s.quality_offsets, table);
    operation(s.choices, table);
    operation(s.exterior_edges, table);
    operation(s.best_quality, scores);
    operation(s.candidate_quality, replacements);
    operation(s.replacement_cells, replacements);
    operation(s.pending, count);
    operation(s.ring_edges, count);
    operation(s.before_quality, count);
    operation(s.reconstructed_quality, replacements);
  }
};

bool ring_storage(std::size_t r, RingStorage& shape) {
  constexpr auto maximum = std::numeric_limits<std::size_t>::max();
  if (r < 3 || r > maximum / r || r - 1 > std::numeric_limits<std::int32_t>::max()) return false;
  std::size_t a = r, b = r - 1, c = r - 2;
  if (a % 3 == 0)
    a /= 3;
  else if (b % 3 == 0)
    b /= 3;
  else
    c /= 3;
  if (a * b > maximum / c) return false;
  shape = {r, r * r, 2 * (r - 2), a * b * c};
  return true;
}

bool ring_peak(const RingStorage& shape, EdgeRemovalScratch& scratch, std::uint64_t& peak) {
  constexpr auto maximum = std::numeric_limits<std::uint64_t>::max();
  std::uint64_t live = sizeof(EdgeRemovalScratch);
  bool overflow = false;
  shape.each(scratch, [&](const auto& bank, std::size_t size) {
    const auto width = sizeof(typename std::decay_t<decltype(bank)>::value_type);
    if (size > bank.max_size() || bank.capacity() > (maximum - live) / width)
      overflow = true;
    else
      live += bank.capacity() * width;
  });
  peak = live;
  shape.each(scratch, [&](const auto& bank, std::size_t size) {
    if (overflow || size <= bank.capacity()) return;
    const auto width = sizeof(typename std::decay_t<decltype(bank)>::value_type);
    if (size > (maximum - live) / width) {
      overflow = true;
      return;
    }
    // reserve runs in this order, retaining the old allocation until the new one exists.
    peak = std::max(peak, live + size * width);
    live += (size - bank.capacity()) * width;
  });
  return !overflow;
}

struct ReconnectionScratch {
  std::vector<std::int32_t> removed_sorted;
  std::vector<std::uint64_t> removed_ids;
  std::vector<std::pair<FaceKey, std::int32_t>> boundary_sources;
};

bool even_vertex_order(const int32_t* cell, const std::array<std::int32_t, 4>& order) {
  std::array<int, 4> positions{};
  for (int row = 0; row < 4; ++row) {
    int position = -1;
    for (int corner = 0; corner < 4; ++corner) {
      if (cell[corner] == order[static_cast<std::size_t>(row)]) {
        position = corner;
        break;
      }
    }
    positions[static_cast<std::size_t>(row)] = position;
    if (position < 0) return false;
  }
  int inversions = 0;
  for (int first = 0; first < 4; ++first) {
    for (int second = first + 1; second < 4; ++second) {
      inversions +=
          positions[static_cast<std::size_t>(first)] > positions[static_cast<std::size_t>(second)]
              ? 1
              : 0;
    }
  }
  return inversions % 2 == 0;
}

bool collect_edge_ring(const TetMesh& mesh, std::int32_t start, std::int32_t first,
                       std::int32_t second, std::vector<std::int32_t>& cell_slots,
                       std::vector<std::int32_t>& ring, std::size_t limit) {
  cell_slots.clear();
  ring.clear();
  const TetrahedralComplex& complex = mesh.complex();
  if (first < 0 || second < 0 || first == second || !complex.live(start) ||
      is_ghost(mesh.tet(start)) || vertex_slot(mesh.tet(start), first) < 0 ||
      vertex_slot(mesh.tet(start), second) < 0) {
    return false;
  }
  const std::int32_t initial = start;
  std::int32_t entry = -1;
  for (;;) {
    if (!complex.live(start) || is_ghost(mesh.tet(start))) {
      return false;
    }
    const Tetrahedron& current = mesh.tet(start);
    std::int32_t other_slots[2] = {-1, -1};
    int other_count = 0;
    for (int slot = 0; slot < 4; ++slot) {
      if (current.v[slot] != first && current.v[slot] != second) {
        if (other_count == 2) {
          return false;
        }
        other_slots[other_count++] = slot;
      }
    }
    if (other_count != 2) {
      return false;
    }
    std::int32_t ring_first = current.v[other_slots[0]];
    std::int32_t ring_second = current.v[other_slots[1]];
    if (!even_vertex_order(current.v, {first, second, ring_first, ring_second})) {
      std::swap(ring_first, ring_second);
    }
    if (entry >= 0 && ring_first != entry) {
      return false;
    }
    const int first_slot = vertex_slot(current, ring_first);
    const int second_slot = vertex_slot(current, ring_second);
    const std::int32_t first_constraint =
        first_slot < 0 ? kNoConstraint : complex.constraint(start, first_slot);
    const std::int32_t second_constraint =
        second_slot < 0 ? kNoConstraint : complex.constraint(start, second_slot);
    if (first_slot < 0 || second_slot < 0 || first_constraint != kNoConstraint ||
        second_constraint != kNoConstraint) {
      return false;
    }
    if (ring.size() == limit) return false;
    cell_slots.push_back(start);
    ring.push_back(ring_first);
    const std::int32_t next = current.n[first_slot];
    if (next == initial) break;
    if (!complex.live(next) || is_ghost(mesh.tet(next)) ||
        std::find(cell_slots.begin(), cell_slots.end(), next) != cell_slots.end()) {
      return false;
    }
    entry = ring_second;
    start = next;
  }
  const bool closed_ring = ring.size() >= 3 && ring.size() == cell_slots.size();
  return closed_ring;
}

bool collect_boundary_neighbors(const TetMesh& mesh, std::span<const std::int32_t> removed_slots,
                                std::span<const std::int32_t> removed_sorted,
                                std::vector<std::uint64_t>& neighbor_ids) {
  neighbor_ids.clear();
  const TetrahedralComplex& complex = mesh.complex();
  for (std::int32_t slot : removed_slots) {
    if (!complex.live(slot) || is_ghost(mesh.tet(slot))) return false;
    for (std::int32_t neighbor : mesh.tet(slot).n) {
      if (std::binary_search(removed_sorted.begin(), removed_sorted.end(), neighbor) ||
          !complex.live(neighbor) || is_ghost(mesh.tet(neighbor))) {
        continue;
      }
      neighbor_ids.push_back(mesh.cell_id(neighbor));
    }
  }
  std::sort(neighbor_ids.begin(), neighbor_ids.end());
  neighbor_ids.erase(std::unique(neighbor_ids.begin(), neighbor_ids.end()), neighbor_ids.end());
  return true;
}

TetEditStatus prepare_quality_reconnection(const TetMesh& mesh,
                                           std::span<const std::int32_t> removed_slots,
                                           std::span<const LocalCell> local_cells,
                                           std::uint64_t first_cell_id, TetEditKind kind,
                                           TetEdit& operation,
                                           std::vector<std::uint64_t>& boundary_neighbors,
                                           ReconnectionScratch& scratch) {
  if (removed_slots.empty() || local_cells.empty() ||
      local_cells.size() > std::numeric_limits<std::uint64_t>::max() - first_cell_id) {
    return TetEditStatus::kIndexOverflow;
  }
  const TetrahedralComplex& complex = mesh.complex();
  scratch.removed_sorted.clear();
  scratch.removed_sorted.reserve(removed_slots.size());
  scratch.removed_ids.clear();
  scratch.removed_ids.reserve(removed_slots.size());
  scratch.boundary_sources.clear();
  std::int32_t region = kNoRegion;
  bool first_region = true;
  for (std::int32_t slot : removed_slots) {
    if (!complex.live(slot) || is_ghost(mesh.tet(slot))) {
      return TetEditStatus::kRejectedTopology;
    }
    const std::int32_t current_region = complex.region(slot);
    if (first_region) {
      region = current_region;
      first_region = false;
    } else if (region != current_region) {
      return TetEditStatus::kRejectedTopology;
    }
    scratch.removed_sorted.push_back(slot);
    scratch.removed_ids.push_back(mesh.cell_id(slot));
  }
  std::sort(scratch.removed_sorted.begin(), scratch.removed_sorted.end());
  if (std::adjacent_find(scratch.removed_sorted.begin(), scratch.removed_sorted.end()) !=
      scratch.removed_sorted.end()) {
    return TetEditStatus::kRejectedTopology;
  }
  std::sort(scratch.removed_ids.begin(), scratch.removed_ids.end());
  for (std::int32_t slot : removed_slots) {
    const Tetrahedron& tet = mesh.tet(slot);
    for (int facet = 0; facet < 4; ++facet) {
      const std::int32_t neighbor = tet.n[facet];
      const std::int32_t source = complex.constraint(slot, facet);
      if (std::binary_search(scratch.removed_sorted.begin(), scratch.removed_sorted.end(),
                             neighbor)) {
        if (source != kNoConstraint) return TetEditStatus::kRejectedProtected;
        continue;
      }
      if (source == kNoConstraint) continue;
      std::int32_t face[3];
      oriented_facet(tet.v, facet, face);
      scratch.boundary_sources.emplace_back(sorted_face_key(face), source);
    }
  }
  if (scratch.boundary_sources.size() > 1) {
    std::sort(scratch.boundary_sources.begin(), scratch.boundary_sources.end(),
              [](const auto& first, const auto& second) { return first.first < second.first; });
    std::size_t unique_count = 0;
    for (std::size_t read = 1; read < scratch.boundary_sources.size(); ++read) {
      if (scratch.boundary_sources[read].first == scratch.boundary_sources[unique_count].first) {
        if (scratch.boundary_sources[read].second !=
            scratch.boundary_sources[unique_count].second) {
          return TetEditStatus::kRejectedProtected;
        }
      } else {
        scratch.boundary_sources[++unique_count] = scratch.boundary_sources[read];
      }
    }
    scratch.boundary_sources.resize(unique_count + 1);
  }
  operation.kind = kind;
  operation.removed_cell_ids = scratch.removed_ids;
  operation.replacement_cells.clear();
  operation.replacement_cells.reserve(local_cells.size());
  for (std::size_t row = 0; row < local_cells.size(); ++row) {
    const LocalCell& vertices = local_cells[row];
    if (!mesh.positive(vertices.data())) return TetEditStatus::kInvalidGeometry;
    TetEditCell cell;
    cell.id = first_cell_id + static_cast<std::uint64_t>(row);
    cell.region = region;
    cell.ancestor_cell_ids = scratch.removed_ids;
    for (int corner = 0; corner < 4; ++corner) {
      cell.vertices[static_cast<std::size_t>(corner)] =
          mesh.vertex_id(vertices[static_cast<std::size_t>(corner)]);
      if (!scratch.boundary_sources.empty()) {
        std::int32_t face[3];
        oriented_facet(vertices.data(), corner, face);
        const FaceKey key = sorted_face_key(face);
        const auto found = std::lower_bound(
            scratch.boundary_sources.begin(), scratch.boundary_sources.end(), key,
            [](const auto& entry, const FaceKey& target) { return entry.first < target; });
        if (found != scratch.boundary_sources.end() && found->first == key) {
          cell.facet_sources[static_cast<std::size_t>(corner)] = found->second;
        }
      }
    }
    operation.replacement_cells.push_back(std::move(cell));
  }
  if (!collect_boundary_neighbors(mesh, removed_slots, scratch.removed_sorted,
                                  boundary_neighbors)) {
    return TetEditStatus::kRejectedTopology;
  }
  return TetEditStatus::kApplied;
}
bool make_face_removal_proposal(const TetMesh& mesh, const LocalIncidence& incidence,
                                std::int32_t cell_slot, int face_slot,
                                const TetQualityRequest& request, const CellQualities& cell_quality,
                                const LogicalEdgeSet& source_edges,
                                std::array<std::int32_t, 2>& removed,
                                std::array<LocalCell, 3>& replacement_cells,
                                std::array<std::int32_t, 3>& blocked_edge,
                                QualityVector& before_quality, QualityVector& after_quality) {
  blocked_edge = {-1, -1, -1};
  const TetrahedralComplex& complex = mesh.complex();
  if (!complex.live(cell_slot) || is_ghost(mesh.tet(cell_slot)) || face_slot < 0 || face_slot > 3 ||
      complex.constraint(cell_slot, face_slot) != kNoConstraint) {
    return false;
  }
  const Tetrahedron& first = mesh.tet(cell_slot);
  const std::int32_t neighbor = first.n[face_slot];
  if (!complex.live(neighbor) || is_ghost(mesh.tet(neighbor))) {
    return false;
  }
  const int back = neighbor_slot(mesh.tet(neighbor), cell_slot);
  if (back < 0 || complex.constraint(neighbor, back) != kNoConstraint ||
      complex.region(cell_slot) != complex.region(neighbor)) {
    return false;
  }
  const Tetrahedron& second = mesh.tet(neighbor);
  const std::int32_t first_apex = first.v[face_slot];
  const std::int32_t second_apex = second.v[back];
  if (first_apex == second_apex || source_edges.contains(sorted_logical_edge(
                                       mesh.vertex_id(first_apex), mesh.vertex_id(second_apex)))) {
    return false;
  }
  removed = {cell_slot, neighbor};
  const std::int32_t existing_edge =
      incidence.edge_cell_outside(mesh, first_apex, second_apex, removed);
  if (existing_edge >= 0) {
    blocked_edge = {existing_edge, first_apex, second_apex};
    return false;
  }

  std::size_t child = 0;
  for (int corner = 0; corner < 4; ++corner) {
    if (corner == back) continue;
    LocalCell cell{};
    std::copy_n(second.v, 4, cell.begin());
    cell[static_cast<std::size_t>(corner)] = first_apex;
    if (!make_positive_cell(mesh, cell)) {
      return false;
    }
    replacement_cells[child++] = cell;
  }
  if (child != replacement_cells.size()) return false;
  if (!quality_vector_for_slots(mesh, removed, cell_quality, before_quality) ||
      !quality_vector_for_cells(mesh, replacement_cells, request, after_quality)) {
    return false;
  }
  return improves_quality_vector(before_quality, after_quality, request);
}

TetEditStatus make_edge_removal_proposal(const TetMesh& mesh, const LocalIncidence& incidence,
                                         std::int32_t start, std::int32_t first,
                                         std::int32_t second, const TetQualityRequest& request,
                                         const CellQualities& cell_quality,
                                         const LogicalEdgeSet& source_edges,
                                         EdgeRemovalScratch& scratch) {
  auto& removed_slots = scratch.removed_slots;
  auto& ring = scratch.ring;
  auto& replacement_cells = scratch.replacement_cells;
  auto& quality_offsets = scratch.quality_offsets;
  auto& choices = scratch.choices;
  auto& best_quality = scratch.best_quality;
  auto& candidate_quality = scratch.candidate_quality;
  auto& pending = scratch.pending;
  auto& ring_edges = scratch.ring_edges;
  if (mesh.vertex_id(first) > mesh.vertex_id(second)) std::swap(first, second);
  if (source_edges.contains(sorted_logical_edge(mesh.vertex_id(first), mesh.vertex_id(second)))) {
    return TetEditStatus::kRejectedTopology;
  }
  const std::size_t valence = incidence.edge_valence(first, second, start);
  if (valence < 3) return TetEditStatus::kRejectedTopology;
  RingStorage shape{};
  std::uint64_t peak = 0;
  if (!ring_storage(valence, shape) || !ring_peak(shape, scratch, peak))
    return TetEditStatus::kIndexOverflow;
  if (request.required_ring_workspace_bytes)
    *request.required_ring_workspace_bytes = std::max(*request.required_ring_workspace_bytes, peak);
  if (peak > request.max_ring_workspace_bytes) return TetEditStatus::kWorkspaceRefused;
  removed_slots.reserve(valence);
  ring.reserve(valence);
  removed_slots.clear();
  ring.clear();
  replacement_cells.clear();
  if (!collect_edge_ring(mesh, start, first, second, removed_slots, ring, valence)) {
    return TetEditStatus::kRejectedTopology;
  }
  const std::size_t count = ring.size();
  if (count < 3) return TetEditStatus::kRejectedTopology;
  const std::size_t table_size = count * count;
  const std::size_t replacement_count = 2 * (count - 2);
  if (!ring_storage(count, shape)) return TetEditStatus::kIndexOverflow;
  const std::size_t quality_entry_count = shape.scores;
  shape.each(scratch, [](auto& bank, std::size_t size) { bank.reserve(size); });
  quality_offsets.assign(table_size, std::numeric_limits<std::size_t>::max());
  choices.assign(table_size, -1);
  scratch.exterior_edges.assign(table_size, -1);
  for (std::size_t index = 0; index + 1 < count; ++index) {
    choices[index * count + index + 1] = 0;
  }
  std::size_t next_quality_offset = 0;
  for (std::size_t length = 2; length < count; ++length) {
    const std::size_t interval_quality_count = 2 * (length - 1);
    for (std::size_t i = 0; i + length < count; ++i) {
      const std::size_t current = i * count + i + length;
      quality_offsets[current] = next_quality_offset;
      next_quality_offset += interval_quality_count;
    }
  }
  if (next_quality_offset != quality_entry_count) {
    return TetEditStatus::kIndexOverflow;
  }
  best_quality.resize(quality_entry_count);
  candidate_quality.reserve(replacement_count);
  replacement_cells.reserve(replacement_count);
  pending.reserve(count - 2);
  ring_edges.clear();
  ring_edges.reserve(count);
  for (std::size_t index = 0; index < count; ++index) {
    ring_edges.push_back(sorted_local_edge(ring[index], ring[(index + 1) % count]));
  }
  std::sort(ring_edges.begin(), ring_edges.end());
  // The ring's own cells decide which replacement cells may be considered
  // (see admissible_size_excess).
  if (!quality_vector_for_slots(mesh, removed_slots, cell_quality, scratch.before_quality)) {
    return TetEditStatus::kRejectedTopology;
  }
  const double size_excess_bound = admissible_size_excess(scratch.before_quality, request);
  // A triangulation holding a cell scoring below the ring's worst cell has a
  // sorted vector below the ring's and is refused. The optimum maximizes the
  // worst score first, so it holds no such cell whenever any triangulation
  // avoids them, and every interval optimum likewise: excluding those
  // triangles leaves the accepted optimum, and every refusal, unchanged.
  const double worst_before = scratch.before_quality.front().primary;

  const auto triangle_cells = [&](std::size_t i, std::size_t k, std::size_t j,
                                  LocalCell& first_cell, LocalCell& second_cell,
                                  std::array<FlipQuality, 2>& triangle_quality) {
    first_cell = {ring[k], ring[i], ring[j], first};
    second_cell = {ring[i], ring[k], ring[j], second};
    if (!mesh.positive(first_cell.data()) || !mesh.positive(second_cell.data())) {
      return false;
    }
    triangle_quality = {local_flip_quality(mesh, first_cell, request),
                        local_flip_quality(mesh, second_cell, request)};
    if (!admissible_cell(triangle_quality[0], size_excess_bound) ||
        !admissible_cell(triangle_quality[1], size_excess_bound)) {
      return false;
    }
    if (flip_quality_less(triangle_quality[1], triangle_quality[0])) {
      std::swap(triangle_quality[0], triangle_quality[1]);
    }
    if (triangle_quality[0].primary < worst_before) return false;
    const std::array<std::array<std::size_t, 2>, 3> sides{{{i, k}, {k, j}, {i, j}}};
    // Each ring diagonal is tested once per proposal: an exterior edge
    // between its ends (the edge would be duplicated) excludes it.
    return std::none_of(sides.begin(), sides.end(), [&](const std::array<std::size_t, 2>& side) {
      const LocalEdgeKey edge = sorted_local_edge(ring[side[0]], ring[side[1]]);
      if (std::binary_search(ring_edges.begin(), ring_edges.end(), edge)) return false;
      std::int8_t& known = scratch.exterior_edges[side[0] * count + side[1]];
      if (known < 0) {
        known =
            incidence.edge_cell_outside(mesh, edge.first, edge.second, removed_slots) >= 0 ? 1 : 0;
      }
      return known != 0;
    });
  };

  const auto interval_span = [&](std::size_t i, std::size_t j) {
    const std::size_t length = j - i;
    if (length < 2) return std::span<const FlipQuality>{};
    const std::size_t offset = quality_offsets[i * count + j];
    return std::span<const FlipQuality>(best_quality.data() + offset, 2 * (length - 1));
  };

  for (std::size_t length = 2; length < count; ++length) {
    const std::size_t current_quality_count = 2 * (length - 1);
    for (std::size_t i = 0; i + length < count; ++i) {
      const std::size_t j = i + length;
      const std::size_t current = i * count + j;
      const std::size_t current_offset = quality_offsets[current];
      for (std::size_t k = i + 1; k < j; ++k) {
        const std::size_t left_index = i * count + k;
        const std::size_t right_index = k * count + j;
        if (choices[left_index] < 0 || choices[right_index] < 0) continue;
        const std::span<const FlipQuality> left = interval_span(i, k);
        const std::span<const FlipQuality> right = interval_span(k, j);
        LocalCell first_cell{}, second_cell{};
        std::array<FlipQuality, 2> triangle_quality{};
        if (!triangle_cells(i, k, j, first_cell, second_cell, triangle_quality)) {
          continue;
        }
        candidate_quality.clear();
        std::size_t left_cursor = 0;
        std::size_t right_cursor = 0;
        std::size_t triangle_cursor = 0;
        while (candidate_quality.size() < current_quality_count) {
          const FlipQuality* selected = nullptr;
          int selected_source = -1;
          if (left_cursor < left.size()) {
            selected = &left[left_cursor];
            selected_source = 0;
          }
          if (right_cursor < right.size() &&
              (selected == nullptr || flip_quality_less(right[right_cursor], *selected))) {
            selected = &right[right_cursor];
            selected_source = 1;
          }
          if (triangle_cursor < triangle_quality.size() &&
              (selected == nullptr ||
               flip_quality_less(triangle_quality[triangle_cursor], *selected))) {
            selected = &triangle_quality[triangle_cursor];
            selected_source = 2;
          }
          if (selected == nullptr) return TetEditStatus::kStaleGeneration;
          candidate_quality.push_back(*selected);
          switch (selected_source) {
            case 0:
              ++left_cursor;
              break;
            case 1:
              ++right_cursor;
              break;
            case 2:
              ++triangle_cursor;
              break;
            default:
              return TetEditStatus::kStaleGeneration;
          }
        }
        const std::span<const FlipQuality> current_best(best_quality.data() + current_offset,
                                                        current_quality_count);
        // Optimal sub-intervals compose because quality_vector_less is
        // invariant under adding the same cells to both sides.
        if (choices[current] < 0 || quality_vector_less(current_best, candidate_quality)) {
          std::copy(candidate_quality.begin(), candidate_quality.end(),
                    best_quality.begin() + current_offset);
          choices[current] = static_cast<std::int32_t>(k);
        }
      }
    }
  }
  if (choices[count - 1] < 0) return TetEditStatus::kRejectedTopology;
  const std::span<const FlipQuality> after_quality(best_quality.data() + quality_offsets[count - 1],
                                                   replacement_count);
  if (!improves_quality_vector(scratch.before_quality, after_quality, request)) {
    return TetEditStatus::kRejectedTopology;
  }

  replacement_cells.clear();
  pending.clear();
  pending.push_back({0, count - 1});
  while (!pending.empty()) {
    const auto [i, j] = pending.back();
    pending.pop_back();
    const std::int32_t split = choices[i * count + j];
    if (split <= 0 || static_cast<std::size_t>(split) >= j) {
      return TetEditStatus::kRejectedTopology;
    }
    LocalCell first_cell{}, second_cell{};
    std::array<FlipQuality, 2> triangle_quality{};
    if (!triangle_cells(i, static_cast<std::size_t>(split), j, first_cell, second_cell,
                        triangle_quality)) {
      return TetEditStatus::kRejectedTopology;
    }
    replacement_cells.push_back(first_cell);
    replacement_cells.push_back(second_cell);
    if (static_cast<std::size_t>(split) - i >= 2) {
      pending.push_back({i, static_cast<std::size_t>(split)});
    }
    if (j - static_cast<std::size_t>(split) >= 2) {
      pending.push_back({static_cast<std::size_t>(split), j});
    }
  }
  if (replacement_cells.size() != replacement_count ||
      !quality_vector_for_cells(mesh, replacement_cells, request, scratch.reconstructed_quality) ||
      !improves_quality_vector(scratch.before_quality, scratch.reconstructed_quality, request)) {
    return TetEditStatus::kRejectedTopology;
  }
  return TetEditStatus::kApplied;
}
bool make_fixed_boundary_star_retriangulation(const TetMesh& mesh, const TetMeshSnapshot& state,
                                              std::uint64_t next_vertex_id,
                                              std::uint64_t next_cell_id, TetEdit& operation) {
  if (mesh.policy() != BoundaryPolicy::kFixed || mesh.periodic_identity().bound ||
      state.cells.empty())
    return false;
  using FaceKey64 = std::array<std::uint64_t, 3>;
  using EdgeKey64 = std::array<std::uint64_t, 2>;
  struct BoundaryTriangle {
    std::array<std::int32_t, 3> slots{};
    std::array<std::uint64_t, 3> ids{};
    std::int32_t source = kNoConstraint;
  };
  const auto face_key = [](std::array<std::uint64_t, 3> vertices) {
    std::sort(vertices.begin(), vertices.end());
    return vertices;
  };
  const auto edge_key = [](std::uint64_t first, std::uint64_t second) {
    return first < second ? EdgeKey64{first, second} : EdgeKey64{second, first};
  };
  std::vector<BoundaryTriangle> boundary;
  boundary.reserve(state.constrained_facets.size());
  FlatHashMap<FaceKey64, std::int32_t> boundary_sources;
  boundary_sources.reserve(state.constrained_facets.size());
  std::vector<std::uint64_t> boundary_vertices;
  boundary_vertices.reserve(3 * state.constrained_facets.size());
  FlatHashSet<EdgeKey64> boundary_edges;
  boundary_edges.reserve(3 * state.constrained_facets.size());
  std::int32_t region = kNoRegion;
  bool first_cell = true;
  for (const TetSnapshotCell& cell : state.cells) {
    const std::int32_t slot = mesh.cell_slot(cell.id);
    if (!mesh.complex().live(slot) || is_ghost(mesh.tet(slot))) return false;
    const std::int32_t cell_region = mesh.complex().region(slot);
    if (first_cell) {
      region = cell_region;
      first_cell = false;
    } else if (region != cell_region) {
      return false;
    }
    for (int face_slot = 0; face_slot < 4; ++face_slot) {
      const std::int32_t neighbor = mesh.tet(slot).n[face_slot];
      if (!mesh.complex().live(neighbor)) return false;
      const std::int32_t source = mesh.complex().constraint(slot, face_slot);
      if (!is_ghost(mesh.tet(neighbor))) {
        if (source != kNoConstraint) return false;
        continue;
      }
      if (source < 0) return false;
      BoundaryTriangle triangle;
      std::int32_t oriented[3];
      oriented_facet(mesh.tet(slot).v, face_slot, oriented);
      triangle.source = source;
      for (int corner = 0; corner < 3; ++corner) {
        triangle.slots[static_cast<std::size_t>(corner)] = oriented[corner];
        triangle.ids[static_cast<std::size_t>(corner)] = mesh.vertex_id(oriented[corner]);
        boundary_vertices.push_back(triangle.ids[static_cast<std::size_t>(corner)]);
      }
      if (!boundary_sources.emplace(face_key(triangle.ids), source).second) return false;
      for (int first = 0; first < 3; ++first) {
        for (int second = first + 1; second < 3; ++second) {
          boundary_edges.insert(edge_key(triangle.ids[static_cast<std::size_t>(first)],
                                         triangle.ids[static_cast<std::size_t>(second)]));
        }
      }
      boundary.push_back(triangle);
    }
  }
  std::sort(boundary_vertices.begin(), boundary_vertices.end());
  boundary_vertices.erase(std::unique(boundary_vertices.begin(), boundary_vertices.end()),
                          boundary_vertices.end());
  if (boundary.empty() || boundary_sources.size() != state.constrained_facets.size()) {
    return false;
  }
  for (const TetSnapshotFacet& facet : state.constrained_facets) {
    const FaceKey64 key = face_key(facet.vertices);
    const auto source = boundary_sources.find(key);
    if (source == boundary_sources.end() || source->second != facet.source) return false;
  }
  for (const TetSnapshotSegment& segment : state.constrained_segments) {
    if (!boundary_edges.contains(edge_key(segment.vertices[0], segment.vertices[1]))) {
      return false;
    }
  }

  if (boundary_vertices.empty() || !std::has_single_bit(boundary_vertices.size()) ||
      next_vertex_id == std::numeric_limits<std::uint64_t>::max() ||
      boundary.size() > std::numeric_limits<std::uint64_t>::max() - next_cell_id) {
    return false;
  }
  const double weight_value = 1.0 / static_cast<double>(boundary_vertices.size());
  const Dyadic weight(weight_value);
  const Dyadic one(1.0);
  std::array<Dyadic, 3> exact_center{};
  TetEditVertex center;
  center.id = next_vertex_id;
  center.ancestry.reserve(boundary_vertices.size());
  for (std::uint64_t id : boundary_vertices) {
    const std::int32_t slot = mesh.vertex_slot(id);
    if (!mesh.live_vertex(slot) || mesh.witness(slot).stratum != SourceStratum::kNone) return false;
    center.ancestry.push_back({id, {}, weight_value});
    for (int axis = 0; axis < 3; ++axis) {
      exact_center[static_cast<std::size_t>(axis)] =
          exact_center[static_cast<std::size_t>(axis)] + Dyadic(mesh.point(slot)[axis]) * weight;
    }
  }
  for (int axis = 0; axis < 3; ++axis) {
    center.carrier[static_cast<std::size_t>(axis)] =
        exact::rounded_quotient(exact_center[static_cast<std::size_t>(axis)], one);
  }
  for (const BoundaryTriangle& triangle : boundary) {
    const double* a = mesh.point(triangle.slots[0]);
    const double* b = mesh.point(triangle.slots[1]);
    const double* c = mesh.point(triangle.slots[2]);
    if (orient3d(a, b, c, center.carrier.data()) <= 0) return false;
  }
  // Require a geometrically embedded PLC boundary; only its shared indexed
  // vertices and edges may intersect. This is exact, not a tolerance test.
  FlatHashMap<std::uint64_t, std::int64_t> intersection_ids;
  intersection_ids.reserve(boundary_vertices.size());
  for (std::uint64_t id : boundary_vertices) {
    if (intersection_ids.size() >=
        static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
      return false;
    intersection_ids.emplace(id, static_cast<std::int64_t>(intersection_ids.size()));
  }
  for (std::size_t first = 0; first < boundary.size(); ++first) {
    const BoundaryTriangle& a = boundary[first];
    std::array<const double*, 3> points_a{};
    std::array<std::int64_t, 3> ids_a{};
    for (int corner = 0; corner < 3; ++corner) {
      points_a[static_cast<std::size_t>(corner)] =
          mesh.point(a.slots[static_cast<std::size_t>(corner)]);
      ids_a[static_cast<std::size_t>(corner)] =
          intersection_ids.find(a.ids[static_cast<std::size_t>(corner)])->second;
    }
    for (std::size_t second = first + 1; second < boundary.size(); ++second) {
      const BoundaryTriangle& b = boundary[second];
      std::array<const double*, 3> points_b{};
      std::array<std::int64_t, 3> ids_b{};
      for (int corner = 0; corner < 3; ++corner) {
        points_b[static_cast<std::size_t>(corner)] =
            mesh.point(b.slots[static_cast<std::size_t>(corner)]);
        ids_b[static_cast<std::size_t>(corner)] =
            intersection_ids.find(b.ids[static_cast<std::size_t>(corner)])->second;
      }
      Contact contact{};
      if (intersect_triangles(points_a.data(), points_b.data(), ids_a.data(), ids_b.data(),
                              contact) != PHX_MC_OK ||
          (contact.kind != PHX_MC_DISJOINT && contact.kind != PHX_MC_SHARED_VERTEX &&
           contact.kind != PHX_MC_SHARED_EDGE))
        return false;
    }
  }

  operation = TetEdit{};
  operation.kind = TetEditKind::kRetriangulate;
  operation.removed_cell_ids.reserve(state.cells.size());
  for (const TetSnapshotCell& cell : state.cells) {
    operation.removed_cell_ids.push_back(cell.id);
  }
  std::sort(operation.removed_cell_ids.begin(), operation.removed_cell_ids.end());
  for (const TetSnapshotVertex& vertex : state.vertices) {
    if (std::binary_search(boundary_vertices.begin(), boundary_vertices.end(), vertex.id)) {
      continue;
    }
    const std::int32_t slot = mesh.vertex_slot(vertex.id);
    if (!mesh.live_vertex(slot) || mesh.protected_vertex(slot) ||
        mesh.protection_radius(slot) > 0.0 || mesh.vertex_dimension(slot) != 3 ||
        mesh.witness(slot).stratum != SourceStratum::kNone)
      return false;
    operation.removed_vertex_ids.push_back(vertex.id);
  }
  std::sort(operation.removed_vertex_ids.begin(), operation.removed_vertex_ids.end());
  operation.changed_vertices.push_back(center);
  operation.replacement_cells.reserve(boundary.size());
  for (std::size_t row = 0; row < boundary.size(); ++row) {
    const BoundaryTriangle& triangle = boundary[row];
    TetEditCell child;
    child.id = next_cell_id + static_cast<std::uint64_t>(row);
    child.region = region;
    child.vertices = {triangle.ids[0], triangle.ids[1], triangle.ids[2], center.id};
    child.facet_sources[3] = triangle.source;
    // A fan cell spans the original cavity, not one exact parent simplex.
    operation.replacement_cells.push_back(std::move(child));
  }
  return true;
}

// A cell on face F has circumradius at least F's circumradius r_F; the point
// at height r_F above F's circumcenter, on the side of `inside`, is the apex
// attaining that minimum. False for a floating-degenerate face.
bool face_minimum_radius_apex(const TetMesh& mesh, const std::int32_t facet[3],
                              const double* inside, std::array<double, 3>& apex) {
  const auto cross = [](const std::array<double, 3>& u, const std::array<double, 3>& v) {
    return std::array<double, 3>{u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
                                 u[0] * v[1] - u[1] * v[0]};
  };
  const auto dot = [](const std::array<double, 3>& u, const std::array<double, 3>& v) {
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  };
  const double* a = mesh.point(facet[0]);
  std::array<double, 3> ab{}, ac{}, toward{};
  for (int axis = 0; axis < 3; ++axis) {
    ab[axis] = mesh.point(facet[1])[axis] - a[axis];
    ac[axis] = mesh.point(facet[2])[axis] - a[axis];
    toward[axis] = inside[axis] - a[axis];
  }
  if (mesh.metric_active()) {
    ab = mesh.metric_transform(ab);
    ac = mesh.metric_transform(ac);
    toward = mesh.metric_transform(toward);
  }
  const std::array<double, 3> normal = cross(ab, ac);
  const double normal_squared = dot(normal, normal);
  if (!(normal_squared > 0.0) || !std::isfinite(normal_squared)) return false;
  const std::array<double, 3> first = cross(normal, ab);
  const std::array<double, 3> second = cross(ac, normal);
  std::array<double, 3> offset{};
  for (int axis = 0; axis < 3; ++axis) {
    offset[axis] =
        (dot(ac, ac) * first[axis] + dot(ab, ab) * second[axis]) / (2.0 * normal_squared);
  }
  const double side = dot(normal, toward) > 0.0 ? 1.0 : -1.0;
  const double scale = side * std::sqrt(dot(offset, offset) / normal_squared);
  std::array<double, 3> displacement{};
  for (int axis = 0; axis < 3; ++axis)
    displacement[axis] = offset[axis] + scale * normal[axis];
  if (mesh.metric_active()) displacement = mesh.metric_inverse_transform(displacement);
  for (int axis = 0; axis < 3; ++axis)
    apex[axis] = a[axis] + displacement[axis];
  return std::all_of(apex.begin(), apex.end(), [](double value) { return std::isfinite(value); });
}

// A point in the kernel of the region tiled by `cells` (membership
// `members`): every cone from it over a region boundary face is exactly
// positive. Compass search from the better of `seeds` with steps halving from
// `initial_step` maximizes the smallest relative determinant of the cones, so
// the point keeps clear of every boundary face plane. False when no seed or
// step reaches the kernel.
bool cavity_kernel_point(const TetMesh& mesh, std::span<const std::int32_t> cells,
                         const FlatHashSet<std::int32_t>& members,
                         std::span<const std::array<double, 3>> seeds, double initial_step,
                         std::array<double, 3>& point) {
  struct Cone {
    std::array<const double*, 4> points{};
    int apex = 0;
  };
  std::vector<Cone> cones;
  for (std::int32_t cell : cells) {
    const Tetrahedron& tetrahedron = mesh.tet(cell);
    for (int face = 0; face < 4; ++face) {
      if (members.contains(tetrahedron.n[face])) continue;
      Cone& cone = cones.emplace_back();
      cone.apex = face;
      for (int corner = 0; corner < 4; ++corner) {
        cone.points[static_cast<std::size_t>(corner)] = mesh.point(tetrahedron.v[corner]);
      }
    }
  }
  if (cones.empty() || seeds.empty() || !(initial_step > 0.0) || !std::isfinite(initial_step)) {
    return false;
  }
  const auto clearance = [&](const std::array<double, 3>& candidate) {
    double smallest = std::numeric_limits<double>::infinity();
    for (Cone& cone : cones) {
      std::array<const double*, 4> points = cone.points;
      points[static_cast<std::size_t>(cone.apex)] = candidate.data();
      if (orient3d(points[0], points[1], points[2], points[3]) <= 0) {
        return -std::numeric_limits<double>::infinity();
      }
      CellMeasure measure;
      if (!measure_cell(mesh, points, 0.0, measure))
        return -std::numeric_limits<double>::infinity();
      const double determinant = measure.relative_determinant;
      if (!std::isfinite(determinant)) return -std::numeric_limits<double>::infinity();
      smallest = std::min(smallest, determinant);
    }
    return smallest;
  };
  point = seeds.front();
  double best = clearance(point);
  for (const std::array<double, 3>& seed : seeds.subspan(1)) {
    const double value = clearance(seed);
    if (value > best) {
      best = value;
      point = seed;
    }
  }
  // Each step length allows at most kMovesPerStep improving moves before it
  // halves, kHalvings times, so the search makes at most
  // 6 * kHalvings * (kMovesPerStep + 1) clearance evaluations.
  constexpr int kHalvings = 40;
  constexpr int kMovesPerStep = 16;
  double step = initial_step;
  for (int halving = 0; halving < kHalvings; ++halving, step *= 0.5) {
    for (int move = 0; move < kMovesPerStep; ++move) {
      bool moved = false;
      for (int direction = 0; direction < 6 && !moved; ++direction) {
        std::array<double, 3> candidate = point;
        std::array<double, 3> displacement{};
        displacement[static_cast<std::size_t>(direction / 2)] = direction % 2 == 0 ? step : -step;
        if (mesh.metric_active()) displacement = mesh.metric_inverse_transform(displacement);
        for (int axis = 0; axis < 3; ++axis)
          candidate[axis] += displacement[axis];
        const double value = clearance(candidate);
        if (value > best) {
          best = value;
          point = candidate;
          moved = true;
        }
      }
      if (!moved) break;
    }
  }
  return best > 0.0;
}

// A vertex the vertex phase may collapse or relocate: live, interior, without
// protection, and not witnessed on a source stratum.
bool free_interior_vertex(const TetMesh& mesh, std::int32_t vertex) {
  return mesh.live_vertex(vertex) && mesh.vertex_dimension(vertex) == 3 &&
         !mesh.protected_vertex(vertex) && mesh.protection_radius(vertex) == 0.0 &&
         mesh.witness(vertex).stratum == SourceStratum::kNone;
}

// Worklist of logical IDs popped smallest first, each ID at most once per
// pop: a flat binary heap that may hold duplicates and drops them when the
// ID is popped, so an ID is pending exactly when it was pushed after its last
// pop (the semantics, and so the order, of an ordered set).
class IdWorklist {
 public:
  bool empty() const noexcept { return heap_.empty(); }
  void push(std::uint64_t id) {
    heap_.push_back(id);
    std::push_heap(heap_.begin(), heap_.end(), std::greater<>{});
  }
  std::uint64_t pop() {
    const std::uint64_t id = heap_.front();
    while (!heap_.empty() && heap_.front() == id) {
      std::pop_heap(heap_.begin(), heap_.end(), std::greater<>{});
      heap_.pop_back();
    }
    return id;
  }

 private:
  std::vector<std::uint64_t> heap_;
};
}  // namespace

std::int32_t flip_to_constrained_delaunay(
    TetMesh& mesh, detail::LocalIncidence& incidence, std::span<const std::uint64_t> seeds,
    const std::function<bool(std::uint64_t, std::uint64_t)>& is_segment,
    std::vector<std::uint64_t>& created) {
  // Faces to test, last in first out: the faces each edit creates, above the
  // seeds' faces, which are taken from the last seed's last face down
  // without being listed.
  std::vector<std::pair<std::uint64_t, int>> pending;
  std::size_t seed_faces = 4 * seeds.size();
  // The local Delaunay test of a face is symmetric (the insphere signs from
  // either side agree), so a face between two unchanged seeds is tested only
  // from the seed in the lower slot: its entry is still pending, or was
  // tested on these same two cells, or the cell died and the face's new cell
  // tests it. A slot is marked while it holds a seed: every cell this pass
  // removes is unmarked, and the cells it creates are not seeds.
  std::vector<std::uint8_t> seed_slot(mesh.complex().tets.size(), 0U);
  for (std::uint64_t id : seeds) {
    const std::int32_t slot = mesh.cell_slot(id);
    if (slot >= 0) seed_slot[static_cast<std::size_t>(slot)] = 1U;
  }
  const auto seed = [&](std::int32_t slot) {
    return static_cast<std::size_t>(slot) < seed_slot.size() &&
           seed_slot[static_cast<std::size_t>(slot)] != 0U;
  };
  ReconnectionScratch recon_scratch;
  TetEdit operation;
  std::vector<std::uint64_t> neighbors;
  const auto apply = [&](std::span<const std::int32_t> removed,
                         std::span<const LocalCell> replacements, TetEditKind kind) {
    TetEditStatus status = prepare_quality_reconnection(
        mesh, removed, replacements, mesh.next_cell_id_, kind, operation, neighbors, recon_scratch);
    if (status == TetEditStatus::kApplied)
      status = incidence.replace_cavity(mesh, operation, nullptr);
    if (status != TetEditStatus::kApplied) return status;
    for (std::int32_t slot : removed) {
      if (static_cast<std::size_t>(slot) < seed_slot.size()) {
        seed_slot[static_cast<std::size_t>(slot)] = 0U;
      }
    }
    for (const TetEditCell& cell : operation.replacement_cells) {
      created.push_back(cell.id);
      for (int face = 0; face < 4; ++face)
        pending.emplace_back(cell.id, face);
    }
    return TetEditStatus::kApplied;
  };
  while (!pending.empty() || seed_faces != 0) {
    std::uint64_t cell_id = 0;
    int face = 0;
    if (!pending.empty()) {
      cell_id = pending.back().first;
      face = pending.back().second;
      pending.pop_back();
    } else {
      --seed_faces;
      cell_id = seeds[seed_faces / 4];
      face = static_cast<int>(seed_faces % 4);
    }
    const std::int32_t slot = mesh.cell_slot(cell_id);
    if (slot < 0 || !mesh.complex().live(slot)) continue;
    const Tetrahedron& cell = mesh.tet(slot);
    const std::int32_t other = cell.n[face];
    if (!mesh.complex().live(other) || is_ghost(mesh.tet(other)) ||
        mesh.complex().constraint(slot, face) != kNoConstraint ||
        mesh.complex().region(other) != mesh.complex().region(slot)) {
      continue;
    }
    const int back = neighbor_slot(mesh.tet(other), slot);
    if (back < 0) return PHX_MC_INTERNAL_ERROR;
    if (other < slot && seed(slot) && seed(other)) continue;
    const std::int32_t apex = mesh.tet(other).v[back];
    if (mesh.metric_insphere(mesh.point(cell.v[0]), mesh.point(cell.v[1]), mesh.point(cell.v[2]),
                             mesh.point(cell.v[3]), mesh.point(apex)) <= 0) {
      continue;
    }
    // 2-3: the shared face is crossed by the edge between the apexes.
    std::array<LocalCell, 3> three{};
    bool convex = true;
    for (int corner = 0, row = 0; corner < 4; ++corner) {
      if (corner == face) continue;
      LocalCell replacement{};
      std::copy_n(cell.v, 4, replacement.begin());
      replacement[static_cast<std::size_t>(corner)] = apex;
      convex = convex && mesh.positive(replacement.data());
      three[static_cast<std::size_t>(row++)] = replacement;
    }
    TetEditStatus status = TetEditStatus::kRejectedTopology;
    if (convex) {
      const std::array<std::int32_t, 2> removed{slot, other};
      status = apply(removed, three, TetEditKind::kFlip23);
    } else {
      // 3-2: an edge of the shared face whose ring is this cell, its
      // neighbor and one cell through both apexes.
      for (int corner = 0; corner < 4 && status != TetEditStatus::kApplied; ++corner) {
        if (corner == face) continue;
        std::array<std::int32_t, 2> edge{};
        for (int other_corner = 0, count = 0; other_corner < 4; ++other_corner) {
          if (other_corner != face && other_corner != corner) edge[count++] = cell.v[other_corner];
        }
        if (is_segment(mesh.vertex_id(edge[0]), mesh.vertex_id(edge[1]))) continue;
        const std::span<const std::int32_t> ring = incidence.edge_star(edge[0], edge[1]);
        if (ring.size() != 3) continue;
        std::int32_t third = -1;
        for (std::int32_t member : ring) {
          if (member != slot && member != other) third = member;
        }
        if (third < 0 || vertex_slot(mesh.tet(third), apex) < 0 ||
            vertex_slot(mesh.tet(third), cell.v[face]) < 0) {
          continue;
        }
        std::array<LocalCell, 2> two{};
        bool positive = true;
        for (std::size_t side = 0; side < 2; ++side) {
          LocalCell replacement{};
          std::copy_n(cell.v, 4, replacement.begin());
          const int replaced = vertex_slot(cell, edge[side]);
          replacement[static_cast<std::size_t>(replaced)] = apex;
          positive = positive && mesh.positive(replacement.data());
          two[side] = replacement;
        }
        if (!positive) continue;
        const std::array<std::int32_t, 3> removed{slot, other, third};
        status = apply(removed, two, TetEditKind::kFlip32);
      }
    }
    if (status == TetEditStatus::kAllocationFailure) return PHX_MC_ALLOCATION_FAILURE;
    if (status == TetEditStatus::kIndexOverflow) return PHX_MC_INDEX_RANGE_ERROR;
    if (status == TetEditStatus::kStaleGeneration) return PHX_MC_INTERNAL_ERROR;
  }
  return PHX_MC_OK;
}

// Radius-edge ratio (circumradius over shortest edge) of a triangle:
// l_mid * l_max / (2 |(b - a) x (c - a)|); infinite when degenerate.
static double triangle_radius_edge_ratio(const double* a, const double* b,
                                         const double* c) noexcept {
  const double ab[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
  const double ac[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
  const double bc[3] = {c[0] - b[0], c[1] - b[1], c[2] - b[2]};
  const double normal[3] = {ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2],
                            ab[0] * ac[1] - ab[1] * ac[0]};
  const double twice_area = geometry::length(normal);
  std::array<double, 3> lengths{geometry::length(ab), geometry::length(ac), geometry::length(bc)};
  std::sort(lengths.begin(), lengths.end());
  if (!(twice_area > 0.0)) return std::numeric_limits<double>::infinity();
  return lengths[1] * lengths[2] / (2.0 * twice_area);
}

namespace {

// Private TetMesh access bridged once from friend function improve_mesh so
// file-local static phase helpers stay cohesive without altering headers.
struct ImproveMeshAccess {
  const std::uint64_t* next_vertex_id = nullptr;
  const std::uint64_t* next_cell_id = nullptr;
  const std::vector<TetSnapshotFacet>* facets = nullptr;
  TetEditStatus (*snapshot_internal)(const TetMesh&, TetMeshSnapshot&, bool) = nullptr;
  void (*set_vertex_size)(TetMesh&, std::int32_t, double) = nullptr;
  TetCavityStatus (*insertion_cavity)(const TetMesh&, std::int32_t, const double*, bool,
                                      TetInsertionCavity&, const TetSegmentIndex*) = nullptr;
};

// Refused edge removals. A proposal is a function of the edge's ring cells
// (each contains both ends), their vertices' positions and size targets,
// and the edges among the ring vertices; an edit changing any of these
// changes the star of an end or a ring vertex. A refusal therefore stands
// while no vertex it read has been touched since, and is not recomputed.
struct EdgeRefusal {
  std::uint64_t clock = 0;
  double minimum_score = 1.0;
  TetEditStatus status = TetEditStatus::kRejectedTopology;
  std::vector<std::int32_t> vertices;
};

using ScoreEntry = std::pair<double, std::uint64_t>;

struct TopologyFaceOrder {
  std::array<std::uint64_t, 3> vertices{};
  int slot = 0;
};

struct TopologyEdgeOrder {
  LogicalEdgeKey key{};
  std::int32_t first = -1;
  std::int32_t second = -1;
};

struct ForcingFacet {
  std::uint64_t id = kNoUnmetFacet;
  double ratio = std::numeric_limits<double>::quiet_NaN();
};

struct ImproveState {
  ImproveState(TetMesh& target_mesh, const ImproveMeshAccess& mesh_access,
               const TetQualityRequest& initial_request, std::vector<double>&& initial_sizes)
      : mesh(target_mesh),
        access(mesh_access),
        request(initial_request),
        slot_sizes(std::move(initial_sizes)),
        cell_quality(mesh, request) {
    request.slot_sizes = &slot_sizes;
    face_before_quality.reserve(2);
    face_after_quality.reserve(3);
    const double dihedral_sine =
        std::sin(request.minimum_dihedral_degrees * (std::numbers::pi / 180.0));
    dihedral_sine_squared = dihedral_sine * dihedral_sine;
  }
  ImproveState(const ImproveState&) = delete;
  ImproveState& operator=(const ImproveState&) = delete;
  ImproveState(ImproveState&&) = delete;
  ImproveState& operator=(ImproveState&&) = delete;

  TetMesh& mesh;
  ImproveMeshAccess access;
  TetQualityRequest request;
  std::vector<double> slot_sizes;
  // The current local_flip_quality of every live cell by slot: screened once
  // for every cell initially, then for each cell an accepted edit creates or
  // moves (enqueue_violating_cell), and measured once (when the screen leaves
  // it open, else when first read), so it is read instead of remeasured.
  CellQualities cell_quality;
  LocalIncidence incidence;
  TetSegmentIndex segment_index;
  LogicalEdgeSet source_edges;
  // Topology and vertex worklists. Each holds only entries whose own cell, or
  // star for a vertex, may violate a target, and an entry returns only after
  // an accepted edit changed that cell or star or was made while processing it.
  IdWorklist pending_cells;
  IdWorklist pending_vertices;
  // Edit clock and, per vertex slot (append-only in this run), the clock of
  // the last accepted edit that changed its star (a cell containing it was
  // created, removed or moved). Every accepted edit touches each vertex of the
  // cells it creates or moves (touch_vertex), which queues it as well.
  std::uint64_t edit_clock = 0;
  std::vector<std::uint64_t> vertex_clock;
  FlatHashMap<LogicalEdgeKey, EdgeRefusal> edge_refusals;
  // Cells found below the determinant floor. Every cell an accepted edit
  // creates or moves is admissible, so the below-floor cells left when the
  // edit loop converges are among these (the clearing pass's candidates).
  std::vector<std::uint64_t> below_floor_cells;
  ReconnectionScratch recon_scratch;
  TetEdit flip_operation;
  std::vector<std::uint64_t> flip_boundary_neighbors;
  std::vector<std::uint64_t> flip_affected;
  EdgeRemovalScratch edge_scratch;
  QualityVector face_before_quality;
  QualityVector face_after_quality;
  // Whether each live cell, by slot, misses a target, as of its last
  // measurement, and the IDs of the cells measured missing one. Every cell is
  // measured once initially, and every accepted edit measures each cell it
  // creates or moves (enqueue_affected, enqueue_vertex_edit), so the flag of
  // a live cell is current and every cell missing a target is listed: the
  // vertex phase, the shape pass and the final records read only these.
  std::vector<std::uint8_t> violating_slots;
  std::vector<std::uint64_t> violating_ids;
  // Scores below 1 of measured cells above the floor, lowest first, keyed by
  // cell ID (refresh_minimum_score).
  std::priority_queue<ScoreEntry, std::vector<ScoreEntry>, std::greater<>> unmet_scores;
  double dihedral_sine_squared = 0.0;
  QualityVector insertion_before;
  QualityVector insertion_after;
  std::vector<std::uint64_t> inserted_cells;
  std::vector<std::int32_t> created_slots;
  TetInsertionCavity insertion;
  std::vector<std::int32_t> clearing_cells;
  FlatHashSet<std::int32_t> clearing_members;
  std::vector<std::int32_t> clearing_kept;
  std::vector<std::int32_t> clearing_removed;
  QualityVector cone_quality;
  QualityVector trial_quality;
  QualityVector cavity_before_quality;
  std::vector<std::int32_t> ring_cells;
  std::vector<std::int32_t> ring_vertices;
  FlatHashSet<std::int32_t> ring_members;
  std::vector<std::int32_t> star_cells;
  FlatHashSet<std::int32_t> star_members;
  std::vector<PreparedRelocationCell> relocation_plan;
  QualityVector before_quality;
  QualityVector after_quality;
  std::vector<TetEditCell> replacement_cells;
  std::vector<std::int32_t> star_probe;
  std::vector<std::int32_t> vertex_neighbors;
  std::vector<std::int32_t> changed_slots;
  QualityVector shape_before;
  QualityVector shape_current;
  QualityVector shape_trial;
  std::vector<PreparedRelocationCell> shape_plan;
  FlatHashSet<std::uint64_t> shape_refused;
  std::vector<std::uint64_t> clearing_order;
  std::vector<std::uint64_t> shape_order;
  std::int64_t inserted_vertices = 0;
  std::int64_t collapsed_vertices = 0;
  std::int64_t relocated_vertices = 0;
};

}  // namespace

bool edge_ring_workspace_bytes(std::size_t valence, std::uint64_t& bytes) {
  EdgeRemovalScratch empty;
  RingStorage shape{};
  return ring_storage(valence, shape) && ring_peak(shape, empty, bytes);
}

static std::int32_t fatal_edit_error(TetEditStatus status) noexcept {
  if (status == TetEditStatus::kAllocationFailure) return PHX_MC_ALLOCATION_FAILURE;
  if (status == TetEditStatus::kIndexOverflow) return PHX_MC_INDEX_RANGE_ERROR;
  if (status == TetEditStatus::kWorkspaceRefused) return PHX_MC_CAPACITY_EXCEEDED;
  if (status == TetEditStatus::kStaleGeneration) return PHX_MC_INTERNAL_ERROR;
  return PHX_MC_OK;
}

static void refresh_slot_sizes(const TetMesh& mesh, std::vector<double>& slot_sizes) {
  slot_sizes.assign(mesh.vertex_slot_count(), 0.0);
  for (std::size_t slot = 0; slot < slot_sizes.size(); ++slot) {
    const std::int32_t local = static_cast<std::int32_t>(slot);
    if (!mesh.live_vertex(local)) continue;
    slot_sizes[slot] = mesh.vertex_size(local);
  }
}

// Whole-boundary retessellation: the fan from the boundary vertices'
// centroid over every boundary face replaces the whole mesh when that
// improves its sorted score vector. It discards every interior vertex and
// checks every pair of boundary faces for an exact embedding, so it is a
// repair for a coarse boundary only: it is tried on boundaries of at most
// kRetessellationFaceLimit faces, which bounds that quadratic check.
static std::int32_t retessellate_coarse_boundary(TetMesh& mesh, const ImproveMeshAccess& access,
                                                 const TetQualityRequest& request,
                                                 std::vector<double>& slot_sizes) {
  constexpr std::size_t kRetessellationFaceLimit = 256;
  if (access.facets->size() > kRetessellationFaceLimit) return PHX_MC_OK;
  TetMeshSnapshot initial;
  if (access.snapshot_internal(mesh, initial, false) != TetEditStatus::kApplied) {
    return PHX_MC_INTERNAL_ERROR;
  }
  bool has_unmet_quality = false;
  QualityVector before_cavity_quality;
  before_cavity_quality.reserve(initial.cells.size());
  for (const TetSnapshotCell& cell : initial.cells) {
    const std::int32_t slot = mesh.cell_slot(cell.id);
    if (!mesh.complex().live(slot) || is_ghost(mesh.tet(slot))) return PHX_MC_INTERNAL_ERROR;
    LocalCell vertices{};
    std::copy_n(mesh.tet(slot).v, 4, vertices.begin());
    const FlipQuality quality = local_flip_quality(mesh, vertices, request);
    if (quality.validity_class < 0) return PHX_MC_INVALID_INPUT;
    before_cavity_quality.push_back(quality);
    has_unmet_quality = has_unmet_quality || !cell_quality_meets_target(quality);
  }
  sort_quality_vector(before_cavity_quality);
  TetEdit operation;
  if (!has_unmet_quality ||
      !make_fixed_boundary_star_retriangulation(mesh, initial, *access.next_vertex_id,
                                                *access.next_cell_id, operation)) {
    return PHX_MC_OK;
  }
  // The fan center's size target interpolates the boundary vertices'.
  double center_size = 0.0;
  for (const TetVertexAncestry& ancestor : operation.changed_vertices.front().ancestry) {
    const double size = vertex_size(request, mesh.vertex_slot(ancestor.source_vertex_id));
    if (!(size > 0.0)) {
      center_size = 0.0;
      break;
    }
    center_size += ancestor.weight * size;
  }
  QualityVector after_cavity_quality;
  after_cavity_quality.reserve(operation.replacement_cells.size());
  for (const TetEditCell& cell : operation.replacement_cells) {
    std::array<const double*, 4> points{};
    std::array<double, 4> sizes{};
    for (int corner = 0; corner < 3; ++corner) {
      const std::int32_t slot = mesh.vertex_slot(cell.vertices[static_cast<std::size_t>(corner)]);
      if (!mesh.live_vertex(slot)) return PHX_MC_INTERNAL_ERROR;
      points[static_cast<std::size_t>(corner)] = mesh.point(slot);
      sizes[static_cast<std::size_t>(corner)] = vertex_size(request, slot);
    }
    points[3] = operation.changed_vertices.front().carrier.data();
    sizes[3] = center_size;
    CellMeasure measure;
    if (!measure_cell(mesh, points, cell_size_target(sizes), measure, request.upper_angle_cosine)) {
      return PHX_MC_OK;
    }
    after_cavity_quality.push_back(quality_from_measure(measure, request));
  }
  sort_quality_vector(after_cavity_quality);
  // This whole-mesh retessellation would discard every interior vertex,
  // so it may create no cell beyond its size target at all. Its cavity is
  // the whole mesh, whose minimum it therefore holds.
  double whole_minimum = 1.0;
  for (const FlipQuality& quality : before_cavity_quality) {
    if (quality.validity_class == kAboveDeterminantFloor) {
      whole_minimum = std::min(whole_minimum, quality.primary);
    }
  }
  if (!improves_quality_vector(before_cavity_quality, after_cavity_quality, 1.0, whole_minimum)) {
    return PHX_MC_OK;
  }
  TetEditBatch batch;
  batch.expected_generation = mesh.generation();
  batch.source_revision = mesh.source_revision();
  batch.frame_id = mesh.frame_id();
  batch.identity_bound = mesh.identity_bound();
  batch.source_id = mesh.source_id();
  batch.source_map_id = mesh.source_map_id();
  batch.periodic_identity = mesh.periodic_identity();
  const std::uint64_t center_id = operation.changed_vertices.front().id;
  batch.operations.push_back(std::move(operation));
  std::vector<TetEditResult> results;
  const TetEditStatus status = mesh.apply_edit_batch(batch, results);
  if (status == TetEditStatus::kAllocationFailure) return PHX_MC_ALLOCATION_FAILURE;
  if (status == TetEditStatus::kIndexOverflow) return PHX_MC_INDEX_RANGE_ERROR;
  if (status == TetEditStatus::kStaleGeneration) return PHX_MC_INTERNAL_ERROR;
  if (status != TetEditStatus::kApplied) return PHX_MC_OK;
  if (results.size() != 1 || results.front().status != TetEditStatus::kApplied) {
    return PHX_MC_INTERNAL_ERROR;
  }
  if (center_size > 0.0) access.set_vertex_size(mesh, mesh.vertex_slot(center_id), center_size);
  refresh_slot_sizes(mesh, slot_sizes);
  return PHX_MC_OK;
}

static void touch_vertex(ImproveState& state, std::uint64_t vertex_id) {
  state.pending_vertices.push(vertex_id);
  const std::int32_t slot = state.mesh.vertex_slot(vertex_id);
  if (slot < 0) return;
  if (state.vertex_clock.size() <= static_cast<std::size_t>(slot)) {
    state.vertex_clock.resize(state.mesh.vertex_slot_count(), 0);
  }
  state.vertex_clock[static_cast<std::size_t>(slot)] = ++state.edit_clock;
}

static bool refusal_stands(const ImproveState& state, const EdgeRefusal& refusal) {
  return refusal.minimum_score == state.request.minimum_score &&
         std::all_of(refusal.vertices.begin(), refusal.vertices.end(), [&](std::int32_t slot) {
           return static_cast<std::size_t>(slot) >= state.vertex_clock.size() ||
                  state.vertex_clock[static_cast<std::size_t>(slot)] <= refusal.clock;
         });
}

// Measures the live finite cell at `slot`, whose ID is `id`.
static bool screen_slot(ImproveState& state, std::int32_t slot, std::uint64_t id) {
  if (state.violating_slots.size() <= static_cast<std::size_t>(slot)) {
    state.violating_slots.resize(state.mesh.complex().tets.size(), 0);
    state.cell_quality.resize(state.mesh.complex().tets.size());
  }
  LocalCell vertices{};
  std::copy_n(state.mesh.tet(slot).v, 4, vertices.begin());
  if (!state.mesh.metric_active() &&
      clearly_meets_targets({state.mesh.point(vertices[0]), state.mesh.point(vertices[1]),
                             state.mesh.point(vertices[2]), state.mesh.point(vertices[3])},
                            state.request, state.dihedral_sine_squared)) {
    state.violating_slots[static_cast<std::size_t>(slot)] = 0;
    state.cell_quality.defer(static_cast<std::size_t>(slot));
    return true;
  }
  const FlipQuality quality = local_flip_quality(state.mesh, vertices, state.request);
  if (quality.validity_class < 0) return false;
  const bool violating = !cell_quality_meets_target(quality);
  state.violating_slots[static_cast<std::size_t>(slot)] = violating ? 1 : 0;
  state.cell_quality.set(static_cast<std::size_t>(slot), quality);
  if (violating) {
    state.pending_cells.push(id);
    state.violating_ids.push_back(id);
  }
  if (quality.validity_class == kBelowDeterminantFloor) state.below_floor_cells.push_back(id);
  if (quality.validity_class == kAboveDeterminantFloor && quality.primary < 1.0) {
    state.unmet_scores.push({quality.primary, id});
  }
  return true;
}

// Sets request.minimum_score, the residual order's mesh minimum, from the
// heap: an entry is current while its cell lives with that cached score
// (every cell is measured when created or moved), and stale entries are
// dropped. Each topology and vertex step applies at most one edit and
// judges none after it, so refreshing before each step keeps the minimum
// current at every judgment.
static void refresh_minimum_score(ImproveState& state) {
  while (!state.unmet_scores.empty()) {
    const auto [score, id] = state.unmet_scores.top();
    const std::int32_t slot = state.mesh.cell_slot(id);
    if (slot >= 0 && state.mesh.complex().live(slot) && !is_ghost(state.mesh.tet(slot)) &&
        static_cast<std::size_t>(slot) < state.cell_quality.size()) {
      const FlipQuality& quality = state.cell_quality[static_cast<std::size_t>(slot)];
      if (quality.validity_class == kAboveDeterminantFloor && quality.primary == score) {
        state.request.minimum_score = score;
        return;
      }
    }
    state.unmet_scores.pop();
  }
  state.request.minimum_score = 1.0;
}

static bool enqueue_violating_cell(ImproveState& state, std::uint64_t id) {
  const std::int32_t slot = state.mesh.cell_slot(id);
  if (!state.mesh.complex().live(slot) || is_ghost(state.mesh.tet(slot))) return true;
  return screen_slot(state, slot, id);
}

static bool enqueue_affected(ImproveState& state, std::span<const std::uint64_t> ids) {
  for (std::uint64_t id : ids) {
    if (!enqueue_violating_cell(state, id)) return false;
  }
  return true;
}

// A vertex edit changes its star cells and the face-neighbor candidates of
// every cell on the star boundary.
static bool enqueue_vertex_edit(ImproveState& state, std::span<const std::int32_t> slots) {
  for (std::int32_t slot : slots) {
    if (!state.mesh.complex().live(slot) || is_ghost(state.mesh.tet(slot))) return false;
    if (!enqueue_violating_cell(state, state.mesh.cell_id(slot))) return false;
    for (std::int32_t neighbor : state.mesh.tet(slot).n) {
      if (!state.mesh.complex().live(neighbor) || is_ghost(state.mesh.tet(neighbor))) continue;
      if (!enqueue_violating_cell(state, state.mesh.cell_id(neighbor))) return false;
    }
  }
  return true;
}

// Compacts violating_ids to the live cells that miss a target now, sorted by
// ID (every such cell is listed; see violating_slots).
static void compact_violating_ids(ImproveState& state) {
  std::sort(state.violating_ids.begin(), state.violating_ids.end());
  state.violating_ids.erase(std::unique(state.violating_ids.begin(), state.violating_ids.end()),
                            state.violating_ids.end());
  std::erase_if(state.violating_ids, [&](std::uint64_t logical_id) {
    const std::int32_t slot = state.mesh.cell_slot(logical_id);
    return !state.mesh.complex().live(slot) || is_ghost(state.mesh.tet(slot)) ||
           state.violating_slots[static_cast<std::size_t>(slot)] == 0;
  });
}

static TetEditStatus apply_quality_flip(ImproveState& state,
                                        std::span<const std::int32_t> removed_slots,
                                        std::span<const LocalCell> replacement_cells,
                                        TetEditKind kind,
                                        std::vector<std::uint64_t>& affected_cells) {
  const TetEditStatus prepared = prepare_quality_reconnection(
      state.mesh, removed_slots, replacement_cells, *state.access.next_cell_id, kind,
      state.flip_operation, state.flip_boundary_neighbors, state.recon_scratch);
  if (prepared != TetEditStatus::kApplied) {
    return prepared;
  }
  const TetEditStatus status =
      state.incidence.replace_cavity(state.mesh, state.flip_operation, nullptr);
  if (status != TetEditStatus::kApplied) return status;
  affected_cells.clear();
  affected_cells.reserve(state.flip_operation.replacement_cells.size() +
                         state.flip_boundary_neighbors.size());
  for (const TetEditCell& cell : state.flip_operation.replacement_cells) {
    affected_cells.push_back(cell.id);
    for (std::uint64_t vertex : cell.vertices)
      touch_vertex(state, vertex);
  }
  affected_cells.insert(affected_cells.end(), state.flip_boundary_neighbors.begin(),
                        state.flip_boundary_neighbors.end());
  std::sort(affected_cells.begin(), affected_cells.end());
  affected_cells.erase(std::unique(affected_cells.begin(), affected_cells.end()),
                       affected_cells.end());
  return TetEditStatus::kApplied;
}

// `seed`: a cell that may hold the edge, where the search for its cells starts.
static TetEditStatus try_edge_removal(ImproveState& state, std::int32_t first, std::int32_t second,
                                      std::int32_t seed, std::vector<std::uint64_t>& affected) {
  const LogicalEdgeKey key =
      sorted_logical_edge(state.mesh.vertex_id(first), state.mesh.vertex_id(second));
  const auto refused = state.edge_refusals.find(key);
  if (refused != state.edge_refusals.end() && refusal_stands(state, refused->second)) {
    return refused->second.status;
  }
  const auto refuse = [&](TetEditStatus status) {
    EdgeRefusal& refusal = state.edge_refusals[key];
    refusal.clock = state.edit_clock;
    refusal.minimum_score = state.request.minimum_score;
    refusal.status = status;
    refusal.vertices.assign({first, second});
    refusal.vertices.insert(refusal.vertices.end(), state.edge_scratch.ring.begin(),
                            state.edge_scratch.ring.end());
    return status;
  };
  state.edge_scratch.ring.clear();
  const std::span<const std::int32_t> no_removed;
  const std::int32_t start =
      state.incidence.edge_cell_outside(state.mesh, first, second, no_removed, seed);
  if (start < 0) return refuse(TetEditStatus::kRejectedTopology);
  const TetEditStatus proposal =
      make_edge_removal_proposal(state.mesh, state.incidence, start, first, second, state.request,
                                 state.cell_quality, state.source_edges, state.edge_scratch);
  if (proposal == TetEditStatus::kWorkspaceRefused || proposal == TetEditStatus::kIndexOverflow)
    return proposal;
  if (proposal != TetEditStatus::kApplied) return refuse(proposal);
  const TetEditKind kind = state.edge_scratch.removed_slots.size() == 3
                               ? TetEditKind::kFlip32
                               : TetEditKind::kRingReconnect;
  return apply_quality_flip(state, state.edge_scratch.removed_slots,
                            state.edge_scratch.replacement_cells, kind, affected);
}

// Sorted score vector of the cone from `candidate` over the boundary faces
// of the star-shaped cavity `cells` (membership `members`); the new vertex's
// size target interpolates at the candidate as the target of the cell
// `slot` being improved (unconstrained if that cell is). False when a cone
// cell is not exactly positive or not measurable.
template <class MemberSet>
static bool measure_cone(const ImproveState& state, std::int32_t slot, const double* candidate,
                         std::span<const std::int32_t> cells, const MemberSet& members,
                         QualityVector& quality) {
  const double target = slots_size_target(state.request, state.mesh.tet(slot).v);
  const double candidate_size = std::isfinite(target) ? target : 0.0;
  quality.clear();
  for (std::int32_t cell : cells) {
    const Tetrahedron& tetrahedron = state.mesh.tet(cell);
    for (int face = 0; face < 4; ++face) {
      if (members.contains(tetrahedron.n[face])) continue;
      std::array<const double*, 4> points{};
      std::array<double, 4> sizes{};
      for (int corner = 0; corner < 4; ++corner) {
        points[corner] = corner == face ? candidate : state.mesh.point(tetrahedron.v[corner]);
        sizes[corner] =
            corner == face ? candidate_size : vertex_size(state.request, tetrahedron.v[corner]);
      }
      CellMeasure measure;
      if (!measure_cell(state.mesh, points, cell_size_target(sizes), measure,
                        state.request.upper_angle_cosine)) {
        return false;
      }
      quality.push_back(quality_from_measure(measure, state.request));
    }
  }
  sort_quality_vector(quality);
  return true;
}

// Cones the star-shaped cavity `cells` (membership `members`) to a new
// interior vertex at `candidate` when the cone's sorted score vector
// strictly improves on the cavity's, under the same rule as every other
// edit; a clearing insertion (try_clearing_insertion) instead needs only
// admissible cone cells. The cone removes the buried free vertices
// `removed` (sorted slots). `slot` is the cell being improved.
template <class MemberSet>
static TetEditStatus cone_insertion(ImproveState& state, std::int32_t slot, const double* candidate,
                                    std::span<const std::int32_t> cells, const MemberSet& members,
                                    std::span<const std::int32_t> removed, bool clearing) {
  for (int axis = 0; axis < 3; ++axis) {
    if (!std::isfinite(candidate[axis]) || !coordinate_in_domain(candidate[axis])) {
      return TetEditStatus::kInvalidGeometry;
    }
  }
  if (*state.access.next_vertex_id == std::numeric_limits<std::uint64_t>::max() ||
      !quality_vector_for_slots(state.mesh, cells, state.cell_quality, state.insertion_before)) {
    return TetEditStatus::kRejectedTopology;
  }
  const double target = slots_size_target(state.request, state.mesh.tet(slot).v);
  const double candidate_size = std::isfinite(target) ? target : 0.0;
  if (!measure_cone(state, slot, candidate, cells, members, state.insertion_after)) {
    return TetEditStatus::kRejectedTopology;
  }
  const double size_excess_bound = admissible_size_excess(state.insertion_before, state.request);
  if (clearing ? !std::all_of(state.insertion_after.begin(), state.insertion_after.end(),
                              [&](const FlipQuality& quality) {
                                return admissible_cell(quality, size_excess_bound);
                              })
               : !improves_quality_vector(state.insertion_before, state.insertion_after,
                                          size_excess_bound, state.request.minimum_score)) {
    return TetEditStatus::kRejectedTopology;
  }
  TetEditVertex inserted;
  inserted.id = *state.access.next_vertex_id;
  std::copy_n(candidate, 3, inserted.carrier.begin());
  const TetEditStatus status =
      state.incidence.insert_cone(state.mesh, inserted, cells, removed, state.inserted_cells);
  if (status != TetEditStatus::kApplied) return status;
  // The commit erased the removed vertices' size entries.
  for (std::int32_t vertex : removed)
    state.slot_sizes[static_cast<std::size_t>(vertex)] = 0.0;
  if (candidate_size > 0.0) {
    state.access.set_vertex_size(state.mesh, state.mesh.vertex_slot(inserted.id), candidate_size);
  }
  state.slot_sizes.resize(state.mesh.vertex_slot_count(), 0.0);
  state.slot_sizes[static_cast<std::size_t>(state.mesh.vertex_slot(inserted.id))] = candidate_size;
  state.created_slots.clear();
  state.created_slots.reserve(state.inserted_cells.size());
  for (std::uint64_t id : state.inserted_cells) {
    const std::int32_t created = state.mesh.cell_slot(id);
    state.created_slots.push_back(created);
    for (std::int32_t vertex : state.mesh.tet(created).v) {
      touch_vertex(state, state.mesh.vertex_id(vertex));
    }
  }
  if (!enqueue_vertex_edit(state, state.created_slots)) return TetEditStatus::kStaleGeneration;
  ++state.inserted_vertices;
  state.collapsed_vertices += static_cast<std::int64_t>(removed.size());
  return TetEditStatus::kApplied;
}

// Insertion at `candidate` into its star-shaped cavity walked to from
// `slot` (TetMesh::insertion_cavity).
static TetEditStatus try_insertion(ImproveState& state, std::int32_t slot,
                                   const double* candidate) {
  for (int axis = 0; axis < 3; ++axis) {
    if (!std::isfinite(candidate[axis]) || !coordinate_in_domain(candidate[axis])) {
      return TetEditStatus::kInvalidGeometry;
    }
  }
  if (state.access.insertion_cavity(state.mesh, slot, candidate, true, state.insertion,
                                    &state.segment_index) != TetCavityStatus::kFound) {
    return TetEditStatus::kRejectedTopology;
  }
  return cone_insertion(state, slot, candidate, state.insertion.cells, state.insertion.members, {},
                        false);
}

// Clearing insertion of the below-floor cell `slot` at `candidate`. The
// cavity grows from `slot` by visibility: a cavity face whose cone cell
// from `candidate` is not admissible (not exactly positive, not measurable,
// or below the determinant floor) takes the cell beyond it into the cavity,
// unless that face is constrained or on the hull, or the cell lies in
// another region, which refuses the candidate. Every face the growth leaves
// on the cavity boundary therefore cones admissibly. All cone cells being
// exactly positive, every ray from the candidate leaves the cavity once and
// never enters it, so the cone tiles the cavity (the commit rechecks
// positivity exactly). The cone replaces `slot` and creates no below-floor
// cell, so it lowers the mesh's count of below-floor cells; it is accepted
// on that alone (see the termination argument at run_improvement_loop). The
// vertices it buries (those no longer on the cavity boundary) are removed,
// and each must be free (free_interior_vertex: no source vertex, boundary
// vertex or protected vertex is ever removed). This removes the interior
// recovery Steiner points that crowd a constrained segment between nearly
// coplanar needle source faces, where every cell around them is flat, no
// cone over one vertex star or edge ring clears the floor, and every
// collapse onto a neighbor leaves a flat cell. Growth adds a distinct cell
// of the finite mesh at each step and tests each face once, so it ends
// after at most as many steps as the mesh has cells.
static TetEditStatus try_clearing_insertion(ImproveState& state, std::int32_t slot,
                                            const double* candidate) {
  for (int axis = 0; axis < 3; ++axis) {
    if (!std::isfinite(candidate[axis]) || !coordinate_in_domain(candidate[axis])) {
      return TetEditStatus::kInvalidGeometry;
    }
  }
  const std::int32_t region = state.mesh.complex().region(slot);
  state.clearing_cells.assign(1, slot);
  state.clearing_members.clear();
  state.clearing_members.insert(slot);
  for (std::size_t next = 0; next < state.clearing_cells.size(); ++next) {
    const std::int32_t cell = state.clearing_cells[next];
    for (int face = 0; face < 4; ++face) {
      const std::int32_t outside = state.mesh.tet(cell).n[face];
      if (state.clearing_members.contains(outside)) continue;
      std::array<const double*, 4> points{};
      for (int corner = 0; corner < 4; ++corner) {
        points[static_cast<std::size_t>(corner)] =
            corner == face ? candidate : state.mesh.point(state.mesh.tet(cell).v[corner]);
      }
      CellMeasure measure;
      if (measure_cell(state.mesh, points, std::numeric_limits<double>::infinity(), measure,
                       state.request.upper_angle_cosine) &&
          quality_from_measure(measure, state.request).validity_class == kAboveDeterminantFloor) {
        continue;
      }
      if (state.mesh.complex().constraint(cell, face) != kNoConstraint ||
          !state.mesh.complex().live(outside) || is_ghost(state.mesh.tet(outside)) ||
          state.mesh.complex().region(outside) != region) {
        return TetEditStatus::kRejectedTopology;
      }
      state.clearing_members.insert(outside);
      state.clearing_cells.push_back(outside);
    }
  }
  state.clearing_kept.clear();
  for (std::int32_t cell : state.clearing_cells) {
    for (int face = 0; face < 4; ++face) {
      if (state.clearing_members.contains(state.mesh.tet(cell).n[face])) continue;
      for (int corner = 0; corner < 4; ++corner) {
        if (corner != face) state.clearing_kept.push_back(state.mesh.tet(cell).v[corner]);
      }
    }
  }
  std::sort(state.clearing_kept.begin(), state.clearing_kept.end());
  state.clearing_removed.clear();
  for (std::int32_t cell : state.clearing_cells) {
    for (std::int32_t vertex : state.mesh.tet(cell).v) {
      if (std::binary_search(state.clearing_kept.begin(), state.clearing_kept.end(), vertex)) {
        continue;
      }
      if (!free_interior_vertex(state.mesh, vertex)) return TetEditStatus::kRejectedTopology;
      state.clearing_removed.push_back(vertex);
    }
  }
  std::sort(state.clearing_removed.begin(), state.clearing_removed.end());
  state.clearing_removed.erase(
      std::unique(state.clearing_removed.begin(), state.clearing_removed.end()),
      state.clearing_removed.end());
  return cone_insertion(state, slot, candidate, state.clearing_cells, state.clearing_members,
                        state.clearing_removed, true);
}

// Cones the star-shaped cavity `cells` (membership `members`) of the cell
// `slot` to a new vertex in its kernel, found from `seeds` with the first
// step `initial_step`.
static TetEditStatus try_kernel_cone(ImproveState& state, std::int32_t slot,
                                     std::span<const std::int32_t> cells,
                                     const FlatHashSet<std::int32_t>& members,
                                     std::span<const std::array<double, 3>> seeds,
                                     double initial_step) {
  std::array<double, 3> candidate{};
  if (!quality_vector_for_slots(state.mesh, cells, state.cell_quality,
                                state.cavity_before_quality) ||
      !cavity_kernel_point(state.mesh, cells, members, seeds, initial_step, candidate) ||
      !measure_cone(state, slot, candidate.data(), cells, members, state.cone_quality)) {
    return TetEditStatus::kRejectedTopology;
  }
  // The kernel point only keeps clear of every cavity face; a cone from it
  // over a nearly flat cavity can be worse than the cells it replaces, or
  // exceed the size gate. A pattern search over the kernel then moves the
  // point only to a strictly better cone in the order the edit is judged
  // by: a cone whose cells all pass the gates (determinant floor, the size
  // excess the removed cells admit) beats one that does not, and otherwise
  // the larger sorted score vector wins. Its 26 directions are the nonzero
  // offsets of {-1, 0, 1}^3, so it also follows the diagonal ridges along
  // which two cone cells' scores tie, where axis moves alone stall. Steps
  // halve from the kernel search's first step down to 2^-20 of it, where
  // scores are resolved to their quantum anyway; each step length allows
  // at most kMovesPerStep moves, so the search makes at most
  // 26 * kHalvings * (kMovesPerStep + 1) cone measurements.
  const double size_excess_bound =
      admissible_size_excess(state.cavity_before_quality, state.request);
  const auto admissible_cone = [&](const QualityVector& cone) {
    return std::all_of(cone.begin(), cone.end(), [&](const FlipQuality& quality) {
      return admissible_cell(quality, size_excess_bound);
    });
  };
  bool candidate_admissible = admissible_cone(state.cone_quality);
  constexpr int kHalvings = 20;
  constexpr int kMovesPerStep = 16;
  double step = initial_step;
  for (int halving = 0; halving < kHalvings; ++halving, step *= 0.5) {
    for (int move = 0; move < kMovesPerStep; ++move) {
      bool moved = false;
      for (int direction = 0; direction < 27 && !moved; ++direction) {
        if (direction == 13) continue;  // the zero offset
        std::array<double, 3> trial = candidate;
        bool inside = true;
        std::array<double, 3> displacement{};
        for (int axis = 0, code = direction; axis < 3; ++axis, code /= 3) {
          displacement[axis] = static_cast<double>(code % 3 - 1) * step;
        }
        if (state.mesh.metric_active()) {
          displacement = state.mesh.metric_inverse_transform(displacement);
        }
        for (int axis = 0; axis < 3; ++axis) {
          trial[axis] += displacement[axis];
          inside = inside && coordinate_in_domain(trial[axis]);
        }
        if (!inside ||
            !measure_cone(state, slot, trial.data(), cells, members, state.trial_quality)) {
          continue;
        }
        const bool trial_admissible = admissible_cone(state.trial_quality);
        if (trial_admissible != candidate_admissible
                ? !trial_admissible
                : !quality_vector_less(state.cone_quality, state.trial_quality)) {
          continue;
        }
        candidate = trial;
        candidate_admissible = trial_admissible;
        state.cone_quality.swap(state.trial_quality);
        moved = true;
      }
      if (!moved) break;
    }
  }
  return cone_insertion(state, slot, candidate.data(), cells, members, {}, false);
}

// Edge-ring insertion: replaces the closed ring of the unconstrained edge
// (`first`, `second`) by the cone from a new vertex in the ring's kernel.
// Every point of the open edge sees each ring face with the sign of its
// ring cell, so the kernel is nonempty, and the cone removes the edge
// without touching the ring's boundary (constrained faces included). This
// is the edit that removes a flat cell whose four vertices lie on a fixed
// boundary: its two constrained faces split a planar quad along one
// diagonal, no flip can remove it (a 2-3 flip across either free face
// inverts a cell, and the free diagonal's ring admits no positive
// retriangulation without a new point), and no circumsphere insertion
// cavity contains it (its circumsphere degenerates to the half-space
// beyond the boundary).
static TetEditStatus try_edge_ring_insertion(ImproveState& state, std::int32_t slot,
                                             std::int32_t first, std::int32_t second) {
  if (state.source_edges.contains(
          sorted_logical_edge(state.mesh.vertex_id(first), state.mesh.vertex_id(second)))) {
    return TetEditStatus::kRejectedTopology;
  }
  const std::span<const std::int32_t> no_removed;
  const std::int32_t start =
      state.incidence.edge_cell_outside(state.mesh, first, second, no_removed, slot);
  if (start < 0 || !collect_edge_ring(state.mesh, start, first, second, state.ring_cells,
                                      state.ring_vertices, state.mesh.complex().tets.size())) {
    return TetEditStatus::kRejectedTopology;
  }
  state.ring_members.clear();
  for (std::int32_t cell : state.ring_cells)
    state.ring_members.insert(cell);
  std::array<std::array<double, 3>, 2> seeds{};
  const double* first_point = state.mesh.point(first);
  const double* second_point = state.mesh.point(second);
  std::array<double, 3> edge_delta{};
  for (int axis = 0; axis < 3; ++axis) {
    seeds[0][axis] = 0.5 * (first_point[axis] + second_point[axis]);
    double sum = first_point[axis] + second_point[axis];
    for (std::int32_t vertex : state.ring_vertices)
      sum += state.mesh.point(vertex)[axis];
    seeds[1][axis] = sum / static_cast<double>(state.ring_vertices.size() + 2);
    edge_delta[axis] = second_point[axis] - first_point[axis];
  }
  const double edge_length_squared = state.mesh.metric_dot(edge_delta, edge_delta);
  return try_kernel_cone(state, slot, state.ring_cells, state.ring_members, seeds,
                         0.25 * std::sqrt(edge_length_squared));
}

// Vertex-star insertion cones instead the star of one of the cell's
// vertices. For a vertex on a fixed boundary the vertex stays (its
// constrained faces bound the star) while every interior edge from it is
// replaced: a flat cell spanning two constrained faces at a folded rim,
// whose single free edge's ring admits no better cone, is removed this
// way. The commit refuses a star whose removal would drop a vertex, a
// constrained face or segment, or mix regions (TetMesh::insert_local_cone).
static TetEditStatus try_vertex_star_insertion(ImproveState& state, std::int32_t slot,
                                               std::int32_t vertex) {
  const LocalIncidence::Star star = state.incidence.vertex_star(vertex);
  state.star_cells.assign(star.cells().begin(), star.cells().end());
  if (state.star_cells.empty()) return TetEditStatus::kRejectedTopology;
  state.star_members.clear();
  for (std::int32_t cell : state.star_cells)
    state.star_members.insert(cell);
  // Seeds: the centroid of the star's cell centroids and of the cell being
  // improved; the first step is a quarter of the longest edge at `vertex`.
  std::array<std::array<double, 3>, 2> seeds{};
  const double* center = state.mesh.point(vertex);
  double longest_squared = 0.0;
  for (std::int32_t cell : state.star_cells) {
    for (std::int32_t corner : state.mesh.tet(cell).v) {
      std::array<double, 3> delta{};
      for (int axis = 0; axis < 3; ++axis) {
        const double coordinate = state.mesh.point(corner)[axis];
        seeds[0][axis] += 0.25 * coordinate / static_cast<double>(state.star_cells.size());
        delta[axis] = coordinate - center[axis];
      }
      longest_squared = std::max(longest_squared, state.mesh.metric_dot(delta, delta));
    }
  }
  for (std::int32_t corner : state.mesh.tet(slot).v) {
    for (int axis = 0; axis < 3; ++axis)
      seeds[1][axis] += 0.25 * state.mesh.point(corner)[axis];
  }
  return try_kernel_cone(state, slot, state.star_cells, state.star_members, seeds,
                         0.25 * std::sqrt(longest_squared));
}

// Centroid of the unique vertices of `slot` and its live finite face neighbors,
// accumulated in ascending vertex-slot order to preserve deterministic FP sums.
static std::array<double, 3> face_neighborhood_centroid(const TetMesh& mesh, std::int32_t slot,
                                                        const LocalCell& current) {
  std::array<std::int32_t, 20> vertices{};
  std::size_t count = 4;
  std::copy_n(current.begin(), 4, vertices.begin());
  for (std::int32_t neighbor : mesh.tet(slot).n) {
    if (!mesh.complex().live(neighbor) || is_ghost(mesh.tet(neighbor))) continue;
    const std::int32_t* neighbor_verts = mesh.tet(neighbor).v;
    for (int corner = 0; corner < 4; ++corner)
      vertices[count++] = neighbor_verts[corner];
  }
  std::sort(vertices.begin(), vertices.begin() + static_cast<std::ptrdiff_t>(count));
  count = static_cast<std::size_t>(
      std::unique(vertices.begin(), vertices.begin() + static_cast<std::ptrdiff_t>(count)) -
      vertices.begin());
  std::array<double, 3> centroid{};
  for (std::size_t index = 0; index < count; ++index) {
    const double* point = mesh.point(vertices[index]);
    for (int axis = 0; axis < 3; ++axis)
      centroid[axis] += point[axis];
  }
  for (double& value : centroid)
    value /= static_cast<double>(count);
  return centroid;
}

static std::size_t collect_topology_insertion_candidates(
    const TetMesh& mesh, std::int32_t slot, const LocalCell& current,
    std::array<std::array<double, 3>, 8>& candidates) {
  std::size_t candidate_count = 0;
  std::array<const double*, 4> points{};
  std::array<double, 3> cell_centroid{};
  for (int corner = 0; corner < 4; ++corner) {
    points[corner] = mesh.point(current[corner]);
    for (int axis = 0; axis < 3; ++axis)
      cell_centroid[axis] += 0.25 * points[corner][axis];
  }
  std::array<std::array<double, 3>, 4> physical{};
  std::array<const double*, 4> measured = points;
  if (mesh.metric_active()) {
    for (int corner = 1; corner < 4; ++corner) {
      physical[corner] =
          mesh.metric_transform({points[corner][0] - points[0][0], points[corner][1] - points[0][1],
                                 points[corner][2] - points[0][2]});
    }
    for (int corner = 0; corner < 4; ++corner)
      measured[corner] = physical[corner].data();
  }
  geometry::TetrahedronShape shape;
  if (geometry::tetrahedron_shape(measured.data(), shape)) {
    if (mesh.metric_active()) {
      shape.circumcenter = mesh.metric_inverse_transform(shape.circumcenter);
      for (int axis = 0; axis < 3; ++axis)
        shape.circumcenter[axis] += points[0][axis];
    }
    candidates[candidate_count++] = shape.circumcenter;
    for (const double fraction : {0.5, 0.25}) {
      std::array<double, 3>& off_center = candidates[candidate_count++];
      for (int axis = 0; axis < 3; ++axis) {
        off_center[axis] =
            cell_centroid[axis] + fraction * (shape.circumcenter[axis] - cell_centroid[axis]);
      }
    }
  }
  for (int face = 0; face < 4; ++face) {
    if (mesh.complex().constraint(slot, face) == kNoConstraint) continue;
    std::int32_t facet[3];
    oriented_facet(mesh.tet(slot).v, face, facet);
    if (face_minimum_radius_apex(mesh, facet, points[face], candidates[candidate_count])) {
      ++candidate_count;
    }
  }
  candidates[candidate_count++] = face_neighborhood_centroid(mesh, slot, current);
  return candidate_count;
}

static std::int32_t try_ring_and_star_insertion(ImproveState& state, std::int32_t slot,
                                                const LocalCell& current,
                                                std::span<const TopologyEdgeOrder> edges,
                                                std::uint64_t logical_id, bool& applied) {
  applied = false;
  for (const TopologyEdgeOrder& edge : edges) {
    const TetEditStatus status = try_edge_ring_insertion(state, slot, edge.first, edge.second);
    const std::int32_t error = fatal_edit_error(status);
    if (error != PHX_MC_OK) return error;
    if (status == TetEditStatus::kApplied) {
      applied = true;
      return enqueue_violating_cell(state, logical_id) ? PHX_MC_OK : PHX_MC_INTERNAL_ERROR;
    }
  }
  std::array<std::int32_t, 4> star_order = current;
  std::sort(star_order.begin(), star_order.end(), [&](std::int32_t first, std::int32_t second) {
    return state.mesh.vertex_id(first) < state.mesh.vertex_id(second);
  });
  for (std::int32_t vertex : star_order) {
    const TetEditStatus status = try_vertex_star_insertion(state, slot, vertex);
    const std::int32_t error = fatal_edit_error(status);
    if (error != PHX_MC_OK) return error;
    if (status == TetEditStatus::kApplied) {
      applied = true;
      return enqueue_violating_cell(state, logical_id) ? PHX_MC_OK : PHX_MC_INTERNAL_ERROR;
    }
  }
  return PHX_MC_OK;
}

static std::int32_t run_topology_step(ImproveState& state, std::uint64_t logical_id) {
  const std::int32_t slot = state.mesh.cell_slot(logical_id);
  if (!state.mesh.complex().live(slot) || is_ghost(state.mesh.tet(slot))) return PHX_MC_OK;
  LocalCell current{};
  std::copy_n(state.mesh.tet(slot).v, 4, current.begin());
  const FlipQuality quality = state.cell_quality[static_cast<std::size_t>(slot)];
  if (quality.validity_class < 0) return PHX_MC_INTERNAL_ERROR;
  if (cell_quality_meets_target(quality)) return PHX_MC_OK;
  // An accepted edit made while processing this cell need not remove it
  // (an edge removal unblocking one of its faces, an insertion whose
  // cavity shrank around it); a surviving violating cell returns.
  const auto requeue_current = [&]() -> std::int32_t {
    return enqueue_violating_cell(state, logical_id) ? PHX_MC_OK : PHX_MC_INTERNAL_ERROR;
  };

  std::array<TopologyFaceOrder, 4> faces{};
  for (int face_slot = 0; face_slot < 4; ++face_slot) {
    std::int32_t local_face[3];
    oriented_facet(state.mesh.tet(slot).v, face_slot, local_face);
    TopologyFaceOrder& face = faces[static_cast<std::size_t>(face_slot)];
    face.slot = face_slot;
    for (int corner = 0; corner < 3; ++corner) {
      face.vertices[static_cast<std::size_t>(corner)] = state.mesh.vertex_id(local_face[corner]);
    }
    std::sort(face.vertices.begin(), face.vertices.end());
  }
  std::sort(faces.begin(), faces.end(),
            [](const TopologyFaceOrder& first, const TopologyFaceOrder& second) {
              return first.vertices < second.vertices;
            });

  std::array<TopologyEdgeOrder, 6> edges{};
  std::size_t edge_count = 0;
  const Tetrahedron& current_tet = state.mesh.tet(slot);
  for (int first = 0; first < 4; ++first) {
    for (int second = first + 1; second < 4; ++second) {
      TopologyEdgeOrder& edge = edges[edge_count++];
      edge.first = current_tet.v[first];
      edge.second = current_tet.v[second];
      if (state.mesh.vertex_id(edge.first) > state.mesh.vertex_id(edge.second)) {
        std::swap(edge.first, edge.second);
      }
      edge.key =
          sorted_logical_edge(state.mesh.vertex_id(edge.first), state.mesh.vertex_id(edge.second));
    }
  }
  std::sort(edges.begin(), edges.end(),
            [](const TopologyEdgeOrder& first, const TopologyEdgeOrder& second) {
              return first.key < second.key;
            });

  // Cheapest edits first: removals of the cell's valence-3 and -4 edges
  // (3-2 and 4-4 flips), then 2-3 flips of its faces, then removals of its
  // larger closed rings, which can repair a cavity no small flip improves.
  // A refused removal is memoized (edge_refusals).
  for (const TopologyEdgeOrder& edge : edges) {
    if (state.incidence.edge_valence(edge.first, edge.second, slot) > 4) continue;
    const TetEditStatus status =
        try_edge_removal(state, edge.first, edge.second, slot, state.flip_affected);
    const std::int32_t error = fatal_edit_error(status);
    if (error != PHX_MC_OK) return error;
    if (status == TetEditStatus::kApplied) {
      if (!enqueue_affected(state, state.flip_affected)) return PHX_MC_INTERNAL_ERROR;
      return requeue_current();
    }
  }
  for (const TopologyFaceOrder& face : faces) {
    std::array<std::int32_t, 2> removed{};
    std::array<LocalCell, 3> replacements{};
    std::array<std::int32_t, 3> blocked_edge{-1, -1, -1};
    if (!make_face_removal_proposal(state.mesh, state.incidence, slot, face.slot, state.request,
                                    state.cell_quality, state.source_edges, removed, replacements,
                                    blocked_edge, state.face_before_quality,
                                    state.face_after_quality)) {
      if (blocked_edge[0] >= 0) {
        const TetEditStatus status = try_edge_removal(state, blocked_edge[1], blocked_edge[2],
                                                      blocked_edge[0], state.flip_affected);
        const std::int32_t error = fatal_edit_error(status);
        if (error != PHX_MC_OK) return error;
        if (status == TetEditStatus::kApplied) {
          if (!enqueue_affected(state, state.flip_affected)) return PHX_MC_INTERNAL_ERROR;
          return requeue_current();
        }
      }
      continue;
    }
    const TetEditStatus status =
        apply_quality_flip(state, removed, replacements, TetEditKind::kFlip23, state.flip_affected);
    const std::int32_t error = fatal_edit_error(status);
    if (error != PHX_MC_OK) return error;
    if (status == TetEditStatus::kApplied) {
      if (!enqueue_affected(state, state.flip_affected)) return PHX_MC_INTERNAL_ERROR;
      return requeue_current();
    }
  }
  for (const TopologyEdgeOrder& edge : edges) {
    if (state.incidence.edge_valence(edge.first, edge.second, slot) <= 4) continue;
    const TetEditStatus status =
        try_edge_removal(state, edge.first, edge.second, slot, state.flip_affected);
    const std::int32_t error = fatal_edit_error(status);
    if (error != PHX_MC_OK) return error;
    if (status == TetEditStatus::kApplied) {
      if (!enqueue_affected(state, state.flip_affected)) return PHX_MC_INTERNAL_ERROR;
      return requeue_current();
    }
  }

  // Edge-ring insertion over this cell's unconstrained edges (in key
  // order), then vertex-star insertion over its vertices (in ID order). A
  // degenerate cell tries them before any point candidate: its circumcenter
  // is meaningless and no circumsphere cavity can contain a flat cell on a
  // fixed boundary (see try_edge_ring_insertion). Any other cell tries them
  // after the point candidates when none of its vertices is free, so the
  // vertex phase (collapse, relocation) can never change it.
  const bool degenerate = degenerate_cell(quality);
  if (degenerate) {
    bool applied = false;
    const std::int32_t result =
        try_ring_and_star_insertion(state, slot, current, edges, logical_id, applied);
    if (result != PHX_MC_OK || applied) return result;
  }

  // Otherwise insert a new interior vertex at the cell's circumcenter, then
  // at off-centers halfway and a quarter of the way from its centroid toward
  // the circumcenter (inside the domain when the circumcenter lies beyond a
  // fixed face), then above each of its constrained faces, then at the
  // centroid of its face-neighborhood (which lies off the plane of a flat
  // cell).
  std::array<std::array<double, 3>, 8> candidates{};
  const std::size_t candidate_count =
      collect_topology_insertion_candidates(state.mesh, slot, current, candidates);
  for (std::size_t candidate = 0; candidate < candidate_count; ++candidate) {
    const TetEditStatus status = try_insertion(state, slot, candidates[candidate].data());
    const std::int32_t error = fatal_edit_error(status);
    if (error != PHX_MC_OK) return error;
    if (status == TetEditStatus::kApplied) return requeue_current();
  }
  if (!degenerate && std::none_of(current.begin(), current.end(), [&](std::int32_t vertex) {
        return free_interior_vertex(state.mesh, vertex);
      })) {
    bool applied = false;
    return try_ring_and_star_insertion(state, slot, current, edges, logical_id, applied);
  }
  return PHX_MC_OK;
}

// Clearing pass for a below-floor cell that the converged edit loop left:
// clearing insertion at the centroid of its face-neighborhood, then above
// each of its constrained faces (its circumcenter and off-centers, beyond a
// flat cell's plane, are meaningless for it). `cleared` reports an
// accepted insertion.
static std::int32_t run_clearing_step(ImproveState& state, std::uint64_t logical_id,
                                      bool& cleared) {
  cleared = false;
  const std::int32_t slot = state.mesh.cell_slot(logical_id);
  if (!state.mesh.complex().live(slot) || is_ghost(state.mesh.tet(slot))) return PHX_MC_OK;
  LocalCell current{};
  std::copy_n(state.mesh.tet(slot).v, 4, current.begin());
  if (local_flip_quality(state.mesh, current, state.request).validity_class !=
      kBelowDeterminantFloor) {
    return PHX_MC_OK;
  }
  std::array<std::array<double, 3>, 5> candidates{};
  std::size_t candidate_count = 0;
  candidates[candidate_count++] = face_neighborhood_centroid(state.mesh, slot, current);
  for (int face = 0; face < 4; ++face) {
    if (state.mesh.complex().constraint(slot, face) == kNoConstraint) continue;
    std::int32_t facet[3];
    oriented_facet(state.mesh.tet(slot).v, face, facet);
    if (face_minimum_radius_apex(state.mesh, facet, state.mesh.point(current[face]),
                                 candidates[candidate_count])) {
      ++candidate_count;
    }
  }
  for (std::size_t candidate = 0; candidate < candidate_count; ++candidate) {
    const TetEditStatus status = try_clearing_insertion(state, slot, candidates[candidate].data());
    const std::int32_t error = fatal_edit_error(status);
    if (error != PHX_MC_OK) return error;
    if (status == TetEditStatus::kApplied) {
      cleared = true;
      return PHX_MC_OK;
    }
  }
  return PHX_MC_OK;
}

// The survivor may be any neighbor, protected or on the boundary: it does
// not move, and the cavity is the removed vertex's star, whose link (with
// every boundary face of the star and its constraint label, which the
// cavity edit carries to the replacement cell across it) the replacement
// reproduces exactly. Boundary faces, labels and vertices are unchanged.
static std::int32_t try_vertex_collapse(ImproveState& state, std::uint64_t vertex_id,
                                        std::int32_t removed, const LocalIncidence::Star& star,
                                        bool& collapsed) {
  collapsed = false;
  for (std::int32_t survivor : state.vertex_neighbors) {
    if (!collapsed_quality(state.mesh, star.cells(), removed, survivor, state.request,
                           state.after_quality, state.replacement_cells) ||
        !improves_quality_vector(state.before_quality, state.after_quality, state.request) ||
        *state.access.next_cell_id >
            std::numeric_limits<std::uint64_t>::max() - state.replacement_cells.size()) {
      continue;
    }
    TetEdit operation;
    operation.kind = TetEditKind::kCollapse;
    operation.collapse_pairs.push_back({vertex_id, state.mesh.vertex_id(survivor)});
    operation.removed_vertex_ids.push_back(vertex_id);
    operation.removed_cell_ids.reserve(star.size());
    for (std::int32_t slot : star)
      operation.removed_cell_ids.push_back(state.mesh.cell_id(slot));
    operation.replacement_cells = state.replacement_cells;
    for (std::size_t index = 0; index < operation.replacement_cells.size(); ++index) {
      operation.replacement_cells[index].id = *state.access.next_cell_id + index;
    }
    const TetEditStatus status = state.incidence.replace_cavity(state.mesh, operation, &star);
    const std::int32_t error = fatal_edit_error(status);
    if (error != PHX_MC_OK) return error;
    if (status == TetEditStatus::kApplied) {
      state.changed_slots.clear();
      state.changed_slots.reserve(operation.replacement_cells.size());
      // A link vertex whose cells all held the survivor loses cells
      // without appearing in a replacement cell.
      for (std::int32_t neighbor : state.vertex_neighbors) {
        touch_vertex(state, state.mesh.vertex_id(neighbor));
      }
      for (const TetEditCell& cell : operation.replacement_cells) {
        state.changed_slots.push_back(state.mesh.cell_slot(cell.id));
        for (std::uint64_t vertex : cell.vertices)
          touch_vertex(state, vertex);
      }
      if (!enqueue_vertex_edit(state, state.changed_slots)) return PHX_MC_INTERNAL_ERROR;
      // The edit erased the removed vertex's size entry.
      state.slot_sizes[static_cast<std::size_t>(removed)] = 0.0;
      ++state.collapsed_vertices;
      collapsed = true;
      return PHX_MC_OK;
    }
  }
  return PHX_MC_OK;
}

// Relocation targets: the neighbor centroid, then the minimum-radius apex
// of every constrained face opposite this vertex in its star. Each is
// searched by backtracking from the target toward the current position
// over the fractions 1, 1/2, ..., kTetScoreQuantum, so a vertex costs at
// most 21 star evaluations per target, and a candidate is accepted only if
// it makes sufficient progress (relocation_makes_progress). A star whose
// scores are all 1 cannot make any and is not searched.
static std::int32_t try_vertex_relocation(ImproveState& state, std::uint64_t vertex_id,
                                          std::int32_t removed, std::int32_t first_violation,
                                          const LocalIncidence::Star& star) {
  if (state.before_quality.front().primary >= 1.0) return PHX_MC_OK;
  const double size_excess_bound = admissible_size_excess(state.before_quality, state.request);
  std::vector<std::array<double, 3>> targets(1, std::array<double, 3>{});
  for (std::int32_t neighbor : state.vertex_neighbors) {
    const double* point = state.mesh.point(neighbor);
    for (int axis = 0; axis < 3; ++axis)
      targets.front()[axis] += point[axis];
  }
  if (state.vertex_neighbors.empty()) return PHX_MC_OK;
  for (double& value : targets.front()) {
    value /= static_cast<double>(state.vertex_neighbors.size());
  }
  for (std::int32_t cell : star) {
    const int corner = vertex_slot(state.mesh.tet(cell), removed);
    if (corner < 0 || state.mesh.complex().constraint(cell, corner) == kNoConstraint) continue;
    std::int32_t facet[3];
    oriented_facet(state.mesh.tet(cell).v, corner, facet);
    std::array<double, 3> apex{};
    if (face_minimum_radius_apex(state.mesh, facet, state.mesh.point(removed), apex)) {
      targets.push_back(apex);
    }
  }
  if (!prepare_relocation_plan(state.mesh, star.cells(), removed, first_violation, state.request,
                               state.relocation_plan)) {
    return PHX_MC_INTERNAL_ERROR;
  }
  const double* original = state.mesh.point(removed);
  for (const std::array<double, 3>& target : targets) {
    for (double fraction = 1.0; fraction >= kTetScoreQuantum; fraction *= 0.5) {
      double candidate[3];
      bool distinct = false;
      for (int axis = 0; axis < 3; ++axis) {
        candidate[axis] = original[axis] + fraction * (target[axis] - original[axis]);
        distinct = distinct || candidate[axis] != original[axis];
      }
      if (!distinct) break;
      if (relocated_quality(state.mesh, state.relocation_plan, candidate, state.request,
                            state.before_quality.front().primary, size_excess_bound,
                            state.after_quality) &&
          relocation_makes_progress(state.before_quality, state.after_quality) &&
          reduces_residual(state.before_quality, state.after_quality,
                           state.request.minimum_score)) {
        TetEditVertex moved;
        moved.id = vertex_id;
        std::copy_n(candidate, 3, moved.carrier.begin());
        moved.witness = state.mesh.witness(removed);
        moved.protection_radius = state.mesh.protection_radius(removed);
        moved.protected_vertex = state.mesh.protected_vertex(removed);
        const TetEditStatus status =
            state.incidence.relocate(state.mesh, std::span(&moved, 1), star);
        const std::int32_t error = fatal_edit_error(status);
        if (error != PHX_MC_OK) return error;
        if (status == TetEditStatus::kApplied) {
          // Every vertex of the star's cells sees a changed star (and a
          // changed neighbor centroid), so each is stepped again: a vertex
          // is last stepped on its final star, which an unmet
          // NO_IMPROVEMENT record relies on.
          for (std::int32_t slot : star) {
            for (std::int32_t vertex : state.mesh.tet(slot).v) {
              touch_vertex(state, state.mesh.vertex_id(vertex));
            }
          }
          if (!enqueue_vertex_edit(state, star.cells())) return PHX_MC_INTERNAL_ERROR;
          ++state.relocated_vertices;
          return PHX_MC_OK;
        }
      }
    }
  }
  return PHX_MC_OK;
}

static std::int32_t run_vertex_step(ImproveState& state, std::uint64_t vertex_id) {
  const std::int32_t removed = state.mesh.vertex_slot(vertex_id);
  if (!free_interior_vertex(state.mesh, removed)) return PHX_MC_OK;
  // A star whose cells all meet the targets has nothing to improve.
  state.incidence.collect_star(removed, state.star_probe);
  const auto first_violation =
      std::find_if(state.star_probe.begin(), state.star_probe.end(), [&](std::int32_t cell) {
        return state.violating_slots[static_cast<std::size_t>(cell)] != 0;
      });
  if (first_violation == state.star_probe.end()) {
    return PHX_MC_OK;
  }
  LocalIncidence::Star star = state.incidence.vertex_star(removed);
  if (!interior_quality(state.mesh, star.cells(), state.request, state.before_quality)) {
    return PHX_MC_OK;
  }
  if (quality_vector_meets_target(state.before_quality)) return PHX_MC_OK;

  state.vertex_neighbors.clear();
  for (std::int32_t cell : star) {
    for (std::int32_t vertex : state.mesh.tet(cell).v) {
      if (vertex != removed) state.vertex_neighbors.push_back(vertex);
    }
  }
  std::sort(state.vertex_neighbors.begin(), state.vertex_neighbors.end(),
            [&](std::int32_t a, std::int32_t b) {
              return state.mesh.vertex_id(a) < state.mesh.vertex_id(b);
            });
  state.vertex_neighbors.erase(
      std::unique(state.vertex_neighbors.begin(), state.vertex_neighbors.end()),
      state.vertex_neighbors.end());

  bool collapsed = false;
  const std::int32_t collapse_error =
      try_vertex_collapse(state, vertex_id, removed, star, collapsed);
  if (collapse_error != PHX_MC_OK || collapsed) return collapse_error;
  return try_vertex_relocation(state, vertex_id, removed, *first_violation, star);
}

// Target-meeting relocation of the free vertex `vertex`, the shape pass's
// edit (see run_improvement_loop). The vertex phase only moves a vertex along
// the segments toward its neighbor centroid and its constrained-face apexes; a
// star whose worst cell is fixed only off those segments keeps its unmet
// cell there. A compass search over the 26 nonzero offsets of {-1, 0, 1}^3
// instead moves the vertex, from its current position and with steps
// halving from a quarter of its longest star edge, only to points where
// every star cell is admissible (exactly positive, above the determinant
// floor, within the size excess the star admits) and the star's sorted
// score vector strictly increases in quality_vector_less. It ends with a
// decided outcome: the star meets the targets, or no offset moves the
// point in binary64 (the step is below the coordinates' resolution). Each
// move raises the star's score vector within the finite set of sorted
// vectors of its fixed length over the finite score alphabet, and the step
// halves only when no offset moves it, so the search ends. The edit is
// accepted only when every star cell then meets the targets, rechecked with
// the measure the final records use (measure_cell): the star's unmet cells
// all leave the unmet set and none enters it, its sorted vector strictly
// increases (relocation_makes_progress holds at the first changed score,
// which reaches 1), and the commit rechecks positivity exactly.
static std::int32_t try_target_meeting_relocation(ImproveState& state, std::int32_t vertex,
                                                  std::int32_t first_probe, bool& relocated) {
  relocated = false;
  if (!free_interior_vertex(state.mesh, vertex)) return PHX_MC_OK;
  LocalIncidence::Star star = state.incidence.vertex_star(vertex);
  if (!interior_quality(state.mesh, star.cells(), state.request, state.shape_before) ||
      quality_vector_meets_target(state.shape_before)) {
    return PHX_MC_OK;
  }
  // A relocation keeps every star cell's face opposite the vertex. A cell's
  // circumsphere contains that face's circumcircle and its shortest edge is
  // at most the face's, so a face whose own radius-edge ratio exceeds the
  // bound keeps its cell beyond it wherever the vertex moves: no star
  // position meets the targets, a decided refusal before any search.
  for (std::int32_t cell : star) {
    if (state.request.radius_edge_bound == 0.0) break;
    const int corner = vertex_slot(state.mesh.tet(cell), vertex);
    if (corner < 0) return PHX_MC_INTERNAL_ERROR;
    std::int32_t facet[3];
    oriented_facet(state.mesh.tet(cell).v, corner, facet);
    std::array<const double*, 3> corners{state.mesh.point(facet[0]), state.mesh.point(facet[1]),
                                         state.mesh.point(facet[2])};
    std::array<std::array<double, 3>, 3> physical{};
    if (state.mesh.metric_active()) {
      for (int index = 1; index < 3; ++index) {
        physical[index] = state.mesh.metric_transform({corners[index][0] - corners[0][0],
                                                       corners[index][1] - corners[0][1],
                                                       corners[index][2] - corners[0][2]});
      }
      for (int index = 0; index < 3; ++index)
        corners[index] = physical[index].data();
    }
    if (triangle_radius_edge_ratio(corners[0], corners[1], corners[2]) >
        state.request.radius_edge_bound) {
      return PHX_MC_OK;
    }
  }
  if (!prepare_relocation_plan(state.mesh, star.cells(), vertex, first_probe, state.request,
                               state.shape_plan)) {
    return PHX_MC_INTERNAL_ERROR;
  }
  const double size_excess_bound = admissible_size_excess(state.shape_before, state.request);
  const double* original = state.mesh.point(vertex);
  std::array<double, 3> candidate{original[0], original[1], original[2]};
  if (!relocated_quality(state.mesh, state.shape_plan, candidate.data(), state.request, 0.0,
                         size_excess_bound, state.shape_current)) {
    return PHX_MC_OK;
  }
  double longest_squared = 0.0;
  for (std::int32_t cell : star) {
    for (std::int32_t corner : state.mesh.tet(cell).v) {
      const std::array<double, 3> delta{state.mesh.point(corner)[0] - original[0],
                                        state.mesh.point(corner)[1] - original[1],
                                        state.mesh.point(corner)[2] - original[2]};
      longest_squared = std::max(longest_squared, state.mesh.metric_dot(delta, delta));
    }
  }
  double step = 0.25 * std::sqrt(longest_squared);
  if (!(step > 0.0) || !std::isfinite(step)) return PHX_MC_OK;
  constexpr int kMaxCompassIterations = 256;
  for (int iteration = 0;
       iteration < kMaxCompassIterations && !quality_vector_meets_target(state.shape_current);
       ++iteration) {
    bool distinct = false;
    bool moved = false;
    for (int direction = 0; direction < 27 && !moved; ++direction) {
      if (direction == 13) continue;  // the zero offset
      std::array<double, 3> displacement{};
      for (int axis = 0, code = direction; axis < 3; ++axis, code /= 3) {
        displacement[axis] = static_cast<double>(code % 3 - 1) * step;
      }
      if (state.mesh.metric_active()) {
        displacement = state.mesh.metric_inverse_transform(displacement);
      }
      std::array<double, 3> trial = candidate;
      bool inside = true;
      for (int axis = 0; axis < 3; ++axis) {
        trial[axis] += displacement[axis];
        inside = inside && std::isfinite(trial[axis]) && coordinate_in_domain(trial[axis]);
      }
      if (trial == candidate) continue;
      distinct = true;
      // A trial cell scoring below the current worst cannot raise the
      // sorted vector, so relocated_quality may stop at it.
      if (!inside ||
          !relocated_quality(state.mesh, state.shape_plan, trial.data(), state.request,
                             state.shape_current.front().primary, size_excess_bound,
                             state.shape_trial) ||
          !quality_vector_less(state.shape_current, state.shape_trial)) {
        continue;
      }
      candidate = trial;
      state.shape_current.swap(state.shape_trial);
      moved = true;
    }
    if (moved) continue;
    if (!distinct) return PHX_MC_OK;
    step *= 0.5;
    if (!(step > 0.0) || !std::isfinite(step)) return PHX_MC_OK;
  }
  if (!quality_vector_meets_target(state.shape_current)) return PHX_MC_OK;
  for (std::int32_t cell : star) {
    std::array<const double*, 4> points{};
    for (int corner = 0; corner < 4; ++corner) {
      const std::int32_t slot = state.mesh.tet(cell).v[corner];
      points[static_cast<std::size_t>(corner)] =
          slot == vertex ? candidate.data() : state.mesh.point(slot);
    }
    CellMeasure measure;
    if (!measure_cell(state.mesh, points, slots_size_target(state.request, state.mesh.tet(cell).v),
                      measure, state.request.upper_angle_cosine)) {
      return PHX_MC_OK;
    }
    const FlipQuality quality = quality_from_measure(measure, state.request);
    if (!admissible_cell(quality, size_excess_bound) || !cell_quality_meets_target(quality)) {
      return PHX_MC_OK;
    }
  }
  TetEditVertex moved;
  moved.id = state.mesh.vertex_id(vertex);
  std::copy_n(candidate.data(), 3, moved.carrier.begin());
  moved.witness = state.mesh.witness(vertex);
  moved.protection_radius = state.mesh.protection_radius(vertex);
  moved.protected_vertex = state.mesh.protected_vertex(vertex);
  const TetEditStatus status = state.incidence.relocate(state.mesh, std::span(&moved, 1), star);
  const std::int32_t error = fatal_edit_error(status);
  if (error != PHX_MC_OK || status != TetEditStatus::kApplied) return error;
  for (std::int32_t slot : star) {
    for (std::int32_t corner : state.mesh.tet(slot).v) {
      touch_vertex(state, state.mesh.vertex_id(corner));
    }
  }
  if (!enqueue_vertex_edit(state, star.cells())) return PHX_MC_INTERNAL_ERROR;
  ++state.relocated_vertices;
  relocated = true;
  return PHX_MC_OK;
}

// Shape pass for a cell above the determinant floor that misses a score
// target when the edit loop has converged: target-meeting relocation of its
// free vertices, in vertex ID order, until one is accepted. The search is a
// function of the vertex's star alone, so a refused vertex is not searched
// again until its star changes; every accepted edit queues each vertex
// whose star it changed in the vertex worklist, and popping a vertex there
// clears its refusal (shape_refused).
static std::int32_t run_shape_step(ImproveState& state, std::uint64_t logical_id, bool& relocated) {
  relocated = false;
  const std::int32_t slot = state.mesh.cell_slot(logical_id);
  if (!state.mesh.complex().live(slot) || is_ghost(state.mesh.tet(slot))) return PHX_MC_OK;
  LocalCell current{};
  std::copy_n(state.mesh.tet(slot).v, 4, current.begin());
  const FlipQuality quality = local_flip_quality(state.mesh, current, state.request);
  if (quality.validity_class != kAboveDeterminantFloor || cell_quality_meets_target(quality)) {
    return PHX_MC_OK;
  }
  std::sort(current.begin(), current.end(), [&](std::int32_t first, std::int32_t second) {
    return state.mesh.vertex_id(first) < state.mesh.vertex_id(second);
  });
  for (std::int32_t vertex : current) {
    const std::uint64_t vertex_id = state.mesh.vertex_id(vertex);
    if (state.shape_refused.contains(vertex_id)) continue;
    const std::int32_t error = try_target_meeting_relocation(state, vertex, slot, relocated);
    if (error != PHX_MC_OK || relocated) return error;
    state.shape_refused.insert(vertex_id);
  }
  return PHX_MC_OK;
}

// Termination and its bound. The measure is the tuple (B, -m, c, D, N) of
// reduces_residual, ordered lexicographically: B the number of cells below
// the determinant floor, m the mesh minimum score above it (one of the
// K = 2^20 + 1 multiples of q = kTetScoreQuantum = 2^-20 in [0, 1]), c the
// cells scoring m, D the total score deficit of the cells above the floor
// (an exact multiple of q), N the cell count. Each cell's score is
// evaluated from its stored vertex order and coordinates by the same
// arithmetic before and after an edit, so the affected cells' change is
// the whole mesh's. Every cell an accepted edit creates or moves is
// admissible, so no edit raises B. A clearing insertion replaces a
// below-floor cell and so lowers B, as does any edit whose affected cells
// include one: at most B_0 (the initial B) edits, which may create cells
// below m. Every other accepted edit also improves the worst-first order,
// so it creates no cell below its worst affected cell and none at m beyond
// the ones it removes: it lowers c (raising m when c reaches 0) exactly
// when its affected cells hold the mesh minimum and fewer remain at it,
// and otherwise leaves (B, m, c) and must lower D by at least q or keep D
// and lower N (reduces_residual, part of the single acceptance rule
// improves_quality_vector and of every relocation). So between B-lowering
// edits m takes at most K values and c drops at most c times at each; and
// between two edits that change (B, m, c), whatever D and N they leave, at
// most D / q edits lower D and at most N plus the cells those create keep
// D and lower N. The accepted edits therefore form a finite sequence even
// though insertion adds vertices and cells, collapse and clearing
// insertion remove vertices, and the vertex set is therefore not fixed.
// Only an edit at the mesh minimum may raise D: the worst-first order Q
// (quality_vector_less) alone admitted, anywhere in the mesh, trading one
// poor cell for many slightly better ones, which on a fixed boundary flat
// to rounding kept insertions and collapses undoing each other for tens of
// thousands of edits. A pop without an accepted edit removes its entry, and
// entries return only after an accepted edit (finitely many, above); each
// phase therefore drains, and the run ends when a topology phase and a
// vertex phase leave both worklists empty, with every cell still missing a
// target reported below (UNRESOLVED). The admissibility gates (determinant
// floor, size excess bound) only discard edits, so they leave this argument
// intact; the size bound also keeps the largest size excess created by a
// non-degenerate repair at most the largest one it removed. Edge-ring and
// point insertions are accepted by the same rule as flips and collapses (a
// clearing insertion's cavity growth itself ends within the finite mesh;
// try_clearing_insertion); relocations also by the sufficient-progress
// rule (relocation_makes_progress). That rule bounds the relocation work
// further: an accepted relocation closes at least kRelocationGapFraction
// of the gap to the target of its star's first changed score, so the
// relocations of a vertex whose surrounding does not otherwise change
// raise its star's worst score at most ceil(log(2^20) / log(8/7)) = 104
// times before it meets the target, instead of up to 2^20 quantum-sized
// times. Each vertex step evaluates a bounded number of candidates (its
// star's collapses and at most 21 per relocation target). An accepted
// relocation re-queues every vertex of its star's cells, since each of
// their stars changed, so every vertex is last stepped on its final star
// (the evidence behind NO_IMPROVEMENT records); a rejected step re-queues
// nothing. When both worklists are empty, the clearing pass tries each
// remaining below-floor cell once (run_clearing_step), and when it accepts
// nothing, the shape pass tries each cell above the floor that misses a
// score target once (run_shape_step). A target-meeting relocation moves only
// admissible cells, all meeting the target, from a star with one below
// it, so it lowers D: it is an edit of this measure too. The loop resumes
// only after an accepted clearing insertion or target-meeting relocation,
// each of which strictly decreases (B, D, N), so the resumptions are
// finitely many; each pass makes finitely many attempts, each ending
// (try_clearing_insertion, try_target_meeting_relocation). An edit loop
// whose converged mesh meets every score target, or whose shape pass
// accepts nothing, ends exactly as before the pass existed.
static std::int32_t run_improvement_loop(ImproveState& state) {
  for (;;) {
    while (!state.pending_cells.empty() || !state.pending_vertices.empty()) {
      while (!state.pending_cells.empty()) {
        const std::uint64_t logical_id = state.pending_cells.pop();
        refresh_minimum_score(state);
        const std::int32_t error = run_topology_step(state, logical_id);
        if (error != PHX_MC_OK) return error;
      }
      while (!state.pending_vertices.empty()) {
        const std::uint64_t vertex_id = state.pending_vertices.pop();
        state.shape_refused.erase(vertex_id);
        refresh_minimum_score(state);
        const std::int32_t error = run_vertex_step(state, vertex_id);
        if (error != PHX_MC_OK) return error;
      }
    }
    std::sort(state.below_floor_cells.begin(), state.below_floor_cells.end());
    state.below_floor_cells.erase(
        std::unique(state.below_floor_cells.begin(), state.below_floor_cells.end()),
        state.below_floor_cells.end());
    state.clearing_order = state.below_floor_cells;
    bool cleared_any = false;
    for (std::uint64_t logical_id : state.clearing_order) {
      bool cleared = false;
      const std::int32_t error = run_clearing_step(state, logical_id, cleared);
      if (error != PHX_MC_OK) return error;
      cleared_any = cleared_any || cleared;
    }
    std::sort(state.below_floor_cells.begin(), state.below_floor_cells.end());
    state.below_floor_cells.erase(
        std::unique(state.below_floor_cells.begin(), state.below_floor_cells.end()),
        state.below_floor_cells.end());
    std::erase_if(state.below_floor_cells, [&](std::uint64_t logical_id) {
      const std::int32_t slot = state.mesh.cell_slot(logical_id);
      if (!state.mesh.complex().live(slot) || is_ghost(state.mesh.tet(slot))) return true;
      LocalCell vertices{};
      std::copy_n(state.mesh.tet(slot).v, 4, vertices.begin());
      return local_flip_quality(state.mesh, vertices, state.request).validity_class !=
             kBelowDeterminantFloor;
    });
    if (cleared_any) continue;
    compact_violating_ids(state);
    state.shape_order.clear();
    for (std::uint64_t logical_id : state.violating_ids) {
      const FlipQuality& quality =
          state.cell_quality[static_cast<std::size_t>(state.mesh.cell_slot(logical_id))];
      if (quality.validity_class == kAboveDeterminantFloor && !cell_quality_meets_target(quality)) {
        state.shape_order.push_back(logical_id);
      }
    }
    bool relocated_any = false;
    for (std::uint64_t logical_id : state.shape_order) {
      bool relocated = false;
      const std::int32_t error = run_shape_step(state, logical_id, relocated);
      if (error != PHX_MC_OK) return error;
      relocated_any = relocated_any || relocated;
    }
    if (!relocated_any) break;
  }
  return PHX_MC_OK;
}

// The records cover improvement's own targets. The size field is a
// constraint on improvement's edits, not one of its targets: residual size
// violations are refinement's records (and the route's size compliance).
// A cell meets the targets exactly when it has no record below (the
// measures and bounds are the same), so only the listed violating cells are
// measured, in slot (snapshot) order.
static std::int32_t build_unmet_records(ImproveState& state, std::int64_t& unmet_cells) {
  compact_violating_ids(state);
  std::vector<std::int32_t> final_slots;
  final_slots.reserve(state.violating_ids.size());
  for (std::uint64_t logical_id : state.violating_ids) {
    final_slots.push_back(state.mesh.cell_slot(logical_id));
  }
  std::sort(final_slots.begin(), final_slots.end());
  std::vector<TetSnapshotCell> final_cells(final_slots.size());
  for (std::size_t row = 0; row < final_slots.size(); ++row) {
    final_cells[row].id = state.mesh.cell_id(final_slots[row]);
    for (int corner = 0; corner < 4; ++corner) {
      final_cells[row].vertices[corner] =
          state.mesh.vertex_id(state.mesh.tet(final_slots[row]).v[corner]);
    }
  }
  std::vector<TetUnmetRecord> records;
  records.reserve(3 * final_cells.size());
  // Improvement never edits a constrained face. A tetrahedron's circumsphere
  // contains each face's circumcircle and its shortest edge is at most the
  // face's, so its radius-edge ratio is at least that of each of its faces:
  // a cell on a constrained face whose own triangle exceeds the bound cannot
  // meet it, and its residual is FIXED_BOUNDARY rather than NO_IMPROVEMENT,
  // recording that facet (the one with the largest ratio, the tightest lower
  // bound, when several force it).
  FlatHashMap<std::array<std::uint64_t, 3>, ForcingFacet> unmeetable_faces;
  for (const TetSnapshotFacet& facet : *state.access.facets) {
    if (state.request.radius_edge_bound == 0.0) break;
    std::array<const double*, 3> corners{};
    for (int corner = 0; corner < 3; ++corner) {
      const std::int32_t slot = state.mesh.vertex_slot(facet.vertices[corner]);
      if (!state.mesh.live_vertex(slot)) return PHX_MC_INTERNAL_ERROR;
      corners[corner] = state.mesh.point(slot);
    }
    std::array<std::array<double, 3>, 3> physical{};
    if (state.mesh.metric_active()) {
      for (int corner = 1; corner < 3; ++corner) {
        physical[corner] = state.mesh.metric_transform({corners[corner][0] - corners[0][0],
                                                        corners[corner][1] - corners[0][1],
                                                        corners[corner][2] - corners[0][2]});
      }
      for (int corner = 0; corner < 3; ++corner)
        corners[corner] = physical[corner].data();
    }
    const double ratio = triangle_radius_edge_ratio(corners[0], corners[1], corners[2]);
    if (ratio > state.request.radius_edge_bound) {
      std::array<std::uint64_t, 3> key = facet.vertices;
      std::sort(key.begin(), key.end());
      unmeetable_faces.emplace(key, ForcingFacet{facet.id, ratio});
    }
  }
  const auto forcing_facet = [&](const TetSnapshotCell& cell) {
    ForcingFacet forcing;
    for (int omitted = 0; omitted < 4; ++omitted) {
      std::array<std::uint64_t, 3> key{};
      for (int corner = 0, next = 0; corner < 4; ++corner) {
        if (corner != omitted) key[next++] = cell.vertices[corner];
      }
      std::sort(key.begin(), key.end());
      const auto found = unmeetable_faces.find(key);
      if (found != unmeetable_faces.end() &&
          (forcing.id == kNoUnmetFacet || found->second.ratio > forcing.ratio)) {
        forcing = found->second;
      }
    }
    return forcing;
  };
  for (const TetSnapshotCell& cell : final_cells) {
    std::array<std::int32_t, 4> slots{};
    std::array<const double*, 4> points{};
    bool live = true;
    for (int corner = 0; corner < 4; ++corner) {
      slots[corner] = state.mesh.vertex_slot(cell.vertices[corner]);
      if (!state.mesh.live_vertex(slots[corner])) {
        live = false;
        break;
      }
      points[corner] = state.mesh.point(slots[corner]);
    }
    if (!live || orient3d(points[0], points[1], points[2], points[3]) <= 0) {
      records.push_back(
          {cell.id, PHX_MC_TET_UNMET_VALIDITY, PHX_MC_TET_UNMET_NONREPRESENTABLE, 0.0});
      ++unmet_cells;
      continue;
    }
    std::array<std::array<double, 3>, 4> physical{};
    if (state.mesh.metric_active()) {
      for (int corner = 1; corner < 4; ++corner) {
        physical[corner] = state.mesh.metric_transform({points[corner][0] - points[0][0],
                                                        points[corner][1] - points[0][1],
                                                        points[corner][2] - points[0][2]});
      }
      for (int corner = 0; corner < 4; ++corner)
        points[corner] = physical[corner].data();
    }
    bool cell_unmet = false;
    geometry::TetrahedronShape shape;
    if (!geometry::tetrahedron_shape(points.data(), shape)) {
      // Exactly positive (checked above) with a circumsphere that floating
      // point cannot represent: the ratio exceeds every representable bound.
      records.push_back({cell.id,
                         state.request.radius_edge_bound == 0.0 ? PHX_MC_TET_UNMET_CONSTRUCTION
                                                                : PHX_MC_TET_UNMET_RADIUS_EDGE,
                         PHX_MC_TET_UNMET_NONREPRESENTABLE,
                         std::numeric_limits<double>::infinity()});
      cell_unmet = true;
    } else if (state.request.radius_edge_bound > 0.0 &&
               shape.radius_edge_ratio > state.request.radius_edge_bound) {
      const ForcingFacet forcing = forcing_facet(cell);
      TetUnmetRecord record{
          cell.id, PHX_MC_TET_UNMET_RADIUS_EDGE,
          static_cast<std::int32_t>(forcing.id == kNoUnmetFacet ? PHX_MC_TET_UNMET_NO_IMPROVEMENT
                                                                : PHX_MC_TET_UNMET_FIXED_BOUNDARY),
          shape.radius_edge_ratio};
      record.facet_id = forcing.id;
      record.facet_ratio = forcing.ratio;
      records.push_back(record);
      cell_unmet = true;
    }
    double minimum_cosine = 1.0;
    const double angle = geometry::minimum_dihedral_degrees(
        points.data(), state.request.upper_angle_cosine > -1.0 ? &minimum_cosine : nullptr);
    if (!std::isfinite(angle)) {
      records.push_back(
          {cell.id, PHX_MC_TET_UNMET_CONSTRUCTION, PHX_MC_TET_UNMET_NONREPRESENTABLE, angle});
      cell_unmet = true;
    } else if (angle < state.request.minimum_dihedral_degrees) {
      records.push_back(
          {cell.id, PHX_MC_TET_UNMET_DIHEDRAL, PHX_MC_TET_UNMET_NO_IMPROVEMENT, angle});
      cell_unmet = true;
    }
    if (std::isfinite(angle) && minimum_cosine < state.request.upper_angle_cosine) {
      const double upper_angle = angle::arccosine(minimum_cosine) * (180.0 / angle::kPi);
      records.push_back(
          {cell.id, PHX_MC_TET_UNMET_UPPER_DIHEDRAL, PHX_MC_TET_UNMET_NO_IMPROVEMENT, upper_angle});
      cell_unmet = true;
    }
    const double determinant = geometry::relative_determinant(points.data());
    if (!std::isfinite(determinant)) {
      records.push_back(
          {cell.id, PHX_MC_TET_UNMET_CONSTRUCTION, PHX_MC_TET_UNMET_NONREPRESENTABLE, determinant});
      cell_unmet = true;
    } else if (determinant <= state.request.minimum_relative_determinant) {
      records.push_back({cell.id, PHX_MC_TET_UNMET_VALIDITY, PHX_MC_TET_UNMET_NO_IMPROVEMENT,
                         determinant - state.request.minimum_relative_determinant});
      cell_unmet = true;
    }
    if (cell_unmet) ++unmet_cells;
  }
  state.mesh.set_unmet_records(records);
  return PHX_MC_OK;
}

std::int32_t improve_mesh(TetMesh& mesh, const TetQualityRequest& requested,
                          std::span<const double> vertex_sizes, std::int64_t& inserted_vertices,
                          std::int64_t& collapsed_vertices, std::int64_t& relocated_vertices,
                          std::int64_t& unmet_cells) {
  inserted_vertices = 0;
  collapsed_vertices = 0;
  relocated_vertices = 0;
  unmet_cells = 0;
  if (!std::isfinite(requested.radius_edge_bound) || requested.radius_edge_bound < 0.0 ||
      !std::isfinite(requested.minimum_dihedral_degrees) ||
      requested.minimum_dihedral_degrees < 0.0 || requested.minimum_dihedral_degrees >= 70.5 ||
      !std::isfinite(requested.minimum_relative_determinant) ||
      requested.minimum_relative_determinant < 0.0 ||
      requested.minimum_relative_determinant >= 1.0 ||
      !std::isfinite(requested.upper_angle_cosine) || requested.upper_angle_cosine < -1.0 ||
      requested.upper_angle_cosine >= 1.0) {
    return PHX_MC_INVALID_ARGUMENT;
  }

  const std::int32_t installed = mesh.install_vertex_sizes(vertex_sizes);
  if (installed != PHX_MC_OK) return installed;
  // Size targets by local vertex slot; slots are append-only during this run.
  std::vector<double> slot_sizes;
  refresh_slot_sizes(mesh, slot_sizes);
  TetQualityRequest request = requested;
  request.minimum_relative_determinant =
      std::max(requested.minimum_relative_determinant, kMetricDeterminantFloor);
  request.slot_sizes = &slot_sizes;

  ImproveMeshAccess access;
  access.next_vertex_id = &mesh.next_vertex_id_;
  access.next_cell_id = &mesh.next_cell_id_;
  access.facets = &mesh.facets_;
  access.snapshot_internal = [](const TetMesh& target, TetMeshSnapshot& output,
                                bool include_cell_ancestry) {
    return target.snapshot_internal(output, include_cell_ancestry);
  };
  access.set_vertex_size = [](TetMesh& target, std::int32_t slot, double size) {
    target.set_vertex_size(slot, size);
  };
  access.insertion_cavity = [](const TetMesh& target, std::int32_t start, const double* point,
                               bool keep_walk, TetInsertionCavity& cavity,
                               const TetSegmentIndex* segment_index) {
    return target.insertion_cavity(start, point, keep_walk, cavity, segment_index);
  };

  if (const std::int32_t status = retessellate_coarse_boundary(mesh, access, request, slot_sizes);
      status != PHX_MC_OK) {
    return status;
  }
  if (mesh.complex().tets.size() > std::numeric_limits<std::size_t>::max() / 6) {
    return PHX_MC_INDEX_RANGE_ERROR;
  }

  ImproveState state(mesh, access, request, std::move(slot_sizes));
  // The fixed-boundary star retessellation runs before this index is built;
  // later edits maintain it (flips alter cells, insertion adds one point,
  // collapse removes one, and relocation moves one).
  if (!state.incidence.initialize(mesh)) return PHX_MC_INTERNAL_ERROR;
  // Improvement edits no segment, so one index of the constrained segments
  // serves every edit's segment check.
  state.segment_index.reserve(mesh.segments_.size());
  state.source_edges.reserve(mesh.segments_.size());
  for (std::size_t row = 0; row < mesh.segments_.size(); ++row) {
    const TetSnapshotSegment& segment = mesh.segments_[row];
    const std::uint64_t a = segment.vertices[0];
    const std::uint64_t b = segment.vertices[1];
    state.segment_index.emplace(std::array<std::uint64_t, 2>{std::min(a, b), std::max(a, b)}, row);
    state.source_edges.insert(sorted_logical_edge(a, b));
  }
  state.incidence.bind_segment_index(state.segment_index);

  state.violating_slots.assign(mesh.complex().tets.size(), 0);
  state.cell_quality.assign(mesh.complex().tets.size());
  for (std::size_t slot = 0; slot < mesh.complex().tets.size(); ++slot) {
    const std::int32_t cell = static_cast<std::int32_t>(slot);
    if (!mesh.complex().live(cell) || is_ghost(mesh.tet(cell))) continue;
    if (!screen_slot(state, cell, mesh.cell_id(cell))) return PHX_MC_INVALID_INPUT;
  }
  for (std::uint64_t id : state.violating_ids) {
    const Tetrahedron& tet = mesh.tet(mesh.cell_slot(id));
    for (std::int32_t vertex : tet.v)
      state.pending_vertices.push(mesh.vertex_id(vertex));
  }

  if (const std::int32_t loop_status = run_improvement_loop(state); loop_status != PHX_MC_OK) {
    inserted_vertices = state.inserted_vertices;
    collapsed_vertices = state.collapsed_vertices;
    relocated_vertices = state.relocated_vertices;
    return loop_status;
  }
  if (const std::int32_t record_status = build_unmet_records(state, unmet_cells);
      record_status != PHX_MC_OK) {
    return record_status;
  }
  inserted_vertices = state.inserted_vertices;
  collapsed_vertices = state.collapsed_vertices;
  relocated_vertices = state.relocated_vertices;
  return unmet_cells == 0 ? PHX_MC_OK : PHX_MC_UNRESOLVED;
}

std::int32_t repair_boundary_quality(TetMesh& mesh, const TetQualityRequest& request,
                                     std::span<const double> vertex_sizes,
                                     std::span<const std::uint64_t> original_vertex_ids,
                                     std::int64_t& inserted_vertices,
                                     std::int64_t& collapsed_vertices,
                                     std::int64_t& relocated_vertices, std::int64_t& unmet_cells,
                                     bool& applied) {
  inserted_vertices = collapsed_vertices = relocated_vertices = unmet_cells = 0;
  applied = false;
  if (mesh.policy() != BoundaryPolicy::kConforming || mesh.periodic_identity().bound ||
      original_vertex_ids.empty() || mesh.source_points_.size() % 3 != 0 ||
      original_vertex_ids.size() != mesh.source_points_.size() / 3) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  FlatHashSet<std::uint64_t> original;
  original.reserve(original_vertex_ids.size());
  for (std::size_t row = 0; row < original_vertex_ids.size(); ++row) {
    const std::uint64_t id = original_vertex_ids[row];
    const std::int32_t slot = mesh.vertex_slot(id);
    if (!mesh.live_vertex(slot) || !original.insert(id).second) return PHX_MC_INVALID_ARGUMENT;
    for (int axis = 0; axis < 3; ++axis) {
      if (std::bit_cast<std::uint64_t>(mesh.point(slot)[axis]) !=
          std::bit_cast<std::uint64_t>(mesh.source_points_[3 * row + axis])) {
        return PHX_MC_INVALID_ARGUMENT;
      }
    }
  }
  TetMeshSnapshot initial;
  if (mesh.snapshot_internal(initial, false) != TetEditStatus::kApplied)
    return PHX_MC_INTERNAL_ERROR;
  if (!vertex_sizes.empty() && vertex_sizes.size() != initial.vertices.size()) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  FlatHashMap<std::uint64_t, double> supplied_sizes;
  if (!vertex_sizes.empty()) {
    supplied_sizes.reserve(vertex_sizes.size());
    for (std::size_t row = 0; row < vertex_sizes.size(); ++row) {
      if (!std::isfinite(vertex_sizes[row]) || vertex_sizes[row] < 0.0)
        return PHX_MC_INVALID_ARGUMENT;
      supplied_sizes.emplace(initial.vertices[row].id, vertex_sizes[row]);
    }
  }
  std::vector<TetUnmetRecord> initial_quality;
  std::int32_t query_status;
  if (vertex_sizes.empty()) {
    query_status = evaluate_mesh_quality(mesh, request, initial_quality);
  } else {
    // Caller-supplied targets are evaluated on a private copy: a rejected
    // compound operation must not install or alter the live retained field.
    TetMesh evaluation(mesh.policy());
    mesh.copy_state_to(evaluation);
    query_status = evaluation.install_vertex_sizes(vertex_sizes);
    if (query_status == PHX_MC_OK) {
      query_status = evaluate_mesh_quality(evaluation, request, initial_quality);
    }
  }
  if (query_status != PHX_MC_OK) return query_status;
  if (initial_quality.empty()) {
    mesh.set_unmet_records(initial_quality);
    return PHX_MC_OK;
  }
  FlatHashSet<std::uint64_t> unmet_ids;
  unmet_ids.reserve(initial_quality.size());
  for (const auto& record : initial_quality)
    unmet_ids.insert(record.cell_id);
  unmet_cells = static_cast<std::int64_t>(unmet_ids.size());
  detail::LocalIncidence incidence;
  if (!incidence.initialize(mesh)) return PHX_MC_INTERNAL_ERROR;
  using Face = std::array<std::uint64_t, 3>;
  const auto face_key = [](Face face) {
    std::sort(face.begin(), face.end());
    return face;
  };
  FlatHashMap<Face, TetSnapshotFacet> facet_by_key;
  facet_by_key.reserve(initial.constrained_facets.size());
  FlatHashSet<std::uint64_t> segment_vertices;
  segment_vertices.reserve(2 * initial.constrained_segments.size());
  for (const auto& facet : initial.constrained_facets)
    facet_by_key.emplace(face_key(facet.vertices), facet);
  for (const auto& segment : initial.constrained_segments) {
    segment_vertices.insert(segment.vertices[0]);
    segment_vertices.insert(segment.vertices[1]);
  }
  std::vector<std::uint64_t> sites;
  for (const auto& facet : initial.constrained_facets) {
    if (facet.protected_facet) continue;
    std::array<const double*, 3> corners{};
    for (int i = 0; i < 3; ++i) {
      const auto slot = mesh.vertex_slot(facet.vertices[i]);
      if (!mesh.live_vertex(slot)) return PHX_MC_INTERNAL_ERROR;
      corners[i] = mesh.point(slot);
    }
    std::array<std::array<double, 3>, 3> physical{};
    if (mesh.metric_active()) {
      for (int i = 1; i < 3; ++i) {
        physical[i] =
            mesh.metric_transform({corners[i][0] - corners[0][0], corners[i][1] - corners[0][1],
                                   corners[i][2] - corners[0][2]});
      }
      for (int i = 0; i < 3; ++i)
        corners[i] = physical[i].data();
    }
    if (request.radius_edge_bound == 0.0 ||
        !(triangle_radius_edge_ratio(corners[0], corners[1], corners[2]) >
          request.radius_edge_bound))
      continue;
    for (const auto id : facet.vertices) {
      const auto slot = mesh.vertex_slot(id);
      if (!original.contains(id) && !segment_vertices.contains(id) &&
          mesh.vertex_dimension(slot) == 2 && !mesh.protected_vertex(slot) &&
          mesh.protection_radius(slot) == 0.0 &&
          mesh.witness(slot).stratum == SourceStratum::kFacet) {
        sites.push_back(id);
      }
    }
  }
  std::sort(sites.begin(), sites.end());
  sites.erase(std::unique(sites.begin(), sites.end()), sites.end());
  std::vector<std::uint64_t> neighbors;
  FlatHashMap<Face, std::int32_t> future_faces;
  for (const auto site : sites) {
    const auto site_slot = mesh.vertex_slot(site);
    const auto star = incidence.vertex_star(site_slot);
    neighbors.clear();
    for (const auto slot : star) {
      for (const auto vertex : mesh.tet(slot).v) {
        if (vertex != site_slot) neighbors.push_back(mesh.vertex_id(vertex));
      }
    }
    std::sort(neighbors.begin(), neighbors.end());
    neighbors.erase(std::unique(neighbors.begin(), neighbors.end()), neighbors.end());
    std::vector<TetSnapshotFacet> incident_facets;
    for (const auto& facet : initial.constrained_facets) {
      if (std::find(facet.vertices.begin(), facet.vertices.end(), site) == facet.vertices.end())
        continue;
      if (facet.protected_facet) {
        incident_facets.clear();
        break;
      }
      incident_facets.push_back(facet);
    }
    if (incident_facets.empty()) continue;
    for (const auto keep : neighbors) {
      const auto keep_slot = mesh.vertex_slot(keep);
      if (!mesh.live_vertex(keep_slot) || mesh.vertex_dimension(keep_slot) != 2 ||
          mesh.protected_vertex(keep_slot) || mesh.protection_radius(keep_slot) > 0.0)
        continue;
      TetEdit operation;
      operation.kind = TetEditKind::kCollapse;
      operation.collapse_pairs.push_back({site, keep});
      operation.removed_vertex_ids.push_back(site);
      future_faces.clear();
      future_faces.reserve(facet_by_key.size());
      for (const auto& [key, facet] : facet_by_key) {
        if (std::find(facet.vertices.begin(), facet.vertices.end(), site) == facet.vertices.end()) {
          future_faces.emplace(key, facet.source);
        }
      }
      bool valid = true;
      for (const auto& facet : incident_facets) {
        operation.removed_facet_ids.push_back(facet.id);
        if (std::find(facet.vertices.begin(), facet.vertices.end(), keep) != facet.vertices.end())
          continue;
        if (mesh.next_facet_id_ >
            std::numeric_limits<std::uint64_t>::max() - operation.replacement_facets.size() - 1)
          return PHX_MC_INDEX_RANGE_ERROR;
        TetEditFacet replacement;
        replacement.id = mesh.next_facet_id_ + operation.replacement_facets.size();
        replacement.vertices = facet.vertices;
        for (auto& id : replacement.vertices)
          if (id == site) id = keep;
        replacement.source = facet.source;
        replacement.orientation = facet.orientation;
        if (!future_faces.emplace(face_key(replacement.vertices), replacement.source).second) {
          valid = false;
          break;
        }
        operation.replacement_facets.push_back(replacement);
      }
      if (!valid) continue;
      for (const auto slot : star) {
        const auto& old = mesh.tet(slot);
        operation.removed_cell_ids.push_back(mesh.cell_id(slot));
        if (std::find(old.v, old.v + 4, keep_slot) != old.v + 4) continue;
        if (mesh.next_cell_id_ >
            std::numeric_limits<std::uint64_t>::max() - operation.replacement_cells.size() - 1)
          return PHX_MC_INDEX_RANGE_ERROR;
        TetEditCell replacement;
        replacement.id = mesh.next_cell_id_ + operation.replacement_cells.size();
        replacement.region = mesh.complex().region(slot);
        replacement.ancestor_cell_ids.push_back(mesh.cell_id(slot));
        for (int i = 0; i < 4; ++i) {
          replacement.vertices[i] = old.v[i] == site_slot ? keep : mesh.vertex_id(old.v[i]);
        }
        for (int opposite = 0; opposite < 4; ++opposite) {
          Face face{};
          for (int i = 0, j = 0; i < 4; ++i)
            if (i != opposite) face[j++] = replacement.vertices[i];
          const auto found = future_faces.find(face_key(face));
          replacement.facet_sources[opposite] =
              found == future_faces.end() ? kNoConstraint : found->second;
        }
        operation.replacement_cells.push_back(std::move(replacement));
      }
      if (operation.replacement_cells.empty()) continue;
      TetMesh staged(mesh.policy());
      mesh.copy_state_to(staged);
      TetEditBatch batch{staged.generation(),     staged.source_revision(),   staged.frame_id(),
                         staged.identity_bound(), {std::move(operation)},     staged.source_id(),
                         staged.source_map_id(),  staged.periodic_identity(), std::nullopt};
      std::vector<TetEditResult> results;
      const TetEditStatus status = staged.apply_edit_batch(batch, results);
      if (status == TetEditStatus::kAllocationFailure) return PHX_MC_ALLOCATION_FAILURE;
      if (status == TetEditStatus::kIndexOverflow) return PHX_MC_INDEX_RANGE_ERROR;
      if (status != TetEditStatus::kApplied) continue;
      std::vector<double> staged_sizes;
      if (!vertex_sizes.empty()) {
        TetMeshSnapshot staged_snapshot;
        if (staged.snapshot_internal(staged_snapshot, false) != TetEditStatus::kApplied)
          return PHX_MC_INTERNAL_ERROR;
        staged_sizes.reserve(staged_snapshot.vertices.size());
        for (const auto& vertex : staged_snapshot.vertices) {
          staged_sizes.push_back(supplied_sizes.find(vertex.id)->second);
        }
      }
      std::int64_t inserted = 0, collapsed = 0, relocated = 0, remaining = 0;
      const auto improved =
          improve_mesh(staged, request, staged_sizes, inserted, collapsed, relocated, remaining);
      if (improved != PHX_MC_OK && improved != PHX_MC_UNRESOLVED) return improved;
      std::vector<TetUnmetRecord> final_quality;
      const auto final_status = evaluate_mesh_quality(staged, request, final_quality);
      if (final_status != PHX_MC_OK) return final_status;
      if (!final_quality.empty()) continue;
      for (const auto id : original_vertex_ids) {
        const auto before = mesh.vertex_slot(id), after = staged.vertex_slot(id);
        if (!mesh.live_vertex(before) || !staged.live_vertex(after)) return PHX_MC_INTERNAL_ERROR;
        for (int axis = 0; axis < 3; ++axis) {
          if (std::bit_cast<std::uint64_t>(mesh.point(before)[axis]) !=
              std::bit_cast<std::uint64_t>(staged.point(after)[axis]))
            return PHX_MC_INTERNAL_ERROR;
        }
      }
      mesh.swap_state(staged);
      inserted_vertices = inserted;
      collapsed_vertices = collapsed + 1;
      relocated_vertices = relocated;
      unmet_cells = 0;
      applied = true;
      return PHX_MC_OK;
    }
  }
  mesh.set_unmet_records(initial_quality);
  return PHX_MC_UNRESOLVED;
}

std::int32_t evaluate_mesh_quality(const TetMesh& mesh, const TetQualityRequest& request,
                                   std::vector<TetUnmetRecord>& records,
                                   std::span<const double> snapshot_points) {
  if (!std::isfinite(request.radius_edge_bound) || request.radius_edge_bound < 0.0 ||
      !std::isfinite(request.minimum_dihedral_degrees) || request.minimum_dihedral_degrees < 0.0 ||
      request.minimum_dihedral_degrees >= 70.5 ||
      !std::isfinite(request.minimum_relative_determinant) ||
      request.minimum_relative_determinant < 0.0 || request.minimum_relative_determinant >= 1.0 ||
      !std::isfinite(request.upper_angle_cosine) || request.upper_angle_cosine < -1.0 ||
      request.upper_angle_cosine >= 1.0) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  TetMeshSnapshot snapshot;
  if (mesh.snapshot(snapshot) != TetEditStatus::kApplied) return PHX_MC_INTERNAL_ERROR;
  FlatHashMap<std::uint64_t, std::size_t> candidate_rows;
  if (!snapshot_points.empty()) {
    if (snapshot_points.size() != 3 * snapshot.vertices.size() ||
        !std::all_of(snapshot_points.begin(), snapshot_points.end(),
                     [](double value) { return std::isfinite(value); })) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    candidate_rows.reserve(snapshot.vertices.size());
    for (std::size_t row = 0; row < snapshot.vertices.size(); ++row) {
      candidate_rows.emplace(snapshot.vertices[row].id, row);
    }
  }
  records.clear();
  const double floor = std::max(request.minimum_relative_determinant, kMetricDeterminantFloor);
  for (const TetSnapshotCell& cell : snapshot.cells) {
    std::array<const double*, 4> points{};
    std::array<double, 4> corner_sizes{};
    bool live = true;
    bool sized = true;
    for (int corner = 0; corner < 4; ++corner) {
      const std::int32_t slot = mesh.vertex_slot(cell.vertices[corner]);
      if (!mesh.live_vertex(slot)) {
        live = false;
        break;
      }
      points[corner] =
          snapshot_points.empty()
              ? mesh.point(slot)
              : snapshot_points.data() + 3 * candidate_rows.find(cell.vertices[corner])->second;
      corner_sizes[corner] = mesh.vertex_size(slot);
      sized = sized && corner_sizes[corner] > 0.0;
    }
    if (!live || orient3d(points[0], points[1], points[2], points[3]) <= 0) {
      records.push_back(
          {cell.id, PHX_MC_TET_UNMET_VALIDITY, PHX_MC_TET_UNMET_NONREPRESENTABLE, 0.0});
      continue;
    }
    std::array<std::array<double, 3>, 4> physical{};
    if (mesh.metric_active()) {
      for (int corner = 1; corner < 4; ++corner) {
        physical[corner] = mesh.metric_transform({points[corner][0] - points[0][0],
                                                  points[corner][1] - points[0][1],
                                                  points[corner][2] - points[0][2]});
      }
      for (int corner = 0; corner < 4; ++corner)
        points[corner] = physical[corner].data();
    }
    geometry::TetrahedronShape shape;
    const bool representable = geometry::tetrahedron_shape(points.data(), shape);
    if (!representable) {
      records.push_back({cell.id,
                         request.radius_edge_bound == 0.0 ? PHX_MC_TET_UNMET_CONSTRUCTION
                                                          : PHX_MC_TET_UNMET_RADIUS_EDGE,
                         PHX_MC_TET_UNMET_NONREPRESENTABLE,
                         std::numeric_limits<double>::infinity()});
    } else if (request.radius_edge_bound > 0.0 &&
               shape.radius_edge_ratio > request.radius_edge_bound) {
      records.push_back({cell.id, PHX_MC_TET_UNMET_RADIUS_EDGE, PHX_MC_TET_UNMET_NO_IMPROVEMENT,
                         shape.radius_edge_ratio});
    }
    if (sized) {
      const double target = cell_size_target(corner_sizes);
      if (std::isfinite(target)) {
        if (!representable) {
          records.push_back({cell.id, PHX_MC_TET_UNMET_SIZE, PHX_MC_TET_UNMET_NONREPRESENTABLE,
                             std::numeric_limits<double>::infinity()});
        } else if (shape.circumradius > target) {
          records.push_back({cell.id, PHX_MC_TET_UNMET_SIZE, PHX_MC_TET_UNMET_NO_IMPROVEMENT,
                             shape.circumradius / target});
        }
      }
    }
    double minimum_cosine = 1.0;
    const double angle = geometry::minimum_dihedral_degrees(
        points.data(), request.upper_angle_cosine > -1.0 ? &minimum_cosine : nullptr);
    if (!std::isfinite(angle)) {
      records.push_back(
          {cell.id, PHX_MC_TET_UNMET_CONSTRUCTION, PHX_MC_TET_UNMET_NONREPRESENTABLE, angle});
    } else if (angle < request.minimum_dihedral_degrees) {
      records.push_back(
          {cell.id, PHX_MC_TET_UNMET_DIHEDRAL, PHX_MC_TET_UNMET_NO_IMPROVEMENT, angle});
    }
    if (std::isfinite(angle) && minimum_cosine < request.upper_angle_cosine) {
      const double upper_angle = angle::arccosine(minimum_cosine) * (180.0 / angle::kPi);
      records.push_back(
          {cell.id, PHX_MC_TET_UNMET_UPPER_DIHEDRAL, PHX_MC_TET_UNMET_NO_IMPROVEMENT, upper_angle});
    }
    const double determinant = geometry::relative_determinant(points.data());
    if (!std::isfinite(determinant)) {
      records.push_back(
          {cell.id, PHX_MC_TET_UNMET_CONSTRUCTION, PHX_MC_TET_UNMET_NONREPRESENTABLE, determinant});
    } else if (determinant <= floor) {
      records.push_back({cell.id, PHX_MC_TET_UNMET_VALIDITY, PHX_MC_TET_UNMET_NO_IMPROVEMENT,
                         determinant - floor});
    }
  }
  return PHX_MC_OK;
}

}  // namespace phx::mc
