//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Generation-checked edit batches and source/region-preserving cavity commits.
#include "tet_mesh.hpp"
#include "triangulation3d.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <tuple>
#include <memory>
#include <new>
#include <optional>
#include <set>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

#include "dyadic.hpp"
#include "exact_scalar.hpp"
#include "geometry3.hpp"
#include "link_condition.hpp"
#include "phydrax_meshcore.h"
#include "predicates.hpp"
#include "facet_coverage.hpp"
#include "improve3d.hpp"
#include "refine3d.hpp"

namespace phx::mc {
namespace {

using SortedFace = std::array<std::int32_t, 3>;
using SortedEdge = std::array<std::int32_t, 2>;
using SortedTet = std::array<std::int32_t, 4>;

SortedFace sorted_face(const std::int32_t* vertices) {
  SortedFace key{vertices[0], vertices[1], vertices[2]};
  std::sort(key.begin(), key.end());
  return key;
}

SortedEdge sorted_edge(std::int32_t a, std::int32_t b) { return {std::min(a, b), std::max(a, b)}; }

SortedTet sorted_tet(const std::int32_t* vertices) {
  SortedTet key{vertices[0], vertices[1], vertices[2], vertices[3]};
  std::sort(key.begin(), key.end());
  return key;
}

std::uint64_t edge_key(std::int32_t a, std::int32_t b) {
  const std::uint32_t low = static_cast<std::uint32_t>(std::min(a, b));
  const std::uint32_t high = static_cast<std::uint32_t>(std::max(a, b));
  return (static_cast<std::uint64_t>(low) << 32) | high;
}

bool same_point(const double* a, const double* b) {
  return a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
}

bool measurable_cone(const TetMesh& mesh, const std::array<const double*, 4>& cone) {
  std::array<std::array<double, 3>, 4> world{};
  std::array<const double*, 4> points = cone;
  if (mesh.metric_active()) {
    for (int i = 0; i < 4; ++i) {
      world[i] = mesh.metric_transform(
          {cone[i][0] - cone[0][0], cone[i][1] - cone[0][1], cone[i][2] - cone[0][2]});
      points[i] = world[i].data();
    }
    if (mesh.metric_orientation() < 0) std::swap(points[1], points[2]);
  }
  geometry::TetrahedronShape shape;
  return geometry::tetrahedron_shape(points.data(), shape) &&
         geometry::relative_determinant(points.data()) > 0.0 &&
         std::isfinite(geometry::minimum_dihedral_degrees(points.data()));
}

Dyadic projected_twice_area(const double* a, const double* b, const double* c, int u, int v) {
  const Dyadic au(a[u]), av(a[v]);
  return (Dyadic(b[u]) - au) * (Dyadic(c[v]) - av) - (Dyadic(b[v]) - av) * (Dyadic(c[u]) - au);
}

Dyadic boundary_determinant(const TetMesh& mesh, const std::int32_t* face) {
  const double* a = mesh.point(face[0]);
  const double* b = mesh.point(face[1]);
  const double* c = mesh.point(face[2]);
  for (int axis = 0; axis < 3; ++axis) {
    if (a[axis] != b[axis] || a[axis] != c[axis]) continue;
    if (a[axis] == 0.0) return {};
    return Dyadic(a[axis]) * projected_twice_area(a, b, c, (axis + 1) % 3, (axis + 2) % 3);
  }
  const Dyadic first[3]{Dyadic(a[0]), Dyadic(a[1]), Dyadic(a[2])};
  const Dyadic second[3]{Dyadic(b[0]), Dyadic(b[1]), Dyadic(b[2])};
  const Dyadic third[3]{Dyadic(c[0]), Dyadic(c[1]), Dyadic(c[2])};
  return exact::det3(first, second, third);
}

struct RectangularSourceChart {
  std::array<double, 3> low;
  std::array<double, 3> high;
  int axis;
  int orientation;

  bool covers(const double* const* points, int direction) const {
    if (direction != 1 && direction != -1) return false;
    for (int corner = 0; corner < 3; ++corner) {
      for (int coordinate = 0; coordinate < 3; ++coordinate) {
        if (!(low[coordinate] <= points[corner][coordinate] &&
              points[corner][coordinate] <= high[coordinate]))
          return false;
      }
    }
    const int u = (axis + 1) % 3;
    const int v = (axis + 2) % 3;
    const double a[2]{points[0][u], points[0][v]};
    const double b[2]{points[1][u], points[1][v]};
    const double c[2]{points[2][u], points[2][v]};
    return orient2d(a, b, c) == direction * orientation;
  }
};

using ChartEdge = std::pair<SortedEdge, bool>;

// Certify the immutable primitive chain, not just the AABB of the group.
// Its triangles have one orientation, and all nonperimeter edges cancel.
// Thus the coverage multiplicity is constant in the open rectangle; the
// exact area fixes that multiplicity to one. Any subject with three corners
// in the closed rectangle is contained by convexity.
std::optional<RectangularSourceChart> rectangular_source_chart(
    std::span<const double> points, std::span<const SortedFace> triangles,
    std::vector<ChartEdge>& edges) {
  const auto point = [&](std::int32_t slot) {
    return points.data() + 3 * static_cast<std::size_t>(slot);
  };
  const double* first = point(triangles.front()[0]);
  RectangularSourceChart chart{
      {first[0], first[1], first[2]}, {first[0], first[1], first[2]}, -1, 0};
  for (const auto& triangle : triangles) {
    for (std::int32_t slot : triangle) {
      const double* p = point(slot);
      for (int axis = 0; axis < 3; ++axis) {
        chart.low[axis] = std::min(chart.low[axis], p[axis]);
        chart.high[axis] = std::max(chart.high[axis], p[axis]);
      }
    }
  }
  for (int axis = 0; axis < 3; ++axis) {
    if (chart.low[axis] != chart.high[axis]) continue;
    if (chart.axis >= 0) return std::nullopt;
    chart.axis = axis;
  }
  if (chart.axis < 0) return std::nullopt;
  const int u = (chart.axis + 1) % 3;
  const int v = (chart.axis + 2) % 3;
  const auto on_rim = [&](const double* a, const double* b, int axis) {
    return a[axis] == b[axis] && (a[axis] == chart.low[axis] || a[axis] == chart.high[axis]);
  };
  edges.clear();
  edges.reserve(3 * triangles.size());
  Dyadic area;
  for (const auto& triangle : triangles) {
    const double* a = point(triangle[0]);
    const double* b = point(triangle[1]);
    const double* c = point(triangle[2]);
    const Dyadic twice = projected_twice_area(a, b, c, u, v);
    const int orientation = twice.sign();
    if (orientation == 0 || (chart.orientation != 0 && orientation != chart.orientation)) {
      return std::nullopt;
    }
    chart.orientation = orientation;
    area = area + twice;
    for (int k = 0; k < 3; ++k) {
      const std::int32_t start = triangle[k], end = triangle[(k + 1) % 3];
      if (on_rim(point(start), point(end), u) || on_rim(point(start), point(end), v)) continue;
      edges.emplace_back(sorted_edge(start, end), start < end);
    }
  }
  const Dyadic rectangle = (Dyadic(chart.high[u]) - Dyadic(chart.low[u])) *
                           (Dyadic(chart.high[v]) - Dyadic(chart.low[v])) *
                           Dyadic(2.0 * chart.orientation);
  if (!(area - rectangle).is_zero()) return std::nullopt;
  std::sort(edges.begin(), edges.end());
  if (edges.size() % 2 != 0) return std::nullopt;
  for (std::size_t row = 0; row < edges.size(); row += 2) {
    if (edges[row].first != edges[row + 1].first || edges[row].second == edges[row + 1].second) {
      return std::nullopt;
    }
  }
  return chart;
}

TetEditStatus translate_edit_status(EditStatus status) {
  switch (status) {
    case EditStatus::kOk:
      return TetEditStatus::kApplied;
    case EditStatus::kSlotLimit:
      return TetEditStatus::kIndexOverflow;
    case EditStatus::kInverted:
      return TetEditStatus::kInvalidGeometry;
    case EditStatus::kConstraintViolation:
      return TetEditStatus::kRejectedProtected;
    case EditStatus::kNotLive:
    case EditStatus::kDuplicate:
    case EditStatus::kNonManifold:
    case EditStatus::kBoundaryMismatch:
    case EditStatus::kInternal:
      return TetEditStatus::kRejectedTopology;
  }
  return TetEditStatus::kRejectedTopology;
}

struct CandidateCell {
  std::array<std::int32_t, 4> vertices{};
  std::array<std::int32_t, 4> constraints{};
  std::int32_t region = kNoRegion;
  bool replacement = false;
};

struct CandidateFace {
  std::array<std::int32_t, 3> oriented{};
  std::int32_t source = kNoConstraint;
  std::uint8_t count = 1;
  std::int32_t region = kNoRegion;
};

bool has_id(std::span<const std::uint64_t> ids, std::uint64_t value) {
  return std::find(ids.begin(), ids.end(), value) != ids.end();
}

// True if the children (start, m, third) and (m, end, third) of the parent
// triangle (start, end, third) tile it exactly: on exact positions (witness
// source points, which the carriers only realize), m lies on the open edge
// (start, end) of the nondegenerate parent.
bool exact_split_coverage(const TetMesh& mesh, const std::int32_t* parent_face,
                          const std::array<std::int32_t, 3>& first_child,
                          const std::array<std::int32_t, 3>& second_child) {
  const std::int32_t start = first_child[0];
  const std::int32_t middle = first_child[1];
  const std::int32_t third = first_child[2];
  const std::int32_t end = second_child[1];
  if (second_child[0] != middle || second_child[2] != third) return false;
  std::array<std::int32_t, 3> parent{parent_face[0], parent_face[1], parent_face[2]};
  std::array<std::int32_t, 3> expected{start, end, third};
  std::sort(parent.begin(), parent.end());
  std::sort(expected.begin(), expected.end());
  if (parent != expected) return false;
  Expansion s[3], e[3], m[3], t[3];
  if (!mesh.exact_position(start, s) || !mesh.exact_position(end, e) ||
      !mesh.exact_position(middle, m) || !mesh.exact_position(third, t)) {
    return false;
  }
  Expansion edge[3], offset[3], apex[3], back[3];
  for (int axis = 0; axis < 3; ++axis) {
    edge[axis] = e[axis] - s[axis];
    offset[axis] = m[axis] - s[axis];
    apex[axis] = t[axis] - s[axis];
    back[axis] = m[axis] - e[axis];
  }
  const auto cross_zero = [](const Expansion* u, const Expansion* v) {
    return (u[1] * v[2] - u[2] * v[1]).is_zero() && (u[2] * v[0] - u[0] * v[2]).is_zero() &&
           (u[0] * v[1] - u[1] * v[0]).is_zero();
  };
  const auto dot = [](const Expansion* u, const Expansion* v) {
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  };
  return !cross_zero(edge, apex) && cross_zero(edge, offset) && dot(offset, edge).sign() > 0 &&
         dot(back, edge).sign() < 0;
}

}  // namespace

int TetMesh::metric_insphere(const double* a, const double* b, const double* c, const double* d,
                             const double* e) const {
  if (!metric_active_) return insphere_filtered(a, b, c, d, e);
  const double* points[4]{a, b, c, d};
  std::array<std::array<Dyadic, 3>, 4> delta{};
  std::array<Dyadic, 4> lift{};
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 3; ++j)
      delta[i][j] = Dyadic(points[i][j]) - Dyadic(e[j]);
    for (int row = 0; row < 3; ++row) {
      Dyadic component;
      for (int col = 0; col < 3; ++col) {
        component = component + Dyadic(metric_[3 * row + col]) * delta[i][col];
      }
      lift[i] = lift[i] + component * component;
    }
  }
  const auto det = [&](int i, int j, int k) {
    return exact::det3(delta[i].data(), delta[j].data(), delta[k].data());
  };
  return (lift[0] * det(1, 2, 3) - lift[1] * det(0, 2, 3) + lift[2] * det(0, 1, 3) -
          lift[3] * det(0, 1, 2))
      .sign();
}

TetEditStatus TetMesh::apply_edit_batch(const TetEditBatch& batch,
                                        std::vector<TetEditResult>& results,
                                        std::span<const std::uint64_t> original_vertex_ids) {
  clear_implicit_facet_refusal();
  try {
    if (batch.expected_generation != generation_ || batch.identity_bound != identity_bound_ ||
        batch.source_id != source_id_ || batch.source_revision != source_revision_ ||
        batch.source_map_id != source_map_id_ || batch.frame_id != frame_id_ ||
        batch.periodic_identity != periodic_identity_) {
      std::vector<TetEditResult> stale(batch.operations.size());
      for (TetEditResult& result : stale)
        result.status = TetEditStatus::kStaleGeneration;
      results.swap(stale);
      return TetEditStatus::kStaleGeneration;
    }
    const bool original_retessellation = !original_vertex_ids.empty();
    if (original_retessellation &&
        (batch.operations.size() != 1 ||
         batch.operations.front().kind != TetEditKind::kRetriangulate ||
         batch.operations.front().removed_cell_ids.size() !=
             static_cast<std::size_t>(complex_.finite_count) ||
         !std::ranges::equal(original_vertex_ids, vertex_ids_) || points_ != source_points_ ||
         cell_ancestry_block_ || !cell_ancestry_.empty() || !vertex_ancestry_.empty() ||
         std::ranges::find(vertex_live_, 0) != vertex_live_.end())) {
      results.assign(batch.operations.size(), TetEditResult{});
      return TetEditStatus::kRejectedTopology;
    }
    if (batch.operations.empty()) {
      results.clear();
      return TetEditStatus::kApplied;
    }
    // An edit keeps whether the state is identity-bound; a bound state is
    // rebound to the bound target identity of the state the edit produces.
    if (batch.target_periodic_identity.has_value() &&
        (batch.target_periodic_identity->bound != periodic_identity_.bound ||
         std::any_of(batch.target_periodic_identity->ids.begin(),
                     batch.target_periodic_identity->ids.end(), [&](const std::string& id) {
                       return batch.target_periodic_identity->bound && id.empty();
                     }))) {
      results.assign(batch.operations.size(), TetEditResult{});
      return TetEditStatus::kRejectedTopology;
    }
    TetMesh staged(policy_);
    copy_state_to(staged);
    std::vector<TetEditResult> staged_results;
    staged_results.reserve(batch.operations.size());
    for (std::size_t index = 0; index < batch.operations.size(); ++index) {
      staged.clear_implicit_facet_refusal();
      TetEditResult result;
      const TetEditStatus status =
          staged.apply_one_edit(batch.operations[index], result, original_retessellation);
      result.status = status;
      if (status != TetEditStatus::kApplied) {
        implicit_facet_refusal_ = staged.implicit_facet_refusal_;
        staged_results.resize(batch.operations.size());
        for (std::size_t prior = 0; prior < index; ++prior) {
          staged_results[prior].status = TetEditStatus::kRejectedTopology;
        }
        staged_results[index].status = status;
        for (std::size_t later = index + 1; later < staged_results.size(); ++later) {
          staged_results[later].status = TetEditStatus::kRejectedTopology;
        }
        results.swap(staged_results);
        return status;
      }
      staged_results.push_back(std::move(result));
    }
    if (generation_ == std::numeric_limits<std::uint64_t>::max()) {
      staged_results.assign(batch.operations.size(), TetEditResult{});
      for (TetEditResult& result : staged_results)
        result.status = TetEditStatus::kIndexOverflow;
      results.swap(staged_results);
      return TetEditStatus::kIndexOverflow;
    }
    if (!staged.audit_state()) {
      staged_results.assign(batch.operations.size(), TetEditResult{});
      for (TetEditResult& result : staged_results)
        result.status = TetEditStatus::kRejectedTopology;
      results.swap(staged_results);
      return TetEditStatus::kRejectedTopology;
    }
    staged.generation_ = generation_ + 1;
    if (batch.target_periodic_identity.has_value()) {
      staged.periodic_identity_ = *batch.target_periodic_identity;
    }
    swap_state(staged);
    unmet_records_.clear();
    results.swap(staged_results);
    return TetEditStatus::kApplied;
  } catch (const std::bad_alloc&) {
    return TetEditStatus::kAllocationFailure;
  } catch (const std::length_error&) {
    return TetEditStatus::kIndexOverflow;
  }
}

TetEditStatus TetMesh::apply_one_edit(const TetEdit& operation, TetEditResult& result,
                                      bool original_retessellation) {
  if (!validate_periodic_closure(operation)) return TetEditStatus::kRejectedTopology;
  return validate_and_commit(*this, operation, result, original_retessellation);
}

TetEditStatus TetMesh::split_edge(std::uint64_t first, std::uint64_t second,
                                  const TetEditVertex& inserted,
                                  std::span<const std::uint64_t> removed_cells,
                                  std::span<const TetEditCell> replacement_cells,
                                  std::span<const TetEditFacet> replacement_facets,
                                  std::span<const TetEditSegment> replacement_segments) {
  TetEdit operation;
  operation.kind = TetEditKind::kSplit;
  operation.split_edges.push_back({first, second});
  operation.changed_vertices.push_back(inserted);
  operation.removed_cell_ids.assign(removed_cells.begin(), removed_cells.end());
  operation.replacement_cells.assign(replacement_cells.begin(), replacement_cells.end());
  operation.replacement_facets.assign(replacement_facets.begin(), replacement_facets.end());
  operation.replacement_segments.assign(replacement_segments.begin(), replacement_segments.end());
  TetEditBatch batch{generation_,     source_revision_,       frame_id_,
                     identity_bound_, {std::move(operation)}, source_id_,
                     source_map_id_,  periodic_identity_,     std::nullopt};
  std::vector<TetEditResult> result;
  const TetEditStatus status = apply_edit_batch(batch, result);
  return status == TetEditStatus::kApplied ? result.front().status : status;
}

TetEditStatus TetMesh::reconnect(std::span<const std::uint64_t> removed_cells,
                                 std::span<const TetEditCell> replacement_cells,
                                 std::span<const TetEditFacet> replacement_facets,
                                 std::span<const TetEditSegment> replacement_segments) {
  TetEdit operation;
  operation.kind = TetEditKind::kRingReconnect;
  operation.removed_cell_ids.assign(removed_cells.begin(), removed_cells.end());
  operation.replacement_cells.assign(replacement_cells.begin(), replacement_cells.end());
  operation.replacement_facets.assign(replacement_facets.begin(), replacement_facets.end());
  operation.replacement_segments.assign(replacement_segments.begin(), replacement_segments.end());
  TetEditBatch batch{generation_,     source_revision_,       frame_id_,
                     identity_bound_, {std::move(operation)}, source_id_,
                     source_map_id_,  periodic_identity_,     std::nullopt};
  std::vector<TetEditResult> result;
  const TetEditStatus status = apply_edit_batch(batch, result);
  return status == TetEditStatus::kApplied ? result.front().status : status;
}

TetEditStatus TetMesh::relocate(std::span<const TetEditVertex> moved_vertices,
                                std::span<const std::uint64_t> affected_cells) {
  return relocate_impl(moved_vertices, affected_cells, {}, false);
}

TetEditStatus TetMesh::relocate_with_complete_star(std::span<const TetEditVertex> moved_vertices,
                                                   std::span<const std::int32_t> star_slots) {
  return relocate_impl(moved_vertices, {}, star_slots, true);
}

TetEditStatus TetMesh::relocate_impl(std::span<const TetEditVertex> moved_vertices,
                                     std::span<const std::uint64_t> affected_cells,
                                     std::span<const std::int32_t> complete_star,
                                     bool star_verified) {
  clear_implicit_facet_refusal();
  // This pure-relocation path is separate from atomic mixed/topology batches.
  try {
    const RelocationOverlay overlay{moved_vertices};
    if (periodic_identity_.bound || moved_vertices.empty()) {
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
    for (const TetPeriodicOrbit& orbit : periodic_orbits_) {
      for (const TetPeriodicVertexMember& member : orbit.members) {
        if (overlay.find(member.vertex_id) != nullptr) {
          return TetEditStatus::kRejectedTopology;
        }
      }
    }

    std::vector<std::int32_t> resolved_slots;
    std::span<const std::int32_t> affected_slots;
    if (star_verified) {
      if (!affected_cells.empty()) return TetEditStatus::kRejectedTopology;
      affected_slots = complete_star;
      std::uint64_t prior_id = 0;
      bool has_prior_id = false;
      for (std::int32_t slot : affected_slots) {
        if (slot < 0 || !complex_.live(slot) || is_ghost(tet(slot))) {
          return TetEditStatus::kRejectedTopology;
        }
        const std::uint64_t id = cell_id(slot);
        if (has_prior_id && id <= prior_id) {
          return TetEditStatus::kRejectedTopology;
        }
        prior_id = id;
        has_prior_id = true;
      }
    } else {
      if (!complete_star.empty()) return TetEditStatus::kRejectedTopology;
      resolved_slots.reserve(affected_cells.size());
      for (std::uint64_t id : affected_cells) {
        const std::int32_t slot = cell_slot(id);
        if (slot < 0 || !complex_.live(slot) || is_ghost(tet(slot))) {
          return TetEditStatus::kRejectedTopology;
        }
        resolved_slots.push_back(slot);
      }
      std::sort(resolved_slots.begin(), resolved_slots.end());
      if (std::adjacent_find(resolved_slots.begin(), resolved_slots.end()) !=
          resolved_slots.end()) {
        return TetEditStatus::kRejectedTopology;
      }
      affected_slots = resolved_slots;
    }

    struct Candidate {
      std::int32_t slot;
      const TetEditVertex* edit;
    };
    std::vector<Candidate> candidates;
    candidates.reserve(moved_vertices.size());
    for (const TetEditVertex& vertex : moved_vertices) {
      if (vertex.id == std::numeric_limits<std::uint64_t>::max()) {
        return TetEditStatus::kIndexOverflow;
      }
      if (std::any_of(candidates.begin(), candidates.end(),
                      [&](const Candidate& prior) { return prior.edit->id == vertex.id; })) {
        return TetEditStatus::kRejectedTopology;
      }
      const std::int32_t slot = vertex_slot(vertex.id);
      if (slot < 0) return TetEditStatus::kRejectedTopology;
      if (!vertex.ancestry.empty()) return TetEditStatus::kRejectedTopology;
      if (protected_vertex(slot) || protection_radius(slot) > 0.0) {
        return TetEditStatus::kRejectedProtected;
      }
      // A boundary vertex without a source witness is its own exact source
      // point: the overlay revalidation below checks every incident facet and
      // segment by exact coverage of the moved carrier.
      if (vertex.protected_vertex != protected_vertex(slot) ||
          vertex.protection_radius != protection_radius(slot)) {
        return TetEditStatus::kRejectedProtected;
      }
      if (vertex.witness.stratum != witness(slot).stratum) {
        return TetEditStatus::kRejectedProtected;
      }
      TetEditVertex checked_vertex = vertex;
      if (!checked_vertex.edge_witness_supplied && !checked_vertex.has_edge_parameter &&
          vertex_has_edge_parameter_[static_cast<std::size_t>(slot)] != 0) {
        checked_vertex.has_edge_parameter = true;
        checked_vertex.edge_endpoints = vertex_edge_endpoints_[static_cast<std::size_t>(slot)];
        checked_vertex.edge_parameter = vertex_edge_parameters_[static_cast<std::size_t>(slot)];
      }
      if (!std::isfinite(vertex.protection_radius) || vertex.protection_radius < 0.0 ||
          !source_carrier_valid(checked_vertex)) {
        return TetEditStatus::kInvalidGeometry;
      }
      if (vertex.protection_radius > 0.0 && !vertex.protected_vertex) {
        return TetEditStatus::kRejectedProtected;
      }
      if (!star_verified) {
        for (std::size_t other = 0; other < vertex_ids_.size(); ++other) {
          if (!vertex_live_[other] || vertex_ids_[other] == vertex.id) continue;
          if (same_point(points_.data() + 3 * other, vertex.carrier.data())) {
            return TetEditStatus::kInvalidGeometry;
          }
        }
      }
      candidates.push_back({slot, &vertex});
    }
    if (star_verified) {
      if (candidates.size() != 1) return TetEditStatus::kRejectedTopology;
      const Candidate& candidate = candidates.front();
      if (vertex_dimension(candidate.slot) != 3 ||
          witness(candidate.slot).stratum != SourceStratum::kNone ||
          candidate.edit->witness.stratum != SourceStratum::kNone) {
        return TetEditStatus::kRejectedTopology;
      }
    }

    std::vector<std::int32_t> moved_slots;
    moved_slots.reserve(candidates.size());
    for (const Candidate& candidate : candidates) {
      moved_slots.push_back(candidate.slot);
    }
    std::sort(moved_slots.begin(), moved_slots.end());
    if (std::adjacent_find(moved_slots.begin(), moved_slots.end()) != moved_slots.end()) {
      return TetEditStatus::kRejectedTopology;
    }

    if (affected_slots.empty()) return TetEditStatus::kRejectedTopology;
    if (star_verified) {
      if (candidates.size() != 1) return TetEditStatus::kRejectedTopology;
      const std::int32_t moved = candidates.front().slot;
      for (std::int32_t cell : affected_slots) {
        const Tetrahedron& cell_tet = this->tet(cell);
        bool contains_moved = false;
        for (std::int32_t vertex : cell_tet.v) {
          contains_moved = contains_moved || vertex == moved;
        }
        if (!contains_moved) return TetEditStatus::kRejectedTopology;
      }
    } else {
      const auto moved_slot = [&](std::int32_t slot) {
        return std::binary_search(moved_slots.begin(), moved_slots.end(), slot);
      };
      for (std::size_t index = 0; index < complex_.tets.size(); ++index) {
        const std::int32_t cell = static_cast<std::int32_t>(index);
        if (!complex_.live(cell) || is_ghost(tet(cell))) continue;
        bool affected = false;
        for (std::int32_t vertex : tet(cell).v) {
          affected = affected || moved_slot(vertex);
        }
        if (affected && !std::binary_search(affected_slots.begin(), affected_slots.end(), cell)) {
          return TetEditStatus::kRejectedTopology;
        }
      }
    }

    if (!star_verified) {
      for (const TetSnapshotFacet& facet : facets_) {
        if (std::none_of(facet.vertices.begin(), facet.vertices.end(),
                         [&](std::uint64_t id) { return overlay.find(id) != nullptr; })) {
          continue;
        }
        TetEditFacet check;
        check.id = facet.id;
        check.vertices = facet.vertices;
        check.source = facet.source;
        check.orientation = facet.orientation;
        if (!source_face_valid(check, &overlay)) {
          return source_face_refusal_status();
        }
      }
      for (const TetSnapshotSegment& segment : segments_) {
        if (std::none_of(segment.vertices.begin(), segment.vertices.end(),
                         [&](std::uint64_t id) { return overlay.find(id) != nullptr; })) {
          continue;
        }
        TetEditSegment check;
        check.id = segment.id;
        check.vertices = segment.vertices;
        check.source = segment.source;
        if (!source_segment_valid(check, &overlay)) {
          return TetEditStatus::kInvalidGeometry;
        }
      }
    } else {
      // Dimension three plus kNone witnesses excludes source facets/segments by
      // build_state's source-stratum invariant. The complete fixed link and
      // positive checks below keep the moved point inside its link polyhedron's
      // kernel, so its star union is unchanged and no disjoint source entity can
      // be crossed.
    }
    if (implicit_source_ && !star_verified) {
      std::unordered_set<std::uint64_t> changed;
      for (const auto& vertex : moved_vertices)
        changed.insert(vertex.id);
      if (!implicit_facets_embedded(facets_, implicit_source_->groups, nullptr, &changed,
                                    &overlay)) {
        return TetEditStatus::kInvalidGeometry;
      }
    }
    for (std::int32_t slot : affected_slots) {
      if (!positive_with_relocation(tet(slot).v, overlay)) {
        return TetEditStatus::kInvalidGeometry;
      }
    }
    if (generation_ == std::numeric_limits<std::uint64_t>::max()) {
      return TetEditStatus::kIndexOverflow;
    }

    // The overlay has now proved every changed carrier/witness, incident cell,
    // and source entity. Topology and all ID/source banks are unchanged, so the
    // commit below only writes existing vertex records and cannot allocate.
    for (const Candidate& candidate : candidates) {
      const TetEditVertex& vertex = *candidate.edit;
      const std::size_t slot = static_cast<std::size_t>(candidate.slot);
      std::copy(vertex.carrier.begin(), vertex.carrier.end(), points_.begin() + 3 * slot);
      witnesses_[slot] = vertex.witness;
      vertex_ancestry_.erase(vertex.id);
      if (vertex.has_edge_parameter) {
        vertex_has_edge_parameter_[slot] = 1;
        vertex_edge_endpoints_[slot] = vertex.edge_endpoints;
        vertex_edge_parameters_[slot] = vertex.edge_parameter;
      } else if (vertex.edge_witness_supplied) {
        vertex_has_edge_parameter_[slot] = 0;
        vertex_edge_endpoints_[slot] = {};
        vertex_edge_parameters_[slot] = 0.0;
      }
    }
    ++generation_;
    unmet_records_.clear();
    return TetEditStatus::kApplied;
  } catch (const std::bad_alloc&) {
    return TetEditStatus::kAllocationFailure;
  } catch (const std::length_error&) {
    return TetEditStatus::kIndexOverflow;
  }
}

// Validity of an interior reconnection or collapse is local. CavityEdit matches
// every cavity boundary face, with its inherited constraint, to exactly one
// replacement face, pairs every other replacement face with its reversed twin,
// and checks exact positive orientation. A positive simplicial chain whose
// boundary is the cavity boundary covers the cavity exactly once, so the
// replacement tiles the cavity and conforms to the unchanged outside cells. A
// collapsed vertex has dimension three and no source stratum, so no source
// facet or segment contains it; it may not appear in a replacement cell, and
// any cell of its star outside the cavity would leave an unmatched boundary
// face containing it. A collapse may move one interior survivor: its whole
// star is then in the cavity, so no boundary face holds it, and orientation
// is checked at its new carrier. Constrained interior faces must be
// reproduced, and an edge removed by the edit must not be a constrained
// segment. All allocation precedes the first topology write; staged ID records
// are rolled back if the commit cannot start.
TetEditStatus TetMesh::replace_local_cavity(const TetEdit& operation,
                                            const TetSegmentIndex* segment_index) {
  clear_implicit_facet_refusal();
  try {
    const bool collapse = operation.kind == TetEditKind::kCollapse;
    const bool reconnection = operation.kind == TetEditKind::kFlip23 ||
                              operation.kind == TetEditKind::kFlip32 ||
                              operation.kind == TetEditKind::kRingReconnect;
    if ((!collapse && !reconnection) || periodic_identity_.bound || !periodic_orbits_.empty() ||
        !quotient_cells_.empty() || operation.removed_cell_ids.empty() ||
        operation.replacement_cells.empty() ||
        operation.changed_vertices.size() > (collapse ? 1U : 0U) ||
        !operation.split_edges.empty() || !operation.removed_facet_ids.empty() ||
        !operation.replacement_facets.empty() || !operation.removed_segment_ids.empty() ||
        !operation.replacement_segments.empty() || !operation.periodic_members.empty() ||
        !operation.removed_periodic_orbit_ids.empty() ||
        !operation.replacement_periodic_orbits.empty() ||
        !operation.removed_quotient_cell_ids.empty() ||
        !operation.replacement_quotient_cells.empty() ||
        !operation.replacement_periodic_entity_maps.empty()) {
      return TetEditStatus::kRejectedTopology;
    }
    std::int32_t removed_vertex = -1;
    if (collapse) {
      if (operation.removed_vertex_ids.size() != 1 || operation.collapse_pairs.size() != 1 ||
          operation.collapse_pairs.front().removed_vertex_id !=
              operation.removed_vertex_ids.front()) {
        return TetEditStatus::kRejectedTopology;
      }
      removed_vertex = vertex_slot(operation.removed_vertex_ids.front());
      const std::int32_t survivor =
          vertex_slot(operation.collapse_pairs.front().survivor_vertex_id);
      if (!live_vertex(removed_vertex) || !live_vertex(survivor) || removed_vertex == survivor) {
        return TetEditStatus::kRejectedTopology;
      }
      if (protected_vertex(removed_vertex) || protection_radius(removed_vertex) > 0.0) {
        return TetEditStatus::kRejectedProtected;
      }
      if (vertex_dimension(removed_vertex) != 3 ||
          witness(removed_vertex).stratum != SourceStratum::kNone) {
        return TetEditStatus::kRejectedTopology;
      }
      // An unmoved survivor neither moves nor leaves, so it may be protected
      // or on the boundary. A moved survivor is a free interior vertex with
      // the checks of the batch route's moved collapse survivor.
      if (!operation.changed_vertices.empty()) {
        const TetEditVertex& moved = operation.changed_vertices.front();
        if (moved.id == std::numeric_limits<std::uint64_t>::max()) {
          return TetEditStatus::kIndexOverflow;
        }
        if (moved.id != operation.collapse_pairs.front().survivor_vertex_id ||
            vertex_dimension(survivor) != 3 || witness(survivor).stratum != SourceStratum::kNone ||
            !moved.ancestry.empty()) {
          return TetEditStatus::kRejectedTopology;
        }
        if (protected_vertex(survivor) || protection_radius(survivor) > 0.0 ||
            moved.protected_vertex || moved.protection_radius != 0.0 ||
            moved.witness.stratum != SourceStratum::kNone) {
          return TetEditStatus::kRejectedProtected;
        }
        TetEditVertex checked = moved;
        const auto at = static_cast<std::size_t>(survivor);
        if (!checked.edge_witness_supplied && !checked.has_edge_parameter &&
            vertex_has_edge_parameter_[at] != 0) {
          checked.has_edge_parameter = true;
          checked.edge_endpoints = vertex_edge_endpoints_[at];
          checked.edge_parameter = vertex_edge_parameters_[at];
        }
        if (!source_carrier_valid(checked)) return TetEditStatus::kInvalidGeometry;
      }
    } else if (!operation.removed_vertex_ids.empty() || !operation.collapse_pairs.empty()) {
      return TetEditStatus::kRejectedTopology;
    }

    std::vector<std::int32_t> removed_slots;
    removed_slots.reserve(operation.removed_cell_ids.size());
    std::int32_t region = kNoRegion;
    for (std::uint64_t id : operation.removed_cell_ids) {
      const std::int32_t slot = cell_slot(id);
      if (slot < 0 || !complex_.live(slot) || is_ghost(tet(slot))) {
        return TetEditStatus::kRejectedTopology;
      }
      if (removed_slots.empty()) {
        region = complex_.region(slot);
      } else if (complex_.region(slot) != region) {
        return TetEditStatus::kRejectedTopology;
      }
      removed_slots.push_back(slot);
    }
    std::vector<std::int32_t> sorted_removed = removed_slots;
    std::sort(sorted_removed.begin(), sorted_removed.end());
    if (std::adjacent_find(sorted_removed.begin(), sorted_removed.end()) != sorted_removed.end()) {
      return TetEditStatus::kRejectedTopology;
    }

    const std::size_t created = operation.replacement_cells.size();
    std::vector<std::int32_t> replacement_vertices;
    replacement_vertices.reserve(4 * created);
    std::set<std::uint64_t> replacement_edges;
    for (std::size_t row = 0; row < created; ++row) {
      const TetEditCell& cell = operation.replacement_cells[row];
      if (cell.id == std::numeric_limits<std::uint64_t>::max() || cell_index_.used(cell.id) ||
          cell.region != region) {
        return TetEditStatus::kRejectedTopology;
      }
      for (std::size_t prior = 0; prior < row; ++prior) {
        if (operation.replacement_cells[prior].id == cell.id) {
          return TetEditStatus::kRejectedTopology;
        }
      }
      for (std::size_t ancestor = 0; ancestor < cell.ancestor_cell_ids.size(); ++ancestor) {
        const std::uint64_t id = cell.ancestor_cell_ids[ancestor];
        if (!has_id(operation.removed_cell_ids, id) ||
            has_id(std::span(cell.ancestor_cell_ids).first(ancestor), id)) {
          return TetEditStatus::kRejectedTopology;
        }
      }
      for (int corner = 0; corner < 4; ++corner) {
        const std::int32_t slot = vertex_slot(cell.vertices[static_cast<std::size_t>(corner)]);
        if (!live_vertex(slot) || slot == removed_vertex ||
            cell.facet_sources[static_cast<std::size_t>(corner)] < kNoConstraint) {
          return TetEditStatus::kRejectedTopology;
        }
        replacement_vertices.push_back(slot);
      }
      const std::int32_t* local = replacement_vertices.data() + 4 * row;
      for (int first = 0; first < 4; ++first) {
        for (int second = first + 1; second < 4; ++second) {
          replacement_edges.insert(edge_key(local[first], local[second]));
        }
      }
    }
    if (removes_constrained_segment(removed_slots, replacement_edges, segment_index)) {
      return TetEditStatus::kRejectedProtected;
    }
    if (generation_ == std::numeric_limits<std::uint64_t>::max()) {
      return TetEditStatus::kIndexOverflow;
    }

    const RelocationOverlay overlay{operation.changed_vertices};
    const TetEditStatus committed =
        commit_local_cells(operation, replacement_vertices, removed_slots, {}, {},
                           operation.changed_vertices.empty() ? nullptr : &overlay);
    if (committed != TetEditStatus::kApplied) return committed;
    for (const TetEditVertex& moved : operation.changed_vertices) {
      const auto at = static_cast<std::size_t>(vertex_slot(moved.id));
      std::copy(moved.carrier.begin(), moved.carrier.end(), points_.begin() + 3 * at);
      witnesses_[at] = moved.witness;
      vertex_ancestry_.erase(moved.id);
      if (moved.has_edge_parameter) {
        vertex_has_edge_parameter_[at] = 1;
        vertex_edge_endpoints_[at] = moved.edge_endpoints;
        vertex_edge_parameters_[at] = moved.edge_parameter;
      } else if (moved.edge_witness_supplied) {
        vertex_has_edge_parameter_[at] = 0;
        vertex_edge_endpoints_[at] = {};
        vertex_edge_parameters_[at] = 0.0;
      }
    }
    if (collapse) {
      const std::uint64_t id = vertex_id(removed_vertex);
      vertex_live_[static_cast<std::size_t>(removed_vertex)] = 0;
      vertex_index_.retire(id);
      vertex_ancestry_.erase(id);
      set_vertex_size(removed_vertex, 0.0);
    }
    ++generation_;
    unmet_records_.clear();
    return TetEditStatus::kApplied;
  } catch (const std::bad_alloc&) {
    return TetEditStatus::kAllocationFailure;
  } catch (const std::length_error&) {
    return TetEditStatus::kIndexOverflow;
  }
}

TetEditStatus TetMesh::commit_local_cells(
    const TetEdit& operation, std::span<const std::int32_t> replacement_vertices,
    std::span<const std::int32_t> removed, std::span<const LocalGhostCell> ghosts,
    std::span<const std::pair<std::int32_t, int>> cleared_sides, const RelocationOverlay* overlay) {
  const std::size_t created = operation.replacement_cells.size();
  edit_.begin();
  for (std::int32_t slot : removed) {
    const EditStatus status = edit_.remove(slot);
    if (status != EditStatus::kOk) {
      edit_.rollback();
      return translate_edit_status(status);
    }
  }
  for (std::size_t row = 0; row < created; ++row) {
    const TetEditCell& cell = operation.replacement_cells[row];
    const EditStatus status =
        edit_.add(replacement_vertices.data() + 4 * row, cell.facet_sources.data(), cell.region);
    if (status != EditStatus::kOk) {
      edit_.rollback();
      return translate_edit_status(status);
    }
  }
  for (const LocalGhostCell& ghost : ghosts) {
    const std::int32_t constraints[4] = {ghost.source, kNoConstraint, kNoConstraint, kNoConstraint};
    const EditStatus status = edit_.add(ghost.vertices.data(), constraints, kNoRegion);
    if (status != EditStatus::kOk) {
      edit_.rollback();
      return translate_edit_status(status);
    }
  }
  // Retired constrained faces inside the cavity are not reproduced; their
  // labels (both sides) are cleared for the proof and restored on refusal.
  std::vector<std::tuple<std::int32_t, int, std::int32_t>> cleared;
  cleared.reserve(cleared_sides.size());
  for (const auto& [slot, face] : cleared_sides) {
    cleared.emplace_back(slot, face, complex_.constraint(slot, face));
  }
  const auto restore = [&]() noexcept {
    for (const auto& [slot, face, constraint] : cleared) {
      complex_.set_facet_constraint(slot, face, constraint);
    }
  };
  for (const auto& [slot, face] : cleared_sides) {
    complex_.set_facet_constraint(slot, face, kNoConstraint);
  }
  const EditStatus validated = edit_.validate([&](const std::int32_t* vertices) {
    return overlay == nullptr ? positive(vertices) : positive_with_relocation(vertices, *overlay);
  });
  if (validated != EditStatus::kOk) {
    edit_.rollback();
    restore();
    return translate_edit_status(validated);
  }

  // CavityEdit::commit reuses removed slots, then free slots, then appends.
  const std::size_t total = created + ghosts.size();
  const std::size_t extra = total > removed.size() ? total - removed.size() : 0;
  const std::size_t fresh = extra - std::min(extra, complex_.free_slots.size());
  const std::size_t cell_id_count = cell_ids_.size();
  // Rows below `staged` may hold staged ID records; replacement IDs were
  // unused, so erasing a row's keys removes only what this edit inserted.
  std::size_t staged = 0;
  const auto unstage = [&]() noexcept {
    for (std::size_t row = 0; row < staged; ++row) {
      const std::uint64_t id = operation.replacement_cells[row].id;
      cell_index_.forget(id);
      cell_ancestry_.erase(id);
    }
    cell_ids_.resize(cell_id_count);
  };
  EditStatus committed = EditStatus::kInternal;
  try {
    cell_ids_.resize(complex_.tets.size() + fresh, std::numeric_limits<std::uint64_t>::max());
    while (staged < created) {
      const TetEditCell& cell = operation.replacement_cells[staged++];
      cell_index_.bind(cell.id, TetIdIndex::kPending);
      cell_ancestry_.emplace(
          cell.id, TetCellAncestryRecord{
                       static_cast<std::int32_t>(operation.kind),
                       std::make_shared<const std::vector<std::uint64_t>>(cell.ancestor_cell_ids)});
    }
    committed = edit_.commit();
  } catch (...) {
    edit_.rollback();
    unstage();
    restore();
    throw;
  }
  if (committed != EditStatus::kOk) {
    edit_.rollback();
    unstage();
    restore();
    return translate_edit_status(committed);
  }

  for (std::uint64_t id : operation.removed_cell_ids)
    cell_index_.retire(id);
  for (std::int32_t slot : removed) {
    cell_ids_[static_cast<std::size_t>(slot)] = std::numeric_limits<std::uint64_t>::max();
  }
  const std::span<const std::int32_t> created_slots = edit_.created();
  for (std::size_t row = 0; row < created_slots.size(); ++row) {
    const std::int32_t slot = created_slots[row];
    if (row >= created) {
      cell_ids_[static_cast<std::size_t>(slot)] = std::numeric_limits<std::uint64_t>::max();
      continue;
    }
    const std::uint64_t id = operation.replacement_cells[row].id;
    cell_ids_[static_cast<std::size_t>(slot)] = id;
    cell_index_.set_slot(id, slot);
    if (id >= next_cell_id_) next_cell_id_ = id + 1;
  }
  return TetEditStatus::kApplied;
}

bool TetMesh::removes_constrained_segment(std::span<const std::int32_t> removed_slots,
                                          const std::set<std::uint64_t>& kept_edges,
                                          const TetSegmentIndex* segment_index) const {
  // Segment endpoints carry dimension at most one, so only such edges need
  // the segment bank.
  for (std::int32_t slot : removed_slots) {
    const Tetrahedron& cell = tet(slot);
    for (int first = 0; first < 4; ++first) {
      for (int second = first + 1; second < 4; ++second) {
        const std::int32_t a = cell.v[first];
        const std::int32_t b = cell.v[second];
        if (kept_edges.contains(edge_key(a, b)) || vertex_dimension(a) > 1 ||
            vertex_dimension(b) > 1) {
          continue;
        }
        const std::uint64_t id_a = vertex_id(a);
        const std::uint64_t id_b = vertex_id(b);
        const bool constrained =
            segment_index != nullptr
                ? segment_index->contains({std::min(id_a, id_b), std::max(id_a, id_b)})
                : std::any_of(
                      segments_.begin(), segments_.end(), [&](const TetSnapshotSegment& segment) {
                        return (segment.vertices[0] == id_a && segment.vertices[1] == id_b) ||
                               (segment.vertices[0] == id_b && segment.vertices[1] == id_a);
                      });
        if (constrained) {
          return true;
        }
      }
    }
  }
  return false;
}

// A star-shaped cavity coned to a new interior vertex. Every cone cell must be
// exactly positive; the cone then tiles the cavity (same chain argument as
// replace_local_cavity), the new point lies in the cavity interior and so
// coincides with no vertex, and every cavity vertex must remain on the
// cavity boundary except `removed_vertices`: exactly the buried vertices, each
// an unprotected interior vertex without a source witness (the vertices a
// collapse may remove), whose stars lie inside the cavity and are replaced.
// Constrained faces may bound the cavity but not lie inside it.
TetEditStatus TetMesh::insert_local_cone(const TetEditVertex& vertex,
                                         std::span<const std::int32_t> cavity,
                                         std::span<const std::int32_t> removed_vertices,
                                         std::vector<std::uint64_t>& created_cells,
                                         const TetSegmentIndex* segment_index) {
  clear_implicit_facet_refusal();
  created_cells.clear();
  try {
    if (periodic_identity_.bound || !periodic_orbits_.empty() || !quotient_cells_.empty() ||
        cavity.empty()) {
      return TetEditStatus::kRejectedTopology;
    }
    if (vertex.id == std::numeric_limits<std::uint64_t>::max() || vertex_index_.used(vertex.id) ||
        !vertex.ancestry.empty() || vertex.witness.stratum != SourceStratum::kNone ||
        vertex.protected_vertex || vertex.protection_radius != 0.0 || vertex.has_edge_parameter) {
      return TetEditStatus::kRejectedTopology;
    }
    for (double coordinate : vertex.carrier) {
      if (!std::isfinite(coordinate) || !coordinate_in_domain(coordinate)) {
        return TetEditStatus::kInvalidGeometry;
      }
    }
    if (vertex_ids_.size() >= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
      return TetEditStatus::kIndexOverflow;
    }

    std::vector<std::int32_t> sorted_cavity(cavity.begin(), cavity.end());
    std::sort(sorted_cavity.begin(), sorted_cavity.end());
    if (std::adjacent_find(sorted_cavity.begin(), sorted_cavity.end()) != sorted_cavity.end()) {
      return TetEditStatus::kRejectedTopology;
    }
    const auto in_cavity = [&](std::int32_t slot) {
      return std::binary_search(sorted_cavity.begin(), sorted_cavity.end(), slot);
    };
    std::int32_t region = kNoRegion;
    std::vector<BoundaryFacet> boundary;
    boundary.reserve(2 * cavity.size() + 2);
    std::set<std::uint64_t> kept_edges;
    std::vector<std::uint64_t> ancestors;
    ancestors.reserve(cavity.size());
    for (std::int32_t slot : cavity) {
      if (!complex_.live(slot) || is_ghost(tet(slot))) return TetEditStatus::kRejectedTopology;
      if (slot == cavity.front()) {
        region = complex_.region(slot);
      } else if (complex_.region(slot) != region) {
        return TetEditStatus::kRejectedTopology;
      }
      ancestors.push_back(cell_id(slot));
      const Tetrahedron& cell = tet(slot);
      for (int face = 0; face < 4; ++face) {
        const std::int32_t outside = cell.n[face];
        if (in_cavity(outside)) {
          if (complex_.constraint(slot, face) != kNoConstraint) {
            return TetEditStatus::kRejectedProtected;
          }
          continue;
        }
        if (!complex_.live(outside)) return TetEditStatus::kRejectedTopology;
        const int back = neighbor_slot(tet(outside), slot);
        if (back < 0) return TetEditStatus::kRejectedTopology;
        boundary.push_back({slot, face, outside, back});
        std::int32_t facet[3];
        oriented_facet(cell.v, face, facet);
        for (int corner = 0; corner < 3; ++corner) {
          kept_edges.insert(edge_key(facet[corner], facet[(corner + 1) % 3]));
        }
      }
    }
    std::sort(ancestors.begin(), ancestors.end());
    if (removes_constrained_segment(cavity, kept_edges, segment_index)) {
      return TetEditStatus::kRejectedProtected;
    }
    if (!removed_vertices.empty()) {
      for (std::size_t index = 0; index < removed_vertices.size(); ++index) {
        const std::int32_t removed = removed_vertices[index];
        if ((index > 0 && removed_vertices[index - 1] >= removed) || !live_vertex(removed)) {
          return TetEditStatus::kRejectedTopology;
        }
        if (protected_vertex(removed) || protection_radius(removed) > 0.0) {
          return TetEditStatus::kRejectedProtected;
        }
        if (vertex_dimension(removed) != 3 || witness(removed).stratum != SourceStratum::kNone) {
          return TetEditStatus::kRejectedTopology;
        }
      }
      std::vector<std::int32_t> kept;
      kept.reserve(3 * boundary.size());
      for (const BoundaryFacet& face : boundary) {
        const Tetrahedron& cell = tet(face.tet);
        for (int corner = 0; corner < 4; ++corner) {
          if (corner != face.slot) kept.push_back(cell.v[corner]);
        }
      }
      std::sort(kept.begin(), kept.end());
      std::vector<std::int32_t> buried;
      for (std::int32_t slot : cavity) {
        for (std::int32_t corner : tet(slot).v) {
          if (!std::binary_search(kept.begin(), kept.end(), corner)) buried.push_back(corner);
        }
      }
      std::sort(buried.begin(), buried.end());
      buried.erase(std::unique(buried.begin(), buried.end()), buried.end());
      if (!std::equal(buried.begin(), buried.end(), removed_vertices.begin(),
                      removed_vertices.end())) {
        return TetEditStatus::kRejectedTopology;
      }
    }
    const std::int32_t center = static_cast<std::int32_t>(vertex_ids_.size());
    if (boundary.size() > std::numeric_limits<std::uint64_t>::max() - next_cell_id_ ||
        generation_ == std::numeric_limits<std::uint64_t>::max()) {
      return TetEditStatus::kIndexOverflow;
    }

    // Stage the vertex record so exact orientation can address it; every
    // staged record is removed again unless the cone commits.
    const std::size_t vertex_count = vertex_ids_.size();
    const std::size_t cell_id_count = cell_ids_.size();
    std::size_t staged_cells = 0;
    bool vertex_staged = false;
    const auto unstage = [&]() noexcept {
      for (std::size_t row = 0; row < staged_cells; ++row) {
        const std::uint64_t id = next_cell_id_ + row;
        cell_index_.forget(id);
        cell_ancestry_.erase(id);
      }
      cell_ids_.resize(cell_id_count);
      if (vertex_staged) {
        vertex_index_.forget(vertex.id);
      }
      points_.resize(3 * vertex_count);
      vertex_ids_.resize(vertex_count);
      vertex_live_.resize(vertex_count);
      vertex_dimension_.resize(vertex_count);
      protection_radii_.resize(vertex_count);
      protected_vertices_.resize(vertex_count);
      witnesses_.resize(vertex_count);
      vertex_has_edge_parameter_.resize(vertex_count);
      vertex_edge_endpoints_.resize(vertex_count);
      vertex_edge_parameters_.resize(vertex_count);
    };
    ConeInsertion inserted = ConeInsertion::kInternal;
    try {
      points_.insert(points_.end(), vertex.carrier.begin(), vertex.carrier.end());
      vertex_ids_.push_back(vertex.id);
      vertex_live_.push_back(1);
      vertex_dimension_.push_back(3);
      protection_radii_.push_back(0.0);
      protected_vertices_.push_back(0);
      witnesses_.push_back(vertex.witness);
      vertex_has_edge_parameter_.push_back(0);
      vertex_edge_endpoints_.push_back({});
      vertex_edge_parameters_.push_back(0.0);
      vertex_staged = true;
      vertex_index_.bind(vertex.id, center);
      const std::size_t created = boundary.size();
      const std::size_t extra = created > cavity.size() ? created - cavity.size() : 0;
      const std::size_t fresh = extra - std::min(extra, complex_.free_slots.size());
      cell_ids_.resize(complex_.tets.size() + fresh, std::numeric_limits<std::uint64_t>::max());
      const auto shared_ancestors =
          std::make_shared<const std::vector<std::uint64_t>>(std::move(ancestors));
      while (staged_cells < created) {
        const std::uint64_t id = next_cell_id_ + staged_cells++;
        if (cell_index_.used(id)) {
          --staged_cells;
          unstage();
          return TetEditStatus::kRejectedTopology;
        }
        cell_index_.bind(id, TetIdIndex::kPending);
        cell_ancestry_.emplace(
            id, TetCellAncestryRecord{static_cast<std::int32_t>(TetEditKind::kRefineCell),
                                      shared_ancestors});
      }
      created_cells.reserve(created);
      inserted = insert_checked_cone(
          complex_, edit_, [this](const std::int32_t* v) { return positive(v); }, center, cavity,
          boundary, !removed_vertices.empty());
    } catch (...) {
      edit_.rollback();
      unstage();
      throw;
    }
    switch (inserted) {
      case ConeInsertion::kApplied:
        break;
      case ConeInsertion::kInvertedCell:
        unstage();
        return TetEditStatus::kInvalidGeometry;
      case ConeInsertion::kRemovesVertex:
        unstage();
        return TetEditStatus::kRejectedTopology;
      case ConeInsertion::kSlotLimit:
        unstage();
        return TetEditStatus::kIndexOverflow;
      case ConeInsertion::kInternal:
        // A cone whose boundary does not link is refused before any write;
        // exact positivity of every cone cell excludes it.
        unstage();
        return TetEditStatus::kRejectedTopology;
    }
    for (std::int32_t slot : cavity) {
      cell_index_.retire(cell_id(slot));
      cell_ids_[static_cast<std::size_t>(slot)] = std::numeric_limits<std::uint64_t>::max();
    }
    const std::span<const std::int32_t> created_slots = edit_.created();
    for (std::size_t row = 0; row < created_slots.size(); ++row) {
      const std::uint64_t id = next_cell_id_ + row;
      const std::int32_t slot = created_slots[row];
      cell_ids_[static_cast<std::size_t>(slot)] = id;
      cell_index_.set_slot(id, slot);
      created_cells.push_back(id);
    }
    next_cell_id_ += created_slots.size();
    for (std::int32_t removed : removed_vertices) {
      const std::uint64_t id = vertex_id(removed);
      vertex_live_[static_cast<std::size_t>(removed)] = 0;
      vertex_index_.retire(id);
      vertex_ancestry_.erase(id);
      set_vertex_size(removed, 0.0);
    }
    if (vertex.id >= next_vertex_id_) next_vertex_id_ = vertex.id + 1;
    ++generation_;
    unmet_records_.clear();
    return TetEditStatus::kApplied;
  } catch (const std::bad_alloc&) {
    return TetEditStatus::kAllocationFailure;
  } catch (const std::length_error&) {
    return TetEditStatus::kIndexOverflow;
  }
}

// A constrained boundary point p (a source witness whose exact point S is
// authoritative) inserted into the cavity `cavity` of finite and hull ghost
// cells around it: on a facet (a facet-stratum witness, or a plane-stratum
// witness on the facet's declared plane), or on the constrained segment
// (a, b) of `segment_rows` (segment-stratum witness on its source).
// The constrained faces strictly inside the cavity (`facet_rows`) are disks
// of their facets, one around p in its facet, or one per facet through
// (a, b) on that facet's side of the segment; each is replaced by the fan of
// p over its boundary edges other than (a, b), and every cavity boundary face
// is coned to p. Cone faces through p and a disk boundary edge carry that
// edge's source on both sides; each fan triangle inherits the source,
// orientation and vertex order of the subfacet it replaces along that edge
// and must lie on its source with that orientation (source_face_valid, on
// exact positions), so the fans, closed around p, tile the disks exactly and
// the domain boundary does not move. The segment is replaced by its halves
// (a, p) and (p, b), which must lie on its source. CavityEdit proves that the
// cone conforms to the unchanged outside cells and that every finite cone
// cell is exactly positive; edges inside a disk and the split segment must
// leave the mesh, no other segment may, and every cavity vertex stays on the
// cavity boundary. Fan triangles overwrite the facet rows in order and the
// rest are appended; the first segment half overwrites the segment row and
// the second is appended.
TetEditStatus TetMesh::insert_local_boundary_point(const TetEditVertex& vertex,
                                                   std::span<const std::int32_t> cavity,
                                                   std::span<const std::size_t> facet_rows,
                                                   std::span<const std::size_t> segment_rows,
                                                   std::vector<std::uint64_t>& created_cells,
                                                   const TetSegmentIndex* segment_index) {
  clear_implicit_facet_refusal();
  created_cells.clear();
  try {
    if (policy_ == BoundaryPolicy::kFixed) return TetEditStatus::kRejectedProtected;
    if (periodic_identity_.bound || !periodic_orbits_.empty() || !quotient_cells_.empty() ||
        cavity.empty() || (facet_rows.empty() && segment_rows.empty()) || segment_rows.size() > 1) {
      return TetEditStatus::kRejectedTopology;
    }
    const SourceStratum stratum = !segment_rows.empty() ? SourceStratum::kSegment
                                  : vertex.witness.stratum == SourceStratum::kPlane
                                      ? SourceStratum::kPlane
                                      : SourceStratum::kFacet;
    if (vertex.id == std::numeric_limits<std::uint64_t>::max() || vertex_index_.used(vertex.id) ||
        vertex.protected_vertex || vertex.protection_radius != 0.0 || vertex.has_edge_parameter ||
        !vertex.ancestry.empty() || vertex.witness.stratum != stratum ||
        !source_carrier_valid(vertex)) {
      return TetEditStatus::kRejectedTopology;
    }
    if (vertex_ids_.size() >= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
      return TetEditStatus::kIndexOverflow;
    }
    std::vector<std::int32_t> sorted_cavity(cavity.begin(), cavity.end());
    std::sort(sorted_cavity.begin(), sorted_cavity.end());
    if (std::adjacent_find(sorted_cavity.begin(), sorted_cavity.end()) != sorted_cavity.end()) {
      return TetEditStatus::kRejectedTopology;
    }
    const auto in_cavity = [&](std::int32_t slot) {
      return std::binary_search(sorted_cavity.begin(), sorted_cavity.end(), slot);
    };

    // The split segment.
    std::array<std::int32_t, 2> split{-1, -1};
    std::uint64_t split_key = 0;
    std::int32_t segment_source = kNoConstraint;
    if (!segment_rows.empty()) {
      const std::size_t row = segment_rows.front();
      if (row >= segments_.size()) return TetEditStatus::kRejectedTopology;
      const TetSnapshotSegment& segment = segments_[row];
      if (segment.protected_segment) return TetEditStatus::kRejectedProtected;
      split = {vertex_slot(segment.vertices[0]), vertex_slot(segment.vertices[1])};
      if (!live_vertex(split[0]) || !live_vertex(split[1])) return TetEditStatus::kRejectedTopology;
      split_key = edge_key(split[0], split[1]);
      segment_source = segment.source;
      const std::size_t entity = static_cast<std::size_t>(vertex.witness.entity);
      if (entity >= source_segment_groups_.size() ||
          source_segment_groups_[entity] != segment_source) {
        return TetEditStatus::kInvalidGeometry;
      }
    }

    // The disks: their faces, their interior edges and their directed boundaries.
    struct DiskEdge {
      std::int32_t from = -1;
      std::int32_t to = -1;
      std::int32_t source = kNoConstraint;
      std::int8_t orientation = 1;
    };
    std::map<SortedFace, std::int32_t> disk_faces;
    std::map<std::uint64_t, int> edge_uses;
    std::map<std::uint64_t, DiskEdge> directed;
    for (std::size_t row : facet_rows) {
      if (row >= facets_.size()) return TetEditStatus::kRejectedTopology;
      const TetSnapshotFacet& facet = facets_[row];
      if (facet.protected_facet) return TetEditStatus::kRejectedProtected;
      if (facet.source == kNoConstraint) return TetEditStatus::kRejectedTopology;
      std::int32_t slots[3];
      for (int corner = 0; corner < 3; ++corner) {
        slots[corner] = vertex_slot(facet.vertices[static_cast<std::size_t>(corner)]);
        if (!live_vertex(slots[corner])) return TetEditStatus::kRejectedTopology;
      }
      if (!disk_faces.emplace(sorted_face(slots), facet.source).second) {
        return TetEditStatus::kRejectedTopology;
      }
      for (int corner = 0; corner < 3; ++corner) {
        const std::int32_t from = slots[corner];
        const std::int32_t to = slots[(corner + 1) % 3];
        const std::uint64_t key = edge_key(from, to);
        ++edge_uses[key];
        directed[key] = {from, to, facet.source, facet.orientation};
      }
    }
    std::vector<DiskEdge> polygon;
    std::map<std::uint64_t, std::int32_t> polygon_sources;
    std::set<std::uint64_t> interior_edges;
    for (const auto& [key, uses] : edge_uses) {
      if (key == split_key && split[0] >= 0) continue;
      if (uses > 2) return TetEditStatus::kRejectedTopology;
      if (uses == 2) {
        interior_edges.insert(key);
      } else {
        polygon.push_back(directed[key]);
        polygon_sources.emplace(key, directed[key].source);
      }
    }
    // A split segment on facets is an edge of their disks; an embedded one
    // (no facet rows) lies on no constrained face, which the cavity checks
    // below enforce: such a face inside the cavity is no disk face, and one
    // on its boundary keeps the split segment.
    if (split[0] >= 0 && !facet_rows.empty() && !edge_uses.contains(split_key)) {
      return TetEditStatus::kRejectedTopology;
    }
    if (polygon.size() < facet_rows.size()) return TetEditStatus::kRejectedTopology;
    std::vector<BoundaryFacet> boundary;
    std::vector<std::int32_t> finite;
    std::vector<std::int32_t> ghosts;
    std::set<std::uint64_t> kept_edges;
    std::set<std::int32_t> kept_vertices;
    std::vector<std::pair<std::int32_t, int>> disk_sides;
    std::vector<std::uint64_t> ancestors;
    for (std::int32_t slot : sorted_cavity) {
      if (!complex_.live(slot)) return TetEditStatus::kRejectedTopology;
      const Tetrahedron& cell = tet(slot);
      (is_ghost(cell) ? ghosts : finite).push_back(slot);
      if (!is_ghost(cell)) ancestors.push_back(cell_id(slot));
      for (int face = 0; face < 4; ++face) {
        const std::int32_t outside = cell.n[face];
        if (in_cavity(outside)) {
          const std::int32_t constraint = complex_.constraint(slot, face);
          if (constraint != kNoConstraint) {
            std::int32_t corners[3];
            oriented_facet(cell.v, face, corners);
            const auto disk_face = disk_faces.find(sorted_face(corners));
            if (disk_face == disk_faces.end() || disk_face->second != constraint) {
              return TetEditStatus::kRejectedProtected;
            }
            disk_sides.emplace_back(slot, face);
          }
          continue;
        }
        if (!complex_.live(outside)) return TetEditStatus::kRejectedTopology;
        const int back = neighbor_slot(tet(outside), slot);
        if (back < 0) return TetEditStatus::kRejectedTopology;
        boundary.push_back({slot, face, outside, back});
        std::int32_t corners[3];
        oriented_facet(cell.v, face, corners);
        for (int corner = 0; corner < 3; ++corner) {
          if (corners[corner] >= 0) kept_vertices.insert(corners[corner]);
          if (corners[corner] >= 0 && corners[(corner + 1) % 3] >= 0) {
            kept_edges.insert(edge_key(corners[corner], corners[(corner + 1) % 3]));
          }
        }
      }
    }
    // Each disk face is seen from both of its cells.
    if (disk_sides.size() != 2 * facet_rows.size()) return TetEditStatus::kRejectedTopology;
    for (std::int32_t slot : sorted_cavity) {
      for (std::int32_t corner : tet(slot).v) {
        if (corner >= 0 && !kept_vertices.contains(corner)) return TetEditStatus::kRejectedTopology;
      }
    }
    for (std::uint64_t key : interior_edges) {
      if (kept_edges.contains(key)) return TetEditStatus::kRejectedTopology;
    }
    for (const auto& [key, edge_source] : polygon_sources) {
      if (!kept_edges.contains(key)) return TetEditStatus::kRejectedTopology;
    }
    if (split[0] >= 0 && kept_edges.contains(split_key)) return TetEditStatus::kRejectedTopology;
    // Only the split segment may leave the mesh.
    std::set<std::uint64_t> allowed_edges = kept_edges;
    if (split[0] >= 0) allowed_edges.insert(split_key);
    if (removes_constrained_segment(finite, allowed_edges, segment_index)) {
      return TetEditStatus::kRejectedProtected;
    }
    std::sort(ancestors.begin(), ancestors.end());
    const std::uint64_t max_id = std::numeric_limits<std::uint64_t>::max();
    if (boundary.size() > max_id - next_cell_id_ || polygon.size() > max_id - next_facet_id_ ||
        next_segment_id_ > max_id - 2 || generation_ == max_id) {
      return TetEditStatus::kIndexOverflow;
    }

    const std::int32_t center = static_cast<std::int32_t>(vertex_ids_.size());
    const std::size_t vertex_count = vertex_ids_.size();
    const std::size_t cell_id_count = cell_ids_.size();
    const std::size_t facet_count = facets_.size();
    const std::size_t segment_count = segments_.size();
    std::size_t staged_cells = 0;
    std::size_t staged_facets = 0;
    std::size_t staged_segments = 0;
    bool vertex_staged = false;
    std::vector<std::tuple<std::int32_t, int, std::int32_t>> cleared_faces;
    const auto unstage = [&]() noexcept {
      for (const auto& [slot, face, constraint] : cleared_faces) {
        complex_.set_facet_constraint(slot, face, constraint);
      }
      cleared_faces.clear();
      for (std::size_t row = 0; row < staged_cells; ++row) {
        const std::uint64_t id = next_cell_id_ + row;
        cell_index_.forget(id);
        cell_ancestry_.erase(id);
      }
      for (std::size_t row = 0; row < staged_facets; ++row) {
        facet_index_.forget(next_facet_id_ + row);
      }
      for (std::size_t row = 0; row < staged_segments; ++row) {
        segment_index_.forget(next_segment_id_ + row);
      }
      cell_ids_.resize(cell_id_count);
      facets_.resize(facet_count);
      segments_.resize(segment_count);
      if (vertex_staged) {
        vertex_index_.forget(vertex.id);
      }
      points_.resize(3 * vertex_count);
      vertex_ids_.resize(vertex_count);
      vertex_live_.resize(vertex_count);
      vertex_dimension_.resize(vertex_count);
      protection_radii_.resize(vertex_count);
      protected_vertices_.resize(vertex_count);
      witnesses_.resize(vertex_count);
      vertex_has_edge_parameter_.resize(vertex_count);
      vertex_edge_endpoints_.resize(vertex_count);
      vertex_edge_parameters_.resize(vertex_count);
    };
    const auto reject = [&](TetEditStatus status) {
      edit_.rollback();
      unstage();
      return status;
    };
    std::vector<TetSnapshotFacet> fan;
    fan.reserve(polygon.size());
    try {
      points_.insert(points_.end(), vertex.carrier.begin(), vertex.carrier.end());
      vertex_ids_.push_back(vertex.id);
      vertex_live_.push_back(1);
      vertex_dimension_.push_back(stratum == SourceStratum::kSegment ? 1 : 2);
      protection_radii_.push_back(0.0);
      protected_vertices_.push_back(0);
      witnesses_.push_back(vertex.witness);
      vertex_has_edge_parameter_.push_back(0);
      vertex_edge_endpoints_.push_back({});
      vertex_edge_parameters_.push_back(0.0);
      vertex_staged = true;
      vertex_index_.bind(vertex.id, center);

      for (const DiskEdge& edge : polygon) {
        TetEditFacet record;
        record.vertices = {vertex_id(edge.from), vertex_id(edge.to), vertex.id};
        record.source = edge.source;
        record.orientation = edge.orientation;
        if (!source_face_valid(record)) return reject(source_face_refusal_status());
        TetSnapshotFacet facet;
        facet.vertices = record.vertices;
        facet.source = edge.source;
        facet.orientation = edge.orientation;
        fan.push_back(facet);
      }
      if (implicit_source_) {
        std::vector<TetSnapshotFacet> future_facets;
        future_facets.reserve(facets_.size() - facet_rows.size() + fan.size());
        for (std::size_t row = 0; row < facets_.size(); ++row) {
          if (std::find(facet_rows.begin(), facet_rows.end(), row) == facet_rows.end()) {
            future_facets.push_back(facets_[row]);
          }
        }
        future_facets.insert(future_facets.end(), fan.begin(), fan.end());
        const std::unordered_set<std::uint64_t> changed{vertex.id};
        if (!implicit_facets_embedded(future_facets, implicit_source_->groups, nullptr, &changed)) {
          return reject(TetEditStatus::kInvalidGeometry);
        }
      }
      if (split[0] >= 0) {
        for (int half = 0; half < 2; ++half) {
          TetEditSegment record;
          record.vertices = {half == 0 ? vertex_id(split[0]) : vertex.id,
                             half == 0 ? vertex.id : vertex_id(split[1])};
          record.source = segment_source;
          if (!source_segment_valid(record)) return reject(TetEditStatus::kInvalidGeometry);
        }
      }

      edit_.begin();
      for (const std::vector<std::int32_t>* cells : {&finite, &ghosts}) {
        for (std::int32_t slot : *cells) {
          const EditStatus status = edit_.remove(slot);
          if (status != EditStatus::kOk) return reject(translate_edit_status(status));
        }
      }
      // Finite cone cells first: created()[row] for row < finite_cone
      // receives the cell ID next_cell_id_ + row.
      std::size_t finite_cone = 0;
      for (const bool ghost_pass : {false, true}) {
        for (const BoundaryFacet& face : boundary) {
          Tetrahedron cone = tet(face.tet);
          cone.v[face.slot] = center;
          if (is_ghost(cone) != ghost_pass) continue;
          std::int32_t constraints[4];
          for (int corner = 0; corner < 4; ++corner) {
            if (corner == face.slot) {
              constraints[corner] = complex_.constraint(face.tet, face.slot);
              continue;
            }
            std::int32_t pair[2];
            int count = 0;
            for (int other = 0; other < 4; ++other) {
              if (other != corner && other != face.slot) pair[count++] = cone.v[other];
            }
            const auto polygon_edge = pair[0] >= 0 && pair[1] >= 0
                                          ? polygon_sources.find(edge_key(pair[0], pair[1]))
                                          : polygon_sources.end();
            constraints[corner] =
                polygon_edge == polygon_sources.end() ? kNoConstraint : polygon_edge->second;
          }
          const EditStatus status = edit_.add(cone.v, constraints, complex_.region(face.tet));
          if (status != EditStatus::kOk) return reject(translate_edit_status(status));
          if (!ghost_pass) ++finite_cone;
        }
      }
      // Both sides of each disk face are listed and clearing one side clears
      // the other, so every constraint is captured before any is cleared.
      cleared_faces.reserve(disk_sides.size());
      for (const auto& [slot, face] : disk_sides) {
        cleared_faces.emplace_back(slot, face, complex_.constraint(slot, face));
      }
      for (const auto& [slot, face] : disk_sides) {
        complex_.set_facet_constraint(slot, face, kNoConstraint);
      }
      const EditStatus validated =
          edit_.validate([this](const std::int32_t* vertices) { return positive(vertices); });
      if (validated != EditStatus::kOk) return reject(translate_edit_status(validated));

      const std::size_t fresh =
          boundary.size() - std::min(boundary.size(), complex_.free_slots.size() + cavity.size());
      cell_ids_.resize(complex_.tets.size() + fresh, max_id);
      facets_.reserve(facet_count + fan.size() - facet_rows.size());
      segments_.reserve(segment_count + segment_rows.size());
      while (staged_facets < fan.size())
        facet_index_.mark_used(next_facet_id_ + staged_facets++);
      while (staged_segments < 2 * segment_rows.size()) {
        segment_index_.mark_used(next_segment_id_ + staged_segments++);
      }
      created_cells.reserve(finite_cone);
      const auto shared_ancestors =
          std::make_shared<const std::vector<std::uint64_t>>(std::move(ancestors));
      while (staged_cells < finite_cone) {
        const std::uint64_t id = next_cell_id_ + staged_cells++;
        if (cell_index_.used(id)) {
          --staged_cells;
          return reject(TetEditStatus::kRejectedTopology);
        }
        cell_index_.bind(id, TetIdIndex::kPending);
        cell_ancestry_.emplace(
            id, TetCellAncestryRecord{static_cast<std::int32_t>(TetEditKind::kRefineCell),
                                      shared_ancestors});
      }
      const EditStatus committed = edit_.commit();
      if (committed != EditStatus::kOk) return reject(translate_edit_status(committed));
    } catch (...) {
      edit_.rollback();
      unstage();
      throw;
    }

    for (std::int32_t slot : finite)
      cell_index_.retire(cell_id(slot));
    for (std::int32_t slot : sorted_cavity)
      cell_ids_[static_cast<std::size_t>(slot)] = max_id;
    const std::span<const std::int32_t> created_slots = edit_.created();
    for (std::size_t row = 0; row < created_slots.size(); ++row) {
      const std::int32_t slot = created_slots[row];
      if (row >= staged_cells) {
        cell_ids_[static_cast<std::size_t>(slot)] = max_id;
        continue;
      }
      const std::uint64_t id = next_cell_id_ + row;
      cell_ids_[static_cast<std::size_t>(slot)] = id;
      cell_index_.set_slot(id, slot);
      created_cells.push_back(id);
    }
    next_cell_id_ += staged_cells;
    for (std::size_t index = 0; index < fan.size(); ++index) {
      fan[index].id = next_facet_id_ + index;
      if (index < facet_rows.size()) {
        facets_[facet_rows[index]] = fan[index];
      } else {
        facets_.push_back(fan[index]);
      }
    }
    next_facet_id_ += fan.size();
    if (split[0] >= 0) {
      TetSnapshotSegment& first_half = segments_[segment_rows.front()];
      TetSnapshotSegment second_half = first_half;
      first_half.id = next_segment_id_;
      second_half.id = next_segment_id_ + 1;
      first_half.vertices = {vertex_id(split[0]), vertex.id};
      second_half.vertices = {vertex.id, vertex_id(split[1])};
      segments_.push_back(second_half);
      next_segment_id_ += 2;
    }
    if (vertex.id >= next_vertex_id_) next_vertex_id_ = vertex.id + 1;
    ++generation_;
    unmet_records_.clear();
    return TetEditStatus::kApplied;
  } catch (const std::bad_alloc&) {
    return TetEditStatus::kAllocationFailure;
  } catch (const std::length_error&) {
    return TetEditStatus::kIndexOverflow;
  }
}

// Visibility walk from `start` to `point` without crossing a constrained or
// hull face, Bowyer-Watson growth across unconstrained faces by exact
// insphere (seeded with the walked cells of the root's region when
// `keep_walk`, so the cavity can replace the start cell even when its
// circumsphere excludes `point`), then shrinking (dropping a cell and keeping
// the root's component) until every cone cell is exactly positive and
// measurable by the quality criteria (finite circumsphere, positive relative
// determinant, finite dihedral angles) and every cavity vertex and
// constrained segment stays on the cavity boundary. The root contains
// `point`, so its cone is positive unless `point` is too close to its faces,
// in which case the cavity is refused.
TetCavityStatus TetMesh::insertion_cavity(std::int32_t start, const double* point, bool keep_walk,
                                          TetInsertionCavity& cavity,
                                          const TetSegmentIndex* segment_index) const {
  cavity.cells.clear();
  cavity.members.clear();
  cavity.root = -1;
  cavity.blocked_cell = -1;
  cavity.blocked_face = -1;
  std::int32_t current = start;
  std::vector<std::int32_t> walk;
  std::unordered_set<std::int32_t>& visited = cavity.members;
  for (;;) {
    if (!visited.insert(current).second) return TetCavityStatus::kRefused;
    const Tetrahedron& cell = tet(current);
    int exit_face = -1;
    for (int face = 0; face < 4 && exit_face < 0; ++face) {
      std::int32_t facet[3];
      oriented_facet(cell.v, face, facet);
      if (orient3d(this->point(facet[0]), this->point(facet[1]), this->point(facet[2]), point) <
          0) {
        exit_face = face;
      }
    }
    if (exit_face < 0) break;
    const std::int32_t next = cell.n[exit_face];
    if (complex_.constraint(current, exit_face) != kNoConstraint || !complex_.live(next) ||
        is_ghost(tet(next))) {
      cavity.blocked_cell = current;
      cavity.blocked_face = exit_face;
      visited.clear();
      return TetCavityStatus::kBlocked;
    }
    walk.push_back(current);
    current = next;
  }

  const std::int32_t root = current;
  std::vector<std::int32_t>& cells = cavity.cells;
  std::unordered_set<std::int32_t>& members = cavity.members;
  cells.assign(1, root);
  members.clear();
  members.insert(root);
  std::vector<std::int32_t> stack(1, root);
  if (keep_walk) {
    for (std::int32_t cell : walk) {
      if (complex_.region(cell) != complex_.region(root)) continue;
      members.insert(cell);
      cells.push_back(cell);
      stack.push_back(cell);
    }
  }
  while (!stack.empty()) {
    const std::int32_t cell = stack.back();
    stack.pop_back();
    for (int face = 0; face < 4; ++face) {
      const std::int32_t next = tet(cell).n[face];
      if (complex_.constraint(cell, face) != kNoConstraint || !complex_.live(next) ||
          is_ghost(tet(next)) || members.contains(next) ||
          complex_.region(next) != complex_.region(root)) {
        continue;
      }
      const Tetrahedron& candidate = tet(next);
      if (metric_insphere(this->point(candidate.v[0]), this->point(candidate.v[1]),
                          this->point(candidate.v[2]), this->point(candidate.v[3]), point) > 0) {
        members.insert(next);
        cells.push_back(next);
        stack.push_back(next);
      }
    }
  }

  for (;;) {
    std::int32_t drop = -1;
    std::set<std::uint64_t> kept_edges;
    std::set<std::int32_t> boundary_vertices;
    for (std::int32_t cell : cells) {
      const Tetrahedron& tetrahedron = tet(cell);
      for (int face = 0; face < 4 && drop < 0; ++face) {
        if (members.contains(tetrahedron.n[face])) continue;
        std::array<const double*, 4> cone{};
        for (int corner = 0; corner < 4; ++corner) {
          cone[static_cast<std::size_t>(corner)] =
              corner == face ? point : this->point(tetrahedron.v[corner]);
        }
        if (orient3d(cone[0], cone[1], cone[2], cone[3]) <= 0 || !measurable_cone(*this, cone)) {
          drop = cell;
          break;
        }
        std::int32_t facet[3];
        oriented_facet(tetrahedron.v, face, facet);
        for (int corner = 0; corner < 3; ++corner) {
          boundary_vertices.insert(facet[corner]);
          kept_edges.insert(edge_key(facet[corner], facet[(corner + 1) % 3]));
        }
      }
      if (drop >= 0) break;
    }
    if (drop < 0) {
      for (std::int32_t cell : cells) {
        if (cell == root) continue;
        const bool loses_vertex =
            std::any_of(tet(cell).v, tet(cell).v + 4,
                        [&](std::int32_t vertex) { return !boundary_vertices.contains(vertex); });
        const std::int32_t single[1]{cell};
        if (loses_vertex || removes_constrained_segment(single, kept_edges, segment_index)) {
          drop = cell;
          break;
        }
      }
    }
    if (drop < 0) break;
    if (drop == root) {
      cells.clear();
      members.clear();
      return TetCavityStatus::kRefused;
    }
    members.erase(drop);
    std::unordered_set<std::int32_t> reached{root};
    stack.assign(1, root);
    std::vector<std::int32_t> connected{root};
    while (!stack.empty()) {
      const std::int32_t cell = stack.back();
      stack.pop_back();
      for (std::int32_t next : tet(cell).n) {
        if (members.contains(next) && reached.insert(next).second) {
          connected.push_back(next);
          stack.push_back(next);
        }
      }
    }
    cells.swap(connected);
    members.swap(reached);
  }
  cavity.root = root;
  return TetCavityStatus::kFound;
}

// The cavity of a constrained boundary point: the cells on both sides of the
// disk faces (`disk_sides`, each a finite cell and its face slot; the other
// side is the neighbor across it, a hull ghost when the facet is on the hull),
// or for a point on an embedded segment (no disk faces) the finite cells
// around the segment (`segment_star`), which must all go with it,
// grown by Bowyer-Watson across unconstrained faces into finite cells whose
// circumspheres strictly contain the point's carrier, then made star-shaped:
// while a finite cone cell over the cavity boundary is not positive (the
// exact predicate of the commit, on the exact source positions) and
// measurable on carriers, a grown cell is dropped (keeping the component of
// the disk cells), or for a disk cell the cavity grows across that face into
// the finite cell beyond an unconstrained face, which is kept from then on;
// a cell whose drop keeps a vertex or constrained segment off the boundary
// is dropped likewise. Refused when a disk cell would have to go.
TetCavityStatus TetMesh::boundary_insertion_cavity(
    const TetEditVertex& vertex, std::span<const std::pair<std::int32_t, int>> disk_sides,
    std::array<std::int32_t, 2> split_segment, std::span<const std::int32_t> segment_star,
    std::vector<std::int32_t>& cells, const TetSegmentIndex* segment_index) const {
  const double* point = vertex.carrier.data();
  cells.clear();
  std::unordered_set<std::int32_t> members;
  std::unordered_set<std::int32_t> disk_cells;
  if (disk_sides.empty() == segment_star.empty() ||
      (!segment_star.empty() && split_segment[0] < 0)) {
    return TetCavityStatus::kRefused;
  }
  std::set<SortedFace> disk_faces;
  for (const auto& [cell, face] : disk_sides) {
    if (!complex_.live(cell) || is_ghost(tet(cell)) || face < 0 || face > 3 ||
        complex_.constraint(cell, face) == kNoConstraint) {
      return TetCavityStatus::kRefused;
    }
    const std::int32_t other = tet(cell).n[face];
    if (!complex_.live(other)) return TetCavityStatus::kRefused;
    disk_cells.insert(cell);
    disk_cells.insert(other);
    std::int32_t corners[3];
    oriented_facet(tet(cell).v, face, corners);
    disk_faces.insert(sorted_face(corners));
  }
  for (std::int32_t cell : segment_star) {
    if (!complex_.live(cell) || is_ghost(tet(cell))) return TetCavityStatus::kRefused;
    const Tetrahedron& tetrahedron = tet(cell);
    if (std::find(tetrahedron.v, tetrahedron.v + 4, split_segment[0]) == tetrahedron.v + 4 ||
        std::find(tetrahedron.v, tetrahedron.v + 4, split_segment[1]) == tetrahedron.v + 4) {
      return TetCavityStatus::kRefused;
    }
    disk_cells.insert(cell);
  }
  std::vector<std::int32_t> stack;
  for (std::int32_t cell : disk_cells) {
    members.insert(cell);
    if (!is_ghost(tet(cell))) stack.push_back(cell);
  }
  while (!stack.empty()) {
    const std::int32_t cell = stack.back();
    stack.pop_back();
    for (int face = 0; face < 4; ++face) {
      const std::int32_t next = tet(cell).n[face];
      if (complex_.constraint(cell, face) != kNoConstraint || !complex_.live(next) ||
          is_ghost(tet(next)) || members.contains(next)) {
        continue;
      }
      const Tetrahedron& candidate = tet(next);
      if (metric_insphere(this->point(candidate.v[0]), this->point(candidate.v[1]),
                          this->point(candidate.v[2]), this->point(candidate.v[3]), point) > 0) {
        members.insert(next);
        stack.push_back(next);
      }
    }
  }

  for (;;) {
    std::int32_t drop = -1;
    int drop_face = -1;
    // The split segment leaves the mesh with the cavity.
    std::set<std::uint64_t> kept_edges;
    if (split_segment[0] >= 0) kept_edges.insert(edge_key(split_segment[0], split_segment[1]));
    std::set<std::int32_t> boundary_vertices;
    for (std::int32_t cell : members) {
      const Tetrahedron& tetrahedron = tet(cell);
      for (int face = 0; face < 4 && drop < 0; ++face) {
        if (members.contains(tetrahedron.n[face])) continue;
        std::int32_t facet[3];
        oriented_facet(tetrahedron.v, face, facet);
        for (int corner = 0; corner < 3; ++corner) {
          if (facet[corner] < 0) continue;
          boundary_vertices.insert(facet[corner]);
          if (facet[(corner + 1) % 3] >= 0) {
            kept_edges.insert(edge_key(facet[corner], facet[(corner + 1) % 3]));
          }
        }
        if (is_ghost(tetrahedron)) continue;
        std::array<const double*, 4> cone{};
        for (int corner = 0; corner < 4; ++corner) {
          cone[static_cast<std::size_t>(corner)] =
              corner == face ? point : this->point(tetrahedron.v[corner]);
        }
        if (!cone_positive(tetrahedron.v, face, vertex) || !measurable_cone(*this, cone)) {
          drop = cell;
          drop_face = face;
        }
      }
      if (drop >= 0) break;
    }
    if (drop < 0) {
      std::vector<std::int32_t> finite;
      for (std::int32_t cell : members) {
        if (is_ghost(tet(cell))) continue;
        finite.push_back(cell);
        const bool loses_vertex =
            std::any_of(tet(cell).v, tet(cell).v + 4, [&](std::int32_t vertex) {
              return vertex >= 0 && !boundary_vertices.contains(vertex);
            });
        const std::int32_t single[1]{cell};
        if (drop < 0 &&
            (loses_vertex || removes_constrained_segment(single, kept_edges, segment_index))) {
          drop = cell;
        }
      }
      // A constrained face between two cavity cells other than a disk face
      // would be removed with them (the edit refuses that): the cell beyond
      // it from the disk leaves the cavity.
      for (std::int32_t cell : members) {
        if (drop >= 0) break;
        const Tetrahedron& tetrahedron = tet(cell);
        for (int face = 0; face < 4; ++face) {
          const std::int32_t next = tetrahedron.n[face];
          if (!members.contains(next) || complex_.constraint(cell, face) == kNoConstraint) {
            continue;
          }
          std::int32_t corners[3];
          oriented_facet(tetrahedron.v, face, corners);
          if (disk_faces.contains(sorted_face(corners))) continue;
          drop = disk_cells.contains(cell) ? next : cell;
          if (disk_cells.contains(drop)) {
            cells.clear();
            return TetCavityStatus::kRefused;
          }
          break;
        }
      }
    }
    if (drop < 0) break;
    if (disk_cells.contains(drop)) {
      // A disk cell stays: the cavity grows across its failing face instead
      // (the grown cell stays too, so the cavity only grows and this ends).
      const std::int32_t next = drop_face >= 0 ? tet(drop).n[drop_face] : -1;
      if (next < 0 || !complex_.live(next) || is_ghost(tet(next)) ||
          complex_.constraint(drop, drop_face) != kNoConstraint) {
        cells.clear();
        return TetCavityStatus::kRefused;
      }
      members.insert(next);
      disk_cells.insert(next);
      continue;
    }
    members.erase(drop);
    std::unordered_set<std::int32_t> reached(disk_cells.begin(), disk_cells.end());
    stack.assign(disk_cells.begin(), disk_cells.end());
    while (!stack.empty()) {
      const std::int32_t cell = stack.back();
      stack.pop_back();
      for (std::int32_t next : tet(cell).n) {
        if (members.contains(next) && reached.insert(next).second) stack.push_back(next);
      }
    }
    members.swap(reached);
  }
  cells.assign(members.begin(), members.end());
  std::sort(cells.begin(), cells.end());
  return TetCavityStatus::kFound;
}

std::int32_t TetMesh::declared_split_pair(std::int32_t a, std::int32_t b,
                                          std::span<const std::int32_t> cells,
                                          const TetSegmentIndex* segment_index) const {
  if (vertex_dimension(a) <= 1 && vertex_dimension(b) <= 1) {
    const std::uint64_t id_a = vertex_id(a);
    const std::uint64_t id_b = vertex_id(b);
    if (segment_index != nullptr) {
      if (segment_index->contains({std::min(id_a, id_b), std::max(id_a, id_b)})) {
        return kNoConstraint;
      }
    } else {
      for (const TetSnapshotSegment& segment : segments_) {
        if ((segment.vertices[0] == id_a && segment.vertices[1] == id_b) ||
            (segment.vertices[0] == id_b && segment.vertices[1] == id_a)) {
          return kNoConstraint;
        }
      }
    }
  }
  std::array<SortedFace, 2> faces{};
  std::array<std::int32_t, 2> sources{kNoConstraint, kNoConstraint};
  std::size_t count = 0;
  for (std::int32_t cell : cells) {
    if (!complex_.live(cell) || is_ghost(tet(cell))) return kNoConstraint;
    const Tetrahedron& parent = tet(cell);
    for (int face = 0; face < 4; ++face) {
      const std::int32_t source = complex_.constraint(cell, face);
      if (parent.v[face] == a || parent.v[face] == b || source == kNoConstraint ||
          phx::mc::vertex_slot(parent, a) < 0 || phx::mc::vertex_slot(parent, b) < 0) {
        continue;
      }
      // A constrained face through (a, b) between two removed cells has no
      // halves checked against it.
      if (std::find(cells.begin(), cells.end(), parent.n[face]) != cells.end()) {
        return kNoConstraint;
      }
      std::int32_t corners[3];
      oriented_facet(parent.v, face, corners);
      const SortedFace key = sorted_face(corners);
      if ((count > 0 && faces[0] == key) || (count > 1 && faces[1] == key)) continue;
      if (count == 2) return kNoConstraint;
      faces[count] = key;
      sources[count++] = source;
    }
  }
  return count == 2 && sources[0] == sources[1] && declared_groups_.contains(sources[0])
             ? sources[0]
             : kNoConstraint;
}

bool TetMesh::split_face_covered(const std::int32_t* parent_face, std::int32_t source,
                                 const std::array<std::int32_t, 3>& first_child,
                                 const std::array<std::int32_t, 3>& second_child,
                                 std::span<const std::int32_t> cells,
                                 const TetSegmentIndex* segment_index) const {
  if (exact_split_coverage(*this, parent_face, first_child, second_child)) return true;
  return source != kNoConstraint &&
         declared_split_pair(first_child[0], second_child[1], cells, segment_index) == source &&
         declared_split_children(source, parent_face, first_child, second_child);
}

TetEditStatus TetMesh::unconstrained_split_point_status(
    std::int32_t a, std::int32_t b, const std::array<std::uint64_t, 2>& edge,
    const TetEditVertex& inserted, std::span<const std::int32_t> cells,
    const TetSegmentIndex* segment_index) const {
  if (inserted.has_edge_parameter && inserted.edge_endpoints != edge) {
    return TetEditStatus::kInvalidGeometry;
  }
  // A witness-free point is on the open edge, or on a declared pair, whose
  // coverage split_face_covered proves.
  if (inserted.witness.stratum == SourceStratum::kNone && !inserted.has_edge_parameter) {
    const double* endpoints[3] = {point(a), point(b), nullptr};
    if (!on_source_entity(endpoints, SourceStratum::kSegment, inserted.carrier.data()) &&
        declared_split_pair(a, b, cells, segment_index) == kNoConstraint) {
      return TetEditStatus::kInvalidGeometry;
    }
  }
  int dominant = 0;
  for (int axis = 1; axis < 3; ++axis) {
    if (std::abs(point(b)[axis] - point(a)[axis]) >
        std::abs(point(b)[dominant] - point(a)[dominant]))
      dominant = axis;
  }
  const double lo = std::min(point(a)[dominant], point(b)[dominant]);
  const double hi = std::max(point(a)[dominant], point(b)[dominant]);
  if (!(lo < inserted.carrier[dominant] && inserted.carrier[dominant] < hi)) {
    return TetEditStatus::kInvalidGeometry;
  }
  return TetEditStatus::kApplied;
}

bool TetMesh::validate_regions_and_constraints(
    const TetEdit& operation, std::span<const std::int32_t> removed_slots,
    std::span<const TetSnapshotFacet> candidate_facets) const {
  const bool all_finite_removed =
      removed_slots.size() == static_cast<std::size_t>(complex_.finite_count);
  std::unordered_set<std::int32_t> removed;
  if (!all_finite_removed) removed.insert(removed_slots.begin(), removed_slots.end());
  const auto replacement_face = [&](const SortedFace& key, std::int32_t expected_region,
                                    bool check_region) {
    bool found = false;
    for (const TetEditCell& cell : operation.replacement_cells) {
      std::int32_t local[4];
      for (int corner = 0; corner < 4; ++corner) {
        local[corner] = vertex_slot(cell.vertices[corner]);
        if (local[corner] < 0) return false;
      }
      for (int slot = 0; slot < 4; ++slot) {
        std::int32_t face[3];
        oriented_facet(local, slot, face);
        if (sorted_face(face) != key) continue;
        if (check_region && cell.region != expected_region) return false;
        found = true;
      }
    }
    return found;
  };
  const auto replacement_oriented_face = [&](const std::array<std::int32_t, 3>& expected,
                                             std::int32_t expected_region) {
    bool found = false;
    for (const TetEditCell& cell : operation.replacement_cells) {
      if (cell.region != expected_region) continue;
      std::int32_t local[4];
      for (int corner = 0; corner < 4; ++corner) {
        local[corner] = vertex_slot(cell.vertices[corner]);
        if (!live_vertex(local[corner])) return false;
      }
      for (int slot = 0; slot < 4; ++slot) {
        std::int32_t actual[3];
        oriented_facet(local, slot, actual);
        if (sorted_face(actual) != sorted_face(expected.data())) continue;
        if (!(FacetKey::of(actual) == FacetKey::of(expected.data()))) {
          return false;
        }
        found = true;
      }
    }
    return found;
  };
  const auto replacement_boundary_face = [&](const Tetrahedron& parent, int face_slot,
                                             std::int32_t region, std::int32_t source) {
    std::int32_t face[3];
    oriented_facet(parent.v, face_slot, face);
    std::size_t split_index = operation.split_edges.size();
    std::int32_t edge_first = -1;
    std::int32_t edge_second = -1;
    for (std::size_t edge = 0; edge < operation.split_edges.size(); ++edge) {
      const std::int32_t first = vertex_slot(operation.split_edges[edge][0]);
      const std::int32_t second = vertex_slot(operation.split_edges[edge][1]);
      bool has_first = false;
      bool has_second = false;
      for (int corner = 0; corner < 3; ++corner) {
        has_first = has_first || face[corner] == first;
        has_second = has_second || face[corner] == second;
      }
      if (!has_first || !has_second) continue;
      if (split_index != operation.split_edges.size()) return false;
      split_index = edge;
      edge_first = first;
      edge_second = second;
    }
    if (split_index == operation.split_edges.size()) {
      return replacement_face(sorted_face(face), region, true);
    }
    if (split_index >= operation.changed_vertices.size()) return false;
    const std::int32_t inserted = vertex_slot(operation.changed_vertices[split_index].id);
    if (!live_vertex(inserted)) return false;
    std::array<std::int32_t, 3> first_child{};
    std::array<std::int32_t, 3> second_child{};
    bool directed_edge_found = false;
    for (int offset = 0; offset < 3; ++offset) {
      const std::int32_t first = face[offset];
      const std::int32_t second = face[(offset + 1) % 3];
      if (!((first == edge_first && second == edge_second) ||
            (first == edge_second && second == edge_first))) {
        continue;
      }
      const std::int32_t third = face[(offset + 2) % 3];
      first_child = {first, inserted, third};
      second_child = {inserted, second, third};
      directed_edge_found = true;
      break;
    }
    if (!directed_edge_found) return false;
    bool implicit_boundary = false;
    if (implicit_source_ && is_ghost(tet(parent.n[face_slot]))) {
      const auto parent_key = sorted_face(face);
      for (const TetSnapshotFacet& facet : facets_) {
        if (!std::binary_search(implicit_source_->groups.begin(), implicit_source_->groups.end(),
                                facet.source))
          continue;
        std::int32_t source_slots[3];
        for (int corner = 0; corner < 3; ++corner) {
          source_slots[corner] = vertex_slot(facet.vertices[static_cast<std::size_t>(corner)]);
        }
        if (sorted_face(source_slots) == parent_key) {
          implicit_boundary = true;
          break;
        }
      }
    }
    // An implicit boundary may move by carrier rounding: both replacement
    // facets are separately admitted by its interval source below.
    if (!implicit_boundary &&
        !split_face_covered(face, source, first_child, second_child, removed_slots)) {
      return false;
    }
    return replacement_oriented_face(first_child, region) &&
           replacement_oriented_face(second_child, region);
  };

  // A non-split edit may retire constrained boundary facets (a boundary vertex
  // collapse or a coplanar boundary swap): a removed cell side on the ghost
  // shell that names a removed facet needs no identical replacement side. The
  // new boundary is then exactly the replacement facets, each checked for exact
  // source coverage and orientation, and the candidate shell must mark exactly
  // the future facets (validate_and_commit).
  std::set<SortedFace> retired_boundary;
  if (operation.split_edges.empty()) {
    const auto bind_retired = [&](const TetSnapshotFacet& facet) {
      std::int32_t local[3];
      for (int corner = 0; corner < 3; ++corner) {
        local[corner] = vertex_slot(facet.vertices[corner]);
        if (local[corner] < 0) return false;
      }
      retired_boundary.insert(sorted_face(local));
      return true;
    };
    if (operation.removed_facet_ids.size() == facets_.size()) {
      // The caller has already resolved every retired ID and checked uniqueness.
      for (const TetSnapshotFacet& facet : facets_) {
        if (!bind_retired(facet)) return false;
      }
    } else {
      for (std::uint64_t id : operation.removed_facet_ids) {
        const auto found =
            std::find_if(facets_.begin(), facets_.end(),
                         [&](const TetSnapshotFacet& facet) { return facet.id == id; });
        if (found == facets_.end() || !bind_retired(*found)) return false;
      }
    }
  }
  for (std::int32_t slot : removed_slots) {
    if (!complex_.live(slot) || is_ghost(tet(slot))) return false;
    const Tetrahedron& cell = tet(slot);
    for (int face_slot = 0; face_slot < 4; ++face_slot) {
      const std::int32_t neighbor = cell.n[face_slot];
      if (!all_finite_removed && removed.contains(neighbor)) continue;
      const bool ghost_neighbor = is_ghost(tet(neighbor));
      if (all_finite_removed && !ghost_neighbor) continue;
      if (ghost_neighbor && !retired_boundary.empty()) {
        std::int32_t face[3];
        oriented_facet(cell.v, face_slot, face);
        if (retired_boundary.contains(sorted_face(face))) continue;
      }
      if (!replacement_boundary_face(cell, face_slot, complex_.region(slot),
                                     complex_.constraint(slot, face_slot))) {
        return false;
      }
    }
  }

  std::map<std::pair<std::int32_t, int>, std::int32_t> source_regions;
  // Retain source-side consistency checks even when this edit replaces no facets.
  if (!collect_source_regions(*this, facets_, source_regions)) return false;
  // Each constrained replacement side must retain its authored region label,
  // including both sides of interfaces not listed as replacement facets.
  std::map<SortedFace, const TetSnapshotFacet*> facet_by_face;
  // On a full replacement most sides are interior. A side with any corner
  // absent from the facet bank cannot be an unmarked replacement facet.
  std::vector<std::uint8_t> facet_vertices;
  if (all_finite_removed && !operation.replacement_facets.empty()) {
    facet_vertices.resize(vertex_ids_.size());
  }
  for (const TetSnapshotFacet& facet : candidate_facets) {
    std::int32_t local[3];
    for (int corner = 0; corner < 3; ++corner) {
      local[corner] = vertex_slot(facet.vertices[corner]);
      if (!live_vertex(local[corner])) return false;
      if (!facet_vertices.empty()) facet_vertices[local[corner]] = 1;
    }
    if (!facet_by_face.emplace(sorted_face(local), &facet).second) return false;
  }
  std::unordered_set<std::uint64_t> unbound_facets;
  for (const TetEditFacet& facet : operation.replacement_facets)
    unbound_facets.insert(facet.id);
  for (const TetEditCell& cell : operation.replacement_cells) {
    std::int32_t local[4];
    unsigned off_facet = 0;
    for (int corner = 0; corner < 4; ++corner) {
      local[corner] = vertex_slot(cell.vertices[corner]);
      if (!live_vertex(local[corner])) return false;
      if (!facet_vertices.empty() && facet_vertices[local[corner]] == 0) {
        off_facet |= 1U << corner;
      }
    }
    for (int face_slot = 0; face_slot < 4; ++face_slot) {
      const std::int32_t source = cell.facet_sources[face_slot];
      if (source < 0 &&
          (operation.replacement_facets.empty() || (off_facet & ~(1U << face_slot)) != 0))
        continue;
      std::int32_t face[3];
      oriented_facet(local, face_slot, face);
      const auto record = facet_by_face.find(sorted_face(face));
      if (record == facet_by_face.end()) {
        if (source >= 0) return false;
        continue;
      }
      if (source < 0) {
        // An adjacent replacement facet must be marked by every owner.
        // The later candidate-face consistency check enforces this as well.
        if (unbound_facets.contains(record->second->id)) return false;
        continue;
      }
      if (record->second->source != source) return false;
      unbound_facets.erase(record->second->id);
      std::int32_t facet_vertices[3];
      for (int corner = 0; corner < 3; ++corner) {
        facet_vertices[corner] = vertex_slot(record->second->vertices[corner]);
        if (!live_vertex(facet_vertices[corner])) return false;
      }
      const int direction = (FacetKey::of(face) == FacetKey::of(facet_vertices) ? 1 : -1) *
                            record->second->orientation;
      const auto expected = source_regions.find({source, direction});
      if (expected == source_regions.end() || expected->second != cell.region) return false;
    }
  }

  return unbound_facets.empty();
}

namespace {

struct EditKindFlags {
  bool relocation = false;
  bool refinement = false;
  bool collapse = false;
  bool retriangulation = false;
  bool split = false;
  bool volume_preserving = false;
  bool original_retessellation = false;
};

struct StagedVertexBanks {
  std::vector<double>& points;
  std::vector<std::uint64_t>& vertex_ids;
  std::vector<std::uint8_t>& vertex_live;
  std::vector<std::int8_t>& vertex_dimension;
  std::vector<double>& protection_radii;
  std::vector<std::uint8_t>& protected_vertices;
  std::vector<SourceWitness>& witnesses;
  std::vector<std::uint8_t>& vertex_has_edge_parameter;
  std::vector<std::array<std::uint64_t, 2>>& vertex_edge_endpoints;
  std::vector<double>& vertex_edge_parameters;
  TetIdIndex& vertex_index;
  std::unordered_map<std::uint64_t, std::vector<TetVertexAncestry>>& vertex_ancestry;
};

struct CommitWorkState {
  std::unordered_set<std::uint64_t> removed_cell_ids;
  std::vector<std::int32_t> removed_slots;
  std::unordered_set<std::int32_t> removed_slot_set;
  Dyadic removed_volume;
  std::unordered_set<std::uint64_t> removed_vertex_ids;
  std::vector<std::int32_t> removed_vertex_slots;
  std::unordered_set<std::uint64_t> paired_survivors;
  std::unordered_set<std::uint64_t> changed_vertex_ids;
  std::vector<std::int32_t> moved_vertex_slots;
  std::size_t new_count = 0;
  std::size_t vertex_ancestry_count = 0;
  std::unordered_set<std::uint64_t> removed_facets;
  std::vector<std::pair<std::int32_t, int>> cleared_facet_sides;
  std::vector<TetSnapshotFacet> future_facets;
  std::unordered_set<std::uint64_t> removed_segments;
  std::vector<TetSnapshotSegment> future_segments;
  std::vector<CandidateCell> candidate_cells;
  bool contiguous_replacement_ids = false;
  std::size_t ancestor_count = 0;
  std::map<SortedFace, CandidateFace> candidate_faces;
};

struct StagedCommitBanks {
  std::vector<std::uint64_t>& cell_ids;
  TetIdIndex& cell_index;
  std::uint64_t& next_cell_id;
  std::unordered_map<std::uint64_t, TetCellAncestryRecord>& cell_ancestry;
  std::vector<TetSnapshotFacet>& facets;
  std::vector<TetSnapshotSegment>& segments;
  TetIdIndex& facet_index;
  std::uint64_t& next_facet_id;
  TetIdIndex& segment_index;
  std::uint64_t& next_segment_id;
  std::uint64_t& next_vertex_id;
  const std::vector<std::uint8_t>& protected_vertices;
  std::vector<std::int8_t>& vertex_dimension;
  const std::vector<TetPeriodicOrbit>& periodic_orbits;
  const std::vector<TetPeriodicQuotientCell>& quotient_cells;
};

EditKindFlags classify_edit_kind(const TetEdit& operation, bool original_retessellation) noexcept {
  return {
      operation.kind == TetEditKind::kRelocate,
      operation.kind == TetEditKind::kRefineCell,
      operation.kind == TetEditKind::kCollapse,
      operation.kind == TetEditKind::kRetriangulate,
      operation.kind == TetEditKind::kSplit,
      operation.kind == TetEditKind::kFlip23 || operation.kind == TetEditKind::kFlip32 ||
          operation.kind == TetEditKind::kRingReconnect ||
          operation.kind == TetEditKind::kRetriangulate,
      original_retessellation,
  };
}

TetEditStatus validate_edit_preconditions(const TetEdit& operation, const EditKindFlags& flags,
                                          bool periodic_bound) noexcept {
  if (flags.relocation && operation.changed_vertices.empty()) {
    return TetEditStatus::kRejectedTopology;
  }
  if (operation.replacement_cells.empty() && !flags.relocation) {
    return TetEditStatus::kRejectedTopology;
  }
  if (flags.relocation &&
      (!operation.replacement_cells.empty() || !operation.replacement_facets.empty() ||
       !operation.replacement_segments.empty() || !operation.removed_vertex_ids.empty() ||
       !operation.removed_facet_ids.empty() || !operation.removed_segment_ids.empty())) {
    return TetEditStatus::kRejectedTopology;
  }
  if (flags.collapse && (operation.removed_vertex_ids.empty() ||
                         operation.collapse_pairs.size() != operation.removed_vertex_ids.size())) {
    return TetEditStatus::kRejectedTopology;
  }
  if (!flags.collapse && !flags.retriangulation &&
      (!operation.removed_vertex_ids.empty() || !operation.collapse_pairs.empty())) {
    return TetEditStatus::kRejectedTopology;
  }
  if (flags.retriangulation &&
      (operation.changed_vertices.empty() || periodic_bound || !operation.collapse_pairs.empty())) {
    return TetEditStatus::kRejectedTopology;
  }
  if (flags.split && operation.changed_vertices.empty()) return TetEditStatus::kRejectedTopology;
  if (!flags.split && !operation.split_edges.empty()) return TetEditStatus::kRejectedTopology;
  return TetEditStatus::kApplied;
}

TetEditStatus collect_removed_cells_and_volume(const TetMesh& mesh, const TetEdit& operation,
                                               const EditKindFlags& flags, CommitWorkState& state) {
  const TetrahedralComplex& complex = mesh.complex();
  state.removed_slots.reserve(operation.removed_cell_ids.size());
  std::vector<std::uint8_t> removed_slot_marks;
  if (flags.original_retessellation) removed_slot_marks.resize(complex.tets.size());
  for (std::uint64_t id : operation.removed_cell_ids) {
    const std::int32_t slot = mesh.cell_slot(id);
    if (slot < 0 || is_ghost(mesh.tet(slot))) return TetEditStatus::kRejectedTopology;
    if (flags.original_retessellation) {
      if (removed_slot_marks[static_cast<std::size_t>(slot)] != 0) {
        return TetEditStatus::kRejectedTopology;
      }
      removed_slot_marks[static_cast<std::size_t>(slot)] = 1;
    } else if (!state.removed_cell_ids.insert(id).second) {
      return TetEditStatus::kRejectedTopology;
    }
    state.removed_slots.push_back(slot);
  }
  if (state.removed_slots.empty() && !flags.relocation) return TetEditStatus::kRejectedTopology;
  if (!flags.original_retessellation) {
    state.removed_slot_set.insert(state.removed_slots.begin(), state.removed_slots.end());
  }
  if (flags.original_retessellation) {
    // All finite cells are retired. In the live complex every interior face
    // pairs with its reverse, so only sides against ghosts survive in the
    // boundary chain. The inward side order gives minus six times volume.
    for (std::int32_t slot : state.removed_slots) {
      const Tetrahedron& cell = mesh.tet(slot);
      for (int side = 0; side < 4; ++side) {
        if (!is_ghost(mesh.tet(cell.n[side]))) continue;
        std::int32_t face[3];
        oriented_facet(cell.v, side, face);
        state.removed_volume = state.removed_volume + boundary_determinant(mesh, face);
      }
    }
  } else if (flags.volume_preserving) {
    for (std::int32_t slot : state.removed_slots) {
      state.removed_volume =
          state.removed_volume + exact_oriented_determinant(mesh, mesh.tet(slot).v);
    }
  }
  return TetEditStatus::kApplied;
}

TetEditStatus validate_removed_vertices_and_collapses(const TetMesh& mesh, const TetEdit& operation,
                                                      const EditKindFlags& flags,
                                                      CommitWorkState& state) {
  const TetrahedralComplex& complex = mesh.complex();
  for (std::uint64_t id : operation.removed_vertex_ids) {
    const std::int32_t slot = mesh.vertex_slot(id);
    if (!mesh.live_vertex(slot)) return TetEditStatus::kRejectedTopology;
    if (mesh.protected_vertex(slot) || mesh.protection_radius(slot) > 0.0) {
      return TetEditStatus::kRejectedProtected;
    }
    if (!state.removed_vertex_ids.insert(id).second) return TetEditStatus::kRejectedTopology;
    state.removed_vertex_slots.push_back(slot);
    // A full set of unique finite parents already contains every such star.
    if (state.removed_slots.size() == static_cast<std::size_t>(complex.finite_count)) continue;
    for (std::size_t t = 0; t < complex.tets.size(); ++t) {
      const std::int32_t cell = static_cast<std::int32_t>(t);
      if (!complex.live(cell) || is_ghost(mesh.tet(cell)) ||
          vertex_slot(mesh.tet(cell), slot) < 0) {
        continue;
      }
      if (!state.removed_slot_set.contains(cell)) return TetEditStatus::kRejectedTopology;
    }
  }
  if (flags.retriangulation && !flags.original_retessellation) {
    for (const TetEditVertex& vertex : operation.changed_vertices) {
      for (const TetVertexAncestry& ancestor : vertex.ancestry) {
        if (state.removed_vertex_ids.contains(ancestor.source_vertex_id)) {
          return TetEditStatus::kRejectedTopology;
        }
      }
    }
  }
  // A collapse may relocate its survivors (e.g. to the collapsed edge's
  // midpoint): each moved survivor is a changed vertex whose whole star is
  // replaced, so every affected cell is rechecked at the new position below,
  // as is every retained or replacement facet and segment through it.
  if (flags.collapse) {
    std::unordered_set<std::uint64_t> paired_removed;
    LinkConditionScratch link_scratch;
    for (const TetCollapsePair& pair : operation.collapse_pairs) {
      if (!state.removed_vertex_ids.contains(pair.removed_vertex_id) ||
          state.removed_vertex_ids.contains(pair.survivor_vertex_id) ||
          !paired_removed.insert(pair.removed_vertex_id).second ||
          !state.paired_survivors.insert(pair.survivor_vertex_id).second) {
        return TetEditStatus::kRejectedTopology;
      }
      const std::int32_t remove = mesh.vertex_slot(pair.removed_vertex_id);
      const std::int32_t keep = mesh.vertex_slot(pair.survivor_vertex_id);
      if (!mesh.live_vertex(keep) || remove == keep) return TetEditStatus::kRejectedTopology;
      if (mesh.protected_vertex(keep) || mesh.protection_radius(keep) > 0.0) {
        return TetEditStatus::kRejectedProtected;
      }
      if (!full_link_condition(mesh, remove, keep, link_scratch)) {
        return TetEditStatus::kRejectedTopology;
      }
    }
  }
  return TetEditStatus::kApplied;
}

template <class CarrierValid>
TetEditStatus validate_changed_vertices(const TetMesh& mesh, const TetEdit& operation,
                                        const EditKindFlags& flags, StagedVertexBanks& banks,
                                        CarrierValid&& carrier_valid, CommitWorkState& state) {
  std::vector<std::array<double, 3>> retained_points;
  if (flags.original_retessellation) {
    state.changed_vertex_ids.reserve(operation.changed_vertices.size());
    retained_points.reserve(banks.vertex_ids.size() - state.removed_vertex_slots.size());
    for (std::size_t row = 0; row < banks.vertex_ids.size(); ++row) {
      if (!banks.vertex_live[row] || state.removed_vertex_ids.contains(banks.vertex_ids[row])) {
        continue;
      }
      const auto* p = banks.points.data() + 3 * row;
      retained_points.push_back({p[0], p[1], p[2]});
    }
    std::sort(retained_points.begin(), retained_points.end());
  }
  for (const TetEditVertex& vertex : operation.changed_vertices) {
    if (vertex.id == std::numeric_limits<std::uint64_t>::max()) {
      return TetEditStatus::kIndexOverflow;
    }
    if (!state.changed_vertex_ids.insert(vertex.id).second ||
        (banks.vertex_index.used(vertex.id) && mesh.vertex_slot(vertex.id) < 0)) {
      return TetEditStatus::kRejectedTopology;
    }
    const std::int32_t current_slot = mesh.vertex_slot(vertex.id);
    // On a periodic lift a moved survivor is admitted like any changed vertex:
    // validate_periodic_closure requires every surviving member of its orbit to
    // stay the exact deck image of the orbit representative at the new carriers.
    const bool moved_survivor =
        flags.collapse && current_slot >= 0 && state.paired_survivors.contains(vertex.id);
    if (current_slot >= 0) {
      if (!vertex.ancestry.empty()) return TetEditStatus::kRejectedTopology;
      if (!flags.relocation && !flags.split && !moved_survivor) {
        return TetEditStatus::kRejectedTopology;
      }
      if (mesh.protected_vertex(current_slot) || mesh.protection_radius(current_slot) > 0.0) {
        return TetEditStatus::kRejectedProtected;
      }
      // A boundary vertex without a source witness is its own exact source
      // point; every affected facet and segment is revalidated exactly below.
      if (vertex.protected_vertex != mesh.protected_vertex(current_slot) ||
          vertex.protection_radius != mesh.protection_radius(current_slot)) {
        return TetEditStatus::kRejectedProtected;
      }
      if (vertex.witness.stratum != mesh.witness(current_slot).stratum) {
        return TetEditStatus::kRejectedProtected;
      }
      state.moved_vertex_slots.push_back(current_slot);
    } else {
      if (flags.relocation || banks.vertex_index.used(vertex.id)) {
        return TetEditStatus::kRejectedTopology;
      }
      banks.vertex_index.mark_used(vertex.id);
      if (banks.vertex_ids.size() + state.new_count >=
          static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        return TetEditStatus::kIndexOverflow;
      }
      ++state.new_count;
    }
    const auto check_carrier = [&] {
      if (current_slot >= 0 && (flags.relocation || moved_survivor) &&
          !vertex.edge_witness_supplied && !vertex.has_edge_parameter &&
          banks.vertex_has_edge_parameter[static_cast<std::size_t>(current_slot)] != 0) {
        TetEditVertex checked_vertex = vertex;
        checked_vertex.has_edge_parameter = true;
        checked_vertex.edge_endpoints =
            banks.vertex_edge_endpoints[static_cast<std::size_t>(current_slot)];
        checked_vertex.edge_parameter =
            banks.vertex_edge_parameters[static_cast<std::size_t>(current_slot)];
        return carrier_valid(checked_vertex);
      }
      return carrier_valid(vertex);
    };
    if (!std::isfinite(vertex.protection_radius) || vertex.protection_radius < 0.0 ||
        !check_carrier()) {
      return TetEditStatus::kInvalidGeometry;
    }
    if (vertex.protection_radius > 0.0 && !vertex.protected_vertex) {
      return TetEditStatus::kRejectedProtected;
    }
    if (flags.original_retessellation && current_slot < 0) {
      state.vertex_ancestry_count += !vertex.ancestry.empty();
      if (std::binary_search(retained_points.begin(), retained_points.end(), vertex.carrier)) {
        return TetEditStatus::kInvalidGeometry;
      }
      continue;
    }
    for (std::size_t other = 0; other < banks.vertex_ids.size(); ++other) {
      if (!banks.vertex_live[other] || banks.vertex_ids[other] == vertex.id ||
          state.removed_vertex_ids.contains(banks.vertex_ids[other])) {
        continue;
      }
      if (same_point(banks.points.data() + 3 * other, vertex.carrier.data())) {
        return TetEditStatus::kInvalidGeometry;
      }
    }
  }
  if (flags.split && (operation.split_edges.size() != state.new_count ||
                      operation.changed_vertices.size() != state.new_count)) {
    return TetEditStatus::kRejectedTopology;
  }
  if ((flags.refinement || flags.retriangulation) &&
      (operation.changed_vertices.size() != state.new_count || !operation.split_edges.empty())) {
    return TetEditStatus::kRejectedTopology;
  }
  if (!flags.split && !flags.refinement && !flags.retriangulation && state.new_count != 0) {
    return TetEditStatus::kRejectedTopology;
  }
  return TetEditStatus::kApplied;
}

template <class UnconstrainedSplitStatus>
TetEditStatus validate_split_edges(const TetMesh& mesh, const TetEdit& operation,
                                   std::span<const TetSnapshotSegment> segments,
                                   std::span<const std::int32_t> source_segment_groups,
                                   const CommitWorkState& state,
                                   UnconstrainedSplitStatus&& unconstrained_status) {
  const TetrahedralComplex& complex = mesh.complex();
  for (std::size_t index = 0; index < operation.split_edges.size(); ++index) {
    const std::int32_t a = mesh.vertex_slot(operation.split_edges[index][0]);
    const std::int32_t b = mesh.vertex_slot(operation.split_edges[index][1]);
    if (!mesh.live_vertex(a) || !mesh.live_vertex(b) || a == b) {
      return TetEditStatus::kRejectedTopology;
    }
    // The edge is usually one of the removed cells'; else any live cell's.
    const auto holds_edge = [&](std::int32_t cell) {
      const Tetrahedron& tet = mesh.tet(cell);
      return vertex_slot(tet, a) >= 0 && vertex_slot(tet, b) >= 0;
    };
    bool edge_exists =
        std::any_of(state.removed_slots.begin(), state.removed_slots.end(), holds_edge);
    bool constrained_segment = false;
    std::int32_t segment_source = kNoConstraint;
    for (std::size_t t = 0; t < complex.tets.size() && !edge_exists; ++t) {
      const std::int32_t cell = static_cast<std::int32_t>(t);
      if (!complex.live(cell) || is_ghost(mesh.tet(cell))) continue;
      edge_exists = holds_edge(cell);
    }
    for (const TetSnapshotSegment& segment : segments) {
      const std::int32_t segment_a = mesh.vertex_slot(segment.vertices[0]);
      const std::int32_t segment_b = mesh.vertex_slot(segment.vertices[1]);
      if (segment_a < 0 || segment_b < 0) return TetEditStatus::kRejectedTopology;
      if (sorted_edge(segment_a, segment_b) == sorted_edge(a, b)) {
        constrained_segment = true;
        segment_source = segment.source;
        break;
      }
    }
    if (!edge_exists) return TetEditStatus::kRejectedTopology;
    const TetEditVertex& inserted = operation.changed_vertices[index];
    if (!constrained_segment) {
      const TetEditStatus status =
          unconstrained_status(a, b, operation.split_edges[index], inserted, state.removed_slots);
      if (status != TetEditStatus::kApplied) return status;
      continue;
    }
    if (inserted.has_edge_parameter && inserted.edge_endpoints != operation.split_edges[index]) {
      return TetEditStatus::kInvalidGeometry;
    }
    const SourceWitness& witness = inserted.witness;
    if (mesh.policy() == BoundaryPolicy::kFixed) return TetEditStatus::kRejectedProtected;
    if (witness.stratum != SourceStratum::kSegment || witness.entity < 0 ||
        static_cast<std::size_t>(witness.entity) >= source_segment_groups.size() ||
        source_segment_groups[static_cast<std::size_t>(witness.entity)] != segment_source) {
      return TetEditStatus::kInvalidGeometry;
    }
    const SourceWitness& wa = mesh.witness(a);
    const SourceWitness& wb = mesh.witness(b);
    if (wa.stratum == SourceStratum::kSegment && wb.stratum == SourceStratum::kSegment &&
        wa.entity == witness.entity && wb.entity == witness.entity) {
      const double low = std::min(wa.parameters[0], wb.parameters[0]);
      const double high = std::max(wa.parameters[0], wb.parameters[0]);
      if (!(low < witness.parameters[0] && witness.parameters[0] < high)) {
        return TetEditStatus::kInvalidGeometry;
      }
    }
    int dominant = 0;
    for (int axis = 1; axis < 3; ++axis) {
      if (std::abs(mesh.point(b)[axis] - mesh.point(a)[axis]) >
          std::abs(mesh.point(b)[dominant] - mesh.point(a)[dominant])) {
        dominant = axis;
      }
    }
    const double lo = std::min(mesh.point(a)[dominant], mesh.point(b)[dominant]);
    const double hi = std::max(mesh.point(a)[dominant], mesh.point(b)[dominant]);
    if (!(lo < inserted.carrier[dominant] && inserted.carrier[dominant] < hi)) {
      return TetEditStatus::kInvalidGeometry;
    }
  }
  return TetEditStatus::kApplied;
}

TetEditStatus stage_changed_and_moved_vertices(const TetMesh& mesh, const TetEdit& operation,
                                               const EditKindFlags& flags, StagedVertexBanks& banks,
                                               const CommitWorkState& state) {
  if (!flags.relocation) {
    if (flags.original_retessellation) {
      const std::size_t slots = banks.vertex_ids.size() + state.new_count;
      if (slots <= banks.points.max_size() / 3) banks.points.reserve(3 * slots);
      banks.vertex_ids.reserve(slots);
      banks.vertex_live.reserve(slots);
      banks.vertex_dimension.reserve(slots);
      banks.protection_radii.reserve(slots);
      banks.protected_vertices.reserve(slots);
      banks.witnesses.reserve(slots);
      banks.vertex_has_edge_parameter.reserve(slots);
      banks.vertex_edge_endpoints.reserve(slots);
      banks.vertex_edge_parameters.reserve(slots);
      if (state.vertex_ancestry_count != 0) {
        banks.vertex_ancestry.reserve(state.vertex_ancestry_count);
      }
    }
    for (const TetEditVertex& vertex : operation.changed_vertices) {
      if (flags.collapse && state.paired_survivors.contains(vertex.id)) continue;
      if (mesh.vertex_slot(vertex.id) >= 0) return TetEditStatus::kRejectedTopology;
      const std::int32_t slot = static_cast<std::int32_t>(banks.vertex_ids.size());
      banks.points.insert(banks.points.end(), vertex.carrier.begin(), vertex.carrier.end());
      banks.vertex_ids.push_back(vertex.id);
      banks.vertex_live.push_back(1);
      banks.vertex_dimension.push_back(3);
      banks.protection_radii.push_back(vertex.protection_radius);
      banks.protected_vertices.push_back(vertex.protected_vertex || vertex.protection_radius > 0.0);
      banks.witnesses.push_back(vertex.witness);
      banks.vertex_has_edge_parameter.push_back(vertex.has_edge_parameter ? 1U : 0U);
      banks.vertex_edge_endpoints.push_back(vertex.edge_endpoints);
      banks.vertex_edge_parameters.push_back(vertex.edge_parameter);
      banks.vertex_index.bind(vertex.id, slot);
      if (!vertex.ancestry.empty()) banks.vertex_ancestry.emplace(vertex.id, vertex.ancestry);
    }
  }
  const TetrahedralComplex& complex = mesh.complex();
  if (flags.relocation || flags.collapse) {
    if (flags.relocation && (operation.changed_vertices.empty() || state.removed_slots.empty())) {
      return TetEditStatus::kRejectedTopology;
    }
    for (std::int32_t moved : state.moved_vertex_slots) {
      for (std::size_t t = 0; t < complex.tets.size(); ++t) {
        const std::int32_t cell = static_cast<std::int32_t>(t);
        if (!complex.live(cell) || is_ghost(mesh.tet(cell)) ||
            vertex_slot(mesh.tet(cell), moved) < 0) {
          continue;
        }
        if (!state.removed_slot_set.contains(cell)) return TetEditStatus::kRejectedTopology;
      }
    }
  }
  // Moved collapse survivors take their new carriers in the staged mesh before
  // any geometric check: replacement cells, replacement facets and segments,
  // and the retained boundary entities through them are all validated there.
  if (flags.collapse) {
    for (const TetEditVertex& vertex : operation.changed_vertices) {
      const std::int32_t slot = mesh.vertex_slot(vertex.id);
      const std::size_t index = static_cast<std::size_t>(slot);
      std::copy(vertex.carrier.begin(), vertex.carrier.end(), banks.points.begin() + 3 * index);
      banks.witnesses[index] = vertex.witness;
      banks.vertex_ancestry.erase(vertex.id);
      if (vertex.has_edge_parameter) {
        banks.vertex_has_edge_parameter[index] = 1;
        banks.vertex_edge_endpoints[index] = vertex.edge_endpoints;
        banks.vertex_edge_parameters[index] = vertex.edge_parameter;
      } else if (vertex.edge_witness_supplied) {
        banks.vertex_has_edge_parameter[index] = 0;
        banks.vertex_edge_endpoints[index] = {};
        banks.vertex_edge_parameters[index] = 0.0;
      }
    }
  }
  return TetEditStatus::kApplied;
}

TetEditStatus resolve_removed_facets(const TetMesh& mesh, const TetEdit& operation,
                                     const EditKindFlags& flags,
                                     std::span<const TetSnapshotFacet> facets,
                                     CommitWorkState& state) {
  const TetrahedralComplex& complex = mesh.complex();
  // A whole-source retessellation retires every finite owner. Bind its
  // constrained sides once, not by traversing the volume for each wall.
  std::multimap<SortedFace, std::pair<std::int32_t, int>> retired_sides;
  std::vector<std::size_t> retired_facets_by_id;
  if (flags.original_retessellation) {
    retired_facets_by_id.reserve(facets.size());
    for (std::size_t idx = 0; idx < facets.size(); ++idx)
      retired_facets_by_id.push_back(idx);
    std::sort(retired_facets_by_id.begin(), retired_facets_by_id.end(),
              [&](std::size_t a, std::size_t b) {
                return facets[a].id != facets[b].id ? facets[a].id < facets[b].id : a < b;
              });
    for (std::int32_t cell : state.removed_slots) {
      const Tetrahedron& owner = mesh.tet(cell);
      if (owner.constrained == 0) continue;
      for (int side = 0; side < 4; ++side) {
        if (complex.constraint(cell, side) == kNoConstraint) continue;
        std::int32_t oriented[3];
        oriented_facet(owner.v, side, oriented);
        retired_sides.emplace(sorted_face(oriented), std::pair{cell, side});
      }
    }
  }
  for (std::uint64_t id : operation.removed_facet_ids) {
    if (!state.removed_facets.insert(id).second) return TetEditStatus::kRejectedTopology;
    const TetSnapshotFacet* found = nullptr;
    if (flags.original_retessellation) {
      const auto it = std::lower_bound(
          retired_facets_by_id.begin(), retired_facets_by_id.end(), id,
          [&](std::size_t index, std::uint64_t key) { return facets[index].id < key; });
      if (it != retired_facets_by_id.end() && facets[*it].id == id) found = &facets[*it];
    } else {
      const auto it = std::find_if(facets.begin(), facets.end(),
                                   [&](const TetSnapshotFacet& facet) { return facet.id == id; });
      if (it != facets.end()) found = &*it;
    }
    if (found == nullptr) return TetEditStatus::kRejectedTopology;
    if (found->protected_facet || mesh.policy() == BoundaryPolicy::kFixed) {
      return TetEditStatus::kRejectedProtected;
    }
    std::int32_t face[3];
    for (int k = 0; k < 3; ++k) {
      face[k] = mesh.vertex_slot(found->vertices[static_cast<std::size_t>(k)]);
      if (face[k] < 0) return TetEditStatus::kRejectedTopology;
    }
    // The facet's finite owners must all be removed cells: found among them,
    // with no kept finite cell across (a face has at most two cells).
    const SortedFace key = sorted_face(face);
    if (flags.original_retessellation) {
      const auto [first, last] = retired_sides.equal_range(key);
      if (first == last) return TetEditStatus::kRejectedTopology;
      for (auto side = first; side != last; ++side)
        state.cleared_facet_sides.push_back(side->second);
      retired_sides.erase(first, last);
      continue;
    }
    std::size_t owner_count = 0;
    for (std::int32_t cell : state.removed_slots) {
      const Tetrahedron& owner = mesh.tet(cell);
      for (int slot = 0; slot < 4; ++slot) {
        std::int32_t oriented[3];
        oriented_facet(owner.v, slot, oriented);
        if (sorted_face(oriented) != key) continue;
        const std::int32_t across = owner.n[slot];
        if (!is_ghost(mesh.tet(across)) && !state.removed_slot_set.contains(across)) {
          return TetEditStatus::kRejectedTopology;
        }
        ++owner_count;
        state.cleared_facet_sides.emplace_back(cell, slot);
      }
    }
    if (owner_count == 0) return TetEditStatus::kRejectedTopology;
  }
  return TetEditStatus::kApplied;
}

template <class HasDeclaredGroup, class ValidateFace, class FaceRefusal>
TetEditStatus validate_and_build_future_facets(
    const TetMesh& mesh, const TetEdit& operation, const EditKindFlags& flags,
    std::span<const TetSnapshotFacet> facets, const TetIdIndex& facet_index,
    std::span<const double> source_points, std::span<const std::int32_t> source_faces,
    std::span<const std::int32_t> source_face_groups, HasDeclaredGroup&& has_declared_group,
    ValidateFace&& validate_face, FaceRefusal&& face_refusal, CommitWorkState& state) {
  std::map<std::int32_t, RectangularSourceChart> source_charts;
  if (flags.original_retessellation && !mesh.implicit_source() &&
      !operation.replacement_facets.empty()) {
    std::map<std::int32_t, std::vector<SortedFace>> source_triangles;
    for (std::size_t row = 0; row < source_face_groups.size(); ++row) {
      const auto source = source_face_groups[row];
      if (has_declared_group(source)) continue;
      const auto* corners = source_faces.data() + 3 * row;
      source_triangles[source].push_back({corners[0], corners[1], corners[2]});
    }
    std::vector<ChartEdge> edges;
    for (const auto& [source, triangles] : source_triangles) {
      if (const auto chart = rectangular_source_chart(source_points, triangles, edges)) {
        source_charts.emplace(source, *chart);
      }
    }
  }
  const auto chart_covers = [&](const TetEditFacet& facet) {
    if (facet.source < 0 || source_charts.empty()) return false;
    const auto chart = source_charts.find(facet.source);
    if (chart == source_charts.end()) return false;
    const double* carriers[3];
    for (int corner = 0; corner < 3; ++corner) {
      const auto slot = mesh.vertex_slot(facet.vertices[static_cast<std::size_t>(corner)]);
      if (!mesh.live_vertex(slot)) return false;
      carriers[corner] = mesh.point(slot);
      const auto& witness = mesh.witness(slot);
      if (witness.stratum != SourceStratum::kNone || witness.entity != -1 ||
          witness.deviation != 0.0) {
        return false;
      }
      // The canonical source record has no edge parameter or ancestry here.
      if (!geometry::point_in_domain(carriers[corner])) return false;
    }
    return chart->second.covers(carriers, facet.orientation);
  };
  if (flags.relocation) return TetEditStatus::kApplied;
  state.future_facets.reserve(facets.size() + operation.replacement_facets.size());
  for (const TetSnapshotFacet& facet : facets) {
    if (!state.removed_facets.contains(facet.id)) state.future_facets.push_back(facet);
  }
  for (const TetEditFacet& facet : operation.replacement_facets) {
    if (facet.id == std::numeric_limits<std::uint64_t>::max() || facet_index.used(facet.id) ||
        facet.protected_facet || mesh.policy() == BoundaryPolicy::kFixed) {
      return facet.protected_facet || mesh.policy() == BoundaryPolicy::kFixed
                 ? TetEditStatus::kRejectedProtected
                 : TetEditStatus::kRejectedTopology;
    }
    // Exact PWL refusals are invalid; interval-source undecidability remains
    // an uncertain predicate and is retained in the source refusal counters.
    if (!chart_covers(facet) && !validate_face(facet)) return face_refusal();
    TetSnapshotFacet record;
    record.id = facet.id;
    record.vertices = facet.vertices;
    record.source = facet.source;
    record.orientation = facet.orientation;
    record.protected_facet = false;
    state.future_facets.push_back(record);
  }
  std::sort(state.future_facets.begin(), state.future_facets.end(),
            [](const TetSnapshotFacet& a, const TetSnapshotFacet& b) { return a.id < b.id; });
  for (std::size_t i = 1; i < state.future_facets.size(); ++i) {
    if (state.future_facets[i - 1].id == state.future_facets[i].id) {
      return TetEditStatus::kRejectedTopology;
    }
  }
  return TetEditStatus::kApplied;
}

template <class ValidateFace, class FaceRefusal, class ValidateSegment>
TetEditStatus validate_segments_and_moved_boundary(
    const TetMesh& mesh, const TetEdit& operation, const EditKindFlags& flags,
    std::span<const TetSnapshotSegment> segments, const TetIdIndex& segment_index,
    ValidateFace&& validate_face, FaceRefusal&& face_refusal, ValidateSegment&& validate_segment,
    CommitWorkState& state) {
  const bool fixed = mesh.policy() == BoundaryPolicy::kFixed;
  for (std::uint64_t id : operation.removed_segment_ids) {
    if (!state.removed_segments.insert(id).second) return TetEditStatus::kRejectedTopology;
    const auto found =
        std::find_if(segments.begin(), segments.end(),
                     [&](const TetSnapshotSegment& segment) { return segment.id == id; });
    if (found == segments.end()) return TetEditStatus::kRejectedTopology;
    if (found->protected_segment || fixed) return TetEditStatus::kRejectedProtected;
  }
  if (!flags.relocation) {
    state.future_segments.reserve(segments.size() + operation.replacement_segments.size());
    for (const TetSnapshotSegment& segment : segments) {
      if (!state.removed_segments.contains(segment.id)) state.future_segments.push_back(segment);
    }
    for (const TetEditSegment& segment : operation.replacement_segments) {
      if (segment.id == std::numeric_limits<std::uint64_t>::max() ||
          segment_index.used(segment.id) || segment.protected_segment || fixed) {
        return segment.protected_segment || fixed ? TetEditStatus::kRejectedProtected
                                                  : TetEditStatus::kRejectedTopology;
      }
      if (!validate_segment(segment)) return TetEditStatus::kInvalidGeometry;
      TetSnapshotSegment record;
      record.id = segment.id;
      record.vertices = segment.vertices;
      record.source = segment.source;
      record.protected_segment = false;
      state.future_segments.push_back(record);
    }
    std::sort(state.future_segments.begin(), state.future_segments.end(),
              [](const TetSnapshotSegment& a, const TetSnapshotSegment& b) { return a.id < b.id; });
    for (std::size_t i = 1; i < state.future_segments.size(); ++i) {
      if (state.future_segments[i - 1].id == state.future_segments[i].id) {
        return TetEditStatus::kRejectedTopology;
      }
    }
  }
  if (flags.collapse && !state.changed_vertex_ids.empty()) {
    // Retained facets and segments through a moved survivor keep their source
    // only if the new carrier still lies on it (exact predicates; a declared
    // plane admits by its rounding box).
    const auto moved = [&](std::uint64_t id) { return state.changed_vertex_ids.contains(id); };
    for (const TetSnapshotFacet& facet : state.future_facets) {
      if (std::none_of(facet.vertices.begin(), facet.vertices.end(), moved)) continue;
      TetEditFacet check;
      check.id = facet.id;
      check.vertices = facet.vertices;
      check.source = facet.source;
      check.orientation = facet.orientation;
      if (!validate_face(check)) return face_refusal();
    }
    for (const TetSnapshotSegment& segment : state.future_segments) {
      if (std::none_of(segment.vertices.begin(), segment.vertices.end(), moved)) continue;
      TetEditSegment check;
      check.id = segment.id;
      check.vertices = segment.vertices;
      check.source = segment.source;
      if (!validate_segment(check)) return TetEditStatus::kInvalidGeometry;
    }
  }
  return TetEditStatus::kApplied;
}

template <class IsSeamFacet, class ValidateFace, class FaceRefusal, class ValidateSegment,
          class CheckImplicit, class UpdatePeriodic>
TetEditStatus commit_relocation_edit(
    const TetMesh& mesh, const TetEdit& operation, StagedVertexBanks& banks,
    std::span<const TetSnapshotFacet> facets, std::span<const TetSnapshotSegment> segments,
    const CommitWorkState& state, IsSeamFacet&& is_seam_facet, ValidateFace&& validate_face,
    FaceRefusal&& face_refusal, ValidateSegment&& validate_segment, CheckImplicit&& check_implicit,
    UpdatePeriodic&& update_periodic, TetEditResult& result) {
  for (const TetEditVertex& vertex : operation.changed_vertices) {
    const std::int32_t slot = mesh.vertex_slot(vertex.id);
    const std::size_t index = static_cast<std::size_t>(slot);
    std::copy(vertex.carrier.begin(), vertex.carrier.end(), banks.points.begin() + 3 * index);
    banks.witnesses[index] = vertex.witness;
    // The relocation supplies no exact replacement stencil; do not retain stale weights.
    banks.vertex_ancestry.erase(vertex.id);
    if (vertex.has_edge_parameter) {
      banks.vertex_has_edge_parameter[index] = 1;
      banks.vertex_edge_endpoints[index] = vertex.edge_endpoints;
      banks.vertex_edge_parameters[index] = vertex.edge_parameter;
    } else if (vertex.edge_witness_supplied) {
      banks.vertex_has_edge_parameter[index] = 0;
      banks.vertex_edge_endpoints[index] = {};
      banks.vertex_edge_parameters[index] = 0.0;
    }
  }
  // A relocation cannot alter a source entity whose vertex IDs are untouched.
  // The source banks and bindings are immutable for this operation; the
  // unchanged entities retain their admitted exact-source evidence.
  for (const TetSnapshotFacet& facet : facets) {
    const bool affected =
        std::any_of(facet.vertices.begin(), facet.vertices.end(),
                    [&](std::uint64_t id) { return state.changed_vertex_ids.contains(id); });
    if (!affected) continue;
    TetEditFacet check;
    check.id = facet.id;
    check.vertices = facet.vertices;
    check.source = facet.source;
    check.orientation = facet.orientation;
    if (!is_seam_facet(facet) && !validate_face(check)) return face_refusal();
  }
  for (const TetSnapshotSegment& segment : segments) {
    const bool affected =
        std::any_of(segment.vertices.begin(), segment.vertices.end(),
                    [&](std::uint64_t id) { return state.changed_vertex_ids.contains(id); });
    if (!affected) continue;
    TetEditSegment check;
    check.id = segment.id;
    check.vertices = segment.vertices;
    check.source = segment.source;
    if (!validate_segment(check)) return TetEditStatus::kInvalidGeometry;
  }
  if (!check_implicit()) return TetEditStatus::kInvalidGeometry;
  for (std::int32_t slot : state.removed_slots) {
    if (!mesh.positive(mesh.tet(slot).v)) return TetEditStatus::kInvalidGeometry;
  }
  if (!operation.removed_periodic_orbit_ids.empty() ||
      !operation.replacement_periodic_orbits.empty() ||
      !operation.removed_quotient_cell_ids.empty() ||
      !operation.replacement_quotient_cells.empty()) {
    return TetEditStatus::kRejectedTopology;
  }
  const TetEditStatus periodic_status = update_periodic();
  if (periodic_status != TetEditStatus::kApplied) return periodic_status;
  result.accepted_vertex_ids.reserve(operation.changed_vertices.size());
  for (const TetEditVertex& vertex : operation.changed_vertices) {
    result.accepted_vertex_ids.push_back(vertex.id);
  }
  return TetEditStatus::kApplied;
}

TetEditStatus validate_replacement_cells_and_volume(const TetMesh& mesh, const TetEdit& operation,
                                                    const EditKindFlags& flags,
                                                    const TetIdIndex& cell_index,
                                                    CommitWorkState& state) {
  const TetrahedralComplex& complex = mesh.complex();
  if (!flags.original_retessellation) {
    for (std::int32_t slot : state.removed_slots) {
      if (!complex.live(slot) || is_ghost(mesh.tet(slot))) return TetEditStatus::kRejectedTopology;
    }
    for (std::size_t t = 0; t < complex.tets.size(); ++t) {
      const std::int32_t cell = static_cast<std::int32_t>(t);
      if (!complex.live(cell) || is_ghost(mesh.tet(cell))) continue;
      for (int corner = 0; corner < 4; ++corner) {
        if (state.removed_vertex_ids.contains(mesh.vertex_id(mesh.tet(cell).v[corner])) &&
            !state.removed_slot_set.contains(cell)) {
          return TetEditStatus::kRejectedTopology;
        }
      }
    }
  }

  state.candidate_cells.reserve(static_cast<std::size_t>(complex.finite_count) -
                                state.removed_slots.size() + operation.replacement_cells.size());
  if (!flags.original_retessellation) {
    for (std::size_t t = 0; t < complex.tets.size(); ++t) {
      const std::int32_t slot = static_cast<std::int32_t>(t);
      if (!complex.live(slot) || is_ghost(mesh.tet(slot)) ||
          state.removed_slot_set.contains(slot)) {
        continue;
      }
      CandidateCell cell;
      std::copy_n(mesh.tet(slot).v, 4, cell.vertices.begin());
      for (int facet = 0; facet < 4; ++facet) {
        cell.constraints[static_cast<std::size_t>(facet)] = complex.constraint(slot, facet);
      }
      cell.region = complex.region(slot);
      state.candidate_cells.push_back(cell);
    }
  }
  const std::size_t first_replacement = state.candidate_cells.size();
  const bool sorted_replacement_ids =
      flags.original_retessellation &&
      std::ranges::is_sorted(operation.replacement_cells, {}, &TetEditCell::id);
  state.contiguous_replacement_ids = sorted_replacement_ids;
  state.ancestor_count = 0;
  std::unordered_set<std::uint64_t> replacement_cell_ids;
  if (!sorted_replacement_ids) replacement_cell_ids.reserve(operation.replacement_cells.size());
  std::uint64_t previous_replacement_id = std::numeric_limits<std::uint64_t>::max();
  for (const TetEditCell& replacement : operation.replacement_cells) {
    if (replacement.id == std::numeric_limits<std::uint64_t>::max() ||
        cell_index.used(replacement.id) ||
        (sorted_replacement_ids ? previous_replacement_id == replacement.id
                                : !replacement_cell_ids.insert(replacement.id).second)) {
      return TetEditStatus::kRejectedTopology;
    }
    if (state.contiguous_replacement_ids) {
      state.contiguous_replacement_ids =
          previous_replacement_id == std::numeric_limits<std::uint64_t>::max() ||
          replacement.id == previous_replacement_id + 1;
      // These sizes belong to distinct, addressable owning vectors.
      state.ancestor_count += replacement.ancestor_cell_ids.size();
    }
    previous_replacement_id = replacement.id;
    if (mesh.periodic_identity().bound && replacement.ancestor_cell_ids.empty()) {
      return TetEditStatus::kRejectedTopology;
    }
    const bool sorted_ancestry =
        flags.original_retessellation &&
        std::is_sorted(replacement.ancestor_cell_ids.begin(), replacement.ancestor_cell_ids.end());
    for (std::size_t ancestor = 0; ancestor < replacement.ancestor_cell_ids.size(); ++ancestor) {
      const std::uint64_t id = replacement.ancestor_cell_ids[ancestor];
      const bool retired = flags.original_retessellation ? mesh.cell_slot(id) >= 0
                                                         : state.removed_cell_ids.contains(id);
      if (!retired ||
          (sorted_ancestry
               ? ancestor > 0 && replacement.ancestor_cell_ids[ancestor - 1] == id
               : has_id(std::span(replacement.ancestor_cell_ids).first(ancestor), id))) {
        return TetEditStatus::kRejectedTopology;
      }
    }
    CandidateCell cell;
    for (int corner = 0; corner < 4; ++corner) {
      const auto idx = static_cast<std::size_t>(corner);
      cell.vertices[idx] = mesh.vertex_slot(replacement.vertices[idx]);
      if (!mesh.live_vertex(cell.vertices[idx])) return TetEditStatus::kRejectedTopology;
      for (int other = 0; other < corner; ++other) {
        if (cell.vertices[idx] == cell.vertices[static_cast<std::size_t>(other)]) {
          return TetEditStatus::kRejectedTopology;
        }
      }
      if (replacement.facet_sources[idx] < kNoConstraint) return TetEditStatus::kRejectedTopology;
    }
    cell.constraints = replacement.facet_sources;
    cell.region = replacement.region;
    cell.replacement = true;
    // Whole-volume proposals are checked once, by CavityEdit itself.
    if (!flags.original_retessellation && !mesh.positive(cell.vertices.data())) {
      return TetEditStatus::kInvalidGeometry;
    }
    state.candidate_cells.push_back(cell);
  }
  if (state.candidate_cells.empty()) return TetEditStatus::kRejectedTopology;
  if (flags.volume_preserving && !flags.original_retessellation) {
    Dyadic replacement_volume;
    for (const CandidateCell& cell : std::span(state.candidate_cells).subspan(first_replacement)) {
      replacement_volume =
          replacement_volume + exact_oriented_determinant(mesh, cell.vertices.data());
    }
    if (!(state.removed_volume - replacement_volume).is_zero()) {
      return TetEditStatus::kRejectedTopology;
    }
  }
  return TetEditStatus::kApplied;
}

TetEditStatus validate_candidate_topology(const TetMesh& mesh, const EditKindFlags& flags,
                                          CommitWorkState& state) {
  std::set<SortedTet> unique_cells;
  std::set<std::uint64_t> candidate_edges;
  for (std::size_t row = 0; row < state.candidate_cells.size(); ++row) {
    CandidateCell& cell = state.candidate_cells[row];
    if (!flags.original_retessellation) {
      if (!mesh.positive(cell.vertices.data()) ||
          !unique_cells.insert(sorted_tet(cell.vertices.data())).second) {
        return TetEditStatus::kInvalidGeometry;
      }
    }
    for (int a = 0; a < 4; ++a) {
      const auto face_idx = static_cast<std::size_t>(a);
      if (!state.future_segments.empty()) {
        for (int b = a + 1; b < 4; ++b) {
          candidate_edges.insert(
              edge_key(cell.vertices[face_idx], cell.vertices[static_cast<std::size_t>(b)]));
        }
      }
      // A whole cavity has no retained finite neighbors. Only the marked
      // sides are needed here to generate the ghosts; CavityEdit will prove
      // uniqueness and pair every side in the complete proposal.
      if (flags.original_retessellation && cell.constraints[face_idx] == kNoConstraint) continue;
      std::int32_t oriented[3];
      oriented_facet(cell.vertices.data(), a, oriented);
      const SortedFace key = sorted_face(oriented);
      const auto [found, inserted] = state.candidate_faces.emplace(
          key,
          CandidateFace{
              {oriented[0], oriented[1], oriented[2]}, cell.constraints[face_idx], 1, cell.region});
      if (!inserted) {
        CandidateFace& previous = found->second;
        const bool reversed =
            FacetKey::of(previous.oriented.data()) == FacetKey::of(oriented).reversed();
        if (previous.count != 1 || !reversed || previous.source != cell.constraints[face_idx] ||
            (previous.source == kNoConstraint && previous.region != cell.region)) {
          return TetEditStatus::kRejectedTopology;
        }
        previous.count = 2;
      }
    }
  }
  std::map<SortedFace, std::int32_t> marked_faces;
  for (const auto& [key, face] : state.candidate_faces) {
    if (!flags.original_retessellation && face.source != kNoConstraint) {
      marked_faces.emplace(key, face.source);
    }
    if (face.count == 1 && face.source == kNoConstraint) return TetEditStatus::kRejectedProtected;
  }
  std::map<SortedFace, std::int32_t> expected_marked_faces;
  for (const TetSnapshotFacet& facet : state.future_facets) {
    std::int32_t local[3];
    for (int corner = 0; corner < 3; ++corner) {
      local[corner] = mesh.vertex_slot(facet.vertices[static_cast<std::size_t>(corner)]);
      if (!mesh.live_vertex(local[corner])) return TetEditStatus::kRejectedTopology;
    }
    if (!expected_marked_faces.emplace(sorted_face(local), facet.source).second) {
      return TetEditStatus::kRejectedTopology;
    }
  }
  // A whole-source candidate map was built from marked sides only. Compare
  // its existing sorted keys and labels directly instead of building them again.
  const bool marks_match =
      flags.original_retessellation
          ? std::ranges::equal(state.candidate_faces, expected_marked_faces,
                               [](const auto& actual, const auto& expected) {
                                 return actual.first == expected.first &&
                                        actual.second.source == expected.second;
                               })
          : marked_faces == expected_marked_faces;
  if (!marks_match) return TetEditStatus::kRejectedTopology;

  // Other edits move no retained vertex except collapse survivors, whose stars,
  // facets and segments were rechecked above. Retained source geometry was
  // admitted with the state; only the changed incidence remains to validate.
  for (const TetSnapshotSegment& segment : state.future_segments) {
    const std::int32_t a = mesh.vertex_slot(segment.vertices[0]);
    const std::int32_t b = mesh.vertex_slot(segment.vertices[1]);
    if (!mesh.live_vertex(a) || !mesh.live_vertex(b) || a == b ||
        !candidate_edges.contains(edge_key(a, b))) {
      return TetEditStatus::kRejectedTopology;
    }
  }
  return TetEditStatus::kApplied;
}

TetEditStatus stage_and_commit_cavity_edit(const TetMesh& mesh, CavityEdit& edit,
                                           const EditKindFlags& flags,
                                           const CommitWorkState& state) {
  const TetrahedralComplex& complex = mesh.complex();
  edit.begin();
  for (std::int32_t slot : state.removed_slots) {
    const EditStatus status = edit.remove(slot);
    if (status != EditStatus::kOk) return translate_edit_status(status);
  }
  for (std::size_t slot = 0; slot < complex.tets.size(); ++slot) {
    const auto id = static_cast<std::int32_t>(slot);
    if (!complex.live(id) || !is_ghost(mesh.tet(id))) continue;
    const EditStatus status = edit.remove(id);
    if (status != EditStatus::kOk) return translate_edit_status(status);
  }
  for (const CandidateCell& cell : state.candidate_cells) {
    if (!cell.replacement) continue;
    const EditStatus status = edit.add(cell.vertices.data(), cell.constraints.data(), cell.region);
    if (status != EditStatus::kOk) return translate_edit_status(status);
  }
  for (const auto& [key, face] : state.candidate_faces) {
    (void)key;
    if (face.count != 1) continue;
    const std::int32_t ghost_vertices[4] = {kGhostVertex, face.oriented[0], face.oriented[1],
                                            face.oriented[2]};
    std::int32_t ghost_constraints[4] = {face.source, kNoConstraint, kNoConstraint, kNoConstraint};
    if (face.source == kNoConstraint) return TetEditStatus::kRejectedProtected;
    const EditStatus status = edit.add(ghost_vertices, ghost_constraints, kNoRegion);
    if (status != EditStatus::kOk) return translate_edit_status(status);
  }
  const EditStatus validated =
      edit.validate([&mesh](const std::int32_t* vertices) { return mesh.positive(vertices); });
  if (validated != EditStatus::kOk) return translate_edit_status(validated);
  if (flags.original_retessellation) {
    // Read the boundary from the linked canonical proposal. Its oppositely
    // oriented internal sides cancel, so this is the same exact determinant
    // sum as over all finite cells (with the inward sign used above).
    const auto proposal = edit.proposal();
    Dyadic replacement_volume;
    for (std::size_t row = 0; row < state.candidate_cells.size(); ++row) {
      for (int side = 0; side < 4; ++side) {
        const auto neighbor = static_cast<std::size_t>(proposal[row].n[side]);
        if (neighbor >= proposal.size()) return TetEditStatus::kRejectedTopology;
        if (neighbor >= state.candidate_cells.size()) {
          std::int32_t face[3];
          oriented_facet(proposal[row].v, side, face);
          replacement_volume = replacement_volume + boundary_determinant(mesh, face);
        } else if (state.candidate_cells[row].constraints[static_cast<std::size_t>(side)] ==
                       kNoConstraint &&
                   state.candidate_cells[row].region != state.candidate_cells[neighbor].region) {
          return TetEditStatus::kRejectedTopology;
        }
      }
    }
    if (!(state.removed_volume - replacement_volume).is_zero()) {
      return TetEditStatus::kRejectedTopology;
    }
  }
  const EditStatus committed = edit.commit();
  if (committed != EditStatus::kOk) return translate_edit_status(committed);
  return TetEditStatus::kApplied;
}

template <class BindContiguousAncestry, class UpdatePeriodic, class AuditState>
TetEditStatus finalize_committed_state(const TetMesh& mesh, const TetEdit& operation,
                                       const EditKindFlags& flags,
                                       std::span<const std::int32_t> created_slots,
                                       CommitWorkState& state, StagedCommitBanks& banks,
                                       BindContiguousAncestry&& bind_contiguous_ancestry,
                                       UpdatePeriodic&& update_periodic, AuditState&& audit_state,
                                       TetEditResult& result) {
  const std::size_t created_cell_count = operation.replacement_cells.size();
  result.accepted_cell_ids.reserve(created_cell_count);
  result.accepted_vertex_ids.reserve(operation.changed_vertices.size());
  banks.cell_ids.resize(mesh.complex().tets.size(), std::numeric_limits<std::uint64_t>::max());
  if (flags.original_retessellation && !state.contiguous_replacement_ids) {
    banks.cell_ancestry.reserve(created_cell_count);
  }
  for (std::uint64_t id : operation.removed_cell_ids)
    banks.cell_index.retire(id);
  // Clear retired slots first: commit can reuse them for finite cells or ghosts.
  for (std::int32_t slot : state.removed_slots) {
    banks.cell_ids[static_cast<std::size_t>(slot)] = std::numeric_limits<std::uint64_t>::max();
  }
  const auto edit_kind = static_cast<std::int32_t>(operation.kind);
  if (state.contiguous_replacement_ids) {
    bind_contiguous_ancestry(created_slots.first(created_cell_count));
  }
  for (std::size_t i = 0; i < created_cell_count; ++i) {
    const std::int32_t slot = created_slots[i];
    const std::uint64_t id = operation.replacement_cells[i].id;
    banks.cell_ids[static_cast<std::size_t>(slot)] = id;
    if (!state.contiguous_replacement_ids) {
      banks.cell_index.bind(id, slot);
      banks.next_cell_id = std::max(banks.next_cell_id, id + 1);
      banks.cell_ancestry.emplace(
          id,
          TetCellAncestryRecord{edit_kind, std::make_shared<const std::vector<std::uint64_t>>(
                                               operation.replacement_cells[i].ancestor_cell_ids)});
    }
    result.accepted_cell_ids.push_back(id);
  }
  for (std::size_t i = created_cell_count; i < created_slots.size(); ++i) {
    const std::int32_t slot = created_slots[i];
    banks.cell_ids[static_cast<std::size_t>(slot)] = std::numeric_limits<std::uint64_t>::max();
  }
  banks.facets.swap(state.future_facets);
  banks.segments.swap(state.future_segments);
  for (std::uint64_t id : operation.removed_facet_ids)
    banks.facet_index.mark_used(id);
  for (const TetEditFacet& facet : operation.replacement_facets) {
    banks.facet_index.mark_used(facet.id);
    if (facet.id >= banks.next_facet_id && facet.id != std::numeric_limits<std::uint64_t>::max()) {
      banks.next_facet_id = facet.id + 1;
    }
  }
  for (std::uint64_t id : operation.removed_segment_ids)
    banks.segment_index.mark_used(id);
  for (const TetEditSegment& segment : operation.replacement_segments) {
    banks.segment_index.mark_used(segment.id);
    if (segment.id >= banks.next_segment_id &&
        segment.id != std::numeric_limits<std::uint64_t>::max()) {
      banks.next_segment_id = segment.id + 1;
    }
  }
  for (const TetEditVertex& vertex : operation.changed_vertices) {
    if (mesh.vertex_slot(vertex.id) >= 0) {
      result.accepted_vertex_ids.push_back(vertex.id);
      if (vertex.id >= banks.next_vertex_id) banks.next_vertex_id = vertex.id + 1;
      const std::int32_t slot = mesh.vertex_slot(vertex.id);
      if (slot >= 0 && static_cast<std::size_t>(slot) >= banks.protected_vertices.size()) {
        return TetEditStatus::kRejectedTopology;
      }
    }
  }
  for (const TetEditFacet& facet : operation.replacement_facets) {
    for (std::uint64_t id : facet.vertices) {
      const std::int32_t slot = mesh.vertex_slot(id);
      if (slot >= 0) {
        banks.vertex_dimension[static_cast<std::size_t>(slot)] =
            std::min<std::int8_t>(banks.vertex_dimension[static_cast<std::size_t>(slot)], 2);
      }
    }
  }
  for (const TetEditSegment& segment : operation.replacement_segments) {
    for (std::uint64_t id : segment.vertices) {
      const std::int32_t slot = mesh.vertex_slot(id);
      if (slot >= 0) {
        banks.vertex_dimension[static_cast<std::size_t>(slot)] =
            std::min<std::int8_t>(banks.vertex_dimension[static_cast<std::size_t>(slot)], 1);
      }
    }
  }
  if (!operation.removed_periodic_orbit_ids.empty() ||
      !operation.replacement_periodic_orbits.empty() ||
      !operation.removed_quotient_cell_ids.empty() ||
      !operation.replacement_quotient_cells.empty() ||
      !operation.replacement_periodic_entity_maps.empty()) {
    std::vector<TetPeriodicOrbit> future_orbits;
    std::vector<TetPeriodicQuotientCell> future_quotients;
    future_orbits.reserve(banks.periodic_orbits.size() +
                          operation.replacement_periodic_orbits.size());
    future_quotients.reserve(banks.quotient_cells.size() +
                             operation.replacement_quotient_cells.size());
    for (const TetPeriodicOrbit& orbit : banks.periodic_orbits) {
      if (!has_id(operation.removed_periodic_orbit_ids, orbit.id)) future_orbits.push_back(orbit);
    }
    future_orbits.insert(future_orbits.end(), operation.replacement_periodic_orbits.begin(),
                         operation.replacement_periodic_orbits.end());
    for (const TetPeriodicQuotientCell& cell : banks.quotient_cells) {
      if (!has_id(operation.removed_quotient_cell_ids, cell.id)) future_quotients.push_back(cell);
    }
    future_quotients.insert(future_quotients.end(), operation.replacement_quotient_cells.begin(),
                            operation.replacement_quotient_cells.end());
    const TetEditStatus periodic_status = update_periodic(future_orbits, future_quotients);
    if (periodic_status != TetEditStatus::kApplied) return periodic_status;
  }
  // The single whole-volume edit is audited by the owning batch before swap.
  if (!flags.original_retessellation && !audit_state()) return TetEditStatus::kRejectedTopology;
  return TetEditStatus::kApplied;
}

}  // namespace

// Keep the staged edit's candidate banks in one scope; they share validation and
// commit dependencies. Public rollback remains owned by apply_edit_batch's swap,
// rather than by a second mutable transaction representation.
TetEditStatus TetMesh::validate_and_commit(TetMesh& staged, const TetEdit& operation,
                                           TetEditResult& result, bool original_retessellation) {
  TetMesh& mesh = staged;
  const EditKindFlags flags = classify_edit_kind(operation, original_retessellation);
  TetEditStatus status =
      validate_edit_preconditions(operation, flags, mesh.periodic_identity_.bound);
  if (status != TetEditStatus::kApplied) return status;

  CommitWorkState state;
  status = collect_removed_cells_and_volume(mesh, operation, flags, state);
  if (status != TetEditStatus::kApplied) return status;
  status = validate_removed_vertices_and_collapses(mesh, operation, flags, state);
  if (status != TetEditStatus::kApplied) return status;

  // Relocations of lifted periodic orbits revalidate cover facets modulo the
  // lattice action: a seam facet stays valid when its deck partner does.
  const PeriodicMemberIndex seam_members =
      flags.relocation ? mesh.periodic_member_index() : PeriodicMemberIndex{};
  const auto face_valid = [&mesh](const TetEditFacet& f) { return mesh.source_face_valid(f); };
  const auto face_refusal = [&mesh]() { return mesh.source_face_refusal_status(); };
  const auto seg_valid = [&mesh](const TetEditSegment& s) { return mesh.source_segment_valid(s); };
  StagedVertexBanks vertex_banks{mesh.points_,
                                 mesh.vertex_ids_,
                                 mesh.vertex_live_,
                                 mesh.vertex_dimension_,
                                 mesh.protection_radii_,
                                 mesh.protected_vertices_,
                                 mesh.witnesses_,
                                 mesh.vertex_has_edge_parameter_,
                                 mesh.vertex_edge_endpoints_,
                                 mesh.vertex_edge_parameters_,
                                 mesh.vertex_index_,
                                 mesh.vertex_ancestry_};

  status = validate_changed_vertices(
      mesh, operation, flags, vertex_banks,
      [&mesh](const TetEditVertex& v) { return mesh.source_carrier_valid(v); }, state);
  if (status != TetEditStatus::kApplied) return status;
  if (flags.split) {
    status = validate_split_edges(
        mesh, operation, mesh.segments_, mesh.source_segment_groups_, state,
        [&mesh](std::int32_t a, std::int32_t b, const std::array<std::uint64_t, 2>& edge,
                const TetEditVertex& inserted, std::span<const std::int32_t> cells) {
          return mesh.unconstrained_split_point_status(a, b, edge, inserted, cells);
        });
    if (status != TetEditStatus::kApplied) return status;
  }
  status = stage_changed_and_moved_vertices(mesh, operation, flags, vertex_banks, state);
  if (status != TetEditStatus::kApplied) return status;
  status = resolve_removed_facets(mesh, operation, flags, mesh.facets_, state);
  if (status != TetEditStatus::kApplied) return status;

  // A declared group gains many facets in one retessellation. Its prepared
  // bounds only prune candidate rows and boundary edges, so each verdict is
  // the unprepared one; preparing pays off only for repeated queries.
  constexpr std::size_t kPreparedGroupFacets = 8;
  std::map<std::int32_t, std::unique_ptr<TetMesh::PreparedFacetGroup>> prepared_groups;
  if (!flags.relocation && operation.replacement_facets.size() >= kPreparedGroupFacets) {
    std::map<std::int32_t, std::size_t> group_facets;
    for (const TetEditFacet& facet : operation.replacement_facets)
      ++group_facets[facet.source];
    for (const auto& [source, uses] : group_facets) {
      const auto declared = mesh.declared_groups_.find(source);
      if (uses < kPreparedGroupFacets || declared == mesh.declared_groups_.end()) continue;
      prepared_groups.emplace(
          source, std::make_unique<TetMesh::PreparedFacetGroup>(mesh, declared->second));
    }
  }
  status = validate_and_build_future_facets(
      mesh, operation, flags, mesh.facets_, mesh.facet_index_, mesh.source_points_,
      mesh.source_faces_, mesh.source_face_groups_,
      [&mesh](std::int32_t source) { return mesh.declared_groups_.contains(source); },
      [&mesh, &prepared_groups](const TetEditFacet& facet) {
        const auto prepared = prepared_groups.find(facet.source);
        return mesh.source_face_valid(
            facet, nullptr, prepared == prepared_groups.end() ? nullptr : prepared->second.get());
      },
      face_refusal, state);
  if (status != TetEditStatus::kApplied) return status;
  status = validate_segments_and_moved_boundary(mesh, operation, flags, mesh.segments_,
                                                mesh.segment_index_, face_valid, face_refusal,
                                                seg_valid, state);
  if (status != TetEditStatus::kApplied) return status;
  if (!flags.relocation && mesh.implicit_source_) {
    std::unordered_set<std::uint64_t> changed_facets;
    for (const auto& facet : operation.replacement_facets)
      changed_facets.insert(facet.id);
    if (!mesh.implicit_facets_embedded(state.future_facets, mesh.implicit_source_->groups,
                                       &changed_facets, &state.changed_vertex_ids)) {
      return TetEditStatus::kInvalidGeometry;
    }
  }
  if (!flags.relocation &&
      !mesh.validate_regions_and_constraints(operation, state.removed_slots, state.future_facets)) {
    return TetEditStatus::kRejectedTopology;
  }
  for (const auto& [cell, slot] : state.cleared_facet_sides) {
    mesh.complex_.set_facet_constraint(cell, slot, kNoConstraint);
  }
  for (std::int32_t slot : state.removed_vertex_slots) {
    mesh.vertex_live_[static_cast<std::size_t>(slot)] = 0;
    mesh.vertex_index_.retire(mesh.vertex_id(slot));
    mesh.vertex_ancestry_.erase(mesh.vertex_id(slot));
    mesh.set_vertex_size(slot, 0.0);
  }
  if (flags.relocation) {
    return commit_relocation_edit(
        mesh, operation, vertex_banks, mesh.facets_, mesh.segments_, state,
        [&mesh, &seam_members](const TetSnapshotFacet& f) {
          return mesh.periodic_seam_facet(f, seam_members);
        },
        face_valid, face_refusal, seg_valid,
        [&mesh, &state]() {
          return !mesh.implicit_source_ ||
                 mesh.implicit_facets_embedded(mesh.facets_, mesh.implicit_source_->groups, nullptr,
                                               &state.changed_vertex_ids);
        },
        [&mesh, &operation]() {
          if (mesh.periodic_identity_.bound) {
            return mesh.set_periodic_state(mesh.periodic_orbits_, mesh.quotient_cells_,
                                           operation.replacement_periodic_entity_maps, false);
          }
          return operation.replacement_periodic_entity_maps.empty()
                     ? TetEditStatus::kApplied
                     : TetEditStatus::kRejectedTopology;
        },
        result);
  }
  status = validate_replacement_cells_and_volume(mesh, operation, flags, mesh.cell_index_, state);
  if (status != TetEditStatus::kApplied) return status;
  status = validate_candidate_topology(mesh, flags, state);
  if (status != TetEditStatus::kApplied) return status;
  status = stage_and_commit_cavity_edit(mesh, mesh.edit_, flags, state);
  if (status != TetEditStatus::kApplied) return status;

  StagedCommitBanks commit_banks{
      mesh.cell_ids_,         mesh.cell_index_,      mesh.next_cell_id_,   mesh.cell_ancestry_,
      mesh.facets_,           mesh.segments_,        mesh.facet_index_,    mesh.next_facet_id_,
      mesh.segment_index_,    mesh.next_segment_id_, mesh.next_vertex_id_, mesh.protected_vertices_,
      mesh.vertex_dimension_, mesh.periodic_orbits_, mesh.quotient_cells_};
  return finalize_committed_state(
      mesh, operation, flags, mesh.edit_.created(), state, commit_banks,
      [&mesh, &operation, &state](std::span<const std::int32_t> finite_created_slots) {
        auto block = std::make_shared<CellAncestryBlock>();
        block->first_id = operation.replacement_cells.front().id;
        block->edit_kind = static_cast<std::int32_t>(operation.kind);
        block->offsets.reserve(operation.replacement_cells.size() + 1);
        block->ancestor_ids.reserve(state.ancestor_count);
        block->offsets.push_back(0);
        for (const TetEditCell& cell : operation.replacement_cells) {
          block->ancestor_ids.insert(block->ancestor_ids.end(), cell.ancestor_cell_ids.begin(),
                                     cell.ancestor_cell_ids.end());
          block->offsets.push_back(block->ancestor_ids.size());
        }
        mesh.cell_index_.bind_new_contiguous(block->first_id, finite_created_slots);
        mesh.next_cell_id_ =
            std::max(mesh.next_cell_id_, operation.replacement_cells.back().id + 1);
        mesh.cell_ancestry_block_ = std::move(block);
      },
      [&mesh, &operation](const std::vector<TetPeriodicOrbit>& future_orbits,
                          const std::vector<TetPeriodicQuotientCell>& future_quotients) {
        return mesh.set_periodic_state(future_orbits, future_quotients,
                                       operation.replacement_periodic_entity_maps, false);
      },
      [&mesh]() { return mesh.audit_state(); }, result);
}

bool TetMesh::link_interior_cone(std::uint32_t local_count) {
  const std::size_t count = cone_faces_.size();
  if (local_count <= kDenseConeVertices) {
    std::size_t side = 1;
    while (side < local_count)
      side <<= 1;
    if (cone_edge_owners_.size() < side * side) cone_edge_owners_.resize(side * side, 0U);
    const std::uint64_t mark = static_cast<std::uint64_t>(cone_epoch_) << 32;
    for (std::size_t row = 0; row < count; ++row) {
      const auto& local = cone_faces_[row].locals;
      for (std::size_t j = 0; j < 3; ++j) {
        cone_edge_owners_[local[(j + 1) % 3] * side + local[(j + 2) % 3]] = mark | (4 * row + j);
      }
    }
    for (std::size_t row = 0; row < count; ++row) {
      auto& cone = cone_faces_[row];
      const auto local = cone.locals;
      for (std::size_t j = 0; j < 3; ++j) {
        const auto from = local[(j + 1) % 3], to = local[(j + 2) % 3];
        const auto twin = cone_edge_owners_[to * side + from];
        const auto twin_row = static_cast<std::uint32_t>(twin) >> 2;
        if (cone_edge_owners_[from * side + to] != (mark | (4 * row + j)) ||
            (twin >> 32) != cone_epoch_ || twin_row >= count || twin_row == row) {
          return false;
        }
        cone.locals[j] = twin_row;
      }
    }
    return true;
  }

  std::size_t table = 16;
  while (table < 4 * count)
    table *= 2;
  cone_edges_.assign(table, ConeEdge{});
  const std::size_t mask = table - 1;
  std::size_t unmatched = 0;
  for (std::size_t row = 0; row < count; ++row) {
    auto& cone = cone_faces_[row];
    const int* facet = kOrientedFacet[cone.apex];
    for (int j = 0; j < 3; ++j) {
      const std::int32_t a = cone.vertices[facet[(j + 1) % 3]];
      const std::int32_t b = cone.vertices[facet[(j + 2) % 3]];
      const auto key =
          (static_cast<std::uint64_t>(static_cast<std::uint32_t>(std::min(a, b))) << 32) |
          static_cast<std::uint32_t>(std::max(a, b));
      std::size_t probe = static_cast<std::size_t>((key * 0x9e3779b97f4a7c15ULL) >> 40) & mask;
      while (cone_edges_[probe].key != ConeEdge::kEmpty && cone_edges_[probe].key != key) {
        probe = (probe + 1) & mask;
      }
      auto& entry = cone_edges_[probe];
      if (entry.key == key) {
        if (entry.cell < 0 || static_cast<std::size_t>(entry.cell) == row) return false;
        auto& owner = cone_faces_[entry.cell];
        const int* owner_facet = kOrientedFacet[owner.apex];
        if (owner.vertices[owner_facet[(entry.face + 1) % 3]] != b ||
            owner.vertices[owner_facet[(entry.face + 2) % 3]] != a) {
          return false;
        }
        cone.locals[j] = static_cast<std::uint32_t>(entry.cell);
        owner.locals[entry.face] = static_cast<std::uint32_t>(row);
        entry.cell = -1;
        --unmatched;
      } else {
        entry = ConeEdge{key, static_cast<std::int32_t>(row), j};
        ++unmatched;
      }
    }
  }
  return unmatched == 0;
}

TetEditStatus TetMesh::insert_interior_vertex(const double* point, double size,
                                              std::span<const std::int32_t> cells,
                                              std::span<const BoundaryFacet> boundary,
                                              std::span<const std::int32_t> vertices,
                                              std::vector<std::int32_t>& created) {
  created.clear();
  if (periodic_identity_.bound || !periodic_orbits_.empty() || !quotient_cells_.empty() ||
      cells.empty() || boundary.size() < 4) {
    return TetEditStatus::kRejectedTopology;
  }
  for (int axis = 0; axis < 3; ++axis) {
    if (!std::isfinite(point[axis]) || !coordinate_in_domain(point[axis])) {
      return TetEditStatus::kInvalidGeometry;
    }
  }
  if (vertex_ids_.size() >= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ||
      boundary.size() > std::numeric_limits<std::uint64_t>::max() - next_cell_id_ ||
      boundary.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max() / 4) ||
      next_vertex_id_ == std::numeric_limits<std::uint64_t>::max() ||
      generation_ == std::numeric_limits<std::uint64_t>::max()) {
    return TetEditStatus::kIndexOverflow;
  }
  const std::int32_t center = static_cast<std::int32_t>(vertex_ids_.size());
  const std::int32_t region = complex_.region(cells.front());
  const SourceWitness no_witness{};
  // Carriers are the exact points of unwitnessed vertices, whose cones the
  // caller checked; a cone over a witnessed vertex is decided on its source
  // point.
  const bool witnessed = std::any_of(vertices.begin(), vertices.end(), [&](std::int32_t vertex) {
    return witness(vertex).stratum != SourceStratum::kNone;
  });
  const std::uint64_t vertex_id = next_vertex_id_;
  std::size_t staged_cells = 0;
  bool vertex_staged = false;
  const auto unstage = [&]() noexcept {
    for (std::size_t row = 0; row < staged_cells; ++row)
      cell_index_.forget(next_cell_id_ + row);
    if (vertex_staged) vertex_index_.forget(vertex_id);
  };
  try {
    cone_faces_.clear();
    for (const BoundaryFacet& face : boundary) {
      if (!complex_.live(face.tet) || face.slot < 0 || face.slot > 3 || face.back < 0 ||
          face.back > 3 || !complex_.live(face.outside)) {
        return TetEditStatus::kRejectedTopology;
      }
      const Tetrahedron& tet = complex_.tets[static_cast<std::size_t>(face.tet)];
      if (tet.n[face.slot] != face.outside ||
          complex_.tets[static_cast<std::size_t>(face.outside)].n[face.back] != face.tet) {
        return TetEditStatus::kRejectedTopology;
      }
      ConeFace cone;
      std::copy_n(tet.v, 4, cone.vertices.begin());
      cone.vertices[static_cast<std::size_t>(face.slot)] = center;
      cone.apex = face.slot;
      cone.outside = face.outside;
      cone.outside_face = face.back;
      cone.constraint = complex_.constraint(face.tet, face.slot);
      if (witnessed) {
        const double* carriers[4];
        const SourceWitness* records[4];
        for (int corner = 0; corner < 4; ++corner) {
          if (corner == face.slot) {
            carriers[corner] = point;
            records[corner] = &no_witness;
          } else {
            carriers[corner] = points_.data() + 3 * static_cast<std::size_t>(tet.v[corner]);
            records[corner] = &witnesses_[static_cast<std::size_t>(tet.v[corner])];
          }
        }
        if (!carriers_positive(carriers, records)) return TetEditStatus::kInvalidGeometry;
      }
      cone_faces_.push_back(cone);
    }
    // Local indices of the cavity boundary vertices (CavityEdit::link_cone).
    if (cone_vertex_tags_.size() < vertex_ids_.size()) {
      cone_vertex_tags_.resize(vertex_ids_.size(), 0U);
    }
    if (++cone_epoch_ == 0) {
      std::fill(cone_vertex_tags_.begin(), cone_vertex_tags_.end(), 0U);
      std::fill(cone_edge_owners_.begin(), cone_edge_owners_.end(), 0U);
      cone_epoch_ = 1;
    }
    std::uint32_t local_count = 0;
    for (ConeFace& cone : cone_faces_) {
      for (std::size_t j = 0; j < 3; ++j) {
        const std::int32_t corner =
            cone.vertices[static_cast<std::size_t>(kOrientedFacet[cone.apex][j])];
        if (corner < 0 || static_cast<std::size_t>(corner) >= cone_vertex_tags_.size()) {
          return TetEditStatus::kRejectedTopology;
        }
        const auto vertex = static_cast<std::size_t>(corner);
        // A select, not a branch: first and repeated visits interleave.
        std::uint64_t& tag = cone_vertex_tags_[vertex];
        const bool fresh = (tag >> 32) != cone_epoch_;
        tag = fresh ? (static_cast<std::uint64_t>(cone_epoch_) << 32) | local_count : tag;
        local_count += fresh ? 1U : 0U;
        cone.locals[j] = static_cast<std::uint32_t>(tag);
      }
    }
    // Every bank is reserved before the first write, so the commit below
    // cannot fail half way.
    const std::size_t extra = boundary.size() > cells.size() ? boundary.size() - cells.size() : 0;
    const auto fresh = extra - std::min(extra, complex_.free_slots.size());
    if (fresh > static_cast<std::size_t>(kMaxTetrahedronSlots) - complex_.tets.size()) {
      return TetEditStatus::kIndexOverflow;
    }
    const std::size_t freed = cells.size() > boundary.size() ? cells.size() - boundary.size() : 0;
    reserve_for(points_, points_.size() + 3);
    reserve_for(vertex_ids_, vertex_ids_.size() + 1);
    reserve_for(vertex_live_, vertex_live_.size() + 1);
    reserve_for(vertex_dimension_, vertex_dimension_.size() + 1);
    reserve_for(protection_radii_, protection_radii_.size() + 1);
    reserve_for(protected_vertices_, protected_vertices_.size() + 1);
    reserve_for(witnesses_, witnesses_.size() + 1);
    reserve_for(vertex_has_edge_parameter_, vertex_has_edge_parameter_.size() + 1);
    reserve_for(vertex_edge_endpoints_, vertex_edge_endpoints_.size() + 1);
    reserve_for(vertex_edge_parameters_, vertex_edge_parameters_.size() + 1);
    if (size > 0.0) reserve_for(vertex_sizes_, static_cast<std::size_t>(center) + 1);
    complex_.reserve(fresh, freed);
    reserve_for(cell_ids_, complex_.tets.size() + fresh);
    created.reserve(boundary.size());
    // Pair the proposed cone before staging IDs or editing live cells.
    if (!link_interior_cone(local_count)) return TetEditStatus::kStaleGeneration;
    if (vertex_index_.used(vertex_id)) return TetEditStatus::kRejectedTopology;
    vertex_index_.bind(vertex_id, TetIdIndex::kPending);
    vertex_staged = true;
    for (; staged_cells < boundary.size(); ++staged_cells) {
      const std::uint64_t id = next_cell_id_ + staged_cells;
      if (cell_index_.used(id)) {
        unstage();
        return TetEditStatus::kRejectedTopology;
      }
      cell_index_.bind(id, TetIdIndex::kPending);
    }
  } catch (const std::bad_alloc&) {
    unstage();
    return TetEditStatus::kAllocationFailure;
  } catch (const std::length_error&) {
    unstage();
    return TetEditStatus::kIndexOverflow;
  }

  points_.insert(points_.end(), point, point + 3);
  vertex_ids_.push_back(vertex_id);
  vertex_live_.push_back(1);
  vertex_dimension_.push_back(3);
  protection_radii_.push_back(0.0);
  protected_vertices_.push_back(0);
  witnesses_.push_back(no_witness);
  vertex_has_edge_parameter_.push_back(0);
  vertex_edge_endpoints_.push_back({});
  vertex_edge_parameters_.push_back(0.0);
  vertex_index_.set_slot(vertex_id, center);
  next_vertex_id_ = vertex_id + 1;
  if (size > 0.0) set_vertex_size(center, size);

  for (std::int32_t cell : cells) {
    cell_index_.retire(cell_ids_[static_cast<std::size_t>(cell)]);
    cell_ids_[static_cast<std::size_t>(cell)] = std::numeric_limits<std::uint64_t>::max();
  }
  for (std::size_t row = 0; row < cone_faces_.size(); ++row) {
    const std::int32_t slot = row < cells.size() ? cells[row] : complex_.allocate();
    created.push_back(slot);
  }
  for (std::size_t row = cone_faces_.size(); row < cells.size(); ++row)
    complex_.release(cells[row]);
  if (cell_ids_.size() < complex_.tets.size()) {
    cell_ids_.resize(complex_.tets.size(), std::numeric_limits<std::uint64_t>::max());
  }
  // Every outer face keeps the label of the removed cell, which the cell
  // beyond holds as well, so each created cell is labeled on its own side
  // only.
  for (std::size_t row = 0; row < cone_faces_.size(); ++row) {
    const ConeFace& cone = cone_faces_[row];
    const std::int32_t slot = created[row];
    Tetrahedron& tet = complex_.tets[static_cast<std::size_t>(slot)];
    tet = Tetrahedron{{cone.vertices[0], cone.vertices[1], cone.vertices[2], cone.vertices[3]},
                      {-1, -1, -1, -1},
                      0,
                      0,
                      0,
                      region};
    tet.n[cone.apex] = cone.outside;
    for (int j = 0; j < 3; ++j)
      tet.n[kOrientedFacet[cone.apex][j]] = created[cone.locals[j]];
    complex_.tets[static_cast<std::size_t>(cone.outside)].n[cone.outside_face] = slot;
    if (cone.constraint != kNoConstraint) {
      complex_.set_cell_face_constraint(slot, cone.apex, cone.constraint);
    }
    const std::uint64_t id = next_cell_id_ + row;
    cell_ids_[static_cast<std::size_t>(slot)] = id;
    cell_index_.set_slot(id, slot);
  }
  next_cell_id_ += cone_faces_.size();
  complex_.finite_count +=
      static_cast<std::int64_t>(cone_faces_.size()) - static_cast<std::int64_t>(cells.size());
  ++generation_;
  unmet_records_.clear();
  return TetEditStatus::kApplied;
}

}  // namespace phx::mc
