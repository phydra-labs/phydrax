//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
#include <bit>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <map>
#include <limits>
#include <span>
#include <tuple>
#include <unordered_map>
#include <vector>
#include <set>
#include <utility>

#include "check.hpp"
#include "cavity.hpp"
#include "geometry3.hpp"
#include "improve3d.hpp"
#include "local_incidence.hpp"
#include "refine3d.hpp"
#include "phydrax_meshcore.h"
#include "plc3d.hpp"
#include "tet_mesh.hpp"

namespace {

using namespace phx::mc;

bool minimum_quality(const TetMesh& mesh, const TetMeshSnapshot& snapshot, double& minimum_angle,
                     double& minimum_determinant, double& maximum_radius_edge) {
  minimum_angle = 180.0;
  minimum_determinant = std::numeric_limits<double>::infinity();
  maximum_radius_edge = 0.0;
  if (snapshot.cells.empty()) return false;
  for (const TetSnapshotCell& cell : snapshot.cells) {
    std::array<std::int32_t, 4> slots{};
    std::array<const double*, 4> points{};
    for (int corner = 0; corner < 4; ++corner) {
      slots[static_cast<std::size_t>(corner)] =
          mesh.vertex_slot(cell.vertices[static_cast<std::size_t>(corner)]);
      if (!mesh.live_vertex(slots[static_cast<std::size_t>(corner)])) return false;
      points[static_cast<std::size_t>(corner)] =
          mesh.point(slots[static_cast<std::size_t>(corner)]);
    }
    if (!mesh.positive(slots.data())) return false;
    geometry::TetrahedronShape shape;
    if (!geometry::tetrahedron_shape(points.data(), shape)) return false;
    const double angle = geometry::minimum_dihedral_degrees(points.data());
    const double determinant = geometry::relative_determinant(points.data());
    if (!std::isfinite(angle) || !std::isfinite(determinant) ||
        !std::isfinite(shape.radius_edge_ratio))
      return false;
    minimum_angle = std::min(minimum_angle, angle);
    minimum_determinant = std::min(minimum_determinant, determinant);
    maximum_radius_edge = std::max(maximum_radius_edge, shape.radius_edge_ratio);
  }
  return true;
}

double pairwise_minimum_dihedral_reference(const std::array<const double*, 4>& points) {
  constexpr int faces[4][3] = {{1, 3, 2}, {0, 2, 3}, {0, 3, 1}, {0, 1, 2}};
  std::array<geometry::Vector3, 4> normals{};
  for (int face = 0; face < 4; ++face) {
    const int* vertices = faces[face];
    const geometry::Vector3 first_edge{points[vertices[1]][0] - points[vertices[0]][0],
                                       points[vertices[1]][1] - points[vertices[0]][1],
                                       points[vertices[1]][2] - points[vertices[0]][2]};
    const geometry::Vector3 second_edge{points[vertices[2]][0] - points[vertices[0]][0],
                                        points[vertices[2]][1] - points[vertices[0]][1],
                                        points[vertices[2]][2] - points[vertices[0]][2]};
    normals[static_cast<std::size_t>(face)] = geometry::cross(first_edge, second_edge);
    const double magnitude = std::sqrt(geometry::dot(normals[static_cast<std::size_t>(face)],
                                                     normals[static_cast<std::size_t>(face)]));
    if (!(magnitude > 0.0) || !std::isfinite(magnitude)) return 0.0;
    geometry::Vector3& normal = normals[static_cast<std::size_t>(face)];
    normal.x /= magnitude;
    normal.y /= magnitude;
    normal.z /= magnitude;
  }
  double minimum = 180.0;
  constexpr double kRadiansToDegrees = 57.295779513082320876798154814105;
  for (int first = 0; first < 4; ++first) {
    for (int second = first + 1; second < 4; ++second) {
      const double cosine = std::clamp(-geometry::dot(normals[static_cast<std::size_t>(first)],
                                                      normals[static_cast<std::size_t>(second)]),
                                       -1.0, 1.0);
      minimum = std::min(minimum, std::acos(cosine) * kRadiansToDegrees);
    }
  }
  return std::isfinite(minimum) ? minimum : 0.0;
}

bool same_source_banks(const TetMeshSnapshot& first, const TetMeshSnapshot& second) {
  if (first.constrained_facets.size() != second.constrained_facets.size() ||
      first.constrained_segments.size() != second.constrained_segments.size()) {
    return false;
  }
  std::map<std::uint64_t, TetSnapshotFacet> facets;
  for (const TetSnapshotFacet& facet : first.constrained_facets) {
    facets.emplace(facet.id, facet);
  }
  for (const TetSnapshotFacet& facet : second.constrained_facets) {
    const auto found = facets.find(facet.id);
    if (found == facets.end() || found->second.vertices != facet.vertices ||
        found->second.source != facet.source || found->second.orientation != facet.orientation ||
        found->second.protected_facet != facet.protected_facet) {
      return false;
    }
  }
  std::map<std::uint64_t, TetSnapshotSegment> segments;
  for (const TetSnapshotSegment& segment : first.constrained_segments) {
    segments.emplace(segment.id, segment);
  }
  for (const TetSnapshotSegment& segment : second.constrained_segments) {
    const auto found = segments.find(segment.id);
    if (found == segments.end() || found->second.vertices != segment.vertices ||
        found->second.source != segment.source ||
        found->second.protected_segment != segment.protected_segment) {
      return false;
    }
  }
  return true;
}

bool same_vertex_carriers(const TetMeshSnapshot& first, const TetMeshSnapshot& second,
                          std::span<const std::uint64_t> source_vertex_ids) {
  const auto carrier = [](const TetMeshSnapshot& snapshot,
                          std::uint64_t id) -> const std::array<double, 3>* {
    const auto found =
        std::find_if(snapshot.vertices.begin(), snapshot.vertices.end(),
                     [id](const TetSnapshotVertex& vertex) { return vertex.id == id; });
    return found == snapshot.vertices.end() ? nullptr : &found->carrier;
  };
  for (std::uint64_t id : source_vertex_ids) {
    const auto* first_carrier = carrier(first, id);
    const auto* second_carrier = carrier(second, id);
    if (first_carrier == nullptr || second_carrier == nullptr ||
        *first_carrier != *second_carrier) {
      return false;
    }
  }
  return true;
}

bool same_vertex_state(const TetSnapshotVertex& first, const TetSnapshotVertex& second) {
  if (first.carrier != second.carrier || first.stratum_dimension != second.stratum_dimension ||
      first.protection_radius != second.protection_radius ||
      first.protected_vertex != second.protected_vertex ||
      first.has_edge_parameter != second.has_edge_parameter ||
      first.edge_endpoints != second.edge_endpoints ||
      first.edge_parameter != second.edge_parameter ||
      first.witness.stratum != second.witness.stratum ||
      first.witness.entity != second.witness.entity ||
      first.witness.parameters[0] != second.witness.parameters[0] ||
      first.witness.parameters[1] != second.witness.parameters[1] ||
      first.witness.deviation != second.witness.deviation ||
      first.ancestry.size() != second.ancestry.size()) {
    return false;
  }
  for (std::size_t row = 0; row < first.ancestry.size(); ++row) {
    if (first.ancestry[row].source_vertex_id != second.ancestry[row].source_vertex_id ||
        first.ancestry[row].source_winding != second.ancestry[row].source_winding ||
        first.ancestry[row].weight != second.ancestry[row].weight) {
      return false;
    }
  }
  return true;
}

bool same_mesh_state(const TetMeshSnapshot& first, const TetMeshSnapshot& second) {
  if (first.generation != second.generation || first.identity_bound != second.identity_bound ||
      first.source_id != second.source_id || first.source_revision != second.source_revision ||
      first.frame_id != second.frame_id || first.source_map_id != second.source_map_id ||
      first.periodic_identity != second.periodic_identity ||
      first.periodic_orbits.size() != second.periodic_orbits.size() ||
      first.quotient_cells.size() != second.quotient_cells.size() ||
      first.periodic_entity_maps.size() != second.periodic_entity_maps.size() ||
      first.vertices.size() != second.vertices.size() ||
      first.cells.size() != second.cells.size() || first.source_points != second.source_points ||
      first.source_faces != second.source_faces ||
      first.source_face_groups != second.source_face_groups ||
      first.source_face_ids != second.source_face_ids ||
      first.source_face_tolerances != second.source_face_tolerances ||
      first.source_segments != second.source_segments ||
      first.source_segment_groups != second.source_segment_groups ||
      first.source_segment_ids != second.source_segment_ids ||
      first.source_segment_tolerances != second.source_segment_tolerances ||
      !same_source_banks(first, second)) {
    return false;
  }
  std::map<std::uint64_t, const TetSnapshotVertex*> vertices;
  for (const TetSnapshotVertex& vertex : first.vertices)
    vertices.emplace(vertex.id, &vertex);
  for (const TetSnapshotVertex& vertex : second.vertices) {
    const auto found = vertices.find(vertex.id);
    if (found == vertices.end() || !same_vertex_state(*found->second, vertex)) return false;
  }
  std::map<std::uint64_t, const TetSnapshotCell*> cells;
  for (const TetSnapshotCell& cell : first.cells)
    cells.emplace(cell.id, &cell);
  for (const TetSnapshotCell& cell : second.cells) {
    const auto found = cells.find(cell.id);
    if (found == cells.end()) return false;
    const TetSnapshotCell& prior = *found->second;
    if (prior.vertices != cell.vertices || prior.region != cell.region ||
        prior.ancestor_cell_ids != cell.ancestor_cell_ids || prior.edit_kind != cell.edit_kind) {
      return false;
    }
  }
  return true;
}
struct ImprovementFixture {
  std::vector<double> points;
  std::vector<std::array<std::int32_t, 4>> cells;
  std::vector<std::array<std::int32_t, 3>> faces;
  std::vector<std::int32_t> face_sources;
};

ImprovementFixture make_improvement_fixture(std::vector<double> points,
                                            std::vector<std::array<std::int32_t, 4>> cells) {
  ImprovementFixture fixture;
  fixture.points = std::move(points);
  fixture.cells = std::move(cells);
  struct FaceUse {
    std::array<std::int32_t, 3> oriented{};
    std::size_t count = 0;
  };
  std::map<std::array<std::int32_t, 3>, FaceUse> uses;
  for (std::array<std::int32_t, 4>& cell : fixture.cells) {
    const auto point = [&](std::int32_t vertex) { return fixture.points.data() + 3 * vertex; };
    const std::int32_t orientation =
        orient3d(point(cell[0]), point(cell[1]), point(cell[2]), point(cell[3]));
    if (orientation == 0) return {};
    if (orientation < 0) std::swap(cell[0], cell[1]);
    for (int face_slot = 0; face_slot < 4; ++face_slot) {
      std::array<std::int32_t, 3> face{};
      oriented_facet(cell.data(), face_slot, face.data());
      auto key = face;
      std::sort(key.begin(), key.end());
      FaceUse& use = uses[key];
      if (use.count == 0) use.oriented = face;
      ++use.count;
    }
  }
  for (const auto& [key, use] : uses) {
    (void)key;
    if (use.count != 1) continue;
    fixture.faces.push_back(use.oriented);
    fixture.face_sources.push_back(static_cast<std::int32_t>(fixture.face_sources.size()));
  }
  return fixture;
}

ImprovementFixture make_bipyramid_fixture(std::span<const double> radii, double half_height) {
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  const std::size_t ring_size = radii.size();
  std::vector<double> points(3 * (ring_size + 2));
  for (std::size_t vertex = 0; vertex < ring_size; ++vertex) {
    const double angle = kTwoPi * static_cast<double>(vertex) / static_cast<double>(ring_size);
    points[3 * vertex] = radii[vertex] * std::cos(angle);
    points[3 * vertex + 1] = radii[vertex] * std::sin(angle);
  }
  points[3 * ring_size + 2] = -half_height;
  points[3 * (ring_size + 1) + 2] = half_height;
  std::vector<std::array<std::int32_t, 4>> cells;
  cells.reserve(ring_size);
  const auto first_apex = static_cast<std::int32_t>(ring_size);
  const auto second_apex = static_cast<std::int32_t>(ring_size + 1);
  for (std::size_t edge = 0; edge < ring_size; ++edge) {
    cells.push_back({first_apex, second_apex, static_cast<std::int32_t>(edge),
                     static_cast<std::int32_t>((edge + 1) % ring_size)});
  }
  return make_improvement_fixture(std::move(points), std::move(cells));
}

// Kuhn triangulation of the unit-spaced grid of side^3 points: six
// tetrahedra per cube, all sharing its main diagonal.
void kuhn_grid(std::int32_t side, std::vector<double>& raw_points,
               std::vector<std::array<std::int32_t, 4>>& raw_cells) {
  const auto vertex_id = [side](std::int32_t x, std::int32_t y, std::int32_t z) {
    return (x * side + y) * side + z;
  };
  raw_points.assign(3 * static_cast<std::size_t>(side * side * side), 0.0);
  for (std::int32_t x = 0; x < side; ++x) {
    for (std::int32_t y = 0; y < side; ++y) {
      for (std::int32_t z = 0; z < side; ++z) {
        const std::int32_t id = vertex_id(x, y, z);
        raw_points[3 * static_cast<std::size_t>(id)] = static_cast<double>(x);
        raw_points[3 * static_cast<std::size_t>(id) + 1] = static_cast<double>(y);
        raw_points[3 * static_cast<std::size_t>(id) + 2] = static_cast<double>(z);
      }
    }
  }
  constexpr std::array<std::array<std::int32_t, 3>, 6> axis_orders{
      {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}}};
  raw_cells.clear();
  for (std::int32_t x = 0; x + 1 < side; ++x) {
    for (std::int32_t y = 0; y + 1 < side; ++y) {
      for (std::int32_t z = 0; z + 1 < side; ++z) {
        for (const auto& order : axis_orders) {
          std::array<std::int32_t, 3> coordinate{x, y, z};
          std::array<std::int32_t, 4> cell{};
          cell[0] = vertex_id(coordinate[0], coordinate[1], coordinate[2]);
          for (int step = 0; step < 3; ++step) {
            ++coordinate[static_cast<std::size_t>(order[static_cast<std::size_t>(step)])];
            cell[static_cast<std::size_t>(step + 1)] =
                vertex_id(coordinate[0], coordinate[1], coordinate[2]);
          }
          raw_cells.push_back(cell);
        }
      }
    }
  }
}

ImprovementFixture make_kuhn_grid_fixture(std::int32_t side) {
  std::vector<double> points;
  std::vector<std::array<std::int32_t, 4>> cells;
  kuhn_grid(side, points, cells);
  return make_improvement_fixture(std::move(points), std::move(cells));
}

ImprovementFixture make_interior_collapse_fixture() {
  constexpr std::int32_t side = 5;
  constexpr std::int32_t grid_vertices = side * side * side;
  std::vector<double> raw_points;
  std::vector<std::array<std::int32_t, 4>> raw_cells;
  kuhn_grid(side, raw_points, raw_cells);

  std::map<std::array<std::int32_t, 3>, std::vector<std::size_t>> face_owners;
  for (std::size_t row = 0; row < raw_cells.size(); ++row) {
    for (int opposite = 0; opposite < 4; ++opposite) {
      std::array<std::int32_t, 3> face{};
      int corner = 0;
      for (int index = 0; index < 4; ++index) {
        if (index != opposite)
          face[static_cast<std::size_t>(corner++)] =
              raw_cells[row][static_cast<std::size_t>(index)];
      }
      std::sort(face.begin(), face.end());
      face_owners[face].push_back(row);
    }
  }
  const auto strictly_interior = [&](std::int32_t vertex) {
    const std::int32_t x = vertex / (side * side);
    const std::int32_t y = (vertex / side) % side;
    const std::int32_t z = vertex % side;
    return x > 0 && x + 1 < side && y > 0 && y + 1 < side && z > 0 && z + 1 < side;
  };
  std::array<std::int32_t, 3> shared_face{};
  std::array<std::size_t, 2> parent_rows{};
  bool found_parent = false;
  for (const auto& [face, owners] : face_owners) {
    if (owners.size() != 2 || !std::all_of(face.begin(), face.end(), strictly_interior)) {
      continue;
    }
    if (!std::all_of(owners.begin(), owners.end(), [&](std::size_t row) {
          return std::all_of(raw_cells[row].begin(), raw_cells[row].end(), strictly_interior);
        })) {
      continue;
    }
    shared_face = face;
    parent_rows = {owners[0], owners[1]};
    found_parent = true;
    break;
  }
  if (!found_parent) return {};

  std::array<double, 3> center{};
  for (std::int32_t vertex : shared_face) {
    for (int axis = 0; axis < 3; ++axis) {
      center[static_cast<std::size_t>(axis)] +=
          raw_points[3 * static_cast<std::size_t>(vertex) + static_cast<std::size_t>(axis)] / 3.0;
    }
  }
  const std::int32_t target = shared_face[0];
  for (int axis = 0; axis < 3; ++axis) {
    const double target_coordinate =
        raw_points[3 * static_cast<std::size_t>(target) + static_cast<std::size_t>(axis)];
    center[static_cast<std::size_t>(axis)] =
        target_coordinate + 0.02 * (center[static_cast<std::size_t>(axis)] - target_coordinate);
  }
  raw_points.insert(raw_points.end(), center.begin(), center.end());
  const std::int32_t center_id = grid_vertices;
  std::vector<std::array<std::int32_t, 4>> cells;
  cells.reserve(raw_cells.size() + 4);
  for (std::size_t row = 0; row < raw_cells.size(); ++row) {
    if (row != parent_rows[0] && row != parent_rows[1]) {
      cells.push_back(raw_cells[row]);
    }
  }
  for (std::size_t row : parent_rows) {
    const std::int32_t opposite =
        *std::find_if(raw_cells[row].begin(), raw_cells[row].end(), [&](std::int32_t vertex) {
          return !std::binary_search(shared_face.begin(), shared_face.end(), vertex);
        });
    cells.push_back({center_id, shared_face[0], shared_face[1], opposite});
    cells.push_back({center_id, shared_face[1], shared_face[2], opposite});
    cells.push_back({center_id, shared_face[2], shared_face[0], opposite});
  }

  std::vector<std::int32_t> logical_ids(static_cast<std::size_t>(grid_vertices + 1));
  logical_ids[static_cast<std::size_t>(center_id)] = 0;
  logical_ids[static_cast<std::size_t>(target)] = 1;
  std::int32_t next_id = 2;
  for (std::int32_t vertex = 0; vertex < grid_vertices; ++vertex) {
    if (vertex != target) logical_ids[static_cast<std::size_t>(vertex)] = next_id++;
  }
  std::vector<double> points(raw_points.size());
  for (std::int32_t vertex = 0; vertex <= grid_vertices; ++vertex) {
    const std::int32_t logical = logical_ids[static_cast<std::size_t>(vertex)];
    std::copy_n(raw_points.data() + 3 * static_cast<std::size_t>(vertex), 3,
                points.data() + 3 * static_cast<std::size_t>(logical));
  }
  for (std::array<std::int32_t, 4>& cell : cells) {
    for (std::int32_t& vertex : cell) {
      vertex = logical_ids[static_cast<std::size_t>(vertex)];
    }
  }
  return make_improvement_fixture(std::move(points), std::move(cells));
}

std::int32_t build_improvement_mesh(TetMesh& mesh, const ImprovementFixture& fixture,
                                    std::span<const std::int32_t> regions_by_cell,
                                    std::span<const std::uint64_t> slot_vertex_ids,
                                    std::span<const std::uint64_t> row_cell_ids,
                                    std::span<const std::uint64_t> row_facet_ids,
                                    std::span<const std::int8_t> protected_by_vertex) {
  const std::size_t vertex_count = fixture.points.size() / 3;
  if (slot_vertex_ids.size() != vertex_count || row_cell_ids.size() != fixture.cells.size() ||
      row_facet_ids.size() != fixture.faces.size() ||
      regions_by_cell.size() != fixture.cells.size() ||
      protected_by_vertex.size() != vertex_count) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  std::vector<std::size_t> local_vertex(vertex_count);
  std::vector<double> points(fixture.points.size());
  std::vector<std::int8_t> protected_vertices(vertex_count);
  for (std::size_t slot = 0; slot < vertex_count; ++slot) {
    const std::uint64_t id = slot_vertex_ids[slot];
    if (id >= vertex_count) return PHX_MC_INVALID_ARGUMENT;
    local_vertex[static_cast<std::size_t>(id)] = slot;
    std::copy_n(fixture.points.data() + 3 * static_cast<std::size_t>(id), 3,
                points.data() + 3 * slot);
    protected_vertices[slot] = protected_by_vertex[static_cast<std::size_t>(id)];
  }
  std::vector<std::int32_t> tetrahedra(4 * fixture.cells.size());
  std::vector<std::int32_t> regions(fixture.cells.size());
  for (std::size_t row = 0; row < fixture.cells.size(); ++row) {
    const std::uint64_t id = row_cell_ids[row];
    if (id >= fixture.cells.size()) return PHX_MC_INVALID_ARGUMENT;
    regions[row] = regions_by_cell[static_cast<std::size_t>(id)];
    for (int corner = 0; corner < 4; ++corner) {
      const std::int32_t vertex =
          fixture.cells[static_cast<std::size_t>(id)][static_cast<std::size_t>(corner)];
      tetrahedra[4 * row + static_cast<std::size_t>(corner)] =
          static_cast<std::int32_t>(local_vertex[static_cast<std::size_t>(vertex)]);
    }
  }
  std::vector<std::int32_t> faces(3 * fixture.faces.size());
  std::vector<std::int32_t> face_sources(fixture.faces.size());
  for (std::size_t row = 0; row < fixture.faces.size(); ++row) {
    const std::uint64_t id = row_facet_ids[row];
    if (id >= fixture.faces.size()) return PHX_MC_INVALID_ARGUMENT;
    face_sources[row] = fixture.face_sources[static_cast<std::size_t>(id)];
    for (int corner = 0; corner < 3; ++corner) {
      const std::int32_t vertex =
          fixture.faces[static_cast<std::size_t>(id)][static_cast<std::size_t>(corner)];
      faces[3 * row + static_cast<std::size_t>(corner)] =
          static_cast<std::int32_t>(local_vertex[static_cast<std::size_t>(vertex)]);
    }
  }
  constexpr std::array<std::int32_t, 0> no_indices{};
  constexpr std::array<std::int8_t, 0> no_orientations{};
  constexpr std::array<double, 0> no_protection_radii{};
  const std::int32_t status =
      mesh.build(points, tetrahedra, regions, faces, face_sources, no_orientations, no_indices,
                 no_indices, no_protection_radii, nullptr, protected_vertices);
  if (status != PHX_MC_OK) return status;
  TetMeshSnapshot unassigned;
  if (mesh.snapshot(unassigned) != TetEditStatus::kApplied) {
    return PHX_MC_INTERNAL_ERROR;
  }
  using CellKey = std::array<std::int32_t, 4>;
  using FaceKey = std::array<std::int32_t, 3>;
  std::map<CellKey, std::uint64_t> canonical_cells;
  for (std::size_t id = 0; id < fixture.cells.size(); ++id) {
    CellKey key = fixture.cells[id];
    std::sort(key.begin(), key.end());
    canonical_cells.emplace(key, static_cast<std::uint64_t>(id));
  }
  std::vector<std::uint64_t> storage_cell_ids;
  storage_cell_ids.reserve(unassigned.cells.size());
  for (const TetSnapshotCell& cell : unassigned.cells) {
    CellKey key{};
    for (int corner = 0; corner < 4; ++corner) {
      const std::uint64_t local = cell.vertices[static_cast<std::size_t>(corner)];
      key[static_cast<std::size_t>(corner)] =
          static_cast<std::int32_t>(slot_vertex_ids[static_cast<std::size_t>(local)]);
    }
    std::sort(key.begin(), key.end());
    const auto found = canonical_cells.find(key);
    if (found == canonical_cells.end()) return PHX_MC_INTERNAL_ERROR;
    storage_cell_ids.push_back(found->second);
  }
  std::map<FaceKey, std::uint64_t> canonical_facets;
  for (std::size_t id = 0; id < fixture.faces.size(); ++id) {
    FaceKey key = fixture.faces[id];
    std::sort(key.begin(), key.end());
    canonical_facets.emplace(key, static_cast<std::uint64_t>(id));
  }
  std::vector<std::uint64_t> storage_facet_ids;
  storage_facet_ids.reserve(unassigned.constrained_facets.size());
  for (const TetSnapshotFacet& facet : unassigned.constrained_facets) {
    FaceKey key{};
    for (int corner = 0; corner < 3; ++corner) {
      const std::uint64_t local = facet.vertices[static_cast<std::size_t>(corner)];
      key[static_cast<std::size_t>(corner)] =
          static_cast<std::int32_t>(slot_vertex_ids[static_cast<std::size_t>(local)]);
    }
    std::sort(key.begin(), key.end());
    const auto found = canonical_facets.find(key);
    if (found == canonical_facets.end()) return PHX_MC_INTERNAL_ERROR;
    storage_facet_ids.push_back(found->second);
  }
  if (storage_cell_ids.size() != fixture.cells.size() ||
      storage_facet_ids.size() != fixture.faces.size()) {
    return PHX_MC_INTERNAL_ERROR;
  }
  return mesh.assign_initial_ids(slot_vertex_ids, storage_cell_ids, storage_facet_ids,
                                 std::span<const std::uint64_t>{});
}

bool same_logical_snapshot(const TetMeshSnapshot& first, const TetMeshSnapshot& second) {
  if (first.generation != second.generation || first.identity_bound != second.identity_bound ||
      first.source_id != second.source_id || first.source_revision != second.source_revision ||
      first.source_map_id != second.source_map_id || first.frame_id != second.frame_id ||
      first.vertices.size() != second.vertices.size() ||
      first.cells.size() != second.cells.size() || !same_source_banks(first, second)) {
    return false;
  }
  std::map<std::uint64_t, const TetSnapshotVertex*> vertices;
  for (const TetSnapshotVertex& vertex : first.vertices) {
    vertices.emplace(vertex.id, &vertex);
  }
  for (const TetSnapshotVertex& vertex : second.vertices) {
    const auto found = vertices.find(vertex.id);
    if (found == vertices.end() || !same_vertex_state(*found->second, vertex)) {
      return false;
    }
  }
  std::map<std::uint64_t, const TetSnapshotCell*> cells;
  for (const TetSnapshotCell& cell : first.cells)
    cells.emplace(cell.id, &cell);
  for (const TetSnapshotCell& cell : second.cells) {
    const auto found = cells.find(cell.id);
    if (found == cells.end()) return false;
    const TetSnapshotCell& prior = *found->second;
    if (prior.vertices != cell.vertices || prior.region != cell.region ||
        prior.ancestor_cell_ids != cell.ancestor_cell_ids || prior.edit_kind != cell.edit_kind) {
      return false;
    }
  }
  return true;
}

std::vector<std::uint64_t> sequential_ids(std::size_t count) {
  std::vector<std::uint64_t> ids(count);
  for (std::size_t index = 0; index < count; ++index) {
    ids[index] = static_cast<std::uint64_t>(index);
  }
  return ids;
}

void convex_bipyramid_reports_unresolved_radius_edge() {
  constexpr std::array<double, 15> points{0.0, 0.0,  0.0,  1.0,  0.0,  0.0,   0.0, 1.0,
                                          0.0, 0.42, 0.17, 0.08, -0.2, -0.01, -1.0};
  constexpr std::array<std::int32_t, 8> tetrahedra{0, 3, 1, 2, 0, 4, 2, 1};
  constexpr std::array<std::int32_t, 2> regions{7, 7};
  std::map<std::array<std::int32_t, 3>, std::int32_t> face_counts;
  for (std::size_t row = 0; row < tetrahedra.size() / 4; ++row) {
    const std::int32_t* tetrahedron = tetrahedra.data() + 4 * row;
    for (int opposite = 0; opposite < 4; ++opposite) {
      std::int32_t face[3];
      oriented_facet(tetrahedron, opposite, face);
      std::array<std::int32_t, 3> key{face[0], face[1], face[2]};
      std::sort(key.begin(), key.end());
      ++face_counts[key];
    }
  }
  std::vector<std::int32_t> faces;
  std::map<std::array<std::int32_t, 2>, bool> boundary_edges;
  for (const auto& [face, count] : face_counts) {
    if (count != 1) continue;
    faces.insert(faces.end(), face.begin(), face.end());
    for (int first = 0; first < 3; ++first) {
      for (int second = first + 1; second < 3; ++second) {
        boundary_edges.emplace(std::array<std::int32_t, 2>{face[first], face[second]}, true);
      }
    }
  }
  std::vector<std::int32_t> face_sources(faces.size() / 3);
  for (std::size_t row = 0; row < face_sources.size(); ++row) {
    face_sources[row] = static_cast<std::int32_t>(row);
  }
  std::vector<std::int32_t> segments;
  segments.reserve(boundary_edges.size() * 2);
  for (const auto& [edge, unused] : boundary_edges) {
    (void)unused;
    segments.insert(segments.end(), edge.begin(), edge.end());
  }
  std::vector<std::int32_t> segment_sources(segments.size() / 2);
  for (std::size_t row = 0; row < segment_sources.size(); ++row) {
    segment_sources[row] = static_cast<std::int32_t>(row);
  }

  TetMesh mesh(BoundaryPolicy::kFixed);
  const std::int32_t build_status = mesh.build(points, tetrahedra, regions, faces, face_sources, {},
                                               segments, segment_sources, {}, nullptr);
  PHX_CHECK(build_status == PHX_MC_OK);
  if (build_status != PHX_MC_OK) return;
  TetMeshSnapshot before;
  PHX_CHECK(mesh.snapshot(before) == TetEditStatus::kApplied);
  if (before.cells.size() != 2) return;
  double before_angle = 0.0;
  double before_determinant = 0.0;
  double before_radius = 0.0;
  PHX_CHECK(minimum_quality(mesh, before, before_angle, before_determinant, before_radius));
  PHX_CHECK(before_radius > 2.0);
  std::vector<TetUnmetRecord> bounded, unbounded;
  PHX_CHECK(evaluate_mesh_quality(mesh, TetQualityRequest{2.0, 10.0, 1.0e-12}, bounded) ==
            PHX_MC_OK);
  PHX_CHECK(evaluate_mesh_quality(mesh, TetQualityRequest{0.0, 10.0, 1.0e-12}, unbounded) ==
            PHX_MC_OK);
  std::vector<TetUnmetRecord> invalid_target;
  PHX_CHECK(evaluate_mesh_quality(mesh, TetQualityRequest{-1.0, 10.0, 1.0e-12}, invalid_target) ==
            PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(std::any_of(bounded.begin(), bounded.end(), [](const TetUnmetRecord& row) {
    return row.criterion == PHX_MC_TET_UNMET_RADIUS_EDGE;
  }));
  PHX_CHECK(std::none_of(unbounded.begin(), unbounded.end(), [](const TetUnmetRecord& row) {
    return row.criterion == PHX_MC_TET_UNMET_RADIUS_EDGE;
  }));
  for (const TetUnmetRecord& row : bounded) {
    if (row.criterion == PHX_MC_TET_UNMET_RADIUS_EDGE) continue;
    PHX_CHECK(std::any_of(unbounded.begin(), unbounded.end(), [&](const TetUnmetRecord& other) {
      return other.cell_id == row.cell_id && other.criterion == row.criterion &&
             other.reason == row.reason && other.value == row.value;
    }));
  }
  TetMesh no_target(BoundaryPolicy::kFixed);
  PHX_CHECK(no_target.build(points, tetrahedra, regions, faces, face_sources, {}, segments,
                            segment_sources, {}, nullptr) == PHX_MC_OK);
  std::int64_t no_target_inserted = 0;
  std::int64_t no_target_unmet = 0;
  PHX_CHECK(refine_mesh(no_target, 0.0, {}, no_target_inserted, no_target_unmet) == PHX_MC_OK);
  PHX_CHECK(no_target_inserted == 0 && no_target_unmet == 0);
  std::int64_t no_target_collapsed = 0;
  std::int64_t no_target_relocated = 0;
  PHX_CHECK(improve_mesh(no_target, TetQualityRequest{0.0, 0.0, 1.0e-12}, {}, no_target_inserted,
                         no_target_collapsed, no_target_relocated, no_target_unmet) == PHX_MC_OK);
  PHX_CHECK(no_target_unmet == 0);

  std::int64_t inserted = 0;
  std::int64_t collapsed = 0;
  std::int64_t relocated = 0;
  std::int64_t unmet = 0;
  const std::int32_t improve_status = improve_mesh(mesh, TetQualityRequest{2.0, 10.0, 1.0e-12}, {},
                                                   inserted, collapsed, relocated, unmet);
  if (improve_status != PHX_MC_UNRESOLVED || unmet != 1 || mesh.unmet_records().size() != 1 ||
      mesh.unmet_records().front().criterion != PHX_MC_TET_UNMET_RADIUS_EDGE) {
    std::fprintf(stderr, "joint-quality status=%d unmet_cells=%lld\n", improve_status,
                 static_cast<long long>(unmet));
    for (const TetUnmetRecord& record : mesh.unmet_records()) {
      std::fprintf(stderr, "  cell=%llu criterion=%d value=%.17g reason=%d\n",
                   static_cast<unsigned long long>(record.cell_id), record.criterion, record.value,
                   record.reason);
    }
  }
  PHX_CHECK(improve_status == PHX_MC_UNRESOLVED);
  PHX_CHECK(collapsed == 0 && relocated == 0 && unmet == 1);
  PHX_CHECK(mesh.unmet_records().size() == 1);
  if (mesh.unmet_records().size() == 1) {
    PHX_CHECK(mesh.unmet_records().front().criterion == PHX_MC_TET_UNMET_RADIUS_EDGE);
    PHX_CHECK(mesh.unmet_records().front().value > 2.0);
    PHX_CHECK(mesh.unmet_records().front().reason == PHX_MC_TET_UNMET_NO_IMPROVEMENT);
  }
  TetMeshSnapshot after;
  PHX_CHECK(mesh.snapshot(after) == TetEditStatus::kApplied);
  PHX_CHECK(after.generation > before.generation && after.cells.size() == 3);
  double after_angle = 0.0;
  double after_determinant = 0.0;
  double after_radius = 0.0;
  PHX_CHECK(minimum_quality(mesh, after, after_angle, after_determinant, after_radius));
  PHX_CHECK(after_angle > before_angle && after_angle >= 10.0);
  PHX_CHECK(after_radius > 2.0);
  PHX_CHECK(after_determinant > before_determinant);
  PHX_CHECK(same_source_banks(before, after));
  for (const TetSnapshotCell& cell : after.cells) {
    PHX_CHECK(cell.region == 7);
  }
}

// A fixed constrained needle face (radius-edge ratio about 5) bounds the ratio
// of every tetrahedron on it from below, so the residual of the cell on that
// face is FIXED_BOUNDARY, never NO_IMPROVEMENT, whatever interior edits run.
void fixed_needle_face_reports_fixed_boundary_radius_edge() {
  constexpr std::array<double, 12> points{0.0, 0.0,  0.0, 1.0, 0.0, 0.0,
                                          0.5, 0.05, 0.0, 0.5, 0.2, 0.8};
  constexpr std::array<std::int32_t, 4> tetrahedron{0, 1, 2, 3};
  constexpr std::array<std::int32_t, 1> regions{3};
  std::vector<std::int32_t> faces;
  for (int opposite = 0; opposite < 4; ++opposite) {
    std::int32_t face[3];
    oriented_facet(tetrahedron.data(), opposite, face);
    faces.insert(faces.end(), face, face + 3);
  }
  const std::vector<std::int32_t> face_sources{0, 1, 2, 3};
  const std::vector<std::int32_t> segments{0, 1, 0, 2, 0, 3, 1, 2, 1, 3, 2, 3};
  const std::vector<std::int32_t> segment_sources{0, 1, 2, 3, 4, 5};
  TetMesh mesh(BoundaryPolicy::kFixed);
  const std::int32_t build_status = mesh.build(points, tetrahedron, regions, faces, face_sources,
                                               {}, segments, segment_sources, {}, nullptr);
  PHX_CHECK(build_status == PHX_MC_OK);
  if (build_status != PHX_MC_OK) return;
  TetMeshSnapshot before;
  PHX_CHECK(mesh.snapshot(before) == TetEditStatus::kApplied);
  std::int64_t inserted = 0;
  std::int64_t collapsed = 0;
  std::int64_t relocated = 0;
  std::int64_t unmet = 0;
  const std::int32_t status = improve_mesh(mesh, TetQualityRequest{2.0, 10.0, 1.0e-12}, {},
                                           inserted, collapsed, relocated, unmet);
  PHX_CHECK(status == PHX_MC_UNRESOLVED && unmet > 0);
  TetMeshSnapshot after;
  PHX_CHECK(mesh.snapshot(after) == TetEditStatus::kApplied);
  PHX_CHECK(same_source_banks(before, after));
  const std::uint64_t first = before.vertices[0].id;
  const std::uint64_t second = before.vertices[1].id;
  const std::uint64_t third = before.vertices[2].id;
  std::uint64_t needle_facet = kNoUnmetFacet;
  for (const TetSnapshotFacet& facet : after.constrained_facets) {
    const auto has = [&](std::uint64_t id) {
      return std::find(facet.vertices.begin(), facet.vertices.end(), id) != facet.vertices.end();
    };
    if (has(first) && has(second) && has(third)) needle_facet = facet.id;
  }
  PHX_CHECK(needle_facet != kNoUnmetFacet);
  // Independent reference: R = abc / (4 area) over the shortest side, sides
  // 1 and sqrt(0.2525) twice, area 0.025.
  const double half_side = std::sqrt(0.2525);
  const double needle_ratio = half_side * half_side / (4.0 * 0.025) / half_side;
  std::size_t needle_cells = 0;
  std::size_t needle_records = 0;
  for (const TetSnapshotCell& cell : after.cells) {
    const auto has = [&](std::uint64_t id) {
      return std::find(cell.vertices.begin(), cell.vertices.end(), id) != cell.vertices.end();
    };
    const bool on_needle = has(first) && has(second) && has(third);
    needle_cells += on_needle ? 1 : 0;
    for (const TetUnmetRecord& record : mesh.unmet_records()) {
      if (record.cell_id != cell.id || record.criterion != PHX_MC_TET_UNMET_RADIUS_EDGE) {
        continue;
      }
      if (on_needle) {
        ++needle_records;
        PHX_CHECK(record.reason == PHX_MC_TET_UNMET_FIXED_BOUNDARY);
        PHX_CHECK(record.facet_id == needle_facet);
        PHX_CHECK(std::abs(record.facet_ratio - needle_ratio) <= 1.0e-12 * needle_ratio);
        PHX_CHECK(record.value >= record.facet_ratio);
      } else {
        PHX_CHECK(record.reason == PHX_MC_TET_UNMET_NO_IMPROVEMENT);
        PHX_CHECK(record.facet_id == kNoUnmetFacet && std::isnan(record.facet_ratio));
      }
    }
  }
  PHX_CHECK(needle_cells == 1 && needle_records == 1);
}

// An interior vertex whose every neighbor is a protected vertex of a fixed
// boundary collapses onto one: the survivor neither moves nor leaves, and the
// star's link, so every boundary facet with its source, is reproduced exactly.
// The vertex is the centroid of a near-regular tetrahedron, whose cone cells
// keep dihedral angles below 35.3 degrees wherever it moves, while the
// tetrahedron itself meets the 40-degree target.
void interior_vertex_collapses_onto_protected_boundary_vertex() {
  constexpr std::array<double, 15> points{0.0, 0.0, 0.0,   1.0,   0.0, 0.0,     0.5,  0.866,
                                          0.0, 0.5, 0.289, 0.816, 0.5, 0.28875, 0.204};
  constexpr std::array<std::int32_t, 4> hull{0, 1, 2, 3};
  std::vector<std::int32_t> tetrahedra;
  std::vector<std::int32_t> faces;
  for (int opposite = 0; opposite < 4; ++opposite) {
    // Replacing a corner by an interior point keeps the orientation.
    std::array<std::int32_t, 4> cone = hull;
    cone[static_cast<std::size_t>(opposite)] = 4;
    tetrahedra.insert(tetrahedra.end(), cone.begin(), cone.end());
    std::int32_t face[3];
    oriented_facet(hull.data(), opposite, face);
    faces.insert(faces.end(), face, face + 3);
  }
  const std::vector<std::int32_t> regions(4, 3);
  const std::vector<std::int32_t> face_sources{0, 1, 2, 3};
  const std::vector<std::int32_t> segments{0, 1, 0, 2, 0, 3, 1, 2, 1, 3, 2, 3};
  const std::vector<std::int32_t> segment_sources{0, 1, 2, 3, 4, 5};
  const std::vector<double> protection_radii{0.1, 0.1, 0.1, 0.1, 0.0};
  const std::vector<std::int8_t> protected_vertices{1, 1, 1, 1, 0};
  TetMesh mesh(BoundaryPolicy::kFixed);
  const std::int32_t build_status =
      mesh.build(points, tetrahedra, regions, faces, face_sources, {}, segments, segment_sources,
                 protection_radii, nullptr, protected_vertices);
  PHX_CHECK(build_status == PHX_MC_OK);
  if (build_status != PHX_MC_OK) return;
  TetMeshSnapshot before;
  PHX_CHECK(mesh.snapshot(before) == TetEditStatus::kApplied);
  std::int64_t inserted = 0;
  std::int64_t collapsed = 0;
  std::int64_t relocated = 0;
  std::int64_t unmet = 0;
  const std::int32_t status = improve_mesh(mesh, TetQualityRequest{2.0, 40.0, 1.0e-12}, {},
                                           inserted, collapsed, relocated, unmet);
  PHX_CHECK(status == PHX_MC_OK && unmet == 0);
  PHX_CHECK(inserted == 0 && collapsed == 1);
  TetMeshSnapshot after;
  PHX_CHECK(mesh.snapshot(after) == TetEditStatus::kApplied);
  PHX_CHECK(same_source_banks(before, after));
  PHX_CHECK(after.vertices.size() == 4 && after.cells.size() == 1);
  for (std::size_t row = 0; row < after.vertices.size(); ++row) {
    PHX_CHECK(after.vertices[row].id == before.vertices[row].id);
    PHX_CHECK(after.vertices[row].carrier == before.vertices[row].carrier);
  }
  const auto facet_set = [](const TetMeshSnapshot& snapshot) {
    std::set<std::pair<std::array<std::uint64_t, 3>, std::int32_t>> facets;
    for (const TetSnapshotFacet& facet : snapshot.constrained_facets) {
      std::array<std::uint64_t, 3> key = facet.vertices;
      std::sort(key.begin(), key.end());
      facets.emplace(key, facet.source);
    }
    return facets;
  };
  PHX_CHECK(facet_set(after) == facet_set(before) && facet_set(after).size() == 4);
}

void relocation_clears_stale_carrier_ancestry() {
  constexpr std::array<double, 12> points{0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                                          0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  constexpr std::array<std::int32_t, 4> tetrahedron{0, 1, 2, 3};
  constexpr std::array<std::int32_t, 1> regions{3};
  constexpr std::array<std::int32_t, 0> no_indices{};
  std::array<std::int32_t, 12> faces{};
  for (int opposite = 0; opposite < 4; ++opposite) {
    std::int32_t face[3];
    oriented_facet(tetrahedron.data(), opposite, face);
    std::copy_n(face, 3, faces.begin() + 3 * opposite);
  }
  constexpr std::array<std::int32_t, 4> face_sources{0, 1, 2, 3};
  TetMesh mesh(BoundaryPolicy::kFixed);
  const std::int32_t build_status = mesh.build(points, tetrahedron, regions, faces, face_sources,
                                               {}, no_indices, no_indices, {}, nullptr);
  PHX_CHECK(build_status == PHX_MC_OK);
  if (build_status != PHX_MC_OK) return;
  // An explicit stellar edit seeds an interior vertex with an exact
  // barycentric stencil (refinement inserts circumcenters without one).
  TetMeshSnapshot initial;
  PHX_CHECK(mesh.snapshot(initial) == TetEditStatus::kApplied);
  if (initial.cells.size() != 1) return;
  const TetSnapshotCell& parent = initial.cells.front();
  std::uint64_t next_vertex_id = 0;
  for (const TetSnapshotVertex& vertex : initial.vertices) {
    next_vertex_id = std::max(next_vertex_id, vertex.id + 1);
  }
  TetEdit stellar;
  stellar.kind = TetEditKind::kRefineCell;
  stellar.removed_cell_ids.push_back(parent.id);
  TetEditVertex centroid;
  centroid.id = next_vertex_id;
  centroid.carrier = {0.25, 0.25, 0.25};
  for (std::uint64_t vertex : parent.vertices) {
    centroid.ancestry.push_back({vertex, {}, 0.25});
  }
  stellar.changed_vertices.push_back(centroid);
  const std::int32_t parent_slot = mesh.cell_slot(parent.id);
  for (int face = 0; face < 4; ++face) {
    std::int32_t oriented[3];
    oriented_facet(mesh.tet(parent_slot).v, face, oriented);
    TetEditCell child;
    child.id = parent.id + 1 + static_cast<std::uint64_t>(face);
    child.vertices = {mesh.vertex_id(oriented[0]), mesh.vertex_id(oriented[1]),
                      mesh.vertex_id(oriented[2]), centroid.id};
    child.facet_sources[3] = mesh.complex().constraint(parent_slot, face);
    child.region = parent.region;
    child.ancestor_cell_ids.push_back(parent.id);
    stellar.replacement_cells.push_back(child);
  }
  TetEditBatch batch{mesh.generation(),     mesh.source_revision(),   mesh.frame_id(),
                     mesh.identity_bound(), {std::move(stellar)},     mesh.source_id(),
                     mesh.source_map_id(),  mesh.periodic_identity(), std::nullopt};
  std::vector<TetEditResult> results;
  PHX_CHECK(mesh.apply_edit_batch(batch, results) == TetEditStatus::kApplied);
  if (results.size() != 1 || results.front().status != TetEditStatus::kApplied) return;
  TetMeshSnapshot before;
  PHX_CHECK(mesh.snapshot(before) == TetEditStatus::kApplied);
  const auto steiner =
      std::find_if(before.vertices.begin(), before.vertices.end(),
                   [](const TetSnapshotVertex& vertex) { return !vertex.ancestry.empty(); });
  PHX_CHECK(steiner != before.vertices.end());
  if (steiner == before.vertices.end()) return;
  const std::int32_t slot = mesh.vertex_slot(steiner->id);
  TetEditVertex moved;
  moved.id = steiner->id;
  std::copy_n(mesh.point(slot), 3, moved.carrier.begin());
  moved.carrier[0] += 0.01;
  moved.witness = mesh.witness(slot);
  moved.protection_radius = mesh.protection_radius(slot);
  moved.protected_vertex = mesh.protected_vertex(slot);
  std::vector<std::uint64_t> affected_cells;
  for (const TetSnapshotCell& cell : before.cells) {
    if (std::find(cell.vertices.begin(), cell.vertices.end(), steiner->id) != cell.vertices.end()) {
      affected_cells.push_back(cell.id);
    }
  }
  PHX_CHECK(mesh.relocate(std::span(&moved, 1), affected_cells) == TetEditStatus::kApplied);
  TetMeshSnapshot after;
  PHX_CHECK(mesh.snapshot(after) == TetEditStatus::kApplied);
  const auto relocated =
      std::find_if(after.vertices.begin(), after.vertices.end(),
                   [&](const TetSnapshotVertex& vertex) { return vertex.id == steiner->id; });
  PHX_CHECK(relocated != after.vertices.end());
  if (relocated != after.vertices.end()) {
    PHX_CHECK(relocated->carrier == moved.carrier);
    PHX_CHECK(relocated->ancestry.empty());
  }
  PHX_CHECK(same_source_banks(before, after));
}

void unresolved_radius_target_reports_residuals_without_losing_constraints() {
  constexpr std::array<double, 12> points{0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                                          0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  constexpr std::array<std::int32_t, 4> tetrahedron{0, 1, 2, 3};
  constexpr std::array<std::int32_t, 1> regions{5};
  constexpr std::array<std::int32_t, 4> face_sources{0, 1, 2, 3};
  constexpr std::array<std::int32_t, 0> no_indices{};
  std::array<std::int32_t, 12> faces{};
  for (int opposite = 0; opposite < 4; ++opposite) {
    std::int32_t face[3];
    oriented_facet(tetrahedron.data(), opposite, face);
    std::copy_n(face, 3, faces.begin() + 3 * opposite);
  }
  TetMesh mesh(BoundaryPolicy::kFixed);
  const std::int32_t build_status = mesh.build(points, tetrahedron, regions, faces, face_sources,
                                               {}, no_indices, no_indices, {}, nullptr);
  PHX_CHECK(build_status == PHX_MC_OK);
  if (build_status != PHX_MC_OK) return;
  TetMeshSnapshot before;
  PHX_CHECK(mesh.snapshot(before) == TetEditStatus::kApplied);
  if (before.cells.size() != 1) return;

  std::int64_t inserted = 0;
  std::int64_t collapsed = 0;
  std::int64_t relocated = 0;
  std::int64_t unmet = 0;
  const std::int32_t status = improve_mesh(mesh, TetQualityRequest{0.5, 10.0, 0.0}, {}, inserted,
                                           collapsed, relocated, unmet);
  PHX_CHECK(status == PHX_MC_UNRESOLVED);
  PHX_CHECK(inserted >= 0 && collapsed >= 0 && relocated >= 0 && unmet > 0);
  PHX_CHECK(!mesh.unmet_records().empty());
  PHX_CHECK(std::any_of(
      mesh.unmet_records().begin(), mesh.unmet_records().end(), [](const TetUnmetRecord& record) {
        return record.criterion == PHX_MC_TET_UNMET_RADIUS_EDGE && record.value > 0.5;
      }));
  const std::int32_t angle_status = improve_mesh(mesh, TetQualityRequest{2.0, 70.49, 0.0}, {},
                                                 inserted, collapsed, relocated, unmet);
  PHX_CHECK(angle_status == PHX_MC_UNRESOLVED);
  PHX_CHECK(std::any_of(
      mesh.unmet_records().begin(), mesh.unmet_records().end(), [](const TetUnmetRecord& record) {
        return record.criterion == PHX_MC_TET_UNMET_DIHEDRAL && record.value < 70.49;
      }));

  TetMeshSnapshot after;
  PHX_CHECK(mesh.snapshot(after) == TetEditStatus::kApplied);
  PHX_CHECK(same_source_banks(before, after));
  for (const TetSnapshotCell& cell : after.cells) {
    PHX_CHECK(cell.region == 5);
  }
}

// A rounded cocircular torus-grid sliver: exactly positive, but the floating
// circumcenter solve meets a zero pivot. Improvement measures it with an
// unbounded radius-edge ratio instead of refusing its input.
void unrepresentable_positive_sliver_is_measured_not_refused() {
  const std::array<double, 12> points{
      -0x1.c70b87954e637p-3, -0x1.c5ed025972287p-1, -0x1.32dd9dbad3c19p-2, -0x1.d04e9d763be24p-3,
      -0x1.cf2a434460531p-1, -0x1.31619e74336d0p-2, -0x1.aaaea448179fdp-3, -0x1.c7a4ec59e9057p-1,
      -0x1.32dd9dbad3c19p-2, -0x1.b35df02262e1bp-3, -0x1.d0eb21831421bp-1, -0x1.31619e74336d0p-2};
  const double* corners[4]{points.data(), points.data() + 3, points.data() + 6, points.data() + 9};
  PHX_CHECK(orient3d(corners[0], corners[1], corners[2], corners[3]) > 0);
  geometry::TetrahedronShape shape;
  PHX_CHECK(!geometry::tetrahedron_shape(corners, shape));
  constexpr std::array<std::int32_t, 4> tetrahedron{0, 1, 2, 3};
  constexpr std::array<std::int32_t, 1> regions{0};
  constexpr std::array<std::int32_t, 4> face_sources{0, 1, 2, 3};
  constexpr std::array<std::int32_t, 0> no_indices{};
  std::array<std::int32_t, 12> faces{};
  for (int opposite = 0; opposite < 4; ++opposite) {
    std::int32_t face[3];
    oriented_facet(tetrahedron.data(), opposite, face);
    std::copy_n(face, 3, faces.begin() + 3 * opposite);
  }
  TetMesh mesh(BoundaryPolicy::kFixed);
  PHX_CHECK(mesh.build(points, tetrahedron, regions, faces, face_sources, {}, no_indices,
                       no_indices, {}, nullptr) == PHX_MC_OK);
  TetMeshSnapshot before;
  PHX_CHECK(mesh.snapshot(before) == TetEditStatus::kApplied);
  if (before.cells.size() != 1) return;
  std::vector<TetUnmetRecord> no_target_quality;
  PHX_CHECK(evaluate_mesh_quality(mesh, TetQualityRequest{0.0, 0.0, 1.0e-12}, no_target_quality) ==
            PHX_MC_OK);
  PHX_CHECK(std::any_of(no_target_quality.begin(), no_target_quality.end(),
                        [](const TetUnmetRecord& row) {
                          return row.criterion == PHX_MC_TET_UNMET_CONSTRUCTION &&
                                 row.reason == PHX_MC_TET_UNMET_NONREPRESENTABLE;
                        }));
  PHX_CHECK(std::none_of(
      no_target_quality.begin(), no_target_quality.end(),
      [](const TetUnmetRecord& row) { return row.criterion == PHX_MC_TET_UNMET_RADIUS_EDGE; }));
  std::int64_t inserted = 0;
  std::int64_t collapsed = 0;
  std::int64_t relocated = 0;
  std::int64_t unmet = 0;
  const std::int32_t status = improve_mesh(mesh, TetQualityRequest{2.0, 10.0, 1.0e-12}, {},
                                           inserted, collapsed, relocated, unmet);
  PHX_CHECK(status == PHX_MC_UNRESOLVED);
  TetMeshSnapshot after;
  PHX_CHECK(mesh.snapshot(after) == TetEditStatus::kApplied);
  const std::uint64_t sliver = before.cells.front().id;
  const bool survives = std::any_of(after.cells.begin(), after.cells.end(),
                                    [&](const TetSnapshotCell& cell) { return cell.id == sliver; });
  PHX_CHECK(survives == std::any_of(mesh.unmet_records().begin(), mesh.unmet_records().end(),
                                    [&](const TetUnmetRecord& record) {
                                      return record.cell_id == sliver &&
                                             record.criterion == PHX_MC_TET_UNMET_RADIUS_EDGE &&
                                             record.reason == PHX_MC_TET_UNMET_NONREPRESENTABLE &&
                                             std::isinf(record.value);
                                    }));
  PHX_CHECK(same_source_banks(before, after));
}

// Recovers the near-unit mapped-cube PLC under `policy` (which `mesh` must
// share) and builds its mesh with every recovered vertex protected.
bool build_mapped_cube(TetMesh& mesh, BoundaryPolicy policy, PlcRecovery& recovered) {
  constexpr std::array<double, 24> points{0.020000000035049353,
                                          0.019999999999999997,
                                          0.019999999999999997,
                                          0.9799999997734662,
                                          0.02,
                                          0.02,
                                          0.9799999999649507,
                                          0.98,
                                          0.019999999999999997,
                                          0.019999999999999997,
                                          0.9799999999649507,
                                          0.019999999999999997,
                                          0.019999999999999997,
                                          0.020000000035049353,
                                          0.98,
                                          0.98,
                                          0.02,
                                          0.9799999998417303,
                                          0.9800000000000019,
                                          0.9799999999649525,
                                          0.9800000000000019,
                                          0.02,
                                          0.98,
                                          0.9799999998417303};
  constexpr std::array<std::int64_t, 13> offsets{0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36};
  constexpr std::array<std::int32_t, 36> triangles{2, 3, 0, 5, 6, 1, 7, 4, 3, 5, 1, 0,
                                                   6, 5, 4, 6, 7, 2, 6, 2, 1, 4, 0, 3,
                                                   1, 2, 0, 4, 5, 0, 7, 6, 4, 7, 3, 2};
  constexpr std::array<std::int32_t, 12> polygon_facets{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  constexpr std::array<std::int32_t, 24> facet_regions{0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1,
                                                       0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1};
  constexpr std::array<std::int32_t, 24> segments{0, 1, 1, 2, 2, 3, 0, 3, 4, 5, 5, 6,
                                                  6, 7, 4, 7, 0, 4, 1, 5, 2, 6, 3, 7};
  PlcInput input;
  input.point_count = 8;
  input.points = points.data();
  input.polygon_count = 12;
  input.polygon_offsets = offsets.data();
  input.polygon_vertices = triangles.data();
  input.polygon_facets = polygon_facets.data();
  input.facet_count = 12;
  input.facet_regions = facet_regions.data();
  input.segment_count = 12;
  input.segments = segments.data();
  input.policy = policy;

  const std::int32_t recovery_status = recover_plc(input, recovered);
  PHX_CHECK(recovery_status == PHX_MC_OK);
  if (recovery_status != PHX_MC_OK) return false;
  PHX_CHECK(recovered.points.size() == points.size());
  PHX_CHECK(!recovered.tets.empty() && recovered.tets.size() % 4 == 0);
  PHX_CHECK(recovered.segment_sources.size() >= segments.size() / 2);
  if (recovered.points.size() != points.size() || recovered.tets.empty() ||
      recovered.tets.size() % 4 != 0)
    return false;

  std::vector<std::int8_t> protected_vertices(recovered.points.size() / 3, 1);
  const std::int32_t build_status =
      mesh.build(recovered.points, recovered.tets, recovered.tet_regions, recovered.faces,
                 recovered.face_sources, recovered.face_orientations, recovered.segments,
                 recovered.segment_sources, recovered.protection, nullptr, protected_vertices);
  PHX_CHECK(build_status == PHX_MC_OK);
  return build_status == PHX_MC_OK;
}

void fixed_mapped_cube_slivers_are_improved_transactionally() {
  TetMesh mesh(BoundaryPolicy::kFixed);
  PlcRecovery recovered;
  if (!build_mapped_cube(mesh, BoundaryPolicy::kFixed, recovered)) return;

  TetMeshSnapshot recovered_state;
  PHX_CHECK(mesh.snapshot(recovered_state) == TetEditStatus::kApplied);
  PHX_CHECK(recovered_state.vertices.size() == recovered.points.size() / 3);
  PHX_CHECK(recovered_state.cells.size() == recovered.tets.size() / 4);
  if (recovered_state.vertices.size() != recovered.points.size() / 3 ||
      recovered_state.cells.size() != recovered.tets.size() / 4)
    return;
  std::vector<std::uint64_t> source_vertex_ids;
  source_vertex_ids.reserve(recovered_state.vertices.size());
  for (const TetSnapshotVertex& vertex : recovered_state.vertices) {
    source_vertex_ids.push_back(vertex.id);
  }

  // Improvement acts on the recovered slivers directly: refinement now
  // places apex points over fixed faces and would remove them first.
  const std::int64_t inserted = 0;

  TetMeshSnapshot before;
  PHX_CHECK(mesh.snapshot(before) == TetEditStatus::kApplied);
  PHX_CHECK(before.vertices.size() >= recovered_state.vertices.size());
  PHX_CHECK(before.cells.size() >= recovered_state.cells.size());
  if (before.vertices.size() < recovered_state.vertices.size() ||
      before.cells.size() < recovered_state.cells.size())
    return;
  const std::size_t added_vertices = before.vertices.size() - recovered_state.vertices.size();
  PHX_CHECK(added_vertices == static_cast<std::size_t>(inserted));
  // The refined cube stays a triangulated 3-ball: V - E + F - T = 1.
  {
    std::set<std::pair<std::uint64_t, std::uint64_t>> edges;
    std::set<std::array<std::uint64_t, 3>> faces;
    for (const TetSnapshotCell& cell : before.cells) {
      for (int first = 0; first < 4; ++first) {
        for (int second = first + 1; second < 4; ++second) {
          edges.insert(std::minmax(cell.vertices[first], cell.vertices[second]));
        }
        std::array<std::uint64_t, 3> face{};
        int offset = 0;
        for (int corner = 0; corner < 4; ++corner) {
          if (corner != first) face[offset++] = cell.vertices[corner];
        }
        std::sort(face.begin(), face.end());
        faces.insert(face);
      }
    }
    PHX_CHECK(static_cast<std::int64_t>(before.vertices.size()) -
                  static_cast<std::int64_t>(edges.size()) +
                  static_cast<std::int64_t>(faces.size()) -
                  static_cast<std::int64_t>(before.cells.size()) ==
              1);
  }
  double before_angle = 0.0;
  double before_determinant = 0.0;
  double before_radius = 0.0;
  PHX_CHECK(minimum_quality(mesh, before, before_angle, before_determinant, before_radius));
  PHX_CHECK(before_determinant < 1.0e-12);

  std::int64_t improvement_inserted = 0;
  std::int64_t collapsed = 0;
  std::int64_t relocated = 0;
  std::int64_t unmet = 0;
  const std::int32_t improve_status =
      improve_mesh(mesh, TetQualityRequest{2.0, 10.0, 1.0e-12}, {}, improvement_inserted, collapsed,
                   relocated, unmet);
  PHX_CHECK(improve_status == PHX_MC_OK);
  PHX_CHECK(improvement_inserted >= 0 && collapsed >= 0 && relocated >= 0 && unmet == 0);
  TetMeshSnapshot after;
  PHX_CHECK(mesh.snapshot(after) == TetEditStatus::kApplied);
  PHX_CHECK(!after.cells.empty() && !after.vertices.empty());
  if (after.cells.empty() || after.vertices.empty()) return;
  double after_angle = 0.0;
  double after_determinant = 0.0;
  double after_radius = 0.0;
  PHX_CHECK(minimum_quality(mesh, after, after_angle, after_determinant, after_radius));
  PHX_CHECK(after.generation > before.generation);
  PHX_CHECK(after_angle > before_angle);
  PHX_CHECK(after_angle >= 10.0);
  PHX_CHECK(after_determinant > before_determinant);
  PHX_CHECK(after_determinant > 1.0e-12);
  PHX_CHECK(after_radius <= 2.0);
  PHX_CHECK(after.cells.size() == before.constrained_facets.size());
  PHX_CHECK(after.vertices.size() == source_vertex_ids.size() + 1);
  for (const TetSnapshotCell& cell : after.cells) {
    PHX_CHECK(cell.edit_kind == static_cast<std::int32_t>(TetEditKind::kRetriangulate));
    PHX_CHECK(cell.ancestor_cell_ids.empty());
  }
  const auto steiner = std::find_if(
      after.vertices.begin(), after.vertices.end(), [&](const TetSnapshotVertex& vertex) {
        return std::find(source_vertex_ids.begin(), source_vertex_ids.end(), vertex.id) ==
               source_vertex_ids.end();
      });
  PHX_CHECK(steiner != after.vertices.end());
  if (steiner != after.vertices.end()) {
    PHX_CHECK(steiner->ancestry.size() == source_vertex_ids.size());
    double weight_sum = 0.0;
    for (const TetVertexAncestry& ancestor : steiner->ancestry) {
      PHX_CHECK(std::find(source_vertex_ids.begin(), source_vertex_ids.end(),
                          ancestor.source_vertex_id) != source_vertex_ids.end());
      PHX_CHECK(ancestor.weight == 1.0 / static_cast<double>(source_vertex_ids.size()));
      weight_sum += ancestor.weight;
    }
    PHX_CHECK(weight_sum == 1.0);
  }
  PHX_CHECK(same_source_banks(before, after));
  PHX_CHECK(same_vertex_carriers(before, after, source_vertex_ids));
  PHX_CHECK(!before.cells.empty());
  if (!before.cells.empty()) {
    for (const TetSnapshotCell& cell : after.cells) {
      PHX_CHECK(cell.region == before.cells.front().region);
    }
  }

  const auto protected_vertex =
      std::find_if(after.vertices.begin(), after.vertices.end(),
                   [](const TetSnapshotVertex& vertex) { return vertex.protected_vertex; });
  PHX_CHECK(protected_vertex != after.vertices.end());
  if (protected_vertex == after.vertices.end()) return;
  const std::uint64_t protected_id = protected_vertex->id;
  const std::int32_t protected_slot = mesh.vertex_slot(protected_id);
  PHX_CHECK(mesh.live_vertex(protected_slot));
  if (!mesh.live_vertex(protected_slot)) return;
  TetEditVertex moved;
  moved.id = protected_id;
  std::copy_n(mesh.point(protected_slot), 3, moved.carrier.begin());
  moved.carrier[0] += 1.0e-6;
  moved.witness = mesh.witness(protected_slot);
  moved.protection_radius = mesh.protection_radius(protected_slot);
  moved.protected_vertex = true;
  std::vector<std::uint64_t> affected_cells;
  for (const TetSnapshotCell& cell : after.cells) {
    if (std::find(cell.vertices.begin(), cell.vertices.end(), protected_id) !=
        cell.vertices.end()) {
      affected_cells.push_back(cell.id);
    }
  }
  const TetEditStatus protected_status = mesh.relocate(std::span(&moved, 1), affected_cells);
  PHX_CHECK(protected_status == TetEditStatus::kRejectedProtected);
  TetMeshSnapshot after_protected_rejection;
  PHX_CHECK(mesh.snapshot(after_protected_rejection) == TetEditStatus::kApplied);
  PHX_CHECK(same_mesh_state(after, after_protected_rejection));

  TetEditBatch stale;
  stale.expected_generation = before.generation;
  stale.identity_bound = mesh.identity_bound();
  stale.source_id = mesh.source_id();
  stale.source_revision = mesh.source_revision();
  stale.source_map_id = mesh.source_map_id();
  stale.frame_id = mesh.frame_id();
  stale.periodic_identity = mesh.periodic_identity();
  std::vector<TetEditResult> stale_results;
  PHX_CHECK(mesh.apply_edit_batch(stale, stale_results) == TetEditStatus::kStaleGeneration);
  TetMeshSnapshot after_stale_rejection;
  PHX_CHECK(mesh.snapshot(after_stale_rejection) == TetEditStatus::kApplied);
  PHX_CHECK(same_mesh_state(after, after_stale_rejection));

  constexpr std::array<double, 15> invalid_points{0.0, 0.0, 0.0, 1.0, 0.0,  0.0,  0.0, 1.0,
                                                  0.0, 0.0, 0.0, 1.0, 0.25, 0.25, 0.25};
  constexpr std::array<std::int32_t, 4> parent_tetrahedron{0, 1, 2, 3};
  constexpr std::array<std::int32_t, 4> invalid_regions{1, 1, 1, 1};
  constexpr std::array<std::int32_t, 4> invalid_face_sources{0, 1, 2, 3};
  constexpr std::array<std::int8_t, 4> invalid_face_orientations{1, 1, 1, 1};
  constexpr std::array<std::int32_t, 0> no_indices{};
  std::array<std::int32_t, 16> invalid_tetrahedra{};
  std::array<std::int32_t, 12> invalid_faces{};
  for (int face = 0; face < 4; ++face) {
    std::int32_t oriented[3];
    oriented_facet(parent_tetrahedron.data(), face, oriented);
    for (int corner = 0; corner < 3; ++corner) {
      invalid_faces[static_cast<std::size_t>(3 * face + corner)] = oriented[corner];
      invalid_tetrahedra[static_cast<std::size_t>(4 * face + corner)] = oriented[corner];
    }
    invalid_tetrahedra[static_cast<std::size_t>(4 * face + 3)] = 4;
  }
  TetMesh invalid_mesh(BoundaryPolicy::kFixed);
  const std::int32_t invalid_build_status = invalid_mesh.build(
      invalid_points, invalid_tetrahedra, invalid_regions, invalid_faces, invalid_face_sources,
      invalid_face_orientations, no_indices, no_indices, {});
  PHX_CHECK(invalid_build_status == PHX_MC_OK);
  if (invalid_build_status != PHX_MC_OK) return;
  TetMeshSnapshot invalid_before;
  PHX_CHECK(invalid_mesh.snapshot(invalid_before) == TetEditStatus::kApplied);
  if (invalid_before.cells.empty()) return;
  const std::uint64_t moved_id = invalid_before.vertices.back().id;
  const std::uint64_t coincident_id = invalid_before.cells.front().vertices[0];
  const std::int32_t moved_slot = invalid_mesh.vertex_slot(moved_id);
  const std::int32_t coincident_slot = invalid_mesh.vertex_slot(coincident_id);
  TetEditVertex invalid_move;
  invalid_move.id = moved_id;
  std::copy_n(invalid_mesh.point(coincident_slot), 3, invalid_move.carrier.begin());
  invalid_move.witness = invalid_mesh.witness(moved_slot);
  invalid_move.protection_radius = invalid_mesh.protection_radius(moved_slot);
  invalid_move.protected_vertex = invalid_mesh.protected_vertex(moved_slot);
  std::vector<std::uint64_t> invalid_affected_cells;
  for (const TetSnapshotCell& cell : invalid_before.cells) {
    if (std::find(cell.vertices.begin(), cell.vertices.end(), moved_id) != cell.vertices.end()) {
      invalid_affected_cells.push_back(cell.id);
    }
  }
  PHX_CHECK(invalid_mesh.relocate(std::span(&invalid_move, 1), invalid_affected_cells) ==
            TetEditStatus::kInvalidGeometry);
  TetMeshSnapshot invalid_after;
  PHX_CHECK(invalid_mesh.snapshot(invalid_after) == TetEditStatus::kApplied);
  PHX_CHECK(same_mesh_state(invalid_before, invalid_after));
}

void dihedral_extremum_matches_pairwise_reference() {
  constexpr std::array<std::array<double, 12>, 4> samples{
      {{0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.86602540378443864676, 0.0, 0.5, 0.28867513459481288225,
        0.81649658092772603273},
       {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.1, 1.2, 0.0, 0.31, 0.27, 0.83},
       {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.2, 0.3, 1.0e-10},
       {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.5, 0.0}}};
  for (const auto& sample : samples) {
    std::array<const double*, 4> points{};
    for (int corner = 0; corner < 4; ++corner) {
      points[static_cast<std::size_t>(corner)] =
          sample.data() + 3 * static_cast<std::size_t>(corner);
    }
    const double reference = pairwise_minimum_dihedral_reference(points);
    PHX_CHECK(geometry::minimum_dihedral_degrees(points.data()) == reference);
  }
}
void relocation_metric_cache_is_bitwise_exact() {
  constexpr std::array<std::array<double, 12>, 4> samples{
      {{0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.86602540378443864676, 0.0, 0.5, 0.28867513459481288225,
        0.81649658092772603273},
       {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.1, 1.2, 0.0, 0.31, 0.27, 0.83},
       {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.2, 0.3, 1.0e-10},
       {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.5, 0.0}}};
  const auto same_bits = [](double first, double second) {
    return std::bit_cast<std::uint64_t>(first) == std::bit_cast<std::uint64_t>(second);
  };
  for (const auto& sample : samples) {
    std::array<const double*, 4> base_points{};
    for (int corner = 0; corner < 4; ++corner) {
      base_points[static_cast<std::size_t>(corner)] =
          sample.data() + 3 * static_cast<std::size_t>(corner);
    }
    for (std::int32_t moved = 0; moved < 4; ++moved) {
      geometry::RelocationMetricCache cache;
      if (!geometry::prepare_relocation_metric_cache(base_points.data(), moved, cache)) {
        PHX_CHECK(false);
        continue;
      }
      std::array<std::array<double, 3>, 5> candidate_sites{};
      for (int axis = 0; axis < 3; ++axis) {
        const double original = base_points[moved][axis];
        candidate_sites[0][static_cast<std::size_t>(axis)] = original;
        candidate_sites[1][static_cast<std::size_t>(axis)] = original + (axis + 1) * 0.037;
        for (int corner = 0; corner < 4; ++corner) {
          if (corner == moved) continue;
          candidate_sites[2][static_cast<std::size_t>(axis)] += base_points[corner][axis] / 3.0;
        }
        candidate_sites[3][static_cast<std::size_t>(axis)] = base_points[(moved + 1) % 4][axis];
      }
      candidate_sites[4][0] = std::numeric_limits<double>::quiet_NaN();
      for (const auto& candidate : candidate_sites) {
        std::array<const double*, 4> points = base_points;
        points[static_cast<std::size_t>(moved)] = candidate.data();

        geometry::TetrahedronShape reference_shape;
        const bool reference_shape_valid =
            geometry::tetrahedron_shape(points.data(), reference_shape);
        geometry::TetrahedronShape cached_shape;
        const bool cached_shape_valid =
            geometry::relocation_tetrahedron_shape(points.data(), cache, cached_shape);
        PHX_CHECK(cached_shape_valid == reference_shape_valid);
        if (cached_shape_valid && reference_shape_valid) {
          PHX_CHECK(same_bits(cached_shape.radius_edge_ratio, reference_shape.radius_edge_ratio));
          PHX_CHECK(same_bits(cached_shape.circumradius, reference_shape.circumradius));
        }
        PHX_CHECK(same_bits(geometry::relocation_minimum_dihedral_degrees(points.data(), cache),
                            geometry::minimum_dihedral_degrees(points.data())));
        PHX_CHECK(same_bits(geometry::relocation_relative_determinant(points.data(), cache),
                            geometry::relative_determinant(points.data())));
      }
    }
  }
}

void hexagonal_ring_reconnects_and_is_slot_invariant() {
  constexpr std::array<double, 6> radii{1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
  const ImprovementFixture fixture = make_bipyramid_fixture(radii, 1.5);
  const std::vector<std::int32_t> regions(fixture.cells.size(), 7);
  const std::vector<std::int8_t> protected_vertices(fixture.points.size() / 3, 1);
  const std::vector<std::uint64_t> vertex_ids = sequential_ids(fixture.points.size() / 3);
  const std::vector<std::uint64_t> cell_ids = sequential_ids(fixture.cells.size());
  const std::vector<std::uint64_t> facet_ids = sequential_ids(fixture.faces.size());
  std::vector<std::uint64_t> permuted_vertices = vertex_ids;
  std::vector<std::uint64_t> permuted_cells = cell_ids;
  std::vector<std::uint64_t> permuted_facets = facet_ids;
  std::reverse(permuted_vertices.begin(), permuted_vertices.end());
  std::reverse(permuted_cells.begin(), permuted_cells.end());
  std::reverse(permuted_facets.begin(), permuted_facets.end());

  TetMesh first_mesh(BoundaryPolicy::kConforming);
  TetMesh second_mesh(BoundaryPolicy::kConforming);
  PHX_CHECK(build_improvement_mesh(first_mesh, fixture, regions, vertex_ids, cell_ids, facet_ids,
                                   protected_vertices) == PHX_MC_OK);
  PHX_CHECK(build_improvement_mesh(second_mesh, fixture, regions, permuted_vertices, permuted_cells,
                                   permuted_facets, protected_vertices) == PHX_MC_OK);
  TetMeshSnapshot first_before;
  TetMeshSnapshot second_before;
  PHX_CHECK(first_mesh.snapshot(first_before) == TetEditStatus::kApplied);
  PHX_CHECK(second_mesh.snapshot(second_before) == TetEditStatus::kApplied);
  PHX_CHECK(same_logical_snapshot(first_before, second_before));

  std::int64_t first_inserted = 0;
  std::int64_t first_collapsed = 0;
  std::int64_t first_relocated = 0;
  std::int64_t first_unmet = 0;
  std::int64_t second_inserted = 0;
  std::int64_t second_collapsed = 0;
  std::int64_t second_relocated = 0;
  std::int64_t second_unmet = 0;
  std::uint64_t peak = 0, large = 0;
  PHX_CHECK(edge_ring_workspace_bytes(512, large) && large > 44'477'440ULL * 16);
  PHX_CHECK(!edge_ring_workspace_bytes(std::numeric_limits<std::size_t>::max(), large));
  TetQualityRequest request{1.5, 10.0, 1.0e-12};
  request.required_ring_workspace_bytes = &peak;
  const std::int32_t first_status = improve_mesh(first_mesh, request, {}, first_inserted,
                                                 first_collapsed, first_relocated, first_unmet);
  PHX_CHECK(peak > 0);
  TetMesh short_mesh(BoundaryPolicy::kConforming);
  PHX_CHECK(build_improvement_mesh(short_mesh, fixture, regions, vertex_ids, cell_ids, facet_ids,
                                   protected_vertices) == PHX_MC_OK);
  const auto admitted_peak = peak;
  request.max_ring_workspace_bytes = admitted_peak - 1;
  peak = 0;
  PHX_CHECK(improve_mesh(short_mesh, request, {}, second_inserted, second_collapsed,
                         second_relocated, second_unmet) == PHX_MC_CAPACITY_EXCEEDED);
  PHX_CHECK(peak == admitted_peak);
  TetMeshSnapshot refused;
  PHX_CHECK(short_mesh.snapshot(refused) == TetEditStatus::kApplied);
  PHX_CHECK(same_source_banks(first_before, refused));
  request.max_ring_workspace_bytes = peak;
  const std::int32_t second_status = improve_mesh(second_mesh, request, {}, second_inserted,
                                                  second_collapsed, second_relocated, second_unmet);
  PHX_CHECK(first_status == PHX_MC_OK && second_status == PHX_MC_OK);
  PHX_CHECK(first_unmet == 0 && second_unmet == 0);
  PHX_CHECK(first_collapsed == 0 && second_collapsed == 0);
  PHX_CHECK(first_relocated == 0 && second_relocated == 0);

  TetMeshSnapshot first_after;
  TetMeshSnapshot second_after;
  PHX_CHECK(first_mesh.snapshot(first_after) == TetEditStatus::kApplied);
  PHX_CHECK(second_mesh.snapshot(second_after) == TetEditStatus::kApplied);
  PHX_CHECK(same_logical_snapshot(first_after, second_after));
  PHX_CHECK(first_after.generation > first_before.generation);
  PHX_CHECK(first_after.cells.size() == 8 && first_after.vertices.size() == 8);
  PHX_CHECK(first_after.constrained_facets.size() == 12);
  PHX_CHECK(same_source_banks(first_before, first_after));
  // The ring's axis (6, 7) is removed; flips over the cells' faces and
  // valence-3/4 edges are tried before the closed-ring removal, so the
  // reconnection may take several edits.
  for (const TetSnapshotCell& cell : first_after.cells) {
    PHX_CHECK(cell.region == 7);
    PHX_CHECK(std::find(cell.vertices.begin(), cell.vertices.end(), 6) == cell.vertices.end() ||
              std::find(cell.vertices.begin(), cell.vertices.end(), 7) == cell.vertices.end());
  }
  double minimum_angle = 0.0;
  double minimum_determinant = 0.0;
  double maximum_radius_edge = 0.0;
  PHX_CHECK(minimum_quality(first_mesh, first_after, minimum_angle, minimum_determinant,
                            maximum_radius_edge));
  PHX_CHECK(minimum_angle >= 10.0 && maximum_radius_edge <= 1.5);
  PHX_CHECK(minimum_determinant > 1.0e-12);
}

void concave_ring_uses_only_oriented_dp_cavities() {
  constexpr std::array<double, 5> radii{0.11529319288025494, 1.4369737537733915, 0.130614163275431,
                                        0.9198292292368534, 1.1186118593318968};
  const ImprovementFixture fixture = make_bipyramid_fixture(radii, 1.5);
  const std::vector<std::int32_t> regions(fixture.cells.size(), 3);
  const std::vector<std::int8_t> protected_vertices(fixture.points.size() / 3, 1);
  const std::vector<std::uint64_t> vertex_ids = sequential_ids(fixture.points.size() / 3);
  const std::vector<std::uint64_t> cell_ids = sequential_ids(fixture.cells.size());
  const std::vector<std::uint64_t> facet_ids = sequential_ids(fixture.faces.size());
  TetMesh mesh(BoundaryPolicy::kConforming);
  PHX_CHECK(build_improvement_mesh(mesh, fixture, regions, vertex_ids, cell_ids, facet_ids,
                                   protected_vertices) == PHX_MC_OK);
  TetMeshSnapshot before;
  PHX_CHECK(mesh.snapshot(before) == TetEditStatus::kApplied);

  std::int64_t inserted = 0;
  std::int64_t collapsed = 0;
  std::int64_t relocated = 0;
  std::int64_t unmet = 0;
  const std::int32_t status = improve_mesh(mesh, TetQualityRequest{5.0, 10.0, 1.0e-12}, {},
                                           inserted, collapsed, relocated, unmet);
  PHX_CHECK(status == PHX_MC_OK);
  PHX_CHECK(inserted == 0 && collapsed == 0 && relocated == 0 && unmet == 0);
  TetMeshSnapshot after;
  PHX_CHECK(mesh.snapshot(after) == TetEditStatus::kApplied);
  PHX_CHECK(after.generation > before.generation);
  PHX_CHECK(after.cells.size() == 6 && after.vertices.size() == 7);
  PHX_CHECK(after.constrained_facets.size() == 10);
  PHX_CHECK(same_source_banks(before, after));
  std::size_t five_ring_replacements = 0;
  for (const TetSnapshotCell& cell : after.cells) {
    PHX_CHECK(cell.region == 3);
    if (cell.edit_kind == static_cast<std::int32_t>(TetEditKind::kRingReconnect) &&
        cell.ancestor_cell_ids.size() == 5) {
      ++five_ring_replacements;
    }
  }
  PHX_CHECK(five_ring_replacements == 6);
  double minimum_angle = 0.0;
  double minimum_determinant = 0.0;
  double maximum_radius_edge = 0.0;
  PHX_CHECK(minimum_quality(mesh, after, minimum_angle, minimum_determinant, maximum_radius_edge));
  PHX_CHECK(minimum_angle >= 10.0 && maximum_radius_edge <= 5.0);
  PHX_CHECK(minimum_determinant > 1.0e-12);
}

void mixed_region_high_ring_refuses_transaction() {
  constexpr std::array<double, 6> radii{1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
  const ImprovementFixture fixture = make_bipyramid_fixture(radii, 1.5);
  const std::array<std::int32_t, 6> regions{0, 1, 2, 3, 4, 5};
  const std::vector<std::int8_t> protected_vertices(fixture.points.size() / 3, 1);
  const std::vector<std::uint64_t> vertex_ids = sequential_ids(fixture.points.size() / 3);
  const std::vector<std::uint64_t> cell_ids = sequential_ids(fixture.cells.size());
  const std::vector<std::uint64_t> facet_ids = sequential_ids(fixture.faces.size());
  TetMesh mesh(BoundaryPolicy::kConforming);
  PHX_CHECK(build_improvement_mesh(mesh, fixture, regions, vertex_ids, cell_ids, facet_ids,
                                   protected_vertices) == PHX_MC_OK);
  TetMeshSnapshot before;
  PHX_CHECK(mesh.snapshot(before) == TetEditStatus::kApplied);

  std::int64_t inserted = 0;
  std::int64_t collapsed = 0;
  std::int64_t relocated = 0;
  std::int64_t unmet = 0;
  const std::int32_t status = improve_mesh(mesh, TetQualityRequest{1.5, 10.0, 1.0e-12}, {},
                                           inserted, collapsed, relocated, unmet);
  PHX_CHECK(status == PHX_MC_UNRESOLVED && unmet > 0);
  PHX_CHECK(inserted == 0 && collapsed == 0 && relocated == 0);
  TetMeshSnapshot after;
  PHX_CHECK(mesh.snapshot(after) == TetEditStatus::kApplied);
  PHX_CHECK(same_mesh_state(before, after));
}

void interior_collapse_is_slot_order_invariant() {
  const ImprovementFixture fixture = make_interior_collapse_fixture();
  const std::vector<std::int32_t> regions(fixture.cells.size(), 1);
  std::vector<std::int8_t> protected_vertices(fixture.points.size() / 3, 1);
  protected_vertices[0] = 0;
  protected_vertices[1] = 0;
  const std::vector<std::uint64_t> vertex_ids = sequential_ids(fixture.points.size() / 3);
  const std::vector<std::uint64_t> cell_ids = sequential_ids(fixture.cells.size());
  const std::vector<std::uint64_t> facet_ids = sequential_ids(fixture.faces.size());
  std::vector<std::uint64_t> permuted_vertices = vertex_ids;
  std::vector<std::uint64_t> permuted_cells = cell_ids;
  std::vector<std::uint64_t> permuted_facets = facet_ids;
  std::reverse(permuted_vertices.begin(), permuted_vertices.end());
  std::reverse(permuted_cells.begin(), permuted_cells.end());
  std::reverse(permuted_facets.begin(), permuted_facets.end());

  TetMesh first_mesh(BoundaryPolicy::kConforming);
  TetMesh second_mesh(BoundaryPolicy::kConforming);
  PHX_CHECK(build_improvement_mesh(first_mesh, fixture, regions, vertex_ids, cell_ids, facet_ids,
                                   protected_vertices) == PHX_MC_OK);
  PHX_CHECK(build_improvement_mesh(second_mesh, fixture, regions, permuted_vertices, permuted_cells,
                                   permuted_facets, protected_vertices) == PHX_MC_OK);
  TetMeshSnapshot first_before;
  TetMeshSnapshot second_before;
  PHX_CHECK(first_mesh.snapshot(first_before) == TetEditStatus::kApplied);
  PHX_CHECK(second_mesh.snapshot(second_before) == TetEditStatus::kApplied);
  PHX_CHECK(same_logical_snapshot(first_before, second_before));

  std::int64_t first_inserted = 0;
  std::int64_t first_collapsed = 0;
  std::int64_t first_relocated = 0;
  std::int64_t first_unmet = 0;
  std::int64_t second_inserted = 0;
  std::int64_t second_collapsed = 0;
  std::int64_t second_relocated = 0;
  std::int64_t second_unmet = 0;
  const TetQualityRequest request{2.0, 10.0, 1.0e-12};
  const std::int32_t first_status = improve_mesh(first_mesh, request, {}, first_inserted,
                                                 first_collapsed, first_relocated, first_unmet);
  const std::int32_t second_status = improve_mesh(second_mesh, request, {}, second_inserted,
                                                  second_collapsed, second_relocated, second_unmet);
  PHX_CHECK(first_status == second_status);
  PHX_CHECK(first_collapsed > 0 && second_collapsed > 0);
  PHX_CHECK(first_unmet == second_unmet);
  TetMeshSnapshot first_after;
  TetMeshSnapshot second_after;
  PHX_CHECK(first_mesh.snapshot(first_after) == TetEditStatus::kApplied);
  PHX_CHECK(second_mesh.snapshot(second_after) == TetEditStatus::kApplied);
  PHX_CHECK(same_logical_snapshot(first_after, second_after));
  PHX_CHECK(first_after.generation > first_before.generation);
  PHX_CHECK(first_inserted == second_inserted);
  PHX_CHECK(first_after.vertices.size() + static_cast<std::size_t>(first_collapsed) ==
            first_before.vertices.size() + static_cast<std::size_t>(first_inserted));
  PHX_CHECK(same_source_banks(first_before, first_after));
}

double cell_circumradius(const TetMesh& mesh, const TetSnapshotCell& cell) {
  std::array<const double*, 4> points{};
  for (std::size_t corner = 0; corner < 4; ++corner) {
    points[corner] = mesh.point(mesh.vertex_slot(cell.vertices[corner]));
  }
  geometry::TetrahedronShape shape;
  return geometry::tetrahedron_shape(points.data(), shape)
             ? shape.circumradius
             : std::numeric_limits<double>::infinity();
}

// IDs of the cells whose circumradius exceeds the mean of their corners'
// targets (vertices without a target leave a cell unconstrained).
std::set<std::uint64_t> size_violations(const TetMesh& mesh, const TetMeshSnapshot& snapshot,
                                        const std::unordered_map<std::uint64_t, double>& sizes) {
  std::set<std::uint64_t> violating;
  for (const TetSnapshotCell& cell : snapshot.cells) {
    std::array<double, 4> corner_sizes{};
    for (std::size_t corner = 0; corner < 4; ++corner) {
      const auto found = sizes.find(cell.vertices[corner]);
      corner_sizes[corner] = found == sizes.end() ? 0.0 : found->second;
    }
    if (cell_circumradius(mesh, cell) > cell_size_target(corner_sizes)) {
      violating.insert(cell.id);
    }
  }
  return violating;
}

std::set<std::uint64_t> cell_ids_of(const TetMeshSnapshot& snapshot) {
  std::set<std::uint64_t> ids;
  for (const TetSnapshotCell& cell : snapshot.cells)
    ids.insert(cell.id);
  return ids;
}

// Largest circumradius over the mean of the corners' targets (cells with an
// unconstrained corner count 0).
double maximum_size_excess(const TetMesh& mesh, const TetMeshSnapshot& snapshot,
                           const std::unordered_map<std::uint64_t, double>& sizes) {
  double largest = 0.0;
  for (const TetSnapshotCell& cell : snapshot.cells) {
    std::array<double, 4> corner_sizes{};
    for (std::size_t corner = 0; corner < 4; ++corner) {
      const auto found = sizes.find(cell.vertices[corner]);
      corner_sizes[corner] = found == sizes.end() ? 0.0 : found->second;
    }
    const double target = cell_size_target(corner_sizes);
    if (std::isfinite(target)) largest = std::max(largest, cell_circumradius(mesh, cell) / target);
  }
  return largest;
}

// Uniform-size refinement of a Kuhn grid (no degenerate cells), then
// improvement toward a 40-degree dihedral target. The target size is fine
// enough that the refined mesh holds short edges improvement collapses.
// Without the size field, improvement's edits create cells beyond the
// refinement's targets. With refinement's retained field as a gate, no
// accepted edit (each collapse included) creates a cell whose size excess
// exceeds the largest excess among the cells it removed, or 1 where they
// were all within target: the mesh's largest excess never grows, the size
// field is not one of improvement's unmet criteria, and the field holds
// exactly the live vertices (collapsed ones erased, inserted ones
// interpolated).
void improvement_respects_refinement_size_field() {
  constexpr double kSize = 0.25;
  const TetQualityRequest request{2.0, 40.0, 1.0e-12};
  const ImprovementFixture fixture = make_kuhn_grid_fixture(3);
  const std::vector<std::int32_t> regions(fixture.cells.size(), 1);
  const std::vector<std::int8_t> protected_vertices(fixture.points.size() / 3, 1);
  const auto refine_grid = [&](TetMesh& mesh, TetMeshSnapshot& state) {
    if (build_improvement_mesh(mesh, fixture, regions, sequential_ids(fixture.points.size() / 3),
                               sequential_ids(fixture.cells.size()),
                               sequential_ids(fixture.faces.size()),
                               protected_vertices) != PHX_MC_OK) {
      return false;
    }
    const std::vector<double> sizes(fixture.points.size() / 3, kSize);
    std::int64_t inserted = 0;
    std::int64_t unmet = 0;
    const std::int32_t status = refine_mesh(mesh, 2.0, sizes, inserted, unmet);
    PHX_CHECK(status == PHX_MC_OK || status == PHX_MC_UNRESOLVED);
    PHX_CHECK(inserted > 0);
    PHX_CHECK(mesh.snapshot(state) == TetEditStatus::kApplied);
    return status == PHX_MC_OK || status == PHX_MC_UNRESOLVED;
  };
  TetMesh unconstrained(BoundaryPolicy::kConforming);
  TetMesh sized(BoundaryPolicy::kConforming);
  TetMeshSnapshot unconstrained_before;
  TetMeshSnapshot before;
  if (!refine_grid(unconstrained, unconstrained_before) || !refine_grid(sized, before)) return;
  // A rejected public transaction copies the state first. Its rollback must
  // preserve every exported live cell's ordered ancestry, including siblings
  // created by the same native cavity insertion.
  PHX_CHECK(std::any_of(before.cells.begin(), before.cells.end(), [](const TetSnapshotCell& cell) {
    return !cell.ancestor_cell_ids.empty();
  }));
  TetEdit invalid;
  invalid.kind = TetEditKind::kRefineCell;
  invalid.removed_cell_ids.push_back(std::numeric_limits<std::uint64_t>::max());
  TetEditBatch rejected{
      sized.generation(), sized.source_revision(), sized.frame_id(),      sized.identity_bound(),
      {invalid},          sized.source_id(),       sized.source_map_id(), sized.periodic_identity(),
      std::nullopt};
  std::vector<TetEditResult> rejected_results;
  PHX_CHECK(sized.apply_edit_batch(rejected, rejected_results) != TetEditStatus::kApplied);
  TetMeshSnapshot after_rejection;
  PHX_CHECK(sized.snapshot(after_rejection) == TetEditStatus::kApplied);
  PHX_CHECK(same_mesh_state(before, after_rejection));
  const std::unordered_map<std::uint64_t, double> field = sized.vertex_sizes();
  PHX_CHECK(field.size() == before.vertices.size());
  const double excess_before = maximum_size_excess(sized, before, field);

  std::int64_t inserted = 0;
  std::int64_t collapsed = 0;
  std::int64_t relocated = 0;
  std::int64_t unmet = 0;
  // Zero targets replace the retained field by none.
  const std::vector<double> no_sizes(unconstrained_before.vertices.size(), 0.0);
  improve_mesh(unconstrained, request, no_sizes, inserted, collapsed, relocated, unmet);
  PHX_CHECK(unconstrained.vertex_sizes().empty());
  TetMeshSnapshot unconstrained_after;
  PHX_CHECK(unconstrained.snapshot(unconstrained_after) == TetEditStatus::kApplied);
  const std::set<std::uint64_t> unconstrained_original = cell_ids_of(unconstrained_before);
  const std::set<std::uint64_t> unconstrained_violating =
      size_violations(unconstrained, unconstrained_after, field);
  PHX_CHECK(std::any_of(unconstrained_violating.begin(), unconstrained_violating.end(),
                        [&](std::uint64_t id) { return !unconstrained_original.contains(id); }));

  const std::int32_t status =
      improve_mesh(sized, request, {}, inserted, collapsed, relocated, unmet);
  PHX_CHECK(status == PHX_MC_OK || status == PHX_MC_UNRESOLVED);
  TetMeshSnapshot after;
  PHX_CHECK(sized.snapshot(after) == TetEditStatus::kApplied);
  PHX_CHECK(collapsed > 0);
  PHX_CHECK(after.vertices.size() + static_cast<std::size_t>(collapsed) ==
            before.vertices.size() + static_cast<std::size_t>(inserted));
  const std::unordered_map<std::uint64_t, double> retained = sized.vertex_sizes();
  PHX_CHECK(retained.size() == after.vertices.size());
  for (const TetSnapshotVertex& vertex : after.vertices) {
    const auto found = retained.find(vertex.id);
    PHX_CHECK(found != retained.end() && found->second > 0.0);
  }
  const std::set<std::uint64_t> original = cell_ids_of(before);
  const std::set<std::uint64_t> violating = size_violations(sized, after, sized.vertex_sizes());
  PHX_CHECK(std::none_of(
      sized.unmet_records().begin(), sized.unmet_records().end(),
      [](const TetUnmetRecord& record) { return record.criterion == PHX_MC_TET_UNMET_SIZE; }));
  PHX_CHECK(maximum_size_excess(sized, after, sized.vertex_sizes()) <=
            std::max(1.0, excess_before));
  if (excess_before <= 1.0) {
    for (std::uint64_t id : violating)
      PHX_CHECK(original.contains(id));
  }

  // A size count other than the vertex count is refused before any edit.
  const std::vector<double> wrong_count(after.vertices.size() + 1, kSize);
  PHX_CHECK(improve_mesh(sized, request, wrong_count, inserted, collapsed, relocated, unmet) ==
            PHX_MC_INVALID_ARGUMENT);
}

// Regular hexagonal bipyramid (hexagonal_ring_reconnects_and_is_slot_invariant)
// whose six ring cells have circumradius 1.665 and whose eight reconnected
// cells have 1.083. With every target 0.5 (cells refinement left beyond size,
// as at a fixed boundary) the reconnection lowers the largest size excess from
// 3.33 to 2.17, so the size field must not block it: requiring every created
// cell within target would leave the radius-edge target unmet. With apex
// targets 3.5 and ring targets 0.1 the ring cells are within target (excess
// 0.925) and the reconnected cells would not be (1.14), so the reconnection is
// refused and no edit may create a cell beyond its target.
void size_excess_is_bounded_by_the_removed_cells() {
  constexpr std::array<double, 6> radii{1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
  const ImprovementFixture fixture = make_bipyramid_fixture(radii, 1.5);
  const std::vector<std::int32_t> regions(fixture.cells.size(), 7);
  const std::vector<std::int8_t> protected_vertices(fixture.points.size() / 3, 1);
  const TetQualityRequest request{1.5, 10.0, 1.0e-12};
  const auto improved = [&](std::span<const double> sizes, TetMesh& mesh, TetMeshSnapshot& before,
                            TetMeshSnapshot& after, std::int64_t& inserted) {
    PHX_CHECK(build_improvement_mesh(
                  mesh, fixture, regions, sequential_ids(fixture.points.size() / 3),
                  sequential_ids(fixture.cells.size()), sequential_ids(fixture.faces.size()),
                  protected_vertices) == PHX_MC_OK);
    PHX_CHECK(mesh.snapshot(before) == TetEditStatus::kApplied);
    std::int64_t collapsed = 0;
    std::int64_t relocated = 0;
    std::int64_t unmet = 0;
    const std::int32_t status =
        improve_mesh(mesh, request, sizes, inserted, collapsed, relocated, unmet);
    PHX_CHECK(mesh.snapshot(after) == TetEditStatus::kApplied);
    return status;
  };

  const std::vector<double> small(fixture.points.size() / 3, 0.5);
  TetMesh beyond(BoundaryPolicy::kConforming);
  TetMeshSnapshot beyond_before;
  TetMeshSnapshot beyond_after;
  std::int64_t inserted = 0;
  PHX_CHECK(improved(small, beyond, beyond_before, beyond_after, inserted) == PHX_MC_OK);
  PHX_CHECK(inserted == 0 && beyond.unmet_records().empty());
  PHX_CHECK(beyond_after.cells.size() == 8);
  for (const TetSnapshotCell& cell : beyond_after.cells) {
    PHX_CHECK(cell.edit_kind == static_cast<std::int32_t>(TetEditKind::kRingReconnect) &&
              cell.ancestor_cell_ids.size() == 6);
  }
  const double excess_before = maximum_size_excess(beyond, beyond_before, beyond.vertex_sizes());
  const double excess_after = maximum_size_excess(beyond, beyond_after, beyond.vertex_sizes());
  PHX_CHECK(excess_before > 3.3 && excess_after < 2.2);

  std::vector<double> graded(fixture.points.size() / 3, 0.1);
  graded[6] = 3.5;
  graded[7] = 3.5;
  TetMesh within(BoundaryPolicy::kConforming);
  TetMeshSnapshot within_before;
  TetMeshSnapshot within_after;
  const std::int32_t status = improved(graded, within, within_before, within_after, inserted);
  PHX_CHECK(status == PHX_MC_OK || status == PHX_MC_UNRESOLVED);
  PHX_CHECK(maximum_size_excess(within, within_before, within.vertex_sizes()) < 1.0);
  PHX_CHECK(size_violations(within, within_after, within.vertex_sizes()).empty());
  PHX_CHECK(std::none_of(
      within_after.cells.begin(), within_after.cells.end(), [](const TetSnapshotCell& cell) {
        return cell.edit_kind == static_cast<std::int32_t>(TetEditKind::kRingReconnect) &&
               cell.ancestor_cell_ids.size() == 6;
      }));
}

// The open-sheet surface-envelope fill's flat boundary cell 36 with its vertex
// neighborhood, every neighborhood boundary face fixed. All four vertices of
// cell 36 lie on the boundary: its two constrained faces split a planar quad
// along one diagonal (relative determinant 3e-18, below the floor). No flip
// removes it (a 2-3 flip across either free face inverts a cell; the free
// diagonal's ring admits no positive retriangulation), and no circumsphere
// cavity contains it. Improvement cones the free diagonal's ring to a new
// vertex in the ring's kernel, leaving every constrained face unchanged.
void flat_fixed_boundary_cell_is_removed_by_edge_ring_insertion() {
  const ImprovementFixture fixture = make_improvement_fixture(
      {
          0.44011206699436917,
          -0.5598879330056308,
          1.4401120669943692,
          0.5,
          -0.5598879330056308,
          1.4401120669943692,
          0.5,
          -0.5,
          1.4856216945963086,
          0.48517255943731424,
          -0.5,
          1.4851725594373142,
          0.5,
          0.0,
          -1.5,
          0.5,
          -0.46675703883172637,
          1.5,
          0.5,
          0.5,
          -1.5,
          0.7569606111861371,
          -0.7430393888138629,
          1.2569606111861371,
          1.0,
          -0.7430393888138629,
          1.2569606111861371,
          1.0,
          -0.5,
          1.4123969101139031,
          0.9146627395731626,
          -0.5,
          1.4146627395731626,
          1.0,
          0.0,
          -1.5,
          1.0,
          -0.23749940761837696,
          1.5,
          0.568598599279218,
          -0.4314014007207821,
          1.5,
          1.0,
          0.0,
          1.5780702305136904,
          1.0,
          0.5,
          -1.5,
          1.0,
          0.07807023051369055,
          1.5780702305136907,
          1.0,
          0.5640125294550565,
          1.5640125294550564,
          1.5,
          0.0,
          1.5,
          1.0640125294550564,
          0.0,
          1.5640125294550564,
          1.0640125294550564,
          0.06401252945505649,
          1.5640125294550564,
          1.0640125294550564,
          0.5,
          1.5640125294550564,
          0.5851601170093286,
          -0.41212321711584954,
          1.496293489041569,
          0.5618745832793427,
          -0.4326870314810322,
          1.4950254623291968,
          0.9777912142198449,
          -0.11009958854882688,
          1.5405011320116455,
          0.6703701649529694,
          -0.3076509855964113,
          1.5264910125520297,
          0.6882553723807956,
          -0.3116726451333993,
          1.5215201702457495,
          0.8523238612823357,
          -0.14144025019750003,
          1.5536682768385985,
          0.8483124761028479,
          -0.151686135956724,
          1.550616925028433,
      },
      {
          {12, 20, 17, 16}, {4, 11, 12, 7},   {21, 17, 15, 12}, {12, 9, 8, 18},   {19, 18, 12, 20},
          {6, 4, 15, 12},   {28, 12, 24, 14}, {17, 24, 6, 12},  {8, 12, 7, 9},    {1, 5, 13, 0},
          {28, 10, 7, 12},  {10, 13, 12, 26}, {28, 26, 10, 12}, {22, 10, 13, 7},  {26, 25, 22, 13},
          {27, 25, 26, 13}, {13, 26, 10, 22}, {1, 5, 2, 13},    {3, 5, 2, 1},     {0, 2, 1, 3},
          {12, 11, 18, 8},  {7, 10, 26, 22},  {8, 11, 7, 12},   {12, 24, 16, 17}, {20, 16, 12, 24},
          {17, 6, 15, 12},  {20, 21, 15, 12}, {17, 21, 20, 12}, {13, 7, 1, 22},   {11, 12, 18, 20},
          {14, 13, 5, 28},  {10, 13, 7, 1},   {2, 1, 13, 10},   {20, 12, 15, 11}, {11, 4, 12, 15},
          {12, 14, 28, 13}, {13, 10, 12, 2},  {12, 10, 7, 9},   {5, 27, 28, 13},  {13, 25, 5, 27},
          {13, 22, 1, 23},  {13, 22, 23, 5},  {1, 0, 13, 23},   {0, 5, 13, 23},   {19, 20, 12, 24},
          {19, 12, 14, 24}, {28, 27, 26, 13}, {28, 26, 7, 10},  {28, 24, 12, 7},  {4, 6, 24, 12},
          {12, 28, 26, 13}, {5, 22, 25, 13},  {24, 7, 4, 12},
      });
  PHX_CHECK(fixture.cells.size() == 53);
  if (fixture.cells.size() != 53) return;
  constexpr std::uint64_t kFlatCell = 36;
  const std::vector<std::int32_t> regions(fixture.cells.size(), 0);
  const std::vector<std::int8_t> protected_vertices(fixture.points.size() / 3, 1);
  TetMesh mesh(BoundaryPolicy::kFixed);
  PHX_CHECK(build_improvement_mesh(
                mesh, fixture, regions, sequential_ids(fixture.points.size() / 3),
                sequential_ids(fixture.cells.size()), sequential_ids(fixture.faces.size()),
                protected_vertices) == PHX_MC_OK);
  TetMeshSnapshot before;
  PHX_CHECK(mesh.snapshot(before) == TetEditStatus::kApplied);
  {
    std::array<const double*, 4> points{};
    for (std::size_t corner = 0; corner < 4; ++corner) {
      points[corner] = mesh.point(mesh.vertex_slot(before.cells[kFlatCell].vertices[corner]));
    }
    PHX_CHECK(before.cells[kFlatCell].id == kFlatCell);
    PHX_CHECK(geometry::relative_determinant(points.data()) < 1.0e-12);
  }
  double minimum_angle = 0.0;
  double minimum_determinant = 0.0;
  double maximum_radius_edge = 0.0;

  std::int64_t inserted = 0;
  std::int64_t collapsed = 0;
  std::int64_t relocated = 0;
  std::int64_t unmet = 0;
  const std::int32_t status = improve_mesh(mesh, TetQualityRequest{1.0e6, 0.0, 1.0e-12}, {},
                                           inserted, collapsed, relocated, unmet);
  PHX_CHECK(status == PHX_MC_OK && unmet == 0);
  PHX_CHECK(inserted >= 1 && collapsed == 0 && relocated == 0);
  TetMeshSnapshot after;
  PHX_CHECK(mesh.snapshot(after) == TetEditStatus::kApplied);
  PHX_CHECK(same_source_banks(before, after));
  PHX_CHECK(after.vertices.size() == before.vertices.size() + static_cast<std::size_t>(inserted));
  PHX_CHECK(std::none_of(after.cells.begin(), after.cells.end(),
                         [](const TetSnapshotCell& cell) { return cell.id == kFlatCell; }));
  PHX_CHECK(std::any_of(after.cells.begin(), after.cells.end(), [&](const TetSnapshotCell& cell) {
    return cell.edit_kind == static_cast<std::int32_t>(TetEditKind::kRefineCell) &&
           cell.ancestor_cell_ids.size() >= 3 &&
           std::find(cell.ancestor_cell_ids.begin(), cell.ancestor_cell_ids.end(), kFlatCell) !=
               cell.ancestor_cell_ids.end();
  }));
  PHX_CHECK(minimum_quality(mesh, after, minimum_angle, minimum_determinant, maximum_radius_edge));
  PHX_CHECK(minimum_determinant > 1.0e-12);
}

// The star of interior vertex 670 of the hybrid-concave layer-core fill
// (radius-edge bound 2, dihedral target 10 degrees, size target 0.1 at every
// vertex), every star boundary face fixed and every boundary vertex
// protected, so vertex 0 is the only free vertex. Two star cells miss the
// targets (radius-edge ratio 2.103, minimum dihedral 9.641 degrees). Every
// star cell already exceeds its size target, so the size gate admits no cell
// beyond the star's largest excess, and no point on the segments from the
// vertex to its neighbor centroid or to a constrained-face apex makes
// sufficient progress within that gate: the edit loop converges with both
// cells unmet. The shape pass's compass search relocates the vertex to a
// point where every star cell meets both targets within the gate.
void unmet_star_cells_are_cleared_by_target_meeting_relocation() {
  const ImprovementFixture fixture = make_improvement_fixture(
      {
          0.1103927947521261,  0.550763787437625,    0.7418807544760528,  0.036400000000000016,
          0.34040361158129356, 0.6592319425848331,   0.03640000000000001, 0.6588755379893775,
          0.6588755379893775,  0.038506654339513745, 0.6554360795287418,  0.9635999999999924,
          0.15549244271862098, 0.4972481380118381,   0.5119879787787778,  0.12711382206193117,
          0.7571748414931436,  0.7807971547746697,   0.1793244320434948,  0.5164284080853874,
          0.8852596147585691,  0.2441854018200628,   0.42260768154133804, 0.743355203526505,
          0.19277446254919717, 0.5258213658211804,   0.7723582744991315,  0.14355533536770473,
          0.37061027695578636, 0.8056381699446444,   0.19353328432895028, 0.5761140322930921,
          0.6090021341992539,
      },
      {
          {3, 5, 0, 2},
          {3, 1, 0, 9},
          {8, 6, 0, 7},
          {6, 0, 7, 9},
          {0, 3, 6, 5},
          {3, 6, 9, 0},
          {8, 5, 0, 6},
          {7, 10, 0, 8},
          {10, 9, 7, 0},
          {10, 5, 2, 0},
          {10, 5, 0, 8},
          {2, 1, 0, 3},
          {1, 2, 0, 4},
          {1, 10, 0, 9},
          {10, 1, 0, 4},
          {4, 2, 0, 10},
      });
  PHX_CHECK(fixture.cells.size() == 16 && fixture.faces.size() == 16);
  if (fixture.cells.size() != 16 || fixture.faces.size() != 16) return;
  const std::size_t vertex_count = fixture.points.size() / 3;
  const std::vector<std::int32_t> regions(fixture.cells.size(), 0);
  std::vector<std::int8_t> protected_vertices(vertex_count, 1);
  protected_vertices[0] = 0;
  TetMesh mesh(BoundaryPolicy::kFixed);
  PHX_CHECK(build_improvement_mesh(mesh, fixture, regions, sequential_ids(vertex_count),
                                   sequential_ids(fixture.cells.size()),
                                   sequential_ids(fixture.faces.size()),
                                   protected_vertices) == PHX_MC_OK);
  TetMeshSnapshot before;
  PHX_CHECK(mesh.snapshot(before) == TetEditStatus::kApplied);
  const TetQualityRequest request{2.0, 10.0, 0x1p-35};
  std::vector<TetUnmetRecord> unmet_before;
  PHX_CHECK(evaluate_mesh_quality(mesh, request, unmet_before) == PHX_MC_OK);
  PHX_CHECK(unmet_before.size() == 2);
  PHX_CHECK(std::any_of(unmet_before.begin(), unmet_before.end(), [](const TetUnmetRecord& row) {
    return row.criterion == PHX_MC_TET_UNMET_RADIUS_EDGE && row.value > 2.1;
  }));
  PHX_CHECK(std::any_of(unmet_before.begin(), unmet_before.end(), [](const TetUnmetRecord& row) {
    return row.criterion == PHX_MC_TET_UNMET_DIHEDRAL && row.value < 9.7;
  }));

  const std::vector<double> sizes(vertex_count, 0.1);
  std::int64_t inserted = 0;
  std::int64_t collapsed = 0;
  std::int64_t relocated = 0;
  std::int64_t unmet = 0;
  const std::int32_t status =
      improve_mesh(mesh, request, sizes, inserted, collapsed, relocated, unmet);
  PHX_CHECK(status == PHX_MC_OK && unmet == 0 && mesh.unmet_records().empty());
  PHX_CHECK(inserted == 0 && collapsed == 0 && relocated >= 1);
  TetMeshSnapshot after;
  PHX_CHECK(mesh.snapshot(after) == TetEditStatus::kApplied);
  PHX_CHECK(same_source_banks(before, after));
  PHX_CHECK(after.vertices.size() == before.vertices.size());
  // Only the free vertex moved, and every cell meets both targets.
  for (std::size_t vertex = 1; vertex < vertex_count; ++vertex) {
    const double* point = mesh.point(mesh.vertex_slot(vertex));
    PHX_CHECK(std::equal(point, point + 3, fixture.points.data() + 3 * vertex));
  }
  double minimum_angle = 0.0;
  double minimum_determinant = 0.0;
  double maximum_radius_edge = 0.0;
  PHX_CHECK(minimum_quality(mesh, after, minimum_angle, minimum_determinant, maximum_radius_edge));
  PHX_CHECK(minimum_angle >= 10.0 && maximum_radius_edge <= 2.0);
  PHX_CHECK(minimum_determinant > 0x1p-22);
}

// A flat pole-cap cell of a CAD sphere fill with its vertex neighborhood,
// every neighborhood boundary face fixed. Its four boundary vertices lie on
// two latitude circles: the isosceles latitude trapezoid is cocircular, so
// the cell's circumsphere is finite and its radius-edge ratio meets the bound
// 8 while its relative determinant (2e-16) is below the floor. Such a cell
// scores 0, not its angle/ratio score: scored 1 it tied every replacement,
// so no edit counted as removing it and the vertex phase skipped its star.
void flat_cocircular_cap_cell_scores_below_every_valid_cell() {
  const ImprovementFixture fixture = make_improvement_fixture(
      {
          0.3061862178478972,   -0.17677669529663706,
          -0.35355339059327373, 0.3535533905932738,
          -6.4946704217662e-17, -0.35355339059327373,
          0.2683198181955348,   -0.07189607859875917,
          -0.4157348061512726,  0.2683198181955348,
          0.07189607859875907,  -0.4157348061512726,
          0.2405689676907078,   -0.13889255825490068,
          -0.4157348061512726,  0.23368193619725902,
          0.030764810541427556, -0.44096063217417747,
          0.27778511650980114,  -5.102829806767538e-17,
          -0.4157348061512726,  0.4042071658821823,
          0.08126159373509423,  -0.28286590539180656,
          0.4077465784244585,   -0.0811058372053646,
          -0.2777851165098011,  0.3415063509461097,
          -0.09150635094610962, -0.35355339059327373,
          0.34150635094610976,  0.0915063509461095,
          -0.35355339059327373, 0.20966987109892432,
          -0.04170593042847486, -0.45199464656172167,
          0.4157348061512726,   -7.63692449470952e-17,
          -0.2777851165098011,  0.3617325323737764,
          -0.13614648462031945, -0.31719664208182274,
          0.2177568984230744,   -0.09019786062713801,
          -0.44096063217417747, 0.07932842547846919,
          -0.08474238329962355, -0.09522239684195916,
          0.00471287204436654,  0.0,
          -0.21764892640926448,
      },
      {
          {1, 6, 2, 9},   {9, 0, 4, 2},    {15, 13, 0, 9},  {8, 13, 15, 9}, {7, 1, 12, 15},
          {1, 8, 12, 15}, {10, 1, 7, 15},  {9, 4, 15, 2},   {8, 9, 15, 1},  {0, 4, 15, 9},
          {16, 4, 14, 2}, {15, 4, 16, 2},  {16, 2, 14, 11}, {5, 2, 16, 11}, {5, 6, 16, 2},
          {16, 9, 15, 2}, {6, 9, 16, 2},   {16, 3, 6, 5},   {1, 3, 6, 16},  {1, 9, 16, 6},
          {1, 9, 15, 16}, {10, 16, 1, 15}, {10, 3, 1, 16},
      });
  PHX_CHECK(fixture.cells.size() == 23);
  if (fixture.cells.size() != 23) return;
  constexpr std::uint64_t kFlatCell = 0;
  const std::vector<std::int32_t> regions(fixture.cells.size(), 0);
  const std::vector<std::int8_t> protected_vertices(fixture.points.size() / 3, 1);
  TetMesh mesh(BoundaryPolicy::kFixed);
  PHX_CHECK(build_improvement_mesh(
                mesh, fixture, regions, sequential_ids(fixture.points.size() / 3),
                sequential_ids(fixture.cells.size()), sequential_ids(fixture.faces.size()),
                protected_vertices) == PHX_MC_OK);
  TetMeshSnapshot before;
  PHX_CHECK(mesh.snapshot(before) == TetEditStatus::kApplied);
  {
    std::array<const double*, 4> points{};
    for (std::size_t corner = 0; corner < 4; ++corner) {
      points[corner] = mesh.point(mesh.vertex_slot(before.cells[kFlatCell].vertices[corner]));
    }
    PHX_CHECK(before.cells[kFlatCell].id == kFlatCell);
    PHX_CHECK(geometry::relative_determinant(points.data()) < 1.0e-12);
    geometry::TetrahedronShape shape;
    PHX_CHECK(geometry::tetrahedron_shape(points.data(), shape));
    PHX_CHECK(shape.radius_edge_ratio <= 8.0);
  }
  std::int64_t inserted = 0;
  std::int64_t collapsed = 0;
  std::int64_t relocated = 0;
  std::int64_t unmet = 0;
  const std::int32_t status = improve_mesh(mesh, TetQualityRequest{8.0, 0.0, 1.0e-12}, {}, inserted,
                                           collapsed, relocated, unmet);
  PHX_CHECK(status == PHX_MC_OK && unmet == 0);
  TetMeshSnapshot after;
  PHX_CHECK(mesh.snapshot(after) == TetEditStatus::kApplied);
  PHX_CHECK(same_source_banks(before, after));
  PHX_CHECK(std::none_of(after.cells.begin(), after.cells.end(),
                         [](const TetSnapshotCell& cell) { return cell.id == kFlatCell; }));
  double minimum_angle = 0.0;
  double minimum_determinant = 0.0;
  double maximum_radius_edge = 0.0;
  PHX_CHECK(minimum_quality(mesh, after, minimum_angle, minimum_determinant, maximum_radius_edge));
  PHX_CHECK(minimum_determinant > 1.0e-12);
}

// Positively oriented replacement cell whose cavity-boundary faces carry the
// sources of the matching constrained facets.
TetEditCell sourced_cell(const TetMesh& mesh, const TetMeshSnapshot& snapshot,
                         std::array<std::uint64_t, 4> vertices, std::uint64_t id,
                         std::span<const std::uint64_t> ancestors) {
  std::array<std::int32_t, 4> slots{};
  for (std::size_t corner = 0; corner < 4; ++corner) {
    slots[corner] = mesh.vertex_slot(vertices[corner]);
  }
  if (!mesh.positive(slots.data())) {
    std::swap(vertices[0], vertices[1]);
    std::swap(slots[0], slots[1]);
  }
  TetEditCell cell;
  cell.id = id;
  cell.vertices = vertices;
  cell.region = 7;
  cell.ancestor_cell_ids.assign(ancestors.begin(), ancestors.end());
  for (int corner = 0; corner < 4; ++corner) {
    std::int32_t face[3];
    oriented_facet(slots.data(), corner, face);
    std::array<std::uint64_t, 3> key{mesh.vertex_id(face[0]), mesh.vertex_id(face[1]),
                                     mesh.vertex_id(face[2])};
    std::sort(key.begin(), key.end());
    for (const TetSnapshotFacet& facet : snapshot.constrained_facets) {
      std::array<std::uint64_t, 3> facet_key = facet.vertices;
      std::sort(facet_key.begin(), facet_key.end());
      if (facet_key == key) {
        cell.facet_sources[static_cast<std::size_t>(corner)] = facet.source;
      }
    }
  }
  return cell;
}

bool incidence_matches_mesh(const TetMesh& mesh, const detail::LocalIncidence& incidence) {
  TetMeshSnapshot snapshot;
  if (mesh.snapshot(snapshot) != TetEditStatus::kApplied) return false;
  detail::LocalIncidence rebuilt;
  if (!rebuilt.initialize(mesh)) return false;
  for (const TetSnapshotVertex& vertex : snapshot.vertices) {
    const std::int32_t slot = mesh.vertex_slot(vertex.id);
    const detail::LocalIncidence::Star maintained = incidence.vertex_star(slot);
    const detail::LocalIncidence::Star expected = rebuilt.vertex_star(slot);
    if (!std::equal(maintained.begin(), maintained.end(), expected.begin(), expected.end())) {
      return false;
    }
  }
  return true;
}

void incidence_route_matches_public_scan_after_collapse() {
  const ImprovementFixture fixture = make_interior_collapse_fixture();
  const std::vector<std::int32_t> regions(fixture.cells.size(), 1);
  std::vector<std::int8_t> protected_vertices(fixture.points.size() / 3, 1);
  protected_vertices[0] = 0;
  protected_vertices[1] = 0;
  const std::vector<std::uint64_t> vertex_ids = sequential_ids(fixture.points.size() / 3);
  const std::vector<std::uint64_t> cell_ids = sequential_ids(fixture.cells.size());
  const std::vector<std::uint64_t> facet_ids = sequential_ids(fixture.faces.size());
  TetMesh indexed_mesh(BoundaryPolicy::kConforming);
  TetMesh scanned_mesh(BoundaryPolicy::kConforming);
  PHX_CHECK(build_improvement_mesh(indexed_mesh, fixture, regions, vertex_ids, cell_ids, facet_ids,
                                   protected_vertices) == PHX_MC_OK);
  PHX_CHECK(build_improvement_mesh(scanned_mesh, fixture, regions, vertex_ids, cell_ids, facet_ids,
                                   protected_vertices) == PHX_MC_OK);
  TetMeshSnapshot initial;
  PHX_CHECK(indexed_mesh.snapshot(initial) == TetEditStatus::kApplied);
  detail::LocalIncidence incidence;
  PHX_CHECK(incidence.initialize(indexed_mesh));
  const std::int32_t initial_survivor_slot = indexed_mesh.vertex_slot(1);
  const detail::LocalIncidence::Star stale_star = incidence.vertex_star(initial_survivor_slot);
  std::vector<std::uint64_t> stale_affected_cells;
  for (std::int32_t cell : stale_star) {
    stale_affected_cells.push_back(indexed_mesh.cell_id(cell));
  }

  constexpr std::uint64_t removed_id = 0;
  constexpr std::uint64_t survivor_id = 1;
  const std::int32_t removed_slot = indexed_mesh.vertex_slot(removed_id);
  std::uint64_t next_cell_id = 0;
  for (const TetSnapshotCell& cell : initial.cells) {
    next_cell_id = std::max(next_cell_id, cell.id + 1);
  }
  std::vector<std::uint64_t> removed_cell_ids;
  std::vector<TetEditCell> replacements;
  for (const TetSnapshotCell& cell : initial.cells) {
    const std::int32_t slot = indexed_mesh.cell_slot(cell.id);
    const Tetrahedron& old = indexed_mesh.tet(slot);
    int removed_corner = -1;
    bool contains_survivor = false;
    for (int corner = 0; corner < 4; ++corner) {
      if (indexed_mesh.vertex_id(old.v[corner]) == removed_id) removed_corner = corner;
      if (indexed_mesh.vertex_id(old.v[corner]) == survivor_id) contains_survivor = true;
    }
    if (removed_corner < 0) continue;
    removed_cell_ids.push_back(cell.id);
    if (contains_survivor) continue;

    TetEditCell replacement;
    replacement.id = next_cell_id++;
    replacement.region = indexed_mesh.complex().region(slot);
    replacement.ancestor_cell_ids = {cell.id};
    for (int corner = 0; corner < 4; ++corner) {
      const std::int32_t vertex = old.v[corner];
      replacement.vertices[static_cast<std::size_t>(corner)] =
          vertex == removed_slot ? survivor_id : indexed_mesh.vertex_id(vertex);
      const std::int32_t source = indexed_mesh.complex().constraint(slot, corner);
      if (corner == removed_corner) {
        replacement.facet_sources[static_cast<std::size_t>(corner)] = source;
      } else {
        if (source != kNoConstraint) PHX_CHECK(false);
        replacement.facet_sources[static_cast<std::size_t>(corner)] = kNoConstraint;
      }
    }
    replacements.push_back(std::move(replacement));
  }
  PHX_CHECK(!removed_cell_ids.empty() && !replacements.empty());
  TetEdit collapse;
  collapse.kind = TetEditKind::kCollapse;
  collapse.collapse_pairs.push_back({removed_id, survivor_id});
  collapse.removed_vertex_ids.push_back(removed_id);
  collapse.removed_cell_ids = removed_cell_ids;
  collapse.replacement_cells = replacements;
  // Only the index's current star of the removed vertex proves the cavity.
  PHX_CHECK(incidence.replace_cavity(indexed_mesh, collapse, &stale_star) ==
            TetEditStatus::kRejectedTopology);
  const detail::LocalIncidence::Star removed_star = incidence.vertex_star(removed_slot);
  const TetEditStatus indexed_collapse =
      incidence.replace_cavity(indexed_mesh, collapse, &removed_star);
  const TetEditStatus scanned_collapse =
      scanned_mesh.collapse_vertex(removed_id, survivor_id, removed_cell_ids, replacements, {}, {});
  PHX_CHECK(indexed_collapse == scanned_collapse);
  PHX_CHECK(indexed_collapse == TetEditStatus::kApplied);
  if (indexed_collapse != TetEditStatus::kApplied) return;
  PHX_CHECK(incidence_matches_mesh(indexed_mesh, incidence));
  TetMeshSnapshot after_collapse;
  TetMeshSnapshot scanned_after_collapse;
  PHX_CHECK(indexed_mesh.snapshot(after_collapse) == TetEditStatus::kApplied);
  PHX_CHECK(scanned_mesh.snapshot(scanned_after_collapse) == TetEditStatus::kApplied);
  PHX_CHECK(same_logical_snapshot(after_collapse, scanned_after_collapse));

  const std::int32_t survivor_slot = indexed_mesh.vertex_slot(survivor_id);
  PHX_CHECK(indexed_mesh.live_vertex(survivor_slot));
  const detail::LocalIncidence::Star star = incidence.vertex_star(survivor_slot);
  PHX_CHECK(!star.empty());
  TetEditVertex moved;
  moved.id = survivor_id;
  std::copy_n(indexed_mesh.point(survivor_slot), 3, moved.carrier.begin());
  moved.carrier[0] += 1.0e-6;
  moved.witness = indexed_mesh.witness(survivor_slot);
  moved.protection_radius = indexed_mesh.protection_radius(survivor_slot);
  moved.protected_vertex = indexed_mesh.protected_vertex(survivor_slot);
  const TetEditStatus stale_indexed =
      incidence.relocate(indexed_mesh, std::span(&moved, 1), stale_star);
  const TetEditStatus stale_scanned =
      scanned_mesh.relocate(std::span(&moved, 1), stale_affected_cells);
  PHX_CHECK(stale_indexed == stale_scanned);
  PHX_CHECK(stale_indexed == TetEditStatus::kRejectedTopology);
  TetMeshSnapshot after_stale_refusal;
  TetMeshSnapshot scanned_after_stale_refusal;
  PHX_CHECK(indexed_mesh.snapshot(after_stale_refusal) == TetEditStatus::kApplied);
  PHX_CHECK(scanned_mesh.snapshot(scanned_after_stale_refusal) == TetEditStatus::kApplied);
  PHX_CHECK(same_logical_snapshot(after_stale_refusal, scanned_after_stale_refusal));
  std::vector<std::uint64_t> affected_cells;
  for (std::int32_t cell : star)
    affected_cells.push_back(indexed_mesh.cell_id(cell));
  const TetEditStatus indexed_move = incidence.relocate(indexed_mesh, std::span(&moved, 1), star);
  const TetEditStatus scanned_move = scanned_mesh.relocate(std::span(&moved, 1), affected_cells);
  PHX_CHECK(indexed_move == scanned_move);
  PHX_CHECK(indexed_move == TetEditStatus::kApplied);
  TetMeshSnapshot after_move;
  TetMeshSnapshot scanned_after_move;
  PHX_CHECK(indexed_mesh.snapshot(after_move) == TetEditStatus::kApplied);
  PHX_CHECK(scanned_mesh.snapshot(scanned_after_move) == TetEditStatus::kApplied);
  PHX_CHECK(same_logical_snapshot(after_move, scanned_after_move));

  const auto duplicate_vertex = std::find_if(
      after_move.vertices.begin(), after_move.vertices.end(), [&](const TetSnapshotVertex& vertex) {
        return vertex.id != survivor_id &&
               std::any_of(vertex.carrier.begin(), vertex.carrier.end(),
                           [](double coordinate) { return coordinate == 0.0; });
      });
  PHX_CHECK(duplicate_vertex != after_move.vertices.end());
  if (duplicate_vertex == after_move.vertices.end()) return;
  TetEditVertex duplicate_move = moved;
  duplicate_move.carrier = duplicate_vertex->carrier;
  for (double& coordinate : duplicate_move.carrier) {
    if (coordinate == 0.0) coordinate = -0.0;
  }
  const TetEditStatus indexed_duplicate =
      incidence.relocate(indexed_mesh, std::span(&duplicate_move, 1), star);
  const TetEditStatus scanned_duplicate =
      scanned_mesh.relocate(std::span(&duplicate_move, 1), affected_cells);
  PHX_CHECK(indexed_duplicate == scanned_duplicate);
  PHX_CHECK(indexed_duplicate == TetEditStatus::kInvalidGeometry);
  TetMeshSnapshot after_duplicate;
  TetMeshSnapshot scanned_after_duplicate;
  PHX_CHECK(indexed_mesh.snapshot(after_duplicate) == TetEditStatus::kApplied);
  PHX_CHECK(scanned_mesh.snapshot(scanned_after_duplicate) == TetEditStatus::kApplied);
  PHX_CHECK(same_logical_snapshot(after_duplicate, scanned_after_duplicate));
}

// A collapse that moves its free interior survivor commits star-locally with
// the public batch's verdict and state, on refusal and on success.
void incidence_moved_collapse_matches_public_batch() {
  const ImprovementFixture fixture = make_interior_collapse_fixture();
  const std::vector<std::int32_t> regions(fixture.cells.size(), 1);
  std::vector<std::int8_t> protected_vertices(fixture.points.size() / 3, 1);
  protected_vertices[0] = 0;
  protected_vertices[1] = 0;
  const std::vector<std::uint64_t> vertex_ids = sequential_ids(fixture.points.size() / 3);
  const std::vector<std::uint64_t> cell_ids = sequential_ids(fixture.cells.size());
  const std::vector<std::uint64_t> facet_ids = sequential_ids(fixture.faces.size());
  TetMesh local_mesh(BoundaryPolicy::kConforming);
  TetMesh batch_mesh(BoundaryPolicy::kConforming);
  PHX_CHECK(build_improvement_mesh(local_mesh, fixture, regions, vertex_ids, cell_ids, facet_ids,
                                   protected_vertices) == PHX_MC_OK);
  PHX_CHECK(build_improvement_mesh(batch_mesh, fixture, regions, vertex_ids, cell_ids, facet_ids,
                                   protected_vertices) == PHX_MC_OK);
  detail::LocalIncidence incidence;
  PHX_CHECK(incidence.initialize(local_mesh));
  TetMeshSnapshot initial;
  PHX_CHECK(local_mesh.snapshot(initial) == TetEditStatus::kApplied);

  constexpr std::uint64_t removed_id = 0;
  constexpr std::uint64_t survivor_id = 1;
  const std::int32_t removed = local_mesh.vertex_slot(removed_id);
  const std::int32_t survivor = local_mesh.vertex_slot(survivor_id);
  PHX_CHECK(local_mesh.vertex_dimension(survivor) == 3);
  const detail::LocalIncidence::Star removed_star = incidence.vertex_star(removed);
  const detail::LocalIncidence::Star survivor_star = incidence.vertex_star(survivor);
  const auto holds = [&](std::int32_t slot, std::int32_t vertex) {
    const Tetrahedron& cell = local_mesh.tet(slot);
    return std::find(cell.v, cell.v + 4, vertex) != cell.v + 4;
  };
  std::vector<std::int32_t> cavity(removed_star.begin(), removed_star.end());
  for (std::int32_t slot : survivor_star) {
    if (!holds(slot, removed)) cavity.push_back(slot);
  }
  std::uint64_t next_cell_id = 0;
  for (const TetSnapshotCell& cell : initial.cells)
    next_cell_id = std::max(next_cell_id, cell.id + 1);
  TetEdit collapse;
  collapse.kind = TetEditKind::kCollapse;
  collapse.collapse_pairs.push_back({removed_id, survivor_id});
  collapse.removed_vertex_ids.push_back(removed_id);
  for (std::int32_t slot : cavity) {
    collapse.removed_cell_ids.push_back(local_mesh.cell_id(slot));
    if (holds(slot, removed) && holds(slot, survivor)) continue;
    TetEditCell replacement;
    replacement.id = next_cell_id++;
    replacement.region = local_mesh.complex().region(slot);
    replacement.ancestor_cell_ids = {local_mesh.cell_id(slot)};
    for (int corner = 0; corner < 4; ++corner) {
      const std::int32_t vertex = local_mesh.tet(slot).v[corner];
      replacement.vertices[static_cast<std::size_t>(corner)] =
          vertex == removed ? survivor_id : local_mesh.vertex_id(vertex);
      replacement.facet_sources[static_cast<std::size_t>(corner)] =
          local_mesh.complex().constraint(slot, corner);
    }
    collapse.replacement_cells.push_back(std::move(replacement));
  }
  std::sort(collapse.removed_cell_ids.begin(), collapse.removed_cell_ids.end());
  TetEditVertex moved;
  moved.id = survivor_id;
  moved.witness = local_mesh.witness(survivor);
  moved.edge_witness_supplied = true;
  for (std::size_t axis = 0; axis < 3; ++axis) {
    moved.carrier[axis] =
        local_mesh.point(survivor)[axis] +
        0.25 * (local_mesh.point(removed)[axis] - local_mesh.point(survivor)[axis]);
  }
  const auto batch_status = [&](const TetEdit& operation) {
    TetEditBatch batch{batch_mesh.generation(),
                       batch_mesh.source_revision(),
                       batch_mesh.frame_id(),
                       batch_mesh.identity_bound(),
                       {operation},
                       batch_mesh.source_id(),
                       batch_mesh.source_map_id(),
                       batch_mesh.periodic_identity(),
                       std::nullopt};
    std::vector<TetEditResult> results;
    return batch_mesh.apply_edit_batch(batch, results);
  };
  const auto same_states = [&]() {
    TetMeshSnapshot local_state;
    TetMeshSnapshot batch_state;
    PHX_CHECK(local_mesh.snapshot(local_state) == TetEditStatus::kApplied);
    PHX_CHECK(batch_mesh.snapshot(batch_state) == TetEditStatus::kApplied);
    PHX_CHECK(same_logical_snapshot(local_state, batch_state));
    PHX_CHECK(incidence_matches_mesh(local_mesh, incidence));
  };

  // The survivor's star proves that every cell around the moved point is
  // in the cavity.
  collapse.changed_vertices = {moved};
  PHX_CHECK(incidence.replace_cavity(local_mesh, collapse, &removed_star) ==
            TetEditStatus::kRejectedTopology);
  TetEdit partial = collapse;
  partial.removed_cell_ids.erase(
      std::remove(partial.removed_cell_ids.begin(), partial.removed_cell_ids.end(),
                  local_mesh.cell_id(cavity.back())),
      partial.removed_cell_ids.end());
  PHX_CHECK(incidence.replace_cavity(local_mesh, partial, &removed_star, &survivor_star) ==
            TetEditStatus::kRejectedTopology);

  TetEdit outside = collapse;
  for (double& coordinate : outside.changed_vertices.front().carrier)
    coordinate += 64.0;
  const TetEditStatus local_outside =
      incidence.replace_cavity(local_mesh, outside, &removed_star, &survivor_star);
  PHX_CHECK(local_outside == batch_status(outside));
  PHX_CHECK(local_outside == TetEditStatus::kInvalidGeometry);
  same_states();

  const TetEditStatus local_move =
      incidence.replace_cavity(local_mesh, collapse, &removed_star, &survivor_star);
  PHX_CHECK(local_move == batch_status(collapse));
  PHX_CHECK(local_move == TetEditStatus::kApplied);
  same_states();
  PHX_CHECK(!local_mesh.live_vertex(local_mesh.vertex_slot(removed_id)));
  const double* point = local_mesh.point(local_mesh.vertex_slot(survivor_id));
  PHX_CHECK(std::equal(point, point + 3, moved.carrier.begin()));
}

void cavity_local_reconnection_matches_public_batch() {
  constexpr std::array<double, 6> radii{1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
  const ImprovementFixture fixture = make_bipyramid_fixture(radii, 1.5);
  const std::vector<std::int32_t> regions(fixture.cells.size(), 7);
  const std::vector<std::int8_t> protected_vertices(fixture.points.size() / 3, 1);
  const std::vector<std::uint64_t> vertex_ids = sequential_ids(fixture.points.size() / 3);
  const std::vector<std::uint64_t> cell_ids = sequential_ids(fixture.cells.size());
  const std::vector<std::uint64_t> facet_ids = sequential_ids(fixture.faces.size());
  TetMesh local_mesh(BoundaryPolicy::kConforming);
  TetMesh public_mesh(BoundaryPolicy::kConforming);
  PHX_CHECK(build_improvement_mesh(local_mesh, fixture, regions, vertex_ids, cell_ids, facet_ids,
                                   protected_vertices) == PHX_MC_OK);
  PHX_CHECK(build_improvement_mesh(public_mesh, fixture, regions, vertex_ids, cell_ids, facet_ids,
                                   protected_vertices) == PHX_MC_OK);
  TetMeshSnapshot initial;
  PHX_CHECK(local_mesh.snapshot(initial) == TetEditStatus::kApplied);
  detail::LocalIncidence incidence;
  PHX_CHECK(incidence.initialize(local_mesh));

  // Replace the six cells around the apex edge (6, 7) by a fan from ring vertex 0.
  TetEdit fan;
  fan.kind = TetEditKind::kRingReconnect;
  for (const TetSnapshotCell& cell : initial.cells)
    fan.removed_cell_ids.push_back(cell.id);
  std::sort(fan.removed_cell_ids.begin(), fan.removed_cell_ids.end());
  std::uint64_t next_cell_id = fan.removed_cell_ids.back() + 1;
  for (std::uint64_t ring = 1; ring + 1 < 6; ++ring) {
    for (std::uint64_t apex : {6ULL, 7ULL}) {
      fan.replacement_cells.push_back(sourced_cell(local_mesh, initial, {0, ring, ring + 1, apex},
                                                   next_cell_id++, fan.removed_cell_ids));
    }
  }

  // Refusals leave the mesh and the index unchanged.
  TetEdit incomplete = fan;
  incomplete.replacement_cells.pop_back();
  PHX_CHECK(incidence.replace_cavity(local_mesh, incomplete, nullptr) ==
            TetEditStatus::kRejectedTopology);
  TetEdit collapse_without_star = fan;
  collapse_without_star.kind = TetEditKind::kCollapse;
  PHX_CHECK(incidence.replace_cavity(local_mesh, collapse_without_star, nullptr) ==
            TetEditStatus::kRejectedTopology);
  TetEdit inverted = fan;
  std::swap(inverted.replacement_cells.front().vertices[0],
            inverted.replacement_cells.front().vertices[1]);
  PHX_CHECK(incidence.replace_cavity(local_mesh, inverted, nullptr) ==
            TetEditStatus::kInvalidGeometry);
  TetMeshSnapshot after_refusals;
  PHX_CHECK(local_mesh.snapshot(after_refusals) == TetEditStatus::kApplied);
  PHX_CHECK(same_logical_snapshot(initial, after_refusals));
  PHX_CHECK(incidence_matches_mesh(local_mesh, incidence));

  PHX_CHECK(incidence.replace_cavity(local_mesh, fan, nullptr) == TetEditStatus::kApplied);
  PHX_CHECK(public_mesh.reconnect(fan.removed_cell_ids, fan.replacement_cells) ==
            TetEditStatus::kApplied);
  TetMeshSnapshot local_fan;
  TetMeshSnapshot public_fan;
  PHX_CHECK(local_mesh.snapshot(local_fan) == TetEditStatus::kApplied);
  PHX_CHECK(public_mesh.snapshot(public_fan) == TetEditStatus::kApplied);
  PHX_CHECK(same_logical_snapshot(local_fan, public_fan));
  PHX_CHECK(local_fan.cells.size() == 8);
  PHX_CHECK(incidence_matches_mesh(local_mesh, incidence));

  // The public batch audits the complete state before it commits, so restoring
  // the original ring on the locally edited mesh also audits the local commit.
  std::vector<std::uint64_t> fan_ids;
  fan_ids.reserve(fan.replacement_cells.size());
  for (const TetEditCell& cell : fan.replacement_cells)
    fan_ids.push_back(cell.id);
  std::vector<TetEditCell> ring_cells;
  ring_cells.reserve(initial.cells.size());
  for (const TetSnapshotCell& cell : initial.cells) {
    ring_cells.push_back(
        sourced_cell(local_mesh, local_fan, cell.vertices, next_cell_id++, fan_ids));
  }
  PHX_CHECK(local_mesh.reconnect(fan_ids, ring_cells) == TetEditStatus::kApplied);
  PHX_CHECK(public_mesh.reconnect(fan_ids, ring_cells) == TetEditStatus::kApplied);
  TetMeshSnapshot local_ring;
  TetMeshSnapshot public_ring;
  PHX_CHECK(local_mesh.snapshot(local_ring) == TetEditStatus::kApplied);
  PHX_CHECK(public_mesh.snapshot(public_ring) == TetEditStatus::kApplied);
  PHX_CHECK(same_logical_snapshot(local_ring, public_ring));
}

// Logical content of a snapshot without IDs that the two routes assign
// differently: cells by oriented vertices, region and ancestry; facets and
// segments by vertices and source.
struct SplitContent {
  std::vector<std::tuple<std::array<std::uint64_t, 4>, std::int32_t, std::vector<std::uint64_t>,
                         std::int32_t>>
      cells;
  std::vector<std::tuple<std::array<std::uint64_t, 3>, std::int32_t, std::int8_t>> facets;
  std::vector<std::tuple<std::array<std::uint64_t, 2>, std::int32_t>> segments;
  bool operator==(const SplitContent&) const = default;
};
SplitContent split_content(const TetMeshSnapshot& snapshot) {
  SplitContent content;
  for (const TetSnapshotCell& cell : snapshot.cells) {
    content.cells.emplace_back(cell.vertices, cell.region, cell.ancestor_cell_ids, cell.edit_kind);
  }
  for (const TetSnapshotFacet& facet : snapshot.constrained_facets) {
    content.facets.emplace_back(facet.vertices, facet.source, facet.orientation);
  }
  for (const TetSnapshotSegment& segment : snapshot.constrained_segments) {
    content.segments.emplace_back(segment.vertices, segment.source);
  }
  std::sort(content.cells.begin(), content.cells.end());
  std::sort(content.facets.begin(), content.facets.end());
  std::sort(content.segments.begin(), content.segments.end());
  return content;
}

TetEditStatus apply_public_edit(TetMesh& mesh, const TetMeshSnapshot& state, TetEdit operation) {
  TetEditBatch batch{state.generation,     state.source_revision,   state.frame_id,
                     state.identity_bound, {std::move(operation)},  state.source_id,
                     state.source_map_id,  state.periodic_identity, std::nullopt};
  std::vector<TetEditResult> results;
  const TetEditStatus status = mesh.apply_edit_batch(batch, results);
  return status == TetEditStatus::kApplied && results.size() == 1 ? results.front().status : status;
}

// An embedded segment AB (on no constrained face) is the axis of a square
// bipyramid: four cells around AB, whose hull faces are each their own
// source group. No cavity boundary face carries AB, so refinement must
// test and split it itself: queued with the boundary edges for size, and
// split when a circumcenter encroaches it, into exactly witnessed halves on
// its source. Before, AB stayed one edge, every cell around it was refused,
// and the unmet cells remained.
void embedded_segment_is_split_by_refinement(bool reverse) {
  const std::vector<double> points{0.0, 0.0, -1.0, 0.0,  0.0, 1.0, 1.5, 0.0,  0.0,
                                   0.0, 1.5, 0.0,  -1.5, 0.0, 0.0, 0.0, -1.5, 0.0};
  std::vector<std::array<std::int32_t, 4>> cells;
  cells.reserve(4);
  for (std::int32_t ring = 0; ring < 4; ++ring) {
    cells.push_back({0, 1, 2 + ring, 2 + (ring + 1) % 4});
  }
  for (std::array<std::int32_t, 4>& cell : cells) {
    if (orient3d(points.data() + 3 * cell[0], points.data() + 3 * cell[1],
                 points.data() + 3 * cell[2], points.data() + 3 * cell[3]) < 0) {
      std::swap(cell[0], cell[1]);
    }
  }
  std::vector<std::int32_t> tetrahedra;
  for (const auto& cell : cells)
    tetrahedra.insert(tetrahedra.end(), cell.begin(), cell.end());
  const std::vector<std::int32_t> regions(cells.size(), 0);
  std::vector<std::int32_t> faces;
  for (const auto& cell : cells) {
    for (int slot = 0; slot < 4; ++slot) {
      std::array<std::int32_t, 3> face{};
      oriented_facet(cell.data(), slot, face.data());
      const bool through_axis = std::count(face.begin(), face.end(), 0) == 1 &&
                                std::count(face.begin(), face.end(), 1) == 1;
      if (!through_axis) faces.insert(faces.end(), face.begin(), face.end());
    }
  }
  const std::size_t face_count = faces.size() / 3;
  PHX_CHECK(face_count == 8);
  std::vector<std::int32_t> face_sources(face_count);
  std::vector<std::int64_t> face_ids(face_count);
  for (std::size_t row = 0; row < face_count; ++row) {
    face_sources[row] = static_cast<std::int32_t>(row);
    face_ids[row] = static_cast<std::int64_t>(300 + row);
  }
  const std::vector<std::int8_t> orientations(face_count, 1);
  const std::vector<double> face_tolerances(face_count, 0.0);
  const std::vector<std::int32_t> segments =
      reverse ? std::vector<std::int32_t>{1, 0} : std::vector<std::int32_t>{0, 1};
  const std::vector<std::int32_t> segment_sources{0};
  const std::vector<std::int64_t> segment_ids{500};
  const std::vector<double> segment_tolerances{0.0};
  const SourceComplexView source{points,
                                 faces,
                                 face_sources,
                                 face_ids,
                                 face_tolerances,
                                 segments,
                                 segment_sources,
                                 segment_ids,
                                 segment_tolerances,
                                 std::span<const SourceWitness>{},
                                 {},
                                 {}};
  TetMesh mesh(BoundaryPolicy::kConforming);
  const std::int32_t build_status =
      mesh.build(points, tetrahedra, regions, faces, face_sources, orientations, segments,
                 segment_sources, std::span<const double>{}, &source);
  PHX_CHECK(build_status == PHX_MC_OK);
  if (build_status != PHX_MC_OK) return;

  const std::vector<double> sizes(points.size() / 3, 0.4);
  std::int64_t inserted = 0;
  std::int64_t unmet = 0;
  PHX_CHECK(refine_mesh(mesh, 2.0, sizes, inserted, unmet) == PHX_MC_OK);
  PHX_CHECK(inserted > 0);
  PHX_CHECK(unmet == 0);
  TetMeshSnapshot after;
  PHX_CHECK(mesh.snapshot(after) == TetEditStatus::kApplied);
  std::unordered_map<std::uint64_t, const double*> positions;
  for (const TetSnapshotVertex& vertex : after.vertices) {
    positions.emplace(vertex.id, mesh.point(mesh.vertex_slot(vertex.id)));
  }
  // The halves chain from A to B along the axis without gap or overlap,
  // every split point exactly on it.
  PHX_CHECK(after.constrained_segments.size() > 1);
  std::map<double, double> chain;
  for (const TetSnapshotSegment& segment : after.constrained_segments) {
    const double* first = positions.at(segment.vertices[0]);
    const double* second = positions.at(segment.vertices[1]);
    PHX_CHECK(segment.source == 0);
    PHX_CHECK(first[0] == 0.0 && first[1] == 0.0 && second[0] == 0.0 && second[1] == 0.0);
    PHX_CHECK(chain.emplace(std::min(first[2], second[2]), std::max(first[2], second[2])).second);
  }
  double reached = -1.0;
  for (const auto& [low, high] : chain) {
    PHX_CHECK(low == reached);
    reached = high;
  }
  PHX_CHECK(reached == 1.0);
  for (const TetSnapshotCell& cell : after.cells) {
    PHX_CHECK(!(std::count(cell.vertices.begin(), cell.vertices.end(), 0ULL) == 1 &&
                std::count(cell.vertices.begin(), cell.vertices.end(), 1ULL) == 1));
  }
}

// Two regions share the interface ABC; the segment AB lies on the interface
// and on two hull faces, so its ring holds two cells and two hull ghosts.
// Refinement's boundary point insertion at the midpoint of AB must refuse
// without side effects, commit the fans of the three facets through AB and
// the segment halves, and leave a state the public batch accepts (it audits
// the complete state).
void boundary_point_insertion_splits_segment_and_fans() {
  std::vector<double> points{0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0,
                             0.0, 0.5, 0.5, 1.0, 0.5, 0.5, -1.0};
  std::vector<std::array<std::int32_t, 4>> cells{{0, 1, 2, 3}, {0, 1, 2, 4}};
  for (std::array<std::int32_t, 4>& cell : cells) {
    if (orient3d(points.data() + 3 * cell[0], points.data() + 3 * cell[1],
                 points.data() + 3 * cell[2], points.data() + 3 * cell[3]) < 0) {
      std::swap(cell[0], cell[1]);
    }
  }
  std::vector<std::int32_t> tetrahedra;
  for (const auto& cell : cells)
    tetrahedra.insert(tetrahedra.end(), cell.begin(), cell.end());
  const std::vector<std::int32_t> regions{0, 1};
  // Every face of both cells except the shared one twice: six hull faces and
  // the interface, each its own source group.
  std::vector<std::int32_t> faces;
  std::set<std::array<std::int32_t, 3>> seen;
  for (const auto& cell : cells) {
    for (int slot = 0; slot < 4; ++slot) {
      std::array<std::int32_t, 3> face{};
      oriented_facet(cell.data(), slot, face.data());
      std::array<std::int32_t, 3> key = face;
      std::sort(key.begin(), key.end());
      if (seen.insert(key).second) faces.insert(faces.end(), face.begin(), face.end());
    }
  }
  const std::size_t face_count = faces.size() / 3;
  PHX_CHECK(face_count == 7);
  std::vector<std::int32_t> face_sources(face_count);
  std::vector<std::int64_t> face_ids(face_count);
  for (std::size_t row = 0; row < face_count; ++row) {
    face_sources[row] = static_cast<std::int32_t>(row);
    face_ids[row] = static_cast<std::int64_t>(300 + row);
  }
  const std::vector<std::int8_t> orientations(face_count, 1);
  const std::vector<double> face_tolerances(face_count, 0.0);
  const std::vector<std::int32_t> segments{0, 1};
  const std::vector<std::int32_t> segment_sources{0};
  const std::vector<std::int64_t> segment_ids{500};
  const std::vector<double> segment_tolerances{0.0};
  const SourceComplexView source{points,
                                 faces,
                                 face_sources,
                                 face_ids,
                                 face_tolerances,
                                 segments,
                                 segment_sources,
                                 segment_ids,
                                 segment_tolerances,
                                 std::span<const SourceWitness>{},
                                 {},
                                 {}};
  const auto build = [&](TetMesh& mesh) {
    const std::int32_t status =
        mesh.build(points, tetrahedra, regions, faces, face_sources, orientations, segments,
                   segment_sources, std::span<const double>{}, &source);
    PHX_CHECK(status == PHX_MC_OK);
    return status == PHX_MC_OK;
  };
  TetMesh local_mesh(BoundaryPolicy::kConforming);
  if (!build(local_mesh)) return;
  TetMeshSnapshot initial;
  PHX_CHECK(local_mesh.snapshot(initial) == TetEditStatus::kApplied);
  detail::LocalIncidence incidence;
  PHX_CHECK(incidence.initialize(local_mesh));
  const std::int32_t a = local_mesh.vertex_slot(0);
  const std::int32_t b = local_mesh.vertex_slot(1);
  std::vector<std::size_t> facet_rows;
  for (std::size_t row = 0; row < initial.constrained_facets.size(); ++row) {
    const auto& vertices = initial.constrained_facets[row].vertices;
    if (std::count(vertices.begin(), vertices.end(), 0ULL) == 1 &&
        std::count(vertices.begin(), vertices.end(), 1ULL) == 1) {
      facet_rows.push_back(row);
    }
  }
  PHX_CHECK(facet_rows.size() == 3);
  const std::vector<std::size_t> segment_rows{0};
  PHX_CHECK(initial.constrained_segments.size() == 1);
  // The cavity: the two cells around AB and the hull ghosts across their
  // hull faces through AB.
  std::vector<std::int32_t> cavity;
  for (const TetSnapshotCell& cell : initial.cells) {
    const std::int32_t slot = local_mesh.cell_slot(cell.id);
    cavity.push_back(slot);
    const Tetrahedron& tetrahedron = local_mesh.tet(slot);
    for (int face = 0; face < 4; ++face) {
      const std::int32_t opposite = tetrahedron.v[face];
      const std::int32_t neighbor = tetrahedron.n[face];
      if (opposite != a && opposite != b && is_ghost(local_mesh.tet(neighbor))) {
        cavity.push_back(neighbor);
      }
    }
  }
  PHX_CHECK(cavity.size() == 4);
  TetEditVertex midpoint;
  midpoint.id = initial.vertices.size();
  midpoint.carrier = {1.0, 0.0, 0.0};
  midpoint.witness.stratum = SourceStratum::kSegment;
  midpoint.witness.entity = 0;
  midpoint.witness.parameters[0] = 0.5;

  // Refusals leave the mesh and the index unchanged.
  std::vector<std::uint64_t> created;
  TetEditVertex off_source = midpoint;
  off_source.witness.parameters[0] = 0.25;
  PHX_CHECK(incidence.insert_boundary_point(local_mesh, off_source, cavity, facet_rows,
                                            segment_rows, created) != TetEditStatus::kApplied);
  const std::vector<std::size_t> missing_facet(facet_rows.begin(), facet_rows.end() - 1);
  PHX_CHECK(incidence.insert_boundary_point(local_mesh, midpoint, cavity, missing_facet,
                                            segment_rows, created) != TetEditStatus::kApplied);
  // AB lies on constrained faces: splitting it as an embedded segment (no
  // facet rows) is refused, since the cavity holds those faces as non-disks.
  PHX_CHECK(incidence.insert_boundary_point(local_mesh, midpoint, cavity, {}, segment_rows,
                                            created) != TetEditStatus::kApplied);
  PHX_CHECK(incidence.insert_boundary_point(local_mesh, midpoint, cavity, facet_rows, {},
                                            created) != TetEditStatus::kApplied);
  TetMeshSnapshot after_refusals;
  PHX_CHECK(local_mesh.snapshot(after_refusals) == TetEditStatus::kApplied);
  PHX_CHECK(same_logical_snapshot(initial, after_refusals));
  PHX_CHECK(split_content(initial) == split_content(after_refusals));
  PHX_CHECK(incidence_matches_mesh(local_mesh, incidence));

  PHX_CHECK(incidence.insert_boundary_point(local_mesh, midpoint, cavity, facet_rows, segment_rows,
                                            created) == TetEditStatus::kApplied);
  PHX_CHECK(created.size() == 4);
  PHX_CHECK(incidence_matches_mesh(local_mesh, incidence));
  TetMeshSnapshot inserted;
  PHX_CHECK(local_mesh.snapshot(inserted) == TetEditStatus::kApplied);
  PHX_CHECK(inserted.cells.size() == 4);
  for (const TetSnapshotCell& cell : inserted.cells) {
    const auto count = [&](std::uint64_t id) {
      return std::count(cell.vertices.begin(), cell.vertices.end(), id);
    };
    PHX_CHECK(count(midpoint.id) == 1 && count(0) + count(1) == 1);
  }
  PHX_CHECK(inserted.constrained_facets.size() == 10);
  PHX_CHECK(std::count_if(inserted.constrained_facets.begin(), inserted.constrained_facets.end(),
                          [&](const TetSnapshotFacet& facet) {
                            return std::count(facet.vertices.begin(), facet.vertices.end(),
                                              midpoint.id) == 1;
                          }) == 6);
  std::vector<std::array<std::uint64_t, 2>> halves;
  for (const TetSnapshotSegment& segment : inserted.constrained_segments) {
    PHX_CHECK(segment.source == 0);
    halves.push_back({std::min(segment.vertices[0], segment.vertices[1]),
                      std::max(segment.vertices[0], segment.vertices[1])});
  }
  std::sort(halves.begin(), halves.end());
  PHX_CHECK(
      (halves == std::vector<std::array<std::uint64_t, 2>>{{0, midpoint.id}, {1, midpoint.id}}));
  // The public batch audits the complete state, so a further public split of
  // the interface edge AC also audits the local commit.
  const auto split_ac = [&](TetMesh& mesh) {
    TetMeshSnapshot state;
    if (mesh.snapshot(state) != TetEditStatus::kApplied) return TetEditStatus::kStaleGeneration;
    TetEditVertex vertex;
    vertex.id = state.vertices.size();
    vertex.carrier = {0.0, 1.0, 0.0};
    vertex.ancestry = {{0, {}, 0.5}, {2, {}, 0.5}};
    std::uint64_t facet_id = 0;
    std::uint64_t cell_id = 0;
    for (const TetSnapshotFacet& facet : state.constrained_facets) {
      facet_id = std::max(facet_id, facet.id + 1);
    }
    for (const TetSnapshotCell& cell : state.cells)
      cell_id = std::max(cell_id, cell.id + 1);
    std::vector<TetEditFacet> halves;
    std::vector<std::uint64_t> removed_facets;
    std::int32_t witness_group = -1;
    for (const TetSnapshotFacet& facet : state.constrained_facets) {
      for (int offset = 0; offset < 3; ++offset) {
        const std::uint64_t start = facet.vertices[static_cast<std::size_t>(offset)];
        const std::uint64_t end = facet.vertices[static_cast<std::size_t>((offset + 1) % 3)];
        const auto [low, high] = std::minmax(start, end);
        if (low != 0 || high != 2) continue;
        const std::uint64_t third = facet.vertices[static_cast<std::size_t>((offset + 2) % 3)];
        halves.push_back(
            {facet_id++, {start, vertex.id, third}, facet.source, facet.orientation, false});
        halves.push_back(
            {facet_id++, {vertex.id, end, third}, facet.source, facet.orientation, false});
        witness_group = facet.source;
        removed_facets.push_back(facet.id);
      }
    }
    vertex.witness.stratum = SourceStratum::kFacet;
    vertex.witness.entity = witness_group;
    double parameters[2]{};
    const double* corners[3]{};
    for (int corner = 0; corner < 3; ++corner) {
      corners[corner] =
          points.data() +
          3 * faces[3 * static_cast<std::size_t>(witness_group) + static_cast<std::size_t>(corner)];
    }
    source_locator(corners, SourceStratum::kFacet, vertex.carrier.data(), parameters, false);
    vertex.witness.parameters[0] = parameters[0];
    vertex.witness.parameters[1] = parameters[1];
    std::vector<std::uint64_t> ring;
    std::vector<TetEditCell> halves_cells;
    for (const TetSnapshotCell& cell : state.cells) {
      if (std::count(cell.vertices.begin(), cell.vertices.end(), 0ULL) == 0 ||
          std::count(cell.vertices.begin(), cell.vertices.end(), 2ULL) == 0) {
        continue;
      }
      ring.push_back(cell.id);
      for (const std::uint64_t replaced : {2ULL, 0ULL}) {
        TetEditCell child;
        child.id = cell_id++;
        child.vertices = cell.vertices;
        child.region = cell.region;
        child.ancestor_cell_ids = {cell.id};
        const std::int32_t source_slot = mesh.cell_slot(cell.id);
        for (int slot = 0; slot < 4; ++slot) {
          const bool through_kept = cell.vertices[slot] == (replaced == 2 ? 0ULL : 2ULL);
          if (!through_kept) {
            child.facet_sources[static_cast<std::size_t>(slot)] =
                mesh.complex().constraint(source_slot, slot);
          }
        }
        for (std::uint64_t& corner : child.vertices) {
          if (corner == replaced) corner = vertex.id;
        }
        halves_cells.push_back(child);
      }
    }
    TetEdit split;
    split.kind = TetEditKind::kSplit;
    split.split_edges.push_back({0, 2});
    split.changed_vertices.push_back(vertex);
    split.removed_cell_ids = std::move(ring);
    split.replacement_cells = std::move(halves_cells);
    split.removed_facet_ids = std::move(removed_facets);
    split.replacement_facets = std::move(halves);
    return apply_public_edit(mesh, state, std::move(split));
  };
  PHX_CHECK(split_ac(local_mesh) == TetEditStatus::kApplied);
}

// Two regions share the interface ABC; a third cell BCDG lies beyond BCD.
// An interface point p with the cavity {ABCD, ABCE, BCDG} passes every
// topological and source check, so the disk constraints of ABC are cleared,
// but a cone over a face of BCDG is negative and the commit's validation
// refuses. Both sides of ABC are listed and clearing one side clears the
// other: the refusal must restore every constraint it cleared, not a cleared
// copy.
void refused_boundary_insertion_restores_disk_constraints() {
  const std::vector<double> points{0.0, 0.0, 0.0, 2.0, 0.0, 0.0,  0.0,  2.0,  0.0,
                                   0.5, 0.5, 1.0, 0.5, 0.5, -1.0, -3.0, 2.75, 3.5};
  std::vector<std::array<std::int32_t, 4>> cells{{0, 1, 2, 3}, {0, 1, 2, 4}, {1, 2, 3, 5}};
  for (std::array<std::int32_t, 4>& cell : cells) {
    if (orient3d(points.data() + 3 * cell[0], points.data() + 3 * cell[1],
                 points.data() + 3 * cell[2], points.data() + 3 * cell[3]) < 0) {
      std::swap(cell[0], cell[1]);
    }
  }
  std::vector<std::int32_t> tetrahedra;
  for (const auto& cell : cells)
    tetrahedra.insert(tetrahedra.end(), cell.begin(), cell.end());
  const std::vector<std::int32_t> regions{0, 1, 0};
  // Every face used once (the hull) and the interface ABC, each its own group.
  std::map<std::array<std::int32_t, 3>, std::pair<std::array<std::int32_t, 3>, int>> uses;
  for (const auto& cell : cells) {
    for (int slot = 0; slot < 4; ++slot) {
      std::array<std::int32_t, 3> face{};
      oriented_facet(cell.data(), slot, face.data());
      std::array<std::int32_t, 3> key = face;
      std::sort(key.begin(), key.end());
      ++uses.try_emplace(key, face, 0).first->second.second;
    }
  }
  std::vector<std::int32_t> faces;
  std::int32_t interface_row = -1;
  for (const auto& [key, use] : uses) {
    const bool interface = key == std::array<std::int32_t, 3>{0, 1, 2};
    if (use.second != 1 && !interface) continue;
    if (interface) interface_row = static_cast<std::int32_t>(faces.size() / 3);
    faces.insert(faces.end(), use.first.begin(), use.first.end());
  }
  const std::size_t face_count = faces.size() / 3;
  PHX_CHECK(face_count == 9 && interface_row >= 0);
  std::vector<std::int32_t> face_sources(face_count);
  std::vector<std::int64_t> face_ids(face_count);
  for (std::size_t row = 0; row < face_count; ++row) {
    face_sources[row] = static_cast<std::int32_t>(row);
    face_ids[row] = static_cast<std::int64_t>(300 + row);
  }
  const std::vector<std::int8_t> orientations(face_count, 1);
  const std::vector<double> face_tolerances(face_count, 0.0);
  const SourceComplexView source{
      points, faces, face_sources, face_ids, face_tolerances,
      {},     {},    {},           {},       std::span<const SourceWitness>{},
      {},     {}};
  TetMesh mesh(BoundaryPolicy::kConforming);
  if (mesh.build(points, tetrahedra, regions, faces, face_sources, orientations, {}, {},
                 std::span<const double>{}, &source) != PHX_MC_OK) {
    PHX_CHECK(false);
    return;
  }
  TetMeshSnapshot initial;
  PHX_CHECK(mesh.snapshot(initial) == TetEditStatus::kApplied);
  detail::LocalIncidence incidence;
  PHX_CHECK(incidence.initialize(mesh));
  std::vector<std::size_t> disk_rows;
  for (std::size_t row = 0; row < initial.constrained_facets.size(); ++row) {
    std::array<std::uint64_t, 3> key = initial.constrained_facets[row].vertices;
    std::sort(key.begin(), key.end());
    if (key == std::array<std::uint64_t, 3>{0, 1, 2}) disk_rows.push_back(row);
  }
  PHX_CHECK(disk_rows.size() == 1);
  std::vector<std::int32_t> cavity;
  cavity.reserve(initial.cells.size());
  for (const TetSnapshotCell& cell : initial.cells)
    cavity.push_back(mesh.cell_slot(cell.id));
  const auto cavity_constraints = [&]() {
    std::vector<std::int32_t> values;
    for (std::int32_t slot : cavity) {
      for (int face = 0; face < 4; ++face)
        values.push_back(mesh.complex().constraint(slot, face));
    }
    return values;
  };
  const std::vector<std::int32_t> before = cavity_constraints();
  PHX_CHECK(std::count(before.begin(), before.end(), interface_row) == 2);

  TetEditVertex point;
  point.id = initial.vertices.size();
  point.witness.stratum = SourceStratum::kFacet;
  point.witness.entity = interface_row;
  point.witness.parameters[0] = 0.25;
  point.witness.parameters[1] = 0.25;
  const std::size_t row = static_cast<std::size_t>(interface_row);
  const double* corners[3]{};
  for (int corner = 0; corner < 3; ++corner) {
    corners[corner] = points.data() + 3 * faces[3 * row + static_cast<std::size_t>(corner)];
  }
  for (int axis = 0; axis < 3; ++axis) {
    point.carrier[static_cast<std::size_t>(axis)] = corners[0][axis] +
                                                    0.25 * (corners[1][axis] - corners[0][axis]) +
                                                    0.25 * (corners[2][axis] - corners[0][axis]);
  }
  std::vector<std::uint64_t> created;
  PHX_CHECK(incidence.insert_boundary_point(mesh, point, cavity, disk_rows, {}, created) ==
            TetEditStatus::kInvalidGeometry);
  PHX_CHECK(cavity_constraints() == before);
  TetMeshSnapshot after;
  PHX_CHECK(mesh.snapshot(after) == TetEditStatus::kApplied);
  PHX_CHECK(same_logical_snapshot(initial, after));
  PHX_CHECK(incidence_matches_mesh(mesh, incidence));
}

// Flat cells whose four vertices lie on a fixed, slightly folded boundary (two
// constrained faces at a few degrees), taken from CAD cylinder fills. In each
// fixture every outer face is constrained, so only a kernel cone (edge-ring or
// vertex-star insertion) can remove the flat cell. On the lateral surface
// (first two), the point that merely keeps clear of the ring faces cones the
// ring into cells worse than the flat one, or beyond the size excess the
// removed cells admit (uniform circumradius targets), so the edit was
// rejected; the point is now searched in the edit's own order (gates, then
// sorted scores). At a layer core's top rim (third: the star of one rim
// vertex), the flat cell's single free edge has a ring no cone improves, and
// only coning that vertex's star removes it, meeting every target.
void flat_fixed_boundary_cells_are_removed_by_kernel_cones() {
  struct FlatRing {
    const char* label;
    std::vector<double> points;
    std::vector<std::array<std::int32_t, 4>> cells;
    double size;          // uniform circumradius target (0: none)
    double worst_before;  // radius-edge ratio of the flat cell (reference)
    bool meets_target;    // whether improvement then meets every target
  };
  const std::array<FlatRing, 3> rings{{
      {"lateral-fold",
       {0x1.d906bcf328d44p-2, -0x1.87de2a6aea96dp-3, 0x0.0p+0,
        0x1.7839c86b3f361p-2, -0x1.2b5802a0760fcp-4, 0x0.0p+0,
        0x1.19ef2175f18b8p-2, -0x1.1611abd1406edp-3, 0x0.0p+0,
        0x1.e9f4156c62ddap-2, -0x1.294062ed59f07p-3, 0x1.fffffffffffffp-3,
        0x1.c38b2f180bdb0p-2, -0x1.e2b5d3806f640p-3, 0x1.fffffffffffffp-3,
        0x1.fa7557f08a517p-2, -0x1.2c8106e8e612fp-4, 0x1.fffffffffffffp-4,
        0x1.b728345196e3dp-2, -0x1.073879922ffeep-2, 0x1.fffffffffffffp-4,
        0x1.2dad4d02e781bp-2, -0x1.29e9a293c6a0ap-4, 0x1.8000000000000p-3},
       {{5, 6, 3, 1}, {5, 0, 3, 6}, {2, 1, 3, 6}, {6, 0, 3, 4}, {7, 3, 6, 2}, {7, 3, 4, 6}},
       0.0,
       13.917,
       false},
      {"sized-lateral-fold",
       {-0x1.c38b2f180bdb1p-2, 0x1.e2b5d3806f63ap-3,  0x1.0000000000000p-1,  -0x1.ced7af43cc773p-2,
        0x1.b5d1009e15cbep-3,  0x1.8000000000000p-1,  -0x1.b728345196e3ep-2, 0x1.073879922ffedp-2,
        0x1.8000000000000p-1,  -0x1.ddb13b6ccc23dp-2, 0x1.7088530fa459dp-3,  0x1.4000000000000p-1,
        -0x1.8bc806b151741p-2, 0x1.44cf325091dd6p-2,  0x1.3712c558a0a22p-1,  -0x1.4b3338f39422bp-2,
        0x1.86f4617be79c6p-3,  0x1.c000000000000p-1,  -0x1.cdfb5588cfe50p-4, 0x1.03554b08456f8p-4,
        0x1.9de3bf2360c61p-1},
       {{3, 0, 2, 4}, {3, 0, 1, 2}, {1, 3, 2, 5}, {4, 2, 3, 6}, {2, 5, 3, 6}},
       0.3,
       35.937,
       false},
      {"folded-rim-star",
       {-0x1.c146b3cc276cfp-2, -0x1.7353652d43f31p-3, 0x1.f1e5ac437b2dcp-1,  -0x1.d0ee474599c43p-2,
        -0x1.1c84aa95baf1ep-3, 0x1.7ccfb26cc7cd2p-1,  -0x1.5c54478ba7f0ep-2, -0x1.762ae482c4d5cp-4,
        0x1.f3333333332e4p-1,  -0x1.785c7846b6adep-2, -0x1.33e3a922aaa2bp-2, 0x1.7d36fb30a35f3p-1,
        -0x1.da538de8b60c7p-2, -0x1.792cfbbb7b6a2p-4, 0x1.f3333333333d1p-1,  -0x1.1e692716e66c9p-2,
        -0x1.b791dc0a26e80p-3, 0x1.f333333333368p-1,  -0x1.946e753fcf142p-2, -0x1.0ddbb9fcd80f3p-2,
        0x1.f1eb343e93a64p-1,  -0x1.acdb91f8f0256p-2, -0x1.caac1a8f7a4c8p-3, 0x1.7cd427553a968p-1,
        -0x1.21d4aeed179d8p-2, -0x1.85ef299ba5180p-2, 0x1.bd0958240246dp-1,  -0x1.e09b9796b8755p-2,
        -0x1.1fb1bb638ce1dp-4, 0x1.bd6815e3f53f6p-1,  -0x1.4440713ff5596p-2, -0x1.4012ea71c6d72p-3,
        0x1.f333333333333p-1,  -0x1.a14cc49df753dp-2, -0x1.f3496c4465fc3p-3, 0x1.bc0dbb024eeefp-1,
        -0x1.7650b1e2c0b54p-2, -0x1.b073bd640cc05p-3, 0x1.f3333333333d2p-1,  -0x1.f6824092231b6p-3,
        -0x1.3752c910e7edap-3, 0x1.cea2c6059e9eep-1},
       {{0, 2, 10, 11}, {12, 0, 10, 11}, {6, 12, 11, 0},  {6, 11, 12, 5},   {13, 7, 3, 11},
        {8, 13, 11, 5}, {8, 3, 11, 13},  {11, 13, 12, 5}, {11, 10, 12, 13}, {11, 2, 10, 13},
        {11, 2, 13, 9}, {7, 13, 9, 11},  {8, 6, 5, 11},   {8, 3, 6, 11},    {11, 4, 1, 0},
        {4, 11, 1, 9},  {7, 11, 1, 0},   {11, 7, 1, 9},   {2, 4, 11, 0},    {4, 2, 11, 9}},
       0.3,
       12.691,
       true},
  }};
  for (const FlatRing& ring : rings) {
    std::map<std::array<std::int32_t, 3>, std::pair<int, std::array<std::int32_t, 3>>> face_uses;
    for (const std::array<std::int32_t, 4>& cell : ring.cells) {
      for (int opposite = 0; opposite < 4; ++opposite) {
        std::int32_t face[3];
        oriented_facet(cell.data(), opposite, face);
        std::array<std::int32_t, 3> key{face[0], face[1], face[2]};
        std::sort(key.begin(), key.end());
        auto& use = face_uses[key];
        ++use.first;
        use.second = {face[0], face[1], face[2]};
      }
    }
    std::vector<std::int32_t> faces;
    std::set<std::array<std::int32_t, 2>> edges;
    for (const auto& [key, use] : face_uses) {
      if (use.first != 1) continue;
      faces.insert(faces.end(), use.second.begin(), use.second.end());
      edges.insert({key[0], key[1]});
      edges.insert({key[0], key[2]});
      edges.insert({key[1], key[2]});
    }
    std::vector<std::int32_t> face_sources(faces.size() / 3);
    for (std::size_t row = 0; row < face_sources.size(); ++row) {
      face_sources[row] = static_cast<std::int32_t>(row);
    }
    std::vector<std::int32_t> segments;
    for (const std::array<std::int32_t, 2>& edge : edges) {
      segments.insert(segments.end(), edge.begin(), edge.end());
    }
    std::vector<std::int32_t> segment_sources(segments.size() / 2);
    for (std::size_t row = 0; row < segment_sources.size(); ++row) {
      segment_sources[row] = static_cast<std::int32_t>(row);
    }
    std::vector<std::int32_t> tetrahedra;
    for (const std::array<std::int32_t, 4>& cell : ring.cells) {
      tetrahedra.insert(tetrahedra.end(), cell.begin(), cell.end());
    }
    const std::vector<std::int32_t> regions(ring.cells.size(), 0);
    TetMesh mesh(BoundaryPolicy::kFixed);
    const std::int32_t build_status =
        mesh.build(ring.points, tetrahedra, regions, faces, face_sources, {}, segments,
                   segment_sources, {}, nullptr);
    PHX_CHECK(build_status == PHX_MC_OK);
    if (build_status != PHX_MC_OK) return;
    TetMeshSnapshot before;
    PHX_CHECK(mesh.snapshot(before) == TetEditStatus::kApplied);
    double before_angle = 0.0;
    double before_determinant = 0.0;
    double before_radius = 0.0;
    PHX_CHECK(minimum_quality(mesh, before, before_angle, before_determinant, before_radius));
    PHX_CHECK(std::abs(before_radius - ring.worst_before) < 1.0e-3);
    const std::vector<double> sizes(ring.points.size() / 3, ring.size);
    std::int64_t inserted = 0;
    std::int64_t collapsed = 0;
    std::int64_t relocated = 0;
    std::int64_t unmet = 0;
    const std::int32_t status = improve_mesh(mesh, TetQualityRequest{8.0, 0.0, 1.0e-12}, sizes,
                                             inserted, collapsed, relocated, unmet);
    TetMeshSnapshot after;
    PHX_CHECK(mesh.snapshot(after) == TetEditStatus::kApplied);
    double after_angle = 0.0;
    double after_determinant = 0.0;
    double after_radius = 0.0;
    PHX_CHECK(minimum_quality(mesh, after, after_angle, after_determinant, after_radius));
    if (inserted != 1 || !(after_radius < 0.75 * before_radius)) {
      std::fprintf(stderr, "%s: status=%d inserted=%lld worst %.17g -> %.17g\n", ring.label, status,
                   static_cast<long long>(inserted), before_radius, after_radius);
    }
    PHX_CHECK(ring.meets_target ? status == PHX_MC_OK && unmet == 0
                                : status == PHX_MC_OK || status == PHX_MC_UNRESOLVED);
    PHX_CHECK(inserted == 1);
    PHX_CHECK(after_radius < 0.75 * before_radius);
    PHX_CHECK(same_source_banks(before, after));
    if (ring.size > 0.0) {
      const std::unordered_map<std::uint64_t, double> field = mesh.vertex_sizes();
      PHX_CHECK(maximum_size_excess(mesh, after, field) <=
                maximum_size_excess(mesh, before, field));
    }
  }
}

// A sliver (a unit square with one diagonal raised by 1e-9) inside an
// octahedron, with the octahedron's faces and edges fixed: its radius-edge
// ratio is 0.71 and, with a dihedral target of 0, it meets every quality
// target, while its relative determinant (1.4e-9) is above the requested
// floor 1e-12 but far below what a binary64 metric determinant det(E^T E)
// can certify (a layer-core fill published such a cell, and finite-element
// preparation evaluated its metric determinant as negative). Improvement
// applies kMetricDeterminantFloor whatever floor is requested, scores the
// sliver 0 and removes it.
void sliver_below_metric_determinant_floor_is_removed() {
  constexpr double kRaise = 1.0e-9;
  const std::vector<double> points{0.0, 0.0, kRaise, 1.0, 0.0, 0.0, 1.0, 1.0, kRaise,
                                   0.0, 1.0, 0.0,    0.5, 0.5, 0.8, 0.5, 0.5, -0.8};
  std::vector<std::array<std::int32_t, 4>> cells{
      {0, 1, 3, 2}, {4, 0, 1, 2}, {4, 0, 2, 3}, {5, 1, 3, 2}, {5, 1, 0, 3}};
  const auto corner = [&](std::int32_t vertex) { return points.data() + 3 * vertex; };
  for (std::array<std::int32_t, 4>& cell : cells) {
    if (orient3d(corner(cell[0]), corner(cell[1]), corner(cell[2]), corner(cell[3])) < 0) {
      std::swap(cell[2], cell[3]);
    }
  }
  std::vector<std::int32_t> tetrahedra;
  for (const std::array<std::int32_t, 4>& cell : cells) {
    tetrahedra.insert(tetrahedra.end(), cell.begin(), cell.end());
  }
  std::map<std::array<std::int32_t, 3>, std::pair<int, std::array<std::int32_t, 3>>> face_uses;
  for (const std::array<std::int32_t, 4>& cell : cells) {
    for (int opposite = 0; opposite < 4; ++opposite) {
      std::int32_t face[3];
      oriented_facet(cell.data(), opposite, face);
      std::array<std::int32_t, 3> key{face[0], face[1], face[2]};
      std::sort(key.begin(), key.end());
      auto& use = face_uses[key];
      ++use.first;
      use.second = {face[0], face[1], face[2]};
    }
  }
  std::vector<std::int32_t> faces;
  std::set<std::array<std::int32_t, 2>> edges;
  for (const auto& [key, use] : face_uses) {
    if (use.first != 1) continue;
    faces.insert(faces.end(), use.second.begin(), use.second.end());
    edges.insert({key[0], key[1]});
    edges.insert({key[0], key[2]});
    edges.insert({key[1], key[2]});
  }
  PHX_CHECK(faces.size() == 3 * 8 && edges.size() == 12);
  std::vector<std::int32_t> face_sources(faces.size() / 3);
  for (std::size_t row = 0; row < face_sources.size(); ++row) {
    face_sources[row] = static_cast<std::int32_t>(row);
  }
  std::vector<std::int32_t> segments;
  for (const std::array<std::int32_t, 2>& edge : edges) {
    segments.insert(segments.end(), edge.begin(), edge.end());
  }
  std::vector<std::int32_t> segment_sources(segments.size() / 2);
  for (std::size_t row = 0; row < segment_sources.size(); ++row) {
    segment_sources[row] = static_cast<std::int32_t>(row);
  }
  const std::vector<std::int32_t> regions(cells.size(), 0);
  TetMesh mesh(BoundaryPolicy::kFixed);
  const std::int32_t build_status = mesh.build(points, tetrahedra, regions, faces, face_sources, {},
                                               segments, segment_sources, {}, nullptr);
  PHX_CHECK(build_status == PHX_MC_OK);
  if (build_status != PHX_MC_OK) return;
  const auto smallest_relative_determinant = [&](const TetMeshSnapshot& state) {
    double smallest = 1.0;
    for (const TetSnapshotCell& cell : state.cells) {
      std::array<const double*, 4> corners{};
      for (std::size_t index = 0; index < 4; ++index) {
        corners[index] = mesh.point(mesh.vertex_slot(cell.vertices[index]));
      }
      smallest = std::min(smallest, geometry::relative_determinant(corners.data()));
    }
    return smallest;
  };
  TetMeshSnapshot before;
  PHX_CHECK(mesh.snapshot(before) == TetEditStatus::kApplied);
  const double sliver = smallest_relative_determinant(before);
  PHX_CHECK(sliver > 1.0e-12 && sliver < kMetricDeterminantFloor);
  std::int64_t inserted = 0;
  std::int64_t collapsed = 0;
  std::int64_t relocated = 0;
  std::int64_t unmet = 0;
  const std::int32_t status = improve_mesh(mesh, TetQualityRequest{8.0, 0.0, 1.0e-12}, {}, inserted,
                                           collapsed, relocated, unmet);
  PHX_CHECK(status == PHX_MC_OK && unmet == 0);
  TetMeshSnapshot after;
  PHX_CHECK(mesh.snapshot(after) == TetEditStatus::kApplied);
  PHX_CHECK(smallest_relative_determinant(after) > kMetricDeterminantFloor);
  PHX_CHECK(same_source_banks(before, after));
}

void boundary_repair_rejects_forged_anchors_and_preserves_original_vertices() {
  const ImprovementFixture fixture =
      make_improvement_fixture({0., 0., 0., 1., 0., 0., 0., 0.1, 0., 0., 0., 1.}, {{0, 1, 2, 3}});
  const std::vector<std::int32_t> regions(fixture.cells.size(), 0);
  const std::vector<std::int8_t> protected_vertices(fixture.points.size() / 3, 0);
  TetMesh mesh(BoundaryPolicy::kConforming);
  PHX_CHECK(build_improvement_mesh(
                mesh, fixture, regions, sequential_ids(fixture.points.size() / 3),
                sequential_ids(fixture.cells.size()), sequential_ids(fixture.faces.size()),
                protected_vertices) == PHX_MC_OK);
  TetMeshSnapshot before;
  PHX_CHECK(mesh.snapshot(before) == TetEditStatus::kApplied);
  std::int64_t inserted = 0, collapsed = 0, relocated = 0, unmet = 0;
  bool applied = true;
  const TetQualityRequest request{2.0, 10.0, 0.0};
  const std::array<std::uint64_t, 4> forged{1, 0, 2, 3};
  PHX_CHECK(repair_boundary_quality(mesh, request, {}, forged, inserted, collapsed, relocated,
                                    unmet, applied) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(!applied);
  TetMeshSnapshot after_forgery;
  PHX_CHECK(mesh.snapshot(after_forgery) == TetEditStatus::kApplied);
  PHX_CHECK(same_mesh_state(before, after_forgery));
  const std::array<std::uint64_t, 4> original{0, 1, 2, 3};
  std::vector<TetUnmetRecord> expected;
  PHX_CHECK(evaluate_mesh_quality(mesh, request, expected) == PHX_MC_OK);
  PHX_CHECK(!expected.empty());
  PHX_CHECK(repair_boundary_quality(mesh, request, {}, original, inserted, collapsed, relocated,
                                    unmet, applied) == PHX_MC_UNRESOLVED);
  PHX_CHECK(!applied && inserted == 0 && collapsed == 0 && relocated == 0 && unmet > 0);
  PHX_CHECK(mesh.unmet_records().size() == expected.size());
  if (mesh.unmet_records().size() == expected.size()) {
    for (std::size_t i = 0; i < expected.size(); ++i) {
      const auto& actual = mesh.unmet_records()[i];
      PHX_CHECK(actual.cell_id == expected[i].cell_id);
      PHX_CHECK(actual.criterion == expected[i].criterion);
      PHX_CHECK(actual.reason == expected[i].reason);
      PHX_CHECK(actual.value == expected[i].value);
    }
  }
  std::set<std::uint64_t> unmet_ids;
  for (const auto& record : mesh.unmet_records())
    unmet_ids.insert(record.cell_id);
  PHX_CHECK(unmet == static_cast<std::int64_t>(unmet_ids.size()));
  const auto retained_sizes = mesh.vertex_sizes();
  const TetQualityRequest relaxed{100.0, 0.0, 0.0};
  const std::array<double, 4> small_sizes{0.01, 0.01, 0.01, 0.01};
  PHX_CHECK(repair_boundary_quality(mesh, relaxed, small_sizes, original, inserted, collapsed,
                                    relocated, unmet, applied) == PHX_MC_UNRESOLVED);
  PHX_CHECK(!applied && inserted == 0 && collapsed == 0 && relocated == 0 && unmet == 1);
  PHX_CHECK(mesh.unmet_records().size() == 1);
  if (mesh.unmet_records().size() == 1) {
    PHX_CHECK(mesh.unmet_records()[0].cell_id == before.cells[0].id);
    PHX_CHECK(mesh.unmet_records()[0].criterion == PHX_MC_TET_UNMET_SIZE);
    PHX_CHECK(mesh.unmet_records()[0].reason == PHX_MC_TET_UNMET_NO_IMPROVEMENT);
    PHX_CHECK(mesh.unmet_records()[0].value > 1.0);
  }
  PHX_CHECK(mesh.vertex_sizes() == retained_sizes);
  PHX_CHECK(repair_boundary_quality(mesh, TetQualityRequest{-1.0, 0.0, 0.0}, {}, original, inserted,
                                    collapsed, relocated, unmet,
                                    applied) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(mesh.unmet_records().size() == 1);
  if (mesh.unmet_records().size() == 1) {
    PHX_CHECK(mesh.unmet_records()[0].criterion == PHX_MC_TET_UNMET_SIZE);
  }
  const std::array<double, 4> large_sizes{100.0, 100.0, 100.0, 100.0};
  PHX_CHECK(repair_boundary_quality(mesh, relaxed, large_sizes, original, inserted, collapsed,
                                    relocated, unmet, applied) == PHX_MC_OK);
  PHX_CHECK(!applied && inserted == 0 && collapsed == 0 && relocated == 0 && unmet == 0);
  PHX_CHECK(mesh.unmet_records().empty());
  PHX_CHECK(mesh.vertex_sizes() == retained_sizes);
  PHX_CHECK(repair_boundary_quality(mesh, request, {}, original, inserted, collapsed, relocated,
                                    unmet, applied) == PHX_MC_UNRESOLVED);
  PHX_CHECK(!mesh.unmet_records().empty());
  PHX_CHECK(repair_boundary_quality(mesh, relaxed, {}, original, inserted, collapsed, relocated,
                                    unmet, applied) == PHX_MC_OK);
  PHX_CHECK(!applied && inserted == 0 && collapsed == 0 && relocated == 0 && unmet == 0);
  PHX_CHECK(mesh.unmet_records().empty());
  TetMeshSnapshot after_rejection;
  PHX_CHECK(mesh.snapshot(after_rejection) == TetEditStatus::kApplied);
  PHX_CHECK(same_mesh_state(before, after_rejection));
}

void implicit_boundary_fan_rejects_remote_contact_atomically() {
  // The first tetrahedron lies below z=0.  A disjoint second tetrahedron lies
  // above z=.005.  Replacing the first face by a fan to p at z=.008 would
  // intersect the second face, although every fan triangle is in the z band.
  const std::vector<double> points{0,  0,  0,    2,  0,  0,    0,  2,  0,    .5, .5, -1,
                                   .3, .3, .005, .6, .3, .005, .3, .6, .005, .4, .4, 1};
  std::vector<std::array<std::int32_t, 4>> cells{{0, 1, 2, 3}, {4, 5, 6, 7}};
  for (auto& cell : cells) {
    if (orient3d(points.data() + 3 * cell[0], points.data() + 3 * cell[1],
                 points.data() + 3 * cell[2], points.data() + 3 * cell[3]) < 0) {
      std::swap(cell[0], cell[1]);
    }
  }
  std::vector<std::int32_t> tetrahedra;
  for (const auto& cell : cells)
    tetrahedra.insert(tetrahedra.end(), cell.begin(), cell.end());
  std::vector<double> source_points = points;
  source_points.insert(source_points.end(), {0, 0, .008, 2, 0, .008, 0, 2, .008});
  std::vector<std::int32_t> source_faces{8, 9, 10};
  std::vector<std::int32_t> source_groups{0};
  std::vector<std::int64_t> source_ids{0};
  std::vector<std::int32_t> faces, face_sources;
  for (const auto& cell : cells) {
    for (int side = 0; side < 4; ++side) {
      std::array<std::int32_t, 3> face{};
      oriented_facet(cell.data(), side, face.data());
      auto key = face;
      std::sort(key.begin(), key.end());
      faces.insert(faces.end(), face.begin(), face.end());
      if (key == std::array<std::int32_t, 3>{0, 1, 2}) {
        face_sources.push_back(0);
      } else {
        const auto group = static_cast<std::int32_t>(source_groups.size());
        face_sources.push_back(group);
        source_groups.push_back(group);
        source_ids.push_back(group);
        source_faces.insert(source_faces.end(), face.begin(), face.end());
      }
    }
  }
  const std::vector<double> tolerances(source_groups.size(), 0.0);
  const SourceComplexView source{source_points,
                                 source_faces,
                                 source_groups,
                                 source_ids,
                                 tolerances,
                                 {},
                                 {},
                                 {},
                                 {},
                                 std::span<const SourceWitness>{},
                                 {},
                                 {}};
  auto implicit = std::make_shared<TetImplicitSource>();
  const std::array<int64_t, 8> value_code{2, 4, 1, 2, -1, 3, -1, 0};
  const std::array<double, 5> value_workspace{0, 0, 0, 0, 0};
  const std::array<int64_t, 1> value_outputs{4};
  const std::array<double, 6> gradient_workspace{0, 0, 0, 0, 0, 1};
  const std::array<int64_t, 3> gradient_outputs{3, 4, 5};
  PHX_CHECK(implicit->value.bind(value_code.data(), 1, nullptr, 0, nullptr, 0,
                                 value_workspace.data(), value_workspace.data(), 5,
                                 value_outputs.data(), 1, nullptr, 0) == PHX_MC_OK);
  PHX_CHECK(implicit->gradient.bind(nullptr, 0, nullptr, 0, nullptr, 0, gradient_workspace.data(),
                                    gradient_workspace.data(), 6, gradient_outputs.data(), 3,
                                    nullptr, 0) == PHX_MC_OK);
  implicit->groups = {0};
  implicit->tolerance = .02;
  implicit->source_id = "implicit";
  implicit->source_revision = "revision";
  implicit->binding_id = "binding";
  implicit->frame_id = "world";
  TetMesh mesh(BoundaryPolicy::kConforming);
  PHX_CHECK(mesh.prepare_implicit_source(implicit) == PHX_MC_OK);
  PHX_CHECK(mesh.bind_source_identity("implicit", "revision", "binding", "world", true));
  const std::array<int32_t, 2> regions{0, 0};
  PHX_CHECK(mesh.build(points, tetrahedra, regions, faces, face_sources, {}, {}, {}, {}, &source) ==
            PHX_MC_OK);
  TetMeshSnapshot initial;
  PHX_CHECK(mesh.snapshot(initial) == TetEditStatus::kApplied);
  detail::LocalIncidence incidence;
  PHX_CHECK(incidence.initialize(mesh));
  std::size_t disk_row = initial.constrained_facets.size();
  for (std::size_t row = 0; row < initial.constrained_facets.size(); ++row) {
    auto key = initial.constrained_facets[row].vertices;
    std::sort(key.begin(), key.end());
    if (key == std::array<std::uint64_t, 3>{0, 1, 2}) disk_row = row;
  }
  PHX_CHECK(disk_row < initial.constrained_facets.size());
  if (disk_row >= initial.constrained_facets.size()) return;
  const std::int32_t slot = mesh.cell_slot(initial.cells[0].id);
  const Tetrahedron& tetrahedron = mesh.tet(slot);
  std::vector<std::int32_t> cavity{slot};
  for (int side = 0; side < 4; ++side) {
    std::array<std::int32_t, 3> face{};
    oriented_facet(tetrahedron.v, side, face.data());
    std::array<std::uint64_t, 3> ids{mesh.vertex_id(face[0]), mesh.vertex_id(face[1]),
                                     mesh.vertex_id(face[2])};
    std::sort(ids.begin(), ids.end());
    if (ids == std::array<std::uint64_t, 3>{0, 1, 2}) cavity.push_back(tetrahedron.n[side]);
  }
  PHX_CHECK(cavity.size() == 2);
  TetEditVertex point{};
  point.id = 8;
  point.carrier = {.6, .6, .008};
  point.witness.stratum = SourceStratum::kFacet;
  point.witness.entity = 0;
  point.witness.parameters[0] = .3;
  point.witness.parameters[1] = .3;
  const std::array<std::size_t, 1> facet_rows{disk_row};
  std::vector<std::uint64_t> created;
  PHX_CHECK(incidence.insert_boundary_point(mesh, point, cavity, facet_rows, {}, created) ==
            TetEditStatus::kInvalidGeometry);
  PHX_CHECK(created.empty());
  PHX_CHECK(mesh.implicit_source()->transversality_refusals == 0);
  PHX_CHECK(mesh.implicit_source()->distance_refusals == 0);
  TetMeshSnapshot after;
  PHX_CHECK(mesh.snapshot(after) == TetEditStatus::kApplied);
  PHX_CHECK(same_logical_snapshot(initial, after));
  PHX_CHECK(incidence_matches_mesh(mesh, incidence));
}

void upper_angle_cosine_evaluated_validated_and_screened() {
  // 1) Slightly obtuse tetrahedron (~90.5 deg dihedral on edge (0, 3)):
  // vertex 0 = (0,0,0), 1 = (1,0,0), 2 = (-0.01,1,0), 3 = (0,0,1).
  // Faces (0,1,3) [normal -y] and (0,2,3) [normal -(1, 0.01, 0)] have interior
  // angle atan2(1, -0.01) ~ 90.57 deg (cos ~ -0.01 < 0.0).
  const ImprovementFixture obtuse_fix = make_improvement_fixture(
      {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -0.01, 1.0, 0.0, 0.0, 0.0, 1.0}, {{0, 1, 2, 3}});
  const std::vector<std::int32_t> regions{0};
  const std::vector<std::int8_t> prot(4, 0);
  TetMesh obtuse_mesh(BoundaryPolicy::kFixed);
  PHX_CHECK(build_improvement_mesh(obtuse_mesh, obtuse_fix, regions, sequential_ids(4),
                                   sequential_ids(1), sequential_ids(4), prot) == PHX_MC_OK);

  // Invalid upper_angle_cosine values must be refused by both evaluate_mesh_quality and
  // improve_mesh.
  std::vector<TetUnmetRecord> records;
  for (const double bad_cos : {-1.5, 1.0, 2.0, std::numeric_limits<double>::quiet_NaN()}) {
    TetQualityRequest bad{4.0, 0.0, 0.0};
    bad.upper_angle_cosine = bad_cos;
    PHX_CHECK(evaluate_mesh_quality(obtuse_mesh, bad, records) == PHX_MC_INVALID_ARGUMENT);
    std::int64_t ins = 0, col = 0, rel = 0, unmet = 0;
    PHX_CHECK(improve_mesh(obtuse_mesh, bad, {}, ins, col, rel, unmet) == PHX_MC_INVALID_ARGUMENT);
  }

  // evaluate_mesh_quality must report PHX_MC_TET_UNMET_UPPER_DIHEDRAL at upper_angle_cosine = 0.0.
  TetQualityRequest right_angle_req{4.0, 0.0, 0.0};
  right_angle_req.upper_angle_cosine = 0.0;
  PHX_CHECK(evaluate_mesh_quality(obtuse_mesh, right_angle_req, records) == PHX_MC_OK);
  bool found_upper = false;
  for (const auto& rec : records) {
    if (rec.criterion == PHX_MC_TET_UNMET_UPPER_DIHEDRAL) {
      found_upper = true;
      PHX_CHECK(rec.value > 90.0);
    }
  }
  PHX_CHECK(found_upper);

  // improve_mesh must NOT falsely clear a slightly obtuse cell via clearly_meets_targets at 90 deg.
  {
    std::int64_t ins = 0, col = 0, rel = 0, unmet = 0;
    const std::int32_t st = improve_mesh(obtuse_mesh, right_angle_req, {}, ins, col, rel, unmet);
    PHX_CHECK(st == PHX_MC_UNRESOLVED && unmet == 1);
    bool reported = false;
    for (const auto& rec : obtuse_mesh.unmet_records()) {
      if (rec.criterion == PHX_MC_TET_UNMET_UPPER_DIHEDRAL) reported = true;
    }
    PHX_CHECK(reported);
  }

  // 2) Acute upper dihedral bound (upper_angle_cosine = 0.4 -> ~66.4 deg) on a regular
  // tetrahedron (all dihedrals arccos(1/3) ~ 70.53 deg, cos = 1/3 < 0.4):
  // both evaluate_mesh_quality and improve_mesh (including clearly_meets_targets) must catch it.
  const ImprovementFixture reg_fix = make_improvement_fixture(
      {1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, -1.0, -1.0, -1.0, 1.0}, {{0, 1, 2, 3}});
  TetMesh reg_mesh(BoundaryPolicy::kFixed);
  PHX_CHECK(build_improvement_mesh(reg_mesh, reg_fix, regions, sequential_ids(4), sequential_ids(1),
                                   sequential_ids(4), prot) == PHX_MC_OK);
  TetQualityRequest acute_req{4.0, 0.0, 0.0};
  acute_req.upper_angle_cosine = 0.4;
  PHX_CHECK(evaluate_mesh_quality(reg_mesh, acute_req, records) == PHX_MC_OK);
  found_upper = false;
  for (const auto& rec : records) {
    if (rec.criterion == PHX_MC_TET_UNMET_UPPER_DIHEDRAL) {
      found_upper = true;
      PHX_CHECK(rec.value > 70.0 && rec.value < 71.0);
    }
  }
  PHX_CHECK(found_upper);
  {
    std::int64_t ins = 0, col = 0, rel = 0, unmet = 0;
    const std::int32_t st = improve_mesh(reg_mesh, acute_req, {}, ins, col, rel, unmet);
    PHX_CHECK(st == PHX_MC_UNRESOLVED && unmet == 1);
    bool reported = false;
    for (const auto& rec : reg_mesh.unmet_records()) {
      if (rec.criterion == PHX_MC_TET_UNMET_UPPER_DIHEDRAL) reported = true;
    }
    PHX_CHECK(reported);
  }
}

}  // namespace

int main() {
  upper_angle_cosine_evaluated_validated_and_screened();
  implicit_boundary_fan_rejects_remote_contact_atomically();
  convex_bipyramid_reports_unresolved_radius_edge();
  fixed_needle_face_reports_fixed_boundary_radius_edge();
  interior_vertex_collapses_onto_protected_boundary_vertex();
  relocation_clears_stale_carrier_ancestry();
  unresolved_radius_target_reports_residuals_without_losing_constraints();
  unrepresentable_positive_sliver_is_measured_not_refused();
  embedded_segment_is_split_by_refinement(false);
  embedded_segment_is_split_by_refinement(true);
  fixed_mapped_cube_slivers_are_improved_transactionally();
  dihedral_extremum_matches_pairwise_reference();
  relocation_metric_cache_is_bitwise_exact();
  hexagonal_ring_reconnects_and_is_slot_invariant();
  concave_ring_uses_only_oriented_dp_cavities();
  mixed_region_high_ring_refuses_transaction();
  interior_collapse_is_slot_order_invariant();
  improvement_respects_refinement_size_field();
  size_excess_is_bounded_by_the_removed_cells();
  flat_fixed_boundary_cell_is_removed_by_edge_ring_insertion();
  unmet_star_cells_are_cleared_by_target_meeting_relocation();
  flat_cocircular_cap_cell_scores_below_every_valid_cell();
  incidence_route_matches_public_scan_after_collapse();
  incidence_moved_collapse_matches_public_batch();
  cavity_local_reconnection_matches_public_batch();
  boundary_point_insertion_splits_segment_and_fans();
  refused_boundary_insertion_restores_disk_constraints();
  flat_fixed_boundary_cells_are_removed_by_kernel_cones();
  sliver_below_metric_determinant_floor_is_removed();
  boundary_repair_rejects_forged_anchors_and_preserves_original_vertices();
  return phx::mc::test::finish("test_improve3d");
}
