// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Shared simplicial link condition, exact tetrahedron determinant, and
// source-region binding for TetMesh insertion, probe, and local boundary edits.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <span>
#include <utility>
#include <vector>

#include "cavity.hpp"
#include "dyadic.hpp"
#include "tet_mesh.hpp"

namespace phx::mc {

// Reusable flat scratch buffers for link-condition verification without
// per-check node-based RB-tree allocations.
struct LinkConditionScratch {
  using SortedEdge = std::array<std::int32_t, 2>;
  using SortedFace = std::array<std::int32_t, 3>;

  std::vector<std::int32_t> remove_vertices;
  std::vector<std::int32_t> keep_vertices;
  std::vector<std::int32_t> edge_vertices;
  std::vector<std::int32_t> common_vertices;

  std::vector<SortedEdge> remove_edges;
  std::vector<SortedEdge> keep_edges;
  std::vector<SortedEdge> edge_edges;
  std::vector<SortedEdge> common_edges;

  std::vector<SortedFace> remove_faces;
  std::vector<SortedFace> keep_faces;

  void clear() noexcept {
    remove_vertices.clear();
    keep_vertices.clear();
    edge_vertices.clear();
    common_vertices.clear();
    remove_edges.clear();
    keep_edges.clear();
    edge_edges.clear();
    common_edges.clear();
    remove_faces.clear();
    keep_faces.clear();
  }
};

namespace link_detail {

inline void add_vertex_link(const Tetrahedron& tet, std::int32_t vertex,
                            std::vector<std::int32_t>& vertices,
                            std::vector<LinkConditionScratch::SortedEdge>& edges,
                            std::vector<LinkConditionScratch::SortedFace>& faces) {
  std::array<std::int32_t, 3> remainder{};
  std::size_t count = 0;
  for (std::int32_t other : tet.v) {
    if (other != vertex) remainder[count++] = other;
  }
  for (std::size_t i = 0; i < count; ++i) {
    vertices.push_back(remainder[i]);
    for (std::size_t j = i + 1; j < count; ++j) {
      edges.push_back({std::min(remainder[i], remainder[j]), std::max(remainder[i], remainder[j])});
    }
  }
  if (count == 3) {
    LinkConditionScratch::SortedFace face{remainder[0], remainder[1], remainder[2]};
    std::sort(face.begin(), face.end());
    faces.push_back(face);
  }
}

template <class T>
inline void sort_unique(std::vector<T>& items) {
  std::sort(items.begin(), items.end());
  items.erase(std::unique(items.begin(), items.end()), items.end());
}

inline bool accumulate_cell_link(const Tetrahedron& tet, std::int32_t remove, std::int32_t keep,
                                 LinkConditionScratch& scratch) {
  const bool has_remove = vertex_slot(tet, remove) >= 0;
  const bool has_keep = vertex_slot(tet, keep) >= 0;
  if (!has_remove && !has_keep) return true;
  if (has_remove) {
    add_vertex_link(tet, remove, scratch.remove_vertices, scratch.remove_edges,
                    scratch.remove_faces);
  }
  if (has_keep) {
    add_vertex_link(tet, keep, scratch.keep_vertices, scratch.keep_edges, scratch.keep_faces);
  }
  if (has_remove && has_keep) {
    std::array<std::int32_t, 2> remainder{};
    std::size_t count = 0;
    for (std::int32_t other : tet.v) {
      if (other != remove && other != keep) {
        if (count == 2) return false;
        remainder[count++] = other;
      }
    }
    if (count != 2) return false;
    scratch.edge_vertices.push_back(remainder[0]);
    scratch.edge_vertices.push_back(remainder[1]);
    scratch.edge_edges.push_back(
        {std::min(remainder[0], remainder[1]), std::max(remainder[0], remainder[1])});
  }
  return true;
}

inline bool finalize_link_condition(LinkConditionScratch& scratch) {
  sort_unique(scratch.remove_vertices);
  sort_unique(scratch.keep_vertices);
  sort_unique(scratch.edge_vertices);
  std::set_intersection(scratch.remove_vertices.begin(), scratch.remove_vertices.end(),
                        scratch.keep_vertices.begin(), scratch.keep_vertices.end(),
                        std::back_inserter(scratch.common_vertices));
  if (scratch.common_vertices != scratch.edge_vertices) return false;

  sort_unique(scratch.remove_edges);
  sort_unique(scratch.keep_edges);
  sort_unique(scratch.edge_edges);
  std::set_intersection(scratch.remove_edges.begin(), scratch.remove_edges.end(),
                        scratch.keep_edges.begin(), scratch.keep_edges.end(),
                        std::back_inserter(scratch.common_edges));
  if (scratch.common_edges != scratch.edge_edges) return false;

  std::sort(scratch.remove_faces.begin(), scratch.remove_faces.end());
  std::sort(scratch.keep_faces.begin(), scratch.keep_faces.end());
  auto it_r = scratch.remove_faces.begin();
  auto it_k = scratch.keep_faces.begin();
  while (it_r != scratch.remove_faces.end() && it_k != scratch.keep_faces.end()) {
    if (*it_r < *it_k) {
      ++it_r;
    } else if (*it_k < *it_r) {
      ++it_k;
    } else {
      return false;
    }
  }
  return true;
}

}  // namespace link_detail

// Exact 3D simplicial link condition on `cells` (every live cell, hull ghosts
// included, holding `remove` or `keep`).
inline bool link_condition_on_cells(const TetMesh& mesh, std::span<const std::int32_t> cells,
                                    std::int32_t remove, std::int32_t keep,
                                    LinkConditionScratch& scratch) {
  if (remove == keep) return false;
  scratch.clear();
  for (std::int32_t cell : cells) {
    if (!link_detail::accumulate_cell_link(mesh.tet(cell), remove, keep, scratch)) return false;
  }
  return link_detail::finalize_link_condition(scratch);
}

inline bool link_condition_on_cells(const TetMesh& mesh, std::span<const std::int32_t> cells,
                                    std::int32_t remove, std::int32_t keep) {
  LinkConditionScratch scratch;
  return link_condition_on_cells(mesh, cells, remove, keep, scratch);
}

// Exact 3D simplicial link condition over all live cells of `mesh` (hull
// ghosts included).
inline bool full_link_condition(const TetMesh& mesh, std::int32_t remove, std::int32_t keep,
                                LinkConditionScratch& scratch) {
  if (remove == keep) return false;
  scratch.clear();
  const TetrahedralComplex& complex = mesh.complex();
  for (std::size_t slot = 0; slot < complex.tets.size(); ++slot) {
    const std::int32_t id = static_cast<std::int32_t>(slot);
    if (!complex.live(id)) continue;
    if (!link_detail::accumulate_cell_link(mesh.tet(id), remove, keep, scratch)) return false;
  }
  return link_detail::finalize_link_condition(scratch);
}

inline bool full_link_condition(const TetMesh& mesh, std::int32_t remove, std::int32_t keep) {
  LinkConditionScratch scratch;
  return full_link_condition(mesh, remove, keep, scratch);
}

// Exact dyadic oriented determinant of the carrier tetrahedron `vertices[0..3]`.
inline Dyadic exact_oriented_determinant(const TetMesh& mesh, const std::int32_t* vertices) {
  std::array<Dyadic, 3> first{};
  std::array<Dyadic, 3> second{};
  std::array<Dyadic, 3> third{};
  const double* origin = mesh.point(vertices[0]);
  const double* a = mesh.point(vertices[1]);
  const double* b = mesh.point(vertices[2]);
  const double* c = mesh.point(vertices[3]);
  for (int axis = 0; axis < 3; ++axis) {
    const std::size_t idx = static_cast<std::size_t>(axis);
    first[idx] = Dyadic(a[axis]) - Dyadic(origin[axis]);
    second[idx] = Dyadic(b[axis]) - Dyadic(origin[axis]);
    third[idx] = Dyadic(c[axis]) - Dyadic(origin[axis]);
  }
  return first[0] * (second[1] * third[2] - second[2] * third[1]) -
         first[1] * (second[0] * third[2] - second[2] * third[0]) +
         first[2] * (second[0] * third[1] - second[1] * third[0]);
}

// Binds every (source_group, signed_side) to its unique incident volume region
// across all live constrained facets of `mesh`. Returns false if any facet has
// a missing vertex or a source side bounds two distinct regions.
inline bool collect_source_regions(const TetMesh& mesh, std::span<const TetSnapshotFacet> facets,
                                   std::map<std::pair<std::int32_t, int>, std::int32_t>& regions) {
  using IndexedFacet = std::pair<FacetKey, const TetSnapshotFacet*>;
  std::vector<IndexedFacet> indexed_facets;
  indexed_facets.reserve(facets.size());
  for (const TetSnapshotFacet& facet : facets) {
    std::int32_t local[3];
    for (int corner = 0; corner < 3; ++corner) {
      local[corner] = mesh.vertex_slot(facet.vertices[static_cast<std::size_t>(corner)]);
      if (local[corner] < 0) return false;
    }
    indexed_facets.emplace_back(FacetKey::of(local), &facet);
  }
  std::sort(indexed_facets.begin(), indexed_facets.end(),
            [](const IndexedFacet& first, const IndexedFacet& second) {
              return first.first < second.first;
            });
  const auto bind_region = [&](const FacetKey& key, int direction, std::int32_t source,
                               std::int32_t region) {
    auto found = std::lower_bound(indexed_facets.begin(), indexed_facets.end(), key,
                                  [](const IndexedFacet& facet, const FacetKey& requested) {
                                    return facet.first < requested;
                                  });
    for (; found != indexed_facets.end() && found->first == key; ++found) {
      const TetSnapshotFacet& facet = *found->second;
      if (facet.source != source) continue;
      const auto [entry, inserted] =
          regions.emplace(std::pair{source, direction * facet.orientation}, region);
      if (!inserted && entry->second != region) return false;
    }
    return true;
  };
  const TetrahedralComplex& complex = mesh.complex();
  for (std::size_t row = 0; row < complex.tets.size(); ++row) {
    const std::int32_t slot = static_cast<std::int32_t>(row);
    if (!complex.live(slot)) continue;
    const Tetrahedron& cell = mesh.tet(slot);
    if (cell.constrained == 0 || is_ghost(cell)) continue;
    for (int face_slot = 0; face_slot < 4; ++face_slot) {
      const std::int32_t source = complex.constraint(slot, face_slot);
      if (source < 0) continue;
      std::int32_t face[3];
      oriented_facet(cell.v, face_slot, face);
      const FacetKey key = FacetKey::of(face);
      if (!bind_region(key, 1, source, complex.region(slot)) ||
          !bind_region(key.reversed(), -1, source, complex.region(slot))) {
        return false;
      }
    }
  }
  return true;
}

}  // namespace phx::mc
