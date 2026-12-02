//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Dyadic, orientation-preserving same-family templates. No allocation is needed:
// callers query the known counts, then supply storage. Every child is an affine
// image in the parent reference, including apex-preserving pyramid restrictions.
#include <algorithm>
#include <cstdint>
#include <cstring>

#include "capi_guard.hpp"
#include "phydrax_meshcore.h"
namespace phx::mc {
int32_t quad_template_counts(int32_t axial, int32_t index, int32_t* counts);
int32_t quad_template(int32_t axial, int32_t index, int64_t capacity, double* references);
}  // namespace phx::mc
namespace {
constexpr double tet[4][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
constexpr double hex[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
                              {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
constexpr double prism[6][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {0, 1, 1}};
constexpr double pyramid[5][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0.5, 0.5, 1}};
const double* vertices(int32_t kind) {
  switch (kind) {
    case PHX_MC_MIXED_TETRAHEDRON:
      return &tet[0][0];
    case PHX_MC_MIXED_HEXAHEDRON:
      return &hex[0][0];
    case PHX_MC_MIXED_PRISM:
      return &prism[0][0];
    case PHX_MC_MIXED_PYRAMID:
      return &pyramid[0][0];
    default:
      return nullptr;
  }
}
int32_t arity(int32_t kind) {
  switch (kind) {
    case PHX_MC_MIXED_TETRAHEDRON:
      return 4;
    case PHX_MC_MIXED_HEXAHEDRON:
      return 8;
    case PHX_MC_MIXED_PRISM:
      return 6;
    case PHX_MC_MIXED_PYRAMID:
      return 5;
    default:
      return 0;
  }
}
int32_t template_count(int32_t kind, int32_t axial) {
  switch (kind) {
    case PHX_MC_MIXED_TETRAHEDRON:
      return 11;
    case PHX_MC_MIXED_HEXAHEDRON:
      return axial ? 8 : 4;
    case PHX_MC_MIXED_PRISM:
      return axial ? 10 : 5;
    case PHX_MC_MIXED_PYRAMID:
      return 4;
    default:
      return 0;
  }
}
int32_t child_count(int32_t kind, int32_t axial, int32_t index) {
  if (index == 0) return 1;
  if (kind == PHX_MC_MIXED_TETRAHEDRON) return index >= 8 ? 8 : index == 7 ? 4 : 2;
  if (kind == PHX_MC_MIXED_HEXAHEDRON) {
    constexpr int masks[] = {3, 1, 2, 7, 4, 5, 6};
    int mask = masks[index - 1];
    return 1 << ((mask & 1) + ((mask >> 1) & 1) + ((mask >> 2) & 1));
  }
  if (kind == PHX_MC_MIXED_PYRAMID) return index == 1 ? 4 : 2;
  if (kind == PHX_MC_MIXED_PRISM) {
    if (axial && index == 9) return 2;
    int base = axial ? (index - 1) / 2 : index - 1;
    int intervals = axial && index % 2 == 0 ? 2 : 1;
    return (base == 0 ? 4 : 2) * intervals;
  }
  return 0;
}
struct MixedTemplateCounts {
  int32_t templates, children, corners;
  void publish(int32_t* slots) const {
    slots[PHX_MC_MIXED_TEMPLATE_COUNT] = templates;
    slots[PHX_MC_MIXED_CHILD_COUNT] = children;
    slots[PHX_MC_MIXED_CORNER_COUNT] = corners;
  }
  static MixedTemplateCounts from_slots(const int32_t* slots) {
    return {slots[PHX_MC_MIXED_TEMPLATE_COUNT], slots[PHX_MC_MIXED_CHILD_COUNT],
            slots[PHX_MC_MIXED_CORNER_COUNT]};
  }
};

void tetrahedron_red_template(int32_t index, int width, double* references) {
  // Four corner tetrahedra and a four-tetrahedron partition of the central
  // octahedron. All three diagonals have identical red-refined face traces;
  // the topology selector chooses their scientific midpoint identity.
  constexpr double points[10][3] = {{0, 0, 0},     {1, 0, 0},    {0, 1, 0},   {0, 0, 1},
                                    {0.5, 0, 0},   {0, 0.5, 0},  {0, 0, 0.5}, {0.5, 0.5, 0},
                                    {0.5, 0, 0.5}, {0, 0.5, 0.5}};
  constexpr int corner_children[4][4] = {{0, 4, 5, 6}, {4, 1, 7, 8}, {5, 7, 2, 9}, {6, 8, 9, 3}};
  // Diagonal endpoints followed by the positively oriented equatorial ring.
  constexpr int octahedra[3][6] = {{4, 9, 5, 6, 8, 7}, {5, 8, 4, 7, 9, 6}, {6, 7, 4, 5, 9, 8}};
  const auto& central = octahedra[index - 8];
  for (int child = 0; child < 8; ++child)
    for (int vertex = 0; vertex < 4; ++vertex) {
      const int point = child < 4    ? corner_children[child][vertex]
                        : vertex < 2 ? central[vertex]
                                     : central[2 + (child - 4 + vertex - 2) % 4];
      std::copy(points[point], points[point] + 3, references + child * width + 3 * vertex);
    }
}

void tetrahedron_interior_template(const double* source, int width, double* references) {
  for (int child = 0; child < 4; ++child) {
    std::memcpy(references + child * width, source, width * sizeof(double));
    for (int axis = 0; axis < 3; ++axis)
      references[child * width + 3 * child + axis] = 0.25;
  }
}

void tetrahedron_edge_template(int32_t index, const double* source, int width, double* references) {
  constexpr int edges[6][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
  const int a = edges[index - 1][0], b = edges[index - 1][1];
  std::memcpy(references, source, width * sizeof(double));
  std::memcpy(references + width, source, width * sizeof(double));
  for (int axis = 0; axis < 3; ++axis) {
    references[3 * b + axis] = (source[3 * a + axis] + source[3 * b + axis]) / 2;
    references[width + 3 * a + axis] = references[3 * b + axis];
  }
}

void tensor_template(int32_t kind, int32_t index, int corners, const double* source, int width,
                     double* references) {
  constexpr int masks[] = {3, 1, 2, 7, 4, 5, 6};
  const int mask = masks[index - 1];
  int child = 0;
  for (int x = 0; x < (mask & 1 ? 2 : 1); ++x)
    for (int y = 0; y < (mask & 2 ? 2 : 1); ++y)
      for (int z = 0; z < (mask & 4 ? 2 : 1); ++z) {
        const int start[3] = {x, y, z};
        for (int vertex = 0; vertex < corners; ++vertex)
          for (int axis = 0; axis < 3; ++axis) {
            const double scale = mask & (1 << axis) ? 0.5 : 1;
            references[child * width + 3 * vertex + axis] =
                source[3 * vertex + axis] * scale + start[axis] * scale;
          }
        if (kind == PHX_MC_MIXED_PYRAMID)
          std::copy(source + 12, source + 15, references + child * width + 12);
        ++child;
      }
}

void prism_template(int32_t axial, int32_t index, const double* source, int width,
                    double* references) {
  if (axial && index == 9) {
    for (int child = 0; child < 2; ++child)
      for (int vertex = 0; vertex < 6; ++vertex)
        for (int axis = 0; axis < 3; ++axis)
          references[child * width + 3 * vertex + axis] =
              axis == 2 ? source[3 * vertex + axis] / 2 + child * 0.5 : source[3 * vertex + axis];
    return;
  }
  const int base = axial ? (index - 1) / 2 : index - 1;
  const int intervals = axial && index % 2 == 0 ? 2 : 1;
  const double red[4][3][2] = {{{0, 0}, {0.5, 0}, {0, 0.5}},
                               {{0.5, 0}, {1, 0}, {0.5, 0.5}},
                               {{0, 0.5}, {0.5, 0.5}, {0, 1}},
                               {{0.5, 0}, {0.5, 0.5}, {0, 0.5}}};
  double triangles[4][3][2];
  int n = 4;
  if (base == 0)
    std::memcpy(triangles, red, sizeof(red));
  else {
    constexpr int edges[3][2] = {{0, 1}, {1, 2}, {0, 2}};
    const int a = edges[base - 1][0], b = edges[base - 1][1];
    n = 2;
    for (int child = 0; child < 2; ++child)
      for (int vertex = 0; vertex < 3; ++vertex)
        for (int axis = 0; axis < 2; ++axis)
          triangles[child][vertex][axis] =
              (child == 0 && vertex == b) || (child == 1 && vertex == a)
                  ? (prism[a][axis] + prism[b][axis]) / 2
                  : prism[vertex][axis];
  }
  int child = 0;
  for (int interval = 0; interval < intervals; ++interval)
    for (int triangle = 0; triangle < n; ++triangle) {
      for (int vertex = 0; vertex < 6; ++vertex) {
        references[child * width + 3 * vertex] = triangles[triangle][vertex % 3][0];
        references[child * width + 3 * vertex + 1] = triangles[triangle][vertex % 3][1];
        const int layer_offset = vertex / 3;
        references[child * width + 3 * vertex + 2] =
            (interval + layer_offset) / static_cast<double>(intervals);
      }
      ++child;
    }
}
}  // namespace

extern "C" int32_t phx_mc_mixed_template_counts(int32_t kind, int32_t axial, int32_t index,
                                                int32_t* counts) {
  return phx::mc::guarded([&]() -> int32_t {
    if (kind == PHX_MC_MIXED_QUADRILATERAL)
      return phx::mc::quad_template_counts(axial, index, counts);
    if (!counts || axial < 0 || axial > 1 || template_count(kind, axial) == 0 || index < 0 ||
        index >= template_count(kind, axial))
      return PHX_MC_INVALID_ARGUMENT;
    MixedTemplateCounts{template_count(kind, axial), child_count(kind, axial, index), arity(kind)}
        .publish(counts);
    return PHX_MC_OK;
  });
}

extern "C" int32_t phx_mc_mixed_template(int32_t kind, int32_t axial, int32_t index,
                                         int64_t capacity, double* references) {
  return phx::mc::guarded([&]() -> int32_t {
    if (kind == PHX_MC_MIXED_QUADRILATERAL)
      return phx::mc::quad_template(axial, index, capacity, references);
    int32_t slots[PHX_MC_MIXED_TEMPLATE_COUNTS];
    if (phx_mc_mixed_template_counts(kind, axial, index, slots) != PHX_MC_OK || !references ||
        capacity < 0)
      return PHX_MC_INVALID_ARGUMENT;
    const auto counts = MixedTemplateCounts::from_slots(slots);
    const int64_t entries = int64_t{counts.children} * counts.corners * 3;
    if (capacity < entries) return PHX_MC_CAPACITY_EXCEEDED;
    const double* source = vertices(kind);
    const int width = counts.corners * 3;
    if (index == 0) {
      std::memcpy(references, source, width * sizeof(double));
      return PHX_MC_OK;
    }
    switch (kind) {
      case PHX_MC_MIXED_TETRAHEDRON:
        if (index >= 8)
          tetrahedron_red_template(index, width, references);
        else if (index == 7)
          tetrahedron_interior_template(source, width, references);
        else
          tetrahedron_edge_template(index, source, width, references);
        break;
      case PHX_MC_MIXED_HEXAHEDRON:
      case PHX_MC_MIXED_PYRAMID:
        tensor_template(kind, index, counts.corners, source, width, references);
        break;
      case PHX_MC_MIXED_PRISM:
        prism_template(axial, index, source, width, references);
        break;
      default:
        return PHX_MC_INVALID_ARGUMENT;
    }
    return PHX_MC_OK;
  });
}
