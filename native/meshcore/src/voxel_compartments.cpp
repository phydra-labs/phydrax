// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Exact 3D voxel compartment adjacency and boundary surface extraction with
// doubled-index lexicographic vertex welding and reflected-affine winding.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "capi_guard.hpp"
#include "phx_multiregion.h"

namespace phx::mc::multiregion {
namespace {

struct DoubledPoint {
  int64_t x;
  int64_t y;
  int64_t z;

  bool operator<(const DoubledPoint& other) const noexcept {
    if (x != other.x) return x < other.x;
    if (y != other.y) return y < other.y;
    return z < other.z;
  }

  bool operator==(const DoubledPoint& other) const noexcept {
    return x == other.x && y == other.y && z == other.z;
  }
};

struct PairKey {
  int32_t lo;
  int32_t hi;

  bool operator==(const PairKey& other) const noexcept { return lo == other.lo && hi == other.hi; }
  bool operator<(const PairKey& other) const noexcept {
    return lo != other.lo ? lo < other.lo : hi < other.hi;
  }
};

struct PairKeyHash {
  std::size_t operator()(const PairKey& k) const noexcept {
    const std::uint64_t key = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.lo)) << 32) |
                              static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.hi));
    return std::hash<std::uint64_t>{}(key);
  }
};

inline std::size_t grid_offset(int64_t i, int64_t j, int64_t k, int64_t ny, int64_t nz) noexcept {
  return static_cast<std::size_t>((i * ny + j) * nz + k);
}

}  // namespace

int32_t voxel_observed_pairs(int64_t nx, int64_t ny, int64_t nz, const int32_t* compartment_code,
                             const uint8_t* valid_mask, int64_t max_pairs, int64_t* out_pair_count,
                             int32_t* out_pairs) {
  if (nx < 0 || ny < 0 || nz < 0 || max_pairs < 0 || out_pair_count == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (!addressable(nx, ny, sizeof(int32_t))) return PHX_MC_RANGE_ERROR;
  const int64_t xy = nx * ny;
  if (!addressable(xy, nz, sizeof(int32_t))) return PHX_MC_RANGE_ERROR;
  const int64_t total = xy * nz;
  if (total > 0 && (compartment_code == nullptr || valid_mask == nullptr)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (max_pairs > 0 && out_pairs == nullptr) return PHX_MC_INVALID_ARGUMENT;

  if (nx == 0 || ny == 0 || nz == 0) {
    *out_pair_count = 0;
    return PHX_MC_OK;
  }

  std::unordered_set<PairKey, PairKeyHash> unique_pairs;
  bool has_last = false;
  PairKey last_key{0, 0};
  const auto record = [&](int32_t a, int32_t b) {
    if (a < 0 || b < 0 || a == b) return;
    const PairKey key = a < b ? PairKey{a, b} : PairKey{b, a};
    if (has_last && key == last_key) return;
    unique_pairs.insert(key);
    last_key = key;
    has_last = true;
  };

  // Axis 0
  for (int64_t i = 0; i + 1 < nx; ++i) {
    for (int64_t j = 0; j < ny; ++j) {
      for (int64_t k = 0; k < nz; ++k) {
        const std::size_t o0 = grid_offset(i, j, k, ny, nz);
        const std::size_t o1 = grid_offset(i + 1, j, k, ny, nz);
        if (valid_mask[o0] != 0 && valid_mask[o1] != 0) {
          record(compartment_code[o0], compartment_code[o1]);
        }
      }
    }
  }
  // Axis 1
  for (int64_t i = 0; i < nx; ++i) {
    for (int64_t j = 0; j + 1 < ny; ++j) {
      for (int64_t k = 0; k < nz; ++k) {
        const std::size_t o0 = grid_offset(i, j, k, ny, nz);
        const std::size_t o1 = grid_offset(i, j + 1, k, ny, nz);
        if (valid_mask[o0] != 0 && valid_mask[o1] != 0) {
          record(compartment_code[o0], compartment_code[o1]);
        }
      }
    }
  }
  // Axis 2
  for (int64_t i = 0; i < nx; ++i) {
    for (int64_t j = 0; j < ny; ++j) {
      for (int64_t k = 0; k + 1 < nz; ++k) {
        const std::size_t o0 = grid_offset(i, j, k, ny, nz);
        const std::size_t o1 = grid_offset(i, j, k + 1, ny, nz);
        if (valid_mask[o0] != 0 && valid_mask[o1] != 0) {
          record(compartment_code[o0], compartment_code[o1]);
        }
      }
    }
  }

  std::vector<PairKey> pairs(unique_pairs.begin(), unique_pairs.end());
  std::sort(pairs.begin(), pairs.end());

  *out_pair_count = static_cast<int64_t>(pairs.size());
  if (static_cast<int64_t>(pairs.size()) > max_pairs) return PHX_MC_CAPACITY_EXCEEDED;
  for (std::size_t idx = 0; idx < pairs.size(); ++idx) {
    out_pairs[2 * idx] = pairs[idx].lo;
    out_pairs[2 * idx + 1] = pairs[idx].hi;
  }
  return PHX_MC_OK;
}

int32_t voxel_compartment_extract(int64_t nx, int64_t ny, int64_t nz,
                                  const int32_t* compartment_code, const uint8_t* valid_mask,
                                  int64_t interface_count, const int32_t* interface_first_code,
                                  const int32_t* interface_second_code,
                                  int32_t reflected_world_frame, int64_t max_vertices,
                                  int64_t max_triangles, int64_t* out_total_vertices,
                                  int64_t* out_total_triangles, int64_t* out_vertex_offsets,
                                  int64_t* out_triangle_offsets, int64_t* out_lower_face_counts,
                                  double* out_index_coords, int64_t* out_triangles) {
  if (nx < 0 || ny < 0 || nz < 0 || interface_count < 0 || max_vertices < 0 || max_triangles < 0 ||
      out_total_vertices == nullptr || out_total_triangles == nullptr ||
      out_vertex_offsets == nullptr || out_triangle_offsets == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (!addressable(nx, ny, sizeof(int32_t))) return PHX_MC_RANGE_ERROR;
  const int64_t xy = nx * ny;
  if (!addressable(xy, nz, sizeof(int32_t))) return PHX_MC_RANGE_ERROR;
  const int64_t total = xy * nz;
  if (total > 0 && (compartment_code == nullptr || valid_mask == nullptr)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (interface_count > 0 && (interface_first_code == nullptr || interface_second_code == nullptr ||
                              out_lower_face_counts == nullptr)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (max_vertices > 0 && out_index_coords == nullptr) return PHX_MC_INVALID_ARGUMENT;
  if (max_triangles > 0 && out_triangles == nullptr) return PHX_MC_INVALID_ARGUMENT;

  const std::size_t ic = static_cast<std::size_t>(interface_count);
  std::unordered_map<PairKey, std::size_t, PairKeyHash> pair_to_iface;
  pair_to_iface.reserve(ic * 2 + 1);
  for (std::size_t m = 0; m < ic; ++m) {
    const int32_t a = interface_first_code[m];
    const int32_t b = interface_second_code[m];
    if (a < 0 || b < 0 || a == b) return PHX_MC_INVALID_ARGUMENT;
    const PairKey key = a < b ? PairKey{a, b} : PairKey{b, a};
    if (!pair_to_iface.emplace(key, m).second) return PHX_MC_INVALID_ARGUMENT;
  }

  using QuadLoop = std::array<DoubledPoint, 4>;
  std::vector<std::vector<QuadLoop>> loops(ic);
  std::vector<int64_t> lower_counts(ic, 0);

  constexpr std::array<std::array<int, 2>, 3> kAxes = {{{1, 2}, {2, 0}, {0, 1}}};
  constexpr std::array<std::array<int64_t, 2>, 4> kCornerSigns = {
      {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}}};
  const bool reflected = (reflected_world_frame != 0);

  if (nx > 0 && ny > 0 && nz > 0 && ic > 0) {
    for (int axis = 0; axis < 3; ++axis) {
      const int64_t lim0 = (axis == 0) ? (nx - 1) : nx;
      const int64_t lim1 = (axis == 1) ? (ny - 1) : ny;
      const int64_t lim2 = (axis == 2) ? (nz - 1) : nz;
      const int di = (axis == 0) ? 1 : 0;
      const int dj = (axis == 1) ? 1 : 0;
      const int dk = (axis == 2) ? 1 : 0;
      const int first_axis = kAxes[static_cast<std::size_t>(axis)][0];
      const int second_axis = kAxes[static_cast<std::size_t>(axis)][1];

      for (int64_t i = 0; i < lim0; ++i) {
        for (int64_t j = 0; j < lim1; ++j) {
          for (int64_t k = 0; k < lim2; ++k) {
            const std::size_t o0 = grid_offset(i, j, k, ny, nz);
            const std::size_t o1 = grid_offset(i + di, j + dj, k + dk, ny, nz);
            if (valid_mask[o0] == 0 || valid_mask[o1] == 0) continue;
            const int32_t c0 = compartment_code[o0];
            const int32_t c1 = compartment_code[o1];
            if (c0 < 0 || c1 < 0 || c0 == c1) continue;
            const PairKey key = c0 < c1 ? PairKey{c0, c1} : PairKey{c1, c0};
            const auto it = pair_to_iface.find(key);
            if (it == pair_to_iface.end()) continue;
            const std::size_t m = it->second;

            std::array<int64_t, 3> center = {2 * i, 2 * j, 2 * k};
            center[static_cast<std::size_t>(axis)] += 1;
            QuadLoop quad{};
            for (std::size_t corner = 0; corner < 4; ++corner) {
              std::array<int64_t, 3> pt = center;
              pt[static_cast<std::size_t>(first_axis)] += kCornerSigns[corner][0];
              pt[static_cast<std::size_t>(second_axis)] += kCornerSigns[corner][1];
              quad[corner] = DoubledPoint{pt[0], pt[1], pt[2]};
            }
            const bool is_first = (c0 == interface_first_code[m]);
            if (is_first) ++lower_counts[m];
            const bool reverse = (!is_first) ^ reflected;
            if (reverse) {
              std::reverse(quad.begin(), quad.end());
            }
            loops[m].push_back(quad);
          }
        }
      }
    }
  }

  std::vector<std::vector<DoubledPoint>> unique_verts(ic);
  int64_t total_verts = 0;
  int64_t total_tris = 0;
  out_vertex_offsets[0] = 0;
  out_triangle_offsets[0] = 0;

  for (std::size_t m = 0; m < ic; ++m) {
    out_lower_face_counts[m] = lower_counts[m];
    auto& verts = unique_verts[m];
    verts.reserve(loops[m].size() * 4);
    for (const auto& quad : loops[m]) {
      for (const auto& pt : quad)
        verts.push_back(pt);
    }
    std::sort(verts.begin(), verts.end());
    verts.erase(std::unique(verts.begin(), verts.end()), verts.end());
    total_verts += static_cast<int64_t>(verts.size());
    total_tris += static_cast<int64_t>(loops[m].size()) * 2;
    out_vertex_offsets[m + 1] = total_verts;
    out_triangle_offsets[m + 1] = total_tris;
  }

  *out_total_vertices = total_verts;
  *out_total_triangles = total_tris;
  if (total_verts > max_vertices || total_tris > max_triangles) {
    return PHX_MC_CAPACITY_EXCEEDED;
  }

  for (std::size_t m = 0; m < ic; ++m) {
    const auto& verts = unique_verts[m];
    const int64_t v_base = out_vertex_offsets[m];
    for (std::size_t idx = 0; idx < verts.size(); ++idx) {
      const std::size_t dst = static_cast<std::size_t>(v_base + static_cast<int64_t>(idx)) * 3;
      out_index_coords[dst] = static_cast<double>(verts[idx].x) * 0.5;
      out_index_coords[dst + 1] = static_cast<double>(verts[idx].y) * 0.5;
      out_index_coords[dst + 2] = static_cast<double>(verts[idx].z) * 0.5;
    }

    int64_t t_cursor = out_triangle_offsets[m];
    for (const auto& quad : loops[m]) {
      std::array<int64_t, 4> ids{};
      for (std::size_t c = 0; c < 4; ++c) {
        const auto it = std::lower_bound(verts.begin(), verts.end(), quad[c]);
        ids[c] = static_cast<int64_t>(it - verts.begin());
      }
      const std::size_t d0 = static_cast<std::size_t>(t_cursor) * 3;
      out_triangles[d0] = ids[0];
      out_triangles[d0 + 1] = ids[1];
      out_triangles[d0 + 2] = ids[2];
      const std::size_t d1 = static_cast<std::size_t>(t_cursor + 1) * 3;
      out_triangles[d1] = ids[0];
      out_triangles[d1 + 1] = ids[2];
      out_triangles[d1 + 2] = ids[3];
      t_cursor += 2;
    }
  }
  return PHX_MC_OK;
}

}  // namespace phx::mc::multiregion
