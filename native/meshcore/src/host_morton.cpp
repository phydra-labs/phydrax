//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Layer 0 host spatial utilities:
// - Bit-exact 1D/2D/3D uint64 Morton encoding (morton_encode_integer);
// - Iterative ripple 2:1 AMR forest balance closure with periodic wrap;
// - Batched exact Shewchuk orient3d point-in-tetrahedron classification.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "capi_guard.hpp"
#include "floating_point_mode.hpp"
#include "parallel.hpp"
#include "phx_geom_base.h"
#include "predicates.hpp"
#include "wide_integer.hpp"

namespace {

inline uint64_t split_by_2(uint64_t x) noexcept {
  x &= UINT64_C(0x00000000FFFFFFFF);
  x = (x | (x << 16)) & UINT64_C(0x0000FFFF0000FFFF);
  x = (x | (x << 8)) & UINT64_C(0x00FF00FF00FF00FF);
  x = (x | (x << 4)) & UINT64_C(0x0F0F0F0F0F0F0F0F);
  x = (x | (x << 2)) & UINT64_C(0x3333333333333333);
  x = (x | (x << 1)) & UINT64_C(0x5555555555555555);
  return x;
}

inline uint64_t split_by_3(uint64_t x) noexcept {
  x &= UINT64_C(0x00000000001FFFFF);
  x = (x | (x << 32)) & UINT64_C(0x001F00000000FFFF);
  x = (x | (x << 16)) & UINT64_C(0x001F0000FF0000FF);
  x = (x | (x << 8)) & UINT64_C(0x100F00F00F00F00F);
  x = (x | (x << 4)) & UINT64_C(0x10C30C30C30C30C3);
  x = (x | (x << 2)) & UINT64_C(0x1249249249249249);
  return x;
}

inline uint64_t encode_morton_point(int32_t dim, int32_t bits_per_axis,
                                    const uint64_t* coords) noexcept {
  const uint64_t mask = (UINT64_C(1) << bits_per_axis) - UINT64_C(1);
  switch (dim) {
    case 1:
      return coords[0] & mask;
    case 2:
      return split_by_2(coords[0] & mask) | (split_by_2(coords[1] & mask) << 1);
    case 3:
      return split_by_3(coords[0] & mask) | (split_by_3(coords[1] & mask) << 1) |
             (split_by_3(coords[2] & mask) << 2);
    default:
      return 0;
  }
}

struct AmrLeaf {
  int64_t key = 0;
  int64_t level = 0;
  int64_t coords[3] = {0, 0, 0};
};

inline int64_t amr_node_key(int32_t dim, int32_t maximum_level, const int64_t root_shape[3],
                            int64_t level, const int64_t coords[3]) noexcept {
  const int64_t shift = static_cast<int64_t>(maximum_level) - level;
  uint64_t local[3] = {0, 0, 0};
  int64_t root = 0;
  const uint64_t local_mask =
      maximum_level > 0 ? ((UINT64_C(1) << maximum_level) - UINT64_C(1)) : UINT64_C(0);
  for (int32_t axis = 0; axis < dim; ++axis) {
    const int64_t anchor = coords[axis] << shift;
    const int64_t r = anchor >> maximum_level;
    root = root * root_shape[axis] + r;
    local[axis] = static_cast<uint64_t>(anchor) & local_mask;
  }
  if (maximum_level == 0) {
    return root;
  }
  const uint64_t morton = encode_morton_point(dim, maximum_level, local);
  return (root << (dim * maximum_level)) | static_cast<int64_t>(morton);
}

std::vector<std::array<int64_t, 3>> build_balance_directions(int32_t dim, int32_t stencil) {
  int32_t codimension = 1;
  switch (stencil) {
    case PHX_MC_AMR_STENCIL_FACE:
      codimension = 1;
      break;
    case PHX_MC_AMR_STENCIL_EDGE:
      codimension = std::min<int32_t>(2, dim);
      break;
    case PHX_MC_AMR_STENCIL_CORNER:
      codimension = dim;
      break;
    default:
      break;
  }
  std::vector<std::array<int64_t, 3>> dirs;
  int32_t total = 1;
  for (int32_t a = 0; a < dim; ++a)
    total *= 3;
  dirs.reserve(static_cast<std::size_t>(total));
  for (int32_t code = 0; code < total; ++code) {
    std::array<int64_t, 3> offset = {0, 0, 0};
    int32_t tmp = code;
    int32_t support = 0;
    for (int32_t axis = dim - 1; axis >= 0; --axis) {
      const int64_t digit = static_cast<int64_t>(tmp % 3) - 1;
      tmp /= 3;
      offset[static_cast<std::size_t>(axis)] = digit;
      if (digit != 0) ++support;
    }
    if (support >= 1 && support <= codimension) {
      dirs.push_back(offset);
    }
  }
  return dirs;
}

inline int64_t locate_leaf_slot(const std::vector<AmrLeaf>& leaves, int64_t query_key) noexcept {
  const auto it =
      std::upper_bound(leaves.begin(), leaves.end(), query_key,
                       [](int64_t key, const AmrLeaf& leaf) noexcept { return key < leaf.key; });
  return static_cast<int64_t>(it - leaves.begin()) - 1;
}

inline int8_t point_in_tet_one(const double* p, const double* tet, bool strict_interior) noexcept {
  const double* a = tet;
  const double* b = tet + 3;
  const double* c = tet + 6;
  const double* d = tet + 9;
  const int orient = phx::mc::orient3d_filtered(a, b, c, d);
  if (orient == 0) return 0;

  const auto check_face = [&](const double* x0, const double* x1, const double* x2,
                              const double* x3) noexcept -> bool {
    const int sign = phx::mc::orient3d_filtered(x0, x1, x2, x3);
    return strict_interior ? (sign == orient) : (sign == 0 || sign == orient);
  };

  if (!check_face(p, b, c, d)) return 0;
  if (!check_face(a, p, c, d)) return 0;
  if (!check_face(a, b, p, d)) return 0;
  if (!check_face(a, b, c, p)) return 0;
  return 1;
}

}  // namespace

extern "C" {

int32_t phx_mc_morton_encode_u64(int32_t dim, int32_t bits_per_axis, int64_t count,
                                 const uint64_t* coords, uint64_t* out_codes) {
  return phx::mc::guarded([&]() -> int32_t {
    if (dim < 1 || dim > 3 || bits_per_axis < 1 || dim * bits_per_axis > 63 || count < 0 ||
        !phx::mc::addressable(count, dim, sizeof(uint64_t)) ||
        (count > 0 && (coords == nullptr || out_codes == nullptr))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const uint64_t mask = (UINT64_C(1) << bits_per_axis) - UINT64_C(1);
    switch (dim) {
      case 1:
        for (int64_t i = 0; i < count; ++i) {
          out_codes[i] = coords[i] & mask;
        }
        break;
      case 2:
        for (int64_t i = 0; i < count; ++i) {
          const uint64_t* row = coords + 2 * i;
          out_codes[i] = split_by_2(row[0] & mask) | (split_by_2(row[1] & mask) << 1);
        }
        break;
      case 3:
        for (int64_t i = 0; i < count; ++i) {
          const uint64_t* row = coords + 3 * i;
          out_codes[i] = split_by_3(row[0] & mask) | (split_by_3(row[1] & mask) << 1) |
                         (split_by_3(row[2] & mask) << 2);
        }
        break;
      default:
        return PHX_MC_INVALID_ARGUMENT;
    }
    return PHX_MC_OK;
  });
}

int32_t phx_mc_amr_balance_2to1(int32_t dim, int32_t maximum_level, int32_t stencil,
                                const int64_t* root_shape, const uint8_t* periodic_axes,
                                int64_t in_count, const int64_t* in_levels,
                                const int64_t* in_coords, int64_t max_leaves_limit,
                                int64_t out_capacity, int64_t* out_levels, int64_t* out_coords,
                                int64_t* out_keys, int64_t* out_count, int64_t* out_refinements) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_count != nullptr) *out_count = 0;
    if (out_refinements != nullptr) *out_refinements = 0;
    if (dim < 1 || dim > 3 || maximum_level < 0 || stencil < PHX_MC_AMR_STENCIL_FACE ||
        stencil > PHX_MC_AMR_STENCIL_CORNER || root_shape == nullptr || periodic_axes == nullptr ||
        out_count == nullptr || in_count < 0 || max_leaves_limit < 0 || out_capacity < 0 ||
        !phx::mc::addressable(in_count, dim, sizeof(int64_t)) ||
        !phx::mc::addressable(out_capacity, dim, sizeof(int64_t)) ||
        (in_count > 0 && (in_levels == nullptr || in_coords == nullptr))) {
      return PHX_MC_INVALID_ARGUMENT;
    }

    int64_t shape[3] = {1, 1, 1};
    uint8_t periodic[3] = {0, 0, 0};
    int64_t root_count = 1;
    for (int32_t axis = 0; axis < dim; ++axis) {
      if (root_shape[axis] <= 0) return PHX_MC_INVALID_ARGUMENT;
      shape[axis] = root_shape[axis];
      periodic[axis] = periodic_axes[axis] != 0 ? uint8_t{1} : uint8_t{0};
      if (!phx::mc::checked_multiply(root_count, shape[axis], root_count)) {
        return PHX_MC_INVALID_ARGUMENT;
      }
    }
    const int root_bits =
        root_count > 1 ? (64 - std::countl_zero(static_cast<uint64_t>(root_count - 1))) : 0;
    if (root_bits + dim * maximum_level + 1 > 62) {
      return PHX_MC_INVALID_ARGUMENT;
    }

    if (in_count == 0) {
      return PHX_MC_OK;
    }
    if (max_leaves_limit > 0 && in_count > max_leaves_limit) {
      *out_count = in_count;
      return PHX_MC_CAPACITY_EXCEEDED;
    }

    std::vector<AmrLeaf> leaves(static_cast<std::size_t>(in_count));
    for (int64_t i = 0; i < in_count; ++i) {
      const int64_t lvl = in_levels[i];
      if (lvl < 0 || lvl > maximum_level) return PHX_MC_INVALID_INPUT;
      AmrLeaf leaf{};
      leaf.level = lvl;
      for (int32_t axis = 0; axis < dim; ++axis) {
        const int64_t extent = shape[axis] << lvl;
        const int64_t coord = in_coords[i * dim + axis];
        if (coord < 0 || coord >= extent) return PHX_MC_INVALID_INPUT;
        leaf.coords[axis] = coord;
      }
      leaf.key = amr_node_key(dim, maximum_level, shape, lvl, leaf.coords);
      leaves[static_cast<std::size_t>(i)] = leaf;
    }

    const auto by_key = [](const AmrLeaf& a, const AmrLeaf& b) noexcept { return a.key < b.key; };
    std::stable_sort(leaves.begin(), leaves.end(), by_key);

    // When input leaves are disjoint Morton intervals, refining any leaf in-place
    // into its 2^dim children in Morton digit order preserves strict sorted order
    // without re-sorting each ripple iteration.
    bool disjoint_intervals = true;
    for (std::size_t i = 0; i + 1 < leaves.size(); ++i) {
      const int64_t span = int64_t{1} << (dim * (maximum_level - leaves[i].level));
      if (leaves[i + 1].key < leaves[i].key + span) {
        disjoint_intervals = false;
        break;
      }
    }

    const auto directions = build_balance_directions(dim, stencil);
    const int64_t child_count = int64_t{1} << dim;
    const int64_t growth_per_leaf = child_count - 1;
    int64_t total_refinements = 0;

    std::vector<uint8_t> violating;
    std::vector<AmrLeaf> next_leaves;

    while (true) {
      const std::size_t current_size = leaves.size();
      violating.assign(current_size, uint8_t{0});
      int64_t violating_count = 0;

      for (std::size_t i = 0; i < current_size; ++i) {
        const AmrLeaf& src = leaves[i];
        if (src.level < 2) continue;
        int64_t extent[3] = {1, 1, 1};
        for (int32_t axis = 0; axis < dim; ++axis) {
          extent[axis] = shape[axis] << src.level;
        }
        for (const auto& dir : directions) {
          int64_t shifted[3] = {0, 0, 0};
          bool inside = true;
          for (int32_t axis = 0; axis < dim; ++axis) {
            int64_t c = src.coords[axis] + dir[static_cast<std::size_t>(axis)];
            if (periodic[axis] != 0) {
              if (c < 0) {
                c += extent[axis];
              } else if (c >= extent[axis]) {
                c -= extent[axis];
              }
            } else if (c < 0 || c >= extent[axis]) {
              inside = false;
              break;
            }
            shifted[axis] = c;
          }
          if (!inside) continue;
          const int64_t query_key = amr_node_key(dim, maximum_level, shape, src.level, shifted);
          const int64_t slot = locate_leaf_slot(leaves, query_key);
          if (slot >= 0 && static_cast<std::size_t>(slot) < current_size &&
              leaves[static_cast<std::size_t>(slot)].level < src.level - 1) {
            auto& flag = violating[static_cast<std::size_t>(slot)];
            if (flag == 0) {
              flag = 1;
              ++violating_count;
            }
          }
        }
      }

      if (violating_count == 0) break;

      int64_t delta = 0;
      if (!phx::mc::checked_multiply(violating_count, growth_per_leaf, delta) ||
          static_cast<int64_t>(current_size) > std::numeric_limits<int64_t>::max() - delta) {
        return PHX_MC_INDEX_RANGE_ERROR;
      }
      const int64_t next_count = static_cast<int64_t>(current_size) + delta;
      if (max_leaves_limit > 0 && next_count > max_leaves_limit) {
        *out_count = next_count;
        if (out_refinements != nullptr) *out_refinements = total_refinements + violating_count;
        return PHX_MC_CAPACITY_EXCEEDED;
      }
      if (!phx::mc::addressable(next_count, dim, sizeof(int64_t))) {
        return PHX_MC_INDEX_RANGE_ERROR;
      }

      total_refinements += violating_count;
      next_leaves.clear();
      next_leaves.reserve(static_cast<std::size_t>(next_count));
      for (std::size_t i = 0; i < current_size; ++i) {
        const AmrLeaf& leaf = leaves[i];
        if (violating[i] == 0) {
          next_leaves.push_back(leaf);
          continue;
        }
        const int64_t child_level = leaf.level + 1;
        for (int64_t digit = 0; digit < child_count; ++digit) {
          AmrLeaf child{};
          child.level = child_level;
          for (int32_t axis = 0; axis < dim; ++axis) {
            child.coords[axis] = (leaf.coords[axis] << 1) | ((digit >> axis) & int64_t{1});
          }
          child.key = amr_node_key(dim, maximum_level, shape, child_level, child.coords);
          next_leaves.push_back(child);
        }
      }
      if (!disjoint_intervals) {
        std::stable_sort(next_leaves.begin(), next_leaves.end(), by_key);
      }
      leaves.swap(next_leaves);
    }

    const int64_t final_count = static_cast<int64_t>(leaves.size());
    *out_count = final_count;
    if (out_refinements != nullptr) *out_refinements = total_refinements;
    if (out_capacity == 0 && out_levels == nullptr && out_coords == nullptr) {
      return PHX_MC_OK;
    }
    if (out_capacity < final_count) {
      return PHX_MC_CAPACITY_EXCEEDED;
    }
    if (out_levels == nullptr || out_coords == nullptr) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int64_t i = 0; i < final_count; ++i) {
      const AmrLeaf& leaf = leaves[static_cast<std::size_t>(i)];
      out_levels[i] = leaf.level;
      for (int32_t axis = 0; axis < dim; ++axis) {
        out_coords[i * dim + axis] = leaf.coords[axis];
      }
      if (out_keys != nullptr) {
        out_keys[i] = leaf.key;
      }
    }
    return PHX_MC_OK;
  });
}

int32_t phx_mc_points_in_tetrahedra(int64_t count, const double* points, const double* tets,
                                    int32_t strict_interior, int32_t parallelism,
                                    int8_t* out_inside) {
  return phx::mc::guarded([&]() -> int32_t {
    if (count < 0 || parallelism < 1 || !phx::mc::addressable(count, 12, sizeof(double)) ||
        (count > 0 && (points == nullptr || tets == nullptr || out_inside == nullptr))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;

    for (int64_t idx = 0; idx < 3 * count; ++idx) {
      if (!std::isfinite(points[idx])) return PHX_MC_NONFINITE_INPUT;
    }
    for (int64_t idx = 0; idx < 12 * count; ++idx) {
      if (!std::isfinite(tets[idx])) return PHX_MC_NONFINITE_INPUT;
    }
    for (int64_t idx = 0; idx < 3 * count; ++idx) {
      if (!phx::mc::coordinate_in_domain(points[idx])) return PHX_MC_RANGE_ERROR;
    }
    for (int64_t idx = 0; idx < 12 * count; ++idx) {
      if (!phx::mc::coordinate_in_domain(tets[idx])) return PHX_MC_RANGE_ERROR;
    }

    if (count == 0) return PHX_MC_OK;
    const bool strict = strict_interior != 0;
    const auto eval_range = [&](std::size_t begin, std::size_t end) {
      for (std::size_t i = begin; i < end; ++i) {
        out_inside[i] = point_in_tet_one(points + 3 * i, tets + 12 * i, strict);
      }
    };

    const auto total = static_cast<std::size_t>(count);
    constexpr std::size_t kChunk = 1024;
    if (parallelism == 1 || total <= kChunk) {
      eval_range(0, total);
      return PHX_MC_OK;
    }
    return phx::mc::parallel_for(
        total, phx::mc::ParallelRequest{kChunk, static_cast<uint32_t>(parallelism)},
        [&](std::size_t begin, std::size_t end, phx::mc::ChunkContext&) -> int32_t {
          const phx::mc::GradualNearestScope worker_mode;
          if (!worker_mode.established()) return PHX_MC_INTERNAL_ERROR;
          eval_range(begin, end);
          return PHX_MC_OK;
        });
  });
}

}  // extern "C"
