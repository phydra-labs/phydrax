//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Unit tests for Layer 0 host Morton encoding, AMR 2:1 balance closure,
// and batched exact Shewchuk point-in-tetrahedron classification.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "check.hpp"
#include "phx_geom_base.h"

namespace {

uint64_t morton_ref(int32_t dim, int32_t bits, const uint64_t* coords) {
  uint64_t code = 0;
  for (int32_t b = 0; b < bits; ++b) {
    for (int32_t a = 0; a < dim; ++a) {
      code |= ((coords[a] >> b) & UINT64_C(1)) << (dim * b + a);
    }
  }
  return code;
}

void test_morton_encode() {
  std::mt19937_64 rng(0x5EED1234ULL);
  for (int32_t dim : {1, 2, 3}) {
    const int32_t max_bits = 63 / dim;
    for (int32_t bits : {1, 4, 10, max_bits}) {
      constexpr int64_t kCount = 512;
      std::vector<uint64_t> coords(static_cast<std::size_t>(kCount * dim));
      for (int64_t i = 0; i < kCount; ++i) {
        for (int32_t a = 0; a < dim; ++a) {
          // Include bits above bits_per_axis to verify exact masking!
          coords[static_cast<std::size_t>(i * dim + a)] = rng();
        }
      }
      // Also test single-bit basis vectors across every valid bit & axis.
      for (int32_t b = 0; b < bits && b < 32; ++b) {
        for (int32_t a = 0; a < dim; ++a) {
          const int64_t row = static_cast<int64_t>(b * dim + a);
          if (row >= kCount) break;
          for (int32_t k = 0; k < dim; ++k) {
            coords[static_cast<std::size_t>(row * dim + k)] =
                (k == a) ? (UINT64_C(1) << b) : UINT64_C(0);
          }
        }
      }
      std::vector<uint64_t> out(static_cast<std::size_t>(kCount), UINT64_C(0));
      PHX_CHECK(phx_mc_morton_encode_u64(dim, bits, kCount, coords.data(), out.data()) ==
                PHX_MC_OK);
      for (int64_t i = 0; i < kCount; ++i) {
        const uint64_t expected =
            morton_ref(dim, bits, coords.data() + static_cast<std::size_t>(i * dim));
        PHX_CHECK(out[static_cast<std::size_t>(i)] == expected);
      }
    }
  }

  // Zero count and invalid arguments.
  uint64_t dummy = 0;
  PHX_CHECK(phx_mc_morton_encode_u64(3, 21, 0, nullptr, nullptr) == PHX_MC_OK);
  PHX_CHECK(phx_mc_morton_encode_u64(0, 1, 1, &dummy, &dummy) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(phx_mc_morton_encode_u64(4, 1, 1, &dummy, &dummy) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(phx_mc_morton_encode_u64(3, 22, 1, &dummy, &dummy) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(phx_mc_morton_encode_u64(2, 32, 1, &dummy, &dummy) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(phx_mc_morton_encode_u64(1, 0, 1, &dummy, &dummy) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(phx_mc_morton_encode_u64(1, 64, 1, &dummy, &dummy) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(phx_mc_morton_encode_u64(2, 10, -1, &dummy, &dummy) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(phx_mc_morton_encode_u64(2, 10, 1, nullptr, &dummy) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(phx_mc_morton_encode_u64(2, 10, 1, &dummy, nullptr) == PHX_MC_INVALID_ARGUMENT);
}

// Verify that an AMR leaf set is a valid exact domain partition and satisfies 2:1 balance.
void check_balanced_partition(int32_t dim, int32_t max_level, int32_t stencil,
                              const int64_t* root_shape, const uint8_t* periodic,
                              const std::vector<int64_t>& levels,
                              const std::vector<int64_t>& coords,
                              const std::vector<int64_t>& keys) {
  const std::size_t n = levels.size();
  PHX_CHECK(n > 0);
  int64_t root_count = 1;
  for (int32_t a = 0; a < dim; ++a)
    root_count *= root_shape[a];
  const int64_t total_span = root_count << (dim * max_level);
  PHX_CHECK(keys.front() == 0);
  for (std::size_t i = 0; i < n; ++i) {
    const int64_t span = int64_t{1} << (dim * (max_level - levels[i]));
    if (i + 1 < n) {
      PHX_CHECK(keys[i] + span == keys[i + 1]);
    } else {
      PHX_CHECK(keys[i] + span == total_span);
    }
  }

  // Re-run balance closure and verify 0 additional refinements are needed.
  int64_t count2 = 0;
  int64_t refs2 = -1;
  PHX_CHECK(phx_mc_amr_balance_2to1(dim, max_level, stencil, root_shape, periodic,
                                    static_cast<int64_t>(n), levels.data(), coords.data(), 0, 0,
                                    nullptr, nullptr, nullptr, &count2, &refs2) == PHX_MC_OK);
  PHX_CHECK(count2 == static_cast<int64_t>(n));
  PHX_CHECK(refs2 == 0);
}

void test_amr_balance_2to1() {
  // 1. 2D 2x1 periodic-in-x forest: refine (0,0) down to level 3 -> must ripple across x=0 seam!
  {
    const int64_t root_shape[2] = {2, 1};
    const uint8_t periodic[2] = {1, 0};
    // Start with root (0,0) refined recursively along corner (0,0) to level 3, while root (1,0)
    // remains at level 0.
    std::vector<int64_t> in_levels = {
        3, 3, 3, 3,  // level-3 children of (0,0) at level 2
        2, 2, 2,     // remaining level-2 siblings
        1, 1, 1,     // remaining level-1 siblings of root (0,0)
        0            // unrefined root (1,0)
    };
    std::vector<int64_t> in_coords = {
        0, 0, 1, 0, 0, 1, 1, 1,  // level 3
        1, 0, 0, 1, 1, 1,        // level 2
        1, 0, 0, 1, 1, 1,        // level 1
        1, 0                     // level 0
    };
    // Two-call protocol.
    int64_t required = 0;
    int64_t refs = 0;
    PHX_CHECK(phx_mc_amr_balance_2to1(2, 3, PHX_MC_AMR_STENCIL_FACE, root_shape, periodic,
                                      static_cast<int64_t>(in_levels.size()), in_levels.data(),
                                      in_coords.data(), 0, 0, nullptr, nullptr, nullptr, &required,
                                      &refs) == PHX_MC_OK);
    // Root (1,0) is adjacent to level-3 leaf (0,0) across periodic x-seam!
    // So root (1,0) MUST refine at least twice (level 0 -> 1 -> 2), causing > 1 refinement!
    PHX_CHECK(refs >= 2);
    PHX_CHECK(required > static_cast<int64_t>(in_levels.size()));

    // Insufficient out_capacity returns PHX_MC_CAPACITY_EXCEEDED without writing out of bounds.
    std::vector<int64_t> small_lvl(static_cast<std::size_t>(required - 1));
    std::vector<int64_t> small_c(static_cast<std::size_t>((required - 1) * 2));
    int64_t check_count = 0;
    PHX_CHECK(phx_mc_amr_balance_2to1(2, 3, PHX_MC_AMR_STENCIL_FACE, root_shape, periodic,
                                      static_cast<int64_t>(in_levels.size()), in_levels.data(),
                                      in_coords.data(), 0, required - 1, small_lvl.data(),
                                      small_c.data(), nullptr, &check_count,
                                      nullptr) == PHX_MC_CAPACITY_EXCEEDED);
    PHX_CHECK(check_count == required);

    // Full extraction.
    std::vector<int64_t> out_levels(static_cast<std::size_t>(required));
    std::vector<int64_t> out_coords(static_cast<std::size_t>(required * 2));
    std::vector<int64_t> out_keys(static_cast<std::size_t>(required));
    int64_t final_count = 0;
    int64_t final_refs = 0;
    PHX_CHECK(phx_mc_amr_balance_2to1(2, 3, PHX_MC_AMR_STENCIL_FACE, root_shape, periodic,
                                      static_cast<int64_t>(in_levels.size()), in_levels.data(),
                                      in_coords.data(), 0, required, out_levels.data(),
                                      out_coords.data(), out_keys.data(), &final_count,
                                      &final_refs) == PHX_MC_OK);
    PHX_CHECK(final_count == required);
    PHX_CHECK(final_refs == refs);
    check_balanced_partition(2, 3, PHX_MC_AMR_STENCIL_FACE, root_shape, periodic, out_levels,
                             out_coords, out_keys);

    // Check max_leaves_limit early abort.
    int64_t capped_count = 0;
    PHX_CHECK(phx_mc_amr_balance_2to1(2, 3, PHX_MC_AMR_STENCIL_FACE, root_shape, periodic,
                                      static_cast<int64_t>(in_levels.size()), in_levels.data(),
                                      in_coords.data(), static_cast<int64_t>(in_levels.size()),
                                      required, out_levels.data(), out_coords.data(),
                                      out_keys.data(), &capped_count,
                                      nullptr) == PHX_MC_CAPACITY_EXCEEDED);
    PHX_CHECK(capped_count > static_cast<int64_t>(in_levels.size()));
  }

  // 2. 3D 2x2x2 octree with FACE vs EDGE vs CORNER stencils: CORNER refines >= EDGE >= FACE!
  {
    const int64_t root_shape[3] = {2, 2, 2};
    const uint8_t periodic[3] = {0, 0, 0};
    // Refine root (0,0,0) child (1,1,1) down to level 2 so it touches the central vertex (1,1,1)
    // shared with all 7 other roots (3 face-adjacent, 3 edge-adjacent, 1 corner-adjacent).
    std::vector<int64_t> in_levels;
    std::vector<int64_t> in_coords;
    // Unrefined 7 other roots at level 0.
    for (int64_t ix = 0; ix < 2; ++ix) {
      for (int64_t iy = 0; iy < 2; ++iy) {
        for (int64_t iz = 0; iz < 2; ++iz) {
          if (ix == 0 && iy == 0 && iz == 0) continue;
          in_levels.push_back(0);
          in_coords.insert(in_coords.end(), {ix, iy, iz});
        }
      }
    }
    // Level 1 siblings of (1,1,1) inside root (0,0,0).
    for (int64_t ix = 0; ix < 2; ++ix) {
      for (int64_t iy = 0; iy < 2; ++iy) {
        for (int64_t iz = 0; iz < 2; ++iz) {
          if (ix == 1 && iy == 1 && iz == 1) continue;
          in_levels.push_back(1);
          in_coords.insert(in_coords.end(), {ix, iy, iz});
        }
      }
    }
    // Level 2 children of level-1 cell (1,1,1): coords {2,3}^3.
    for (int64_t ix = 2; ix < 4; ++ix) {
      for (int64_t iy = 2; iy < 4; ++iy) {
        for (int64_t iz = 2; iz < 4; ++iz) {
          in_levels.push_back(2);
          in_coords.insert(in_coords.end(), {ix, iy, iz});
        }
      }
    }

    int64_t counts[3] = {0, 0, 0};
    int64_t refs[3] = {0, 0, 0};
    for (int32_t s = 0; s < 3; ++s) {
      PHX_CHECK(phx_mc_amr_balance_2to1(3, 2, s, root_shape, periodic,
                                        static_cast<int64_t>(in_levels.size()), in_levels.data(),
                                        in_coords.data(), 0, 0, nullptr, nullptr, nullptr,
                                        &counts[s], &refs[s]) == PHX_MC_OK);
      std::vector<int64_t> lvls(static_cast<std::size_t>(counts[s]));
      std::vector<int64_t> crds(static_cast<std::size_t>(counts[s] * 3));
      std::vector<int64_t> keys(static_cast<std::size_t>(counts[s]));
      int64_t out_n = 0;
      PHX_CHECK(phx_mc_amr_balance_2to1(3, 2, s, root_shape, periodic,
                                        static_cast<int64_t>(in_levels.size()), in_levels.data(),
                                        in_coords.data(), 0, counts[s], lvls.data(), crds.data(),
                                        keys.data(), &out_n, nullptr) == PHX_MC_OK);
      check_balanced_partition(3, 2, s, root_shape, periodic, lvls, crds, keys);
    }
    // Exactly 3 face-adjacent roots refine under FACE, 6 under EDGE, all 7 under CORNER!
    PHX_CHECK(refs[PHX_MC_AMR_STENCIL_FACE] == 3);
    PHX_CHECK(refs[PHX_MC_AMR_STENCIL_EDGE] == 6);
    PHX_CHECK(refs[PHX_MC_AMR_STENCIL_CORNER] == 7);
    PHX_CHECK(counts[0] < counts[1] && counts[1] < counts[2]);
  }
}

void test_points_in_tetrahedra() {
  // Reference unit tet (positively oriented) and its swapped negatively oriented twin.
  const std::array<double, 12> pos_tet = {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1};
  const std::array<double, 12> neg_tet = {0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1};
  const std::array<double, 12> deg_tet = {0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0};

  struct Case {
    double pt[3];
    std::array<double, 12> tet;
    int8_t closed;
    int8_t strict;
  };
  const std::vector<Case> cases = {
      {{0.25, 0.25, 0.25}, pos_tet, 1, 1},    // strictly inside (+orient)
      {{0.25, 0.25, 0.25}, neg_tet, 1, 1},    // strictly inside (-orient)
      {{0.25, 0.25, 0.0}, pos_tet, 1, 0},     // on base face
      {{0.5, 0.0, 0.0}, pos_tet, 1, 0},       // on edge
      {{0.0, 0.0, 0.0}, pos_tet, 1, 0},       // on vertex
      {{0.5, 0.5, 0.5}, pos_tet, 0, 0},       // outside
      {{-1e-15, 0.25, 0.25}, pos_tet, 0, 0},  // barely outside (exact Shewchuk)
      {{1e-15, 0.25, 0.25}, pos_tet, 1, 1},   // barely inside (exact Shewchuk)
      {{0.25, 0.25, 0.0}, deg_tet, 0, 0},     // degenerate coplanar tet
  };

  // Replicate to > 2048 items to exercise parallel chunks and verify determinism.
  constexpr std::size_t kTotal = 2500;
  std::vector<double> pts(kTotal * 3);
  std::vector<double> tets(kTotal * 12);
  for (std::size_t i = 0; i < kTotal; ++i) {
    const auto& c = cases[i % cases.size()];
    std::copy_n(c.pt, 3, pts.data() + 3 * i);
    std::copy_n(c.tet.data(), 12, tets.data() + 12 * i);
  }

  for (int32_t strict : {0, 1}) {
    std::vector<int8_t> ref(kTotal, -1);
    PHX_CHECK(phx_mc_points_in_tetrahedra(static_cast<int64_t>(kTotal), pts.data(), tets.data(),
                                          strict, 1, ref.data()) == PHX_MC_OK);
    for (std::size_t i = 0; i < kTotal; ++i) {
      const auto& c = cases[i % cases.size()];
      PHX_CHECK(ref[i] == (strict != 0 ? c.strict : c.closed));
    }
    for (int32_t workers : {2, 4}) {
      std::vector<int8_t> par(kTotal, -1);
      PHX_CHECK(phx_mc_points_in_tetrahedra(static_cast<int64_t>(kTotal), pts.data(), tets.data(),
                                            strict, workers, par.data()) == PHX_MC_OK);
      PHX_CHECK(par == ref);
    }
  }

  // Nonfinite and out-of-exact-domain refusals.
  double nan_pt[3] = {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0};
  double huge_pt[3] = {1.0e200, 0.0, 0.0};
  int8_t out_flag = -1;
  PHX_CHECK(phx_mc_points_in_tetrahedra(1, nan_pt, pos_tet.data(), 0, 1, &out_flag) ==
            PHX_MC_NONFINITE_INPUT);
  PHX_CHECK(phx_mc_points_in_tetrahedra(1, huge_pt, pos_tet.data(), 0, 1, &out_flag) ==
            PHX_MC_RANGE_ERROR);
  PHX_CHECK(phx_mc_points_in_tetrahedra(0, nullptr, nullptr, 0, 1, nullptr) == PHX_MC_OK);
  PHX_CHECK(phx_mc_points_in_tetrahedra(1, pts.data(), pos_tet.data(), 0, 0, &out_flag) ==
            PHX_MC_INVALID_ARGUMENT);
}

}  // namespace

int main() {
  test_morton_encode();
  test_amr_balance_2to1();
  test_points_in_tetrahedra();
  return phx::mc::test::finish("test_host_morton");
}
