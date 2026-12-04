// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#include <array>
#include <cstdint>
#include <vector>

#include "check.hpp"
#include "phx_multiregion.h"

namespace {

void test_voxel_observed_pairs_and_extract() {
  // 3x3x3 grid with interior center voxel (1,1,1) = compartment 1, surrounding = 0.
  constexpr int64_t kN = 3;
  std::vector<int32_t> codes(kN * kN * kN, 0);
  std::vector<uint8_t> valid(kN * kN * kN, 1);
  codes[(1 * kN + 1) * kN + 1] = 1;

  int64_t pair_count = 0;
  std::array<int32_t, 4> pairs{};
  PHX_CHECK(phx_mc_voxel_observed_pairs(kN, kN, kN, codes.data(), valid.data(), 2, &pair_count,
                                        pairs.data()) == PHX_MC_OK);
  PHX_CHECK(pair_count == 1);
  PHX_CHECK(pairs[0] == 0 && pairs[1] == 1);

  // Extract interface (0, 1): 6 quad faces of the center voxel -> 8 unique vertices, 12 triangles.
  const int32_t first_code = 0;
  const int32_t second_code = 1;
  int64_t total_verts = 0;
  int64_t total_tris = 0;
  std::array<int64_t, 2> v_off{};
  std::array<int64_t, 2> t_off{};
  std::array<int64_t, 1> lower_cnt{};

  // Capacity query first.
  PHX_CHECK(phx_mc_voxel_compartment_extract(kN, kN, kN, codes.data(), valid.data(), 1, &first_code,
                                             &second_code, 0, 0, 0, &total_verts, &total_tris,
                                             v_off.data(), t_off.data(), lower_cnt.data(), nullptr,
                                             nullptr) == PHX_MC_CAPACITY_EXCEEDED);
  PHX_CHECK(total_verts == 8);
  PHX_CHECK(total_tris == 12);
  PHX_CHECK(lower_cnt[0] == 3);  // 3 faces have 0 on lower index side, 3 have 1 on lower side.

  std::vector<double> coords(static_cast<std::size_t>(total_verts) * 3, 0.0);
  std::vector<int64_t> tris(static_cast<std::size_t>(total_tris) * 3, 0);
  PHX_CHECK(phx_mc_voxel_compartment_extract(
                kN, kN, kN, codes.data(), valid.data(), 1, &first_code, &second_code, 0,
                total_verts, total_tris, &total_verts, &total_tris, v_off.data(), t_off.data(),
                lower_cnt.data(), coords.data(), tris.data()) == PHX_MC_OK);

  // Vertices must be the 8 corners of [0.5, 1.5]^3 in lexicographic order.
  PHX_CHECK(coords[0] == 0.5 && coords[1] == 0.5 && coords[2] == 0.5);
  PHX_CHECK(coords[7 * 3] == 1.5 && coords[7 * 3 + 1] == 1.5 && coords[7 * 3 + 2] == 1.5);

  // Signed enclosed volume about (1,1,1) for normal pointing from 0 to 1 should be -1 (inward to 1)
  // or +1 depending on convention; reflected_world_frame == 1 must negate the signed volume!
  auto signed_vol = [&](const std::vector<int64_t>& t) {
    double vol = 0.0;
    for (int64_t f = 0; f < total_tris; ++f) {
      const int64_t i0 = t[static_cast<std::size_t>(3 * f)];
      const int64_t i1 = t[static_cast<std::size_t>(3 * f + 1)];
      const int64_t i2 = t[static_cast<std::size_t>(3 * f + 2)];
      const double ax = coords[static_cast<std::size_t>(3 * i0)] - 1.0;
      const double ay = coords[static_cast<std::size_t>(3 * i0 + 1)] - 1.0;
      const double az = coords[static_cast<std::size_t>(3 * i0 + 2)] - 1.0;
      const double bx = coords[static_cast<std::size_t>(3 * i1)] - 1.0;
      const double by = coords[static_cast<std::size_t>(3 * i1 + 1)] - 1.0;
      const double bz = coords[static_cast<std::size_t>(3 * i1 + 2)] - 1.0;
      const double cx = coords[static_cast<std::size_t>(3 * i2)] - 1.0;
      const double cy = coords[static_cast<std::size_t>(3 * i2 + 1)] - 1.0;
      const double cz = coords[static_cast<std::size_t>(3 * i2 + 2)] - 1.0;
      vol += (ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx)) / 6.0;
    }
    return vol;
  };
  const double v_direct = signed_vol(tris);
  PHX_CHECK(v_direct == -1.0 || v_direct == 1.0);

  std::vector<int64_t> tris_ref(static_cast<std::size_t>(total_tris) * 3, 0);
  PHX_CHECK(phx_mc_voxel_compartment_extract(
                kN, kN, kN, codes.data(), valid.data(), 1, &first_code, &second_code, 1,
                total_verts, total_tris, &total_verts, &total_tris, v_off.data(), t_off.data(),
                lower_cnt.data(), coords.data(), tris_ref.data()) == PHX_MC_OK);
  PHX_CHECK(signed_vol(tris_ref) == -v_direct);

  // Masking out center voxel removes the interface completely.
  valid[(1 * kN + 1) * kN + 1] = 0;
  PHX_CHECK(phx_mc_voxel_observed_pairs(kN, kN, kN, codes.data(), valid.data(), 2, &pair_count,
                                        pairs.data()) == PHX_MC_OK);
  PHX_CHECK(pair_count == 0);

  // Multi-interface grid with many repeated adjacent voxel pairs deduplicates to sorted uniques.
  {
    constexpr int64_t kM = 6;
    std::vector<int32_t> multi_codes(kM * kM * kM, 0);
    std::vector<uint8_t> multi_valid(kM * kM * kM, 1);
    for (int64_t i = 0; i < kM; ++i) {
      for (int64_t j = 0; j < kM; ++j) {
        for (int64_t k = 0; k < kM; ++k) {
          multi_codes[static_cast<std::size_t>((i * kM + j) * kM + k)] =
              (i < 2) ? 0 : ((j < 3) ? 1 : 2);
        }
      }
    }
    int64_t mcnt = 0;
    std::array<int32_t, 8> mpairs{};
    PHX_CHECK(phx_mc_voxel_observed_pairs(kM, kM, kM, multi_codes.data(), multi_valid.data(), 4,
                                          &mcnt, mpairs.data()) == PHX_MC_OK);
    PHX_CHECK(mcnt == 3);
    PHX_CHECK(mpairs[0] == 0 && mpairs[1] == 1);
    PHX_CHECK(mpairs[2] == 0 && mpairs[3] == 2);
    PHX_CHECK(mpairs[4] == 1 && mpairs[5] == 2);
  }
}

}  // namespace

int main() {
  test_voxel_observed_pairs_and_extract();
  return 0;
}
