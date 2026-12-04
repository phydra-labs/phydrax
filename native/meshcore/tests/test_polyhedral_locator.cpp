//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Exact 3D polyhedral point-location C ABI unit tests (Layer 0).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <vector>

#include "check.hpp"
#include "phx_geom_base.h"

namespace {

using PolyLocator =
    std::unique_ptr<phx_mc_polyhedral_locator, decltype(&phx_mc_polyhedral_locator_free)>;

// Append 12 triangles bounding an axis-aligned box [x0,x1]x[y0,y1]x[z0,z1] given 8 vertex indices:
//   0:(x0,y0,z0), 1:(x1,y0,z0), 2:(x1,y1,z0), 3:(x0,y1,z0),
//   4:(x0,y0,z1), 5:(x1,y0,z1), 6:(x1,y1,z1), 7:(x0,y1,z1)
void append_box_triangles(const int32_t v[8], bool flip_orientation,
                          std::vector<int32_t>& tri_vertices) {
  const int32_t raw[12][3] = {
      // -z face (outward normal -z)
      {v[0], v[3], v[2]},
      {v[0], v[2], v[1]},
      // +z face (outward normal +z)
      {v[4], v[5], v[6]},
      {v[4], v[6], v[7]},
      // -y face (outward normal -y)
      {v[0], v[1], v[5]},
      {v[0], v[5], v[4]},
      // +y face (outward normal +y)
      {v[3], v[7], v[6]},
      {v[3], v[6], v[2]},
      // -x face (outward normal -x)
      {v[0], v[4], v[7]},
      {v[0], v[7], v[3]},
      // +x face (outward normal +x)
      {v[1], v[2], v[6]},
      {v[1], v[6], v[5]},
  };
  for (const auto& tri : raw) {
    if (flip_orientation) {
      tri_vertices.insert(tri_vertices.end(), {tri[0], tri[2], tri[1]});
    } else {
      tri_vertices.insert(tri_vertices.end(), {tri[0], tri[1], tri[2]});
    }
  }
}

void test_cube_grid_and_boundaries() {
  // 2x2x2 grid of unit cubes spanning [0,2]^3 with shared vertices.
  std::vector<double> vertices;
  for (int ix = 0; ix <= 2; ++ix) {
    for (int iy = 0; iy <= 2; ++iy) {
      for (int iz = 0; iz <= 2; ++iz) {
        vertices.insert(vertices.end(), {static_cast<double>(ix), static_cast<double>(iy),
                                         static_cast<double>(iz)});
      }
    }
  }
  const auto vid = [](int ix, int iy, int iz) -> int32_t {
    return static_cast<int32_t>((ix * 3 + iy) * 3 + iz);
  };

  std::vector<int64_t> offsets = {0};
  std::vector<int32_t> tris;
  std::vector<double> cell_lo, cell_hi;
  for (int ix = 0; ix < 2; ++ix) {
    for (int iy = 0; iy < 2; ++iy) {
      for (int iz = 0; iz < 2; ++iz) {
        const int32_t v[8] = {
            vid(ix, iy, iz),
            vid(ix + 1, iy, iz),
            vid(ix + 1, iy + 1, iz),
            vid(ix, iy + 1, iz),
            vid(ix, iy, iz + 1),
            vid(ix + 1, iy, iz + 1),
            vid(ix + 1, iy + 1, iz + 1),
            vid(ix, iy + 1, iz + 1),
        };
        append_box_triangles(v, false, tris);
        offsets.push_back(static_cast<int64_t>(tris.size() / 3));
        cell_lo.insert(cell_lo.end(),
                       {static_cast<double>(ix), static_cast<double>(iy), static_cast<double>(iz)});
        cell_hi.insert(cell_hi.end(), {static_cast<double>(ix + 1), static_cast<double>(iy + 1),
                                       static_cast<double>(iz + 1)});
      }
    }
  }

  phx_mc_polyhedral_locator* raw_auto = nullptr;
  phx_mc_polyhedral_locator* raw_explicit = nullptr;
  PHX_CHECK(phx_mc_polyhedral_locator_prepare(static_cast<int64_t>(vertices.size() / 3),
                                              vertices.data(), 8, offsets.data(),
                                              static_cast<int64_t>(tris.size() / 3), tris.data(),
                                              nullptr, nullptr, 0, &raw_auto) == PHX_MC_OK);
  PHX_CHECK(phx_mc_polyhedral_locator_prepare(
                static_cast<int64_t>(vertices.size() / 3), vertices.data(), 8, offsets.data(),
                static_cast<int64_t>(tris.size() / 3), tris.data(), cell_lo.data(), cell_hi.data(),
                2, &raw_explicit) == PHX_MC_OK);
  if (raw_auto == nullptr || raw_explicit == nullptr) return;
  const PolyLocator loc_auto(raw_auto, phx_mc_polyhedral_locator_free);
  const PolyLocator loc_explicit(raw_explicit, phx_mc_polyhedral_locator_free);

  const double nan_val = std::numeric_limits<double>::quiet_NaN();
  const double inf_val = std::numeric_limits<double>::infinity();
  const std::vector<double> queries = {
      0.5,     0.5,     0.5,  // 0: cell 0 interior
      1.5,     1.5,     1.5,  // 1: cell 7 interior
      1.0,     0.5,     0.5,  // 2: shared face between cell 0 and cell 4
      1.0,     1.0,     0.5,  // 3: shared edge among cells 0, 2, 4, 6
      1.0,     1.0,     1.0,  // 4: shared vertex among all 8 cells
      -0.1,    0.5,     0.5,  // 5: outside
      2.5,     0.5,     0.5,  // 6: outside
      nan_val, 0.5,     0.5,  // 7: nonfinite
      0.5,     inf_val, 0.5   // 8: nonfinite
  };
  const int64_t qcount = static_cast<int64_t>(queries.size() / 3);

  for (const phx_mc_polyhedral_locator* loc : {loc_auto.get(), loc_explicit.get()}) {
    std::vector<int32_t> counts(static_cast<std::size_t>(qcount), -99);
    std::vector<int32_t> cells(static_cast<std::size_t>(qcount) * 8U, -99);
    std::vector<int32_t> statuses(static_cast<std::size_t>(qcount), -99);
    PHX_CHECK(phx_mc_polyhedral_locator_query(loc, nullptr, qcount, queries.data(), 8, 1,
                                              counts.data(), cells.data(),
                                              statuses.data()) == PHX_MC_OK);

    // 0: cell 0 interior
    PHX_CHECK(statuses[0] == PHX_MC_POLY_LOCATE_INTERIOR);
    PHX_CHECK(counts[0] == 1 && cells[0] == 0 && cells[1] == -1);
    // 1: cell 7 interior
    PHX_CHECK(statuses[1] == PHX_MC_POLY_LOCATE_INTERIOR);
    PHX_CHECK(counts[1] == 1 && cells[8] == 7 && cells[9] == -1);
    // 2: shared face -> cells {0, 4}
    PHX_CHECK(statuses[2] == PHX_MC_POLY_LOCATE_BOUNDARY);
    PHX_CHECK(counts[2] == 2 && cells[16] == 0 && cells[17] == 4 && cells[18] == -1);
    // 3: shared edge -> cells {0, 2, 4, 6}
    PHX_CHECK(statuses[3] == PHX_MC_POLY_LOCATE_BOUNDARY);
    PHX_CHECK(counts[3] == 4 && cells[24] == 0 && cells[25] == 2 && cells[26] == 4 &&
              cells[27] == 6 && cells[28] == -1);
    // 4: shared center vertex -> all 8 cells ascending
    PHX_CHECK(statuses[4] == PHX_MC_POLY_LOCATE_BOUNDARY);
    PHX_CHECK(counts[4] == 8);
    for (int32_t c = 0; c < 8; ++c) {
      PHX_CHECK(cells[32U + static_cast<std::size_t>(c)] == c);
    }
    // 5, 6: outside
    PHX_CHECK(statuses[5] == PHX_MC_POLY_LOCATE_OUTSIDE && counts[5] == 0 && cells[40] == -1);
    PHX_CHECK(statuses[6] == PHX_MC_POLY_LOCATE_OUTSIDE && counts[6] == 0 && cells[48] == -1);
    // 7, 8: nonfinite
    PHX_CHECK(statuses[7] == PHX_MC_POLY_LOCATE_NONFINITE && counts[7] == 0 && cells[56] == -1);
    PHX_CHECK(statuses[8] == PHX_MC_POLY_LOCATE_NONFINITE && counts[8] == 0 && cells[64] == -1);
  }

  // Truncation: max_cells_per_query = 3 on center vertex records count 8 and lowest 3 cells.
  {
    const double center[3] = {1.0, 1.0, 1.0};
    int32_t count = -1;
    int32_t out_cells[3] = {-9, -9, -9};
    int32_t status = -1;
    PHX_CHECK(phx_mc_polyhedral_locator_query(loc_auto.get(), nullptr, 1, center, 3, 1, &count,
                                              out_cells, &status) == PHX_MC_OK);
    PHX_CHECK(status == PHX_MC_POLY_LOCATE_BOUNDARY);
    PHX_CHECK(count == 8);
    PHX_CHECK(out_cells[0] == 0 && out_cells[1] == 1 && out_cells[2] == 2);
  }

  // Cell mask: disable cells 0 and 4.
  {
    const uint8_t mask[8] = {0, 1, 1, 1, 0, 1, 1, 1};
    std::vector<int32_t> counts(static_cast<std::size_t>(qcount), -99);
    std::vector<int32_t> cells(static_cast<std::size_t>(qcount) * 8U, -99);
    std::vector<int32_t> statuses(static_cast<std::size_t>(qcount), -99);
    PHX_CHECK(phx_mc_polyhedral_locator_query(loc_auto.get(), mask, qcount, queries.data(), 8, 2,
                                              counts.data(), cells.data(),
                                              statuses.data()) == PHX_MC_OK);
    PHX_CHECK(statuses[0] == PHX_MC_POLY_LOCATE_OUTSIDE && counts[0] == 0);
    PHX_CHECK(statuses[2] == PHX_MC_POLY_LOCATE_OUTSIDE && counts[2] == 0);
    PHX_CHECK(statuses[4] == PHX_MC_POLY_LOCATE_BOUNDARY && counts[4] == 6);
    const int32_t expected[6] = {1, 2, 3, 5, 6, 7};
    for (int i = 0; i < 6; ++i) {
      PHX_CHECK(cells[32U + static_cast<std::size_t>(i)] == expected[i]);
    }
    PHX_CHECK(cells[38] == -1 && cells[39] == -1);
  }
}

void test_concave_l_shape_and_sos_ray_grazes() {
  // Concave L-shaped prism: base (0,0)-(2,0)-(2,1)-(1,1)-(1,2)-(0,2), z in [0,1].
  // Vertices 0..5 on z=0, vertices 6..11 on z=1.
  const std::vector<double> verts = {
      0.0, 0.0, 0.0,  // 0
      2.0, 0.0, 0.0,  // 1
      2.0, 1.0, 0.0,  // 2
      1.0, 1.0, 0.0,  // 3 (re-entrant corner)
      1.0, 2.0, 0.0,  // 4
      0.0, 2.0, 0.0,  // 5
      0.0, 0.0, 1.0,  // 6
      2.0, 0.0, 1.0,  // 7
      2.0, 1.0, 1.0,  // 8
      1.0, 1.0, 1.0,  // 9 (re-entrant corner)
      1.0, 2.0, 1.0,  // 10
      0.0, 2.0, 1.0,  // 11
  };
  std::vector<int32_t> tris = {
      // Bottom (z=0, normal -z): triangulate via re-entrant vertex 3 -> 4 triangles
      3,
      1,
      0,
      3,
      2,
      1,
      3,
      0,
      5,
      3,
      5,
      4,
      // Top (z=1, normal +z)
      9,
      6,
      7,
      9,
      7,
      8,
      9,
      11,
      6,
      9,
      10,
      11,
  };
  // 6 vertical walls around loop 0->1->2->3->4->5->0.
  for (int32_t i = 0; i < 6; ++i) {
    const int32_t j = (i + 1) % 6;
    tris.insert(tris.end(), {i, j, j + 6, i, j + 6, i + 6});
  }
  const int64_t offsets[2] = {0, static_cast<int64_t>(tris.size() / 3)};

  phx_mc_polyhedral_locator* raw = nullptr;
  PHX_CHECK(phx_mc_polyhedral_locator_prepare(static_cast<int64_t>(verts.size() / 3), verts.data(),
                                              1, offsets, static_cast<int64_t>(tris.size() / 3),
                                              tris.data(), nullptr, nullptr, 4, &raw) == PHX_MC_OK);
  if (raw == nullptr) return;
  const PolyLocator loc(raw, phx_mc_polyhedral_locator_free);

  const std::vector<double> queries = {
      0.5,  0.5, 0.5,  // 0: interior lower-left
      1.5,  0.5, 0.5,  // 1: interior lower-right arm
      0.5,  1.5, 0.5,  // 2: interior upper-left arm
      1.5,  1.5, 0.5,  // 3: concave notch (inside AABB, outside L-shape!)
      0.5,  1.0, 0.5,  // 4: interior; +x ray hits vertical re-entrant edge (1,1,0.5) & diagonal!
      -0.5, 1.0, 0.5,  // 5: outside; +x ray hits wall x=0 AND re-entrant edge (1,1,0.5)!
      1.0,  1.0, 0.5,  // 6: on re-entrant vertical edge -> boundary
      0.5,  0.0, 0.5,  // 7: on bottom side wall -> boundary
      0.5,  2.0, 1.0,  // 8: on top edge -> boundary
      -0.5, 2.0, 1.0,  // 9: outside; +x ray runs straight along top edge y=2, z=1!
  };
  const int64_t qcount = static_cast<int64_t>(queries.size() / 3);
  std::vector<int32_t> counts(static_cast<std::size_t>(qcount));
  std::vector<int32_t> cells(static_cast<std::size_t>(qcount));
  std::vector<int32_t> statuses(static_cast<std::size_t>(qcount));
  PHX_CHECK(phx_mc_polyhedral_locator_query(loc.get(), nullptr, qcount, queries.data(), 1, 1,
                                            counts.data(), cells.data(),
                                            statuses.data()) == PHX_MC_OK);

  const int32_t expected_status[10] = {
      PHX_MC_POLY_LOCATE_INTERIOR,  // 0
      PHX_MC_POLY_LOCATE_INTERIOR,  // 1
      PHX_MC_POLY_LOCATE_INTERIOR,  // 2
      PHX_MC_POLY_LOCATE_OUTSIDE,   // 3
      PHX_MC_POLY_LOCATE_INTERIOR,  // 4
      PHX_MC_POLY_LOCATE_OUTSIDE,   // 5
      PHX_MC_POLY_LOCATE_BOUNDARY,  // 6
      PHX_MC_POLY_LOCATE_BOUNDARY,  // 7
      PHX_MC_POLY_LOCATE_BOUNDARY,  // 8
      PHX_MC_POLY_LOCATE_OUTSIDE,   // 9
  };
  for (int i = 0; i < 10; ++i) {
    const auto idx = static_cast<std::size_t>(i);
    PHX_CHECK(statuses[idx] == expected_status[i]);
    if (expected_status[i] == PHX_MC_POLY_LOCATE_OUTSIDE) {
      PHX_CHECK(counts[idx] == 0 && cells[idx] == -1);
    } else {
      PHX_CHECK(counts[idx] == 1 && cells[idx] == 0);
    }
  }

  // Also check orientation invariance on an inward-oriented unit cube + exact diagonal graze.
  const std::vector<double> cube_v = {
      0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0,
      0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0,
  };
  const int32_t cube_idx[8] = {0, 1, 2, 3, 4, 5, 6, 7};
  std::vector<int32_t> flipped_tris;
  append_box_triangles(cube_idx, true, flipped_tris);
  const int64_t cube_offsets[2] = {0, 12};
  phx_mc_polyhedral_locator* raw_flip = nullptr;
  PHX_CHECK(phx_mc_polyhedral_locator_prepare(8, cube_v.data(), 1, cube_offsets, 12,
                                              flipped_tris.data(), nullptr, nullptr, 4,
                                              &raw_flip) == PHX_MC_OK);
  if (raw_flip == nullptr) return;
  const PolyLocator loc_flip(raw_flip, phx_mc_polyhedral_locator_free);

  const double graze_pts[12] = {
      0.25,  0.5, 0.5,  // interior; +x ray hits diagonal edge of x=1 face at (1,0.5,0.5)
      -0.25, 0.5, 0.5,  // outside; +x ray hits diagonals of x=0 and x=1 faces
      0.25,  1.0, 1.0,  // on top-back edge -> boundary
      -0.25, 1.0, 1.0,  // outside along top-back edge
  };
  int32_t gc[4], gcell[4], gs[4];
  PHX_CHECK(phx_mc_polyhedral_locator_query(loc_flip.get(), nullptr, 4, graze_pts, 1, 1, gc, gcell,
                                            gs) == PHX_MC_OK);
  PHX_CHECK(gs[0] == PHX_MC_POLY_LOCATE_INTERIOR && gc[0] == 1 && gcell[0] == 0);
  PHX_CHECK(gs[1] == PHX_MC_POLY_LOCATE_OUTSIDE && gc[1] == 0 && gcell[1] == -1);
  PHX_CHECK(gs[2] == PHX_MC_POLY_LOCATE_BOUNDARY && gc[2] == 1 && gcell[2] == 0);
  PHX_CHECK(gs[3] == PHX_MC_POLY_LOCATE_OUTSIDE && gc[3] == 0 && gcell[3] == -1);
}

void test_extreme_scale_dyadic_fallback() {
  // Coordinates at 1e-160 and 1e160 fall outside Shewchuk fast-path domain and exercise Dyadic.
  for (const double scale : {1.0e-160, 1.0e160}) {
    const std::vector<double> verts = {
        0.0, 0.0, 0.0,   scale, 0.0, 0.0,   scale, scale, 0.0,   0.0, scale, 0.0,
        0.0, 0.0, scale, scale, 0.0, scale, scale, scale, scale, 0.0, scale, scale,
    };
    const int32_t idx[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<int32_t> tris;
    append_box_triangles(idx, false, tris);
    const int64_t offsets[2] = {0, 12};
    phx_mc_polyhedral_locator* raw = nullptr;
    PHX_CHECK(phx_mc_polyhedral_locator_prepare(8, verts.data(), 1, offsets, 12, tris.data(),
                                                nullptr, nullptr, 4, &raw) == PHX_MC_OK);
    if (raw == nullptr) continue;
    const PolyLocator loc(raw, phx_mc_polyhedral_locator_free);

    const double pts[9] = {
        0.5 * scale,  0.5 * scale, 0.5 * scale,  // interior
        1.0 * scale,  0.5 * scale, 0.5 * scale,  // boundary
        -0.5 * scale, 0.5 * scale, 0.5 * scale,  // outside
    };
    int32_t counts[3], cells[3], statuses[3];
    PHX_CHECK(phx_mc_polyhedral_locator_query(loc.get(), nullptr, 3, pts, 1, 1, counts, cells,
                                              statuses) == PHX_MC_OK);
    PHX_CHECK(statuses[0] == PHX_MC_POLY_LOCATE_INTERIOR && counts[0] == 1 && cells[0] == 0);
    PHX_CHECK(statuses[1] == PHX_MC_POLY_LOCATE_BOUNDARY && counts[1] == 1 && cells[1] == 0);
    PHX_CHECK(statuses[2] == PHX_MC_POLY_LOCATE_OUTSIDE && counts[2] == 0 && cells[2] == -1);
  }
}

void test_parallelism_determinism_and_refusals() {
  // 3x3x3 grid = 27 cells, 1600 random + structured queries across parallelism = 1, 2, 4.
  std::vector<double> vertices;
  for (int ix = 0; ix <= 3; ++ix) {
    for (int iy = 0; iy <= 3; ++iy) {
      for (int iz = 0; iz <= 3; ++iz) {
        vertices.insert(vertices.end(), {static_cast<double>(ix), static_cast<double>(iy),
                                         static_cast<double>(iz)});
      }
    }
  }
  const auto vid = [](int ix, int iy, int iz) -> int32_t {
    return static_cast<int32_t>((ix * 4 + iy) * 4 + iz);
  };
  std::vector<int64_t> offsets = {0};
  std::vector<int32_t> tris;
  for (int ix = 0; ix < 3; ++ix) {
    for (int iy = 0; iy < 3; ++iy) {
      for (int iz = 0; iz < 3; ++iz) {
        const int32_t v[8] = {
            vid(ix, iy, iz),
            vid(ix + 1, iy, iz),
            vid(ix + 1, iy + 1, iz),
            vid(ix, iy + 1, iz),
            vid(ix, iy, iz + 1),
            vid(ix + 1, iy, iz + 1),
            vid(ix + 1, iy + 1, iz + 1),
            vid(ix, iy + 1, iz + 1),
        };
        append_box_triangles(v, false, tris);
        offsets.push_back(static_cast<int64_t>(tris.size() / 3));
      }
    }
  }
  phx_mc_polyhedral_locator* raw = nullptr;
  PHX_CHECK(phx_mc_polyhedral_locator_prepare(static_cast<int64_t>(vertices.size() / 3),
                                              vertices.data(), 27, offsets.data(),
                                              static_cast<int64_t>(tris.size() / 3), tris.data(),
                                              nullptr, nullptr, 4, &raw) == PHX_MC_OK);
  if (raw == nullptr) return;
  const PolyLocator loc(raw, phx_mc_polyhedral_locator_free);

  std::mt19937_64 rng(42);
  std::uniform_real_distribution<double> dist(-0.5, 3.5);
  constexpr int64_t kCount = 1600;
  std::vector<double> pts(static_cast<std::size_t>(kCount) * 3U);
  for (double& x : pts) {
    x = dist(rng);
  }
  // Inject shared boundaries and nonfinite entries.
  pts[0] = 1.0;
  pts[1] = 1.0;
  pts[2] = 1.0;
  pts[3] = 2.0;
  pts[4] = 1.5;
  pts[5] = 0.5;
  pts[6] = std::numeric_limits<double>::quiet_NaN();

  constexpr int32_t kCap = 8;
  std::vector<int32_t> c1(static_cast<std::size_t>(kCount));
  std::vector<int32_t> cells1(static_cast<std::size_t>(kCount) * static_cast<std::size_t>(kCap));
  std::vector<int32_t> s1(static_cast<std::size_t>(kCount));
  PHX_CHECK(phx_mc_polyhedral_locator_query(loc.get(), nullptr, kCount, pts.data(), kCap, 1,
                                            c1.data(), cells1.data(), s1.data()) == PHX_MC_OK);

  for (const int32_t p : {2, 4}) {
    std::vector<int32_t> cp(static_cast<std::size_t>(kCount));
    std::vector<int32_t> cellsp(static_cast<std::size_t>(kCount) * static_cast<std::size_t>(kCap));
    std::vector<int32_t> sp(static_cast<std::size_t>(kCount));
    PHX_CHECK(phx_mc_polyhedral_locator_query(loc.get(), nullptr, kCount, pts.data(), kCap, p,
                                              cp.data(), cellsp.data(), sp.data()) == PHX_MC_OK);
    PHX_CHECK(cp == c1);
    PHX_CHECK(cellsp == cells1);
    PHX_CHECK(sp == s1);
  }

  // Verify interior points match exact grid cell formula.
  for (int64_t q = 3; q < kCount; ++q) {
    const std::size_t qu = static_cast<std::size_t>(q);
    const double x = pts[3U * qu];
    const double y = pts[3U * qu + 1U];
    const double z = pts[3U * qu + 2U];
    const bool inside_open = x > 0.0 && x < 3.0 && y > 0.0 && y < 3.0 && z > 0.0 && z < 3.0 &&
                             x != 1.0 && x != 2.0 && y != 1.0 && y != 2.0 && z != 1.0 && z != 2.0;
    if (inside_open) {
      const int32_t expected_cell = static_cast<int32_t>(std::floor(x)) * 9 +
                                    static_cast<int32_t>(std::floor(y)) * 3 +
                                    static_cast<int32_t>(std::floor(z));
      PHX_CHECK(s1[qu] == PHX_MC_POLY_LOCATE_INTERIOR);
      PHX_CHECK(c1[qu] == 1 && cells1[qu * static_cast<std::size_t>(kCap)] == expected_cell);
    }
  }

  // Empty 0-cell locator is valid and classifies all finite queries as OUTSIDE.
  phx_mc_polyhedral_locator_free(nullptr);
  {
    phx_mc_polyhedral_locator* empty_raw = nullptr;
    PHX_CHECK(phx_mc_polyhedral_locator_prepare(0, nullptr, 0, nullptr, 0, nullptr, nullptr,
                                                nullptr, 0, &empty_raw) == PHX_MC_OK);
    PHX_CHECK(empty_raw != nullptr);
    if (empty_raw != nullptr) {
      const PolyLocator empty_loc(empty_raw, phx_mc_polyhedral_locator_free);
      const double q_empty[3] = {0.0, 0.0, 0.0};
      int32_t ec = -1, ecell = 9, es = -1;
      PHX_CHECK(phx_mc_polyhedral_locator_query(empty_loc.get(), nullptr, 1, q_empty, 1, 1, &ec,
                                                &ecell, &es) == PHX_MC_OK);
      PHX_CHECK(es == PHX_MC_POLY_LOCATE_OUTSIDE && ec == 0 && ecell == -1);
    }
  }

  // Invalid prepare arguments & degenerate triangle refusals.
  phx_mc_polyhedral_locator* bad = nullptr;
  PHX_CHECK(phx_mc_polyhedral_locator_prepare(0, nullptr, -1, nullptr, 0, nullptr, nullptr, nullptr,
                                              0, &bad) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(bad == nullptr);
  PHX_CHECK(phx_mc_polyhedral_locator_prepare(3, vertices.data(), 1, nullptr, 0, nullptr, nullptr,
                                              nullptr, 0, &bad) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(bad == nullptr);

  // Degenerate collinear triangle refused during prepare with PHX_MC_DEGENERATE_INPUT.
  const double deg_v[9] = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0};
  const int64_t deg_off[2] = {0, 1};
  const int32_t deg_t[3] = {0, 1, 2};
  PHX_CHECK(phx_mc_polyhedral_locator_prepare(3, deg_v, 1, deg_off, 1, deg_t, nullptr, nullptr, 4,
                                              &bad) == PHX_MC_DEGENERATE_INPUT);
  PHX_CHECK(bad == nullptr);

  // Huge leaf_size is clamped cleanly to cell_count (no excessive allocation).
  {
    phx_mc_polyhedral_locator* huge_leaf_raw = nullptr;
    PHX_CHECK(phx_mc_polyhedral_locator_prepare(
                  static_cast<int64_t>(vertices.size() / 3), vertices.data(), 27, offsets.data(),
                  static_cast<int64_t>(tris.size() / 3), tris.data(), nullptr, nullptr,
                  1000000000LL, &huge_leaf_raw) == PHX_MC_OK);
    PHX_CHECK(huge_leaf_raw != nullptr);
    if (huge_leaf_raw != nullptr) {
      const PolyLocator huge_loc(huge_leaf_raw, phx_mc_polyhedral_locator_free);
      int32_t hc = 0, hcell = -1, hs = -1;
      const double hp[3] = {0.5, 0.5, 0.5};
      PHX_CHECK(phx_mc_polyhedral_locator_query(huge_loc.get(), nullptr, 1, hp, 1, 1, &hc, &hcell,
                                                &hs) == PHX_MC_OK);
      PHX_CHECK(hs == PHX_MC_POLY_LOCATE_INTERIOR && hc == 1 && hcell == 0);
    }
  }

  // Invalid query arguments.
  int32_t c_tmp = 0, s_tmp = 0, cell_tmp = 0;
  const double q0[3] = {0.5, 0.5, 0.5};
  PHX_CHECK(phx_mc_polyhedral_locator_query(nullptr, nullptr, 1, q0, 1, 1, &c_tmp, &cell_tmp,
                                            &s_tmp) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(phx_mc_polyhedral_locator_query(loc.get(), nullptr, 1, q0, -1, 1, &c_tmp, &cell_tmp,
                                            &s_tmp) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(phx_mc_polyhedral_locator_query(loc.get(), nullptr, 1, q0, 1, 0, &c_tmp, &cell_tmp,
                                            &s_tmp) == PHX_MC_INVALID_ARGUMENT);
}

}  // namespace

int main() {
  test_cube_grid_and_boundaries();
  test_concave_l_shape_and_sos_ray_grazes();
  test_extreme_scale_dyadic_fallback();
  test_parallelism_determinism_and_refusals();
  return phx::mc::test::finish("test_polyhedral_locator");
}
