// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Unit tests for adaptive implicit octree subdivision, multi-probe edge bisection,
// exact Newell ear-clipping, orientation certification, and full cell contouring.

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "check.hpp"
#include "phx_mesh_wave2.h"

namespace {

// Build a simple interval program for f(x, y, z) = x^2 + y^2 + z^2 - r^2.
// Workspace layout:
//   0, 1, 2: x, y, z
//   3: constant r^2 (seeded)
//   4, 5, 6: x^2, y^2, z^2   (kSquare = 12)
//   7: x^2 + y^2             (kAdd = 2)
//   8: x^2 + y^2 + z^2       (kAdd = 2)
//   9: x^2 + y^2 + z^2 - r^2 (kSubtract = 3)
struct SphereProgram {
  std::vector<int64_t> instructions;
  std::vector<double> seeds;
  int64_t workspace_size = 10;
  int64_t output_idx = 9;

  explicit SphereProgram(double r_sq) {
    // 8 fields per instruction: (opcode, out, size, a, a_index, b, b_index, aux)
    instructions = {
        12, 4, 3, 0, -1, -1, -1, 0,  // sq(0..2) -> 4..6
        2,  7, 1, 4, -1, 5,  -1, 0,  // add(4, 5) -> 7
        2,  8, 1, 7, -1, 6,  -1, 0,  // add(7, 6) -> 8
        3,  9, 1, 8, -1, 3,  -1, 0,  // sub(8, 3) -> 9
    };
    seeds.assign(10, 0.0);
    seeds[3] = r_sq;
  }
};

void test_octree_subdivide_and_bisect() {
  SphereProgram prog(0.25);  // sphere radius 0.5 centered at origin
  phx_mc_implicit_octree_request req{};
  req.instructions = prog.instructions.data();
  req.instruction_count = 4;
  req.seeds_lower = prog.seeds.data();
  req.seeds_upper = prog.seeds.data();
  req.workspace_size = prog.workspace_size;
  req.value_output_idx = prog.output_idx;
  req.domain_lower[0] = -1.0;
  req.domain_lower[1] = -1.0;
  req.domain_lower[2] = -1.0;
  req.domain_upper[0] = 1.0;
  req.domain_upper[1] = 1.0;
  req.domain_upper[2] = 1.0;
  req.target_level = 3;
  req.parallelism = 2;

  phx_mc_implicit_octree_output out{};
  PHX_CHECK(phx_mc_implicit_octree_subdivide(&req, &out) == PHX_MC_OK);
  PHX_CHECK(out.deepest_level == 3);
  PHX_CHECK(out.leaf_count > 0 && out.surface_count > 0);
  PHX_CHECK(out.surface_count < out.leaf_count);

  std::vector<int32_t> levels(static_cast<std::size_t>(out.leaf_count));
  std::vector<int64_t> indices(static_cast<std::size_t>(out.leaf_count * 3));
  std::vector<double> boxes(static_cast<std::size_t>(out.leaf_count * 6));
  std::vector<double> vlo(static_cast<std::size_t>(out.leaf_count));
  std::vector<double> vhi(static_cast<std::size_t>(out.leaf_count));
  std::vector<int64_t> srows(static_cast<std::size_t>(out.surface_count));
  out.leaf_capacity = out.leaf_count;
  out.surface_capacity = out.surface_count;
  out.leaf_levels = levels.data();
  out.leaf_indices = indices.data();
  out.leaf_boxes = boxes.data();
  out.leaf_value_lower = vlo.data();
  out.leaf_value_upper = vhi.data();
  out.surface_rows = srows.data();
  PHX_CHECK(phx_mc_implicit_octree_subdivide(&req, &out) == PHX_MC_OK);

  // Every surface leaf must bracket zero and be at level 3
  for (int64_t row : srows) {
    PHX_CHECK(levels[static_cast<std::size_t>(row)] == 3);
    PHX_CHECK(vlo[static_cast<std::size_t>(row)] <= 0.0 &&
              vhi[static_cast<std::size_t>(row)] >= 0.0);
  }

  // Bisect edge from (0,0,0) [f=-0.25 < 0] to (1,0,0) [f=+0.75 > 0] -> root at x = 0.5
  const double endpoints[6] = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0};
  const int8_t signs[2] = {-1, 1};
  double rpt[3] = {};
  double rerr = 0.0;
  int64_t rissue = -1;
  double rbrk[6] = {};
  int8_t rsgn[2] = {};
  PHX_CHECK(phx_mc_implicit_bisect_edges(prog.instructions.data(), 4, nullptr, 0, nullptr, 0,
                                         prog.seeds.data(), prog.seeds.data(), prog.workspace_size,
                                         prog.output_idx, 1, endpoints, signs, 1e-10, 1, 2, 2, rpt,
                                         &rerr, &rissue, rbrk, rsgn) == PHX_MC_OK);
  PHX_CHECK(rissue == 0);
  PHX_CHECK(rerr <= 1e-10);
  PHX_CHECK(std::fabs(rpt[0] - 0.5) <= 1e-10 && rpt[1] == 0.0 && rpt[2] == 0.0);
  PHX_CHECK(rsgn[0] == -1 && rsgn[1] == 1);
}

void test_exact_ear_clip_and_certification() {
  // Regular hexagon in z=0 plane
  const double pi = 3.14159265358979323846;
  double verts[18];
  for (int i = 0; i < 6; ++i) {
    verts[i * 3 + 0] = std::cos(i * pi / 3.0);
    verts[i * 3 + 1] = std::sin(i * pi / 3.0);
    verts[i * 3 + 2] = 0.0;
  }
  const int64_t coff[2] = {0, 6};
  const int64_t cverts[6] = {0, 1, 2, 3, 4, 5};
  int64_t toff[2] = {};
  uint8_t valid = 0;
  int64_t total_tris = 0;
  PHX_CHECK(phx_mc_implicit_exact_ear_clip(6, verts, 1, coff, cverts, 0, toff, nullptr, &valid,
                                           &total_tris) == PHX_MC_OK);
  PHX_CHECK(valid == 1 && total_tris == 4);
  std::vector<int64_t> tris(12);
  PHX_CHECK(phx_mc_implicit_exact_ear_clip(6, verts, 1, coff, cverts, 4, toff, tris.data(), &valid,
                                           &total_tris) == PHX_MC_OK);
  PHX_CHECK(toff[1] == 4);

  // Certify triangle orientation + widest corner offset
  // Triangle (0,0,0), (3,0,0), (0,1,0): longest edge is (1,2) opposite corner 0 -> offset 0!
  // Rotated: (3,0,0), (0,1,0), (0,0,0): longest edge is (0,1) opposite corner 2 -> offset 2!
  const double tri_corners[18] = {0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                                  3.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0};
  const double errs[6] = {1e-8, 1e-8, 1e-8, 1e-8, 1e-8, 1e-8};
  const double grads[6] = {0.0, 0.0, 1.0, 0.0, 0.0, 1.0};
  uint8_t cert[2] = {};
  int64_t offsets[2] = {-1, -1};
  PHX_CHECK(phx_mc_implicit_certify_triangles(2, tri_corners, errs, grads, cert, offsets) ==
            PHX_MC_OK);
  PHX_CHECK(cert[0] == 1 && cert[1] == 1);
  PHX_CHECK(offsets[0] == 0 && offsets[1] == 2);
}

void test_contour_cells_including_saddle() {
  // Single unit cube [0,1]^3 cut by plane x + y + z = 0.5 (corner 0 negative, others positive)
  // Crossing edges: 0 (0-1), 3 (3-0), 8 (0-4) -> 1 triangle
  const int8_t signs[8] = {-1, 1, 1, 1, 1, 1, 1, 1};
  const double values[8] = {-0.5, 0.5, 1.5, 0.5, 0.5, 1.5, 2.5, 1.5};
  const double box[6] = {0.0, 0.0, 0.0, 1.0, 1.0, 1.0};
  const int64_t cell_roots[12] = {0, -1, -1, 1, -1, -1, -1, -1, 2, -1, -1, -1};
  const int8_t fc_signs[6] = {0, 0, 0, 0, 0, 0};
  const int64_t rverts[3] = {10, 11, 12};
  const double rpts[9] = {0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5};
  const double rerrs[3] = {1e-9, 1e-9, 1e-9};
  const int64_t riss[3] = {0, 0, 0};
  const int64_t rkeys[3] = {0, 1, 2};
  const int64_t issue_bits[4] = {1, 2, 4, 8};

  int8_t out_cnt = 0;
  int64_t out_tris[30] = {};
  int64_t out_iss = -1;
  PHX_CHECK(phx_mc_implicit_contour_cells(1, 3, signs, values, box, cell_roots, fc_signs, rverts,
                                          rpts, rerrs, riss, rkeys, issue_bits, &out_cnt, out_tris,
                                          &out_iss) == PHX_MC_OK);
  PHX_CHECK(out_iss == 0);
  PHX_CHECK(out_cnt == 1);

  // Verify outward orientation matches gradient (+1, +1, +1)
  auto idx_of = [](int64_t vid) { return vid - 10; };
  const double* p0 = rpts + idx_of(out_tris[0]) * 3;
  const double* p1 = rpts + idx_of(out_tris[1]) * 3;
  const double* p2 = rpts + idx_of(out_tris[2]) * 3;
  const double e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
  const double e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
  const double n[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2],
                       e1[0] * e2[1] - e1[1] * e2[0]};
  PHX_CHECK(n[0] + n[1] + n[2] > 0.0);
}

void test_exact_ear_clip_input_validation() {
  const double verts[9] = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0};
  const int64_t coff[2] = {0, 3};
  const int64_t cverts_ok[3] = {0, 1, 2};
  int64_t toff[2] = {};
  uint8_t valid = 0;
  int64_t total_tris = 0;

  // Non-zero capacity with null out_triangles must be rejected.
  PHX_CHECK(phx_mc_implicit_exact_ear_clip(3, verts, 1, coff, cverts_ok, 1, toff, nullptr, &valid,
                                           &total_tris) == PHX_MC_INVALID_ARGUMENT);

  // Out-of-bounds cycle vertices must be rejected.
  const int64_t cverts_oob[3] = {0, 1, 3};
  const int64_t cverts_neg[3] = {-1, 1, 2};
  int64_t tris[3] = {};
  PHX_CHECK(phx_mc_implicit_exact_ear_clip(3, verts, 1, coff, cverts_oob, 1, toff, tris, &valid,
                                           &total_tris) == PHX_MC_INVALID_INPUT);
  PHX_CHECK(phx_mc_implicit_exact_ear_clip(3, verts, 1, coff, cverts_neg, 1, toff, tris, &valid,
                                           &total_tris) == PHX_MC_INVALID_INPUT);

  // Non-finite vertex coordinates must be rejected.
  const double bad_verts[9] = {
      0.0, 0.0, std::numeric_limits<double>::quiet_NaN(), 1.0, 0.0, 0.0, 0.0, 1.0, 0.0};
  PHX_CHECK(phx_mc_implicit_exact_ear_clip(3, bad_verts, 1, coff, cverts_ok, 1, toff, tris, &valid,
                                           &total_tris) == PHX_MC_NONFINITE_INPUT);
}

}  // namespace

int main() {
  test_octree_subdivide_and_bisect();
  test_exact_ear_clip_and_certification();
  test_contour_cells_including_saddle();
  test_exact_ear_clip_input_validation();
  return phx::mc::test::finish("test_implicit_discovery");
}
