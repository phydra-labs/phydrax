// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "check.hpp"
#include "phx_tspline.h"
#include "wide_integer.hpp"

namespace {

template <std::size_t N>
void pack_rats(const std::vector<std::pair<int64_t, int64_t>>& vals, std::vector<uint8_t>& nums,
               std::vector<uint8_t>& dens) {
  const std::size_t stride = 8 * N;
  nums.assign(vals.size() * stride, 0);
  dens.assign(vals.size() * stride, 0);
  for (std::size_t i = 0; i < vals.size(); ++i) {
    phx::mc::WideInt<N>::from_int64(vals[i].first).store(nums.data() + i * stride);
    phx::mc::WideInt<N>::from_int64(vals[i].second).store(dens.data() + i * stride);
  }
}

template <std::size_t N>
std::pair<int64_t, int64_t> unpack_rat_i64(const std::vector<uint8_t>& nums,
                                           const std::vector<uint8_t>& dens, std::size_t idx) {
  const std::size_t stride = 8 * N;
  const auto n = phx::mc::WideInt<N>::load(nums.data() + idx * stride);
  const auto d = phx::mc::WideInt<N>::load(dens.data() + idx * stride);
  return {static_cast<int64_t>(n.limb[0]), static_cast<int64_t>(d.limb[0])};
}

void test_junction_extensions() {
  // Simple T-mesh on [0, 2] x [0, 2] with one interior T-junction at (1, 1) missing 'right':
  // vertices:
  //   0:(0,0), 1:(1,0), 2:(2,0),
  //   3:(0,1), 4:(1,1),
  //   5:(0,2), 6:(1,2), 7:(2,2)
  // Cells: [0,1]x[0,1], [0,1]x[1,2], [1,2]x[0,2]
  const std::array<int64_t, 16> verts = {
      0, 0, 1, 0, 2, 0, 0, 1, 1, 1, 0, 2, 1, 2, 2, 2,
  };
  const std::array<int32_t, 20> edges = {
      0, 1, 1, 2, 3, 4, 5, 6, 6, 7,  // u edges
      0, 3, 3, 5, 1, 4, 4, 6, 2, 7,  // v edges
  };
  const std::array<uint8_t, 10> axis = {0, 0, 0, 0, 0, 1, 1, 1, 1, 1};
  const std::array<int64_t, 4> domain = {0, 2, 0, 2};

  int64_t count = 0;
  int32_t suitable = 0;
  std::array<phx_mc_tspline_extension, 4> exts{};
  PHX_CHECK(phx_mc_tspline_junction_extensions(8, verts.data(), 10, edges.data(), axis.data(),
                                               domain.data(), 4, &count, exts.data(),
                                               &suitable) == PHX_MC_OK);
  PHX_CHECK(count == 1);
  PHX_CHECK(suitable == 1);
  PHX_CHECK(exts[0].junction_vertex_id == 4);
  PHX_CHECK(exts[0].axis == 0);
  PHX_CHECK(exts[0].missing_direction == 1);  // right
  PHX_CHECK(exts[0].segment[0] == 0 && exts[0].segment[1] == 2 && exts[0].segment[2] == 1 &&
            exts[0].segment[3] == 1);
  PHX_CHECK(exts[0].backward_crossings == 1 && exts[0].forward_crossings == 1);

  // Add a crossing vertical T-junction at (2, 1) missing 'up' inside [0, 3] x [0, 2].
  // Vertices:
  //   0:(0,0), 1:(1,0), 2:(2,0), 3:(3,0),
  //   4:(0,1), 5:(1,1), 6:(2,1), 7:(3,1),
  //   8:(0,2), 9:(1,2), 10:(3,2)
  // Interior T-junction 5:(1,1) missing right (0..3 at v=1),
  // Interior T-junction 6:(2,1) missing up (v=0..2 at u=2) -> intersects at (2,1)!
  const std::array<int64_t, 22> verts2 = {
      0, 0, 1, 0, 2, 0, 3, 0, 0, 1, 1, 1, 2, 1, 3, 1, 0, 2, 1, 2, 3, 2,
  };
  const std::array<int32_t, 28> edges2 = {
      0, 1, 1, 2, 2, 3, 4, 5, 5, 6, 6, 7, 8, 9, 9, 10,  // u edges: wait, (5,6) gives right to 5!
      0, 4, 4, 8, 1, 5, 5, 9, 2, 6, 3, 7,               // v edges
  };
  // Use a clean crossing mesh: [0,3]x[0,3], two orthogonal T-junctions at (1,1) missing right
  // and (2,2) missing down -> horizontal (0..3, v=1) and vertical (u=2, 0..3) intersect at (2,1).
  (void)verts2;
  (void)edges2;
  const std::array<int64_t, 24> verts3 = {
      0, 0, 1, 0, 3, 0, 0, 1, 1, 1, 0, 2, 1, 2, 2, 2, 3, 2, 0, 3, 2, 3, 3, 3,
  };
  // At (1,1) [idx 4]: left(3), down(1), up(6) -> missing right; horizontal ext [0, 3] at v=1.
  // At (2,2) [idx 7]: left(6), right(8), up(10) -> missing down; vertical ext [0, 3] at u=2.
  const std::array<int32_t, 30> edges3 = {
      0, 1, 1, 2, 3, 4, 5, 6, 6, 7, 7, 8,  9, 10, 10, 11,  // 8 u edges
      0, 3, 3, 5, 5, 9, 1, 4, 4, 6, 7, 10, 2, 8,           // 7 v edges (plus 8-11 below)
  };
  (void)edges3;
  const std::array<int32_t, 32> edges3_full = {
      0, 1, 1, 2, 3, 4, 5, 6, 6, 7, 7, 8,  9, 10, 10, 11,  // 8 u edges
      0, 3, 3, 5, 5, 9, 1, 4, 4, 6, 7, 10, 2, 8,  8,  11,  // 8 v edges
  };
  const std::array<uint8_t, 16> axis3 = {
      0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
  };
  const std::array<int64_t, 4> domain3 = {0, 3, 0, 3};
  PHX_CHECK(phx_mc_tspline_junction_extensions(12, verts3.data(), 16, edges3_full.data(),
                                               axis3.data(), domain3.data(), 4, &count, exts.data(),
                                               &suitable) == PHX_MC_OK);
  PHX_CHECK(count == 2);
  PHX_CHECK(suitable == 0);
}

void test_trace_continuity() {
  // Single polynomial f(u, v) = u^3 across two adjacent pieces [0,1]x[0,1] and [1,2]x[0,1].
  // On [0,1]: u = t -> t^3 has Bernstein coeffs [0, 0, 0, 1] in u, constant [1,1,1,1] in v.
  // On [1,2]: u = 1 + t -> (1 + t)^3 = 1 + 3t + 3t^2 + t^3.
  // In cubic Bernstein basis on [0,1]:
  //   1 = B0 + B1 + B2 + B3
  //   3t = B1 + 2 B2 + 3 B3
  //   3t^2 = B2 + 3 B3
  //   t^3 = B3
  // Sum: [1, 2, 4, 8].
  std::vector<std::pair<int64_t, int64_t>> bounds = {
      {0, 1}, {1, 1}, {0, 1}, {1, 1}, {1, 1}, {2, 1}, {0, 1}, {1, 1},
  };
  std::vector<uint8_t> b_n;
  std::vector<uint8_t> b_d;
  pack_rats<4>(bounds, b_n, b_d);
  const std::array<int64_t, 3> offsets = {0, 1, 2};
  const std::array<int32_t, 2> anchors = {0, 0};

  std::vector<std::pair<int64_t, int64_t>> ops;
  const std::array<int64_t, 4> p0_u = {0, 0, 0, 1};
  const std::array<int64_t, 4> p1_u = {1, 2, 4, 8};
  for (int u = 0; u < 4; ++u) {
    for (int v = 0; v < 4; ++v)
      ops.emplace_back(p0_u[static_cast<std::size_t>(u)], 1);
  }
  for (int u = 0; u < 4; ++u) {
    for (int v = 0; v < 4; ++v)
      ops.emplace_back(p1_u[static_cast<std::size_t>(u)], 1);
  }
  std::vector<uint8_t> o_n;
  std::vector<uint8_t> o_d;
  pack_rats<4>(ops, o_n, o_d);

  int32_t continuous = 0;
  PHX_CHECK(phx_mc_tspline_verify_trace_continuity(2, 2, 4, b_n.data(), b_d.data(), offsets.data(),
                                                   anchors.data(), o_n.data(), o_d.data(),
                                                   &continuous) == PHX_MC_OK);
  PHX_CHECK(continuous == 1);

  // Perturb second piece's u=1 coefficient from 2 to 3 -> breaks C^1 continuity.
  ops[16 + 4] = {3, 1};
  pack_rats<4>(ops, o_n, o_d);
  PHX_CHECK(phx_mc_tspline_verify_trace_continuity(2, 2, 4, b_n.data(), b_d.data(), offsets.data(),
                                                   anchors.data(), o_n.data(), o_d.data(),
                                                   &continuous) == PHX_MC_OK);
  PHX_CHECK(continuous == 0);
}

void test_piece_jacobian_bounds() {
  // Exact identity map (x, y, w) = (u, v, 1) on [0, 1] x [0, 1].
  // Cubic Bernstein coefficients of u are i/3, of v are j/3, of w are 1.
  std::vector<std::pair<int64_t, int64_t>> hom;
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      hom.emplace_back(i, 3);
      hom.emplace_back(j, 3);
      hom.emplace_back(1, 1);
    }
  }
  std::vector<uint8_t> h_n;
  std::vector<uint8_t> h_d;
  pack_rats<4>(hom, h_n, h_d);
  std::vector<uint8_t> w_n;
  std::vector<uint8_t> w_d;
  pack_rats<4>({{1, 1}, {1, 1}}, w_n, w_d);

  int32_t denom_pos = 0;
  uint8_t valid = 0;
  std::vector<uint8_t> dl_n(32, 0);
  std::vector<uint8_t> dl_d(32, 0);
  std::vector<uint8_t> dlo_n(4 * 32, 0);
  std::vector<uint8_t> dlo_d(4 * 32, 0);
  std::vector<uint8_t> dhi_n(4 * 32, 0);
  std::vector<uint8_t> dhi_d(4 * 32, 0);

  PHX_CHECK(phx_mc_tspline_piece_jacobian_bounds(1, 2, 4, h_n.data(), h_d.data(), w_n.data(),
                                                 w_d.data(), &denom_pos, &valid, dl_n.data(),
                                                 dl_d.data(), dlo_n.data(), dlo_d.data(),
                                                 dhi_n.data(), dhi_d.data()) == PHX_MC_OK);
  PHX_CHECK(denom_pos == 1);
  PHX_CHECK(valid == 1);
  PHX_CHECK(unpack_rat_i64<4>(dl_n, dl_d, 0) == std::make_pair(int64_t{1}, int64_t{1}));
  // dx/du = 1, dx/dv = 0, dy/du = 0, dy/dv = 1.
  PHX_CHECK(unpack_rat_i64<4>(dlo_n, dlo_d, 0) == std::make_pair(int64_t{1}, int64_t{1}));
  PHX_CHECK(unpack_rat_i64<4>(dhi_n, dhi_d, 0) == std::make_pair(int64_t{1}, int64_t{1}));
  PHX_CHECK(unpack_rat_i64<4>(dlo_n, dlo_d, 1) == std::make_pair(int64_t{0}, int64_t{1}));
  PHX_CHECK(unpack_rat_i64<4>(dhi_n, dhi_d, 1) == std::make_pair(int64_t{0}, int64_t{1}));
  PHX_CHECK(unpack_rat_i64<4>(dlo_n, dlo_d, 2) == std::make_pair(int64_t{0}, int64_t{1}));
  PHX_CHECK(unpack_rat_i64<4>(dhi_n, dhi_d, 2) == std::make_pair(int64_t{0}, int64_t{1}));
  PHX_CHECK(unpack_rat_i64<4>(dlo_n, dlo_d, 3) == std::make_pair(int64_t{1}, int64_t{1}));
  PHX_CHECK(unpack_rat_i64<4>(dhi_n, dhi_d, 3) == std::make_pair(int64_t{1}, int64_t{1}));

  // Non-positive weight fails cleanly with denom_pos == 0.
  hom[2] = {0, 1};
  pack_rats<4>(hom, h_n, h_d);
  PHX_CHECK(phx_mc_tspline_piece_jacobian_bounds(1, 2, 4, h_n.data(), h_d.data(), w_n.data(),
                                                 w_d.data(), &denom_pos, &valid, dl_n.data(),
                                                 dl_d.data(), dlo_n.data(), dlo_d.data(),
                                                 dhi_n.data(), dhi_d.data()) == PHX_MC_OK);
  PHX_CHECK(denom_pos == 0);
  PHX_CHECK(valid == 0);
}

void test_solve_local_transfer() {
  // Overdetermined consistent 3x2 system:
  //   [1, 2] [x0] = [5]
  //   [3, 1] [x1] = [5]
  //   [4, 3]      = [10]
  // Unique exact solution: x0 = 1, x1 = 2.
  std::vector<uint8_t> a_n;
  std::vector<uint8_t> a_d;
  std::vector<uint8_t> b_n;
  std::vector<uint8_t> b_d;
  pack_rats<4>({{1, 1}, {2, 1}, {3, 1}, {1, 1}, {4, 1}, {3, 1}}, a_n, a_d);
  pack_rats<4>({{5, 1}, {5, 1}, {10, 1}}, b_n, b_d);
  std::vector<uint8_t> x_n(2 * 32, 0);
  std::vector<uint8_t> x_d(2 * 32, 0);
  int32_t rank = 0;
  int32_t consistent = 0;
  PHX_CHECK(phx_mc_tspline_solve_local_transfer(3, 2, 1, 4, a_n.data(), a_d.data(), b_n.data(),
                                                b_d.data(), &rank, &consistent, x_n.data(),
                                                x_d.data()) == PHX_MC_OK);
  PHX_CHECK(rank == 2);
  PHX_CHECK(consistent == 1);
  PHX_CHECK(unpack_rat_i64<4>(x_n, x_d, 0) == std::make_pair(int64_t{1}, int64_t{1}));
  PHX_CHECK(unpack_rat_i64<4>(x_n, x_d, 1) == std::make_pair(int64_t{2}, int64_t{1}));

  // Make third row inconsistent: 4*1 + 3*2 != 11.
  pack_rats<4>({{5, 1}, {5, 1}, {11, 1}}, b_n, b_d);
  PHX_CHECK(phx_mc_tspline_solve_local_transfer(3, 2, 1, 4, a_n.data(), a_d.data(), b_n.data(),
                                                b_d.data(), &rank, &consistent, x_n.data(),
                                                x_d.data()) == PHX_MC_OK);
  PHX_CHECK(rank == 2);
  PHX_CHECK(consistent == 0);

  // Rank-deficient 2x2 system.
  pack_rats<4>({{1, 1}, {2, 1}, {2, 1}, {4, 1}}, a_n, a_d);
  pack_rats<4>({{3, 1}, {6, 1}}, b_n, b_d);
  PHX_CHECK(phx_mc_tspline_solve_local_transfer(2, 2, 1, 4, a_n.data(), a_d.data(), b_n.data(),
                                                b_d.data(), &rank, &consistent, x_n.data(),
                                                x_d.data()) == PHX_MC_OK);
  PHX_CHECK(rank == 1);
  PHX_CHECK(consistent == 1);

  // Overflowing buffer dimensions must be rejected cleanly with PHX_MC_RANGE_ERROR.
  int32_t continuous = 0;
  uint8_t dummy_byte = 0;
  int64_t dummy_off = 0;
  int32_t dummy_i32 = 0;
  PHX_CHECK(phx_mc_tspline_verify_trace_continuity(
                std::numeric_limits<int64_t>::max(), 0, 4, &dummy_byte, &dummy_byte, &dummy_off,
                &dummy_i32, &dummy_byte, &dummy_byte, &continuous) == PHX_MC_RANGE_ERROR);
  int32_t denom_pos = 0;
  PHX_CHECK(phx_mc_tspline_piece_jacobian_bounds(
                std::numeric_limits<int64_t>::max() / 4, 2, 4, &dummy_byte, &dummy_byte,
                &dummy_byte, &dummy_byte, &denom_pos, &dummy_byte, &dummy_byte, &dummy_byte,
                &dummy_byte, &dummy_byte, &dummy_byte, &dummy_byte) == PHX_MC_RANGE_ERROR);
}

}  // namespace

int main() {
  test_junction_extensions();
  test_trace_continuity();
  test_piece_jacobian_bounds();
  test_solve_local_transfer();
  return 0;
}
