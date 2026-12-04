//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Sub-Slice 6.3 C++ unit tests: Niggli reduction, HNF sublattice enumeration,
// integer basis enumeration, LAPJV periodic threshold matching, 1-WL color
// refinement, stereo VF2 correspondence, Kekule matching, ring BFS, and
// checked affine group closure / Wyckoff stabilizer & cosets.
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "check.hpp"
#include "phx_domain_cpu.h"

namespace {

void test_niggli_and_sublattices() {
  // Sheared cubic lattice (unimodular shear of 3*I) must reduce back to 3*I metric.
  const double sheared[9] = {
      3.0, 0.0, 0.0, 3.0, 3.0, 0.0, 6.0, 3.0, 3.0,
  };
  int64_t transform[9] = {};
  double vectors[9] = {}, metric[9] = {}, eps = 0.0;
  int32_t iters = 0;
  int64_t det = 0;
  uint8_t cond = 0, reduced = 0;
  PHX_CHECK(phx_compute_crystal_niggli_reduce(sheared, 1e-5, 1000, transform, vectors, metric,
                                              &iters, &eps, &det, &cond,
                                              &reduced) == PHX_COMPUTE_OK);
  PHX_CHECK(reduced == 1 && cond == 1 && det == 1);
  PHX_CHECK_NEAR(metric[0], 9.0, 1e-10);
  PHX_CHECK_NEAR(metric[4], 9.0, 1e-10);
  PHX_CHECK_NEAR(metric[8], 9.0, 1e-10);
  PHX_CHECK_NEAR(metric[1], 0.0, 1e-10);

  // Index 2 sublattices in Z^3: count = 1 + 2 + 4 = 7.
  int64_t mats[7 * 9] = {};
  int64_t count = 0;
  PHX_CHECK(phx_compute_crystal_enumerate_sublattices(2, 10, mats, &count) == PHX_COMPUTE_OK);
  PHX_CHECK(count == 7);
  PHX_CHECK(phx_compute_crystal_enumerate_sublattices(2, 5, mats, &count) ==
            PHX_COMPUTE_CAPACITY_EXCEEDED);
  PHX_CHECK(count == 7);
}

void test_bases_and_match_threshold() {
  // Cubic cell: 48 signed permutation matrices have |det| == 1 and preserve metric.
  const double cubic[9] = {
      4.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 4.0,
  };
  std::vector<int64_t> mats(64 * 9);
  std::vector<double> res(64);
  int64_t found = 0, lat_vecs = 0, checks = 0;
  uint32_t exhausted = 0;
  PHX_CHECK(phx_compute_crystal_enumerate_bases(cubic, cubic, 1e-3, 1000, 10000, 64, mats.data(),
                                                res.data(), &found, &lat_vecs, &checks,
                                                &exhausted) == PHX_COMPUTE_OK);
  PHX_CHECK(found == 48 && exhausted == 0);

  // Periodic threshold match on 4-atom rocksalt motif with shift (0.25, 0.25, 0.25).
  const double left[12] = {0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.5};
  const double right[12] = {0.75, 0.75, 0.25, 0.25, 0.25, 0.25, 0.25, 0.75, 0.75, 0.75, 0.25, 0.75};
  const int64_t sp[4] = {11, 17, 17, 17};
  const int64_t spr[4] = {17, 11, 17, 17};
  const double shift[3] = {0.25, 0.25, 0.25};
  uint8_t feasible = 0, unique = 0;
  int64_t mapping[4] = {};
  double disp[12] = {};
  PHX_CHECK(phx_compute_crystal_match_threshold(4, cubic, left, sp, right, spr, shift, 0.1,
                                                &feasible, &unique, mapping,
                                                disp) == PHX_COMPUTE_OK);
  PHX_CHECK(feasible == 1 && unique == 1);
  PHX_CHECK(mapping[0] == 1 && mapping[1] == 0 && mapping[2] == 3 && mapping[3] == 2);
}

void test_wl_vf2_kekule_ring() {
  // Benzene ring (6 carbons, aromatic order 4): 12 automorphisms (D6), ring size 6, Kekule valid.
  const int64_t labels[6] = {6, 6, 6, 6, 6, 6};
  const int32_t adj_off[7] = {0, 2, 4, 6, 8, 10, 12};
  const int32_t adj_nb[12] = {1, 5, 0, 2, 1, 3, 2, 4, 3, 5, 4, 0};
  const int32_t adj_el[12] = {4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4};

  phx_crystal_graph_view gv{};
  gv.n_nodes = 6;
  gv.label_width = 1;
  gv.node_labels = labels;
  gv.adj_offsets = adj_off;
  gv.adj_neighbors = adj_nb;
  gv.adj_edge_labels = adj_el;

  std::vector<int32_t> mappings(32 * 6);
  int32_t num_maps = 0, status = -1;
  int64_t nodes_vis = 0;
  PHX_CHECK(phx_compute_crystal_correspond(&gv, &gv, -1, -1, 0, 32, 10000, mappings.data(),
                                           &num_maps, &status, &nodes_vis) == PHX_COMPUTE_OK);
  PHX_CHECK(status == 0 && num_maps == 12);

  // Shortest ring through bond 0-1 is 6.
  const int32_t path[2] = {0, 1};
  int32_t ring = 0;
  PHX_CHECK(phx_compute_crystal_ring_through(6, adj_off, adj_nb, 2, path, 7, &ring) ==
            PHX_COMPUTE_OK);
  PHX_CHECK(ring == 6);

  // Kekule matching on benzene (all 6 atoms required, 6 aromatic bonds -> 3 doubled).
  const int32_t bu[6] = {0, 1, 2, 3, 4, 5};
  const int32_t bv[6] = {1, 2, 3, 4, 5, 0};
  const int32_t bo[6] = {4, 4, 4, 4, 4, 4};
  const int32_t req[6] = {0, 1, 2, 3, 4, 5};
  const uint8_t flex[6] = {0, 0, 0, 0, 0, 0};
  uint8_t doubled[6] = {};
  int32_t kstatus = -1;
  PHX_CHECK(phx_compute_crystal_kekule_match(6, 6, bu, bv, bo, 6, req, flex, 1000, doubled,
                                             &kstatus) == PHX_COMPUTE_OK);
  PHX_CHECK(kstatus == 0);
  int cnt = 0;
  for (uint8_t d : doubled)
    cnt += d;
  PHX_CHECK(cnt == 3);
}

void test_affine_closure_and_wyckoff() {
  // P2_1/c-like generator: inversion + 2_1 screw along y -> order 4.
  const int64_t gen_rot[18] = {
      -1, 0, 0, 0, -1, 0, 0, 0, -1, -1, 0, 0, 0, 1, 0, 0, 0, -1,
  };
  const int64_t gen_tr[6] = {0, 0, 0, 0, 1, 1};  // denom = 2
  int64_t out_rot[8 * 9] = {};
  int64_t out_tr[8 * 3] = {};
  int32_t order = 0;
  PHX_CHECK(phx_compute_crystal_close_affine_group(2, 2, gen_rot, gen_tr, 8, out_rot, out_tr,
                                                   &order) == PHX_COMPUTE_OK);
  PHX_CHECK(order == 4);

  // Origin (0,0,0) is fixed by identity and inversion -> stabilizer order 2, 2 cosets.
  const int64_t pt[3] = {0, 0, 0};
  int32_t stab_idx[4] = {};
  int64_t shifts[12] = {};
  int32_t stab_cnt = 0;
  PHX_CHECK(phx_compute_crystal_wyckoff_stabilizer(order, 2, out_rot, out_tr, 1, pt, 0, nullptr,
                                                   stab_idx, shifts, &stab_cnt) == PHX_COMPUTE_OK);
  PHX_CHECK(stab_cnt == 2);

  int32_t cosets[4] = {};
  int32_t coset_cnt = 0;
  PHX_CHECK(phx_compute_crystal_wyckoff_cosets(order, 2, out_rot, out_tr, stab_cnt, stab_idx,
                                               cosets, &coset_cnt) == PHX_COMPUTE_OK);
  PHX_CHECK(coset_cnt == 2);
}

void test_audit_regressions_crystal() {
  // H6: SI-unit lattice (3e-10 m) must pass scale-invariant is_pd_3x3 in Niggli reduction.
  {
    const double si_cell[9] = {3.0e-10, 0.0, 0.0, 3.0e-10, 3.0e-10, 0.0, 0.0, 0.0, 3.0e-10};
    int64_t tr[9] = {}, det = 0;
    double vec[9] = {}, met[9] = {}, eps = 0.0;
    int32_t iters = 0;
    uint8_t cond = 0, red = 0;
    PHX_CHECK(phx_compute_crystal_niggli_reduce(si_cell, 1e-5, 1000, tr, vec, met, &iters, &eps,
                                                &det, &cond, &red) == PHX_COMPUTE_OK);
    PHX_CHECK(red == 1 && cond == 1 && (det == 1 || det == -1));
    PHX_CHECK_NEAR(met[0], 9.0e-20, 1e-30);
  }

  // H7: Negative / NaN threshold refused; skewed 60-degree cell finds exact shortest periodic
  // image.
  {
    const double s3 = std::sqrt(3.0) * 0.5;
    const double hex60[9] = {1.0, 0.0, 0.0, 0.5, s3, 0.0, 0.0, 0.0, 1.0};
    const double left[3] = {0.0, 0.0, 0.0};
    const double right[3] = {0.45, 0.45, 0.0};
    const int64_t sp[1] = {6};
    const double shift[3] = {0.0, 0.0, 0.0};
    uint8_t feasible = 0, unique = 0;
    int64_t mapping[1] = {};
    double disp[3] = {};

    // Negative and NaN thresholds refused.
    PHX_CHECK(phx_compute_crystal_match_threshold(1, hex60, left, sp, right, sp, shift, -0.5,
                                                  &feasible, &unique, mapping,
                                                  disp) == PHX_COMPUTE_INVALID_ARGUMENT);
    PHX_CHECK(phx_compute_crystal_match_threshold(
                  1, hex60, left, sp, right, sp, shift, std::numeric_limits<double>::quiet_NaN(),
                  &feasible, &unique, mapping, disp) == PHX_COMPUTE_INVALID_ARGUMENT);

    // True shortest image for d_frac=(0.45, 0.45, 0) in 60-deg cell is (-0.55, 0.45, 0):
    // cart = (-0.55 + 0.225, 0.45*s3, 0) = (-0.325, 0.3897114, 0), norm = sqrt(0.2575) ~= 0.5074.
    // Naive [-0.5, 0.5] gives norm = sqrt(0.6075) ~= 0.7794 > 0.6!
    PHX_CHECK(phx_compute_crystal_match_threshold(1, hex60, left, sp, right, sp, shift, 0.6,
                                                  &feasible, &unique, mapping,
                                                  disp) == PHX_COMPUTE_OK);
    PHX_CHECK(feasible == 1 && unique == 1 && mapping[0] == 0);
    const double dist = std::sqrt(disp[0] * disp[0] + disp[1] * disp[1] + disp[2] * disp[2]);
    PHX_CHECK_NEAR(dist, std::sqrt(0.2575), 1e-12);
  }

  // M: enumerate_bases refuses zero-length / non-finite right_vectors.
  {
    const double cubic[9] = {2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0};
    const double zero_r[9] = {2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0};
    const double nan_r[9] = {std::numeric_limits<double>::quiet_NaN(), 0, 0, 0, 2, 0, 0, 0, 2};
    int64_t mats[9] = {}, found = 0, lv = 0, chk = 0;
    double res[1] = {};
    uint32_t mask = 0;
    PHX_CHECK(phx_compute_crystal_enumerate_bases(cubic, zero_r, 1e-3, 100, 100, 1, mats, res,
                                                  &found, &lv, &chk,
                                                  &mask) == PHX_COMPUTE_DEGENERATE_INPUT);
    PHX_CHECK(phx_compute_crystal_enumerate_bases(cubic, nan_r, 1e-3, 100, 100, 1, mats, res,
                                                  &found, &lv, &chk,
                                                  &mask) == PHX_COMPUTE_NONFINITE_INPUT);
  }

  // C8: Symmetric target stereocenter refusal + OOB / null checks in correspond, kekule, ring.
  {
    // 5-node star graph: center 0 bonded to leaves 1,2,3,4.
    const int64_t labels[5] = {6, 1, 2, 3, 4};
    const int32_t off[6] = {0, 4, 5, 6, 7, 8};
    const int32_t nb[8] = {1, 2, 3, 4, 0, 0, 0, 0};
    const int32_t el[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    const int32_t tet_c[1] = {0};
    const int32_t tet_s[1] = {1};

    phx_crystal_graph_view src{};
    src.n_nodes = 5;
    src.label_width = 1;
    src.node_labels = labels;
    src.adj_offsets = off;
    src.adj_neighbors = nb;
    src.adj_edge_labels = el;

    phx_crystal_graph_view tgt = src;
    tgt.n_tetrahedral = 1;
    tgt.tet_centers = tet_c;
    tgt.tet_signs = tet_s;

    int32_t maps[5] = {}, nmaps = 0, st = -1;
    int64_t vis = 0;
    PHX_CHECK(phx_compute_crystal_correspond(&src, &tgt, -1, -1, 0, 1, 100, maps, &nmaps, &st,
                                             &vis) == PHX_COMPUTE_OK);
    PHX_CHECK(st == 1 && nmaps == 0);  // target has a stereocenter source lacks -> incompatible!

    // Null adj_offsets in graph view rejected.
    phx_crystal_graph_view bad = src;
    bad.adj_offsets = nullptr;
    PHX_CHECK(phx_compute_crystal_correspond(&bad, &src, -1, -1, 0, 1, 100, maps, &nmaps, &st,
                                             &vis) == PHX_COMPUTE_INVALID_ARGUMENT);

    // OOB atom in kekule_match and ring_through rejected.
    const int32_t bu[1] = {0}, bv[1] = {9}, bo[1] = {4}, req[1] = {0};
    const uint8_t flex[2] = {1, 1};
    uint8_t doubled[1] = {};
    int32_t kst = 0;
    PHX_CHECK(phx_compute_crystal_kekule_match(2, 1, bu, bv, bo, 1, req, flex, 10, doubled, &kst) ==
              PHX_COMPUTE_INDEX_RANGE_ERROR);

    const int32_t bad_path[2] = {0, 99};
    int32_t rsize = 0;
    PHX_CHECK(phx_compute_crystal_ring_through(5, off, nb, 2, bad_path, 5, &rsize) ==
              PHX_COMPUTE_INDEX_RANGE_ERROR);
  }
}

}  // namespace

int main() {
  test_niggli_and_sublattices();
  test_bases_and_match_threshold();
  test_wl_vf2_kekule_ring();
  test_affine_closure_and_wyckoff();
  test_audit_regressions_crystal();
  return phx::compute::test::finish("test_domain_crystal");
}
