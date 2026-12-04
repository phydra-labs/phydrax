//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Layer 1 (phx_graph_tda_csr) unit tests: all coloring modes (including
// symmetric star coloring & numeric recovery), DAE matching + 5000-node
// iterative Tarjan SCC, exact 128-bit distributed partition proposals,
// Threefry2x32 Wolff cluster step, Dijkstra + tight-BFS shortest-path field,
// Euclidean/periodic KD-tree spatial queries with banker's rounding ties, and
// flat CSR DependencyMap store & bulk propagation kernels.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include "check.hpp"
#include "phx_compute_base.h"
#include "phx_graph_tda_csr.h"

namespace {

void test_distance2_and_validator() {
  // 5x5 tridiagonal band matrix: distance-2 LDF coloring needs 3 colors.
  constexpr int64_t n = 5;
  std::vector<int64_t> rows;
  std::vector<int64_t> cols;
  for (int64_t r = 0; r < n; ++r) {
    for (int64_t c = std::max<int64_t>(0, r - 1); c < std::min<int64_t>(n, r + 2); ++c) {
      rows.push_back(r);
      cols.push_back(c);
    }
  }
  const auto nnz = static_cast<int64_t>(rows.size());
  std::vector<int32_t> colors(n, -99);
  int32_t num_colors = -1;
  PHX_CHECK(phx_compute_color_distance2_bipartite(n, n, nnz, rows.data(), cols.data(),
                                                  colors.data(), &num_colors) == PHX_COMPUTE_OK);
  PHX_CHECK(num_colors == 3);

  int32_t valid = 0;
  PHX_CHECK(phx_compute_validate_ordinary_coloring(n, n, nnz, rows.data(), cols.data(),
                                                   colors.data(), num_colors,
                                                   &valid) == PHX_COMPUTE_OK);
  PHX_CHECK(valid == 1);

  // Induce a collision: vertices 0 and 1 share row 0.
  std::vector<int32_t> bad = colors;
  bad[0] = bad[1];
  PHX_CHECK(phx_compute_validate_ordinary_coloring(n, n, nnz, rows.data(), cols.data(), bad.data(),
                                                   num_colors, &valid) == PHX_COMPUTE_OK);
  PHX_CHECK(valid == 0);

  // Inactive vertex remains -1.
  std::vector<int64_t> sparse_r = {0, 2};
  std::vector<int64_t> sparse_c = {0, 2};
  std::vector<int32_t> sparse_colors(4, 0);
  PHX_CHECK(phx_compute_color_distance2_bipartite(4, 4, 2, sparse_r.data(), sparse_c.data(),
                                                  sparse_colors.data(),
                                                  &num_colors) == PHX_COMPUTE_OK);
  PHX_CHECK(num_colors == 1);
  PHX_CHECK(sparse_colors[0] == 0 && sparse_colors[1] == -1 && sparse_colors[2] == 0 &&
            sparse_colors[3] == -1);
}

void verify_star_coloring_and_recovery(int64_t n, const std::vector<int64_t>& rows,
                                       const std::vector<int64_t>& cols,
                                       int32_t max_expected_colors) {
  const auto nnz = static_cast<int64_t>(rows.size());
  std::vector<int32_t> colors(static_cast<std::size_t>(n), -99);
  std::vector<int32_t> gc(static_cast<std::size_t>(nnz), -99);
  std::vector<int32_t> ge(static_cast<std::size_t>(nnz), -99);
  int32_t num_colors = -1;
  PHX_CHECK(phx_compute_color_symmetric_star(n, nnz, rows.data(), cols.data(), colors.data(),
                                             gc.data(), ge.data(), &num_colors) == PHX_COMPUTE_OK);
  if (max_expected_colors >= 0) {
    PHX_CHECK(num_colors <= max_expected_colors);
  }
  int32_t err = -1;
  PHX_CHECK(phx_compute_validate_symmetric_coloring(n, nnz, rows.data(), cols.data(), colors.data(),
                                                    gc.data(), ge.data(), num_colors, 0,
                                                    &err) == PHX_COMPUTE_OK);
  PHX_CHECK(err == 0);

  // Simulate exact numeric symmetric Hessian compression and extraction.
  std::vector<double> compressed(static_cast<std::size_t>(num_colors) * static_cast<std::size_t>(n),
                                 0.0);
  auto entry_val = [](int64_t r, int64_t c) -> double {
    const int64_t a = std::min(r, c);
    const int64_t b = std::max(r, c);
    return static_cast<double>((a + 1) * 1000 + (b + 1));
  };
  for (std::size_t k = 0; k < static_cast<std::size_t>(nnz); ++k) {
    const int32_t col_color = colors[static_cast<std::size_t>(cols[k])];
    PHX_CHECK(col_color >= 0 && col_color < num_colors);
    compressed[static_cast<std::size_t>(col_color) * static_cast<std::size_t>(n) +
               static_cast<std::size_t>(rows[k])] += entry_val(rows[k], cols[k]);
  }
  for (std::size_t k = 0; k < static_cast<std::size_t>(nnz); ++k) {
    const double recovered =
        compressed[static_cast<std::size_t>(gc[k]) * static_cast<std::size_t>(n) +
                   static_cast<std::size_t>(ge[k])];
    PHX_CHECK_NEAR(recovered, entry_val(rows[k], cols[k]), 1e-12);
  }
}

void test_symmetric_star_coloring() {
  // 1. Arrowhead (star) matrix of size 20: distance-2 needs 20 colors, star needs ONLY 2!
  constexpr int64_t n_star = 20;
  std::vector<int64_t> rows;
  std::vector<int64_t> cols;
  for (int64_t i = 0; i < n_star; ++i) {
    rows.push_back(i);
    cols.push_back(i);
  }
  for (int64_t j = 1; j < n_star; ++j) {
    rows.push_back(0);
    cols.push_back(j);
    rows.push_back(j);
    cols.push_back(0);
  }
  verify_star_coloring_and_recovery(n_star, rows, cols, 2);

  // 2. Asymmetric matrix must be rejected.
  std::vector<int64_t> asym_r = {0, 0, 1};
  std::vector<int64_t> asym_c = {0, 1, 1};
  std::vector<int32_t> colors(2);
  std::vector<int32_t> gc(3);
  std::vector<int32_t> ge(3);
  int32_t nc = 0;
  PHX_CHECK(phx_compute_color_symmetric_star(2, 3, asym_r.data(), asym_c.data(), colors.data(),
                                             gc.data(), ge.data(),
                                             &nc) == PHX_COMPUTE_INVALID_INPUT);

  // 3. Random symmetric graphs (25 instances) with diagonal & partial missing diagonal.
  std::mt19937 rng(2026);  // NOLINT(bugprone-random-generator-seed)
  for (int trial = 0; trial < 25; ++trial) {
    const int64_t n = 12 + (trial % 15);
    const double p = (trial % 3 == 0) ? 0.15 : ((trial % 3 == 1) ? 0.35 : 0.6);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    std::vector<int64_t> r_vec;
    std::vector<int64_t> c_vec;
    for (int64_t i = 0; i < n; ++i) {
      if (trial % 2 == 0 || dist(rng) < 0.7) {
        r_vec.push_back(i);
        c_vec.push_back(i);
      }
      for (int64_t j = i + 1; j < n; ++j) {
        if (dist(rng) < p) {
          r_vec.push_back(i);
          c_vec.push_back(j);
          r_vec.push_back(j);
          c_vec.push_back(i);
        }
      }
    }
    verify_star_coloring_and_recovery(n, r_vec, c_vec, -1);
  }

  // 4. Validator error codes: error 1 (wrong coordinates) vs error 2 (collision).
  std::vector<int64_t> r2 = {0, 0, 1, 1};
  std::vector<int64_t> c2 = {0, 1, 0, 1};
  std::vector<int32_t> col2 = {0, 1};
  std::vector<int32_t> bad_gc = {1, 1, 0, 1};  // entry (0, 0) points to color 1 != colors[0]
  std::vector<int32_t> bad_ge = {0, 0, 1, 1};
  int32_t err = 0;
  PHX_CHECK(phx_compute_validate_symmetric_coloring(2, 4, r2.data(), c2.data(), col2.data(),
                                                    bad_gc.data(), bad_ge.data(), 2, 0,
                                                    &err) == PHX_COMPUTE_OK);
  PHX_CHECK(err == 1);

  std::vector<int32_t> same_col = {0, 0};
  std::vector<int32_t> gc_col = {0, 0, 0, 0};
  std::vector<int32_t> ge_col = {0, 0, 1, 1};
  PHX_CHECK(phx_compute_validate_symmetric_coloring(2, 4, r2.data(), c2.data(), same_col.data(),
                                                    gc_col.data(), ge_col.data(), 1, 0,
                                                    &err) == PHX_COMPUTE_OK);
  PHX_CHECK(err == 2);
}

void test_hypergraph_and_special_colorings() {
  // Natural hypergraph coloring with overflow cap.
  // 4 items all sharing resource 0 -> colors 0, 1, -1, -1 when max_colors = 2.
  std::vector<int64_t> offsets = {0, 1, 2, 3, 4};
  std::vector<int32_t> res = {0, 0, 0, 0};
  std::vector<int32_t> colors(4, -99);
  int32_t nc = -1;
  PHX_CHECK(phx_compute_color_hypergraph_natural(4, 1, offsets.data(), res.data(), 2, colors.data(),
                                                 &nc) == PHX_COMPUTE_OK);
  PHX_CHECK(nc == 2);
  PHX_CHECK(colors[0] == 0 && colors[1] == 1 && colors[2] == -1 && colors[3] == -1);

  // Hex checkerboard parity on 2x2x1 grid of 4 hexahedra (shared faces).
  // 3x3x2 vertices -> index (x, y, z) = x*6 + y*2 + z.
  auto vid = [](int x, int y, int z) -> int32_t { return x * 6 + y * 2 + z; };
  std::vector<int32_t> hexes;
  for (int x = 0; x < 2; ++x) {
    for (int y = 0; y < 2; ++y) {
      hexes.push_back(vid(x, y, 0));
      hexes.push_back(vid(x + 1, y, 0));
      hexes.push_back(vid(x, y + 1, 0));
      hexes.push_back(vid(x + 1, y + 1, 0));
      hexes.push_back(vid(x, y, 1));
      hexes.push_back(vid(x + 1, y, 1));
      hexes.push_back(vid(x, y + 1, 1));
      hexes.push_back(vid(x + 1, y + 1, 1));
    }
  }
  std::vector<uint8_t> parity(4, 9);
  PHX_CHECK(phx_compute_hex_checkerboard_parity(4, hexes.data(), parity.data()) == PHX_COMPUTE_OK);
  PHX_CHECK(parity[0] == 0 && parity[1] == 1 && parity[2] == 1 && parity[3] == 0);

  // Degree-ordered hypergraph coloring (contact PGS).
  // Item 0: empty, Item 1: {0, 1}, Item 2: {1, 2}, Item 3: {1}.
  // Degrees: res 0 -> 1, res 1 -> 3, res 2 -> 1.
  // Priority: 1 (deg 3), 2 (deg 3), 3 (deg 3), 0 (deg 0).
  // Colors: 1->0, 2->1, 3->2, 0->0. Sorted per color: color 0: [0, 1], color 1: [2], color 2: [3].
  std::vector<int64_t> d_off = {0, 0, 2, 4, 5};
  std::vector<int32_t> d_res = {0, 1, 1, 2, 1};
  std::vector<int32_t> d_col(4);
  std::vector<int32_t> d_ord(4);
  std::vector<int64_t> d_goff(5);
  PHX_CHECK(phx_compute_color_hypergraph_degree(4, 3, d_off.data(), d_res.data(), d_col.data(),
                                                d_ord.data(), d_goff.data(),
                                                &nc) == PHX_COMPUTE_OK);
  PHX_CHECK(nc == 3);
  PHX_CHECK(d_col[0] == 0 && d_col[1] == 0 && d_col[2] == 1 && d_col[3] == 2);
  PHX_CHECK(d_goff[0] == 0 && d_goff[1] == 2 && d_goff[2] == 3 && d_goff[3] == 4);
  PHX_CHECK(d_ord[0] == 0 && d_ord[1] == 1 && d_ord[2] == 2 && d_ord[3] == 3);

  // Incremental marker recoloring: 3 mutually adjacent bubbles with capacity 2 fails,
  // capacity 3 succeeds and recolors larger IDs.
  std::vector<int64_t> slot_ids = {1, 2, 3};
  std::vector<int32_t> init_cols = {0, 0, 0};
  std::vector<int32_t> p0 = {0, 0, 1};
  std::vector<int32_t> p1 = {1, 2, 2};
  std::vector<int32_t> out_cols(3, -1);
  int32_t feasible = -1;
  PHX_CHECK(phx_compute_color_incremental_markers(
                3, slot_ids.data(), init_cols.data(), 3, p0.data(), p1.data(), 2, 0, 0, nullptr,
                nullptr, 0, nullptr, nullptr, out_cols.data(), &feasible) == PHX_COMPUTE_OK);
  PHX_CHECK(feasible == 0);

  PHX_CHECK(phx_compute_color_incremental_markers(
                3, slot_ids.data(), init_cols.data(), 3, p0.data(), p1.data(), 3, 0, 0, nullptr,
                nullptr, 0, nullptr, nullptr, out_cols.data(), &feasible) == PHX_COMPUTE_OK);
  PHX_CHECK(feasible == 1);
  PHX_CHECK(out_cols[0] == 0 && out_cols[1] == 1 && out_cols[2] == 2);

  // Merge pair (1, 2) pins both and forces slot 1 to color of slot 0 (0) while keeping exempt.
  std::vector<int32_t> init_cols2 = {0, 1, 0};
  std::vector<int64_t> mk = {1};
  std::vector<int64_t> ma = {2};
  PHX_CHECK(phx_compute_color_incremental_markers(
                3, slot_ids.data(), init_cols2.data(), 3, p0.data(), p1.data(), 3, 0, 1, mk.data(),
                ma.data(), 0, nullptr, nullptr, out_cols.data(), &feasible) == PHX_COMPUTE_OK);
  PHX_CHECK(feasible == 1);
  PHX_CHECK(out_cols[0] == 0 && out_cols[1] == 0 && out_cols[2] == 1);

  // Periodic seams on 1D periodic length 5 with distance-2 stencil (diff_offsets {-2,-1,1,2}).
  std::vector<int64_t> gshape = {5};
  std::vector<uint8_t> paxes = {1};
  std::vector<uint8_t> smask = {0, 0, 0, 1, 1};
  std::vector<int32_t> doffs = {-2, -1, 1, 2};
  std::vector<int32_t> bcols = {0, 1, 2, 0, 1};
  std::vector<int32_t> scols(5, -1);
  PHX_CHECK(phx_compute_color_periodic_seams(1, gshape.data(), paxes.data(), smask.data(), 4,
                                             doffs.data(), bcols.data(),
                                             scols.data()) == PHX_COMPUTE_OK);
  // Every cell in cyclic ring of length 5 is within distance 2 of all others -> 5 distinct colors.
  std::vector<int32_t> sorted_scols = scols;
  std::sort(sorted_scols.begin(), sorted_scols.end());
  for (int32_t i = 0; i < 5; ++i) {
    PHX_CHECK(sorted_scols[static_cast<std::size_t>(i)] == i);
  }

  // Directed pair bipartite edge coloring with duplicates.
  std::vector<int64_t> ds = {1, 0, 0, 1, 0};
  std::vector<int64_t> dt = {0, 1, 0, 1, 0};
  std::vector<int64_t> os(5);
  std::vector<int64_t> ot(5);
  std::vector<int64_t> poff(6);
  int64_t nph = -1;
  int64_t uniq = -1;
  PHX_CHECK(phx_compute_color_directed_pairs(5, ds.data(), dt.data(), os.data(), ot.data(),
                                             poff.data(), &nph, &uniq) == PHX_COMPUTE_OK);
  PHX_CHECK(uniq == 4 && nph == 2);
  PHX_CHECK(poff[0] == 0 && poff[1] == 2 && poff[2] == 4);
  PHX_CHECK(os[0] == 0 && ot[0] == 0 && os[1] == 1 && ot[1] == 1);
  PHX_CHECK(os[2] == 0 && ot[2] == 1 && os[3] == 1 && ot[3] == 0);
}

void test_dae_matching_and_5000_tarjan() {
  // 1. Iterative Tarjan on 5000-node directed chain (would overflow Python recursion limit!).
  constexpr int64_t kChain = 5000;
  std::vector<int64_t> chain_off(kChain + 1);
  std::vector<int32_t> chain_nb(kChain - 1);
  for (int64_t i = 0; i < kChain - 1; ++i) {
    chain_off[static_cast<std::size_t>(i)] = i;
    chain_nb[static_cast<std::size_t>(i)] = static_cast<int32_t>(i + 1);
  }
  chain_off[kChain - 1] = kChain - 1;
  chain_off[kChain] = kChain - 1;

  std::vector<int32_t> scc_v(kChain, -1);
  std::vector<int64_t> scc_off(kChain + 1, -1);
  int64_t num_sccs = -1;
  PHX_CHECK(phx_compute_tarjan_scc(kChain, chain_off.data(), chain_nb.data(), scc_v.data(),
                                   scc_off.data(), &num_sccs) == PHX_COMPUTE_OK);
  PHX_CHECK(num_sccs == kChain);
  for (int64_t i = 0; i < kChain; ++i) {
    PHX_CHECK(scc_v[static_cast<std::size_t>(i)] == static_cast<int32_t>(i));
    PHX_CHECK(scc_off[static_cast<std::size_t>(i)] == i);
  }
  PHX_CHECK(scc_off[kChain] == kChain);

  // Close the chain into a single 5000-node cycle -> 1 SCC sorted 0..4999.
  chain_nb.push_back(0);
  chain_off[kChain] = kChain;
  PHX_CHECK(phx_compute_tarjan_scc(kChain, chain_off.data(), chain_nb.data(), scc_v.data(),
                                   scc_off.data(), &num_sccs) == PHX_COMPUTE_OK);
  PHX_CHECK(num_sccs == 1);
  PHX_CHECK(scc_off[0] == 0 && scc_off[1] == kChain);
  for (int64_t i = 0; i < kChain; ++i) {
    PHX_CHECK(scc_v[static_cast<std::size_t>(i)] == static_cast<int32_t>(i));
  }

  // 2. Pendulum index-3 DAE matching (requires sparse min-weight SSP matching!):
  // vars: 0="lambda" (max_order=0), 1="q" (max_order=2)
  // eq 0="constraint": (q, 0)
  // eq 1="dynamics": (lambda, 0), (q, 2)
  // Unique perfect matching: eq 0 -> q (cost 2), eq 1 -> lambda (cost 0).
  std::vector<int32_t> max_ord = {0, 2};
  std::vector<int64_t> eq_off = {0, 1, 3};
  std::vector<int32_t> eq_vars = {1, 0, 1};
  std::vector<int32_t> eq_ords = {0, 0, 2};
  std::vector<int32_t> eq_to_var(2, -1);
  std::vector<int32_t> var_to_eq(2, -1);
  std::vector<int32_t> dae_scc_v(2, -1);
  std::vector<int64_t> dae_scc_off(3, -1);
  PHX_CHECK(phx_compute_dae_matching_and_scc(2, 2, max_ord.data(), eq_off.data(), eq_vars.data(),
                                             eq_ords.data(), eq_to_var.data(), var_to_eq.data(),
                                             dae_scc_v.data(), dae_scc_off.data(),
                                             &num_sccs) == PHX_COMPUTE_OK);
  PHX_CHECK(eq_to_var[0] == 1 && eq_to_var[1] == 0);
  PHX_CHECK(var_to_eq[0] == 1 && var_to_eq[1] == 0);
  // Dependency graph: lambda(0) -> q(1) (from eq 1), q(1) -> nothing (from eq 0) -> 2 SCCs: [0],
  // [1]
  PHX_CHECK(num_sccs == 2);
}

void test_dist_partition_proposals_int128() {
  // Craft a precision-critical tie where IEEE-754 double cannot distinguish
  // loads[1]/targets[1] vs loads[2]/targets[2], while exact 128-bit Fraction can!
  // Let loads[0] = 2 * 10^15, targets[0] = 10^15 (ratio = 2)
  // targets[1] = 10^15 + 1, loads[1] = 10^15 - 1 -> ratio = (10^15-1)/(10^15+1)
  // targets[2] = 10^15 + 2, loads[2] = 10^15     -> ratio = 10^15/(10^15+2)
  // Exact cross-mult: (10^15 - 1)(10^15 + 2) = 10^30 + 10^15 - 2
  //                   10^15 * (10^15 + 1)    = 10^30 + 10^15
  // So ratio[1] < ratio[2] (target 1 has strictly better balance_gain than target 2)!
  // Now reverse them (target 1 has ratio[2], target 2 has ratio[1]) so target 2 MUST win
  // over lower-index target 1!
  constexpr int64_t kBase = 1000000000000000LL;  // 10^15
  std::vector<int64_t> offsets = {0, 0};         // 1 isolated row (gain = 0 for all targets)
  std::vector<int64_t> entity_ids = {42};
  std::vector<int32_t> labels = {0};
  std::vector<int64_t> vertex_weights = {1};
  std::vector<int64_t> loads = {2 * kBase, kBase, kBase - 1};
  std::vector<int64_t> targets = {kBase, kBase + 2, kBase + 1};
  std::vector<int64_t> capacities = {3 * kBase, 3 * kBase, 3 * kBase};
  std::vector<int64_t> protected_ids = {-1, -1, -1};
  std::vector<int64_t> out_props(5, -1);
  std::vector<int64_t> out_toff(4, -1);

  PHX_CHECK(phx_compute_dist_partition_proposals(
                1, 3, offsets.data(), entity_ids.data(), labels.data(), nullptr, nullptr,
                vertex_weights.data(), loads.data(), targets.data(), capacities.data(),
                protected_ids.data(), out_props.data(), out_toff.data()) == PHX_COMPUTE_OK);
  // Target 2 must be chosen!
  PHX_CHECK(out_toff[0] == 0 && out_toff[1] == 0 && out_toff[2] == 0 && out_toff[3] == 1);
  PHX_CHECK(out_props[0] == 42 && out_props[1] == 0 && out_props[2] == 2 && out_props[3] == 1 &&
            out_props[4] == 0);

  // Unweighted cut count: row 0 (id 10, label 0) connects to neighbors 5 (lbl 1), 20 (lbl 1), 30
  // (lbl 0). Only eid < neighbor && lbl != edge_lbl counts -> edge to 20 -> cut = 1.
  std::vector<int64_t> c_off = {0, 3};
  std::vector<int64_t> c_nb = {5, 20, 30};
  std::vector<int64_t> c_eid = {10};
  std::vector<int32_t> c_lbl = {0};
  std::vector<int32_t> c_elbl = {1, 1, 0};
  int64_t cut = -1;
  PHX_CHECK(phx_compute_dist_unweighted_cut(1, c_off.data(), c_nb.data(), c_eid.data(),
                                            c_lbl.data(), c_elbl.data(), &cut) == PHX_COMPUTE_OK);
  PHX_CHECK(cut == 1);
}

void test_wolff_cluster_step() {
  // 3-spin chain: 0-1 (J=0.4), 1-2 (J=0.6), all spins 0, beta=1.0, key=key(7).
  std::vector<int64_t> offsets = {0, 1, 3, 4};
  std::vector<int32_t> neighbors = {1, 0, 2, 1};
  std::vector<double> couplings = {0.4, 0.4, 0.6, 0.6};
  std::vector<int32_t> state_in = {0, 0, 0};
  std::vector<int32_t> state_out(3, -1);

  PHX_CHECK(phx_compute_wolff_cluster_step(3, offsets.data(), neighbors.data(), couplings.data(),
                                           state_in.data(), 1.0, 0u, 7u, 123456789u, 1,
                                           state_out.data()) == PHX_COMPUTE_OK);
  // At least the seed spin must flip.
  PHX_CHECK(state_out[0] == 1 || state_out[1] == 1 || state_out[2] == 1);

  // Deterministic across repeated runs (both x64 and x32).
  std::vector<int32_t> state_out2(3, -1);
  PHX_CHECK(phx_compute_wolff_cluster_step(3, offsets.data(), neighbors.data(), couplings.data(),
                                           state_in.data(), 1.0, 0u, 7u, 123456789u, 1,
                                           state_out2.data()) == PHX_COMPUTE_OK);
  PHX_CHECK(state_out == state_out2);

  std::vector<int32_t> state_out32(3, -1);
  PHX_CHECK(phx_compute_wolff_cluster_step(3, offsets.data(), neighbors.data(), couplings.data(),
                                           state_in.data(), 1.0, 0u, 7u, 123456789u, 0,
                                           state_out32.data()) == PHX_COMPUTE_OK);
  PHX_CHECK(state_out32[0] == 1 || state_out32[1] == 1 || state_out32[2] == 1);
}

void test_shortest_path_field() {
  // Zero-cost cycle + negative source offset + parallel edges + unreachable vertex.
  // Vertices: 0..4 (vertex 4 unreachable).
  // Edges: (0,1,0.0), (1,2,0.0), (2,1,0.0), (0,2,0.0), (2,3,1.0), (2,3,0.5), (0,4,99.0 invalid)
  constexpr int64_t nv = 5;
  std::vector<int32_t> u = {0, 1, 2, 0, 2, 2, 0};
  std::vector<int32_t> v = {1, 2, 1, 2, 3, 3, 4};
  std::vector<double> costs = {0.0, 0.0, 0.0, 0.0, 1.0, 0.5, -10.0};
  std::vector<uint8_t> valid = {1, 1, 1, 1, 1, 1, 0};
  std::vector<int32_t> sources = {0};
  std::vector<double> offsets = {-2.0};

  std::vector<double> dist(nv, 0.0);
  std::vector<int32_t> pred(nv, -99);
  std::vector<int32_t> hops(nv, -99);
  std::vector<int32_t> order(nv, -99);
  std::vector<int32_t> root(nv, -99);
  int32_t sweeps = 0;
  int64_t work = 0;

  PHX_CHECK(phx_compute_shortest_path_field(nv, 7, 1, costs.data(), sources.data(), offsets.data(),
                                            u.data(), v.data(), valid.data(), dist.data(),
                                            pred.data(), hops.data(), order.data(), root.data(),
                                            &sweeps, &work) == PHX_COMPUTE_OK);
  PHX_CHECK_NEAR(dist[0], -2.0, 1e-12);
  PHX_CHECK_NEAR(dist[1], -2.0, 1e-12);
  PHX_CHECK_NEAR(dist[2], -2.0, 1e-12);
  PHX_CHECK_NEAR(dist[3], -1.5, 1e-12);
  PHX_CHECK(std::isinf(dist[4]) && dist[4] > 0.0);
  PHX_CHECK(hops[0] == 0 && hops[1] == 1 && hops[2] == 1 && hops[3] == 2 && hops[4] == -1);
  PHX_CHECK(pred[0] == -1 && pred[1] == 0 && pred[2] == 3 && pred[3] == 5 && pred[4] == -1);
  PHX_CHECK(root[0] == 0 && root[1] == -1 && root[4] == -1);
  PHX_CHECK(order[0] == 0 && order[1] == 1 && order[2] == 2 && order[3] == 3 && order[4] == 4);
  PHX_CHECK(sweeps == 1 && work == 6);
}

void test_spatial_query_kdtree_and_periodic() {
  // 1. Periodic banker's rounding tie: source at 0.25 and 0.75, target at 0.0, box = 1.0.
  // Both distances are 0.25 -> stable tie-breaking orders source 0 before source 1.
  std::vector<double> s_tie = {0.25, 0.75};
  std::vector<double> t_tie = {0.0};
  double box1 = 1.0;
  int64_t n_pairs = 0;
  phx_spatial_query_result* res = nullptr;
  PHX_CHECK(phx_compute_spatial_query_pairs_create(2, 1, 1, s_tie.data(), t_tie.data(), &box1, 0,
                                                   0.0, 2, 0, 1, &n_pairs, &res) == PHX_COMPUTE_OK);
  PHX_CHECK(n_pairs == 2 && res != nullptr);
  std::vector<int32_t> out_s(2);
  std::vector<int32_t> out_t(2);
  PHX_CHECK(phx_compute_spatial_query_pairs_copy(res, out_s.data(), out_t.data()) ==
            PHX_COMPUTE_OK);
  phx_compute_spatial_query_pairs_destroy(res);
  PHX_CHECK(out_s[0] == 0 && out_s[1] == 1 && out_t[0] == 0 && out_t[1] == 0);

  // 2. Large N=180 3D periodic KD-tree vs brute-force reference for both radius and kNN.
  constexpr int64_t ns = 180;
  constexpr int64_t nt = 40;
  constexpr int32_t dim = 3;
  std::mt19937 rng(777);  // NOLINT(bugprone-random-generator-seed)
  std::uniform_real_distribution<double> udist(-1.0, 3.0);
  std::vector<double> src(static_cast<std::size_t>(ns * dim));
  std::vector<double> dst(static_cast<std::size_t>(nt * dim));
  for (double& x : src)
    x = udist(rng);
  for (double& x : dst)
    x = udist(rng);
  std::array<double, 3> box3 = {2.0, 2.5, 1.5};
  const double radius = 0.65;
  constexpr int64_t k = 5;

  PHX_CHECK(phx_compute_spatial_query_pairs_create(ns, nt, dim, src.data(), dst.data(), box3.data(),
                                                   1, radius, k, 0, 1, &n_pairs,
                                                   &res) == PHX_COMPUTE_OK);
  std::vector<int32_t> kd_s(static_cast<std::size_t>(n_pairs));
  std::vector<int32_t> kd_t(static_cast<std::size_t>(n_pairs));
  PHX_CHECK(phx_compute_spatial_query_pairs_copy(res, kd_s.data(), kd_t.data()) == PHX_COMPUTE_OK);
  phx_compute_spatial_query_pairs_destroy(res);

  // Independent brute-force reference.
  std::vector<int32_t> ref_s;
  std::vector<int32_t> ref_t;
  for (int64_t t = 0; t < nt; ++t) {
    std::vector<std::pair<double, int32_t>> all_d;
    all_d.reserve(ns);
    for (int64_t s = 0; s < ns; ++s) {
      double sq = 0.0;
      for (int32_t d = 0; d < dim; ++d) {
        const double raw =
            dst[static_cast<std::size_t>(t * dim + d)] - src[static_cast<std::size_t>(s * dim + d)];
        const double diff = raw - box3[static_cast<std::size_t>(d)] *
                                      std::nearbyint(raw / box3[static_cast<std::size_t>(d)]);
        sq += diff * diff;
      }
      const double dist = std::sqrt(sq);
      if (dist <= radius) {
        ref_s.push_back(static_cast<int32_t>(s));
        ref_t.push_back(static_cast<int32_t>(t));
      }
      all_d.emplace_back(dist, static_cast<int32_t>(s));
    }
    std::sort(all_d.begin(), all_d.end());
    for (int64_t j = 0; j < k; ++j) {
      ref_s.push_back(all_d[static_cast<std::size_t>(j)].second);
      ref_t.push_back(static_cast<int32_t>(t));
    }
  }
  PHX_CHECK(kd_s == ref_s);
  PHX_CHECK(kd_t == ref_t);
}

void test_dependency_map_store() {
  phx_dep_store* store = nullptr;
  PHX_CHECK(phx_compute_dep_store_create(&store) == PHX_COMPUTE_OK && store != nullptr);

  int32_t id_x = -1;
  PHX_CHECK(phx_compute_dep_identity(store, 6, &id_x) == PHX_COMPUTE_OK);

  // Transpose (2, 3) -> (3, 2).
  std::array<int64_t, 2> sh23 = {2, 3};
  std::array<int32_t, 2> perm10 = {1, 0};
  int32_t id_t = -1;
  PHX_CHECK(phx_compute_dep_transpose(store, id_x, 2, sh23.data(), perm10.data(), &id_t) ==
            PHX_COMPUTE_OK);

  // Check CSR: [{0}, {3}, {1}, {4}, {2}, {5}].
  int64_t sz = 0;
  int64_t nnz = 0;
  PHX_CHECK(phx_compute_dep_to_csr_sizes(store, id_t, &sz, &nnz) == PHX_COMPUTE_OK);
  PHX_CHECK(sz == 6 && nnz == 6);
  std::vector<int64_t> off(7);
  std::vector<int32_t> idx(6);
  PHX_CHECK(phx_compute_dep_to_csr_data(store, id_t, off.data(), idx.data()) == PHX_COMPUTE_OK);
  const std::vector<int32_t> exp_t = {0, 3, 1, 4, 2, 5};
  PHX_CHECK(idx == exp_t);

  // Reduce axis 1 of (2, 3) -> [{0, 1, 2}, {3, 4, 5}].
  int32_t ax1 = 1;
  int32_t id_red = -1;
  PHX_CHECK(phx_compute_dep_reduce(store, id_x, 2, sh23.data(), 1, &ax1, &id_red) ==
            PHX_COMPUTE_OK);

  // Broadcast (2,) -> (2, 3) along dim 0.
  int64_t sh2 = 2;
  int32_t bdim0 = 0;
  int32_t id_bc = -1;
  PHX_CHECK(phx_compute_dep_broadcast(store, id_red, 1, &sh2, 2, sh23.data(), &bdim0, &id_bc) ==
            PHX_COMPUTE_OK);

  // Slice (2, 3) [0:2:1, 1:3:1] -> [{1}, {2}, {4}, {5}].
  std::array<int64_t, 2> sl_start = {0, 1};
  std::array<int64_t, 2> sl_lim = {2, 3};
  std::array<int64_t, 2> sl_str = {1, 1};
  int32_t id_sl = -1;
  PHX_CHECK(phx_compute_dep_slice(store, id_x, 2, sh23.data(), sl_start.data(), sl_lim.data(),
                                  sl_str.data(), &id_sl) == PHX_COMPUTE_OK);

  // Binary elementwise broadcast: (2, 2) + (2, 1).
  std::array<int64_t, 2> sh22 = {2, 2};
  std::array<int64_t, 2> sh21 = {2, 1};
  int32_t id_e2 = -1;
  PHX_CHECK(phx_compute_dep_elementwise_binary(store, id_sl, id_red, 2, sh22.data(), 2, sh21.data(),
                                               2, sh22.data(), 0, 0, &id_e2) == PHX_COMPUTE_OK);

  // Dot general: A(2, 3) @ B(3, 2) with B zero-masked at (2, 0).
  int32_t id_b = -1;
  PHX_CHECK(phx_compute_dep_empty(store, 6, &id_b) == PHX_COMPUTE_OK);
  std::array<int64_t, 2> sh32 = {3, 2};
  int32_t lc = 1;
  int32_t rc = 0;
  std::array<uint8_t, 6> b_zero = {0, 0, 0, 0, 1, 0};  // B[2, 0] == 0
  int32_t id_dot = -1;
  PHX_CHECK(phx_compute_dep_dot_general(store, id_x, id_b, 2, sh23.data(), 2, sh32.data(), 1, &lc,
                                        &rc, 0, nullptr, nullptr, nullptr, b_zero.data(),
                                        &id_dot) == PHX_COMPUTE_OK);
  PHX_CHECK(phx_compute_dep_to_csr_sizes(store, id_dot, &sz, &nnz) == PHX_COMPUTE_OK);
  // Out[0,0]={0,1}, Out[0,1]={0,1,2}, Out[1,0]={3,4}, Out[1,1]={3,4,5} -> nnz=10.
  PHX_CHECK(sz == 4 && nnz == 10);

  // Scatter replace with duplicate writers at index 1 and dropped -1.
  int32_t id_op = -1;
  int32_t id_up = -1;
  PHX_CHECK(phx_compute_dep_identity(store, 3, &id_op) == PHX_COMPUTE_OK);
  PHX_CHECK(phx_compute_dep_identity(store, 3, &id_up) == PHX_COMPUTE_OK);
  std::array<int64_t, 3> smap = {1, 1, -1};
  int32_t id_sc = -1;
  PHX_CHECK(phx_compute_dep_scatter(store, id_op, id_up, 3, smap.data(), 0, &id_sc) ==
            PHX_COMPUTE_OK);
  PHX_CHECK(phx_compute_dep_to_csr_sizes(store, id_sc, &sz, &nnz) == PHX_COMPUTE_OK);
  // Out[0]={0}, Out[1]={0, 1}, Out[2]={2} -> nnz = 4.
  PHX_CHECK(sz == 3 && nnz == 4);

  // Conv 1D: input (1, 1, 4) kernel size 2 stride 1 valid -> out (1, 1, 3): {0,1}, {1,2}, {2,3}.
  int32_t id_c_in = -1;
  PHX_CHECK(phx_compute_dep_identity(store, 4, &id_c_in) == PHX_COMPUTE_OK);
  std::array<int64_t, 3> c_in_sh = {1, 1, 4};
  std::array<int64_t, 3> c_out_sh = {1, 1, 3};
  int32_t sp_dim = 2;
  int64_t k_sz = 2;
  int64_t w_str = 1;
  int64_t dil = 1;
  int64_t pad = 0;
  int32_t id_conv = -1;
  PHX_CHECK(phx_compute_dep_conv(store, id_c_in, 3, c_in_sh.data(), c_out_sh.data(), 0, 1, &sp_dim,
                                 0, 1, &sp_dim, &k_sz, &w_str, &dil, &dil, &pad, 1, 1,
                                 &id_conv) == PHX_COMPUTE_OK);
  int64_t total_rows = 0;
  int64_t coo_nnz = 0;
  PHX_CHECK(phx_compute_dep_to_coo_size(store, 1, &id_conv, &total_rows, &coo_nnz) ==
            PHX_COMPUTE_OK);
  PHX_CHECK(total_rows == 3 && coo_nnz == 6);
  std::vector<int32_t> coo_r(6);
  std::vector<int32_t> coo_c(6);
  PHX_CHECK(phx_compute_dep_to_coo_data(store, 1, &id_conv, coo_r.data(), coo_c.data()) ==
            PHX_COMPUTE_OK);
  const std::vector<int32_t> exp_cr = {0, 0, 1, 1, 2, 2};
  const std::vector<int32_t> exp_cc = {0, 1, 1, 2, 2, 3};
  PHX_CHECK(coo_r == exp_cr && coo_c == exp_cc);

  phx_compute_dep_store_destroy(store);
}

void test_csr_audit_regressions() {
  // CRITICAL-2 & HIGH-9: structural_dep_map shape, broadcast, axis, and conv validation.
  {
    phx_dep_store* store = nullptr;
    PHX_CHECK(phx_compute_dep_store_create(&store) == PHX_COMPUTE_OK && store != nullptr);

    int32_t id6 = -1;
    int32_t id1 = -1;
    int32_t id3 = -1;
    int32_t id5 = -1;
    PHX_CHECK(phx_compute_dep_identity(store, 6, &id6) == PHX_COMPUTE_OK);
    PHX_CHECK(phx_compute_dep_identity(store, 1, &id1) == PHX_COMPUTE_OK);
    PHX_CHECK(phx_compute_dep_identity(store, 3, &id3) == PHX_COMPUTE_OK);
    PHX_CHECK(phx_compute_dep_identity(store, 5, &id5) == PHX_COMPUTE_OK);

    // Mismatched out_shape rejected in elementwise_binary (including same total size, wrong shape).
    const std::array<int64_t, 2> sh23 = {2, 3};
    const std::array<int64_t, 1> sh1 = {1};
    const std::array<int64_t, 2> sh44 = {4, 4};
    const std::array<int64_t, 1> sh6 = {6};
    int32_t out_id = -1;
    PHX_CHECK(phx_compute_dep_elementwise_binary(store, id6, id1, 2, sh23.data(), 1, sh1.data(), 2,
                                                 sh44.data(), 0, 0,
                                                 &out_id) == PHX_COMPUTE_INVALID_INPUT);
    PHX_CHECK(phx_compute_dep_elementwise_binary(store, id6, id1, 2, sh23.data(), 1, sh1.data(), 1,
                                                 sh6.data(), 0, 0,
                                                 &out_id) == PHX_COMPUTE_INVALID_INPUT);

    // Valid general broadcast (2, 1) + (1, 3) -> (2, 3) succeeds and produces exact union.
    int32_t id2 = -1;
    PHX_CHECK(phx_compute_dep_identity(store, 2, &id2) == PHX_COMPUTE_OK);
    const std::array<int64_t, 2> sh21 = {2, 1};
    const std::array<int64_t, 2> sh13 = {1, 3};
    PHX_CHECK(phx_compute_dep_elementwise_binary(store, id2, id3, 2, sh21.data(), 2, sh13.data(), 2,
                                                 sh23.data(), 0, 0, &out_id) == PHX_COMPUTE_OK);
    int64_t sz = 0;
    int64_t nnz = 0;
    PHX_CHECK(phx_compute_dep_to_csr_sizes(store, out_id, &sz, &nnz) == PHX_COMPUTE_OK);
    // (0,0)->{0}, (0,1)->{0,1}, (0,2)->{0,2}, (1,0)->{0,1}, (1,1)->{1}, (1,2)->{1,2} => nnz=10.
    PHX_CHECK(sz == 6 && nnz == 10);

    // elementwise_nary rejects incompatible size (3 vs 5).
    const std::array<int32_t, 2> nary_bad = {id3, id5};
    PHX_CHECK(phx_compute_dep_elementwise_nary(store, 2, nary_bad.data(), 5, &out_id) ==
              PHX_COMPUTE_INVALID_INPUT);

    // broadcast rejects duplicate broadcast_dims.
    const std::array<int64_t, 2> sh22 = {2, 2};
    const std::array<int32_t, 2> dup_bdims = {0, 0};
    int32_t id4 = -1;
    PHX_CHECK(phx_compute_dep_identity(store, 4, &id4) == PHX_COMPUTE_OK);
    PHX_CHECK(phx_compute_dep_broadcast(store, id4, 2, sh22.data(), 2, sh22.data(),
                                        dup_bdims.data(), &out_id) == PHX_COMPUTE_INVALID_INPUT);

    // dot_general rejects duplicate contracting axis and batch/contract axis overlap.
    const std::array<int32_t, 2> dup_lc = {1, 1};
    const std::array<int32_t, 2> dup_rc = {0, 1};
    PHX_CHECK(phx_compute_dep_dot_general(store, id4, id4, 2, sh22.data(), 2, sh22.data(), 2,
                                          dup_lc.data(), dup_rc.data(), 0, nullptr, nullptr,
                                          nullptr, nullptr, &out_id) == PHX_COMPUTE_INVALID_INPUT);
    const int32_t ov = 0;
    PHX_CHECK(phx_compute_dep_dot_general(store, id4, id4, 2, sh22.data(), 2, sh22.data(), 1, &ov,
                                          &ov, 1, &ov, &ov, nullptr, nullptr,
                                          &out_id) == PHX_COMPUTE_INVALID_INPUT);

    // conv rejects duplicate axes, non-divisible groups, batch mismatch, and zero stride.
    const std::array<int64_t, 3> c_in = {2, 4, 4};
    const std::array<int64_t, 3> c_out = {2, 4, 3};
    int32_t sp = 2;
    int32_t dup_sp = 0;
    int64_t k_sz = 2;
    int64_t w_str = 1;
    int64_t zero_str = 0;
    int64_t dil = 1;
    int64_t pad = 0;
    int32_t id32 = -1;
    PHX_CHECK(phx_compute_dep_identity(store, 32, &id32) == PHX_COMPUTE_OK);
    PHX_CHECK(phx_compute_dep_conv(store, id32, 3, c_in.data(), c_out.data(), 0, 1, &dup_sp, 0, 1,
                                   &sp, &k_sz, &w_str, &dil, &dil, &pad, 1, 1,
                                   &out_id) == PHX_COMPUTE_INVALID_INPUT);
    PHX_CHECK(phx_compute_dep_conv(store, id32, 3, c_in.data(), c_out.data(), 0, 1, &sp, 0, 1, &sp,
                                   &k_sz, &w_str, &dil, &dil, &pad, 3, 1,
                                   &out_id) == PHX_COMPUTE_INVALID_INPUT);
    const std::array<int64_t, 3> bad_batch_out = {3, 4, 3};
    PHX_CHECK(phx_compute_dep_conv(store, id32, 3, c_in.data(), bad_batch_out.data(), 0, 1, &sp, 0,
                                   1, &sp, &k_sz, &w_str, &dil, &dil, &pad, 1, 1,
                                   &out_id) == PHX_COMPUTE_INVALID_INPUT);
    PHX_CHECK(phx_compute_dep_conv(store, id32, 3, c_in.data(), c_out.data(), 0, 1, &sp, 0, 1, &sp,
                                   &k_sz, &zero_str, &dil, &dil, &pad, 1, 1,
                                   &out_id) == PHX_COMPUTE_RANGE_ERROR);

    phx_compute_dep_store_destroy(store);
  }

  // HIGH-1: shortest_path_field large positive and negative base offsets avoid cancellation.
  {
    const double costs[3] = {1.0, 1.0, 2.5};
    const int32_t src_v[1] = {0};
    const int32_t es[3] = {0, 1, 0};
    const int32_t et[3] = {1, 2, 2};
    const uint8_t ev[3] = {1, 1, 1};
    for (const double base : {1e16, -1e16}) {
      const double offsets[1] = {base};
      double dist[3] = {};
      int32_t pred[3] = {};
      int32_t hops[3] = {};
      int32_t order[3] = {};
      int32_t root[3] = {};
      int32_t sweeps = 0;
      int64_t work = 0;
      PHX_CHECK(phx_compute_shortest_path_field(3, 3, 1, costs, src_v, offsets, es, et, ev, dist,
                                                pred, hops, order, root, &sweeps,
                                                &work) == PHX_COMPUTE_OK);
      PHX_CHECK(hops[0] == 0 && hops[1] == 1 && hops[2] == 2);
      PHX_CHECK(pred[0] == -1 && pred[1] == 0 && pred[2] == 1);
      PHX_CHECK(root[0] == 0 && root[1] == -1 && root[2] == -1);
      PHX_CHECK(order[0] == 0 && order[1] == 1 && order[2] == 2);
    }
  }

  // HIGH-2: periodic KD-tree at large 1e13 and 1e16 coordinates matches brute-force bit-for-bit.
  {
    constexpr int64_t ns = 80;
    constexpr int64_t nt = 10;
    constexpr int32_t dim = 2;
    const std::array<double, 2> box = {0.7, 0.9};
    const double radius = 0.25;
    constexpr int64_t k = 3;

    for (const double shift : {1e13, 1e16}) {
      std::mt19937_64 rng(shift < 1e15 ? 777ULL : 888ULL);
      std::uniform_real_distribution<double> u0(0.0, box[0]);
      std::uniform_real_distribution<double> u1(0.0, box[1]);
      std::vector<double> src(static_cast<std::size_t>(ns * dim));
      std::vector<double> dst(static_cast<std::size_t>(nt * dim));
      for (int64_t i = 0; i < ns; ++i) {
        src[static_cast<std::size_t>(i * dim)] = shift + u0(rng);
        src[static_cast<std::size_t>(i * dim + 1)] = -shift + u1(rng);
      }
      for (int64_t i = 0; i < nt; ++i) {
        dst[static_cast<std::size_t>(i * dim)] = shift + u0(rng);
        dst[static_cast<std::size_t>(i * dim + 1)] = -shift + u1(rng);
      }
      int64_t n_pairs = 0;
      phx_spatial_query_result* res = nullptr;
      PHX_CHECK(phx_compute_spatial_query_pairs_create(ns, nt, dim, src.data(), dst.data(),
                                                       box.data(), 1, radius, k, 0, 1, &n_pairs,
                                                       &res) == PHX_COMPUTE_OK);
      std::vector<int32_t> kd_s(static_cast<std::size_t>(n_pairs));
      std::vector<int32_t> kd_t(static_cast<std::size_t>(n_pairs));
      PHX_CHECK(phx_compute_spatial_query_pairs_copy(res, kd_s.data(), kd_t.data()) ==
                PHX_COMPUTE_OK);
      phx_compute_spatial_query_pairs_destroy(res);

      std::vector<int32_t> ref_s;
      std::vector<int32_t> ref_t;
      for (int64_t t = 0; t < nt; ++t) {
        std::vector<std::pair<double, int32_t>> all_d;
        all_d.reserve(static_cast<std::size_t>(ns));
        for (int64_t s = 0; s < ns; ++s) {
          double sq = 0.0;
          for (int32_t d = 0; d < dim; ++d) {
            const double raw = dst[static_cast<std::size_t>(t * dim + d)] -
                               src[static_cast<std::size_t>(s * dim + d)];
            const double diff = raw - box[static_cast<std::size_t>(d)] *
                                          std::nearbyint(raw / box[static_cast<std::size_t>(d)]);
            sq += diff * diff;
          }
          const double dist = std::sqrt(sq);
          if (dist <= radius) {
            ref_s.push_back(static_cast<int32_t>(s));
            ref_t.push_back(static_cast<int32_t>(t));
          }
          all_d.emplace_back(dist, static_cast<int32_t>(s));
        }
        std::sort(all_d.begin(), all_d.end());
        for (int64_t j = 0; j < k; ++j) {
          ref_s.push_back(all_d[static_cast<std::size_t>(j)].second);
          ref_t.push_back(static_cast<int32_t>(t));
        }
      }
      PHX_CHECK(kd_s == ref_s);
      PHX_CHECK(kd_t == ref_t);
    }
  }

  // HIGH-8: dist_partition_proposals with edge_weights == nullptr equals unit weights.
  {
    const int64_t offsets[3] = {0, 2, 4};
    const int64_t entity_ids[2] = {10, 20};
    const int32_t labels[2] = {0, 0};
    const int32_t edge_labels[4] = {1, 1, 0, 1};
    const int64_t unit_w[4] = {1, 1, 1, 1};
    const int64_t v_weights[2] = {1, 1};
    const int64_t loads[2] = {4, 2};
    const int64_t targets[2] = {3, 3};
    const int64_t capacities[2] = {5, 5};
    const int64_t protected_ids[2] = {-1, -1};

    std::vector<int64_t> prop_null(10, 0);
    std::vector<int64_t> off_null(3, 0);
    PHX_CHECK(phx_compute_dist_partition_proposals(2, 2, offsets, entity_ids, labels, edge_labels,
                                                   nullptr, v_weights, loads, targets, capacities,
                                                   protected_ids, prop_null.data(),
                                                   off_null.data()) == PHX_COMPUTE_OK);

    std::vector<int64_t> prop_unit(10, 0);
    std::vector<int64_t> off_unit(3, 0);
    PHX_CHECK(phx_compute_dist_partition_proposals(
                  2, 2, offsets, entity_ids, labels, edge_labels, unit_w, v_weights, loads, targets,
                  capacities, protected_ids, prop_unit.data(), off_unit.data()) == PHX_COMPUTE_OK);
    PHX_CHECK(off_null == off_unit);
    const auto total = static_cast<std::size_t>(off_null[2] * 5);
    PHX_CHECK(total > 0);
    for (std::size_t i = 0; i < total; ++i) {
      PHX_CHECK(prop_null[i] == prop_unit[i]);
    }
  }

  // MEDIUM-9: duplicate (g, v) and (r, c) entries handled consistently in coloring & validators.
  {
    const std::array<int64_t, 6> groups = {0, 0, 0, 1, 1, 1};
    const std::array<int64_t, 6> verts = {0, 0, 1, 1, 2, 2};
    std::array<int32_t, 3> colors = {-1, -1, -1};
    int32_t num_colors = 0;
    PHX_CHECK(phx_compute_color_distance2_bipartite(3, 2, 6, groups.data(), verts.data(),
                                                    colors.data(), &num_colors) == PHX_COMPUTE_OK);
    int32_t valid = 0;
    PHX_CHECK(phx_compute_validate_ordinary_coloring(3, 2, 6, groups.data(), verts.data(),
                                                     colors.data(), num_colors,
                                                     &valid) == PHX_COMPUTE_OK);
    PHX_CHECK(valid == 1);

    // Symmetric 3x3 path 0-1-2 with duplicated edges (0,1) and (1,0).
    const std::array<int64_t, 9> s_rows = {0, 0, 0, 1, 1, 1, 1, 2, 2};
    const std::array<int64_t, 9> s_cols = {0, 1, 1, 0, 0, 1, 2, 1, 2};
    std::array<int32_t, 3> s_colors = {-1, -1, -1};
    std::array<int32_t, 9> gc = {};
    std::array<int32_t, 9> ge = {};
    int32_t s_nc = 0;
    PHX_CHECK(phx_compute_color_symmetric_star(3, 9, s_rows.data(), s_cols.data(), s_colors.data(),
                                               gc.data(), ge.data(), &s_nc) == PHX_COMPUTE_OK);
    int32_t err = -1;
    PHX_CHECK(phx_compute_validate_symmetric_coloring(3, 9, s_rows.data(), s_cols.data(),
                                                      s_colors.data(), gc.data(), ge.data(), s_nc,
                                                      0, &err) == PHX_COMPUTE_OK);
    PHX_CHECK(err == 0);
  }
}

}  // namespace

int main() {
  test_distance2_and_validator();
  test_symmetric_star_coloring();
  test_hypergraph_and_special_colorings();
  test_dae_matching_and_5000_tarjan();
  test_dist_partition_proposals_int128();
  test_wolff_cluster_step();
  test_shortest_path_field();
  test_spatial_query_kdtree_and_periodic();
  test_dependency_map_store();
  test_csr_audit_regressions();
  return phx::compute::test::finish("test_graph_tda_csr");
}
