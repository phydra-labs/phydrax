//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Layer 1 (phx_graph_tda) Part A unit tests: F_2 & F_p sparse column reduction
// (with/without clearing, resource caps, cycle transforms), Elder-rule H0 union-find,
// sparse Morse cancellation + int64 overflow refusal, F_p matmul/inv/RREF rank,
// Rips & Cech complexes, Bottleneck & Wasserstein diagram distances, ein greedy &
// optimal DP (including id2<id1 tie-break & timeout), hypergraph path & auto-slice,
// and PGM min-fill/min-degree & Kruskal junction-tree planning.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "check.hpp"
#include "phx_graph_tda.h"

namespace {

void test_tda_reduction_f2_fp_and_clearing() {
  // Filled triangle filtration:
  // Order: v0(0), v1(1), v2(2), e01(3), e02(4), e12(5), f012(6).
  // Boundary matrix columns (sorted row indices):
  // col 0..2: empty
  // col 3 (e01): {0, 1} with coeffs {-1, +1}
  // col 4 (e02): {0, 2} with coeffs {-1, +1}
  // col 5 (e12): {1, 2} with coeffs {-1, +1}
  // col 6 (f012): {3, 4, 5} with coeffs {+1, -1, +1}
  const int64_t col_offsets[8] = {0, 0, 0, 0, 2, 4, 6, 9};
  const int32_t row_indices[9] = {0, 1, 0, 2, 1, 2, 3, 4, 5};
  const int64_t vals[9] = {-1, 1, -1, 1, -1, 1, 1, -1, 1};
  const int32_t degrees[7] = {0, 0, 0, 1, 1, 1, 2};

  // 1. F_2 with transformations and exact stats (use_clearing = 0).
  {
    phx_tda_reduction_stats stats{};
    phx_tda_reduction_result* handle = nullptr;
    const int32_t st =
        phx_compute_tda_reduce_columns(7, 7, col_offsets, row_indices, vals, 2, 1, 0, nullptr,
                                       100000, 100000, 100000, 0, 0, 0, &stats, &handle);
    PHX_CHECK(st == PHX_COMPUTE_OK);
    PHX_CHECK(handle != nullptr);
    PHX_CHECK(stats.pivot_count == 3);
    PHX_CHECK(stats.zero_count == 4);
    PHX_CHECK(stats.exceeded_limit == 0);

    std::vector<int64_t> r_off(8);
    std::vector<int32_t> r_rows(static_cast<std::size_t>(stats.reduced_nnz));
    std::vector<int64_t> r_vals(static_cast<std::size_t>(stats.reduced_nnz));
    std::vector<int64_t> t_off(8);
    std::vector<int32_t> t_rows(static_cast<std::size_t>(stats.transform_nnz));
    std::vector<int64_t> t_vals(static_cast<std::size_t>(stats.transform_nnz));
    std::vector<int32_t> p_rows(static_cast<std::size_t>(stats.pivot_count));
    std::vector<int32_t> p_cols(static_cast<std::size_t>(stats.pivot_count));
    std::vector<int32_t> z_cols(static_cast<std::size_t>(stats.zero_count));
    PHX_CHECK(phx_compute_tda_reduction_copy(
                  handle, r_off.data(), r_rows.data(), r_vals.data(), t_off.data(), t_rows.data(),
                  t_vals.data(), p_rows.data(), p_cols.data(), z_cols.data()) == PHX_COMPUTE_OK);
    // Expected pivots: (1 -> 3), (2 -> 4), (5 -> 6).
    PHX_CHECK(p_rows == std::vector<int32_t>({1, 2, 5}));
    PHX_CHECK(p_cols == std::vector<int32_t>({3, 4, 6}));
    // Expected zero columns (creators): 0, 1, 2, 5.
    PHX_CHECK(z_cols == std::vector<int32_t>({0, 1, 2, 5}));
    // Cycle representative of column 5 (loop) must be {3, 4, 5}.
    const std::vector<int32_t> loop_rep(t_rows.begin() + t_off[5], t_rows.begin() + t_off[6]);
    PHX_CHECK(loop_rep == std::vector<int32_t>({3, 4, 5}));
    phx_compute_tda_reduction_free(handle);
  }

  // 2. F_2 with clearing (use_clearing = 1): identical pivots & zeros, fewer ops!
  {
    phx_tda_reduction_stats stats_noclear{};
    PHX_CHECK(phx_compute_tda_reduce_columns(7, 7, col_offsets, row_indices, vals, 2, 0, 0, nullptr,
                                             100000, 100000, 100000, 0, 0, 0, &stats_noclear,
                                             nullptr) == PHX_COMPUTE_OK);
    phx_tda_reduction_stats stats_clear{};
    phx_tda_reduction_result* handle = nullptr;
    PHX_CHECK(phx_compute_tda_reduce_columns(7, 7, col_offsets, row_indices, vals, 2, 0, 1, degrees,
                                             100000, 100000, 100000, 0, 0, 0, &stats_clear,
                                             &handle) == PHX_COMPUTE_OK);
    PHX_CHECK(stats_clear.pivot_count == 3);
    PHX_CHECK(stats_clear.zero_count == 4);
    PHX_CHECK(stats_clear.operations < stats_noclear.operations);
    std::vector<int32_t> p_rows(3);
    std::vector<int32_t> p_cols(3);
    std::vector<int32_t> z_cols(4);
    PHX_CHECK(phx_compute_tda_reduction_copy(handle, nullptr, nullptr, nullptr, nullptr, nullptr,
                                             nullptr, p_rows.data(), p_cols.data(),
                                             z_cols.data()) == PHX_COMPUTE_OK);
    PHX_CHECK(p_rows == std::vector<int32_t>({1, 2, 5}));
    PHX_CHECK(p_cols == std::vector<int32_t>({3, 4, 6}));
    PHX_CHECK(z_cols == std::vector<int32_t>({0, 1, 2, 5}));
    phx_compute_tda_reduction_free(handle);
  }

  // 3. Large prime F_p (p = 2147483647) with transformations: verify cycle boundary == 0 mod p.
  {
    constexpr int64_t kPrime = 2147483647LL;
    phx_tda_reduction_stats stats{};
    phx_tda_reduction_result* handle = nullptr;
    PHX_CHECK(phx_compute_tda_reduce_columns(7, 7, col_offsets, row_indices, vals, kPrime, 1, 0,
                                             nullptr, 100000, 100000, 100000, 0, 0, 0, &stats,
                                             &handle) == PHX_COMPUTE_OK);
    PHX_CHECK(stats.pivot_count == 3);
    PHX_CHECK(stats.zero_count == 4);
    std::vector<int64_t> t_off(8);
    std::vector<int32_t> t_rows(static_cast<std::size_t>(stats.transform_nnz));
    std::vector<int64_t> t_vals(static_cast<std::size_t>(stats.transform_nnz));
    PHX_CHECK(phx_compute_tda_reduction_copy(handle, nullptr, nullptr, nullptr, t_off.data(),
                                             t_rows.data(), t_vals.data(), nullptr, nullptr,
                                             nullptr) == PHX_COMPUTE_OK);
    // Verify boundary of cycle transform[5] is 0 mod kPrime.
    std::array<int64_t, 7> bnd = {0, 0, 0, 0, 0, 0, 0};
    for (int64_t k = t_off[5]; k < t_off[6]; ++k) {
      const int32_t c = t_rows[static_cast<std::size_t>(k)];
      const int64_t coeff = t_vals[static_cast<std::size_t>(k)];
      for (int64_t p = col_offsets[c]; p < col_offsets[c + 1]; ++p) {
        const int32_t r = row_indices[p];
        const int64_t v = ((vals[p] % kPrime) + kPrime) % kPrime;
        bnd[static_cast<std::size_t>(r)] =
            (bnd[static_cast<std::size_t>(r)] + (coeff * v) % kPrime) % kPrime;
      }
    }
    for (const int64_t x : bnd)
      PHX_CHECK(x == 0);
    phx_compute_tda_reduction_free(handle);
  }

  // 4. Resource policy caps: max_operations, max_reduction_entries, max_representative_entries.
  {
    phx_tda_reduction_stats stats{};
    PHX_CHECK(phx_compute_tda_reduce_columns(7, 7, col_offsets, row_indices, vals, 2, 0, 0, nullptr,
                                             2, 100000, 100000, 0, 0, 0, &stats,
                                             nullptr) == PHX_COMPUTE_CAPACITY_EXCEEDED);
    PHX_CHECK(stats.exceeded_limit == 1);

    PHX_CHECK(phx_compute_tda_reduce_columns(7, 7, col_offsets, row_indices, vals, 2, 0, 0, nullptr,
                                             100000, 3, 100000, 0, 0, 0, &stats,
                                             nullptr) == PHX_COMPUTE_CAPACITY_EXCEEDED);
    PHX_CHECK(stats.exceeded_limit == 2);

    PHX_CHECK(phx_compute_tda_reduce_columns(7, 7, col_offsets, row_indices, vals, 2, 1, 0, nullptr,
                                             100000, 100000, 4, 0, 0, 0, &stats,
                                             nullptr) == PHX_COMPUTE_CAPACITY_EXCEEDED);
    PHX_CHECK(stats.exceeded_limit == 3);
  }
}

void test_tda_h0_union_find() {
  // 3 vertices with tied birth on v0 (entity 20) & v1 (entity 10) at 0.0, v2 at 0.5;
  // edges e01 at 1.0, e12 at 2.0. Elder rule: entity 10 survives over entity 20.
  const int32_t amb_to_comp[3] = {0, 1, 2};
  const double v_vals[3] = {0.0, 0.0, 0.5};
  const double v_canon[3] = {0.0, 0.0, 0.5};
  const int64_t v_ent[3] = {20, 10, 30};
  const double e_vals[2] = {1.0, 2.0};
  const int64_t e_ent[2] = {100, 101};
  const int32_t inc_v[4] = {0, 1, 1, 2};
  const int32_t inc_e[4] = {0, 0, 1, 1};
  const int32_t ord_deg[5] = {0, 0, 0, 1, 1};
  const int32_t ord_amb[5] = {1, 0, 2, 0, 1};

  double births[3] = {};
  double deaths[3] = {};
  int64_t b_ent[3] = {};
  int64_t d_ent[3] = {};
  uint8_t fin[3] = {};
  int64_t count = 0;

  PHX_CHECK(phx_compute_tda_h0_union_find(3, 3, 2, amb_to_comp, v_vals, v_canon, v_ent, e_vals,
                                          e_ent, 4, inc_v, inc_e, 5, ord_deg, ord_amb, births,
                                          deaths, b_ent, d_ent, fin, &count) == PHX_COMPUTE_OK);
  PHX_CHECK(count == 3);
  // Sorted by (birth, !finite, birth_entity):
  // [0]: birth=0.0, finite=1, b_ent=20, death=1.0, d_ent=100
  // [1]: birth=0.0, finite=0, b_ent=10, death=0.0, d_ent=0
  // [2]: birth=0.5, finite=1, b_ent=30, death=2.0, d_ent=101
  PHX_CHECK_NEAR(births[0], 0.0, 1e-15);
  PHX_CHECK_NEAR(deaths[0], 1.0, 1e-15);
  PHX_CHECK(fin[0] == 1 && b_ent[0] == 20 && d_ent[0] == 100);
  PHX_CHECK_NEAR(births[1], 0.0, 1e-15);
  PHX_CHECK(fin[1] == 0 && b_ent[1] == 10 && d_ent[1] == 0);
  PHX_CHECK_NEAR(births[2], 0.5, 1e-15);
  PHX_CHECK_NEAR(deaths[2], 2.0, 1e-15);
  PHX_CHECK(fin[2] == 1 && b_ent[2] == 30 && d_ent[2] == 101);
}

void test_tda_morse_and_fp_linalg() {
  // 2x2 matrix [[1, 3], [2, 5]]: cancel (0, 0) with pivot 1 -> [[5 - 2*1*3]] = [[-1]].
  {
    const int32_t rows[4] = {0, 0, 1, 1};
    const int32_t cols[4] = {0, 1, 0, 1};
    const int64_t vals[4] = {1, 3, 2, 5};
    int64_t pivot = 0;
    int64_t out_nnz = 0;
    phx_tda_morse_result* res = nullptr;
    PHX_CHECK(phx_compute_tda_morse_cancel_unit(2, 2, 4, rows, cols, vals, 0, 0, 100, &pivot,
                                                &out_nnz, &res) == PHX_COMPUTE_OK);
    PHX_CHECK(pivot == 1 && out_nnz == 1 && res != nullptr);
    int32_t r = -1;
    int32_t c = -1;
    int64_t v = 0;
    PHX_CHECK(phx_compute_tda_morse_copy(res, &r, &c, &v) == PHX_COMPUTE_OK);
    PHX_CHECK(r == 0 && c == 0 && v == -1);
    phx_compute_tda_morse_free(res);
  }

  // Non-unit pivot refusal.
  {
    const int32_t rows[1] = {0};
    const int32_t cols[1] = {0};
    const int64_t vals[1] = {2};
    int64_t pivot = 0;
    int64_t out_nnz = 0;
    phx_tda_morse_result* res = nullptr;
    PHX_CHECK(phx_compute_tda_morse_cancel_unit(1, 1, 1, rows, cols, vals, 0, 0, 100, &pivot,
                                                &out_nnz, &res) == PHX_COMPUTE_INVALID_INPUT);
    PHX_CHECK(res == nullptr);
  }

  // Overflow detection -> PHX_COMPUTE_RANGE_ERROR so Python escalates to big-int.
  {
    const int32_t rows[3] = {0, 0, 1};
    const int32_t cols[3] = {0, 1, 0};
    const int64_t big = 4000000000LL;  // 4e9 * 4e9 = 1.6e19 > INT64_MAX
    const int64_t vals[3] = {1, big, big};
    int64_t pivot = 0;
    int64_t out_nnz = 0;
    phx_tda_morse_result* res = nullptr;
    PHX_CHECK(phx_compute_tda_morse_cancel_unit(2, 2, 3, rows, cols, vals, 0, 0, 100, &pivot,
                                                &out_nnz, &res) == PHX_COMPUTE_RANGE_ERROR);
    PHX_CHECK(res == nullptr);
  }

  // F_p matmul, inverse, and RREF rank over large prime p = 2147483629.
  {
    constexpr int64_t kPrime = 2147483629LL;
    const int64_t a[4] = {kPrime - 1, 2, 3, kPrime - 5};
    int64_t a_inv[4] = {};
    PHX_CHECK(phx_compute_tda_fp_matmul_inv(1, 2, 2, 2, a, nullptr, kPrime, a_inv) ==
              PHX_COMPUTE_OK);
    int64_t prod[4] = {};
    PHX_CHECK(phx_compute_tda_fp_matmul_inv(0, 2, 2, 2, a, a_inv, kPrime, prod) == PHX_COMPUTE_OK);
    PHX_CHECK(prod[0] == 1 && prod[1] == 0 && prod[2] == 0 && prod[3] == 1);

    // Singular matrix -> DEGENERATE_INPUT.
    const int64_t sing[4] = {2, 4, 3, 6};
    PHX_CHECK(phx_compute_tda_fp_matmul_inv(1, 2, 2, 2, sing, nullptr, 7, a_inv) ==
              PHX_COMPUTE_DEGENERATE_INPUT);

    int64_t rank = -1;
    int64_t rref[4] = {};
    int32_t pivs[2] = {-1, -1};
    PHX_CHECK(phx_compute_tda_fp_rank(2, 2, sing, 7, &rank, rref, pivs) == PHX_COMPUTE_OK);
    PHX_CHECK(rank == 1 && pivs[0] == 0 && rref[0] == 1 && rref[1] == 2 && rref[2] == 0 &&
              rref[3] == 0);
  }
}

void test_tda_complexes_and_distances() {
  // 1. Rips & Cech on obtuse triangle (0,0), (2,0), (0.5, 0.2).
  // Longest edge is 2.0 (diameter 2.0, half-diameter 1.0).
  // At radius 1.1: Rips(1.1) has edges (0,2) [0.5385] and (1,2) [1.513 > 1.1], only 1 edge!
  // At radius 1.6: Rips(1.6) has edges (0,2) and (1,2), no (0,1).
  // For Cech(1.05): smallest enclosing ball of triangle has radius 1.0 (diametral ball of (0,1)!),
  // since (0.5, 0.2) is inside circle of center (1,0) radius 1: dist = sqrt(0.25 + 0.04) = 0.5385!
  // So Cech(1.05) CONTAINS the 2-simplex (0,1,2) while Rips(1.05) does NOT contain edge (0,1)!
  {
    const double pts[6] = {0.0, 0.0, 2.0, 0.0, 0.5, 0.2};
    phx_tda_complex_summary r_sum{};
    phx_tda_complex_result* r_res = nullptr;
    PHX_CHECK(phx_compute_tda_rips_simplices(3, 2, pts, 1.05, 2, 100, 1e-10, &r_sum, &r_res) ==
              PHX_COMPUTE_OK);
    PHX_CHECK(r_sum.max_found_dim == 1 && r_sum.total_simplices == 4);  // 3 verts + edge (0,2)
    phx_compute_tda_complex_free(r_res);

    phx_tda_complex_summary c_sum{};
    phx_tda_complex_result* c_res = nullptr;
    PHX_CHECK(phx_compute_tda_cech_simplices(3, 2, pts, 1.05, 2, 100, 1e-10, &c_sum, &c_res) ==
              PHX_COMPUTE_OK);
    PHX_CHECK(c_sum.max_found_dim == 2 && c_sum.total_simplices == 7);  // full triangle!
    phx_compute_tda_complex_free(c_res);

    // Ambiguity check: exact edge length 2.0 at radius 2.0 -> UNRESOLVED.
    PHX_CHECK(phx_compute_tda_rips_simplices(3, 2, pts, 2.0, 2, 100, 1e-10, &r_sum, &r_res) ==
              PHX_COMPUTE_UNRESOLVED);
    // Capacity refusal.
    PHX_CHECK(phx_compute_tda_rips_simplices(3, 2, pts, 2.5, 2, 4, 1e-10, &r_sum, &r_res) ==
              PHX_COMPUTE_CAPACITY_EXCEEDED);
  }

  // 2. Bottleneck & Wasserstein distances (empty, identity, essential bars, mismatch).
  {
    double dist = -1.0;
    uint8_t valid = 0;
    PHX_CHECK(phx_compute_tda_bottleneck_distance(0, nullptr, nullptr, nullptr, nullptr, 0, nullptr,
                                                  nullptr, nullptr, nullptr, &dist, nullptr,
                                                  &valid) == PHX_COMPUTE_OK);
    PHX_CHECK(valid == 1 && dist == 0.0);
    PHX_CHECK(phx_compute_tda_wasserstein_distance(0, nullptr, nullptr, nullptr, nullptr, 0,
                                                   nullptr, nullptr, nullptr, nullptr, 2.0, 2.0,
                                                   &dist, nullptr, &valid) == PHX_COMPUTE_OK);
    PHX_CHECK(valid == 1 && dist == 0.0);

    // Source: deg 0 essential at 0.0; deg 1 finite (0.0, 4.0) & (1.0, 1.2).
    // Target: deg 0 essential at 0.3; deg 1 finite (0.2, 3.8).
    // Bottleneck: ess dist = 0.3; finite (0,4)<->(0.2,3.8) = 0.2; (1.0,1.2)<->diag = 0.1 ->
    // max=0.3.
    const int32_t s_deg[3] = {0, 1, 1};
    const double s_b[3] = {0.0, 0.0, 1.0};
    const double s_d[3] = {0.0, 4.0, 1.2};
    const uint8_t s_f[3] = {0, 1, 1};
    const int32_t t_deg[2] = {0, 1};
    const double t_b[2] = {0.3, 0.2};
    const double t_d[2] = {0.0, 3.8};
    const uint8_t t_f[2] = {0, 1};

    int32_t assign[5] = {-1, -1, -1, -1, -1};
    PHX_CHECK(phx_compute_tda_bottleneck_distance(3, s_deg, s_b, s_d, s_f, 2, t_deg, t_b, t_d, t_f,
                                                  &dist, assign, &valid) == PHX_COMPUTE_OK);
    PHX_CHECK(valid == 1);
    PHX_CHECK_NEAR(dist, 0.3, 1e-12);
    PHX_CHECK(assign[0] == 0);  // essential matched to essential
    PHX_CHECK(assign[1] == 1);  // big loop matched to big loop
    PHX_CHECK(assign[2] == 4);  // small loop matched to its diagonal copy (m + 2 = 4)

    // Wasserstein p=2, ground=2:
    // ess cost^2 = 0.3^2 = 0.09
    // (0,4)<->(0.2,3.8) cost^2 = 0.2^2 + 0.2^2 = 0.08
    // (1.0,1.2)<->diag cost^2 = (0.2 / sqrt(2))^2 = 0.02
    // total = sqrt(0.19).
    PHX_CHECK(phx_compute_tda_wasserstein_distance(3, s_deg, s_b, s_d, s_f, 2, t_deg, t_b, t_d, t_f,
                                                   2.0, 2.0, &dist, assign,
                                                   &valid) == PHX_COMPUTE_OK);
    PHX_CHECK(valid == 1);
    PHX_CHECK_NEAR(dist, std::sqrt(0.19), 1e-12);

    // Mismatched essential count -> valid == 0, NaN distance.
    PHX_CHECK(phx_compute_tda_bottleneck_distance(3, s_deg, s_b, s_d, s_f, 1, t_deg + 1, t_b + 1,
                                                  t_d + 1, t_f + 1, &dist, assign,
                                                  &valid) == PHX_COMPUTE_OK);
    PHX_CHECK(valid == 0 && std::isnan(dist));
    PHX_CHECK(phx_compute_tda_wasserstein_distance(3, s_deg, s_b, s_d, s_f, 1, t_deg + 1, t_b + 1,
                                                   t_d + 1, t_f + 1, 2.0, 2.0, &dist, assign,
                                                   &valid) == PHX_COMPUTE_OK);
    PHX_CHECK(valid == 0 && std::isnan(dist));
  }
}

void test_ein_greedy_and_optimal_dp() {
  // Chain ab,bc,cd,de->ae with dims a=10, b=20, c=3, d=100, e=2.
  // Greedy gives 2520 flops; Optimal DP gives 2240 flops.
  const int64_t sizes[5] = {10, 20, 3, 100, 2};
  const int64_t offsets[5] = {0, 2, 4, 6, 8};
  const int32_t labels[8] = {0, 1, 1, 2, 2, 3, 3, 4};
  const int32_t out[2] = {0, 4};
  int32_t gl[3] = {};
  int32_t gr[3] = {};
  PHX_CHECK(phx_compute_ein_greedy_ssa(4, 5, sizes, offsets, labels, 2, out, -1.0, gl, gr) ==
            PHX_COMPUTE_OK);
  // First step of greedy on this chain contracts (2, 3) (cd,de -> ce, delta = 6 - 300 - 200 =
  // -494).
  PHX_CHECK(gl[0] == 2 && gr[0] == 3);

  int32_t ol[3] = {};
  int32_t oright[3] = {};
  int64_t opt_flops = -1;
  PHX_CHECK(phx_compute_ein_optimal_dp(4, 5, sizes, offsets, labels, 2, out, -1.0, ol, oright,
                                       &opt_flops) == PHX_COMPUTE_OK);
  PHX_CHECK(opt_flops == 2240);

  // Outer-product optimal beating contraction-only: i,j,ijk,kl->l with dims i=2, j=2, k=50, l=2 ->
  // 604.
  {
    const int64_t s2[4] = {2, 2, 50, 2};
    const int64_t off2[5] = {0, 1, 2, 5, 7};
    const int32_t lab2[7] = {0, 1, 0, 1, 2, 2, 3};
    const int32_t out2[1] = {3};
    int32_t l2[3] = {};
    int32_t r2[3] = {};
    int64_t f2 = -1;
    PHX_CHECK(phx_compute_ein_optimal_dp(4, 4, s2, off2, lab2, 1, out2, -1.0, l2, r2, &f2) ==
              PHX_COMPUTE_OK);
    PHX_CHECK(f2 == 604);
  }

  // Exact id2 < id1 tie-breaking test: 3 identical-cost adjacent pairs on a uniform 4-chain
  // ab,bc,cd,de->ae with all dims = 2.
  // Pairs (0,1), (1,2), (2,3) all have identical (mem_delta = -4, step_flops = 16).
  // Tie-break (id2, id1) picks (0, 1) (id2=1) over (1, 2) (id2=2) and (2, 3) (id2=3)!
  {
    const int64_t su[5] = {2, 2, 2, 2, 2};
    int32_t ul[3] = {};
    int32_t ur[3] = {};
    PHX_CHECK(phx_compute_ein_greedy_ssa(4, 5, su, offsets, labels, 2, out, -1.0, ul, ur) ==
              PHX_COMPUTE_OK);
    PHX_CHECK(ul[0] == 0 && ur[0] == 1);
  }

  // Timeout check (timeout_seconds == 0.0 -> PHX_COMPUTE_TIMEOUT).
  PHX_CHECK(phx_compute_ein_greedy_ssa(4, 5, sizes, offsets, labels, 2, out, 0.0, gl, gr) ==
            PHX_COMPUTE_TIMEOUT);
  PHX_CHECK(phx_compute_ein_optimal_dp(4, 5, sizes, offsets, labels, 2, out, 0.0, ol, oright,
                                       &opt_flops) == PHX_COMPUTE_TIMEOUT);

  // > 64 labels test (70-node chain with 71 labels).
  {
    constexpr int64_t kChain = 70;
    std::vector<int64_t> lsz(kChain + 1, 2);
    std::vector<int64_t> loff(kChain + 1);
    std::vector<int32_t> llab;
    for (int64_t i = 0; i < kChain; ++i) {
      loff[static_cast<std::size_t>(i)] = static_cast<int64_t>(llab.size());
      llab.push_back(static_cast<int32_t>(i));
      llab.push_back(static_cast<int32_t>(i + 1));
    }
    loff[kChain] = static_cast<int64_t>(llab.size());
    const int32_t lout[2] = {0, static_cast<int32_t>(kChain)};
    std::vector<int32_t> sl(kChain - 1);
    std::vector<int32_t> sr(kChain - 1);
    PHX_CHECK(phx_compute_ein_greedy_ssa(kChain, kChain + 1, lsz.data(), loff.data(), llab.data(),
                                         2, lout, -1.0, sl.data(), sr.data()) == PHX_COMPUTE_OK);
    PHX_CHECK(sl[0] == 0 && sr[0] == 1);
  }
}

void test_tn_hypergraph_and_auto_slice() {
  // 3x3 open square lattice of bond dim 4, scalar output -> 9 tensors, 12 edges.
  std::vector<int64_t> label_sizes;
  std::vector<std::vector<int32_t>> node_labs(9);
  auto add_edge = [&](int u, int v, int64_t dim) {
    const auto lid = static_cast<int32_t>(label_sizes.size());
    label_sizes.push_back(dim);
    node_labs[static_cast<std::size_t>(u)].push_back(lid);
    node_labs[static_cast<std::size_t>(v)].push_back(lid);
  };
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      const int u = r * 3 + c;
      if (c + 1 < 3) add_edge(u, u + 1, 4);
      if (r + 1 < 3) add_edge(u, u + 3, 4);
    }
  }
  std::vector<int64_t> offsets(10);
  std::vector<int32_t> flat_labs;
  for (std::size_t i = 0; i < 9; ++i) {
    offsets[i] = static_cast<int64_t>(flat_labs.size());
    flat_labs.insert(flat_labs.end(), node_labs[i].begin(), node_labs[i].end());
  }
  offsets[9] = static_cast<int64_t>(flat_labs.size());

  std::vector<int32_t> ssa_l1(8);
  std::vector<int32_t> ssa_r1(8);
  double log10_f1 = 0.0;
  double log2_p1 = 0.0;
  PHX_CHECK(phx_compute_tn_hypergraph_path(9, static_cast<int64_t>(label_sizes.size()),
                                           label_sizes.data(), offsets.data(), flat_labs.data(), 0,
                                           nullptr, 16, 0.1, 0.05, 6, 42ULL, -1.0, ssa_l1.data(),
                                           ssa_r1.data(), &log10_f1, &log2_p1) == PHX_COMPUTE_OK);
  PHX_CHECK(log10_f1 > 0.0 && log2_p1 >= 4.0);

  // Determinism check with identical seed.
  std::vector<int32_t> ssa_l2(8);
  std::vector<int32_t> ssa_r2(8);
  PHX_CHECK(phx_compute_tn_hypergraph_path(9, static_cast<int64_t>(label_sizes.size()),
                                           label_sizes.data(), offsets.data(), flat_labs.data(), 0,
                                           nullptr, 16, 0.1, 0.05, 6, 42ULL, -1.0, ssa_l2.data(),
                                           ssa_r2.data(), nullptr, nullptr) == PHX_COMPUTE_OK);
  PHX_CHECK(ssa_l1 == ssa_l2 && ssa_r1 == ssa_r2);

  // Auto-slice: force peak intermediate elements <= 16 (requires slicing >= 1 bond of dim 4).
  int32_t sliced_count = 0;
  std::vector<int32_t> sliced_labels(12, -1);
  int64_t res_max = 0;
  int64_t tot_slices = 0;
  double overhead = 0.0;
  PHX_CHECK(phx_compute_tn_auto_slice(9, static_cast<int64_t>(label_sizes.size()),
                                      label_sizes.data(), offsets.data(), flat_labs.data(), 0,
                                      nullptr, ssa_l1.data(), ssa_r1.data(), 16, 64, 12,
                                      &sliced_count, sliced_labels.data(), &res_max, &tot_slices,
                                      &overhead) == PHX_COMPUTE_OK);
  PHX_CHECK(sliced_count >= 1);
  PHX_CHECK(res_max <= 16);
  PHX_CHECK(tot_slices >= 4 && tot_slices <= 64);
  PHX_CHECK(overhead >= 1.0 - 1e-12);
}

void test_pgm_elimination_and_junction_tree() {
  // 4-cycle 0-1-2-3-0 (treewidth 2) + test preserve_multiplicity difference on overlapping factors.
  const int64_t cards[4] = {2, 2, 2, 2};
  const int64_t f_off[5] = {0, 2, 4, 6, 8};
  const int32_t f_vars[8] = {0, 1, 1, 2, 2, 3, 3, 0};

  phx_pgm_elim_summary sum{};
  phx_pgm_elim_result* res = nullptr;
  PHX_CHECK(phx_compute_pgm_elimination_order(4, 4, f_off, f_vars, cards, 0, nullptr, 0, 1, &sum,
                                              &res) == PHX_COMPUTE_OK);
  PHX_CHECK(res != nullptr);
  PHX_CHECK(sum.treewidth == 2);
  PHX_CHECK(sum.max_workspace_elements == 8);
  PHX_CHECK(sum.clique_count == 2);

  std::vector<int32_t> order(4);
  std::vector<int64_t> ind_off(5);
  std::vector<int32_t> ind_vars(static_cast<std::size_t>(sum.total_induced_entries));
  std::vector<int64_t> clq_off(static_cast<std::size_t>(sum.clique_count) + 1);
  std::vector<int32_t> clq_vars(static_cast<std::size_t>(sum.total_clique_entries));
  std::vector<int64_t> sep_off(static_cast<std::size_t>(sum.clique_count) + 1);
  std::vector<int32_t> sep_vars(static_cast<std::size_t>(sum.total_separator_entries));
  std::vector<int32_t> parents(static_cast<std::size_t>(sum.clique_count));

  PHX_CHECK(phx_compute_pgm_elimination_copy(res, order.data(), ind_off.data(), ind_vars.data(),
                                             clq_off.data(), clq_vars.data(), sep_off.data(),
                                             sep_vars.data(), parents.data()) == PHX_COMPUTE_OK);
  PHX_CHECK(order[0] == 0);
  PHX_CHECK(parents[0] == -1 && parents[1] == 0);
  PHX_CHECK(sep_off[2] - sep_off[1] == 2);  // separator has 2 variables
  phx_compute_pgm_elimination_free(res);

  // Verify standalone junction tree detects running-intersection violation!
  // Cliques {0,1}, {1,2}, {2,0} without a shared 3-clique violate running intersection.
  const int64_t bad_off[4] = {0, 2, 4, 6};
  const int32_t bad_vars[6] = {0, 1, 1, 2, 0, 2};
  phx_pgm_elim_summary bad_sum{};
  phx_pgm_elim_result* bad_res = nullptr;
  PHX_CHECK(phx_compute_pgm_junction_tree(3, 3, bad_off, bad_vars, &bad_sum, &bad_res) ==
            PHX_COMPUTE_INVALID_INPUT);
  PHX_CHECK(bad_res == nullptr);

  // Verify preserve_multiplicity == 1 matches legacy scope multiplicity scoring.
  // Duplicate edge (1,2) in 3 scopes while (0,1), (0,2), (0,3) have multiplicity 1:
  // For var 0 (neighbors {1,2,3}, pairs=3): distinct edges among {1,2,3} is 1 (only (1,2)),
  // so distinct-edge fill(0) = 2; with multiplicity 3 on (1,2), legacy existing=3 -> fill(0)=0!
  const int64_t mult_off[7] = {0, 2, 4, 6, 8, 10, 12};
  const int32_t mult_vars[12] = {0, 1, 0, 2, 0, 3, 1, 2, 1, 2, 1, 2};
  phx_pgm_elim_summary sm0{};
  phx_pgm_elim_result* r0 = nullptr;
  PHX_CHECK(phx_compute_pgm_elimination_order(4, 6, mult_off, mult_vars, cards, 0, nullptr, 0, 0,
                                              &sm0, &r0) == PHX_COMPUTE_OK);
  std::vector<int32_t> ord_distinct(4);
  PHX_CHECK(phx_compute_pgm_elimination_copy(r0, ord_distinct.data(), nullptr, nullptr, nullptr,
                                             nullptr, nullptr, nullptr, nullptr) == PHX_COMPUTE_OK);
  phx_compute_pgm_elimination_free(r0);
  // Distinct-edge fill: var 3 has degree 1, fill 0 (min!), whereas var 0 has fill 2.
  PHX_CHECK(ord_distinct[0] == 3);

  phx_pgm_elim_summary sm1{};
  phx_pgm_elim_result* r1 = nullptr;
  PHX_CHECK(phx_compute_pgm_elimination_order(4, 6, mult_off, mult_vars, cards, 0, nullptr, 1, 0,
                                              &sm1, &r1) == PHX_COMPUTE_OK);
  std::vector<int32_t> ord_mult(4);
  PHX_CHECK(phx_compute_pgm_elimination_copy(r1, ord_mult.data(), nullptr, nullptr, nullptr,
                                             nullptr, nullptr, nullptr, nullptr) == PHX_COMPUTE_OK);
  phx_compute_pgm_elimination_free(r1);
  // Legacy multiplicity: var 3 has (fill=0, deg=1, var=3) < var 0 (fill=0, deg=3, var=0).
  PHX_CHECK(ord_mult[0] == 3);
}

}  // namespace

int main() {
  test_tda_reduction_f2_fp_and_clearing();
  test_tda_h0_union_find();
  test_tda_morse_and_fp_linalg();
  test_tda_complexes_and_distances();
  test_ein_greedy_and_optimal_dp();
  test_tn_hypergraph_and_auto_slice();
  test_pgm_elimination_and_junction_tree();
  return phx::compute::test::finish("test_graph_tda");
}
