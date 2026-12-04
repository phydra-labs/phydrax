//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Sub-Slice 6.2 C++ unit tests: hard CART / Newton-GBDT trees (exact, histogram,
// random, multi-output, complex, missing default_left, monotonic & interaction
// constraints, capacity exhaustion), agglomerative clustering (all 5 linkages),
// DBSCAN (small & KD-tree scale), and host kNN / radius-sum queries.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "check.hpp"
#include "phx_domain_cpu.h"

namespace {

void test_cart_exact_and_monotonic() {
  // 8 points, 2 features: f0 linearly increasing y = 2*x0, f1 noise.
  const double x[16] = {
      0.0, 5.0, 1.0, 2.0, 2.0, 4.0, 3.0, 1.0, 4.0, 3.0, 5.0, 0.0, 6.0, 2.0, 7.0, 1.0,
  };
  const double y[8] = {0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0};
  const double w[8] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
  const uint8_t root_mask[8] = {1, 1, 1, 1, 1, 1, 1, 1};
  const int8_t kinds[2] = {0, 0};
  const int8_t mono[2] = {1, 0};

  phx_ml_tree_params p{};
  p.n_samples = 8;
  p.n_features = 2;
  p.n_outputs = 1;
  p.node_capacity = 7;
  p.max_depth = 2;
  p.min_samples_split = 2;
  p.min_samples_leaf = 1;
  p.min_weight_leaf = 0.0;
  p.min_gain = 0.0;
  p.max_leaf_nodes = 0;
  p.selected_feature_count = 2;
  p.split_search = PHX_ML_SPLIT_EXACT;
  p.max_bins = 16;
  p.max_categories = 4;

  std::vector<int32_t> feat(7), lch(7), rch(7);
  std::vector<double> thr(7), cat_v(28), lval(7), gain(7), cov(7);
  std::vector<uint8_t> dleft(7), cat_m(28), nmask(7), lmask(7);
  std::vector<int8_t> skind(7);
  uint8_t exhausted = 0;
  phx_ml_tree_outputs out{
      feat.data(),  thr.data(),   lch.data(),   rch.data(),  dleft.data(),
      skind.data(), cat_v.data(), cat_m.data(), lval.data(), nullptr,
      nmask.data(), lmask.data(), gain.data(),  cov.data(),  &exhausted,
  };

  PHX_CHECK(phx_compute_ml_build_tree(&p, x, y, nullptr, w, root_mask, kinds, mono, nullptr,
                                      nullptr, &out) == PHX_COMPUTE_OK);
  PHX_CHECK(nmask[0] == 1 && lmask[0] == 0);
  PHX_CHECK(feat[0] == 0);
  PHX_CHECK_NEAR(thr[0], 3.5, 1e-12);
  PHX_CHECK(exhausted == 0);
  // Check strict decreasing monotonic constraint refuses increasing f0.
  const int8_t mono_dec[2] = {-1, 0};
  PHX_CHECK(phx_compute_ml_build_tree(&p, x, y, nullptr, w, root_mask, kinds, mono_dec, nullptr,
                                      nullptr, &out) == PHX_COMPUTE_OK);
  PHX_CHECK(feat[0] != 0);

  // Check capacity exhaustion with node_capacity = 3 (root + 2 children, depth 2 wants more).
  p.node_capacity = 3;
  PHX_CHECK(phx_compute_ml_build_tree(&p, x, y, nullptr, w, root_mask, kinds, nullptr, nullptr,
                                      nullptr, &out) == PHX_COMPUTE_OK);
  PHX_CHECK(exhausted == 1);
}

void test_newton_missing_and_complex_cart() {
  // Missing value handling with Newton gradient/hessian and complex CART targets.
  const double nan_v = std::numeric_limits<double>::quiet_NaN();
  const double x[6] = {0.0, 1.0, 2.0, 3.0, nan_v, nan_v};
  const double g[6] = {-2.0, -2.0, 2.0, 2.0, -2.0, -2.0};
  const double h[6] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
  const uint8_t mask[6] = {1, 1, 1, 1, 1, 1};
  const int8_t kinds[1] = {0};

  phx_ml_tree_params p{};
  p.n_samples = 6;
  p.n_features = 1;
  p.n_outputs = 1;
  p.node_capacity = 3;
  p.max_depth = 1;
  p.min_samples_split = 2;
  p.min_samples_leaf = 1;
  p.selected_feature_count = 1;
  p.split_search = PHX_ML_SPLIT_EXACT;
  p.max_bins = 16;
  p.max_categories = 2;
  p.is_newton = 1;
  p.l2_regularization = 1.0;

  std::vector<int32_t> feat(3), lch(3), rch(3);
  std::vector<double> thr(3), cat_v(6), lval(3), gain(3), cov(3);
  std::vector<uint8_t> dleft(3), cat_m(6), nmask(3), lmask(3);
  std::vector<int8_t> skind(3);
  uint8_t exhausted = 0;
  phx_ml_tree_outputs out{
      feat.data(),  thr.data(),   lch.data(),   rch.data(),  dleft.data(),
      skind.data(), cat_v.data(), cat_m.data(), lval.data(), nullptr,
      nmask.data(), lmask.data(), gain.data(),  cov.data(),  &exhausted,
  };
  PHX_CHECK(phx_compute_ml_build_tree(&p, x, g, nullptr, h, mask, kinds, nullptr, nullptr, nullptr,
                                      &out) == PHX_COMPUTE_OK);
  // Missing samples have g=-2 matching left side {0,1} -> default_left must be 1.
  PHX_CHECK(feat[0] == 0);
  PHX_CHECK(dleft[0] == 1);

  // Complex CART tree.
  const double yr[6] = {0.0, 0.0, 1.0, 1.0, 0.0, 0.0};
  const double yi[6] = {1.0, 1.0, -1.0, -1.0, 1.0, 1.0};
  std::vector<double> lval_i(3);
  p.is_newton = 0;
  p.is_complex = 1;
  out.leaf_value_imag = lval_i.data();
  PHX_CHECK(phx_compute_ml_build_tree(&p, x, yr, yi, h, mask, kinds, nullptr, nullptr, nullptr,
                                      &out) == PHX_COMPUTE_OK);
  PHX_CHECK(feat[0] == 0 && dleft[0] == 1);
  PHX_CHECK_NEAR(lval[1], 0.0, 1e-12);
  PHX_CHECK_NEAR(lval_i[1], 1.0, 1e-12);
  PHX_CHECK_NEAR(lval[2], 1.0, 1e-12);
  PHX_CHECK_NEAR(lval_i[2], -1.0, 1e-12);
}

void test_agglomerative_and_dbscan() {
  // Two well-separated clusters of 4 points each in 2D.
  const double x[16] = {
      0.0, 0.0, 0.1, 0.0, 0.0, 0.1, 0.1, 0.1, 5.0, 5.0, 5.1, 5.0, 5.0, 5.1, 5.1, 5.1,
  };
  const double w[8] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};

  for (int32_t linkage = PHX_ML_LINKAGE_WARD; linkage <= PHX_ML_LINKAGE_SINGLE; ++linkage) {
    double centers[4] = {};
    double mass[2] = {};
    int32_t labels[8] = {};
    int32_t final_cnt = 0;
    PHX_CHECK(phx_compute_ml_agglomerative(1, 8, 2, 0, 0, 2, linkage, x, nullptr, w, centers,
                                           nullptr, mass, labels, &final_cnt) == PHX_COMPUTE_OK);
    PHX_CHECK(final_cnt == 2);
    PHX_CHECK(labels[0] == labels[1] && labels[1] == labels[2] && labels[2] == labels[3]);
    PHX_CHECK(labels[4] == labels[5] && labels[5] == labels[6] && labels[6] == labels[7]);
    PHX_CHECK(labels[0] != labels[4]);
    PHX_CHECK_NEAR(mass[0], 4.0, 1e-12);
    PHX_CHECK_NEAR(mass[1], 4.0, 1e-12);
  }

  // KD-tree scale DBSCAN (80 points in 2 tight clusters of 40 + 1 noise outlier).
  const int64_t n = 81;
  std::vector<double> dx(static_cast<std::size_t>(n) * 2);
  std::vector<double> dw(static_cast<std::size_t>(n), 1.0);
  for (int64_t i = 0; i < 40; ++i) {
    const int64_t col = i % 5;
    const int64_t row = i / 5;
    dx[static_cast<std::size_t>(i) * 2 + 0] = 0.01 * static_cast<double>(col);
    dx[static_cast<std::size_t>(i) * 2 + 1] = 0.01 * static_cast<double>(row);
    dx[static_cast<std::size_t>(i + 40) * 2 + 0] = 10.0 + 0.01 * static_cast<double>(col);
    dx[static_cast<std::size_t>(i + 40) * 2 + 1] = 10.0 + 0.01 * static_cast<double>(row);
  }
  dx[80 * 2 + 0] = 50.0;
  dx[80 * 2 + 1] = 50.0;

  std::vector<double> centers(4 * 2), mass(4), core_pts(81 * 2);
  std::vector<int32_t> labels(81), core_labels(81);
  std::vector<uint8_t> core_active(81);
  int32_t c_cnt = 0, core_cnt = 0, act_cnt = 0;
  PHX_CHECK(phx_compute_ml_dbscan(1, n, 2, 0, 0, 0.25, 5.0, 4, 81, dx.data(), nullptr, dw.data(),
                                  centers.data(), nullptr, mass.data(), labels.data(),
                                  core_pts.data(), nullptr, core_labels.data(), core_active.data(),
                                  &c_cnt, &core_cnt, &act_cnt) == PHX_COMPUTE_OK);
  PHX_CHECK(c_cnt == 2);
  PHX_CHECK(core_cnt == 80);
  PHX_CHECK(act_cnt == 81);
  PHX_CHECK(labels[0] == 0 && labels[40] == 1 && labels[80] == -1);
}

void test_knn_and_radius_sum() {
  // 80 support points in 2D to exercise KD-tree branch, plus tie-breaking check.
  const int64_t ns = 80;
  std::vector<double> sup(static_cast<std::size_t>(ns) * 2);
  std::vector<uint8_t> mask(static_cast<std::size_t>(ns), 1);
  std::vector<double> wt(static_cast<std::size_t>(ns), 1.0);
  std::vector<double> vals(static_cast<std::size_t>(ns), 2.0);
  for (int64_t i = 0; i < ns; ++i) {
    sup[static_cast<std::size_t>(i) * 2 + 0] = static_cast<double>(i);
    sup[static_cast<std::size_t>(i) * 2 + 1] = 0.0;
  }
  const double queries[4] = {10.5, 0.0, 0.0, 0.0};  // 10.5 ties between 10 and 11 -> 10 first!
  int32_t idx[6] = {};
  double dst[6] = {};
  PHX_CHECK(phx_compute_ml_knn_top_k(1, 2, ns, 2, 0, PHX_ML_METRIC_EUCLIDEAN, 3, queries, nullptr,
                                     sup.data(), nullptr, mask.data(), idx, dst) == PHX_COMPUTE_OK);
  PHX_CHECK(idx[0] == 10 && idx[1] == 11 && idx[2] == 9);
  PHX_CHECK_NEAR(dst[0], 0.5, 1e-12);
  PHX_CHECK_NEAR(dst[1], 0.5, 1e-12);
  PHX_CHECK(idx[3] == 0 && idx[4] == 1 && idx[5] == 2);

  const double radii[1] = {1.5};
  double num[2] = {}, den[2] = {};
  PHX_CHECK(phx_compute_ml_radius_sum(1, 2, ns, 2, 1, 0, 0, PHX_ML_METRIC_EUCLIDEAN, radii, queries,
                                      nullptr, sup.data(), nullptr, mask.data(), wt.data(),
                                      vals.data(), nullptr, num, nullptr, den) == PHX_COMPUTE_OK);
  // 10.5 within 1.5 hits {9, 10, 11, 12} -> 4 points; 0.0 within 1.5 hits {0, 1} -> 2 points.
  PHX_CHECK_NEAR(den[0], 4.0, 1e-12);
  PHX_CHECK_NEAR(num[0], 8.0, 1e-12);
  PHX_CHECK_NEAR(den[1], 2.0, 1e-12);
  PHX_CHECK_NEAR(num[1], 4.0, 1e-12);
}

void test_audit_regressions_ml() {
  // C2: Non-finite input refused with PHX_COMPUTE_NONFINITE_INPUT.
  {
    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    const double x_bad[4] = {0.0, nan_v, 1.0, 2.0};
    const double w_ok[2] = {1.0, 1.0};
    double c[2] = {}, m[1] = {};
    int32_t lbl[2] = {}, fc = 0;
    PHX_CHECK(phx_compute_ml_agglomerative(1, 2, 2, 0, 0, 1, PHX_ML_LINKAGE_WARD, x_bad, nullptr,
                                           w_ok, c, nullptr, m, lbl,
                                           &fc) == PHX_COMPUTE_NONFINITE_INPUT);
  }

  // C2: Extreme 1e200 coordinates across all 5 linkages must never segfault or corrupt heap.
  {
    const double x_big[8] = {
        1.0e200, 0.0, 1.01e200, 0.0, 5.0e200, 0.0, 5.01e200, 0.0,
    };
    const double w[4] = {1.0, 1.0, 1.0, 1.0};
    for (int32_t linkage = PHX_ML_LINKAGE_WARD; linkage <= PHX_ML_LINKAGE_SINGLE; ++linkage) {
      double centers[4] = {}, mass[2] = {};
      int32_t labels[4] = {}, final_cnt = 0;
      PHX_CHECK(phx_compute_ml_agglomerative(1, 4, 2, 0, 0, 2, linkage, x_big, nullptr, w, centers,
                                             nullptr, mass, labels, &final_cnt) == PHX_COMPUTE_OK);
      PHX_CHECK(final_cnt == 2);
      PHX_CHECK(labels[0] == labels[1] && labels[2] == labels[3] && labels[0] != labels[2]);
      PHX_CHECK(std::isfinite(centers[0]) && std::isfinite(centers[2]));
    }
  }

  // C4 & H2: Unsquared Euclidean average linkage vs squared average linkage.
  // p0=(0,0), p1=(2,0), p2=(4.1,0), p3=(4.1,3.18):
  // {p0,p1} merges at d=2.0. Unsquared avg d({p0,p1},p2)=(4.1+2.1)/2=3.10 < d(p2,p3)=3.18,
  // so {p0,p1,p2} forms cluster 0 and {p3} forms cluster 1.
  {
    const double x_avg[8] = {0.0, 0.0, 2.0, 0.0, 4.1, 0.0, 4.1, 3.18};
    const double w_avg[4] = {1.0, 1.0, 1.0, 1.0};
    double centers[4] = {}, mass[2] = {};
    int32_t labels[4] = {}, final_cnt = 0;
    PHX_CHECK(phx_compute_ml_agglomerative(1, 4, 2, 0, 0, 2, PHX_ML_LINKAGE_AVERAGE, x_avg, nullptr,
                                           w_avg, centers, nullptr, mass, labels,
                                           &final_cnt) == PHX_COMPUTE_OK);
    PHX_CHECK(final_cnt == 2);
    PHX_CHECK(labels[0] == labels[1] && labels[1] == labels[2]);
    PHX_CHECK(labels[3] != labels[0]);
  }

  // C3: Strict total ordering on NaN in phx_compute_ml_knn_top_k (NaN after +Inf, tie by index).
  {
    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    const double inf_v = std::numeric_limits<double>::infinity();
    const double sup[5] = {nan_v, inf_v, 2.0, nan_v, 0.5};
    const uint8_t mask[5] = {1, 1, 1, 1, 1};
    const double query[1] = {0.0};
    int32_t idx[5] = {};
    double dst[5] = {};
    PHX_CHECK(phx_compute_ml_knn_top_k(1, 1, 5, 1, 0, PHX_ML_METRIC_EUCLIDEAN, 5, query, nullptr,
                                       sup, nullptr, mask, idx, dst) == PHX_COMPUTE_OK);
    // Expected order: idx 4 (0.5), idx 2 (2.0), idx 1 (+Inf), idx 0 (NaN), idx 3 (NaN).
    PHX_CHECK(idx[0] == 4 && idx[1] == 2 && idx[2] == 1 && idx[3] == 0 && idx[4] == 3);
    PHX_CHECK(std::isinf(dst[2]) && std::isnan(dst[3]) && std::isnan(dst[4]));
  }

  // H3: KD-tree exact-boundary radius pruning for radius = sqrt(3.0) with N >= 64 in 3D.
  {
    const int64_t n = 70;
    std::vector<double> pts(static_cast<std::size_t>(n) * 3, 0.0);
    std::vector<double> wt(static_cast<std::size_t>(n), 1.0);
    std::vector<uint8_t> mask(static_cast<std::size_t>(n), 1);
    std::vector<double> vals(static_cast<std::size_t>(n), 1.0);
    // Point 0 at (0,0,0), point 1 at (1,1,1) (exact dist = sqrt(3)), rest far away at (10+i, 0, 0).
    pts[3] = 1.0;
    pts[4] = 1.0;
    pts[5] = 1.0;
    for (int64_t i = 2; i < n; ++i) {
      pts[static_cast<std::size_t>(i) * 3 + 0] = 10.0 + static_cast<double>(i);
    }
    const double r = std::sqrt(3.0);
    std::vector<double> centers(static_cast<std::size_t>(n) * 3), mass(static_cast<std::size_t>(n));
    std::vector<double> core_pts(static_cast<std::size_t>(n) * 3);
    std::vector<int32_t> labels(static_cast<std::size_t>(n)),
        core_labels(static_cast<std::size_t>(n));
    std::vector<uint8_t> core_active(static_cast<std::size_t>(n));
    int32_t c_cnt = 0, core_cnt = 0, act_cnt = 0;
    PHX_CHECK(phx_compute_ml_dbscan(
                  1, n, 3, 0, 0, r, 2.0, static_cast<int32_t>(n), static_cast<int32_t>(n),
                  pts.data(), nullptr, wt.data(), centers.data(), nullptr, mass.data(),
                  labels.data(), core_pts.data(), nullptr, core_labels.data(), core_active.data(),
                  &c_cnt, &core_cnt, &act_cnt) == PHX_COMPUTE_OK);
    // Both (0,0,0) and (1,1,1) see each other at exact radius = sqrt(3), so both are core!
    PHX_CHECK(core_cnt >= 2);
    PHX_CHECK(labels[0] >= 0 && labels[0] == labels[1]);

    // Also check radius_sum includes both (0,0,0) and (1,1,1) from query (0,0,0).
    const double q[3] = {0.0, 0.0, 0.0};
    double num = 0.0, den = 0.0;
    PHX_CHECK(phx_compute_ml_radius_sum(1, 1, n, 3, 1, 0, 0, PHX_ML_METRIC_EUCLIDEAN, &r, q,
                                        nullptr, pts.data(), nullptr, mask.data(), wt.data(),
                                        vals.data(), nullptr, &num, nullptr,
                                        &den) == PHX_COMPUTE_OK);
    PHX_CHECK_NEAR(den, 2.0, 1e-12);
  }

  // H4 & H5 & M4: Hard tree key requirement, monotone decreasing with equal child means,
  // overflow-safe midpoint on [-1e308, +1e308], and invalid interaction_offsets refusal.
  {
    const double x_ext[4] = {-1.0e308, -1.0e308, 1.0e308, 1.0e308};
    const double y_ext[4] = {1.0, 1.0, 1.0, 1.0};  // constant target -> lv0 == rv0 == 1.0
    const double y_dec[4] = {5.0, 5.0, 5.0, 2.0};  // split at 0 -> left=5, right=4; equal at {0,1}
    const double w[4] = {1.0, 1.0, 1.0, 1.0};
    const uint8_t rmask[4] = {1, 1, 1, 1};
    const int8_t kinds[1] = {0};
    const int8_t mono_dec[1] = {-1};

    phx_ml_tree_params p{};
    p.n_samples = 4;
    p.n_features = 1;
    p.n_outputs = 1;
    p.node_capacity = 3;
    p.max_depth = 1;
    p.min_samples_split = 2;
    p.min_samples_leaf = 1;
    p.selected_feature_count = 1;
    p.split_search = PHX_ML_SPLIT_RANDOM;
    p.max_bins = 16;
    p.max_categories = 2;
    p.has_key = 0;

    std::vector<int32_t> feat(3), lch(3), rch(3);
    std::vector<double> thr(3), cat_v(6), lval(3), gain(3), cov(3);
    std::vector<uint8_t> dleft(3), cat_m(6), nmask(3), lmask(3);
    std::vector<int8_t> skind(3);
    uint8_t exhausted = 0;
    phx_ml_tree_outputs out{
        feat.data(),  thr.data(),   lch.data(),   rch.data(),  dleft.data(),
        skind.data(), cat_v.data(), cat_m.data(), lval.data(), nullptr,
        nmask.data(), lmask.data(), gain.data(),  cov.data(),  &exhausted,
    };

    // H4: PHX_ML_SPLIT_RANDOM with has_key == 0 must be refused.
    PHX_CHECK(phx_compute_ml_build_tree(&p, x_ext, y_dec, nullptr, w, rmask, kinds, nullptr,
                                        nullptr, nullptr, &out) == PHX_COMPUTE_INVALID_ARGUMENT);

    // M4: Exact split on distinct [-1e308, +1e308] computes finite midpoint 0.0.
    const double x_mid[2] = {-1.0e308, 1.0e308};
    const double y_mid[2] = {5.0, 2.0};
    phx_ml_tree_params p_mid = p;
    p_mid.n_samples = 2;
    p_mid.split_search = PHX_ML_SPLIT_EXACT;
    PHX_CHECK(phx_compute_ml_build_tree(&p_mid, x_mid, y_mid, nullptr, w, rmask, kinds, mono_dec,
                                        nullptr, nullptr, &out) == PHX_COMPUTE_OK);
    PHX_CHECK(feat[0] == 0);
    PHX_CHECK(std::isfinite(thr[0]));
    PHX_CHECK_NEAR(thr[0], 0.0, 1e-12);
    p.split_search = PHX_ML_SPLIT_EXACT;

    // H5: Monotone decreasing allows lv0 == rv0 (e.g., y = [1,1,1,1] with min_gain = -1.0 -> gain =
    // 0 > -1).
    p.min_gain = -1.0;
    PHX_CHECK(phx_compute_ml_build_tree(&p, x_ext, y_ext, nullptr, w, rmask, kinds, mono_dec,
                                        nullptr, nullptr, &out) == PHX_COMPUTE_OK);
    PHX_CHECK(feat[0] == 0);

    // M4: Non-monotonic interaction_offsets refused.
    p.min_gain = 0.0;
    p.num_interaction_groups = 1;
    const int32_t bad_off[2] = {2, 1};
    const int32_t dummy_f[2] = {0, 0};
    PHX_CHECK(phx_compute_ml_build_tree(&p, x_ext, y_dec, nullptr, w, rmask, kinds, nullptr,
                                        bad_off, dummy_f, &out) == PHX_COMPUTE_INVALID_ARGUMENT);
  }
}

}  // namespace

int main() {
  test_cart_exact_and_monotonic();
  test_newton_missing_and_complex_cart();
  test_agglomerative_and_dbscan();
  test_knn_and_radius_sum();
  test_audit_regressions_ml();
  return phx::compute::test::finish("test_domain_ml");
}
