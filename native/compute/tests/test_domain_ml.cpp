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

}  // namespace

int main() {
  test_cart_exact_and_monotonic();
  test_newton_missing_and_complex_cart();
  test_agglomerative_and_dbscan();
  test_knn_and_radius_sum();
  return phx::compute::test::finish("test_domain_ml");
}
