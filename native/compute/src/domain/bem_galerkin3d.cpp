//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Layer 3 (Domain CPU — BEM 3D Galerkin Quadrature & Pair Classification):
//  - Gauss-Legendre on [0, 1], collapsed reference-triangle rule, and 4D
//    Sauter-Schwab / Duffy (6/5/2 region) singular rules
//  - Conservative BVH near-pair culling and exact surface pair classification
//  - Deterministic parallel regular-pair verification and singular/adaptive-near
//    quadrature for real (Laplace, modified Helmholtz) and complex (outgoing
//    Helmholtz) single- and double-layer kernels
#include "phx_domain_bem.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include "base/capi_guard.hpp"
#include "base/parallel.hpp"

struct phx_bem_surface_pairs_result {
  int64_t face_count = 0;
  int64_t exception_count = 0;
  int64_t regular_point_count = 0;
  int32_t is_complex = 0;
  std::vector<int64_t> exception_keys;
  std::vector<int32_t> targets;
  std::vector<int32_t> sources;
  std::vector<int32_t> classes;
  std::vector<double> values;  // length exception_count (real) or 2 * exception_count (complex)
  std::vector<double> regular_points;   // shape (face_count, regular_point_count, 3)
  std::vector<double> regular_weights;  // shape (face_count, regular_point_count)
};

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kInvFourPi = 1.0 / (4.0 * kPi);
constexpr int32_t kBvhLeafSize = 16;
constexpr std::size_t kParallelChunkSize = 16;

struct Vec3 {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
};

struct Triangle3 {
  Vec3 v[3];
};

inline Vec3 vec_add(const Vec3& a, const Vec3& b) noexcept {
  return {a.x + b.x, a.y + b.y, a.z + b.z};
}

inline Vec3 vec_sub(const Vec3& a, const Vec3& b) noexcept {
  return {a.x - b.x, a.y - b.y, a.z - b.z};
}

inline Vec3 vec_scale(const Vec3& a, double s) noexcept { return {a.x * s, a.y * s, a.z * s}; }

inline double vec_dot(const Vec3& a, const Vec3& b) noexcept {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3 vec_cross(const Vec3& a, const Vec3& b) noexcept {
  return {
      a.y * b.z - a.z * b.y,
      a.z * b.x - a.x * b.z,
      a.x * b.y - a.y * b.x,
  };
}

inline double vec_norm(const Vec3& a) noexcept {
  return std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
}

inline double triangle_diameter(const Triangle3& t) noexcept {
  const double d01 = vec_norm(vec_sub(t.v[1], t.v[0]));
  const double d12 = vec_norm(vec_sub(t.v[2], t.v[1]));
  const double d20 = vec_norm(vec_sub(t.v[0], t.v[2]));
  return std::max({d01, d12, d20});
}

inline double triangle_jacobian(const Triangle3& t) noexcept {
  return vec_norm(vec_cross(vec_sub(t.v[1], t.v[0]), vec_sub(t.v[2], t.v[0])));
}

inline Vec3 triangle_normal(const Triangle3& t, double jac) noexcept {
  const Vec3 c = vec_cross(vec_sub(t.v[1], t.v[0]), vec_sub(t.v[2], t.v[0]));
  const double inv = 1.0 / jac;
  return {c.x * inv, c.y * inv, c.z * inv};
}

inline Vec3 map_triangle_point(const Vec3& v0, const Vec3& e1, const Vec3& e2, double u,
                               double v) noexcept {
  return {
      v0.x + u * e1.x + v * e2.x,
      v0.y + u * e1.y + v * e2.y,
      v0.z + u * e1.z + v * e2.z,
  };
}

// Compute 1D Gauss-Legendre nodes and weights on [0, 1] in ascending node order.
void gauss_legendre_01(int32_t order, std::vector<double>& nodes, std::vector<double>& weights) {
  nodes.assign(static_cast<std::size_t>(order), 0.0);
  weights.assign(static_cast<std::size_t>(order), 0.0);
  if (order == 1) {
    nodes[0] = 0.5;
    weights[0] = 1.0;
    return;
  }
  const int32_t half = (order + 1) / 2;
  for (int32_t i = 0; i < half; ++i) {
    // Negative cosine starts from the left (-1) side so nodes are ascending.
    double x =
        -std::cos(kPi * (static_cast<double>(i) + 0.75) / (static_cast<double>(order) + 0.5));
    double dp = 0.0;
    for (int32_t iter = 0; iter < 64; ++iter) {
      double p0 = 1.0;
      double p1 = x;
      for (int32_t k = 2; k <= order; ++k) {
        const double kd = static_cast<double>(k);
        const double pk = ((2.0 * kd - 1.0) * x * p1 - (kd - 1.0) * p0) / kd;
        p0 = p1;
        p1 = pk;
      }
      dp = static_cast<double>(order) * (x * p1 - p0) / (x * x - 1.0);
      const double dx = p1 / dp;
      x -= dx;
      if (std::abs(dx) <= 1.0e-16 * (1.0 + std::abs(x))) {
        break;
      }
    }
    const double w01 = 1.0 / ((1.0 - x * x) * dp * dp);
    const std::size_t lo = static_cast<std::size_t>(i);
    const std::size_t hi = static_cast<std::size_t>(order - 1 - i);
    if (lo == hi) {
      nodes[lo] = 0.5;
      weights[lo] = w01;
    } else {
      nodes[lo] = 0.5 * (x + 1.0);
      nodes[hi] = 0.5 * (1.0 - x);
      weights[lo] = w01;
      weights[hi] = w01;
    }
  }
}

struct RegularRule {
  int32_t order = 0;
  std::vector<double> u;
  std::vector<double> v;
  std::vector<double> w;
};

RegularRule build_regular_rule(int32_t order) {
  std::vector<double> axis;
  std::vector<double> aw;
  gauss_legendre_01(order, axis, aw);
  RegularRule rule;
  rule.order = order;
  const std::size_t q = static_cast<std::size_t>(order) * static_cast<std::size_t>(order);
  rule.u.resize(q);
  rule.v.resize(q);
  rule.w.resize(q);
  for (int32_t i = 0; i < order; ++i) {
    const double first = axis[static_cast<std::size_t>(i)];
    const double one_minus = 1.0 - first;
    const double wi = aw[static_cast<std::size_t>(i)];
    for (int32_t j = 0; j < order; ++j) {
      const std::size_t idx = static_cast<std::size_t>(i) * static_cast<std::size_t>(order) +
                              static_cast<std::size_t>(j);
      rule.u[idx] = first;
      rule.v[idx] = one_minus * axis[static_cast<std::size_t>(j)];
      rule.w[idx] = wi * aw[static_cast<std::size_t>(j)] * one_minus;
    }
  }
  return rule;
}

struct DuffyRule {
  std::vector<double> test_u;
  std::vector<double> test_v;
  std::vector<double> trial_u;
  std::vector<double> trial_v;
  std::vector<double> weights;
};

int64_t duffy_region_count(int32_t adjacency) noexcept {
  switch (adjacency) {
    case PHX_BEM_ADJACENCY_COINCIDENT:
      return 6;
    case PHX_BEM_ADJACENCY_SHARED_EDGE:
      return 5;
    case PHX_BEM_ADJACENCY_SHARED_VERTEX:
      return 2;
    default:
      return 0;
  }
}

bool duffy_point_count_checked(int32_t order, int32_t adjacency, int64_t& out_count) noexcept {
  const int64_t regions = duffy_region_count(adjacency);
  if (order <= 0 || regions == 0) {
    return false;
  }
  const int64_t ord = static_cast<int64_t>(order);
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
  if (ord > kMax / ord) return false;
  const int64_t ord2 = ord * ord;
  if (ord2 > kMax / ord2) return false;
  const int64_t ord4 = ord2 * ord2;
  if (ord4 > kMax / regions) return false;
  out_count = ord4 * regions;
  return true;
}

DuffyRule build_duffy_rule(int32_t order, int32_t adjacency) {
  std::vector<double> nodes;
  std::vector<double> w1d;
  gauss_legendre_01(order, nodes, w1d);
  const std::size_t ord = static_cast<std::size_t>(order);
  const std::size_t ord2 = ord * ord;
  std::vector<double> tx(ord2);
  std::vector<double> ty(ord2);
  std::vector<double> tw(ord2);
  for (std::size_t iy = 0; iy < ord; ++iy) {
    for (std::size_t ix = 0; ix < ord; ++ix) {
      const std::size_t idx = iy * ord + ix;
      tx[idx] = nodes[ix];
      ty[idx] = nodes[iy];
      tw[idx] = w1d[iy] * w1d[ix];
    }
  }

  const std::size_t regions = static_cast<std::size_t>(duffy_region_count(adjacency));
  const std::size_t total = ord2 * ord2 * regions;
  DuffyRule rule;
  rule.test_u.resize(total);
  rule.test_v.resize(total);
  rule.trial_u.resize(total);
  rule.trial_v.resize(total);
  rule.weights.resize(total);

  std::size_t cursor = 0;
  auto emit = [&](double t0, double t1, double s0, double s1, double w) noexcept {
    rule.test_u[cursor] = t0 - t1;
    rule.test_v[cursor] = t1;
    rule.trial_u[cursor] = s0 - s1;
    rule.trial_v[cursor] = s1;
    rule.weights[cursor] = w;
    ++cursor;
  };

  for (std::size_t ti = 0; ti < ord2; ++ti) {
    const double xsi = tx[ti];
    const double eta1 = ty[ti];
    const double w_test = tw[ti];
    const double xsi3 = xsi * xsi * xsi;
    const double eta1_sq = eta1 * eta1;
    for (std::size_t si = 0; si < ord2; ++si) {
      const double eta2 = tx[si];
      const double eta3 = ty[si];
      const double base = w_test * tw[si];
      const double eta12 = eta1 * eta2;
      const double eta123 = eta12 * eta3;
      if (adjacency == PHX_BEM_ADJACENCY_COINCIDENT) {
        const double w = base * xsi3 * eta1_sq * eta2;
        emit(xsi, xsi * (1.0 - eta1 + eta12), xsi * (1.0 - eta123), xsi * (1.0 - eta1), w);
        emit(xsi * (1.0 - eta123), xsi * (1.0 - eta1), xsi, xsi * (1.0 - eta1 + eta12), w);
        emit(xsi, xsi * (eta1 - eta12 + eta123), xsi * (1.0 - eta12), xsi * (eta1 - eta12), w);
        emit(xsi * (1.0 - eta12), xsi * (eta1 - eta12), xsi, xsi * (eta1 - eta12 + eta123), w);
        emit(xsi * (1.0 - eta123), xsi * (eta1 - eta123), xsi, xsi * (eta1 - eta12), w);
        emit(xsi, xsi * (eta1 - eta12), xsi * (1.0 - eta123), xsi * (eta1 - eta123), w);
      } else if (adjacency == PHX_BEM_ADJACENCY_SHARED_EDGE) {
        const double w = base * xsi3 * eta1_sq;
        const double w2 = w * eta2;
        emit(xsi, xsi * eta1 * eta3, xsi * (1.0 - eta12), xsi * eta1 * (1.0 - eta2), w);
        emit(xsi, xsi * eta1, xsi * (1.0 - eta123), xsi * eta12 * (1.0 - eta3), w2);
        emit(xsi * (1.0 - eta12), xsi * eta1 * (1.0 - eta2), xsi, xsi * eta123, w2);
        emit(xsi * (1.0 - eta123), xsi * eta12 * (1.0 - eta3), xsi, xsi * eta1, w2);
        emit(xsi * (1.0 - eta123), xsi * eta1 * (1.0 - eta2 * eta3), xsi, xsi * eta12, w2);
      } else {
        const double w = base * xsi3 * eta2;
        emit(xsi, xsi * eta1, xsi * eta2, xsi * eta2 * eta3, w);
        emit(xsi * eta2, xsi * eta2 * eta3, xsi, xsi * eta1, w);
      }
    }
  }
  return rule;
}

bool checked_pow4_int64(int32_t value, int64_t& out) noexcept {
  if (value < 0) return false;
  const int64_t v = static_cast<int64_t>(value);
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
  if (v > 0 && v > kMax / v) return false;
  const int64_t v2 = v * v;
  if (v2 > 0 && v2 > kMax / v2) return false;
  out = v2 * v2;
  return true;
}

bool compute_byte_estimates(int64_t face_count, int64_t exception_count, int32_t regular_order,
                            int32_t singular_order, int32_t near_order, bool is_complex,
                            int64_t (&class_workspace_bytes)[5],
                            int64_t& preparation_workspace_bytes,
                            int64_t& resident_bytes) noexcept {
  constexpr int64_t kFloatBytes = 8;
  constexpr int64_t kInt32Bytes = 4;
  constexpr int64_t kInt64Bytes = 8;
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
  constexpr int32_t kMaxOrder = std::numeric_limits<int32_t>::max() - 2;

  if (regular_order < 1 || singular_order < 1 || near_order < 1 || regular_order > kMaxOrder ||
      singular_order > kMaxOrder || near_order > kMaxOrder) {
    return false;
  }

  const int64_t reg_pts = static_cast<int64_t>(regular_order) * static_cast<int64_t>(regular_order);
  const int64_t high_reg_ord = static_cast<int64_t>(regular_order) + 2;
  const int64_t high_reg_pts = high_reg_ord * high_reg_ord;
  int64_t high_sing_4 = 0;
  int64_t high_near_4 = 0;
  if (!checked_pow4_int64(singular_order + 2, high_sing_4) ||
      !checked_pow4_int64(near_order + 2, high_near_4)) {
    return false;
  }

  auto mul_checked = [](int64_t a, int64_t b, int64_t& out) noexcept -> bool {
    if (a < 0 || b < 0) return false;
    if (a != 0 && b > std::numeric_limits<int64_t>::max() / a) return false;
    out = a * b;
    return true;
  };

  const int64_t mults[3] = {6, 5, 2};
  for (int i = 0; i < 3; ++i) {
    int64_t tmp = 0;
    if (!mul_checked(mults[i], high_sing_4, tmp) || !mul_checked(tmp, 5 * kFloatBytes, tmp)) {
      return false;
    }
    class_workspace_bytes[i] = tmp;
  }
  if (!mul_checked(high_near_4, 4 * kFloatBytes, class_workspace_bytes[3])) return false;

  int64_t reg_sq = 0;
  int64_t reg_t1 = 0;
  int64_t reg_t2 = 0;
  if (!mul_checked(high_reg_pts, high_reg_pts, reg_sq) || !mul_checked(5, reg_sq, reg_t1) ||
      !mul_checked(6, high_reg_pts, reg_t2) || reg_t1 > kMax - reg_t2 ||
      !mul_checked(reg_t1 + reg_t2, kFloatBytes, class_workspace_bytes[4])) {
    return false;
  }

  int64_t max_class = class_workspace_bytes[0];
  for (int i = 1; i < 5; ++i) {
    max_class = std::max(max_class, class_workspace_bytes[i]);
  }
  int64_t geom_bytes = 0;
  int64_t exc_rec_bytes = 0;
  if (!mul_checked(std::max<int64_t>(face_count, 1), 6 * kFloatBytes, geom_bytes) ||
      !mul_checked(std::max<int64_t>(exception_count, 1), 5 * kFloatBytes, exc_rec_bytes) ||
      geom_bytes > kMax - exc_rec_bytes || geom_bytes + exc_rec_bytes > kMax - max_class) {
    return false;
  }
  preparation_workspace_bytes = geom_bytes + exc_rec_bytes + max_class;

  int64_t exc_res = 0;
  int64_t reg_res_pts = 0;
  int64_t reg_res = 0;
  const int64_t exc_value_bytes = kFloatBytes * (is_complex ? 2 : 1);
  const int64_t exc_entry_bytes = kInt64Bytes + 3 * kInt32Bytes + exc_value_bytes;
  if (!mul_checked(exception_count, exc_entry_bytes, exc_res) ||
      !mul_checked(face_count, reg_pts, reg_res_pts) ||
      !mul_checked(reg_res_pts, 4 * kFloatBytes, reg_res) || exc_res > kMax - reg_res) {
    return false;
  }
  resident_bytes = exc_res + reg_res;
  return true;
}

struct BvhNode {
  double bmin[3] = {0.0, 0.0, 0.0};
  double bmax[3] = {0.0, 0.0, 0.0};
  double max_diameter = 0.0;
  int32_t left = -1;
  int32_t right = -1;
  int32_t start = 0;
  int32_t count = 0;
};

struct FaceGeometry {
  std::vector<Triangle3> triangles;
  std::vector<std::array<int32_t, 3>> faces;
  std::vector<std::array<double, 3>> bmin;
  std::vector<std::array<double, 3>> bmax;
  std::vector<std::array<double, 3>> centroids;
  std::vector<double> diameters;
  std::vector<double> jacobians;
  std::vector<Vec3> normals;
};

int32_t build_bvh_recursive(const FaceGeometry& geom, std::vector<int32_t>& order,
                            std::vector<BvhNode>& nodes, int32_t start, int32_t count) {
  const int32_t node_idx = static_cast<int32_t>(nodes.size());
  nodes.emplace_back();

  double bmin[3] = {std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity()};
  double bmax[3] = {-std::numeric_limits<double>::infinity(),
                    -std::numeric_limits<double>::infinity(),
                    -std::numeric_limits<double>::infinity()};
  double cmin[3] = {std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity()};
  double cmax[3] = {-std::numeric_limits<double>::infinity(),
                    -std::numeric_limits<double>::infinity(),
                    -std::numeric_limits<double>::infinity()};
  double max_diam = 0.0;

  for (int32_t i = start; i < start + count; ++i) {
    const std::size_t f = static_cast<std::size_t>(order[static_cast<std::size_t>(i)]);
    for (int d = 0; d < 3; ++d) {
      bmin[d] = std::min(bmin[d], geom.bmin[f][static_cast<std::size_t>(d)]);
      bmax[d] = std::max(bmax[d], geom.bmax[f][static_cast<std::size_t>(d)]);
      cmin[d] = std::min(cmin[d], geom.centroids[f][static_cast<std::size_t>(d)]);
      cmax[d] = std::max(cmax[d], geom.centroids[f][static_cast<std::size_t>(d)]);
    }
    max_diam = std::max(max_diam, geom.diameters[f]);
  }

  for (int d = 0; d < 3; ++d) {
    nodes[static_cast<std::size_t>(node_idx)].bmin[d] = bmin[d];
    nodes[static_cast<std::size_t>(node_idx)].bmax[d] = bmax[d];
  }
  nodes[static_cast<std::size_t>(node_idx)].max_diameter = max_diam;

  if (count <= kBvhLeafSize) {
    nodes[static_cast<std::size_t>(node_idx)].start = start;
    nodes[static_cast<std::size_t>(node_idx)].count = count;
    return node_idx;
  }

  int split_axis = 0;
  double best_span = cmax[0] - cmin[0];
  for (int d = 1; d < 3; ++d) {
    const double span = cmax[d] - cmin[d];
    if (span > best_span) {
      best_span = span;
      split_axis = d;
    }
  }
  const int32_t mid = start + count / 2;
  const std::size_t axis_u = static_cast<std::size_t>(split_axis);
  std::nth_element(order.begin() + start, order.begin() + mid, order.begin() + start + count,
                   [&](int32_t lhs, int32_t rhs) {
                     const double cl = geom.centroids[static_cast<std::size_t>(lhs)][axis_u];
                     const double cr = geom.centroids[static_cast<std::size_t>(rhs)][axis_u];
                     if (cl != cr) return cl < cr;
                     return lhs < rhs;
                   });

  const int32_t left_child = build_bvh_recursive(geom, order, nodes, start, mid - start);
  const int32_t right_child = build_bvh_recursive(geom, order, nodes, mid, start + count - mid);
  nodes[static_cast<std::size_t>(node_idx)].left = left_child;
  nodes[static_cast<std::size_t>(node_idx)].right = right_child;
  return node_idx;
}

inline int32_t shared_vertex_count(const std::array<int32_t, 3>& ft,
                                   const std::array<int32_t, 3>& fs) noexcept {
  int32_t count = 0;
  for (int i = 0; i < 3; ++i) {
    const int32_t v = ft[static_cast<std::size_t>(i)];
    bool dup = false;
    for (int p = 0; p < i; ++p) {
      if (ft[static_cast<std::size_t>(p)] == v) {
        dup = true;
        break;
      }
    }
    if (dup) continue;
    if (v == fs[0] || v == fs[1] || v == fs[2]) {
      ++count;
    }
  }
  return count;
}

inline double box_gap_norm(const double a_min[3], const double a_max[3], const double b_min[3],
                           const double b_max[3]) noexcept {
  const double gx = std::max({a_min[0] - b_max[0], b_min[0] - a_max[0], 0.0});
  const double gy = std::max({a_min[1] - b_max[1], b_min[1] - a_max[1], 0.0});
  const double gz = std::max({a_min[2] - b_max[2], b_min[2] - a_max[2], 0.0});
  return std::sqrt(gx * gx + gy * gy + gz * gz);
}

inline int32_t classify_surface_pair(int32_t target, int32_t source, const FaceGeometry& geom,
                                     double near_ratio) noexcept {
  if (target == source) return 0;
  const std::size_t ti = static_cast<std::size_t>(target);
  const std::size_t si = static_cast<std::size_t>(source);
  const int32_t shared = shared_vertex_count(geom.faces[ti], geom.faces[si]);
  if (shared == 3) return 0;
  if (shared == 2) return 1;
  if (shared == 1) return 2;
  const double gap = box_gap_norm(geom.bmin[ti].data(), geom.bmax[ti].data(), geom.bmin[si].data(),
                                  geom.bmax[si].data());
  const double scale = std::max(geom.diameters[ti], geom.diameters[si]);
  return (gap / scale < near_ratio) ? 3 : -1;
}

struct ExceptionPair {
  int32_t source = 0;
  int32_t pair_class = 0;
};

void query_bvh_exceptions(int32_t target, const FaceGeometry& geom,
                          const std::vector<int32_t>& face_order, const std::vector<BvhNode>& nodes,
                          double near_ratio, std::vector<ExceptionPair>& out_pairs) {
  out_pairs.clear();
  if (nodes.empty()) return;
  const std::size_t ti = static_cast<std::size_t>(target);
  const double* t_min = geom.bmin[ti].data();
  const double* t_max = geom.bmax[ti].data();
  const double t_diam = geom.diameters[ti];
  const double prune_ratio = near_ratio * (1.0 + 1.0e-12);

  std::vector<int32_t> stack;
  stack.reserve(64);
  stack.push_back(0);
  while (!stack.empty()) {
    const int32_t idx = stack.back();
    stack.pop_back();
    const BvhNode& node = nodes[static_cast<std::size_t>(idx)];
    const double gap = box_gap_norm(t_min, t_max, node.bmin, node.bmax);
    const double max_scale = std::max(t_diam, node.max_diameter);
    if (gap > 0.0 && max_scale > 0.0 && (gap / max_scale) > prune_ratio) {
      continue;
    }
    if (node.left < 0) {
      for (int32_t i = node.start; i < node.start + node.count; ++i) {
        const int32_t source = face_order[static_cast<std::size_t>(i)];
        const int32_t cls = classify_surface_pair(target, source, geom, near_ratio);
        if (cls >= 0) {
          out_pairs.push_back({source, cls});
        }
      }
    } else {
      stack.push_back(node.right);
      stack.push_back(node.left);
    }
  }
  std::sort(out_pairs.begin(), out_pairs.end(),
            [](const ExceptionPair& a, const ExceptionPair& b) { return a.source < b.source; });
}

// Kernel evaluation helpers for real (double) and complex (std::complex<double>).
template <class Value>
struct KernelEvaluator;

template <>
struct KernelEvaluator<double> {
  int32_t kind = PHX_BEM_KERNEL_LAPLACE_SINGLE;
  double param = 0.0;

  static double magnitude(double v) noexcept { return std::abs(v); }
  static bool is_finite_val(double v) noexcept { return std::isfinite(v); }

  bool is_double_layer() const noexcept {
    return kind == PHX_BEM_KERNEL_LAPLACE_DOUBLE ||
           kind == PHX_BEM_KERNEL_MODIFIED_HELMHOLTZ_DOUBLE;
  }

  inline double eval(const Vec3& diff, double r, const Vec3& src_normal) const noexcept {
    switch (kind) {
      case PHX_BEM_KERNEL_LAPLACE_SINGLE:
        return kInvFourPi / r;
      case PHX_BEM_KERNEL_LAPLACE_DOUBLE: {
        const double dn = vec_dot(diff, src_normal);
        return (kInvFourPi * dn) / (r * r * r);
      }
      case PHX_BEM_KERNEL_MODIFIED_HELMHOLTZ_SINGLE:
        return (kInvFourPi * std::exp(-param * r)) / r;
      case PHX_BEM_KERNEL_MODIFIED_HELMHOLTZ_DOUBLE: {
        const double scaled = param * r;
        const double dn = vec_dot(diff, src_normal);
        return (kInvFourPi * std::exp(-scaled) * (1.0 + scaled) * dn) / (r * r * r);
      }
      default:
        return 0.0;
    }
  }
};

template <>
struct KernelEvaluator<std::complex<double>> {
  int32_t kind = PHX_BEM_KERNEL_HELMHOLTZ_SINGLE;
  double param = 0.0;

  static double magnitude(const std::complex<double>& v) noexcept {
    return std::hypot(v.real(), v.imag());
  }
  static bool is_finite_val(const std::complex<double>& v) noexcept {
    return std::isfinite(v.real()) && std::isfinite(v.imag());
  }

  bool is_double_layer() const noexcept { return kind == PHX_BEM_KERNEL_HELMHOLTZ_DOUBLE; }

  inline std::complex<double> eval(const Vec3& diff, double r,
                                   const Vec3& src_normal) const noexcept {
    const double scaled = param * r;
    const double c = std::cos(scaled);
    const double s = std::sin(scaled);
    if (kind == PHX_BEM_KERNEL_HELMHOLTZ_SINGLE) {
      const double inv = kInvFourPi / r;
      return {c * inv, s * inv};
    }
    // exp(i*k*r) * (1 - i*k*r) = (cos + kr*sin) + i*(sin - kr*cos)
    const double dn = vec_dot(diff, src_normal);
    const double inv = (kInvFourPi * dn) / (r * r * r);
    return {(c + scaled * s) * inv, (s - scaled * c) * inv};
  }
};

inline int32_t singular_failure_for_class(int32_t pair_class) noexcept {
  switch (pair_class) {
    case 0:
      return PHX_BEM_FAILURE_SINGULAR_POINT_COINCIDENT;
    case 1:
      return PHX_BEM_FAILURE_SINGULAR_POINT_SHARED_EDGE;
    case 2:
      return PHX_BEM_FAILURE_SINGULAR_POINT_SHARED_VERTEX;
    case 3:
      return PHX_BEM_FAILURE_SINGULAR_POINT_NEAR;
    default:
      return PHX_BEM_FAILURE_SINGULAR_POINT_REGULAR;
  }
}

inline int32_t tolerance_failure_for_class(int32_t pair_class) noexcept {
  switch (pair_class) {
    case 0:
      return PHX_BEM_FAILURE_TOLERANCE_COINCIDENT;
    case 1:
      return PHX_BEM_FAILURE_TOLERANCE_SHARED_EDGE;
    case 2:
      return PHX_BEM_FAILURE_TOLERANCE_SHARED_VERTEX;
    case 3:
      return PHX_BEM_FAILURE_NEAR_SUBDIVISION_DEPTH;
    default:
      return PHX_BEM_FAILURE_TOLERANCE_REGULAR;
  }
}

Triangle3 remap_triangle_vertex(const Triangle3& tri, int32_t local_vertex) noexcept {
  if (local_vertex == 1) return {{tri.v[1], tri.v[0], tri.v[2]}};
  if (local_vertex == 2) return {{tri.v[2], tri.v[1], tri.v[0]}};
  return tri;
}

Triangle3 remap_triangle_edge(const Triangle3& tri, int32_t first, int32_t second) noexcept {
  const int32_t third = 3 - first - second;
  return {{tri.v[first], tri.v[second], tri.v[third]}};
}

std::array<Triangle3, 4> subdivide_triangle(const Triangle3& t) noexcept {
  const Vec3 ab = vec_scale(vec_add(t.v[0], t.v[1]), 0.5);
  const Vec3 bc = vec_scale(vec_add(t.v[1], t.v[2]), 0.5);
  const Vec3 ca = vec_scale(vec_add(t.v[2], t.v[0]), 0.5);
  return {
      Triangle3{{t.v[0], ab, ca}},
      Triangle3{{ab, t.v[1], bc}},
      Triangle3{{ca, bc, t.v[2]}},
      Triangle3{{ab, bc, ca}},
  };
}

template <class Value>
bool eval_regular_pair_precomputed(const Vec3* test_pts, const Vec3* trial_pts,
                                   const RegularRule& rule, double jac_prod, const Vec3& src_normal,
                                   const KernelEvaluator<Value>& kernel, Value& out_val) noexcept {
  const std::size_t q = rule.w.size();
  Value total{};
  for (std::size_t i = 0; i < q; ++i) {
    const double wi = rule.w[i];
    const Vec3& tp = test_pts[i];
    Value row_sum{};
    for (std::size_t j = 0; j < q; ++j) {
      const Vec3 diff = vec_sub(tp, trial_pts[j]);
      const double r = vec_norm(diff);
      if (!(r > 0.0) || !std::isfinite(r)) {
        return false;
      }
      row_sum += rule.w[j] * kernel.eval(diff, r, src_normal);
    }
    total += wi * row_sum;
  }
  out_val = total * jac_prod;
  return KernelEvaluator<Value>::is_finite_val(out_val);
}

template <class Value>
bool eval_regular_pair_triangles(const Triangle3& test_tri, const Triangle3& trial_tri,
                                 const RegularRule& rule, const Vec3& src_normal,
                                 const KernelEvaluator<Value>& kernel,
                                 std::vector<Vec3>& test_scratch, std::vector<Vec3>& trial_scratch,
                                 Value& out_val) {
  const std::size_t q = rule.w.size();
  test_scratch.resize(q);
  trial_scratch.resize(q);
  const Vec3 te1 = vec_sub(test_tri.v[1], test_tri.v[0]);
  const Vec3 te2 = vec_sub(test_tri.v[2], test_tri.v[0]);
  const Vec3 se1 = vec_sub(trial_tri.v[1], trial_tri.v[0]);
  const Vec3 se2 = vec_sub(trial_tri.v[2], trial_tri.v[0]);
  for (std::size_t i = 0; i < q; ++i) {
    test_scratch[i] = map_triangle_point(test_tri.v[0], te1, te2, rule.u[i], rule.v[i]);
    trial_scratch[i] = map_triangle_point(trial_tri.v[0], se1, se2, rule.u[i], rule.v[i]);
  }
  const double jac_prod = triangle_jacobian(test_tri) * triangle_jacobian(trial_tri);
  return eval_regular_pair_precomputed(test_scratch.data(), trial_scratch.data(), rule, jac_prod,
                                       src_normal, kernel, out_val);
}

template <class Value>
bool eval_singular_pair(const Triangle3& test_tri, const Triangle3& trial_tri, double jac_prod,
                        const Vec3& src_normal, const DuffyRule& rule,
                        const KernelEvaluator<Value>& kernel, Value& out_val) noexcept {
  const Vec3 te1 = vec_sub(test_tri.v[1], test_tri.v[0]);
  const Vec3 te2 = vec_sub(test_tri.v[2], test_tri.v[0]);
  const Vec3 se1 = vec_sub(trial_tri.v[1], trial_tri.v[0]);
  const Vec3 se2 = vec_sub(trial_tri.v[2], trial_tri.v[0]);
  const std::size_t n = rule.weights.size();
  Value sum{};
  for (std::size_t i = 0; i < n; ++i) {
    const Vec3 tp = map_triangle_point(test_tri.v[0], te1, te2, rule.test_u[i], rule.test_v[i]);
    const Vec3 sp = map_triangle_point(trial_tri.v[0], se1, se2, rule.trial_u[i], rule.trial_v[i]);
    const Vec3 diff = vec_sub(tp, sp);
    const double r = vec_norm(diff);
    if (!(r > 0.0) || !std::isfinite(r)) {
      return false;
    }
    sum += rule.weights[i] * kernel.eval(diff, r, src_normal);
  }
  out_val = sum * jac_prod;
  return KernelEvaluator<Value>::is_finite_val(out_val);
}

template <class Value>
struct NearEvalOutput {
  Value value{};
  double error = 0.0;
  double threshold = 0.0;
  int64_t evaluations = 0;
  int32_t failure_code = PHX_BEM_FAILURE_NONE;
};

template <class Value>
NearEvalOutput<Value> eval_near_pair_recursive(const Triangle3& test_tri,
                                               const Triangle3& trial_tri, const Vec3& src_normal,
                                               const RegularRule& low_rule,
                                               const RegularRule& high_rule, int64_t evals_per_pair,
                                               int32_t max_depth, double abs_tol, double rel_tol,
                                               int32_t depth, const KernelEvaluator<Value>& kernel,
                                               std::vector<Vec3>& test_scratch,
                                               std::vector<Vec3>& trial_scratch) {
  NearEvalOutput<Value> out;
  Value low{};
  Value high{};
  if (!eval_regular_pair_triangles(test_tri, trial_tri, low_rule, src_normal, kernel, test_scratch,
                                   trial_scratch, low) ||
      !eval_regular_pair_triangles(test_tri, trial_tri, high_rule, src_normal, kernel, test_scratch,
                                   trial_scratch, high)) {
    out.failure_code = PHX_BEM_FAILURE_SINGULAR_POINT_NEAR;
    return out;
  }
  const double error = KernelEvaluator<Value>::magnitude(high - low);
  const double threshold = abs_tol + rel_tol * KernelEvaluator<Value>::magnitude(high);
  if (error <= threshold) {
    out.value = high;
    out.error = error;
    out.threshold = threshold;
    out.evaluations = evals_per_pair;
    return out;
  }
  if (depth >= max_depth) {
    out.failure_code = PHX_BEM_FAILURE_NEAR_SUBDIVISION_DEPTH;
    return out;
  }
  const bool split_test = triangle_diameter(test_tri) >= triangle_diameter(trial_tri);
  const std::array<Triangle3, 4> subs =
      split_test ? subdivide_triangle(test_tri) : subdivide_triangle(trial_tri);

  out.evaluations = evals_per_pair;
  for (int c = 0; c < 4; ++c) {
    const Triangle3& left = split_test ? subs[static_cast<std::size_t>(c)] : test_tri;
    const Triangle3& right = split_test ? trial_tri : subs[static_cast<std::size_t>(c)];
    const NearEvalOutput<Value> child = eval_near_pair_recursive(
        left, right, src_normal, low_rule, high_rule, evals_per_pair, max_depth, abs_tol * 0.25,
        rel_tol, depth + 1, kernel, test_scratch, trial_scratch);
    if (child.failure_code != PHX_BEM_FAILURE_NONE) {
      out.failure_code = child.failure_code;
      return out;
    }
    out.value += child.value;
    out.error += child.error;
    out.threshold += child.threshold;
    out.evaluations += child.evaluations;
  }
  return out;
}

template <class Value>
void store_value(std::vector<double>& buffer, std::size_t index, const Value& v) noexcept {
  if constexpr (std::is_same_v<Value, double>) {
    buffer[index] = v;
  } else {
    buffer[2 * index] = v.real();
    buffer[2 * index + 1] = v.imag();
  }
}

inline int32_t status_for_failure(int32_t failure_code) noexcept {
  switch (failure_code) {
    case PHX_BEM_FAILURE_NONE:
      return PHX_COMPUTE_OK;
    case PHX_BEM_FAILURE_EXCEPTION_CAPACITY:
    case PHX_BEM_FAILURE_PREPARATION_BYTES:
    case PHX_BEM_FAILURE_RESIDENT_BYTES:
      return PHX_COMPUTE_CAPACITY_EXCEEDED;
    case PHX_BEM_FAILURE_SINGULAR_POINT_COINCIDENT:
    case PHX_BEM_FAILURE_SINGULAR_POINT_SHARED_EDGE:
    case PHX_BEM_FAILURE_SINGULAR_POINT_SHARED_VERTEX:
    case PHX_BEM_FAILURE_SINGULAR_POINT_NEAR:
    case PHX_BEM_FAILURE_SINGULAR_POINT_REGULAR:
      return PHX_COMPUTE_DEGENERATE_INPUT;
    default:
      return PHX_COMPUTE_UNRESOLVED;
  }
}

template <class Value>
int32_t execute_bem_assembly(const FaceGeometry& geom,
                             const std::vector<std::vector<ExceptionPair>>& per_target,
                             const KernelEvaluator<Value>& kernel, int32_t regular_order,
                             int32_t singular_order, int32_t near_order, int32_t near_max_depth,
                             double abs_tol, double rel_tol, int32_t verify_regular_pairs,
                             int32_t parallelism, phx_bem_surface_pairs_summary& summary,
                             std::unique_ptr<phx_bem_surface_pairs_result>& result) {
  const int64_t face_count = static_cast<int64_t>(geom.triangles.size());
  const int64_t exc_count = summary.exception_count;
  const int32_t high_regular = regular_order + 2;
  const int32_t high_singular = singular_order + 2;
  const int32_t high_near = near_order + 2;

  const RegularRule reg_low = build_regular_rule(regular_order);
  const RegularRule reg_high = build_regular_rule(high_regular);
  const RegularRule near_low = build_regular_rule(near_order);
  const RegularRule near_high = build_regular_rule(high_near);

  const std::size_t q_low = reg_low.w.size();
  const std::size_t q_high = reg_high.w.size();
  const std::size_t fc = static_cast<std::size_t>(face_count);

  // Precompute mapped regular quadrature points for all faces once.
  std::vector<Vec3> mapped_low(fc * q_low);
  std::vector<Vec3> mapped_high;
  if (verify_regular_pairs != 0) {
    mapped_high.resize(fc * q_high);
  }
  result->regular_points.resize(fc * q_low * 3);
  result->regular_weights.resize(fc * q_low);

  const phx::compute::ParallelRequest req{kParallelChunkSize, static_cast<uint32_t>(parallelism)};
  const int32_t map_status = phx::compute::parallel_for(
      fc, req, [&](std::size_t begin, std::size_t end, phx::compute::ChunkContext&) {
        for (std::size_t f = begin; f < end; ++f) {
          const Triangle3& tri = geom.triangles[f];
          const Vec3 e1 = vec_sub(tri.v[1], tri.v[0]);
          const Vec3 e2 = vec_sub(tri.v[2], tri.v[0]);
          const double jac = geom.jacobians[f];
          Vec3* dst_low = mapped_low.data() + f * q_low;
          double* out_pts = result->regular_points.data() + f * q_low * 3;
          double* out_wts = result->regular_weights.data() + f * q_low;
          for (std::size_t q = 0; q < q_low; ++q) {
            const Vec3 p = map_triangle_point(tri.v[0], e1, e2, reg_low.u[q], reg_low.v[q]);
            dst_low[q] = p;
            out_pts[3 * q] = p.x;
            out_pts[3 * q + 1] = p.y;
            out_pts[3 * q + 2] = p.z;
            out_wts[q] = jac * reg_low.w[q];
          }
          if (verify_regular_pairs != 0) {
            Vec3* dst_high = mapped_high.data() + f * q_high;
            for (std::size_t q = 0; q < q_high; ++q) {
              dst_high[q] = map_triangle_point(tri.v[0], e1, e2, reg_high.u[q], reg_high.v[q]);
            }
          }
        }
      });
  if (map_status != PHX_COMPUTE_OK) return map_status;

  // Phase 1: Optional regular-pair quadrature error verification.
  if (verify_regular_pairs != 0 && summary.counts[4] > 0) {
    int64_t reg_low_4 = 0;
    int64_t reg_high_4 = 0;
    if (!checked_pow4_int64(regular_order, reg_low_4) ||
        !checked_pow4_int64(high_regular, reg_high_4)) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    const int64_t evals_per_reg = reg_low_4 + reg_high_4;
    const std::size_t num_chunks = (fc + kParallelChunkSize - 1) / kParallelChunkSize;
    struct RegChunkSummary {
      double max_err = 0.0;
      double max_tol = 0.0;
      int64_t evals = 0;
      int32_t failure_code = PHX_BEM_FAILURE_NONE;
    };
    std::vector<RegChunkSummary> chunk_summaries(num_chunks);

    const int32_t reg_status = phx::compute::parallel_for(
        fc, req, [&](std::size_t begin, std::size_t end, phx::compute::ChunkContext& ctx) {
          RegChunkSummary local;
          for (std::size_t t = begin; t < end; ++t) {
            const auto& exc_list = per_target[t];
            std::size_t exc_pos = 0;
            const Vec3* t_low = mapped_low.data() + t * q_low;
            const Vec3* t_high = mapped_high.data() + t * q_high;
            const double jac_t = geom.jacobians[t];
            for (std::size_t s = 0; s < fc; ++s) {
              while (exc_pos < exc_list.size() &&
                     static_cast<std::size_t>(exc_list[exc_pos].source) < s) {
                ++exc_pos;
              }
              if (exc_pos < exc_list.size() &&
                  static_cast<std::size_t>(exc_list[exc_pos].source) == s) {
                continue;
              }
              const double jac_prod = jac_t * geom.jacobians[s];
              Value low_v{};
              Value high_v{};
              if (!eval_regular_pair_precomputed(t_low, mapped_low.data() + s * q_low, reg_low,
                                                 jac_prod, geom.normals[s], kernel, low_v) ||
                  !eval_regular_pair_precomputed(t_high, mapped_high.data() + s * q_high, reg_high,
                                                 jac_prod, geom.normals[s], kernel, high_v)) {
                local.failure_code = PHX_BEM_FAILURE_SINGULAR_POINT_REGULAR;
                chunk_summaries[ctx.chunk_index] = local;
                return;
              }
              const double err = KernelEvaluator<Value>::magnitude(high_v - low_v);
              const double thr = abs_tol + rel_tol * KernelEvaluator<Value>::magnitude(high_v);
              if (err > thr) {
                local.failure_code = PHX_BEM_FAILURE_TOLERANCE_REGULAR;
                chunk_summaries[ctx.chunk_index] = local;
                return;
              }
              local.max_err = std::max(local.max_err, err);
              local.max_tol = std::max(local.max_tol, thr);
              local.evals += evals_per_reg;
            }
          }
          chunk_summaries[ctx.chunk_index] = local;
        });
    if (reg_status != PHX_COMPUTE_OK) return reg_status;

    for (const RegChunkSummary& cs : chunk_summaries) {
      if (cs.failure_code != PHX_BEM_FAILURE_NONE) {
        summary.failure_code = cs.failure_code;
        return status_for_failure(cs.failure_code);
      }
      summary.maximum_errors[4] = std::max(summary.maximum_errors[4], cs.max_err);
      summary.maximum_tolerances[4] = std::max(summary.maximum_tolerances[4], cs.max_tol);
      summary.evaluations[4] += cs.evals;
    }
  }

  // Phase 2: Precompute Duffy tables for present singular classes and integrate all exceptions.
  if (exc_count == 0) {
    return PHX_COMPUTE_OK;
  }

  DuffyRule duffy_low[3];
  DuffyRule duffy_high[3];
  for (int cls = 0; cls < 3; ++cls) {
    if (summary.counts[cls] > 0) {
      duffy_low[cls] = build_duffy_rule(singular_order, cls);
      duffy_high[cls] = build_duffy_rule(high_singular, cls);
    }
  }

  int64_t sing_low_4 = 0;
  int64_t sing_high_4 = 0;
  int64_t near_low_4 = 0;
  int64_t near_high_4 = 0;
  if (!checked_pow4_int64(singular_order, sing_low_4) ||
      !checked_pow4_int64(high_singular, sing_high_4) ||
      !checked_pow4_int64(near_order, near_low_4) || !checked_pow4_int64(high_near, near_high_4)) {
    return PHX_COMPUTE_INDEX_RANGE_ERROR;
  }
  const int64_t sing_evals_base = sing_low_4 + sing_high_4;
  const int64_t near_evals_base = near_low_4 + near_high_4;

  const std::size_t ec = static_cast<std::size_t>(exc_count);
  const std::size_t value_stride = std::is_same_v<Value, double> ? 1U : 2U;
  result->values.assign(ec * value_stride, 0.0);

  const std::size_t num_chunks = (ec + kParallelChunkSize - 1) / kParallelChunkSize;
  struct ExcChunkSummary {
    double max_err[4] = {0.0, 0.0, 0.0, 0.0};
    double max_tol[4] = {0.0, 0.0, 0.0, 0.0};
    int64_t evals[4] = {0, 0, 0, 0};
    int32_t failure_code = PHX_BEM_FAILURE_NONE;
  };
  std::vector<ExcChunkSummary> exc_chunks(num_chunks);

  const int32_t exc_status = phx::compute::parallel_for(
      ec, req, [&](std::size_t begin, std::size_t end, phx::compute::ChunkContext& ctx) {
        ExcChunkSummary local;
        std::vector<Vec3> test_scratch;
        std::vector<Vec3> trial_scratch;
        for (std::size_t idx = begin; idx < end; ++idx) {
          const int32_t target = result->targets[idx];
          const int32_t source = result->sources[idx];
          const int32_t pair_class = result->classes[idx];
          const std::size_t ti = static_cast<std::size_t>(target);
          const std::size_t si = static_cast<std::size_t>(source);
          const Vec3& src_normal = geom.normals[si];

          if (pair_class < 3) {
            const int64_t evals = sing_evals_base * duffy_region_count(pair_class);
            if (pair_class == 0 && kernel.is_double_layer()) {
              store_value(result->values, idx, Value{});
              local.max_tol[0] = std::max(local.max_tol[0], abs_tol);
              local.evals[0] += evals;
              continue;
            }
            Triangle3 test_tri = geom.triangles[ti];
            Triangle3 trial_tri = geom.triangles[si];
            if (pair_class == 0 && target != source) {
              // Align distinct faces that share all 3 vertices so coincident Duffy mapping matches.
              Triangle3 aligned{};
              for (int k = 0; k < 3; ++k) {
                const int32_t v = geom.faces[ti][static_cast<std::size_t>(k)];
                aligned.v[k] = test_tri.v[k];
                for (int b = 0; b < 3; ++b) {
                  if (geom.faces[si][static_cast<std::size_t>(b)] == v) {
                    aligned.v[k] = trial_tri.v[b];
                    break;
                  }
                }
              }
              trial_tri = aligned;
            } else if (pair_class == 1) {
              // Find the 2 shared global vertices in ascending order.
              int32_t shared[2] = {0, 0};
              int found = 0;
              for (int a = 0; a < 3; ++a) {
                const int32_t v = geom.faces[ti][static_cast<std::size_t>(a)];
                for (int b = 0; b < 3; ++b) {
                  if (v == geom.faces[si][static_cast<std::size_t>(b)]) {
                    if (found < 2) shared[found++] = v;
                    break;
                  }
                }
              }
              if (shared[0] > shared[1]) std::swap(shared[0], shared[1]);
              int32_t t_loc[2] = {0, 1};
              int32_t s_loc[2] = {0, 1};
              for (int k = 0; k < 2; ++k) {
                for (int a = 0; a < 3; ++a) {
                  if (geom.faces[ti][static_cast<std::size_t>(a)] == shared[k]) {
                    t_loc[k] = a;
                    break;
                  }
                }
                for (int b = 0; b < 3; ++b) {
                  if (geom.faces[si][static_cast<std::size_t>(b)] == shared[k]) {
                    s_loc[k] = b;
                    break;
                  }
                }
              }
              test_tri = remap_triangle_edge(test_tri, t_loc[0], t_loc[1]);
              trial_tri = remap_triangle_edge(trial_tri, s_loc[0], s_loc[1]);
            } else if (pair_class == 2) {
              int32_t t_loc = 0;
              int32_t s_loc = 0;
              bool matched = false;
              for (int a = 0; a < 3 && !matched; ++a) {
                for (int b = 0; b < 3; ++b) {
                  if (geom.faces[ti][static_cast<std::size_t>(a)] ==
                      geom.faces[si][static_cast<std::size_t>(b)]) {
                    t_loc = a;
                    s_loc = b;
                    matched = true;
                    break;
                  }
                }
              }
              test_tri = remap_triangle_vertex(test_tri, t_loc);
              trial_tri = remap_triangle_vertex(trial_tri, s_loc);
            }
            const double jac_prod = geom.jacobians[ti] * geom.jacobians[si];
            Value low_v{};
            Value high_v{};
            if (!eval_singular_pair(test_tri, trial_tri, jac_prod, src_normal,
                                    duffy_low[pair_class], kernel, low_v) ||
                !eval_singular_pair(test_tri, trial_tri, jac_prod, src_normal,
                                    duffy_high[pair_class], kernel, high_v)) {
              local.failure_code = singular_failure_for_class(pair_class);
              exc_chunks[ctx.chunk_index] = local;
              return;
            }
            const double err = KernelEvaluator<Value>::magnitude(high_v - low_v);
            const double thr = abs_tol + rel_tol * KernelEvaluator<Value>::magnitude(high_v);
            if (err > thr) {
              local.failure_code = tolerance_failure_for_class(pair_class);
              exc_chunks[ctx.chunk_index] = local;
              return;
            }
            store_value(result->values, idx, high_v);
            local.max_err[pair_class] = std::max(local.max_err[pair_class], err);
            local.max_tol[pair_class] = std::max(local.max_tol[pair_class], thr);
            local.evals[pair_class] += evals;
          } else {
            const NearEvalOutput<Value> near_out =
                eval_near_pair_recursive(geom.triangles[ti], geom.triangles[si], src_normal,
                                         near_low, near_high, near_evals_base, near_max_depth,
                                         abs_tol, rel_tol, 0, kernel, test_scratch, trial_scratch);
            if (near_out.failure_code != PHX_BEM_FAILURE_NONE) {
              local.failure_code = near_out.failure_code;
              exc_chunks[ctx.chunk_index] = local;
              return;
            }
            store_value(result->values, idx, near_out.value);
            local.max_err[3] = std::max(local.max_err[3], near_out.error);
            local.max_tol[3] = std::max(local.max_tol[3], near_out.threshold);
            local.evals[3] += near_out.evaluations;
          }
        }
        exc_chunks[ctx.chunk_index] = local;
      });
  if (exc_status != PHX_COMPUTE_OK) return exc_status;

  for (const ExcChunkSummary& cs : exc_chunks) {
    if (cs.failure_code != PHX_BEM_FAILURE_NONE) {
      summary.failure_code = cs.failure_code;
      return status_for_failure(cs.failure_code);
    }
    for (int cls = 0; cls < 4; ++cls) {
      summary.maximum_errors[cls] = std::max(summary.maximum_errors[cls], cs.max_err[cls]);
      summary.maximum_tolerances[cls] = std::max(summary.maximum_tolerances[cls], cs.max_tol[cls]);
      summary.evaluations[cls] += cs.evals[cls];
    }
  }
  return PHX_COMPUTE_OK;
}

}  // namespace

extern "C" {

PHX_COMPUTE_API int32_t phx_compute_bem_duffy_rule(int32_t order, int32_t adjacency,
                                                   int64_t capacity, int64_t* out_point_count,
                                                   double* out_test_points,
                                                   double* out_trial_points, double* out_weights) {
  return phx::compute::guarded([&]() -> int32_t {
    if (out_point_count == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (order < 1 || duffy_region_count(adjacency) == 0) return PHX_COMPUTE_INVALID_ARGUMENT;
    int64_t count = 0;
    if (!duffy_point_count_checked(order, adjacency, count) ||
        !phx::compute::addressable(count, 2, sizeof(double))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    *out_point_count = count;
    if (out_test_points == nullptr && out_trial_points == nullptr && out_weights == nullptr) {
      return PHX_COMPUTE_OK;
    }
    if (out_test_points == nullptr || out_trial_points == nullptr || out_weights == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (capacity < count) return PHX_COMPUTE_CAPACITY_EXCEEDED;
    const DuffyRule rule = build_duffy_rule(order, adjacency);
    const std::size_t n = static_cast<std::size_t>(count);
    for (std::size_t i = 0; i < n; ++i) {
      out_test_points[2 * i] = rule.test_u[i];
      out_test_points[2 * i + 1] = rule.test_v[i];
      out_trial_points[2 * i] = rule.trial_u[i];
      out_trial_points[2 * i + 1] = rule.trial_v[i];
      out_weights[i] = rule.weights[i];
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_bem_prepare_surface_pairs_3d(
    int64_t num_vertices, const double* vertices, int64_t num_faces, const int32_t* faces,
    int32_t kernel_kind, double kernel_parameter, int32_t regular_order, int32_t singular_order,
    int32_t near_order, double near_ratio, int32_t near_max_depth, double absolute_tolerance,
    double relative_tolerance, int64_t max_exception_pairs, int64_t max_preparation_workspace_bytes,
    int64_t max_resident_bytes, int32_t verify_regular_pairs, int32_t parallelism,
    phx_bem_surface_pairs_summary* out_summary, phx_bem_surface_pairs_result** out_result) {
  return phx::compute::guarded([&]() -> int32_t {
    if (out_summary == nullptr || out_result == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    *out_result = nullptr;
    *out_summary = phx_bem_surface_pairs_summary{};

    if (num_vertices < 0 || num_faces < 0 || parallelism <= 0 || regular_order < 1 ||
        singular_order < 1 || near_order < 1 || near_max_depth < 0 || max_exception_pairs < 0) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (kernel_kind < PHX_BEM_KERNEL_LAPLACE_SINGLE ||
        kernel_kind > PHX_BEM_KERNEL_HELMHOLTZ_DOUBLE) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!std::isfinite(kernel_parameter) || !std::isfinite(near_ratio) ||
        !std::isfinite(absolute_tolerance) || !std::isfinite(relative_tolerance)) {
      return PHX_COMPUTE_NONFINITE_INPUT;
    }
    if (near_ratio <= 0.0 || absolute_tolerance < 0.0 || relative_tolerance < 0.0) {
      return PHX_COMPUTE_RANGE_ERROR;
    }
    if (kernel_kind == PHX_BEM_KERNEL_LAPLACE_SINGLE ||
        kernel_kind == PHX_BEM_KERNEL_LAPLACE_DOUBLE) {
      if (kernel_parameter != 0.0) return PHX_COMPUTE_RANGE_ERROR;
    } else if (kernel_parameter <= 0.0) {
      return PHX_COMPUTE_RANGE_ERROR;
    }
    if ((num_vertices > 0 && vertices == nullptr) || (num_faces > 0 && faces == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_faces > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        num_vertices > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        regular_order > std::numeric_limits<int32_t>::max() - 2 ||
        singular_order > std::numeric_limits<int32_t>::max() - 2 ||
        near_order > std::numeric_limits<int32_t>::max() - 2 ||
        !phx::compute::addressable(num_vertices, 3, sizeof(double)) ||
        !phx::compute::addressable(num_faces, 3, sizeof(int32_t))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }

    const bool is_complex = (kernel_kind == PHX_BEM_KERNEL_HELMHOLTZ_SINGLE ||
                             kernel_kind == PHX_BEM_KERNEL_HELMHOLTZ_DOUBLE);
    out_summary->is_complex = is_complex ? 1 : 0;
    out_summary->regular_point_count =
        static_cast<int64_t>(regular_order) * static_cast<int64_t>(regular_order);

    // Pre-classification capacity and byte-budget checks (matching Python order).
    int64_t min_ws = 0;
    int64_t min_res = 0;
    if (!compute_byte_estimates(num_faces, num_faces, regular_order, singular_order, near_order,
                                is_complex, out_summary->class_workspace_bytes, min_ws, min_res)) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (num_faces > max_exception_pairs) {
      out_summary->failure_code = PHX_BEM_FAILURE_EXCEPTION_CAPACITY;
      return PHX_COMPUTE_CAPACITY_EXCEEDED;
    }
    if (max_preparation_workspace_bytes > 0 && min_ws > max_preparation_workspace_bytes) {
      out_summary->failure_code = PHX_BEM_FAILURE_PREPARATION_BYTES;
      return PHX_COMPUTE_CAPACITY_EXCEEDED;
    }
    if (max_resident_bytes > 0 && min_res > max_resident_bytes) {
      out_summary->failure_code = PHX_BEM_FAILURE_RESIDENT_BYTES;
      return PHX_COMPUTE_CAPACITY_EXCEEDED;
    }

    // Validate finite vertex coordinates even when num_faces == 0.
    const std::size_t nv = static_cast<std::size_t>(num_vertices);
    for (std::size_t i = 0; i < nv * 3; ++i) {
      if (!std::isfinite(vertices[i])) return PHX_COMPUTE_NONFINITE_INPUT;
    }

    if (num_faces == 0) {
      out_summary->preparation_workspace_bytes = min_ws;
      out_summary->resident_bytes = min_res;
      auto empty = std::make_unique<phx_bem_surface_pairs_result>();
      empty->regular_point_count = out_summary->regular_point_count;
      empty->is_complex = out_summary->is_complex;
      *out_result = empty.release();
      return PHX_COMPUTE_OK;
    }

    // Extract face geometry, bounding boxes, diameters, Jacobians, and unit normals.
    const std::size_t nf = static_cast<std::size_t>(num_faces);
    FaceGeometry geom;
    geom.triangles.resize(nf);
    geom.faces.resize(nf);
    geom.bmin.resize(nf);
    geom.bmax.resize(nf);
    geom.centroids.resize(nf);
    geom.diameters.resize(nf);
    geom.jacobians.resize(nf);
    geom.normals.resize(nf);

    for (std::size_t f = 0; f < nf; ++f) {
      const int32_t i0 = faces[3 * f];
      const int32_t i1 = faces[3 * f + 1];
      const int32_t i2 = faces[3 * f + 2];
      if (i0 < 0 || i1 < 0 || i2 < 0 || static_cast<int64_t>(i0) >= num_vertices ||
          static_cast<int64_t>(i1) >= num_vertices || static_cast<int64_t>(i2) >= num_vertices) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
      geom.faces[f] = {i0, i1, i2};
      Triangle3 tri{};
      const int32_t ids[3] = {i0, i1, i2};
      for (int k = 0; k < 3; ++k) {
        const std::size_t vi = static_cast<std::size_t>(ids[k]);
        tri.v[k] = {vertices[3 * vi], vertices[3 * vi + 1], vertices[3 * vi + 2]};
      }
      geom.triangles[f] = tri;
      geom.bmin[f] = {std::min({tri.v[0].x, tri.v[1].x, tri.v[2].x}),
                      std::min({tri.v[0].y, tri.v[1].y, tri.v[2].y}),
                      std::min({tri.v[0].z, tri.v[1].z, tri.v[2].z})};
      geom.bmax[f] = {std::max({tri.v[0].x, tri.v[1].x, tri.v[2].x}),
                      std::max({tri.v[0].y, tri.v[1].y, tri.v[2].y}),
                      std::max({tri.v[0].z, tri.v[1].z, tri.v[2].z})};
      geom.centroids[f] = {(tri.v[0].x + tri.v[1].x + tri.v[2].x) / 3.0,
                           (tri.v[0].y + tri.v[1].y + tri.v[2].y) / 3.0,
                           (tri.v[0].z + tri.v[1].z + tri.v[2].z) / 3.0};
      const double diam = triangle_diameter(tri);
      const double jac = triangle_jacobian(tri);
      if (!(diam > 0.0) || !(jac > 0.0) || !std::isfinite(diam) || !std::isfinite(jac)) {
        return PHX_COMPUTE_DEGENERATE_INPUT;
      }
      geom.diameters[f] = diam;
      geom.jacobians[f] = jac;
      geom.normals[f] = triangle_normal(tri, jac);
    }

    // Build BVH and classify all non-regular pairs per target in parallel.
    std::vector<int32_t> face_order(nf);
    std::iota(face_order.begin(), face_order.end(), 0);
    std::vector<BvhNode> bvh_nodes;
    bvh_nodes.reserve(2 * nf);
    build_bvh_recursive(geom, face_order, bvh_nodes, 0, static_cast<int32_t>(nf));

    std::vector<std::vector<ExceptionPair>> per_target(nf);
    const phx::compute::ParallelRequest req{kParallelChunkSize, static_cast<uint32_t>(parallelism)};
    const int32_t query_status = phx::compute::parallel_for(
        nf, req, [&](std::size_t begin, std::size_t end, phx::compute::ChunkContext&) {
          for (std::size_t t = begin; t < end; ++t) {
            query_bvh_exceptions(static_cast<int32_t>(t), geom, face_order, bvh_nodes, near_ratio,
                                 per_target[t]);
          }
        });
    if (query_status != PHX_COMPUTE_OK) return query_status;

    int64_t exception_count = 0;
    for (std::size_t t = 0; t < nf; ++t) {
      const int64_t add = static_cast<int64_t>(per_target[t].size());
      if (exception_count > max_exception_pairs - add) {
        out_summary->failure_code = PHX_BEM_FAILURE_EXCEPTION_CAPACITY;
        return PHX_COMPUTE_CAPACITY_EXCEEDED;
      }
      exception_count += add;
    }

    int64_t ws_bytes = 0;
    int64_t res_bytes = 0;
    if (!compute_byte_estimates(num_faces, exception_count, regular_order, singular_order,
                                near_order, is_complex, out_summary->class_workspace_bytes,
                                ws_bytes, res_bytes)) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (max_preparation_workspace_bytes > 0 && ws_bytes > max_preparation_workspace_bytes) {
      out_summary->failure_code = PHX_BEM_FAILURE_PREPARATION_BYTES;
      return PHX_COMPUTE_CAPACITY_EXCEEDED;
    }
    if (max_resident_bytes > 0 && res_bytes > max_resident_bytes) {
      out_summary->failure_code = PHX_BEM_FAILURE_RESIDENT_BYTES;
      return PHX_COMPUTE_CAPACITY_EXCEEDED;
    }

    const int64_t total_pairs = num_faces * num_faces;
    out_summary->exception_count = exception_count;
    out_summary->preparation_workspace_bytes = ws_bytes;
    out_summary->resident_bytes = res_bytes;
    out_summary->counts[4] = total_pairs - exception_count;

    auto result = std::make_unique<phx_bem_surface_pairs_result>();
    result->face_count = num_faces;
    result->exception_count = exception_count;
    result->regular_point_count = out_summary->regular_point_count;
    result->is_complex = out_summary->is_complex;

    const std::size_t ec = static_cast<std::size_t>(exception_count);
    result->exception_keys.resize(ec);
    result->targets.resize(ec);
    result->sources.resize(ec);
    result->classes.resize(ec);

    std::size_t write_pos = 0;
    for (std::size_t t = 0; t < nf; ++t) {
      const int32_t ti = static_cast<int32_t>(t);
      const int64_t key_base = static_cast<int64_t>(ti) * num_faces;
      for (const ExceptionPair& ep : per_target[t]) {
        result->exception_keys[write_pos] = key_base + static_cast<int64_t>(ep.source);
        result->targets[write_pos] = ti;
        result->sources[write_pos] = ep.source;
        result->classes[write_pos] = ep.pair_class;
        ++out_summary->counts[ep.pair_class];
        ++write_pos;
      }
    }

    int32_t eval_status = PHX_COMPUTE_OK;
    if (is_complex) {
      const KernelEvaluator<std::complex<double>> kernel{kernel_kind, kernel_parameter};
      eval_status =
          execute_bem_assembly(geom, per_target, kernel, regular_order, singular_order, near_order,
                               near_max_depth, absolute_tolerance, relative_tolerance,
                               verify_regular_pairs, parallelism, *out_summary, result);
    } else {
      const KernelEvaluator<double> kernel{kernel_kind, kernel_parameter};
      eval_status =
          execute_bem_assembly(geom, per_target, kernel, regular_order, singular_order, near_order,
                               near_max_depth, absolute_tolerance, relative_tolerance,
                               verify_regular_pairs, parallelism, *out_summary, result);
    }
    if (eval_status != PHX_COMPUTE_OK) {
      return eval_status;
    }

    *out_result = result.release();
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_bem_surface_pairs_copy(
    const phx_bem_surface_pairs_result* result, int64_t* out_exception_keys, int32_t* out_targets,
    int32_t* out_sources, int32_t* out_classes, double* out_values, double* out_regular_points,
    double* out_regular_weights) {
  return phx::compute::guarded([&]() -> int32_t {
    if (result == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (out_exception_keys != nullptr) {
      phx::compute::copy_output_bank(result->exception_keys, out_exception_keys);
    }
    if (out_targets != nullptr) {
      phx::compute::copy_output_bank(result->targets, out_targets);
    }
    if (out_sources != nullptr) {
      phx::compute::copy_output_bank(result->sources, out_sources);
    }
    if (out_classes != nullptr) {
      phx::compute::copy_output_bank(result->classes, out_classes);
    }
    if (out_values != nullptr) {
      phx::compute::copy_output_bank(result->values, out_values);
    }
    if (out_regular_points != nullptr) {
      phx::compute::copy_output_bank(result->regular_points, out_regular_points);
    }
    if (out_regular_weights != nullptr) {
      phx::compute::copy_output_bank(result->regular_weights, out_regular_weights);
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API void phx_compute_bem_surface_pairs_free(phx_bem_surface_pairs_result* result) {
  delete result;
}

}  // extern "C"
