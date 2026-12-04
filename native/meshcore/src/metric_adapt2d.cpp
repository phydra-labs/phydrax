// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Wave 2A-4: Anisotropic 2D metric adaptation, UV pullback, 2D source location,
// surface physical-angle flips, and mixed-adaptation template closure.
#include "metric_adapt2d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <numeric>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "angle.hpp"
#include "deterministic_float.hpp"
#include "flat_hash.hpp"
#include "predicates.hpp"

namespace phx::mc::metric2d {

namespace {

constexpr double kEps = std::numeric_limits<double>::epsilon();
constexpr double kDefaultLower = 0x1.6a09e667f3bccp-1;  // 1 / sqrt(2)
constexpr double kDefaultUpper = 0x1.6a09e667f3bcdp+0;  // sqrt(2)
constexpr double kFlipImprovement = 1.0e-6;
constexpr double kDeviationQuantum = 0x1p-20;
constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;

inline uint64_t pack_edge_key(int64_t a, int64_t b) noexcept {
  const uint32_t lo = static_cast<uint32_t>(a < b ? a : b);
  const uint32_t hi = static_cast<uint32_t>(a < b ? b : a);
  return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
}

inline int64_t deviation_code(double length) noexcept {
  if (!(length > 0.0) || !std::isfinite(length)) {
    return std::numeric_limits<int64_t>::max();
  }
  const double dev = std::fabs(deterministic::log(length));
  if (!std::isfinite(dev)) return std::numeric_limits<int64_t>::max();
  return static_cast<int64_t>(std::floor(dev / kDeviationQuantum));
}

inline double triangle_min_angle_3d_deg(const double* p0, const double* p1,
                                        const double* p2) noexcept {
  const double pts[3][3] = {{p0[0], p0[1], p0[2]}, {p1[0], p1[1], p1[2]}, {p2[0], p2[1], p2[2]}};
  double min_angle = std::numeric_limits<double>::infinity();
  for (int c = 0; c < 3; ++c) {
    const int n1 = (c + 1) % 3;
    const int n2 = (c + 2) % 3;
    const double e1[3] = {pts[n1][0] - pts[c][0], pts[n1][1] - pts[c][1], pts[n1][2] - pts[c][2]};
    const double e2[3] = {pts[n2][0] - pts[c][0], pts[n2][1] - pts[c][1], pts[n2][2] - pts[c][2]};
    const double cx = e1[1] * e2[2] - e1[2] * e2[1];
    const double cy = e1[2] * e2[0] - e1[0] * e2[2];
    const double cz = e1[0] * e2[1] - e1[1] * e2[0];
    const double across = std::sqrt((cx * cx + cy * cy) + cz * cz);
    const double along = (e1[0] * e2[0] + e1[1] * e2[1]) + e1[2] * e2[2];
    const double ang = angle::between(across, along);
    if (!std::isfinite(ang)) return 0.0;
    if (ang < min_angle) min_angle = ang;
  }
  return min_angle * kRadToDeg;
}

struct Grid2D {
  double lo[2]{0.0, 0.0};
  double scale[2]{0.0, 0.0};
  int64_t n[2]{1, 1};
  std::vector<int64_t> offsets;
  std::vector<int64_t> items;

  void build(const std::vector<std::array<double, 4>>& boxes) {
    const int64_t count = static_cast<int64_t>(boxes.size());
    if (count == 0) {
      offsets.assign(2, 0);
      items.clear();
      return;
    }
    double gmin[2] = {std::numeric_limits<double>::infinity(),
                      std::numeric_limits<double>::infinity()};
    double gmax[2] = {-std::numeric_limits<double>::infinity(),
                      -std::numeric_limits<double>::infinity()};
    for (const auto& b : boxes) {
      gmin[0] = std::min(gmin[0], b[0]);
      gmin[1] = std::min(gmin[1], b[1]);
      gmax[0] = std::max(gmax[0], b[2]);
      gmax[1] = std::max(gmax[1], b[3]);
    }
    lo[0] = gmin[0];
    lo[1] = gmin[1];
    const double ext[2] = {gmax[0] - gmin[0], gmax[1] - gmin[1]};
    double area = 1.0;
    int dims = 0;
    for (int a = 0; a < 2; ++a) {
      if (ext[a] > 0.0 && std::isfinite(ext[a])) {
        area *= ext[a];
        ++dims;
      }
    }
    const double side = dims == 0 ? 1.0
                                  : (dims == 2 ? std::sqrt(area / static_cast<double>(count))
                                               : area / static_cast<double>(count));
    for (int a = 0; a < 2; ++a) {
      n[a] = 1;
      if (ext[a] > 0.0 && side > 0.0 && std::isfinite(ext[a] / side)) {
        n[a] = static_cast<int64_t>(std::clamp(std::ceil(ext[a] / side), 1.0, 4096.0));
      }
    }
    while (n[0] * n[1] > 4 * count + 64) {
      if (n[0] >= n[1] && n[0] > 1) {
        n[0] /= 2;
      } else if (n[1] > 1) {
        n[1] /= 2;
      } else {
        break;
      }
    }
    for (int a = 0; a < 2; ++a) {
      scale[a] = n[a] > 1 ? static_cast<double>(n[a]) / ext[a] : 0.0;
    }
    const int64_t total = n[0] * n[1];
    offsets.assign(static_cast<size_t>(total + 1), 0);
    for (const auto& b : boxes) {
      const int64_t i0 = coord(0, b[0]);
      const int64_t i1 = coord(0, b[2]);
      const int64_t j0 = coord(1, b[1]);
      const int64_t j1 = coord(1, b[3]);
      for (int64_t j = j0; j <= j1; ++j) {
        for (int64_t i = i0; i <= i1; ++i) {
          ++offsets[static_cast<size_t>(j * n[0] + i + 1)];
        }
      }
    }
    for (int64_t bin = 0; bin < total; ++bin) {
      offsets[static_cast<size_t>(bin + 1)] += offsets[static_cast<size_t>(bin)];
    }
    items.resize(static_cast<size_t>(offsets[static_cast<size_t>(total)]));
    std::vector<int64_t> cursor(offsets.begin(), offsets.end() - 1);
    for (int64_t idx = 0; idx < count; ++idx) {
      const auto& b = boxes[static_cast<size_t>(idx)];
      const int64_t i0 = coord(0, b[0]);
      const int64_t i1 = coord(0, b[2]);
      const int64_t j0 = coord(1, b[1]);
      const int64_t j1 = coord(1, b[3]);
      for (int64_t j = j0; j <= j1; ++j) {
        for (int64_t i = i0; i <= i1; ++i) {
          const int64_t bin = j * n[0] + i;
          items[static_cast<size_t>(cursor[static_cast<size_t>(bin)]++)] = idx;
        }
      }
    }
  }

  int64_t coord(int axis, double x) const noexcept {
    const double t = (x - lo[axis]) * scale[axis];
    if (!(t > 0.0)) return 0;
    if (t >= static_cast<double>(n[axis])) return n[axis] - 1;
    return static_cast<int64_t>(t);
  }
};

}  // namespace

bool symmetric_eigen2(const double* m, Eigen2& out) noexcept {
  const double a0 = m[0];
  const double b0 = 0.5 * (m[1] + m[2]);
  const double c0 = m[3];
  if (!std::isfinite(a0) || !std::isfinite(b0) || !std::isfinite(c0)) return false;
  const double peak = std::max({std::fabs(a0), std::fabs(b0), std::fabs(c0)});
  if (peak == 0.0) {
    out.values[0] = 0.0;
    out.values[1] = 0.0;
    out.c = 1.0;
    out.s = 0.0;
    return true;
  }
  int exponent = 0;
  std::frexp(peak, &exponent);
  const double inv_scale = std::ldexp(1.0, -exponent);
  const double a = a0 * inv_scale;
  const double b = b0 * inv_scale;
  const double c = c0 * inv_scale;

  double cos_v = 1.0;
  double sin_v = 0.0;
  double l0 = a;
  double l1 = c;
  if (b != 0.0) {
    const double tau = (c - a) / (2.0 * b);
    const double t = tau >= 0.0 ? 1.0 / (tau + std::sqrt(1.0 + tau * tau))
                                : -1.0 / (-tau + std::sqrt(1.0 + tau * tau));
    cos_v = 1.0 / std::sqrt(1.0 + t * t);
    sin_v = t * cos_v;
    l0 = a - t * b;
    l1 = c + t * b;
  }
  l0 = std::ldexp(l0, exponent);
  l1 = std::ldexp(l1, exponent);
  if (!std::isfinite(l0) || !std::isfinite(l1)) return false;
  if (l0 <= l1) {
    out.values[0] = l0;
    out.values[1] = l1;
    out.c = cos_v;
    out.s = sin_v;
  } else {
    out.values[0] = l1;
    out.values[1] = l0;
    out.c = -sin_v;
    out.s = cos_v;
  }
  return true;
}

bool log2d(const double* m, double* out) noexcept {
  Eigen2 eig{};
  if (!symmetric_eigen2(m, eig)) return false;
  if (!(eig.values[0] > 0.0) || !(eig.values[1] > 0.0)) return false;
  const double l0 = deterministic::log(eig.values[0]);
  const double l1 = deterministic::log(eig.values[1]);
  if (!std::isfinite(l0) || !std::isfinite(l1)) return false;
  const double c = eig.c;
  const double s = eig.s;
  // Eigenvectors are v0 = (c, -s) and v1 = (s, c).
  const double r00 = (c * c) * l0 + (s * s) * l1;
  const double r01 = (-c * s) * l0 + (s * c) * l1;
  const double r11 = (s * s) * l0 + (c * c) * l1;
  if (!std::isfinite(r00) || !std::isfinite(r01) || !std::isfinite(r11)) return false;
  out[0] = r00;
  out[1] = r01;
  out[2] = r01;
  out[3] = r11;
  return true;
}

bool exp2d(const double* l, double* out) noexcept {
  Eigen2 eig{};
  if (!symmetric_eigen2(l, eig)) return false;
  const double e0 = deterministic::exp(eig.values[0]);
  const double e1 = deterministic::exp(eig.values[1]);
  if (!std::isfinite(e0) || !std::isfinite(e1) || !(e0 > 0.0) || !(e1 > 0.0)) return false;
  const double c = eig.c;
  const double s = eig.s;
  const double r00 = (c * c) * e0 + (s * s) * e1;
  const double r01 = (-c * s) * e0 + (s * c) * e1;
  const double r11 = (s * s) * e0 + (c * c) * e1;
  if (!std::isfinite(r00) || !std::isfinite(r01) || !std::isfinite(r11)) return false;
  out[0] = r00;
  out[1] = r01;
  out[2] = r01;
  out[3] = r11;
  return true;
}

double edge_length_2d(const double* p, const double* q, const double* mp,
                      const double* mq) noexcept {
  const double dx = q[0] - p[0];
  const double dy = q[1] - p[1];
  const double qp = dx * (mp[0] * dx + mp[1] * dy) + dy * (mp[2] * dx + mp[3] * dy);
  const double qq = dx * (mq[0] * dx + mq[1] * dy) + dy * (mq[2] * dx + mq[3] * dy);
  if (!(qp >= 0.0) || !(qq >= 0.0) || !std::isfinite(qp) || !std::isfinite(qq)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  const double a = std::sqrt(qp);
  const double b = std::sqrt(qq);
  if (a == 0.0 || b == 0.0) return 0.5 * (a + b);
  const double ratio = b / a;
  if (std::fabs(ratio - 1.0) <= 1.0e-6) return 0.5 * (a + b);
  const double denom = deterministic::log(a / b);
  if (denom == 0.0 || !std::isfinite(denom)) return 0.5 * (a + b);
  return (a - b) / denom;
}

bool log_euclidean_mean_2d(int64_t width, const double* tensors, const double* weights,
                           double* out) noexcept {
  if (width <= 0) return false;
  bool identical = true;
  for (int64_t k = 1; k < width; ++k) {
    const double* t = tensors + 4 * k;
    if (t[0] != tensors[0] || t[1] != tensors[1] || t[2] != tensors[2] || t[3] != tensors[3]) {
      identical = false;
      break;
    }
  }
  if (identical) {
    double check[4];
    if (!log2d(tensors, check)) return false;
    out[0] = tensors[0];
    out[1] = tensors[1];
    out[2] = tensors[2];
    out[3] = tensors[3];
    return true;
  }
  double acc[4] = {0.0, 0.0, 0.0, 0.0};
  for (int64_t k = 0; k < width; ++k) {
    const double w = weights[k];
    if (!std::isfinite(w)) return false;
    double lm[4];
    if (!log2d(tensors + 4 * k, lm)) return false;
    if (w != 0.0) {
      acc[0] += w * lm[0];
      acc[1] += w * lm[1];
      acc[2] += w * lm[2];
      acc[3] += w * lm[3];
    }
  }
  return exp2d(acc, out);
}

void pullback_2d(const double* jac, const double* phys_m, double* out_m,
                 uint8_t* out_valid) noexcept {
  // jac is (3, 2) row-major; phys_m is (3, 3) row-major.
  // Compute MJ = phys_m * jac (3, 2).
  double mj[3][2];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 2; ++j) {
      mj[i][j] = (phys_m[3 * i + 0] * jac[2 * 0 + j] + phys_m[3 * i + 1] * jac[2 * 1 + j]) +
                 phys_m[3 * i + 2] * jac[2 * 2 + j];
    }
  }
  double val[4];
  for (int a = 0; a < 2; ++a) {
    for (int b = 0; b < 2; ++b) {
      val[2 * a + b] =
          (jac[2 * 0 + a] * mj[0][b] + jac[2 * 1 + a] * mj[1][b]) + jac[2 * 2 + a] * mj[2][b];
    }
  }
  out_m[0] = val[0];
  const double off = 0.5 * (val[1] + val[2]);
  out_m[1] = off;
  out_m[2] = off;
  out_m[3] = val[3];
  if (out_valid != nullptr) {
    Eigen2 eig{};
    bool ok = symmetric_eigen2(out_m, eig);
    if (ok) {
      const double scale = std::max(std::fabs(eig.values[0]), std::fabs(eig.values[1]));
      const double tol = 64.0 * kEps * std::max(1.0, scale);
      ok = eig.values[0] > tol && std::fabs(val[1] - val[2]) <= tol;
    }
    *out_valid = ok ? uint8_t{1} : uint8_t{0};
  }
}

double triangle_quality_2d(double l0, double l1, double l2) noexcept {
  double s[3] = {l0, l1, l2};
  if (s[0] > s[1]) std::swap(s[0], s[1]);
  if (s[1] > s[2]) std::swap(s[1], s[2]);
  if (s[0] > s[1]) std::swap(s[0], s[1]);
  const double a = s[0];
  const double b = s[1];
  const double c = s[2];
  const double denom = (a * a + b * b) + c * c;
  if (!(denom > 0.0) || !std::isfinite(denom)) return 0.0;
  const double prod = (a + b + c) * (b + c - a) * (a + c - b) * (a + b - c);
  if (!(prod > 0.0)) return 0.0;
  return std::sqrt(3.0) * std::sqrt(prod) / denom;
}

int32_t locate_2d(int64_t source_vertex_count, const double* source_points,
                  int64_t source_cell_count, const int64_t* source_cells,
                  const int64_t* source_cell_ids, int64_t query_count, const double* query_points,
                  double tolerance, int64_t* out_cells, double* out_weights, uint8_t* out_located) {
  (void)source_vertex_count;
  if (query_count == 0) return PHX_MC_OK;
  if (source_cell_count == 0) {
    for (int64_t q = 0; q < query_count; ++q) {
      out_cells[q] = -1;
      out_weights[3 * q + 0] = 0.0;
      out_weights[3 * q + 1] = 0.0;
      out_weights[3 * q + 2] = 0.0;
      out_located[q] = 0;
    }
    return PHX_MC_OK;
  }

  // Build cell AABBs padded by relative tolerance matching _host_boxes_overlap.
  std::vector<std::array<double, 4>> raw_boxes(static_cast<size_t>(source_cell_count));
  std::vector<std::array<double, 4>> padded_boxes(static_cast<size_t>(source_cell_count));
  for (int64_t c = 0; c < source_cell_count; ++c) {
    const double* p0 = source_points + 2 * source_cells[3 * c + 0];
    const double* p1 = source_points + 2 * source_cells[3 * c + 1];
    const double* p2 = source_points + 2 * source_cells[3 * c + 2];
    const double xmin = std::min({p0[0], p1[0], p2[0]});
    const double ymin = std::min({p0[1], p1[1], p2[1]});
    const double xmax = std::max({p0[0], p1[0], p2[0]});
    const double ymax = std::max({p0[1], p1[1], p2[1]});
    raw_boxes[static_cast<size_t>(c)] = {xmin, ymin, xmax, ymax};
    const double px = tolerance * std::max({1.0, std::fabs(xmin), std::fabs(xmax)});
    const double py = tolerance * std::max({1.0, std::fabs(ymin), std::fabs(ymax)});
    padded_boxes[static_cast<size_t>(c)] = {xmin - px, ymin - py, xmax + px, ymax + py};
  }

  Grid2D grid;
  grid.build(padded_boxes);

  for (int64_t q = 0; q < query_count; ++q) {
    const double* pt = query_points + 2 * q;
    const int64_t bin = grid.coord(1, pt[1]) * grid.n[0] + grid.coord(0, pt[0]);
    const int64_t begin = grid.offsets[static_cast<size_t>(bin)];
    const int64_t end = grid.offsets[static_cast<size_t>(bin + 1)];

    int64_t best_cell = -1;
    int best_grade = 3;
    double best_violation = std::numeric_limits<double>::infinity();
    int64_t best_id = std::numeric_limits<int64_t>::max();
    double best_w[3] = {0.0, 0.0, 0.0};

    for (int64_t k = begin; k < end; ++k) {
      const int64_t cell = grid.items[static_cast<size_t>(k)];
      const auto& rb = raw_boxes[static_cast<size_t>(cell)];
      // Exact relative overlap check matching _host_boxes_overlap.
      const double scale_x = std::max({1.0, std::fabs(rb[0]), std::fabs(rb[2]), std::fabs(pt[0])});
      const double scale_y = std::max({1.0, std::fabs(rb[1]), std::fabs(rb[3]), std::fabs(pt[1])});
      const double pad_x = tolerance * scale_x;
      const double pad_y = tolerance * scale_y;
      if (pt[0] < rb[0] - pad_x || pt[0] > rb[2] + pad_x || pt[1] < rb[1] - pad_y ||
          pt[1] > rb[3] + pad_y) {
        continue;
      }

      const double* a = source_points + 2 * source_cells[3 * cell + 0];
      const double* b = source_points + 2 * source_cells[3 * cell + 1];
      const double* c = source_points + 2 * source_cells[3 * cell + 2];
      const int s0 = orient2d_filtered(b, c, pt);
      const int s1 = orient2d_filtered(c, a, pt);
      const int s2 = orient2d_filtered(a, b, pt);
      const bool contained = (s0 >= 0 && s1 >= 0 && s2 >= 0);
      const int grade = contained ? 0 : 2;

      const double denom = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
      if (denom == 0.0 || !std::isfinite(denom)) continue;
      const double w0 = ((b[0] - pt[0]) * (c[1] - pt[1]) - (b[1] - pt[1]) * (c[0] - pt[0])) / denom;
      const double w1 = ((c[0] - pt[0]) * (a[1] - pt[1]) - (c[1] - pt[1]) * (a[0] - pt[0])) / denom;
      const double w2 = ((a[0] - pt[0]) * (b[1] - pt[1]) - (a[1] - pt[1]) * (b[0] - pt[0])) / denom;
      const double violation = grade == 0 ? 0.0 : -std::min({w0, w1, w2});
      const int64_t cid = source_cell_ids[cell];

      const bool better = (best_cell < 0) || (grade < best_grade) ||
                          (grade == best_grade && (violation < best_violation ||
                                                   (violation == best_violation && cid < best_id)));
      if (better) {
        best_cell = cell;
        best_grade = grade;
        best_violation = violation;
        best_id = cid;
        best_w[0] = (s0 == 0) ? 0.0 : std::max(0.0, w0);
        best_w[1] = (s1 == 0) ? 0.0 : std::max(0.0, w1);
        best_w[2] = (s2 == 0) ? 0.0 : std::max(0.0, w2);
      }
    }

    if (best_cell < 0) {
      out_cells[q] = -1;
      out_weights[3 * q + 0] = 0.0;
      out_weights[3 * q + 1] = 0.0;
      out_weights[3 * q + 2] = 0.0;
      out_located[q] = 0;
    } else {
      const double sum = (best_w[0] + best_w[1]) + best_w[2];
      if (sum > 0.0 && std::isfinite(sum)) {
        out_weights[3 * q + 0] = best_w[0] / sum;
        out_weights[3 * q + 1] = best_w[1] / sum;
        out_weights[3 * q + 2] = best_w[2] / sum;
      } else {
        out_weights[3 * q + 0] = 1.0 / 3.0;
        out_weights[3 * q + 1] = 1.0 / 3.0;
        out_weights[3 * q + 2] = 1.0 / 3.0;
      }
      out_cells[q] = best_cell;
      out_located[q] = 1;
    }
  }
  return PHX_MC_OK;
}

int32_t surface_physical_angle_flips(int64_t vertex_count, const double* uv_points,
                                     const double* physical_points, int64_t tri_count,
                                     int64_t* triangles, int64_t protected_edge_count,
                                     const int64_t* protected_edges, const int64_t* cell_roots,
                                     const uint8_t* locked_vertices, double minimum_angle_degrees,
                                     double angle_gain_degrees, int64_t* out_flips) {
  (void)vertex_count;
  if (out_flips != nullptr) *out_flips = 0;
  if (tri_count <= 1) return PHX_MC_OK;

  const int chart_sign = orient2d_filtered(
      uv_points + 2 * triangles[0], uv_points + 2 * triangles[1], uv_points + 2 * triangles[2]);
  if (chart_sign == 0) return PHX_MC_DEGENERATE_INPUT;

  std::unordered_set<uint64_t> prot;
  prot.reserve(static_cast<size_t>(protected_edge_count) * 2 + 1);
  for (int64_t e = 0; e < protected_edge_count; ++e) {
    prot.insert(pack_edge_key(protected_edges[2 * e], protected_edges[2 * e + 1]));
  }

  std::vector<double> cell_angles(static_cast<size_t>(tri_count));
  for (int64_t t = 0; t < tri_count; ++t) {
    cell_angles[static_cast<size_t>(t)] = triangle_min_angle_3d_deg(
        physical_points + 3 * triangles[3 * t + 0], physical_points + 3 * triangles[3 * t + 1],
        physical_points + 3 * triangles[3 * t + 2]);
  }

  struct EdgeEntry {
    uint64_t key;
    int64_t u;
    int64_t v;
    int64_t c0;
    int64_t c1;
    int count;
  };

  int64_t total_flips = 0;
  std::vector<uint8_t> touched(static_cast<size_t>(tri_count), 0);
  const int64_t max_passes = std::max<int64_t>(64, tri_count * 4);

  for (int64_t pass = 0; pass < max_passes; ++pass) {
    std::unordered_map<uint64_t, EdgeEntry> edge_map;
    edge_map.reserve(static_cast<size_t>(tri_count) * 2);
    for (int64_t t = 0; t < tri_count; ++t) {
      const int64_t* tri = triangles + 3 * t;
      for (int k = 0; k < 3; ++k) {
        const int64_t a = tri[k];
        const int64_t b = tri[(k + 1) % 3];
        const uint64_t key = pack_edge_key(a, b);
        auto it = edge_map.find(key);
        if (it == edge_map.end()) {
          edge_map.emplace(key, EdgeEntry{key, std::min(a, b), std::max(a, b), t, -1, 1});
        } else {
          if (it->second.count == 1) it->second.c1 = t;
          ++it->second.count;
        }
      }
    }

    std::vector<EdgeEntry> ordered;
    ordered.reserve(edge_map.size());
    for (const auto& kv : edge_map) {
      if (kv.second.count == 2 && prot.find(kv.first) == prot.end()) {
        ordered.push_back(kv.second);
      }
    }
    std::sort(ordered.begin(), ordered.end(), [](const EdgeEntry& lhs, const EdgeEntry& rhs) {
      return lhs.u != rhs.u ? lhs.u < rhs.u : lhs.v < rhs.v;
    });

    std::fill(touched.begin(), touched.end(), uint8_t{0});
    int64_t pass_flips = 0;
    for (const EdgeEntry& e : ordered) {
      const int64_t c0 = e.c0;
      const int64_t c1 = e.c1;
      if (touched[static_cast<size_t>(c0)] || touched[static_cast<size_t>(c1)]) continue;
      const double old_min =
          std::min(cell_angles[static_cast<size_t>(c0)], cell_angles[static_cast<size_t>(c1)]);
      if (old_min >= minimum_angle_degrees) continue;
      if (cell_roots != nullptr && (cell_roots[c0] < 0 || cell_roots[c0] != cell_roots[c1])) {
        continue;
      }

      const int64_t* t0 = triangles + 3 * c0;
      const int64_t* t1 = triangles + 3 * c1;
      int start0 = -1;
      for (int k = 0; k < 3; ++k) {
        if (t0[k] != e.u && t0[k] != e.v) {
          start0 = k;
          break;
        }
      }
      int start1 = -1;
      for (int k = 0; k < 3; ++k) {
        if (t1[k] != e.u && t1[k] != e.v) {
          start1 = k;
          break;
        }
      }
      if (start0 < 0 || start1 < 0) continue;
      const int64_t apex = t0[start0];
      const int64_t left = t0[(start0 + 1) % 3];
      const int64_t right = t0[(start0 + 2) % 3];
      const int64_t opp = t1[start1];
      if (apex == opp) continue;
      if (locked_vertices != nullptr && (locked_vertices[apex] || locked_vertices[opp] ||
                                         locked_vertices[left] || locked_vertices[right])) {
        continue;
      }

      const int o0 =
          orient2d_filtered(uv_points + 2 * apex, uv_points + 2 * left, uv_points + 2 * opp);
      const int o1 =
          orient2d_filtered(uv_points + 2 * apex, uv_points + 2 * opp, uv_points + 2 * right);
      if (chart_sign * o0 <= 0 || chart_sign * o1 <= 0) continue;

      const double ang0 = triangle_min_angle_3d_deg(
          physical_points + 3 * apex, physical_points + 3 * left, physical_points + 3 * opp);
      const double ang1 = triangle_min_angle_3d_deg(
          physical_points + 3 * apex, physical_points + 3 * opp, physical_points + 3 * right);
      if (std::min(ang0, ang1) <= old_min + angle_gain_degrees) continue;

      triangles[3 * c0 + 0] = apex;
      triangles[3 * c0 + 1] = left;
      triangles[3 * c0 + 2] = opp;
      triangles[3 * c1 + 0] = apex;
      triangles[3 * c1 + 1] = opp;
      triangles[3 * c1 + 2] = right;
      cell_angles[static_cast<size_t>(c0)] = ang0;
      cell_angles[static_cast<size_t>(c1)] = ang1;
      touched[static_cast<size_t>(c0)] = 1;
      touched[static_cast<size_t>(c1)] = 1;
      ++pass_flips;
    }
    total_flips += pass_flips;
    if (pass_flips == 0) break;
  }
  if (out_flips != nullptr) *out_flips = total_flips;
  return PHX_MC_OK;
}

// ---------------------------------------------------------------------------
// Full 2D Anisotropic Local-Reconnection Metric Adaptation
// ---------------------------------------------------------------------------
namespace {

struct StencilTerm {
  int64_t source_row;
  double weight;
};

struct WorkingVertex {
  double x[2]{};
  double m[4]{};
  int64_t id = -1;
  uint8_t fixed = 0;
  uint8_t alive = 1;
  int64_t orbit = -1;
  std::vector<StencilTerm> stencil;
};

struct WorkingCell {
  int64_t v[3]{-1, -1, -1};
  int64_t id = -1;
  int64_t cls = 0;
  int32_t rank = 0;
  uint8_t alive = 1;
  std::vector<int64_t> ancestry;
};

struct FeatureMeta {
  int64_t edge_class = 0;
  uint8_t is_protected = 0;
};

struct BuiltEdge {
  int64_t u = -1;
  int64_t v = -1;
  int64_t c0 = -1;
  int64_t c1 = -1;
  int64_t opp0 = -1;
  int64_t opp1 = -1;
  int64_t edge_class = 0;
  uint8_t is_protected = 0;
  double length = 0.0;
};

std::vector<StencilTerm> merge_stencils(const std::vector<StencilTerm>& a, double wa,
                                        const std::vector<StencilTerm>& b, double wb) {
  std::vector<StencilTerm> out;
  out.reserve(a.size() + b.size());
  size_t i = 0;
  size_t j = 0;
  while (i < a.size() || j < b.size()) {
    if (j == b.size() || (i < a.size() && a[i].source_row < b[j].source_row)) {
      const double w = wa * a[i].weight;
      if (w > 0.0) out.push_back({a[i].source_row, w});
      ++i;
    } else if (i == a.size() || b[j].source_row < a[i].source_row) {
      const double w = wb * b[j].weight;
      if (w > 0.0) out.push_back({b[j].source_row, w});
      ++j;
    } else {
      const double w = wa * a[i].weight + wb * b[j].weight;
      if (w > 0.0) out.push_back({a[i].source_row, w});
      ++i;
      ++j;
    }
  }
  double total = 0.0;
  for (const auto& t : out)
    total += t.weight;
  if (total > 0.0) {
    for (auto& t : out)
      t.weight /= total;
  }
  return out;
}

std::vector<int64_t> merge_ancestry(const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
  std::vector<int64_t> out;
  out.reserve(a.size() + b.size());
  std::set_union(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(out));
  return out;
}

void build_mesh_edges(const std::vector<WorkingVertex>& verts,
                      const std::vector<WorkingCell>& cells,
                      const std::unordered_map<uint64_t, FeatureMeta>& features,
                      std::vector<BuiltEdge>& edges,
                      std::vector<std::vector<int64_t>>& vertex_cells) {
  edges.clear();
  vertex_cells.assign(verts.size(), {});
  std::unordered_map<uint64_t, size_t> lookup;
  lookup.reserve(cells.size() * 2 + 16);
  for (int64_t c = 0; c < static_cast<int64_t>(cells.size()); ++c) {
    if (!cells[static_cast<size_t>(c)].alive) continue;
    const auto& cell = cells[static_cast<size_t>(c)];
    for (int k = 0; k < 3; ++k) {
      vertex_cells[static_cast<size_t>(cell.v[k])].push_back(c);
      const int64_t a = cell.v[k];
      const int64_t b = cell.v[(k + 1) % 3];
      const int64_t opp = cell.v[(k + 2) % 3];
      const uint64_t key = pack_edge_key(a, b);
      auto it = lookup.find(key);
      if (it == lookup.end()) {
        BuiltEdge be{};
        be.u = std::min(a, b);
        be.v = std::max(a, b);
        be.c0 = c;
        be.opp0 = opp;
        auto fit = features.find(key);
        if (fit != features.end()) {
          be.edge_class = fit->second.edge_class;
          be.is_protected = fit->second.is_protected;
        }
        be.length =
            edge_length_2d(verts[static_cast<size_t>(be.u)].x, verts[static_cast<size_t>(be.v)].x,
                           verts[static_cast<size_t>(be.u)].m, verts[static_cast<size_t>(be.v)].m);
        lookup.emplace(key, edges.size());
        edges.push_back(be);
      } else {
        auto& be = edges[it->second];
        be.c1 = c;
        be.opp1 = opp;
      }
    }
  }
}

void classify_vertices(const std::vector<WorkingVertex>& verts,
                       const std::vector<WorkingCell>& cells, const std::vector<BuiltEdge>& edges,
                       const std::vector<std::vector<int64_t>>& vertex_cells,
                       std::vector<int32_t>& kind, std::vector<int64_t>& curve_class,
                       std::vector<std::array<int64_t, 2>>& curve_nbrs,
                       std::vector<uint8_t>& uniform_region) {
  const size_t nv = verts.size();
  kind.assign(nv, 0);  // 0 interior, 1 curve, 2 corner
  curve_class.assign(nv, 0);
  curve_nbrs.assign(nv, {-1, -1});
  uniform_region.assign(nv, 1);

  std::vector<std::vector<std::pair<int64_t, int64_t>>> inc_feat(nv);
  for (const auto& e : edges) {
    const bool boundary = (e.c1 < 0);
    const bool cls_diff =
        (e.c1 >= 0 && cells[static_cast<size_t>(e.c0)].cls != cells[static_cast<size_t>(e.c1)].cls);
    const bool is_feat = boundary || cls_diff || e.edge_class != 0 || e.is_protected != 0;
    if (is_feat) {
      const int64_t fcls = e.edge_class != 0 ? e.edge_class : (boundary ? -1 : -2);
      inc_feat[static_cast<size_t>(e.u)].push_back({e.v, fcls});
      inc_feat[static_cast<size_t>(e.v)].push_back({e.u, fcls});
      if (e.is_protected) {
        kind[static_cast<size_t>(e.u)] = 2;
        kind[static_cast<size_t>(e.v)] = 2;
      }
    }
  }
  for (size_t v = 0; v < nv; ++v) {
    if (!verts[v].alive) continue;
    const auto& vc = vertex_cells[v];
    if (!vc.empty()) {
      const int64_t first_cls = cells[static_cast<size_t>(vc[0])].cls;
      for (int64_t cid : vc) {
        if (cells[static_cast<size_t>(cid)].cls != first_cls) {
          uniform_region[v] = 0;
          break;
        }
      }
    }
    if (verts[v].fixed) {
      kind[v] = 2;
      continue;
    }
    if (kind[v] == 2) continue;
    const auto& fe = inc_feat[v];
    if (fe.empty()) {
      kind[v] = 0;
    } else if (fe.size() == 2 && fe[0].second == fe[1].second) {
      // Check if the two curve edges are collinear (straight curve).
      const int o = orient2d_filtered(verts[static_cast<size_t>(fe[0].first)].x, verts[v].x,
                                      verts[static_cast<size_t>(fe[1].first)].x);
      if (o == 0) {
        kind[v] = 1;
        curve_class[v] = fe[0].second;
        curve_nbrs[v] = {fe[0].first, fe[1].first};
      } else {
        kind[v] = 2;
      }
    } else {
      kind[v] = 2;
    }
  }
}

double cell_metric_quality(const std::vector<WorkingVertex>& verts, const WorkingCell& c) noexcept {
  const double l0 =
      edge_length_2d(verts[static_cast<size_t>(c.v[0])].x, verts[static_cast<size_t>(c.v[1])].x,
                     verts[static_cast<size_t>(c.v[0])].m, verts[static_cast<size_t>(c.v[1])].m);
  const double l1 =
      edge_length_2d(verts[static_cast<size_t>(c.v[1])].x, verts[static_cast<size_t>(c.v[2])].x,
                     verts[static_cast<size_t>(c.v[1])].m, verts[static_cast<size_t>(c.v[2])].m);
  const double l2 =
      edge_length_2d(verts[static_cast<size_t>(c.v[2])].x, verts[static_cast<size_t>(c.v[0])].x,
                     verts[static_cast<size_t>(c.v[2])].m, verts[static_cast<size_t>(c.v[0])].m);
  return triangle_quality_2d(l0, l1, l2);
}

}  // namespace

int32_t adapt_anisotropic_2d(const phx_mc_metric_adapt2d_request& req,
                             phx_mc_metric_adapt2d_result& res) {
  const double lower = req.lower_length > 0.0 ? req.lower_length : kDefaultLower;
  const double upper = req.upper_length > 0.0 ? req.upper_length : kDefaultUpper;
  const int32_t max_passes = req.max_passes > 0 ? req.max_passes : 64;

  // Validate initial orientation of every cell (exact orient2d_filtered > 0).
  for (int64_t c = 0; c < req.cell_count; ++c) {
    const double* p0 = req.points + 2 * req.cells[3 * c + 0];
    const double* p1 = req.points + 2 * req.cells[3 * c + 1];
    const double* p2 = req.points + 2 * req.cells[3 * c + 2];
    if (orient2d_filtered(p0, p1, p2) <= 0) return PHX_MC_DEGENERATE_INPUT;
  }

  std::vector<WorkingVertex> verts(static_cast<size_t>(req.vertex_count));
  for (int64_t v = 0; v < req.vertex_count; ++v) {
    auto& wv = verts[static_cast<size_t>(v)];
    wv.x[0] = req.points[2 * v + 0];
    wv.x[1] = req.points[2 * v + 1];
    for (int k = 0; k < 4; ++k)
      wv.m[k] = req.metrics[4 * v + k];
    double log_check[4];
    if (!log2d(wv.m, log_check)) return PHX_MC_INVALID_INPUT;
    wv.id = req.vertex_ids[v];
    wv.fixed = req.fixed_vertices[v] ? uint8_t{1} : uint8_t{0};
    wv.alive = 1;
    wv.orbit = req.orbit_keys != nullptr ? req.orbit_keys[v] : -1;
    wv.stencil = {{v, 1.0}};
  }

  std::vector<WorkingCell> cells(static_cast<size_t>(req.cell_count));
  for (int64_t c = 0; c < req.cell_count; ++c) {
    auto& wc = cells[static_cast<size_t>(c)];
    wc.v[0] = req.cells[3 * c + 0];
    wc.v[1] = req.cells[3 * c + 1];
    wc.v[2] = req.cells[3 * c + 2];
    wc.id = req.cell_ids[c];
    wc.cls = req.cell_classes[c];
    wc.rank = 0;
    wc.alive = 1;
    wc.ancestry = {req.cell_ids[c]};
  }

  std::unordered_map<uint64_t, FeatureMeta> features;
  features.reserve(static_cast<size_t>(req.edge_count) * 2 + 16);
  for (int64_t e = 0; e < req.edge_count; ++e) {
    const int64_t u = req.edges[2 * e + 0];
    const int64_t v = req.edges[2 * e + 1];
    if (req.edge_classes[e] != 0 || req.protected_edges[e] != 0) {
      features.emplace(
          pack_edge_key(u, v),
          FeatureMeta{req.edge_classes[e], req.protected_edges[e] ? uint8_t{1} : uint8_t{0}});
    }
  }

  int64_t next_vid = req.next_vertex_id;
  int64_t next_cid = req.next_cell_id;
  int64_t passes = 0;
  int64_t splits = 0;
  int64_t collapses = 0;
  int64_t flips = 0;
  int64_t relocations = 0;
  int64_t rejected_invalid = 0;

  std::vector<BuiltEdge> edges;
  std::vector<std::vector<int64_t>> vertex_cells;
  std::vector<int32_t> v_kind;
  std::vector<int64_t> v_curve_cls;
  std::vector<std::array<int64_t, 2>> v_curve_nbrs;
  std::vector<uint8_t> v_uniform;

  auto measure_mesh = [&](int64_t& measured, int64_t& out_of_range, double& min_len,
                          double& max_len, double& unit_frac, double& min_qual) {
    build_mesh_edges(verts, cells, features, edges, vertex_cells);
    int64_t unprotected = 0;
    for (const auto& e : edges) {
      if (!e.is_protected) ++unprotected;
    }
    const bool use_all = (unprotected == 0);
    measured = 0;
    out_of_range = 0;
    min_len = std::numeric_limits<double>::infinity();
    max_len = 0.0;
    for (const auto& e : edges) {
      if (!use_all && e.is_protected) continue;
      ++measured;
      if (e.length < min_len) min_len = e.length;
      if (e.length > max_len) max_len = e.length;
      if (e.length < lower || e.length > upper) ++out_of_range;
    }
    if (measured == 0) {
      min_len = 0.0;
      max_len = 0.0;
      unit_frac = 1.0;
    } else {
      unit_frac = static_cast<double>(measured - out_of_range) / static_cast<double>(measured);
    }
    min_qual = 1.0;
    for (const auto& c : cells) {
      if (!c.alive) continue;
      min_qual = std::min(min_qual, cell_metric_quality(verts, c));
    }
  };

  int64_t measured_edges = 0;
  int64_t out_of_range = 0;
  double min_len = 0.0;
  double max_len = 0.0;
  double unit_frac = 1.0;
  double min_qual = 1.0;
  measure_mesh(measured_edges, out_of_range, min_len, max_len, unit_frac, min_qual);

  bool converged = (out_of_range == 0);
  bool stalled = false;

  // Periodic vertex orbit helper: skip topology/relocation edits that would
  // violate orbit coupling when orbit_keys are present (keep non-periodic
  // vertices free and lock periodic orbits cleanly unless coupled).
  const bool has_orbits = (req.orbit_keys != nullptr);

  while (!converged && passes < max_passes) {
    ++passes;
    int64_t pass_ops = 0;

    // 1. Edge Splits (longest first, cavity-disjoint greedy selection).
    if (req.topology_operations) {
      build_mesh_edges(verts, cells, features, edges, vertex_cells);
      std::vector<size_t> split_cands;
      for (size_t idx = 0; idx < edges.size(); ++idx) {
        const auto& e = edges[idx];
        if (e.is_protected) continue;
        if (has_orbits && (verts[static_cast<size_t>(e.u)].orbit >= 0 ||
                           verts[static_cast<size_t>(e.v)].orbit >= 0)) {
          continue;
        }
        if (e.length > upper) split_cands.push_back(idx);
      }
      std::sort(split_cands.begin(), split_cands.end(), [&](size_t a, size_t b) {
        if (edges[a].length != edges[b].length) return edges[a].length > edges[b].length;
        return edges[a].u != edges[b].u ? edges[a].u < edges[b].u : edges[a].v < edges[b].v;
      });

      std::vector<uint8_t> used_cell(cells.size(), 0);
      for (size_t eidx : split_cands) {
        const BuiltEdge e = edges[eidx];
        if (used_cell[static_cast<size_t>(e.c0)]) continue;
        if (e.c1 >= 0 && used_cell[static_cast<size_t>(e.c1)]) continue;
        const auto& vu = verts[static_cast<size_t>(e.u)];
        const auto& vv = verts[static_cast<size_t>(e.v)];
        // Metric midpoint parameter t = l_v / (l_u + l_v) clipped into (0.25, 0.75).
        const double dx = vv.x[0] - vu.x[0];
        const double dy = vv.x[1] - vu.x[1];
        const double lu = std::sqrt(
            std::max(0.0, dx * (vu.m[0] * dx + vu.m[1] * dy) + dy * (vu.m[2] * dx + vu.m[3] * dy)));
        const double lv = std::sqrt(
            std::max(0.0, dx * (vv.m[0] * dx + vv.m[1] * dy) + dy * (vv.m[2] * dx + vv.m[3] * dy)));
        const double t = (lu + lv > 0.0) ? std::clamp(lv / (lu + lv), 0.25, 0.75) : 0.5;
        const double mid[2] = {vu.x[0] + t * dx, vu.x[1] + t * dy};
        // Exact orient2d certification on all new triangles.
        auto check_split_cell = [&](int64_t cid) -> bool {
          const auto& c = cells[static_cast<size_t>(cid)];
          for (int k = 0; k < 3; ++k) {
            const int64_t a = c.v[k];
            const int64_t b = c.v[(k + 1) % 3];
            if ((a == e.u && b == e.v) || (a == e.v && b == e.u)) {
              const int64_t opp = c.v[(k + 2) % 3];
              return orient2d_filtered(verts[static_cast<size_t>(a)].x, mid,
                                       verts[static_cast<size_t>(opp)].x) > 0 &&
                     orient2d_filtered(mid, verts[static_cast<size_t>(b)].x,
                                       verts[static_cast<size_t>(opp)].x) > 0;
            }
          }
          return false;
        };
        if (!check_split_cell(e.c0) || (e.c1 >= 0 && !check_split_cell(e.c1))) {
          ++rejected_invalid;
          continue;
        }
        double pair_m[8];
        for (int k = 0; k < 4; ++k) {
          pair_m[k] = vu.m[k];
          pair_m[4 + k] = vv.m[k];
        }
        const double wts[2] = {1.0 - t, t};
        double mid_m[4];
        if (!log_euclidean_mean_2d(2, pair_m, wts, mid_m)) {
          ++rejected_invalid;
          continue;
        }

        const int64_t new_v = static_cast<int64_t>(verts.size());
        WorkingVertex nv{};
        nv.x[0] = mid[0];
        nv.x[1] = mid[1];
        for (int k = 0; k < 4; ++k)
          nv.m[k] = mid_m[k];
        nv.id = next_vid++;
        nv.fixed = 0;
        nv.alive = 1;
        nv.orbit = -1;
        nv.stencil = merge_stencils(vu.stencil, 1.0 - t, vv.stencil, t);
        verts.push_back(std::move(nv));

        // Propagate feature edge metadata to the two sub-edges.
        const uint64_t old_key = pack_edge_key(e.u, e.v);
        auto fit = features.find(old_key);
        if (fit != features.end()) {
          const FeatureMeta fm = fit->second;
          features.erase(fit);
          features[pack_edge_key(e.u, new_v)] = fm;
          features[pack_edge_key(new_v, e.v)] = fm;
        }

        auto apply_split_cell = [&](int64_t cid) {
          used_cell[static_cast<size_t>(cid)] = 1;
          const WorkingCell old_c = cells[static_cast<size_t>(cid)];
          cells[static_cast<size_t>(cid)].alive = 0;
          for (int k = 0; k < 3; ++k) {
            const int64_t a = old_c.v[k];
            const int64_t b = old_c.v[(k + 1) % 3];
            if ((a == e.u && b == e.v) || (a == e.v && b == e.u)) {
              const int64_t opp = old_c.v[(k + 2) % 3];
              WorkingCell c_a{};
              c_a.v[0] = a;
              c_a.v[1] = new_v;
              c_a.v[2] = opp;
              c_a.id = next_cid++;
              c_a.cls = old_c.cls;
              c_a.rank = std::max(old_c.rank, 1);
              c_a.ancestry = old_c.ancestry;
              WorkingCell c_b{};
              c_b.v[0] = new_v;
              c_b.v[1] = b;
              c_b.v[2] = opp;
              c_b.id = next_cid++;
              c_b.cls = old_c.cls;
              c_b.rank = std::max(old_c.rank, 1);
              c_b.ancestry = old_c.ancestry;
              cells.push_back(std::move(c_a));
              cells.push_back(std::move(c_b));
              used_cell.push_back(1);
              used_cell.push_back(1);
              break;
            }
          }
        };
        apply_split_cell(e.c0);
        if (e.c1 >= 0) apply_split_cell(e.c1);
        ++splits;
        ++pass_ops;
      }

      // 2. Edge Collapses (shortest first, exact orient2d + link + hysteresis).
      build_mesh_edges(verts, cells, features, edges, vertex_cells);
      classify_vertices(verts, cells, edges, vertex_cells, v_kind, v_curve_cls, v_curve_nbrs,
                        v_uniform);
      std::vector<size_t> coll_cands;
      for (size_t idx = 0; idx < edges.size(); ++idx) {
        const auto& e = edges[idx];
        if (e.is_protected) continue;
        if (has_orbits && (verts[static_cast<size_t>(e.u)].orbit >= 0 ||
                           verts[static_cast<size_t>(e.v)].orbit >= 0)) {
          continue;
        }
        if (e.length < lower) coll_cands.push_back(idx);
      }
      std::sort(coll_cands.begin(), coll_cands.end(), [&](size_t a, size_t b) {
        if (edges[a].length != edges[b].length) return edges[a].length < edges[b].length;
        return edges[a].u != edges[b].u ? edges[a].u < edges[b].u : edges[a].v < edges[b].v;
      });
      used_cell.assign(cells.size(), 0);
      for (size_t eidx : coll_cands) {
        const BuiltEdge e = edges[eidx];
        // Try collapsing u -> v or v -> u (prefer removing interior into curve/corner).
        int64_t dirs[2][2] = {{e.u, e.v}, {e.v, e.u}};
        if (v_kind[static_cast<size_t>(e.u)] > v_kind[static_cast<size_t>(e.v)]) {
          std::swap(dirs[0][0], dirs[1][0]);
          std::swap(dirs[0][1], dirs[1][1]);
        }
        for (int d = 0; d < 2; ++d) {
          const int64_t rem = dirs[d][0];
          const int64_t keep = dirs[d][1];
          if (verts[static_cast<size_t>(rem)].fixed || v_kind[static_cast<size_t>(rem)] == 2) {
            continue;
          }
          if (v_kind[static_cast<size_t>(rem)] == 1) {
            // Curve vertex may only collapse along its own curve class.
            const auto& nbrs = v_curve_nbrs[static_cast<size_t>(rem)];
            if (keep != nbrs[0] && keep != nbrs[1]) continue;
          }
          // Verify disjoint cavity.
          bool busy = false;
          for (int64_t cid : vertex_cells[static_cast<size_t>(rem)]) {
            if (used_cell[static_cast<size_t>(cid)]) {
              busy = true;
              break;
            }
          }
          if (busy) continue;
          for (int64_t cid : vertex_cells[static_cast<size_t>(keep)]) {
            if (used_cell[static_cast<size_t>(cid)]) {
              busy = true;
              break;
            }
          }
          if (busy) continue;

          // Link condition: common neighbors of rem and keep must equal {opp0, [opp1]}.
          std::unordered_set<int64_t> nbr_rem;
          std::unordered_set<int64_t> nbr_keep;
          for (int64_t cid : vertex_cells[static_cast<size_t>(rem)]) {
            for (int k = 0; k < 3; ++k) {
              const int64_t vv = cells[static_cast<size_t>(cid)].v[k];
              if (vv != rem) nbr_rem.insert(vv);
            }
          }
          for (int64_t cid : vertex_cells[static_cast<size_t>(keep)]) {
            for (int k = 0; k < 3; ++k) {
              const int64_t vv = cells[static_cast<size_t>(cid)].v[k];
              if (vv != keep) nbr_keep.insert(vv);
            }
          }
          int common_count = 0;
          bool link_ok = true;
          for (int64_t v_common : nbr_rem) {
            if (nbr_keep.find(v_common) != nbr_keep.end()) {
              ++common_count;
              if (v_common != e.opp0 && v_common != e.opp1) {
                link_ok = false;
                break;
              }
            }
          }
          const int expected_common = e.c1 >= 0 ? 2 : 1;
          if (!link_ok || common_count != expected_common) continue;

          // Check orientation & hysteresis on all surviving cells in rem's star.
          bool geom_ok = true;
          const auto& vkeep = verts[static_cast<size_t>(keep)];
          for (int64_t cid : vertex_cells[static_cast<size_t>(rem)]) {
            if (cid == e.c0 || cid == e.c1) continue;
            const auto& c = cells[static_cast<size_t>(cid)];
            int64_t nv_tri[3] = {c.v[0], c.v[1], c.v[2]};
            for (int k = 0; k < 3; ++k) {
              if (nv_tri[k] == rem) nv_tri[k] = keep;
            }
            if (orient2d_filtered(verts[static_cast<size_t>(nv_tri[0])].x,
                                  verts[static_cast<size_t>(nv_tri[1])].x,
                                  verts[static_cast<size_t>(nv_tri[2])].x) <= 0) {
              geom_ok = false;
              break;
            }
            for (int k = 0; k < 3; ++k) {
              if (nv_tri[k] != keep) {
                const double nl = edge_length_2d(vkeep.x, verts[static_cast<size_t>(nv_tri[k])].x,
                                                 vkeep.m, verts[static_cast<size_t>(nv_tri[k])].m);
                if (!(nl <= upper)) {
                  geom_ok = false;
                  break;
                }
              }
            }
            if (!geom_ok) break;
          }
          if (!geom_ok) {
            ++rejected_invalid;
            continue;
          }

          // Commit collapse rem -> keep.
          for (int64_t cid : vertex_cells[static_cast<size_t>(rem)]) {
            used_cell[static_cast<size_t>(cid)] = 1;
          }
          for (int64_t cid : vertex_cells[static_cast<size_t>(keep)]) {
            used_cell[static_cast<size_t>(cid)] = 1;
          }
          std::vector<int64_t> collapsed_anc = cells[static_cast<size_t>(e.c0)].ancestry;
          if (e.c1 >= 0) {
            collapsed_anc =
                merge_ancestry(collapsed_anc, cells[static_cast<size_t>(e.c1)].ancestry);
          }
          cells[static_cast<size_t>(e.c0)].alive = 0;
          if (e.c1 >= 0) cells[static_cast<size_t>(e.c1)].alive = 0;
          verts[static_cast<size_t>(rem)].alive = 0;

          // Transfer feature metadata incident to rem onto keep.
          if (v_kind[static_cast<size_t>(rem)] == 1) {
            const auto& nbrs = v_curve_nbrs[static_cast<size_t>(rem)];
            const int64_t other = (nbrs[0] == keep) ? nbrs[1] : nbrs[0];
            auto it_other = features.find(pack_edge_key(rem, other));
            if (it_other != features.end()) {
              const FeatureMeta fm = it_other->second;
              features.erase(it_other);
              features[pack_edge_key(keep, other)] = fm;
            }
          }
          features.erase(pack_edge_key(rem, keep));

          for (int64_t cid : vertex_cells[static_cast<size_t>(rem)]) {
            if (cid == e.c0 || cid == e.c1) continue;
            auto& c = cells[static_cast<size_t>(cid)];
            for (int k = 0; k < 3; ++k) {
              if (c.v[k] == rem) c.v[k] = keep;
            }
            c.id = next_cid++;
            c.rank = 4;
            c.ancestry = merge_ancestry(c.ancestry, collapsed_anc);
          }
          ++collapses;
          ++pass_ops;
          break;
        }
      }

      // 3. Edge Flips (quality or deviation gain, exact orient2d).
      build_mesh_edges(verts, cells, features, edges, vertex_cells);
      used_cell.assign(cells.size(), 0);
      for (const auto& e : edges) {
        if (e.c1 < 0 || e.is_protected || e.edge_class != 0) continue;
        if (used_cell[static_cast<size_t>(e.c0)] || used_cell[static_cast<size_t>(e.c1)]) continue;
        if (cells[static_cast<size_t>(e.c0)].cls != cells[static_cast<size_t>(e.c1)].cls) continue;
        if (has_orbits && (verts[static_cast<size_t>(e.u)].orbit >= 0 ||
                           verts[static_cast<size_t>(e.v)].orbit >= 0)) {
          continue;
        }
        const auto& c0 = cells[static_cast<size_t>(e.c0)];
        const auto& c1 = cells[static_cast<size_t>(e.c1)];
        int s0 = -1;
        for (int k = 0; k < 3; ++k) {
          if (c0.v[k] == e.opp0) {
            s0 = k;
            break;
          }
        }
        if (s0 < 0 || e.opp0 == e.opp1) continue;
        const int64_t left = c0.v[(s0 + 1) % 3];
        const int64_t right = c0.v[(s0 + 2) % 3];
        if (orient2d_filtered(verts[static_cast<size_t>(e.opp0)].x,
                              verts[static_cast<size_t>(left)].x,
                              verts[static_cast<size_t>(e.opp1)].x) <= 0 ||
            orient2d_filtered(verts[static_cast<size_t>(e.opp0)].x,
                              verts[static_cast<size_t>(e.opp1)].x,
                              verts[static_cast<size_t>(right)].x) <= 0) {
          continue;
        }
        const double new_diag = edge_length_2d(
            verts[static_cast<size_t>(e.opp0)].x, verts[static_cast<size_t>(e.opp1)].x,
            verts[static_cast<size_t>(e.opp0)].m, verts[static_cast<size_t>(e.opp1)].m);
        const double q0_before = cell_metric_quality(verts, c0);
        const double q1_before = cell_metric_quality(verts, c1);
        WorkingCell nc0 = c0;
        nc0.v[0] = e.opp0;
        nc0.v[1] = left;
        nc0.v[2] = e.opp1;
        WorkingCell nc1 = c1;
        nc1.v[0] = e.opp0;
        nc1.v[1] = e.opp1;
        nc1.v[2] = right;
        const double q0_after = cell_metric_quality(verts, nc0);
        const double q1_after = cell_metric_quality(verts, nc1);
        const double lo_b = std::min(q0_before, q1_before);
        const double hi_b = std::max(q0_before, q1_before);
        const double lo_a = std::min(q0_after, q1_after);
        const double hi_a = std::max(q0_after, q1_after);
        const bool qual_gain =
            (lo_a > lo_b + kFlipImprovement) && (new_diag >= lower && new_diag <= upper);
        const bool kept = (lo_a > lo_b) || (lo_a == lo_b && hi_a >= hi_b);
        const bool dev_gain = kept && (deviation_code(new_diag) < deviation_code(e.length));
        if (!qual_gain && !dev_gain) continue;

        used_cell[static_cast<size_t>(e.c0)] = 1;
        used_cell[static_cast<size_t>(e.c1)] = 1;
        const std::vector<int64_t> anc = merge_ancestry(c0.ancestry, c1.ancestry);
        cells[static_cast<size_t>(e.c0)].v[0] = nc0.v[0];
        cells[static_cast<size_t>(e.c0)].v[1] = nc0.v[1];
        cells[static_cast<size_t>(e.c0)].v[2] = nc0.v[2];
        cells[static_cast<size_t>(e.c0)].id = next_cid++;
        cells[static_cast<size_t>(e.c0)].rank = std::max(c0.rank, 3);
        cells[static_cast<size_t>(e.c0)].ancestry = anc;

        cells[static_cast<size_t>(e.c1)].v[0] = nc1.v[0];
        cells[static_cast<size_t>(e.c1)].v[1] = nc1.v[1];
        cells[static_cast<size_t>(e.c1)].v[2] = nc1.v[2];
        cells[static_cast<size_t>(e.c1)].id = next_cid++;
        cells[static_cast<size_t>(e.c1)].rank = std::max(c1.rank, 3);
        cells[static_cast<size_t>(e.c1)].ancestry = anc;
        ++flips;
        ++pass_ops;
      }
    }

    // 4. Vertex Relocation (interior and straight-curve vertices with backtracking).
    if (req.relocation) {
      build_mesh_edges(verts, cells, features, edges, vertex_cells);
      classify_vertices(verts, cells, edges, vertex_cells, v_kind, v_curve_cls, v_curve_nbrs,
                        v_uniform);
      std::vector<uint8_t> used_cell(cells.size(), 0);
      for (int64_t v = 0; v < static_cast<int64_t>(verts.size()); ++v) {
        const size_t vs = static_cast<size_t>(v);
        if (!verts[vs].alive || verts[vs].fixed || v_kind[vs] == 2) continue;
        if (has_orbits && verts[vs].orbit >= 0) continue;
        const auto& star = vertex_cells[vs];
        if (star.empty()) continue;
        bool busy = false;
        for (int64_t cid : star) {
          if (used_cell[static_cast<size_t>(cid)]) {
            busy = true;
            break;
          }
        }
        if (busy) continue;

        double target[2] = {0.0, 0.0};
        if (v_kind[vs] == 1) {
          const int64_t n0 = v_curve_nbrs[vs][0];
          const int64_t n1 = v_curve_nbrs[vs][1];
          const double l0 = edge_length_2d(verts[vs].x, verts[static_cast<size_t>(n0)].x,
                                           verts[vs].m, verts[static_cast<size_t>(n0)].m);
          const double l1 = edge_length_2d(verts[vs].x, verts[static_cast<size_t>(n1)].x,
                                           verts[vs].m, verts[static_cast<size_t>(n1)].m);
          const double sum = l0 + l1;
          const double w0 = sum > 0.0 ? l0 / sum : 0.5;
          const double w1 = 1.0 - w0;
          target[0] =
              w0 * verts[static_cast<size_t>(n0)].x[0] + w1 * verts[static_cast<size_t>(n1)].x[0];
          target[1] =
              w0 * verts[static_cast<size_t>(n0)].x[1] + w1 * verts[static_cast<size_t>(n1)].x[1];
        } else {
          double wsum = 0.0;
          for (int64_t cid : star) {
            const auto& c = cells[static_cast<size_t>(cid)];
            for (int k = 0; k < 3; ++k) {
              const int64_t nb = c.v[k];
              if (nb == v) continue;
              const double l = edge_length_2d(verts[vs].x, verts[static_cast<size_t>(nb)].x,
                                              verts[vs].m, verts[static_cast<size_t>(nb)].m);
              const double w = std::max(l, 1.0e-12);
              target[0] += w * verts[static_cast<size_t>(nb)].x[0];
              target[1] += w * verts[static_cast<size_t>(nb)].x[1];
              wsum += w;
            }
          }
          if (!(wsum > 0.0)) continue;
          target[0] /= wsum;
          target[1] /= wsum;
        }

        double q_before = 1.0;
        for (int64_t cid : star) {
          q_before =
              std::min(q_before, cell_metric_quality(verts, cells[static_cast<size_t>(cid)]));
        }
        const double orig_x[2] = {verts[vs].x[0], verts[vs].x[1]};
        bool moved = false;
        double alpha = 1.0;
        for (int step = 0; step < 6; ++step, alpha *= 0.5) {
          const double cand[2] = {orig_x[0] + alpha * (target[0] - orig_x[0]),
                                  orig_x[1] + alpha * (target[1] - orig_x[1])};
          if (cand[0] == orig_x[0] && cand[1] == orig_x[1]) break;
          verts[vs].x[0] = cand[0];
          verts[vs].x[1] = cand[1];
          bool ok = true;
          double q_after = 1.0;
          for (int64_t cid : star) {
            const auto& c = cells[static_cast<size_t>(cid)];
            if (orient2d_filtered(verts[static_cast<size_t>(c.v[0])].x,
                                  verts[static_cast<size_t>(c.v[1])].x,
                                  verts[static_cast<size_t>(c.v[2])].x) <= 0) {
              ok = false;
              break;
            }
            q_after = std::min(q_after, cell_metric_quality(verts, c));
          }
          if (ok && q_after > q_before + kFlipImprovement) {
            moved = true;
            for (int64_t cid : star) {
              used_cell[static_cast<size_t>(cid)] = 1;
              cells[static_cast<size_t>(cid)].rank =
                  std::max(cells[static_cast<size_t>(cid)].rank, 2);
            }
            ++relocations;
            ++pass_ops;
            break;
          }
        }
        if (!moved) {
          verts[vs].x[0] = orig_x[0];
          verts[vs].x[1] = orig_x[1];
        }
      }
    }

    measure_mesh(measured_edges, out_of_range, min_len, max_len, unit_frac, min_qual);
    if (out_of_range == 0) {
      converged = true;
      break;
    }
    if (pass_ops == 0) {
      stalled = true;
      break;
    }
  }

  // Compact surviving vertices and cells, compute exact source stencils for relocated vertices.
  std::vector<int64_t> v_remap(verts.size(), -1);
  std::vector<int64_t> live_verts;
  live_verts.reserve(verts.size());
  for (size_t v = 0; v < verts.size(); ++v) {
    if (verts[v].alive) {
      v_remap[v] = static_cast<int64_t>(live_verts.size());
      live_verts.push_back(static_cast<int64_t>(v));
    }
  }
  std::vector<int64_t> live_cells;
  live_cells.reserve(cells.size());
  for (size_t c = 0; c < cells.size(); ++c) {
    if (cells[c].alive) live_cells.push_back(static_cast<int64_t>(c));
  }

  // Re-locate every live vertex in the original source mesh for exact source stencils.
  const int64_t out_nv = static_cast<int64_t>(live_verts.size());
  const int64_t out_nc = static_cast<int64_t>(live_cells.size());
  std::vector<double> query_pts(static_cast<size_t>(out_nv) * 2);
  for (int64_t i = 0; i < out_nv; ++i) {
    const auto& wv = verts[static_cast<size_t>(live_verts[static_cast<size_t>(i)])];
    query_pts[static_cast<size_t>(2 * i + 0)] = wv.x[0];
    query_pts[static_cast<size_t>(2 * i + 1)] = wv.x[1];
  }
  std::vector<int64_t> loc_cells(static_cast<size_t>(out_nv), -1);
  std::vector<double> loc_weights(static_cast<size_t>(out_nv) * 3, 0.0);
  std::vector<uint8_t> loc_ok(static_cast<size_t>(out_nv), 0);
  locate_2d(req.vertex_count, req.points, req.cell_count, req.cells, req.cell_ids, out_nv,
            query_pts.data(), 1.0e-9, loc_cells.data(), loc_weights.data(), loc_ok.data());

  std::vector<int64_t> stencil_off(static_cast<size_t>(out_nv + 1), 0);
  std::vector<int64_t> stencil_rows;
  std::vector<double> stencil_wts;
  stencil_rows.reserve(static_cast<size_t>(out_nv) * 3);
  stencil_wts.reserve(static_cast<size_t>(out_nv) * 3);
  for (int64_t i = 0; i < out_nv; ++i) {
    const size_t iu = static_cast<size_t>(i);
    const auto& wv = verts[static_cast<size_t>(live_verts[iu])];
    if (live_verts[iu] < req.vertex_count && wv.x[0] == req.points[2 * live_verts[iu]] &&
        wv.x[1] == req.points[2 * live_verts[iu] + 1]) {
      stencil_rows.push_back(live_verts[iu]);
      stencil_wts.push_back(1.0);
    } else if (loc_ok[iu] && loc_cells[iu] >= 0) {
      const int64_t sc = loc_cells[iu];
      for (int k = 0; k < 3; ++k) {
        const double w = loc_weights[3 * iu + static_cast<size_t>(k)];
        if (w > 0.0) {
          stencil_rows.push_back(req.cells[3 * sc + k]);
          stencil_wts.push_back(w);
        }
      }
    } else {
      for (const auto& t : wv.stencil) {
        stencil_rows.push_back(t.source_row);
        stencil_wts.push_back(t.weight);
      }
    }
    stencil_off[iu + 1] = static_cast<int64_t>(stencil_rows.size());
  }

  int64_t total_anc = 0;
  for (int64_t cid : live_cells) {
    total_anc += static_cast<int64_t>(cells[static_cast<size_t>(cid)].ancestry.size());
  }

  res.vertex_count = out_nv;
  res.cell_count = out_nc;
  res.stencil_entry_count = static_cast<int64_t>(stencil_rows.size());
  res.ancestry_entry_count = total_anc;
  res.counts[0] = passes;
  res.counts[1] = splits;
  res.counts[2] = collapses;
  res.counts[3] = flips;
  res.counts[4] = relocations;
  res.counts[5] = 0;
  res.counts[6] = rejected_invalid;
  res.counts[7] = measured_edges;
  res.counts[8] = out_of_range;
  res.counts[9] = converged ? 1 : 0;
  res.counts[10] = stalled ? 1 : 0;
  res.measures[0] = min_len;
  res.measures[1] = max_len;
  res.measures[2] = unit_frac;
  res.measures[3] = min_qual;

  if (res.points == nullptr) {
    return PHX_MC_OK;
  }
  if (out_nv > res.vertex_capacity || out_nc > res.cell_capacity ||
      res.stencil_entry_count > res.stencil_capacity ||
      res.ancestry_entry_count > res.ancestry_capacity) {
    return PHX_MC_CAPACITY_EXCEEDED;
  }

  for (int64_t i = 0; i < out_nv; ++i) {
    const auto& wv = verts[static_cast<size_t>(live_verts[static_cast<size_t>(i)])];
    res.points[2 * i + 0] = wv.x[0];
    res.points[2 * i + 1] = wv.x[1];
    for (int k = 0; k < 4; ++k)
      res.metrics[4 * i + k] = wv.m[k];
    res.vertex_ids[i] = wv.id;
  }
  std::copy(stencil_off.begin(), stencil_off.end(), res.stencil_offsets);
  if (!stencil_rows.empty()) {
    std::copy(stencil_rows.begin(), stencil_rows.end(), res.stencil_source_rows);
    std::copy(stencil_wts.begin(), stencil_wts.end(), res.stencil_weights);
  }
  int64_t anc_cursor = 0;
  res.ancestry_offsets[0] = 0;
  for (int64_t i = 0; i < out_nc; ++i) {
    const auto& wc = cells[static_cast<size_t>(live_cells[static_cast<size_t>(i)])];
    res.cells[3 * i + 0] = v_remap[static_cast<size_t>(wc.v[0])];
    res.cells[3 * i + 1] = v_remap[static_cast<size_t>(wc.v[1])];
    res.cells[3 * i + 2] = v_remap[static_cast<size_t>(wc.v[2])];
    res.cell_ids[i] = wc.id;
    res.cell_classes[i] = wc.cls;
    res.cell_lineage_ranks[i] = wc.rank;
    for (int64_t aid : wc.ancestry) {
      res.ancestry_source_ids[anc_cursor++] = aid;
    }
    res.ancestry_offsets[i + 1] = anc_cursor;
  }
  return PHX_MC_OK;
}

// ---------------------------------------------------------------------------
// Mixed Adaptation Arc-Consistency + Branch-and-Bound Template Closure
// ---------------------------------------------------------------------------

int32_t mixed_close_templates(int64_t cell_count, const int64_t* cell_ids,
                              const int64_t* domain_offsets, const int32_t* domain_is_identity,
                              int64_t interface_count, const int64_t* iface_left,
                              const int64_t* iface_right, const int64_t* left_sig_offsets,
                              const int64_t* left_sig_ids, const int64_t* right_sig_offsets,
                              const int64_t* right_sig_ids, int32_t* out_chosen_slots,
                              int64_t* out_steps) {
  const size_t n = static_cast<size_t>(cell_count);
  const size_t m = static_cast<size_t>(interface_count);
  std::vector<std::vector<int64_t>> incident(n);
  for (size_t e = 0; e < m; ++e) {
    const int64_t l = iface_left[e];
    const int64_t r = iface_right[e];
    incident[static_cast<size_t>(l)].push_back(static_cast<int64_t>(e));
    if (r != l) incident[static_cast<size_t>(r)].push_back(static_cast<int64_t>(e));
  }

  // Current active local slots per cell (indices in [0, dom_len[i))).
  std::vector<std::vector<int32_t>> choices(n);
  std::vector<uint8_t> init_has_id(n, 0);
  std::vector<int32_t> id_slot(n, -1);
  for (size_t i = 0; i < n; ++i) {
    const int64_t d0 = domain_offsets[i];
    const int64_t d1 = domain_offsets[i + 1];
    const int32_t len = static_cast<int32_t>(d1 - d0);
    if (len <= 0) return PHX_MC_UNRESOLVED;
    choices[i].resize(static_cast<size_t>(len));
    for (int32_t s = 0; s < len; ++s) {
      choices[i][static_cast<size_t>(s)] = s;
      if (domain_is_identity[d0 + s] != 0) {
        init_has_id[i] = 1;
        if (id_slot[i] < 0) id_slot[i] = s;
      }
    }
  }

  struct HeapNode {
    uint8_t has_id;
    int32_t dom_size;
    int64_t cell_id;
    int64_t cell_idx;
    int32_t version;
    bool operator>(const HeapNode& o) const noexcept {
      if (has_id != o.has_id) return has_id > o.has_id;
      if (dom_size != o.dom_size) return dom_size > o.dom_size;
      if (cell_id != o.cell_id) return cell_id > o.cell_id;
      if (cell_idx != o.cell_idx) return cell_idx > o.cell_idx;
      return version > o.version;
    }
  };

  std::priority_queue<HeapNode, std::vector<HeapNode>, std::greater<HeapNode>> pending;
  std::vector<int32_t> versions(n, 0);
  int64_t without_identity_count = 0;
  std::vector<uint8_t> lacking_identity(n, 0);

  auto install = [&](size_t idx, std::vector<int32_t> vals) {
    choices[idx] = std::move(vals);
    ++versions[idx];
    const bool has_multi = choices[idx].size() > 1;
    bool now_lacking = false;
    if (has_multi) {
      pending.push(HeapNode{init_has_id[idx], static_cast<int32_t>(choices[idx].size()),
                            cell_ids[idx], static_cast<int64_t>(idx), versions[idx]});
      bool found_id = false;
      const int64_t d0 = domain_offsets[idx];
      for (int32_t s : choices[idx]) {
        if (domain_is_identity[d0 + s] != 0) {
          found_id = true;
          break;
        }
      }
      now_lacking = !found_id;
    }
    if (now_lacking && !lacking_identity[idx]) {
      lacking_identity[idx] = 1;
      ++without_identity_count;
    } else if (!now_lacking && lacking_identity[idx]) {
      lacking_identity[idx] = 0;
      --without_identity_count;
    }
  };

  for (size_t i = 0; i < n; ++i) {
    std::vector<int32_t> init_vals = choices[i];
    install(i, std::move(init_vals));
  }

  struct TrailEntry {
    size_t cell;
    std::vector<int32_t> prev;
  };
  struct Decision {
    size_t cell;
    std::vector<int32_t> cands;
    size_t next_idx;
    size_t trail_mark;
  };
  std::vector<TrailEntry> trail;
  std::vector<Decision> decisions;

  std::vector<int64_t> dirty(m);
  std::iota(dirty.begin(), dirty.end(), int64_t{0});
  std::vector<uint8_t> queued(m, 0);
  std::deque<int64_t> queue;
  std::unordered_set<int64_t> sig_set;

  auto propagate = [&]() -> bool {
    queue.clear();
    for (int64_t e : dirty) {
      if (!queued[static_cast<size_t>(e)]) {
        queued[static_cast<size_t>(e)] = 1;
        queue.push_back(e);
      }
    }
    bool feasible = true;
    while (!queue.empty() && feasible) {
      const int64_t e = queue.front();
      queue.pop_front();
      queued[static_cast<size_t>(e)] = 0;
      const size_t l = static_cast<size_t>(iface_left[e]);
      const size_t r = static_cast<size_t>(iface_right[e]);
      const int64_t ls0 = left_sig_offsets[e];
      const int64_t rs0 = right_sig_offsets[e];
      size_t changed[2];
      int n_changed = 0;

      if (l == r) {
        std::vector<int32_t> retained;
        retained.reserve(choices[l].size());
        for (int32_t s : choices[l]) {
          if (left_sig_ids[ls0 + s] == right_sig_ids[rs0 + s]) retained.push_back(s);
        }
        if (retained.empty()) {
          feasible = false;
          break;
        }
        if (retained.size() != choices[l].size()) {
          trail.push_back({l, choices[l]});
          install(l, std::move(retained));
          changed[n_changed++] = l;
        }
      } else {
        sig_set.clear();
        for (int32_t s : choices[r])
          sig_set.insert(right_sig_ids[rs0 + s]);
        std::vector<int32_t> ret_l;
        ret_l.reserve(choices[l].size());
        for (int32_t s : choices[l]) {
          if (sig_set.find(left_sig_ids[ls0 + s]) != sig_set.end()) ret_l.push_back(s);
        }
        if (ret_l.empty()) {
          feasible = false;
          break;
        }
        if (ret_l.size() != choices[l].size()) {
          trail.push_back({l, choices[l]});
          install(l, std::move(ret_l));
          changed[n_changed++] = l;
        }
        sig_set.clear();
        for (int32_t s : choices[l])
          sig_set.insert(left_sig_ids[ls0 + s]);
        std::vector<int32_t> ret_r;
        ret_r.reserve(choices[r].size());
        for (int32_t s : choices[r]) {
          if (sig_set.find(right_sig_ids[rs0 + s]) != sig_set.end()) ret_r.push_back(s);
        }
        if (ret_r.empty()) {
          feasible = false;
          break;
        }
        if (ret_r.size() != choices[r].size()) {
          trail.push_back({r, choices[r]});
          install(r, std::move(ret_r));
          changed[n_changed++] = r;
        }
      }
      for (int c = 0; c < n_changed; ++c) {
        for (int64_t inc : incident[changed[c]]) {
          if (!queued[static_cast<size_t>(inc)]) {
            queued[static_cast<size_t>(inc)] = 1;
            queue.push_back(inc);
          }
        }
      }
    }
    while (!queue.empty()) {
      queued[static_cast<size_t>(queue.front())] = 0;
      queue.pop_front();
    }
    return feasible;
  };

  auto try_identity_complete = [&](std::vector<int32_t>& out) -> bool {
    if (without_identity_count > 0) return false;
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
      if (choices[i].size() == 1) {
        out[i] = choices[i][0];
      } else {
        int32_t found = -1;
        const int64_t d0 = domain_offsets[i];
        for (int32_t s : choices[i]) {
          if (domain_is_identity[d0 + s] != 0) {
            found = s;
            break;
          }
        }
        if (found < 0) return false;
        out[i] = found;
      }
    }
    for (size_t e = 0; e < m; ++e) {
      const size_t l = static_cast<size_t>(iface_left[e]);
      const size_t r = static_cast<size_t>(iface_right[e]);
      if (left_sig_ids[left_sig_offsets[e] + out[l]] !=
          right_sig_ids[right_sig_offsets[e] + out[r]]) {
        return false;
      }
    }
    return true;
  };

  int64_t steps = 0;
  std::vector<int32_t> id_solution;
  while (true) {
    ++steps;
    if (!propagate()) {
      bool branched = false;
      while (!decisions.empty()) {
        auto& dec = decisions.back();
        while (trail.size() > dec.trail_mark) {
          auto entry = std::move(trail.back());
          trail.pop_back();
          install(entry.cell, std::move(entry.prev));
        }
        if (dec.next_idx < dec.cands.size()) {
          const int32_t pick = dec.cands[dec.next_idx++];
          trail.push_back({dec.cell, choices[dec.cell]});
          install(dec.cell, {pick});
          dirty = incident[dec.cell];
          branched = true;
          break;
        }
        decisions.pop_back();
      }
      if (!branched) break;
      continue;
    }

    while (!pending.empty() &&
           pending.top().version != versions[static_cast<size_t>(pending.top().cell_idx)]) {
      pending.pop();
    }
    if (pending.empty()) {
      for (size_t i = 0; i < n; ++i)
        out_chosen_slots[i] = choices[i][0];
      if (out_steps != nullptr) *out_steps = steps;
      return PHX_MC_OK;
    }
    if (try_identity_complete(id_solution)) {
      for (size_t i = 0; i < n; ++i)
        out_chosen_slots[i] = id_solution[i];
      if (out_steps != nullptr) *out_steps = steps;
      return PHX_MC_OK;
    }

    const size_t sel = static_cast<size_t>(pending.top().cell_idx);
    std::vector<int32_t> cands = choices[sel];
    const size_t mark = trail.size();
    decisions.push_back({sel, cands, 1, mark});
    trail.push_back({sel, choices[sel]});
    install(sel, {cands[0]});
    dirty = incident[sel];
  }
  if (out_steps != nullptr) *out_steps = steps;
  return PHX_MC_UNRESOLVED;
}

}  // namespace phx::mc::metric2d
