// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#include "brep_trim_arrange.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "brep_session.hpp"
#include "floating_point_mode.hpp"
#include "phydrax_meshcore.h"
#include "predicates.hpp"
#include "topology_keys.hpp"

namespace phx::mc::brep {

namespace {

inline double clean_zero(double x) noexcept { return x == 0.0 ? 0.0 : x; }

inline double snap_tiny(double x) noexcept {
  return std::fabs(x) < 0x1p-110 ? 0.0 : clean_zero(x);
}

inline double dist2_2d(const double a[2], const double b[2]) noexcept {
  const double dx = a[0] - b[0];
  const double dy = a[1] - b[1];
  return dx * dx + dy * dy;
}

inline double point_segment_dist2_2d(const double p[2], const double a[2], const double b[2],
                                     double& param_out) noexcept {
  const double abx = b[0] - a[0];
  const double aby = b[1] - a[1];
  const double len2 = abx * abx + aby * aby;
  if (!(len2 > 0.0)) {
    param_out = 0.0;
    return dist2_2d(p, a);
  }
  const double t = ((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / len2;
  const double tc = std::clamp(t, 0.0, 1.0);
  param_out = tc;
  const double qx = a[0] + tc * abx;
  const double qy = a[1] + tc * aby;
  const double dx = p[0] - qx;
  const double dy = p[1] - qy;
  return dx * dx + dy * dy;
}

inline double signed_area_2d(const std::vector<std::array<double, 2>>& pts,
                             const std::vector<int32_t>& vids) noexcept {
  if (vids.size() < 3) return 0.0;
  const auto& p0 = pts[static_cast<std::size_t>(vids[0])];
  double sum = 0.0;
  for (std::size_t i = 1; i + 1 < vids.size(); ++i) {
    const auto& a = pts[static_cast<std::size_t>(vids[i])];
    const auto& b = pts[static_cast<std::size_t>(vids[i + 1])];
    sum += (a[0] - p0[0]) * (b[1] - p0[1]) - (a[1] - p0[1]) * (b[0] - p0[0]);
  }
  return 0.5 * sum;
}

// Compact deterministic 2D BVH over segment/point AABBs using phx_mc_bvh_build.
class FlatBvh2D {
 public:
  int32_t build(const std::vector<double>& lo, const std::vector<double>& hi) {
    item_count_ = static_cast<int64_t>(lo.size() / 2);
    node_count_ = 0;
    lo_ = lo;
    hi_ = hi;
    if (lo.size() != hi.size() || (lo.size() % 2) != 0) {
      item_count_ = 0;
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (item_count_ == 0) return PHX_MC_OK;

    for (std::size_t i = 0; i < lo_.size(); ++i) {
      if (!std::isfinite(lo_[i]) || !std::isfinite(hi_[i]) || lo_[i] > hi_[i]) {
        item_count_ = 0;
        return PHX_MC_INVALID_INPUT;
      }
    }

    const std::size_t n = static_cast<std::size_t>(item_count_);
    const std::size_t cap = static_cast<std::size_t>(2 * item_count_);
    order_.resize(n);
    start_.resize(cap);
    stop_.resize(cap);
    left_.resize(cap);
    right_.resize(cap);
    std::vector<int64_t> level_offsets(cap);
    int64_t level_count = 0;

    const int32_t status = phx_mc_bvh_build(
        PHX_MC_BVH_BUILD_MEDIAN, item_count_, 2, lo_.data(), hi_.data(), nullptr, 8, 16,
        order_.data(), start_.data(), stop_.data(), left_.data(), right_.data(),
        level_offsets.data(), &node_count_, &level_count);
    if (status != PHX_MC_OK) {
      item_count_ = 0;
      node_count_ = 0;
      return status;
    }

    const std::size_t nodes = static_cast<std::size_t>(node_count_);
    start_.resize(nodes);
    stop_.resize(nodes);
    left_.resize(nodes);
    right_.resize(nodes);
    node_lo_.resize(nodes * 2);
    node_hi_.resize(nodes * 2);
    node_size_.resize(nodes);

    constexpr double kInf = std::numeric_limits<double>::infinity();
    for (int64_t u_s = node_count_ - 1; u_s >= 0; --u_s) {
      const std::size_t u = static_cast<std::size_t>(u_s);
      if (left_[u] < 0) {
        double bmin[2] = {kInf, kInf};
        double bmax[2] = {-kInf, -kInf};
        for (int64_t k = start_[u]; k < stop_[u]; ++k) {
          const std::size_t item = static_cast<std::size_t>(order_[static_cast<std::size_t>(k)]);
          bmin[0] = std::min(bmin[0], lo_[item * 2 + 0]);
          bmin[1] = std::min(bmin[1], lo_[item * 2 + 1]);
          bmax[0] = std::max(bmax[0], hi_[item * 2 + 0]);
          bmax[1] = std::max(bmax[1], hi_[item * 2 + 1]);
        }
        node_lo_[u * 2 + 0] = bmin[0];
        node_lo_[u * 2 + 1] = bmin[1];
        node_hi_[u * 2 + 0] = bmax[0];
        node_hi_[u * 2 + 1] = bmax[1];
      } else {
        const std::size_t l = static_cast<std::size_t>(left_[u]);
        const std::size_t r = static_cast<std::size_t>(right_[u]);
        node_lo_[u * 2 + 0] = std::min(node_lo_[l * 2 + 0], node_lo_[r * 2 + 0]);
        node_lo_[u * 2 + 1] = std::min(node_lo_[l * 2 + 1], node_lo_[r * 2 + 1]);
        node_hi_[u * 2 + 0] = std::max(node_hi_[l * 2 + 0], node_hi_[r * 2 + 0]);
        node_hi_[u * 2 + 1] = std::max(node_hi_[l * 2 + 1], node_hi_[r * 2 + 1]);
      }
      node_size_[u] = (node_hi_[u * 2 + 0] - node_lo_[u * 2 + 0]) +
                      (node_hi_[u * 2 + 1] - node_lo_[u * 2 + 1]);
    }
    return PHX_MC_OK;
  }

  static bool overlap2(const double* amin, const double* amax, const double* bmin,
                       const double* bmax, double tol) noexcept {
    return amin[0] <= bmax[0] + tol && bmin[0] <= amax[0] + tol &&
           amin[1] <= bmax[1] + tol && bmin[1] <= amax[1] + tol;
  }

  std::vector<std::pair<int32_t, int32_t>> self_pairs(double tol) const {
    std::vector<std::pair<int32_t, int32_t>> out;
    if (item_count_ < 2) return out;
    std::vector<std::pair<int64_t, int64_t>> stack;
    stack.reserve(64);
    stack.emplace_back(0, 0);
    while (!stack.empty()) {
      const auto [u_s, v_s] = stack.back();
      stack.pop_back();
      const std::size_t u = static_cast<std::size_t>(u_s);
      const std::size_t v = static_cast<std::size_t>(v_s);
      const bool ul = left_[u] < 0;
      const bool vl = left_[v] < 0;
      if (u_s == v_s) {
        if (ul) {
          for (int64_t a = start_[u]; a < stop_[u]; ++a) {
            const int64_t ia = order_[static_cast<std::size_t>(a)];
            for (int64_t b = a + 1; b < stop_[u]; ++b) {
              const int64_t ib = order_[static_cast<std::size_t>(b)];
              if (overlap2(&lo_[static_cast<std::size_t>(ia) * 2],
                           &hi_[static_cast<std::size_t>(ia) * 2],
                           &lo_[static_cast<std::size_t>(ib) * 2],
                           &hi_[static_cast<std::size_t>(ib) * 2], tol)) {
                out.emplace_back(static_cast<int32_t>(std::min(ia, ib)),
                                 static_cast<int32_t>(std::max(ia, ib)));
              }
            }
          }
        } else {
          const int64_t l = left_[u];
          const int64_t r = right_[u];
          if (overlap2(&node_lo_[static_cast<std::size_t>(l) * 2],
                       &node_hi_[static_cast<std::size_t>(l) * 2],
                       &node_lo_[static_cast<std::size_t>(r) * 2],
                       &node_hi_[static_cast<std::size_t>(r) * 2], tol)) {
            stack.emplace_back(l, r);
          }
          stack.emplace_back(r, r);
          stack.emplace_back(l, l);
        }
      } else if (ul && vl) {
        for (int64_t a = start_[u]; a < stop_[u]; ++a) {
          const int64_t ia = order_[static_cast<std::size_t>(a)];
          for (int64_t b = start_[v]; b < stop_[v]; ++b) {
            const int64_t ib = order_[static_cast<std::size_t>(b)];
            if (overlap2(&lo_[static_cast<std::size_t>(ia) * 2],
                         &hi_[static_cast<std::size_t>(ia) * 2],
                         &lo_[static_cast<std::size_t>(ib) * 2],
                         &hi_[static_cast<std::size_t>(ib) * 2], tol)) {
              out.emplace_back(static_cast<int32_t>(std::min(ia, ib)),
                               static_cast<int32_t>(std::max(ia, ib)));
            }
          }
        }
      } else if (!ul && (vl || node_size_[u] >= node_size_[v])) {
        const int64_t l = left_[u];
        const int64_t r = right_[u];
        if (overlap2(&node_lo_[static_cast<std::size_t>(r) * 2],
                     &node_hi_[static_cast<std::size_t>(r) * 2],
                     &node_lo_[v * 2], &node_hi_[v * 2], tol)) {
          stack.emplace_back(r, v_s);
        }
        if (overlap2(&node_lo_[static_cast<std::size_t>(l) * 2],
                     &node_hi_[static_cast<std::size_t>(l) * 2],
                     &node_lo_[v * 2], &node_hi_[v * 2], tol)) {
          stack.emplace_back(l, v_s);
        }
      } else {
        const int64_t l = left_[v];
        const int64_t r = right_[v];
        if (overlap2(&node_lo_[u * 2], &node_hi_[u * 2],
                     &node_lo_[static_cast<std::size_t>(r) * 2],
                     &node_hi_[static_cast<std::size_t>(r) * 2], tol)) {
          stack.emplace_back(u_s, r);
        }
        if (overlap2(&node_lo_[u * 2], &node_hi_[u * 2],
                     &node_lo_[static_cast<std::size_t>(l) * 2],
                     &node_hi_[static_cast<std::size_t>(l) * 2], tol)) {
          stack.emplace_back(u_s, l);
        }
      }
    }
    std::sort(out.begin(), out.end());
    return out;
  }

  void query_point(const double p[2], double tol, std::vector<int32_t>& out) const {
    out.clear();
    if (item_count_ == 0) return;
    if (!overlap2(&node_lo_[0], &node_hi_[0], p, p, tol)) return;
    std::vector<int64_t> stack;
    stack.reserve(64);
    stack.push_back(0);
    while (!stack.empty()) {
      const std::size_t u = static_cast<std::size_t>(stack.back());
      stack.pop_back();
      if (left_[u] < 0) {
        for (int64_t k = start_[u]; k < stop_[u]; ++k) {
          const int64_t item = order_[static_cast<std::size_t>(k)];
          if (overlap2(&lo_[static_cast<std::size_t>(item) * 2],
                       &hi_[static_cast<std::size_t>(item) * 2], p, p, tol)) {
            out.push_back(static_cast<int32_t>(item));
          }
        }
      } else {
        const int64_t l = left_[u];
        const int64_t r = right_[u];
        if (overlap2(&node_lo_[static_cast<std::size_t>(r) * 2],
                     &node_hi_[static_cast<std::size_t>(r) * 2], p, p, tol)) {
          stack.push_back(r);
        }
        if (overlap2(&node_lo_[static_cast<std::size_t>(l) * 2],
                     &node_hi_[static_cast<std::size_t>(l) * 2], p, p, tol)) {
          stack.push_back(l);
        }
      }
    }
  }

 private:
  int64_t item_count_ = 0;
  int64_t node_count_ = 0;
  std::vector<double> lo_;
  std::vector<double> hi_;
  std::vector<double> node_lo_;
  std::vector<double> node_hi_;
  std::vector<double> node_size_;
  std::vector<int64_t> order_;
  std::vector<int64_t> start_;
  std::vector<int64_t> stop_;
  std::vector<int64_t> left_;
  std::vector<int64_t> right_;
};

// Unwrap point `curr` continuously relative to `prev` along periodic axes.
// Never collapses a full-period span (where |delta| is already a nonzero integer multiple
// of the period within `tol`).
std::array<double, 2> unwrap_step(const std::array<double, 2>& prev,
                                  const std::array<double, 2>& curr,
                                  const double periods[2], double tol) noexcept {
  std::array<double, 2> out = curr;
  for (int a = 0; a < 2; ++a) {
    if (periods[a] > 0.0) {
      const double delta = out[static_cast<std::size_t>(a)] - prev[static_cast<std::size_t>(a)];
      const double abs_delta = std::fabs(delta);
      if (abs_delta > 0.5 * periods[a]) {
        const double turns = std::round(-delta / periods[a]);
        const double unwrapped_delta = delta + turns * periods[a];
        if (std::fabs(unwrapped_delta) > tol * 4.0) {
          out[static_cast<std::size_t>(a)] += turns * periods[a];
        }
      }
    }
  }
  return out;
}

// Compute a guaranteed strictly-interior point for a polygon with holes:
// O(1) fast path for triangles and convex quads, O(n) scanline for general polygons/holes,
// and ear-clipping fallback.
std::array<double, 2> compute_interior_point(
    const std::vector<std::array<double, 2>>& vertices, const std::vector<int32_t>& outer_vids,
    const std::vector<std::vector<int32_t>>& hole_vids) {
  // O(1) zero-allocation fast path for triangles and convex quads without holes!
  if (hole_vids.empty() && outer_vids.size() == 3) {
    const auto& a = vertices[static_cast<std::size_t>(outer_vids[0])];
    const auto& b = vertices[static_cast<std::size_t>(outer_vids[1])];
    const auto& c = vertices[static_cast<std::size_t>(outer_vids[2])];
    constexpr double kThird = 1.0 / 3.0;
    return {snap_tiny((a[0] + b[0] + c[0]) * kThird), snap_tiny((a[1] + b[1] + c[1]) * kThird)};
  }
  if (hole_vids.empty() && outer_vids.size() == 4) {
    const auto& p0 = vertices[static_cast<std::size_t>(outer_vids[0])];
    const auto& p1 = vertices[static_cast<std::size_t>(outer_vids[1])];
    const auto& p2 = vertices[static_cast<std::size_t>(outer_vids[2])];
    const auto& p3 = vertices[static_cast<std::size_t>(outer_vids[3])];
    if (orient2d_filtered(p0.data(), p1.data(), p2.data()) > 0 &&
        orient2d_filtered(p1.data(), p2.data(), p3.data()) > 0 &&
        orient2d_filtered(p2.data(), p3.data(), p0.data()) > 0 &&
        orient2d_filtered(p3.data(), p0.data(), p1.data()) > 0) {
      return {snap_tiny(0.25 * (p0[0] + p1[0] + p2[0] + p3[0])),
              snap_tiny(0.25 * (p0[1] + p1[1] + p2[1] + p3[1]))};
    }
  }

  std::vector<std::array<double, 2>> outer_poly;
  outer_poly.reserve(outer_vids.size());
  for (int32_t v : outer_vids) outer_poly.push_back(vertices[static_cast<std::size_t>(v)]);

  std::vector<std::vector<std::array<double, 2>>> hole_polys(hole_vids.size());
  for (std::size_t h = 0; h < hole_vids.size(); ++h) {
    hole_polys[h].reserve(hole_vids[h].size());
    for (int32_t v : hole_vids[h]) {
      hole_polys[h].push_back(vertices[static_cast<std::size_t>(v)]);
    }
  }

  auto strictly_inside = [&](const std::array<double, 2>& p) -> bool {
    if (exact_winding_number_2d(p.data(), outer_poly) <= 0) return false;
    for (const auto& hp : hole_polys) {
      if (exact_winding_number_2d(p.data(), hp) != 0) return false;
    }
    return true;
  };

  // O(n log n) horizontal scanline midpoint: fast even for huge polygons with many holes!
  {
    std::vector<double> ys;
    ys.reserve(outer_poly.size());
    for (const auto& p : outer_poly) ys.push_back(p[1]);
    for (const auto& hp : hole_polys) {
      for (const auto& p : hp) ys.push_back(p[1]);
    }
    std::sort(ys.begin(), ys.end());
    ys.erase(std::unique(ys.begin(), ys.end()), ys.end());

    // Try middle y-band first, then expand outward for rapid hit.
    std::vector<double> xs;
    const std::size_t nbands = ys.size() >= 2 ? ys.size() - 1 : 0;
    const std::size_t mid_band = nbands / 2;
    for (std::size_t offset = 0; offset < nbands; ++offset) {
      const std::size_t yi = (offset % 2 == 0) ? (mid_band + offset / 2)
                                               : (mid_band - (offset + 1) / 2);
      if (yi + 1 >= ys.size()) continue;
      const double y_mid = 0.5 * (ys[yi] + ys[yi + 1]);
      if (y_mid == ys[yi] || y_mid == ys[yi + 1]) continue;
      xs.clear();
      auto collect_crossings = [&](const std::vector<std::array<double, 2>>& poly) {
        const std::size_t n = poly.size();
        for (std::size_t i = 0; i < n; ++i) {
          const auto& a = poly[i];
          const auto& b = poly[(i + 1) % n];
          if ((a[1] < y_mid && b[1] > y_mid) || (b[1] < y_mid && a[1] > y_mid)) {
            const double t = (y_mid - a[1]) / (b[1] - a[1]);
            xs.push_back(a[0] + t * (b[0] - a[0]));
          }
        }
      };
      collect_crossings(outer_poly);
      for (const auto& hp : hole_polys) collect_crossings(hp);
      std::sort(xs.begin(), xs.end());
      // Pick widest interior interval on this scanline for maximum boundary clearance.
      double best_gap = 0.0;
      std::array<double, 2> best_cand = {0.0, 0.0};
      bool has_cand = false;
      for (std::size_t xi = 0; xi + 1 < xs.size(); xi += 2) {
        const double gap = xs[xi + 1] - xs[xi];
        if (gap > best_gap) {
          const std::array<double, 2> cand = {snap_tiny(0.5 * (xs[xi] + xs[xi + 1])),
                                              snap_tiny(y_mid)};
          if (strictly_inside(cand)) {
            best_gap = gap;
            best_cand = cand;
            has_cand = true;
          }
        }
      }
      if (has_cand) return best_cand;
    }
  }

  // Fallback route: largest-area ear triangle centroid.
  const auto tris = triangulate_polygon_with_holes_2d(vertices, outer_vids, hole_vids);
  double best_area = -1.0;
  std::array<double, 2> best_pt = {0.0, 0.0};
  bool found = false;
  constexpr double kThird = 1.0 / 3.0;
  for (const auto& t : tris) {
    const auto& a = vertices[static_cast<std::size_t>(t[0])];
    const auto& b = vertices[static_cast<std::size_t>(t[1])];
    const auto& c = vertices[static_cast<std::size_t>(t[2])];
    const double area2 = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    if (area2 > best_area) {
      const std::array<double, 2> mid = {
          snap_tiny((a[0] + b[0] + c[0]) * kThird),
          snap_tiny((a[1] + b[1] + c[1]) * kThird),
      };
      if (strictly_inside(mid)) {
        best_area = area2;
        best_pt = mid;
        found = true;
      }
    }
  }
  if (found) return best_pt;

  // Last resort: vertex centroid of outer loop.
  double cx = 0.0;
  double cy = 0.0;
  for (const auto& p : outer_poly) {
    cx += p[0];
    cy += p[1];
  }
  const double inv = 1.0 / static_cast<double>(outer_poly.size());
  return {snap_tiny(cx * inv), snap_tiny(cy * inv)};
}

// Check if point `p` lies on any segment of `poly` within `tol`.
bool point_on_polygon_boundary(const double p[2], const std::vector<std::array<double, 2>>& poly,
                               double tol) noexcept {
  const double tol2 = tol * tol;
  const std::size_t n = poly.size();
  for (std::size_t i = 0; i < n; ++i) {
    double param = 0.0;
    if (point_segment_dist2_2d(p, poly[i].data(), poly[(i + 1) % n].data(), param) <= tol2) {
      return true;
    }
  }
  return false;
}

}  // namespace

// Exact Dan Sunday / Shewchuk orient2d winding number in 2D.
int32_t exact_winding_number_2d(const double point[2],
                                const std::vector<std::array<double, 2>>& loop_pts) {
  const std::size_t n = loop_pts.size();
  if (n < 3) return 0;
  int32_t wn = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const double* a = loop_pts[i].data();
    const double* b = loop_pts[(i + 1) % n].data();
    if (a[1] <= point[1]) {
      if (b[1] > point[1] && orient2d_filtered(a, b, point) > 0) {
        ++wn;
      }
    } else {
      if (b[1] <= point[1] && orient2d_filtered(a, b, point) < 0) {
        --wn;
      }
    }
  }
  return wn;
}

TrimArrangeResult TrimArrangement2D::arrange(const TrimArrangeInput& input) {
  GradualNearestScope fp_scope;
  TrimArrangeResult result;

  if (input.boundary_arcs.empty()) {
    result.status = TrimArrangeStatus::kInvalidInput;
    return result;
  }
  if (!std::isfinite(input.snap_tolerance) || input.snap_tolerance < 0.0 ||
      !std::isfinite(input.periods[0]) || input.periods[0] < 0.0 ||
      !std::isfinite(input.periods[1]) || input.periods[1] < 0.0) {
    result.status = TrimArrangeStatus::kInvalidInput;
    return result;
  }

  const double tol = input.snap_tolerance > 0.0 ? input.snap_tolerance : 1e-11;
  const double tol2 = tol * tol;
  const double periods[2] = {input.periods[0] > 0.0 ? input.periods[0] : 0.0,
                             input.periods[1] > 0.0 ? input.periods[1] : 0.0};

  // Validate all UV points in boundary and intersection arcs are finite (no NaN/Inf).
  for (const TrimArc2D& arc : input.boundary_arcs) {
    for (const auto& pt : arc.uv_points) {
      if (!std::isfinite(pt[0]) || !std::isfinite(pt[1])) {
        result.status = TrimArrangeStatus::kInvalidInput;
        return result;
      }
    }
  }
  for (const TrimArc2D& arc : input.intersection_arcs) {
    for (const auto& pt : arc.uv_points) {
      if (!std::isfinite(pt[0]) || !std::isfinite(pt[1])) {
        result.status = TrimArrangeStatus::kInvalidInput;
        return result;
      }
    }
  }

  // ------------------------------------------------------------------
  // Stage 1: Unwrap boundary loops & lift periodic segments cleanly.
  // ------------------------------------------------------------------
  struct AtomicSeg {
    std::array<double, 2> a{};
    std::array<double, 2> b{};
    int32_t src_va = -1;
    int32_t src_vb = -1;
    int32_t source_arc_id = -1;
    int32_t curve_id = -1;
    double t0 = 0.0;
    double t1 = 1.0;
    bool is_boundary = false;
    bool is_pole = false;
    int32_t loop_id = -1;
  };

  std::vector<AtomicSeg> segments;
  std::vector<std::vector<std::array<double, 2>>> lifted_boundary_loops;

  // Group boundary arcs by loop_id (preserving input order within each loop).
  std::vector<int32_t> loop_ids;
  for (const TrimArc2D& arc : input.boundary_arcs) {
    if (arc.uv_points.size() < 2) {
      result.status = TrimArrangeStatus::kInvalidInput;
      return result;
    }
    if (std::find(loop_ids.begin(), loop_ids.end(), arc.loop_id) == loop_ids.end()) {
      loop_ids.push_back(arc.loop_id);
    }
  }

  struct PeriodicBandLoop {
    std::vector<std::array<double, 2>> pts;
    int64_t turn_u = 0;
    int64_t turn_v = 0;
    int32_t loop_id = -1;
  };
  std::vector<PeriodicBandLoop> periodic_band_loops;

  constexpr double kInf = std::numeric_limits<double>::infinity();
  double sheet_min[2] = {kInf, kInf};
  double sheet_max[2] = {-kInf, -kInf};

  auto expand_sheet = [&](const std::array<double, 2>& p) {
    sheet_min[0] = std::min(sheet_min[0], p[0]);
    sheet_min[1] = std::min(sheet_min[1], p[1]);
    sheet_max[0] = std::max(sheet_max[0], p[0]);
    sheet_max[1] = std::max(sheet_max[1], p[1]);
  };

  auto emit_polyline_segments = [&](const std::vector<std::array<double, 2>>& pts,
                                    const TrimArc2D& arc, bool is_boundary) {
    const std::size_t m = pts.size() - 1;
    double total_len = 0.0;
    std::vector<double> cum(m + 1, 0.0);
    for (std::size_t i = 0; i < m; ++i) {
      total_len += std::sqrt(dist2_2d(pts[i].data(), pts[i + 1].data()));
      cum[i + 1] = total_len;
    }
    for (std::size_t i = 0; i < m; ++i) {
      if (dist2_2d(pts[i].data(), pts[i + 1].data()) <= 1e-30) continue;
      const double f0 = (total_len > 0.0) ? (cum[i] / total_len) : 0.0;
      const double f1 = (total_len > 0.0) ? (cum[i + 1] / total_len) : 1.0;
      AtomicSeg seg;
      seg.a = {snap_tiny(pts[i][0]), snap_tiny(pts[i][1])};
      seg.b = {snap_tiny(pts[i + 1][0]), snap_tiny(pts[i + 1][1])};
      seg.src_va = (i == 0) ? arc.start_vertex_id : -1;
      seg.src_vb = (i + 1 == m) ? arc.end_vertex_id : -1;
      seg.source_arc_id = arc.source_arc_id;
      seg.curve_id = arc.curve_id;
      seg.t0 = arc.t0 + f0 * (arc.t1 - arc.t0);
      seg.t1 = arc.t0 + f1 * (arc.t1 - arc.t0);
      seg.is_boundary = is_boundary;
      seg.is_pole = arc.is_pole;
      seg.loop_id = arc.loop_id;
      segments.push_back(seg);
    }
  };

  for (int32_t lid : loop_ids) {
    std::vector<const TrimArc2D*> arcs;
    for (const TrimArc2D& arc : input.boundary_arcs) {
      if (arc.loop_id == lid) arcs.push_back(&arc);
    }

    if (lid < 0) {
      // Unlabeled boundary arcs: unwrap each arc individually and verify closure globally below.
      for (const TrimArc2D* arc : arcs) {
        std::vector<std::array<double, 2>> pts;
        pts.reserve(arc->uv_points.size());
        pts.push_back(arc->uv_points[0]);
        expand_sheet(pts.back());
        for (std::size_t k = 1; k < arc->uv_points.size(); ++k) {
          pts.push_back(unwrap_step(pts.back(), arc->uv_points[k], periods, tol));
          expand_sheet(pts.back());
        }
        emit_polyline_segments(pts, *arc, true);
      }
      continue;
    }

    // Labeled boundary loop: if raw arcs already chain continuously and close in UV,
    // preserve their lifted canonical coordinates without altering full-period edges.
    bool raw_already_closed = true;
    for (std::size_t ai = 0; ai < arcs.size(); ++ai) {
      const auto& next_start = arcs[(ai + 1) % arcs.size()]->uv_points.front();
      if (dist2_2d(arcs[ai]->uv_points.back().data(), next_start.data()) > tol2 * 16.0) {
        raw_already_closed = false;
        break;
      }
    }

    std::vector<std::array<double, 2>> loop_poly;
    std::array<double, 2> cur = arcs[0]->uv_points[0];
    std::array<double, 2> loop_start = cur;
    expand_sheet(cur);

    for (std::size_t ai = 0; ai < arcs.size(); ++ai) {
      const TrimArc2D* arc = arcs[ai];
      std::vector<std::array<double, 2>> pts;
      pts.reserve(arc->uv_points.size());

      if (raw_already_closed) {
        for (const auto& p : arc->uv_points) {
          pts.push_back(p);
          expand_sheet(p);
        }
      } else {
        std::array<double, 2> a_start = arc->uv_points[0];
        double junction_shift[2] = {0.0, 0.0};
        if (ai > 0) {
          // Translate the entire next arc by whole periods to align its start vertex
          // with the previous arc's end vertex, while preserving integral turns inside
          // each individual arc via unwrap_step below.
          for (int a = 0; a < 2; ++a) {
            if (periods[a] > 0.0) {
              junction_shift[a] =
                  std::round((cur[static_cast<std::size_t>(a)] -
                              a_start[static_cast<std::size_t>(a)]) /
                             periods[a]) *
                  periods[a];
              a_start[static_cast<std::size_t>(a)] += junction_shift[a];
            }
          }
          // Check continuity between consecutive arcs of the same loop.
          if (dist2_2d(cur.data(), a_start.data()) > tol2 * 16.0) {
            result.status = TrimArrangeStatus::kOpenLoop;
            return result;
          }
          a_start = cur;
        }
        pts.push_back(a_start);
        for (std::size_t k = 1; k < arc->uv_points.size(); ++k) {
          const std::array<double, 2> shifted_pt = {
              arc->uv_points[k][0] + junction_shift[0],
              arc->uv_points[k][1] + junction_shift[1],
          };
          pts.push_back(unwrap_step(pts.back(), shifted_pt, periods, tol));
          expand_sheet(pts.back());
        }
      }
      cur = pts.back();
      for (std::size_t k = 0; k + 1 < pts.size(); ++k) loop_poly.push_back(pts[k]);
      emit_polyline_segments(pts, *arc, true);
    }

    // Check loop closure (exact or periodic wrap).
    const double gap2 = dist2_2d(cur.data(), loop_start.data());
    if (gap2 <= tol2 * 16.0) {
      if (loop_poly.size() >= 3) lifted_boundary_loops.push_back(std::move(loop_poly));
    } else {
      bool periodic_match = false;
      int64_t turn_u = 0;
      int64_t turn_v = 0;
      double res_u = cur[0] - loop_start[0];
      double res_v = cur[1] - loop_start[1];
      if (periods[0] > 0.0) {
        turn_u = static_cast<int64_t>(std::llround(res_u / periods[0]));
        res_u -= static_cast<double>(turn_u) * periods[0];
      }
      if (periods[1] > 0.0) {
        turn_v = static_cast<int64_t>(std::llround(res_v / periods[1]));
        res_v -= static_cast<double>(turn_v) * periods[1];
      }
      if ((turn_u != 0 || turn_v != 0) && (res_u * res_u + res_v * res_v) <= tol2 * 16.0) {
        periodic_match = true;
      }
      if (!periodic_match) {
        result.status = TrimArrangeStatus::kOpenLoop;
        return result;
      }
      loop_poly.push_back(cur);
      periodic_band_loops.push_back({std::move(loop_poly), turn_u, turn_v, lid});
    }
  }

  // Handle periodic band loops (e.g. cylinder without explicit seam edges): close with virtual seams.
  if (!periodic_band_loops.empty()) {
    int64_t sum_u = 0;
    int64_t sum_v = 0;
    for (const auto& bl : periodic_band_loops) {
      sum_u += bl.turn_u;
      sum_v += bl.turn_v;
    }
    if (sum_u != 0 || sum_v != 0 || periodic_band_loops.size() != 2) {
      result.status = TrimArrangeStatus::kOpenLoop;
      return result;
    }
    // Align b1 onto b0's periodic sheet so b1.start aligns with b0.end modulo periods.
    const auto& b0 = periodic_band_loops[0];
    auto b1 = periodic_band_loops[1];
    double shift[2] = {0.0, 0.0};
    if (periods[0] > 0.0 && b0.turn_u != 0) {
      shift[0] = std::round((b0.pts.back()[0] - b1.pts.front()[0]) / periods[0]) * periods[0];
    }
    if (periods[1] > 0.0 && b0.turn_v != 0) {
      shift[1] = std::round((b0.pts.back()[1] - b1.pts.front()[1]) / periods[1]) * periods[1];
    }
    if (shift[0] != 0.0 || shift[1] != 0.0) {
      for (auto& pt : b1.pts) {
        pt[0] += shift[0];
        pt[1] += shift[1];
        expand_sheet(pt);
      }
      for (auto& seg : segments) {
        if (seg.is_boundary && seg.loop_id == b1.loop_id) {
          seg.a[0] += shift[0];
          seg.a[1] += shift[1];
          seg.b[0] += shift[0];
          seg.b[1] += shift[1];
        }
      }
    }
    const auto p0_start = b0.pts.front();
    const auto p0_end = b0.pts.back();
    const auto p1_start = b1.pts.front();
    const auto p1_end = b1.pts.back();

    // Seam edge 1: b0.end -> b1.start; Seam edge 2: b1.end -> b0.start.
    auto add_seam = [&](const std::array<double, 2>& a, const std::array<double, 2>& b) {
      AtomicSeg seg;
      seg.a = {snap_tiny(a[0]), snap_tiny(a[1])};
      seg.b = {snap_tiny(b[0]), snap_tiny(b[1])};
      seg.is_boundary = true;
      seg.source_arc_id = -1;
      seg.curve_id = -1;
      segments.push_back(seg);
    };
    add_seam(p0_end, p1_start);
    add_seam(p1_end, p0_start);

    std::vector<std::array<double, 2>> closed_band;
    closed_band.insert(closed_band.end(), b0.pts.begin(), b0.pts.end());
    closed_band.insert(closed_band.end(), b1.pts.begin(), b1.pts.end());
    lifted_boundary_loops.push_back(std::move(closed_band));
  }

  if (segments.empty()) {
    result.status = TrimArrangeStatus::kInvalidInput;
    return result;
  }

  // Verify global boundary closure (every boundary vertex has balanced in-degree == out-degree).
  {
    struct BEnd {
      std::array<double, 2> pt;
      int32_t src_id;
      int8_t dir;  // +1 out, -1 in
    };
    std::vector<BEnd> bends;
    bends.reserve(segments.size() * 2);
    for (const AtomicSeg& s : segments) {
      if (!s.is_boundary) continue;
      bends.push_back({s.a, s.src_va, 1});
      bends.push_back({s.b, s.src_vb, -1});
    }
    const std::size_t bn = bends.size();
    std::vector<int32_t> parent(bn);
    std::iota(parent.begin(), parent.end(), 0);
    auto unite = [&](int32_t i, int32_t j) {
      const int32_t ri = topology::find_root(parent, i);
      const int32_t rj = topology::find_root(parent, j);
      if (ri != rj) parent[static_cast<std::size_t>(std::max(ri, rj))] = std::min(ri, rj);
    };
    if (bn <= 64) {
      for (std::size_t i = 0; i < bn; ++i) {
        for (std::size_t j = i + 1; j < bn; ++j) {
          if ((bends[i].src_id >= 0 && bends[i].src_id == bends[j].src_id) ||
              dist2_2d(bends[i].pt.data(), bends[j].pt.data()) <= tol2 * 16.0) {
            unite(static_cast<int32_t>(i), static_cast<int32_t>(j));
          }
        }
      }
    } else {
      std::vector<double> lo(bn * 2), hi(bn * 2);
      for (std::size_t i = 0; i < bn; ++i) {
        lo[i * 2 + 0] = bends[i].pt[0];
        lo[i * 2 + 1] = bends[i].pt[1];
        hi[i * 2 + 0] = bends[i].pt[0];
        hi[i * 2 + 1] = bends[i].pt[1];
      }
      FlatBvh2D pbvh;
      if (pbvh.build(lo, hi) != PHX_MC_OK) {
        result.status = TrimArrangeStatus::kUnresolved;
        return result;
      }
      for (const auto& [i, j] : pbvh.self_pairs(tol * 4.0)) {
        if (dist2_2d(bends[static_cast<std::size_t>(i)].pt.data(),
                     bends[static_cast<std::size_t>(j)].pt.data()) <= tol2 * 16.0) {
          unite(i, j);
        }
      }
      // Also merge matching source vertex IDs.
      std::vector<std::pair<int32_t, int32_t>> id_list;
      for (std::size_t i = 0; i < bn; ++i) {
        if (bends[i].src_id >= 0) id_list.emplace_back(bends[i].src_id, static_cast<int32_t>(i));
      }
      std::sort(id_list.begin(), id_list.end());
      for (std::size_t k = 1; k < id_list.size(); ++k) {
        if (id_list[k].first == id_list[k - 1].first) {
          unite(id_list[k - 1].second, id_list[k].second);
        }
      }
    }

    std::vector<int32_t> balance(bn, 0);
    for (std::size_t i = 0; i < bn; ++i) {
      const int32_t r = topology::find_root(parent, static_cast<int32_t>(i));
      balance[static_cast<std::size_t>(r)] += bends[i].dir;
    }
    for (int32_t bal : balance) {
      if (bal != 0) {
        result.status = TrimArrangeStatus::kOpenLoop;
        return result;
      }
    }

    // If unlabeled boundary arcs were supplied, trace lifted_boundary_loops from them now.
    if (lifted_boundary_loops.empty()) {
      std::vector<int32_t> b_vmap(bn, -1);
      std::vector<std::array<double, 2>> b_verts;
      for (std::size_t i = 0; i < bn; ++i) {
        const int32_t r = topology::find_root(parent, static_cast<int32_t>(i));
        if (b_vmap[static_cast<std::size_t>(r)] < 0) {
          b_vmap[static_cast<std::size_t>(r)] = static_cast<int32_t>(b_verts.size());
          b_verts.push_back(bends[static_cast<std::size_t>(r)].pt);
        }
      }
      const std::size_t bseg_count = bn / 2;
      std::vector<std::vector<std::pair<int32_t, std::size_t>>> out_edges(b_verts.size());
      for (std::size_t s = 0; s < bseg_count; ++s) {
        const int32_t u = b_vmap[static_cast<std::size_t>(
            topology::find_root(parent, static_cast<int32_t>(s * 2)))];
        const int32_t v = b_vmap[static_cast<std::size_t>(
            topology::find_root(parent, static_cast<int32_t>(s * 2 + 1)))];
        if (u != v) out_edges[static_cast<std::size_t>(u)].emplace_back(v, s);
      }
      std::vector<uint8_t> used_seg(bseg_count, 0);
      for (std::size_t s = 0; s < bseg_count; ++s) {
        if (used_seg[s] != 0) continue;
        std::vector<std::array<double, 2>> poly;
        int32_t u = b_vmap[static_cast<std::size_t>(
            topology::find_root(parent, static_cast<int32_t>(s * 2)))];
        int32_t v = b_vmap[static_cast<std::size_t>(
            topology::find_root(parent, static_cast<int32_t>(s * 2 + 1)))];
        if (u == v) continue;
        used_seg[s] = 1;
        poly.push_back(b_verts[static_cast<std::size_t>(u)]);
        int32_t cur_v = v;
        while (cur_v != u) {
          poly.push_back(b_verts[static_cast<std::size_t>(cur_v)]);
          bool advanced = false;
          for (const auto& [nxt, sid] : out_edges[static_cast<std::size_t>(cur_v)]) {
            if (used_seg[sid] == 0) {
              used_seg[sid] = 1;
              cur_v = nxt;
              advanced = true;
              break;
            }
          }
          if (!advanced) break;
        }
        if (poly.size() >= 3) lifted_boundary_loops.push_back(std::move(poly));
      }
    }
  }

  // Guard against degenerate tiny periods spanning excessive sheet copies on the boundary itself.
  constexpr int64_t kMaxPeriodicCopies = 1024;
  for (int a = 0; a < 2; ++a) {
    if (periods[a] > 0.0) {
      const double span = sheet_max[a] - sheet_min[a];
      if (!std::isfinite(span) ||
          span > static_cast<double>(kMaxPeriodicCopies) * periods[a]) {
        result.status = TrimArrangeStatus::kUnresolved;
        return result;
      }
    }
  }

  // Lift incoming intersection arcs into all canonical periodic sheet copies overlapping boundary.
  for (const TrimArc2D& arc : input.intersection_arcs) {
    if (arc.uv_points.size() < 2) continue;
    std::vector<std::array<double, 2>> unwrapped;
    unwrapped.reserve(arc.uv_points.size());
    unwrapped.push_back(arc.uv_points[0]);
    for (std::size_t k = 1; k < arc.uv_points.size(); ++k) {
      unwrapped.push_back(unwrap_step(unwrapped.back(), arc.uv_points[k], periods, tol));
    }

    double arc_min[2] = {kInf, kInf};
    double arc_max[2] = {-kInf, -kInf};
    for (const auto& p : unwrapped) {
      arc_min[0] = std::min(arc_min[0], p[0]);
      arc_min[1] = std::min(arc_min[1], p[1]);
      arc_max[0] = std::max(arc_max[0], p[0]);
      arc_max[1] = std::max(arc_max[1], p[1]);
    }

    constexpr double kMaxSheetIndex = 1e6;
    int64_t ku_lo = 0, ku_hi = 0;
    int64_t kv_lo = 0, kv_hi = 0;
    if (periods[0] > 0.0) {
      const double lo_f = std::floor((sheet_min[0] - tol - arc_max[0]) / periods[0]);
      const double hi_f = std::ceil((sheet_max[0] + tol - arc_min[0]) / periods[0]);
      if (!std::isfinite(lo_f) || !std::isfinite(hi_f) || std::fabs(lo_f) > kMaxSheetIndex ||
          std::fabs(hi_f) > kMaxSheetIndex || (hi_f - lo_f) > static_cast<double>(kMaxPeriodicCopies)) {
        result.status = TrimArrangeStatus::kUnresolved;
        return result;
      }
      ku_lo = static_cast<int64_t>(lo_f);
      ku_hi = static_cast<int64_t>(hi_f);
      // Clamp shifts to exact overlapping range.
      while (ku_lo <= ku_hi && arc_max[0] + static_cast<double>(ku_lo) * periods[0] < sheet_min[0] - tol) {
        ++ku_lo;
      }
      while (ku_hi >= ku_lo && arc_min[0] + static_cast<double>(ku_hi) * periods[0] > sheet_max[0] + tol) {
        --ku_hi;
      }
    }
    if (periods[1] > 0.0) {
      const double lo_f = std::floor((sheet_min[1] - tol - arc_max[1]) / periods[1]);
      const double hi_f = std::ceil((sheet_max[1] + tol - arc_min[1]) / periods[1]);
      if (!std::isfinite(lo_f) || !std::isfinite(hi_f) || std::fabs(lo_f) > kMaxSheetIndex ||
          std::fabs(hi_f) > kMaxSheetIndex || (hi_f - lo_f) > static_cast<double>(kMaxPeriodicCopies)) {
        result.status = TrimArrangeStatus::kUnresolved;
        return result;
      }
      kv_lo = static_cast<int64_t>(lo_f);
      kv_hi = static_cast<int64_t>(hi_f);
      while (kv_lo <= kv_hi && arc_max[1] + static_cast<double>(kv_lo) * periods[1] < sheet_min[1] - tol) {
        ++kv_lo;
      }
      while (kv_hi >= kv_lo && arc_min[1] + static_cast<double>(kv_hi) * periods[1] > sheet_max[1] + tol) {
        --kv_hi;
      }
    }
    const int64_t nu_copies = (ku_hi >= ku_lo) ? (ku_hi - ku_lo + 1) : 0;
    const int64_t nv_copies = (kv_hi >= kv_lo) ? (kv_hi - kv_lo + 1) : 0;
    if (nu_copies > kMaxPeriodicCopies || nv_copies > kMaxPeriodicCopies ||
        nu_copies * nv_copies > kMaxPeriodicCopies) {
      result.status = TrimArrangeStatus::kUnresolved;
      return result;
    }

    for (int64_t ku = ku_lo; ku <= ku_hi; ++ku) {
      for (int64_t kv = kv_lo; kv <= kv_hi; ++kv) {
        std::vector<std::array<double, 2>> shifted = unwrapped;
        const double du = static_cast<double>(ku) * periods[0];
        const double dv = static_cast<double>(kv) * periods[1];
        if (du != 0.0 || dv != 0.0) {
          for (auto& p : shifted) {
            p[0] += du;
            p[1] += dv;
          }
        }
        emit_polyline_segments(shifted, arc, false);
      }
    }
  }

  // ------------------------------------------------------------------
  // Stage 2: BVH broad-phase + Exact Shewchuk orient2d segment splitting.
  // ------------------------------------------------------------------
  const std::size_t nseg = segments.size();
  std::vector<std::pair<int32_t, int32_t>> cand_pairs;
  if (nseg <= 16) {
    for (std::size_t i = 0; i < nseg; ++i) {
      for (std::size_t j = i + 1; j < nseg; ++j) {
        const auto& sa = segments[i];
        const auto& sb = segments[j];
        const double amin[2] = {std::min(sa.a[0], sa.b[0]), std::min(sa.a[1], sa.b[1])};
        const double amax[2] = {std::max(sa.a[0], sa.b[0]), std::max(sa.a[1], sa.b[1])};
        const double bmin[2] = {std::min(sb.a[0], sb.b[0]), std::min(sb.a[1], sb.b[1])};
        const double bmax[2] = {std::max(sb.a[0], sb.b[0]), std::max(sb.a[1], sb.b[1])};
        if (FlatBvh2D::overlap2(amin, amax, bmin, bmax, tol)) {
          cand_pairs.emplace_back(static_cast<int32_t>(i), static_cast<int32_t>(j));
        }
      }
    }
  } else {
    std::vector<double> lo(nseg * 2), hi(nseg * 2);
    for (std::size_t i = 0; i < nseg; ++i) {
      lo[i * 2 + 0] = std::min(segments[i].a[0], segments[i].b[0]);
      lo[i * 2 + 1] = std::min(segments[i].a[1], segments[i].b[1]);
      hi[i * 2 + 0] = std::max(segments[i].a[0], segments[i].b[0]);
      hi[i * 2 + 1] = std::max(segments[i].a[1], segments[i].b[1]);
    }
    FlatBvh2D sbvh;
    if (sbvh.build(lo, hi) != PHX_MC_OK) {
      result.status = TrimArrangeStatus::kUnresolved;
      return result;
    }
    cand_pairs = sbvh.self_pairs(tol);
  }

  // Raw vertex pool: first 2*nseg entries are segment endpoints (priority for canonical coords),
  // followed by computed crossing points.
  struct RawVertex {
    std::array<double, 2> pt{};
    int32_t source_id = -1;
    int32_t priority = 2;  // 0 = boundary with source_id, 1 = boundary, 2 = cut endpoint, 3 = crossing
  };
  std::vector<RawVertex> raw_verts;
  raw_verts.reserve(nseg * 2 + cand_pairs.size());

  struct SplitPoint {
    double param = 0.0;
    int32_t raw_vid = -1;
  };
  std::vector<std::vector<SplitPoint>> seg_splits(nseg);

  for (std::size_t i = 0; i < nseg; ++i) {
    const AtomicSeg& s = segments[i];
    const int32_t va = static_cast<int32_t>(raw_verts.size());
    raw_verts.push_back({s.a, s.src_va, s.is_boundary ? (s.src_va >= 0 ? 0 : 1) : 2});
    const int32_t vb = static_cast<int32_t>(raw_verts.size());
    raw_verts.push_back({s.b, s.src_vb, s.is_boundary ? (s.src_vb >= 0 ? 0 : 1) : 2});
    seg_splits[i].push_back({0.0, va});
    seg_splits[i].push_back({1.0, vb});
  }

  auto try_add_endpoint_split = [&](std::size_t target_seg, int32_t probe_vid) -> bool {
    const AtomicSeg& ts = segments[target_seg];
    const auto& pt = raw_verts[static_cast<std::size_t>(probe_vid)].pt;
    if (dist2_2d(pt.data(), ts.a.data()) <= tol2 || dist2_2d(pt.data(), ts.b.data()) <= tol2) {
      return false;
    }
    double param = 0.0;
    const double d2 = point_segment_dist2_2d(pt.data(), ts.a.data(), ts.b.data(), param);
    if (d2 <= tol2 && param > 0.0 && param < 1.0) {
      seg_splits[target_seg].push_back({param, probe_vid});
      return true;
    }
    return false;
  };

  for (const auto& [i_idx, j_idx] : cand_pairs) {
    const std::size_t i = static_cast<std::size_t>(i_idx);
    const std::size_t j = static_cast<std::size_t>(j_idx);
    const AtomicSeg& sa = segments[i];
    const AtomicSeg& sb = segments[j];
    const int32_t va = static_cast<int32_t>(i * 2);
    const int32_t vb = static_cast<int32_t>(i * 2 + 1);
    const int32_t vc = static_cast<int32_t>(j * 2);
    const int32_t vd = static_cast<int32_t>(j * 2 + 1);

    const bool share_end =
        (sa.src_va >= 0 && (sa.src_va == sb.src_va || sa.src_va == sb.src_vb)) ||
        (sa.src_vb >= 0 && (sa.src_vb == sb.src_va || sa.src_vb == sb.src_vb)) ||
        dist2_2d(sa.a.data(), sb.a.data()) <= tol2 || dist2_2d(sa.a.data(), sb.b.data()) <= tol2 ||
        dist2_2d(sa.b.data(), sb.a.data()) <= tol2 || dist2_2d(sa.b.data(), sb.b.data()) <= tol2;

    const int o1 = orient2d_filtered(sa.a.data(), sa.b.data(), sb.a.data());
    const int o2 = orient2d_filtered(sa.a.data(), sa.b.data(), sb.b.data());
    const int o3 = orient2d_filtered(sb.a.data(), sb.b.data(), sa.a.data());
    const int o4 = orient2d_filtered(sb.a.data(), sb.b.data(), sa.b.data());

    // Endpoint-on-segment / collinear overlap splits.
    const bool hit_c = try_add_endpoint_split(i, vc);
    const bool hit_d = try_add_endpoint_split(i, vd);
    const bool hit_a = try_add_endpoint_split(j, va);
    const bool hit_b = try_add_endpoint_split(j, vb);

    if (hit_c || hit_d || hit_a || hit_b) {
      // Check non-collinear boundary T-junction self-intersection.
      if (sa.is_boundary && sb.is_boundary && input.reject_boundary_self_intersection) {
        const bool collinear = (o1 == 0 && o2 == 0) || (o3 == 0 && o4 == 0);
        if (!collinear && !share_end) {
          result.status = TrimArrangeStatus::kSelfIntersecting;
          return result;
        }
      }
      continue;
    }

    if (share_end) continue;

    // Proper interior crossing detected by exact Shewchuk orient2d.
    if (o1 * o2 < 0 && o3 * o4 < 0) {
      if (sa.is_boundary && sb.is_boundary && input.reject_boundary_self_intersection) {
        result.status = TrimArrangeStatus::kSelfIntersecting;
        return result;
      }
      const double abx = sa.b[0] - sa.a[0];
      const double aby = sa.b[1] - sa.a[1];
      const double cdx = sb.b[0] - sb.a[0];
      const double cdy = sb.b[1] - sb.a[1];
      const double denom = abx * cdy - aby * cdx;
      if (denom == 0.0) {
        result.status = TrimArrangeStatus::kUnresolved;
        return result;
      }
      const double acx = sb.a[0] - sa.a[0];
      const double acy = sb.a[1] - sa.a[1];
      const double s_param = std::clamp((acx * cdy - acy * cdx) / denom, 0.0, 1.0);
      const double t_param = std::clamp((acx * aby - acy * abx) / denom, 0.0, 1.0);
      // Canonical intersection point from the lower-indexed segment i.
      const std::array<double, 2> xpt = {
          snap_tiny(sa.a[0] + s_param * abx),
          snap_tiny(sa.a[1] + s_param * aby),
      };
      const int32_t xvid = static_cast<int32_t>(raw_verts.size());
      raw_verts.push_back({xpt, -1, 3});
      seg_splits[i].push_back({s_param, xvid});
      seg_splits[j].push_back({t_param, xvid});
    }
  }

  // ------------------------------------------------------------------
  // Stage 3: Deterministic vertex merging, splitting & collinear deduplication.
  // ------------------------------------------------------------------
  const std::size_t nv_raw = raw_verts.size();
  std::vector<int32_t> vparent(nv_raw);
  std::iota(vparent.begin(), vparent.end(), 0);

  auto better_rep = [&](int32_t a, int32_t b) -> bool {
    const RawVertex& ra = raw_verts[static_cast<std::size_t>(a)];
    const RawVertex& rb = raw_verts[static_cast<std::size_t>(b)];
    if (ra.priority != rb.priority) return ra.priority < rb.priority;
    if (ra.source_id != rb.source_id) {
      if (ra.source_id >= 0 && rb.source_id >= 0) return ra.source_id < rb.source_id;
      return ra.source_id >= 0;
    }
    return a < b;
  };
  auto unite_v = [&](int32_t a, int32_t b) {
    const int32_t ra = topology::find_root(vparent, a);
    const int32_t rb = topology::find_root(vparent, b);
    if (ra == rb) return;
    if (better_rep(ra, rb)) {
      vparent[static_cast<std::size_t>(rb)] = ra;
    } else {
      vparent[static_cast<std::size_t>(ra)] = rb;
    }
  };

  // Merge by shared topological source vertex ID first.
  {
    std::vector<std::pair<int32_t, int32_t>> by_src;
    for (std::size_t i = 0; i < nv_raw; ++i) {
      if (raw_verts[i].source_id >= 0) {
        by_src.emplace_back(raw_verts[i].source_id, static_cast<int32_t>(i));
      }
    }
    std::sort(by_src.begin(), by_src.end());
    for (std::size_t k = 1; k < by_src.size(); ++k) {
      if (by_src[k].first == by_src[k - 1].first) {
        unite_v(by_src[k - 1].second, by_src[k].second);
      }
    }
  }

  // Geometric merge within snap_tolerance: pre-sort exact coordinates first so duplicate
  // corners collapse in O(N log N) before 2D BVH tolerance welding.
  if (nv_raw <= 32) {
    for (std::size_t i = 0; i < nv_raw; ++i) {
      for (std::size_t j = i + 1; j < nv_raw; ++j) {
        if (dist2_2d(raw_verts[i].pt.data(), raw_verts[j].pt.data()) <= tol2) {
          unite_v(static_cast<int32_t>(i), static_cast<int32_t>(j));
        }
      }
    }
  } else {
    std::vector<int32_t> order(nv_raw);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
      const auto& pa = raw_verts[static_cast<std::size_t>(a)].pt;
      const auto& pb = raw_verts[static_cast<std::size_t>(b)].pt;
      if (pa[0] != pb[0]) return pa[0] < pb[0];
      if (pa[1] != pb[1]) return pa[1] < pb[1];
      return a < b;
    });
    std::vector<int32_t> uniq_reps;
    uniq_reps.reserve(nv_raw / 2 + 16);
    for (std::size_t k = 0; k < nv_raw; ++k) {
      const int32_t cur = order[k];
      if (!uniq_reps.empty() &&
          raw_verts[static_cast<std::size_t>(cur)].pt ==
              raw_verts[static_cast<std::size_t>(uniq_reps.back())].pt) {
        unite_v(uniq_reps.back(), cur);
      } else {
        uniq_reps.push_back(cur);
      }
    }
    const std::size_t nu = uniq_reps.size();
    std::vector<double> plo(nu * 2), phi(nu * 2);
    for (std::size_t i = 0; i < nu; ++i) {
      const auto& pt = raw_verts[static_cast<std::size_t>(uniq_reps[i])].pt;
      plo[i * 2 + 0] = pt[0];
      plo[i * 2 + 1] = pt[1];
      phi[i * 2 + 0] = pt[0];
      phi[i * 2 + 1] = pt[1];
    }
    FlatBvh2D pbvh;
    if (pbvh.build(plo, phi) != PHX_MC_OK) {
      result.status = TrimArrangeStatus::kUnresolved;
      return result;
    }
    for (const auto& [i, j] : pbvh.self_pairs(tol)) {
      const int32_t ri = uniq_reps[static_cast<std::size_t>(i)];
      const int32_t rj = uniq_reps[static_cast<std::size_t>(j)];
      if (dist2_2d(raw_verts[static_cast<std::size_t>(ri)].pt.data(),
                   raw_verts[static_cast<std::size_t>(rj)].pt.data()) <= tol2) {
        unite_v(ri, rj);
      }
    }
  }

  // Assign canonical compact vertex indices sorted by (u, v).
  std::vector<int32_t> roots;
  roots.reserve(nv_raw);
  for (std::size_t i = 0; i < nv_raw; ++i) {
    if (topology::find_root(vparent, static_cast<int32_t>(i)) == static_cast<int32_t>(i)) {
      roots.push_back(static_cast<int32_t>(i));
    }
  }
  std::sort(roots.begin(), roots.end(), [&](int32_t a, int32_t b) {
    const auto& pa = raw_verts[static_cast<std::size_t>(a)].pt;
    const auto& pb = raw_verts[static_cast<std::size_t>(b)].pt;
    if (pa[0] != pb[0]) return pa[0] < pb[0];
    if (pa[1] != pb[1]) return pa[1] < pb[1];
    return a < b;
  });

  std::vector<int32_t> raw_to_canon(nv_raw, -1);
  result.vertices.reserve(roots.size());
  result.vertex_source_ids.reserve(roots.size());
  for (std::size_t ci = 0; ci < roots.size(); ++ci) {
    const int32_t r = roots[ci];
    raw_to_canon[static_cast<std::size_t>(r)] = static_cast<int32_t>(ci);
    result.vertices.push_back(raw_verts[static_cast<std::size_t>(r)].pt);
    result.vertex_source_ids.push_back(raw_verts[static_cast<std::size_t>(r)].source_id);
  }
  for (std::size_t i = 0; i < nv_raw; ++i) {
    const int32_t r = topology::find_root(vparent, static_cast<int32_t>(i));
    raw_to_canon[i] = raw_to_canon[static_cast<std::size_t>(r)];
  }

  // Emit atomic split sub-segments and deduplicate canonical undirected edges.
  struct UndirectedEdge {
    uint64_t key = 0;
    int32_t u = -1;
    int32_t v = -1;
    int32_t source_arc_id = -1;
    int32_t curve_id = -1;
    double t0 = 0.0;
    double t1 = 1.0;
    bool from_boundary = false;
    bool canonical_forward = true;  // true if source arc goes u->v
    std::vector<int32_t> all_parent_arcs;
    bool alive = true;
  };

  struct RawSubEdge {
    uint64_t key = 0;
    int32_t u = -1;
    int32_t v = -1;
    int32_t source_arc_id = -1;
    int32_t curve_id = -1;
    double t0 = 0.0;
    double t1 = 1.0;
    bool from_boundary = false;
    bool forward = true;
  };
  std::vector<RawSubEdge> raw_edges;
  raw_edges.reserve(nseg * 2);

  for (std::size_t i = 0; i < nseg; ++i) {
    const AtomicSeg& seg = segments[i];
    auto& sp = seg_splits[i];
    std::sort(sp.begin(), sp.end(), [](const SplitPoint& a, const SplitPoint& b) {
      if (a.param != b.param) return a.param < b.param;
      return a.raw_vid < b.raw_vid;
    });
    for (std::size_t k = 0; k + 1 < sp.size(); ++k) {
      const int32_t ca = raw_to_canon[static_cast<std::size_t>(sp[k].raw_vid)];
      const int32_t cb = raw_to_canon[static_cast<std::size_t>(sp[k + 1].raw_vid)];
      if (ca == cb) continue;
      const double sub_t0 = seg.t0 + sp[k].param * (seg.t1 - seg.t0);
      const double sub_t1 = seg.t0 + sp[k + 1].param * (seg.t1 - seg.t0);
      const int32_t u = std::min(ca, cb);
      const int32_t v = std::max(ca, cb);
      raw_edges.push_back({topology::undirected_edge(u, v), u, v, seg.source_arc_id, seg.curve_id,
                           sub_t0, sub_t1, seg.is_boundary, (ca == u)});
    }
  }

  std::sort(raw_edges.begin(), raw_edges.end(), [](const RawSubEdge& a, const RawSubEdge& b) {
    if (a.key != b.key) return a.key < b.key;
    if (a.from_boundary != b.from_boundary) return a.from_boundary > b.from_boundary;
    if (a.source_arc_id != b.source_arc_id) return a.source_arc_id < b.source_arc_id;
    return a.curve_id < b.curve_id;
  });

  std::vector<UndirectedEdge> uedges;
  uedges.reserve(raw_edges.size());
  for (std::size_t i = 0; i < raw_edges.size();) {
    std::size_t j = i + 1;
    while (j < raw_edges.size() && raw_edges[j].key == raw_edges[i].key) ++j;
    const RawSubEdge& best = raw_edges[i];
    UndirectedEdge ue;
    ue.key = best.key;
    ue.u = best.u;
    ue.v = best.v;
    ue.source_arc_id = best.source_arc_id;
    ue.curve_id = best.curve_id;
    ue.t0 = best.t0;
    ue.t1 = best.t1;
    ue.from_boundary = best.from_boundary;
    ue.canonical_forward = best.forward;
    for (std::size_t k = i; k < j; ++k) {
      if (raw_edges[k].source_arc_id >= 0) ue.all_parent_arcs.push_back(raw_edges[k].source_arc_id);
    }
    std::sort(ue.all_parent_arcs.begin(), ue.all_parent_arcs.end());
    ue.all_parent_arcs.erase(std::unique(ue.all_parent_arcs.begin(), ue.all_parent_arcs.end()),
                             ue.all_parent_arcs.end());
    uedges.push_back(std::move(ue));
    i = j;
  }

  // Iteratively prune dead-end degree-1 non-boundary spurs so DCEL cycles stay clean.
  const std::size_t nv = result.vertices.size();
  {
    std::vector<std::vector<int32_t>> vinc(nv);
    std::vector<int32_t> deg(nv, 0);
    for (std::size_t e = 0; e < uedges.size(); ++e) {
      vinc[static_cast<std::size_t>(uedges[e].u)].push_back(static_cast<int32_t>(e));
      vinc[static_cast<std::size_t>(uedges[e].v)].push_back(static_cast<int32_t>(e));
      ++deg[static_cast<std::size_t>(uedges[e].u)];
      ++deg[static_cast<std::size_t>(uedges[e].v)];
    }
    std::vector<int32_t> queue;
    for (std::size_t v = 0; v < nv; ++v) {
      if (deg[v] == 1) queue.push_back(static_cast<int32_t>(v));
    }
    while (!queue.empty()) {
      const int32_t v = queue.back();
      queue.pop_back();
      if (deg[static_cast<std::size_t>(v)] != 1) continue;
      for (int32_t eid : vinc[static_cast<std::size_t>(v)]) {
        UndirectedEdge& ue = uedges[static_cast<std::size_t>(eid)];
        if (!ue.alive || ue.from_boundary) continue;
        ue.alive = false;
        const int32_t other = (ue.u == v) ? ue.v : ue.u;
        --deg[static_cast<std::size_t>(v)];
        --deg[static_cast<std::size_t>(other)];
        if (deg[static_cast<std::size_t>(other)] == 1) queue.push_back(other);
      }
    }
  }

  // Compact alive undirected edges.
  std::vector<UndirectedEdge> alive_edges;
  alive_edges.reserve(uedges.size());
  for (auto& ue : uedges) {
    if (ue.alive) alive_edges.push_back(std::move(ue));
  }
  if (alive_edges.empty()) {
    result.status = TrimArrangeStatus::kOpenLoop;
    return result;
  }

  // ------------------------------------------------------------------
  // Stage 4: Planar DCEL / Half-Edge Graph with Exact Angular Ordering.
  // ------------------------------------------------------------------
  struct HalfEdge {
    int32_t origin = -1;
    int32_t target = -1;
    int32_t edge_idx = -1;
    int32_t next = -1;
  };
  const std::size_t ne = alive_edges.size();
  const std::size_t nhe = ne * 2;
  std::vector<HalfEdge> half_edges(nhe);
  std::vector<std::vector<int32_t>> outgoing(nv);

  for (std::size_t e = 0; e < ne; ++e) {
    const int32_t h0 = static_cast<int32_t>(e * 2);
    const int32_t h1 = static_cast<int32_t>(e * 2 + 1);
    half_edges[static_cast<std::size_t>(h0)] = {alive_edges[e].u, alive_edges[e].v,
                                                static_cast<int32_t>(e), -1};
    half_edges[static_cast<std::size_t>(h1)] = {alive_edges[e].v, alive_edges[e].u,
                                                static_cast<int32_t>(e), -1};
    outgoing[static_cast<std::size_t>(alive_edges[e].u)].push_back(h0);
    outgoing[static_cast<std::size_t>(alive_edges[e].v)].push_back(h1);
  }

  // Sort outgoing half-edges strictly CCW around every vertex using exact quadrant + orient2d.
  auto half_plane_2d = [](const double o[2], const double p[2]) -> int {
    const double dx = p[0] - o[0];
    const double dy = p[1] - o[1];
    return (dy > 0.0 || (dy == 0.0 && dx > 0.0)) ? 0 : 1;
  };

  for (std::size_t v = 0; v < nv; ++v) {
    auto& list = outgoing[v];
    if (list.size() <= 1) continue;
    const double* o = result.vertices[v].data();
    std::sort(list.begin(), list.end(), [&](int32_t ha, int32_t hb) {
      const double* pa = result.vertices[static_cast<std::size_t>(half_edges[static_cast<std::size_t>(ha)].target)].data();
      const double* pb = result.vertices[static_cast<std::size_t>(half_edges[static_cast<std::size_t>(hb)].target)].data();
      const int hpa = half_plane_2d(o, pa);
      const int hpb = half_plane_2d(o, pb);
      if (hpa != hpb) return hpa < hpb;
      const int ori = orient2d_filtered(o, pa, pb);
      if (ori != 0) return ori > 0;
      return ha < hb;
    });
  }

  // Link next pointers: sharpest LEFT turn from incoming h = immediately CW from twin(h).
  std::vector<int32_t> pos_in_out(nhe, 0);
  for (std::size_t v = 0; v < nv; ++v) {
    const auto& list = outgoing[v];
    for (std::size_t k = 0; k < list.size(); ++k) {
      pos_in_out[static_cast<std::size_t>(list[k])] = static_cast<int32_t>(k);
    }
  }
  for (std::size_t h = 0; h < nhe; ++h) {
    const int32_t twin = static_cast<int32_t>(h ^ 1u);
    const std::size_t v = static_cast<std::size_t>(half_edges[h].target);
    const auto& list = outgoing[v];
    const std::size_t deg = list.size();
    const std::size_t pos = static_cast<std::size_t>(pos_in_out[static_cast<std::size_t>(twin)]);
    half_edges[h].next = list[(pos + deg - 1) % deg];
  }

  // ------------------------------------------------------------------
  // Stage 5: Extract minimal cycles, classify holes, compute interior points & filter.
  // ------------------------------------------------------------------
  struct Cycle {
    std::vector<int32_t> he_indices;
    std::vector<int32_t> vids;
    std::vector<std::array<double, 2>> poly;
    double signed_area = 0.0;
    double bbox_min[2] = {0.0, 0.0};
    double bbox_max[2] = {0.0, 0.0};
  };

  std::vector<uint8_t> he_visited(nhe, 0);
  std::vector<Cycle> pos_cycles;
  std::vector<Cycle> neg_cycles;

  const double sheet_diag =
      std::sqrt((sheet_max[0] - sheet_min[0]) * (sheet_max[0] - sheet_min[0]) +
                (sheet_max[1] - sheet_min[1]) * (sheet_max[1] - sheet_min[1]));
  const double area_eps = 1e-18 * std::max(1.0, sheet_diag * sheet_diag);

  for (std::size_t h = 0; h < nhe; ++h) {
    if (he_visited[h] != 0) continue;
    std::vector<int32_t> cyc;
    int32_t cur = static_cast<int32_t>(h);
    while (he_visited[static_cast<std::size_t>(cur)] == 0) {
      he_visited[static_cast<std::size_t>(cur)] = 1;
      cyc.push_back(cur);
      cur = half_edges[static_cast<std::size_t>(cur)].next;
    }

    // Strip any antenna/filament (back-to-back twin pairs h, twin(h)) from the cycle.
    bool changed = true;
    while (changed && cyc.size() >= 2) {
      changed = false;
      std::vector<int32_t> stripped;
      stripped.reserve(cyc.size());
      for (int32_t he_id : cyc) {
        if (!stripped.empty() && (stripped.back() ^ 1) == he_id) {
          stripped.pop_back();
          changed = true;
        } else {
          stripped.push_back(he_id);
        }
      }
      while (stripped.size() >= 2 && (stripped.front() ^ 1) == stripped.back()) {
        stripped.pop_back();
        stripped.erase(stripped.begin());
        changed = true;
      }
      cyc.swap(stripped);
    }

    if (cyc.size() < 3) continue;

    Cycle c;
    c.he_indices = std::move(cyc);
    c.vids.reserve(c.he_indices.size());
    c.poly.reserve(c.he_indices.size());
    c.bbox_min[0] = c.bbox_min[1] = kInf;
    c.bbox_max[0] = c.bbox_max[1] = -kInf;
    for (int32_t he_id : c.he_indices) {
      const int32_t vid = half_edges[static_cast<std::size_t>(he_id)].origin;
      c.vids.push_back(vid);
      const auto& pt = result.vertices[static_cast<std::size_t>(vid)];
      c.poly.push_back(pt);
      c.bbox_min[0] = std::min(c.bbox_min[0], pt[0]);
      c.bbox_min[1] = std::min(c.bbox_min[1], pt[1]);
      c.bbox_max[0] = std::max(c.bbox_max[0], pt[0]);
      c.bbox_max[1] = std::max(c.bbox_max[1], pt[1]);
    }
    c.signed_area = signed_area_2d(result.vertices, c.vids);
    if (c.signed_area > area_eps) {
      pos_cycles.push_back(std::move(c));
    } else if (c.signed_area < -area_eps) {
      neg_cycles.push_back(std::move(c));
    }
  }

  // Assign each negative-area (CW) cycle to its smallest-area strictly-enclosing positive cycle.
  // Use a 2D BVH over positive-cycle AABBs for O(C log C) scaling on dense arrangements.
  std::vector<std::vector<std::size_t>> cell_holes(pos_cycles.size());
  FlatBvh2D pos_bvh;
  const bool use_pos_bvh = (pos_cycles.size() > 16 && !neg_cycles.empty());
  if (use_pos_bvh) {
    std::vector<double> plo(pos_cycles.size() * 2), phi(pos_cycles.size() * 2);
    for (std::size_t pi = 0; pi < pos_cycles.size(); ++pi) {
      plo[pi * 2 + 0] = pos_cycles[pi].bbox_min[0];
      plo[pi * 2 + 1] = pos_cycles[pi].bbox_min[1];
      phi[pi * 2 + 0] = pos_cycles[pi].bbox_max[0];
      phi[pi * 2 + 1] = pos_cycles[pi].bbox_max[1];
    }
    if (pos_bvh.build(plo, phi) != PHX_MC_OK) {
      result.status = TrimArrangeStatus::kUnresolved;
      return result;
    }
  }
  std::vector<int32_t> cand_parents;

  for (std::size_t hi = 0; hi < neg_cycles.size(); ++hi) {
    const Cycle& hole = neg_cycles[hi];
    std::size_t best_parent = pos_cycles.size();
    double best_area = kInf;

    auto test_parent = [&](std::size_t pi) {
      const Cycle& parent = pos_cycles[pi];
      if (parent.signed_area <= -hole.signed_area) return;
      if (parent.signed_area >= best_area) return;
      if (hole.bbox_min[0] < parent.bbox_min[0] - tol ||
          hole.bbox_max[0] > parent.bbox_max[0] + tol ||
          hole.bbox_min[1] < parent.bbox_min[1] - tol ||
          hole.bbox_max[1] > parent.bbox_max[1] + tol) {
        return;
      }

      // Find an edge midpoint of `hole` not lying on `parent`'s boundary.
      bool found_probe = false;
      std::array<double, 2> probe = {0.0, 0.0};
      for (std::size_t k = 0; k < hole.poly.size(); ++k) {
        const auto& a = hole.poly[k];
        const auto& b = hole.poly[(k + 1) % hole.poly.size()];
        const std::array<double, 2> mid = {0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])};
        if (!point_on_polygon_boundary(mid.data(), parent.poly, tol)) {
          probe = mid;
          found_probe = true;
          break;
        }
      }
      if (!found_probe) return;
      if (exact_winding_number_2d(probe.data(), parent.poly) > 0) {
        best_area = parent.signed_area;
        best_parent = pi;
      }
    };

    if (use_pos_bvh) {
      pos_bvh.query_point(hole.poly[0].data(), tol, cand_parents);
      for (int32_t pi : cand_parents) test_parent(static_cast<std::size_t>(pi));
    } else {
      for (std::size_t pi = 0; pi < pos_cycles.size(); ++pi) test_parent(pi);
    }
    if (best_parent < pos_cycles.size()) {
      cell_holes[best_parent].push_back(hi);
    }
  }

  auto build_arranged_loop = [&](const Cycle& c, bool is_outer,
                                 std::vector<int32_t>& parent_arcs_acc) -> ArrangedLoop2D {
    ArrangedLoop2D loop;
    loop.is_outer = is_outer;
    loop.signed_area = clean_zero(c.signed_area);
    const std::size_t m = c.he_indices.size();
    loop.edges.reserve(m);

    // Canonical cyclic rotation: start at lexicographically smallest vertex index sequence.
    std::size_t best_start = 0;
    for (std::size_t s = 1; s < m; ++s) {
      for (std::size_t k = 0; k < m; ++k) {
        const int32_t va = c.vids[(s + k) % m];
        const int32_t vb = c.vids[(best_start + k) % m];
        if (va != vb) {
          if (va < vb) best_start = s;
          break;
        }
      }
    }

    for (std::size_t k = 0; k < m; ++k) {
      const int32_t he_id = c.he_indices[(best_start + k) % m];
      const HalfEdge& he = half_edges[static_cast<std::size_t>(he_id)];
      const UndirectedEdge& ue = alive_edges[static_cast<std::size_t>(he.edge_idx)];
      const bool traverses_uv = (he.origin == ue.u);
      const bool reversed = (traverses_uv != ue.canonical_forward);
      ArrangedHalfEdgeRef ref;
      ref.v0 = he.origin;
      ref.v1 = he.target;
      ref.source_arc_id = ue.source_arc_id;
      ref.curve_id = ue.curve_id;
      ref.t0 = reversed ? ue.t1 : ue.t0;
      ref.t1 = reversed ? ue.t0 : ue.t1;
      ref.from_boundary = ue.from_boundary;
      ref.reversed = reversed;
      loop.edges.push_back(ref);
      parent_arcs_acc.insert(parent_arcs_acc.end(), ue.all_parent_arcs.begin(),
                             ue.all_parent_arcs.end());
    }
    return loop;
  };

  // Filter positive cells against original boundary winding number and emit final ArrangedCell2D.
  for (std::size_t pi = 0; pi < pos_cycles.size(); ++pi) {
    const Cycle& outer = pos_cycles[pi];
    std::vector<std::vector<int32_t>> h_vids;
    h_vids.reserve(cell_holes[pi].size());
    double net_area = outer.signed_area;
    for (std::size_t hi : cell_holes[pi]) {
      h_vids.push_back(neg_cycles[hi].vids);
      net_area += neg_cycles[hi].signed_area;
    }
    if (net_area <= area_eps) continue;

    const std::array<double, 2> sample = compute_interior_point(result.vertices, outer.vids, h_vids);

    // Sum exact winding number across all original lifted boundary loops.
    int32_t orig_winding = 0;
    for (const auto& bloop : lifted_boundary_loops) {
      orig_winding += exact_winding_number_2d(sample.data(), bloop);
    }
    if (orig_winding <= 0) continue;

    ArrangedCell2D cell;
    cell.interior_point = sample;
    cell.signed_area = clean_zero(net_area);
    cell.outer_loop = build_arranged_loop(outer, true, cell.parent_arc_ids);
    cell.hole_loops.reserve(cell_holes[pi].size());
    for (std::size_t hi : cell_holes[pi]) {
      cell.hole_loops.push_back(build_arranged_loop(neg_cycles[hi], false, cell.parent_arc_ids));
    }
    std::sort(cell.hole_loops.begin(), cell.hole_loops.end(),
              [](const ArrangedLoop2D& a, const ArrangedLoop2D& b) {
                const std::size_t n = std::min(a.edges.size(), b.edges.size());
                for (std::size_t i = 0; i < n; ++i) {
                  if (a.edges[i].v0 != b.edges[i].v0) return a.edges[i].v0 < b.edges[i].v0;
                }
                return a.edges.size() < b.edges.size();
              });
    std::sort(cell.parent_arc_ids.begin(), cell.parent_arc_ids.end());
    cell.parent_arc_ids.erase(std::unique(cell.parent_arc_ids.begin(), cell.parent_arc_ids.end()),
                              cell.parent_arc_ids.end());
    result.cells.push_back(std::move(cell));
  }

  // Canonical deterministic ordering of output cells.
  std::sort(result.cells.begin(), result.cells.end(),
            [](const ArrangedCell2D& a, const ArrangedCell2D& b) {
              const std::size_t n = std::min(a.outer_loop.edges.size(), b.outer_loop.edges.size());
              for (std::size_t i = 0; i < n; ++i) {
                if (a.outer_loop.edges[i].v0 != b.outer_loop.edges[i].v0) {
                  return a.outer_loop.edges[i].v0 < b.outer_loop.edges[i].v0;
                }
              }
              if (a.outer_loop.edges.size() != b.outer_loop.edges.size()) {
                return a.outer_loop.edges.size() < b.outer_loop.edges.size();
              }
              if (a.interior_point[0] != b.interior_point[0]) {
                return a.interior_point[0] < b.interior_point[0];
              }
              return a.interior_point[1] < b.interior_point[1];
            });

  result.status = TrimArrangeStatus::kOk;
  return result;
}

}  // namespace phx::mc::brep
