// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#include "brep_session.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <utility>
#include <vector>

#include "bvh_query.hpp"
#include "floating_point_mode.hpp"
#include "geometry3.hpp"
#include "key_map.hpp"
#include "parallel.hpp"
#include "predicates.hpp"
#include "topology_keys.hpp"

namespace phx::mc::brep {

namespace {

inline double clean_zero(double x) noexcept { return x == 0.0 ? 0.0 : x; }

inline double snap_tiny(double x) noexcept {
  return std::fabs(x) < 0x1p-110 ? 0.0 : clean_zero(x);
}

inline bool boxes_overlap_3d(const double* a_min, const double* a_max, const double* b_min,
                             const double* b_max, double tol) noexcept {
  return a_min[0] <= b_max[0] + tol && b_min[0] <= a_max[0] + tol &&
         a_min[1] <= b_max[1] + tol && b_min[1] <= a_max[1] + tol &&
         a_min[2] <= b_max[2] + tol && b_min[2] <= a_max[2] + tol;
}

inline bool ray_plus_x_hits_box(const double origin[3], const double* b_min, const double* b_max,
                                double tol) noexcept {
  return origin[1] >= b_min[1] - tol && origin[1] <= b_max[1] + tol &&
         origin[2] >= b_min[2] - tol && origin[2] <= b_max[2] + tol &&
         b_max[0] >= origin[0] - tol;
}

// Exact sign of det([v - u, q + (eps, eps^2) - u]) in 2D (y, z) plane.
// Never returns 0 when u != v.
inline int edge_side_sos_2d(const double u[2], const double v[2], const double q[2]) noexcept {
  const int s = orient2d_filtered(u, v, q);
  if (s != 0) return s;
  // Constant term is zero: linear eps term is -(v[1] - u[1]) = u[1] - v[1].
  if (u[1] > v[1]) return 1;
  if (u[1] < v[1]) return -1;
  // Quadratic eps^2 term is (v[0] - u[0]).
  if (v[0] > u[0]) return 1;
  if (v[0] < u[0]) return -1;
  return 0;
}

// Exact watertight +X SoS ray-triangle winding contribution.
// Returns +1 if ray exits (N_x > 0), -1 if ray enters (N_x < 0), 0 if miss.
// Assumes caller already tested exact/tolerant boundary coincidence if desired.
int32_t ray_plus_x_triangle_winding(const double q[3], const double a[3], const double b[3],
                                    const double c[3]) noexcept {
  const double ayz[2] = {a[1], a[2]};
  const double byz[2] = {b[1], b[2]};
  const double cyz[2] = {c[1], c[2]};
  const double qyz[2] = {q[1], q[2]};

  const int tri_yz = orient2d_filtered(ayz, byz, cyz);
  if (tri_yz == 0) return 0;

  const double* p0 = a;
  const double* p1 = (tri_yz > 0) ? b : c;
  const double* p2 = (tri_yz > 0) ? c : b;
  const double p0yz[2] = {p0[1], p0[2]};
  const double p1yz[2] = {p1[1], p1[2]};
  const double p2yz[2] = {p2[1], p2[2]};

  // (p0, p1, p2) is strictly CCW in (y, z), so perturbed qyz lies strictly inside
  // iff all three SoS edge tests are positive.
  if (edge_side_sos_2d(p0yz, p1yz, qyz) <= 0) return 0;
  if (edge_side_sos_2d(p1yz, p2yz, qyz) <= 0) return 0;
  if (edge_side_sos_2d(p2yz, p0yz, qyz) <= 0) return 0;

  // Normal of (p0, p1, p2) has N_x = orient2d_yz(p0, p1, p2) > 0.
  // orient3d(p0, p1, p2, q) = dot(N, q - p0) = N_x * (q_x - x_hit).
  // Thus q_x < x_hit  <==>  orient3d(p0, p1, p2, q) < 0.
  const int side3 = orient3d_filtered(p0, p1, p2, q);
  if (side3 < 0) return (tri_yz > 0) ? 1 : -1;
  if (side3 > 0) return 0;

  // side3 == 0: q lies on the plane of (p0, p1, p2); evaluate symbolic perturbation
  // dot(N, (0, eps, eps^2)) = N_y * eps + N_z * eps^2.
  double ab[3], ac[3], n[3];
  geometry::difference(p1, p0, ab);
  geometry::difference(p2, p0, ac);
  geometry::cross(ab, ac, n);
  // N_y = orient2d_zx(p0, p1, p2) = det[(p1z-p0z, p1x-p0x), (p2z-p0z, p2x-p0x)]
  const double p0zx[2] = {p0[2], p0[0]};
  const double p1zx[2] = {p1[2], p1[0]};
  const double p2zx[2] = {p2[2], p2[0]};
  const int ny_sign = orient2d_filtered(p0zx, p1zx, p2zx);
  if (ny_sign < 0) return (tri_yz > 0) ? 1 : -1;
  if (ny_sign > 0) return 0;
  const double p0xy[2] = {p0[0], p0[1]};
  const double p1xy[2] = {p1[0], p1[1]};
  const double p2xy[2] = {p2[0], p2[1]};
  const int nz_sign = orient2d_filtered(p0xy, p1xy, p2xy);
  if (nz_sign < 0) return (tri_yz > 0) ? 1 : -1;
  return 0;
}

inline bool same_point_2d(const std::array<double, 2>& a,
                          const std::array<double, 2>& b) noexcept {
  return a[0] == b[0] && a[1] == b[1];
}

// Check if vertex `q` lies in the open cone strictly between directed edges (b->c) and (b->a)
// around a convex corner `(a, b, c)` (orient2d(a, b, c) > 0).
inline bool ray_enters_convex_corner(const std::array<double, 2>& a,
                                     const std::array<double, 2>& b,
                                     const std::array<double, 2>& c,
                                     const std::array<double, 2>& q) noexcept {
  return orient2d_filtered(b.data(), c.data(), q.data()) > 0 &&
         orient2d_filtered(b.data(), q.data(), a.data()) > 0;
}

// Test whether point `p` lies strictly inside or on boundary of CCW triangle (a, b, c).
inline bool point_in_closed_triangle_2d(const std::array<double, 2>& a,
                                        const std::array<double, 2>& b,
                                        const std::array<double, 2>& c,
                                        const std::array<double, 2>& p) noexcept {
  return orient2d_filtered(a.data(), b.data(), p.data()) >= 0 &&
         orient2d_filtered(b.data(), c.data(), p.data()) >= 0 &&
         orient2d_filtered(c.data(), a.data(), p.data()) >= 0;
}

inline double tri_area2_2d(const std::array<double, 2>& a, const std::array<double, 2>& b,
                           const std::array<double, 2>& c) noexcept {
  return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
}

// Splice a CW hole loop into a CCW outer polygon via a mutually visible bridge diagonal.
void splice_hole_into_polygon(const std::vector<std::array<double, 2>>& points,
                              std::vector<int32_t>& outer, const std::vector<int32_t>& hole) {
  if (hole.size() < 3 || outer.size() < 3) return;
  // Find rightmost vertex M of hole (max x, tie-break max y).
  std::size_t m_idx = 0;
  for (std::size_t i = 1; i < hole.size(); ++i) {
    const auto& p = points[static_cast<std::size_t>(hole[i])];
    const auto& best = points[static_cast<std::size_t>(hole[m_idx])];
    if (p[0] > best[0] || (p[0] == best[0] && p[1] > best[1])) m_idx = i;
  }
  const int32_t m_vid = hole[m_idx];
  const auto& m_pt = points[static_cast<std::size_t>(m_vid)];

  // Cast +X ray from M to find closest intersection with edges of `outer`.
  const std::size_t n = outer.size();
  double best_x = std::numeric_limits<double>::infinity();
  std::size_t hit_edge = n;
  bool hit_vertex_exact = false;
  std::size_t hit_vertex_pos = n;

  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t j = (i + 1) % n;
    const auto& a = points[static_cast<std::size_t>(outer[i])];
    const auto& b = points[static_cast<std::size_t>(outer[j])];

    // Direct hit on vertex a along +X ray.
    if (a[1] == m_pt[1] && a[0] >= m_pt[0]) {
      // Check that interior lies on left (M is to the left of vertex a).
      if (a[0] < best_x) {
        best_x = a[0];
        hit_vertex_exact = true;
        hit_vertex_pos = i;
        hit_edge = i;
      }
      continue;
    }

    // For a CCW outer polygon, an edge to the right of an interior point crosses
    // upward across y = m_pt[1] (a[1] <= m_pt[1] < b[1] or b[1] <= m_pt[1] < a[1]).
    // Check upward edges (a[1] < b[1]) first; also accept crossing edges generally.
    const bool crosses = (a[1] < m_pt[1] && b[1] > m_pt[1]) ||
                         (b[1] < m_pt[1] && a[1] > m_pt[1]);
    if (!crosses) continue;
    const double t = (m_pt[1] - a[1]) / (b[1] - a[1]);
    const double ix = a[0] + t * (b[0] - a[0]);
    if (ix >= m_pt[0] && ix < best_x) {
      best_x = ix;
      hit_vertex_exact = false;
      hit_edge = i;
    }
  }

  std::size_t bridge_pos = 0;
  if (hit_edge == n) {
    // Fallback: closest vertex of outer to M.
    double best_d2 = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i) {
      const auto& p = points[static_cast<std::size_t>(outer[i])];
      const double dx = p[0] - m_pt[0];
      const double dy = p[1] - m_pt[1];
      const double d2 = dx * dx + dy * dy;
      if (d2 < best_d2) {
        best_d2 = d2;
        bridge_pos = i;
      }
    }
  } else if (hit_vertex_exact) {
    bridge_pos = hit_vertex_pos;
  } else {
    const std::size_t j = (hit_edge + 1) % n;
    const auto& a = points[static_cast<std::size_t>(outer[hit_edge])];
    const auto& b = points[static_cast<std::size_t>(outer[j])];
    const std::array<double, 2> hit_pt = {best_x, m_pt[1]};
    std::size_t p_pos = (a[0] >= b[0]) ? hit_edge : j;
    const auto& p_pt = points[static_cast<std::size_t>(outer[p_pos])];

    // Orient triangle (M, I, P) CCW to test reflex vertices inside it.
    std::array<double, 2> t0 = m_pt;
    std::array<double, 2> t1 = hit_pt;
    std::array<double, 2> t2 = p_pt;
    const int tri_sign = orient2d_filtered(t0.data(), t1.data(), t2.data());
    if (tri_sign < 0) std::swap(t1, t2);

    std::size_t best_reflex = p_pos;
    double best_tan2 = std::numeric_limits<double>::infinity();
    double best_dist2 = std::numeric_limits<double>::infinity();

    if (tri_sign != 0) {
      for (std::size_t i = 0; i < n; ++i) {
        if (i == p_pos) continue;
        const std::size_t prev = (i + n - 1) % n;
        const std::size_t next = (i + 1) % n;
        const auto& vp = points[static_cast<std::size_t>(outer[prev])];
        const auto& vc = points[static_cast<std::size_t>(outer[i])];
        const auto& vn = points[static_cast<std::size_t>(outer[next])];
        if (same_point_2d(vc, m_pt) || same_point_2d(vc, p_pt)) continue;
        // Reflex vertex check (interior angle >= pi).
        if (orient2d_filtered(vp.data(), vc.data(), vn.data()) > 0) continue;
        if (!point_in_closed_triangle_2d(t0, t1, t2, vc)) continue;
        const double dx = vc[0] - m_pt[0];
        const double dy = vc[1] - m_pt[1];
        const double d2 = dx * dx + dy * dy;
        const double tan2 = (dx > 0.0) ? (dy * dy) / (dx * dx)
                                       : std::numeric_limits<double>::infinity();
        if (tan2 < best_tan2 || (tan2 == best_tan2 && d2 < best_dist2)) {
          best_tan2 = tan2;
          best_dist2 = d2;
          best_reflex = i;
        }
      }
    }
    bridge_pos = best_reflex;
  }

  // Splice: ... outer[bridge_pos], hole[m_idx], hole[m_idx+1], ..., hole[m_idx], outer[bridge_pos], ...
  std::vector<int32_t> merged;
  merged.reserve(outer.size() + hole.size() + 2);
  for (std::size_t i = 0; i <= bridge_pos; ++i) merged.push_back(outer[i]);
  for (std::size_t k = 0; k < hole.size(); ++k) {
    merged.push_back(hole[(m_idx + k) % hole.size()]);
  }
  merged.push_back(hole[m_idx]);
  merged.push_back(outer[bridge_pos]);
  for (std::size_t i = bridge_pos + 1; i < outer.size(); ++i) merged.push_back(outer[i]);
  outer.swap(merged);
}

void clean_loop_duplicates(const std::vector<std::array<double, 2>>& points,
                           std::vector<int32_t>& loop) {
  std::vector<int32_t> cleaned;
  cleaned.reserve(loop.size());
  for (int32_t vid : loop) {
    if (!cleaned.empty()) {
      const auto& prev = points[static_cast<std::size_t>(cleaned.back())];
      const auto& curr = points[static_cast<std::size_t>(vid)];
      if (cleaned.back() == vid || same_point_2d(prev, curr)) continue;
    }
    cleaned.push_back(vid);
  }
  while (cleaned.size() > 1 &&
         (cleaned.front() == cleaned.back() ||
          same_point_2d(points[static_cast<std::size_t>(cleaned.front())],
                        points[static_cast<std::size_t>(cleaned.back())]))) {
    cleaned.pop_back();
  }
  loop.swap(cleaned);
}

}  // namespace

// ------------------------------------------------------------------ PlaneFrame

bool make_plane_frame(const double normal[3], double offset, PlaneFrame& out) noexcept {
  if (normal == nullptr || !std::isfinite(normal[0]) || !std::isfinite(normal[1]) ||
      !std::isfinite(normal[2]) || !std::isfinite(offset)) {
    return false;
  }
  const double len = geometry::length(normal);
  if (!(len > 0.0) || !std::isfinite(len)) return false;

  const double nx = snap_tiny(normal[0] / len);
  const double ny = snap_tiny(normal[1] / len);
  const double nz = snap_tiny(normal[2] / len);
  const double d = snap_tiny(offset / len);

  out.normal[0] = nx;
  out.normal[1] = ny;
  out.normal[2] = nz;
  out.offset = d;
  out.origin[0] = snap_tiny(d * nx);
  out.origin[1] = snap_tiny(d * ny);
  out.origin[2] = snap_tiny(d * nz);

  // Pick coordinate axis least aligned with normal (deterministic tie-break: 0, 1, 2).
  const double ax = std::fabs(nx);
  const double ay = std::fabs(ny);
  const double az = std::fabs(nz);
  double basis[3] = {0.0, 0.0, 0.0};
  if (ax <= ay && ax <= az) {
    basis[0] = 1.0;
  } else if (ay <= az) {
    basis[1] = 1.0;
  } else {
    basis[2] = 1.0;
  }

  double u_raw[3];
  geometry::cross(basis, out.normal, u_raw);
  const double u_len = geometry::length(u_raw);
  if (!(u_len > 0.0)) return false;
  out.u_axis[0] = snap_tiny(u_raw[0] / u_len);
  out.u_axis[1] = snap_tiny(u_raw[1] / u_len);
  out.u_axis[2] = snap_tiny(u_raw[2] / u_len);

  double v_raw[3];
  geometry::cross(out.normal, out.u_axis, v_raw);
  const double v_len = geometry::length(v_raw);
  if (!(v_len > 0.0)) return false;
  out.v_axis[0] = snap_tiny(v_raw[0] / v_len);
  out.v_axis[1] = snap_tiny(v_raw[1] / v_len);
  out.v_axis[2] = snap_tiny(v_raw[2] / v_len);
  return true;
}

std::array<double, 2> project_to_plane(const PlaneFrame& frame, const double p[3]) noexcept {
  const double dx = p[0] - frame.origin[0];
  const double dy = p[1] - frame.origin[1];
  const double dz = p[2] - frame.origin[2];
  const double u = dx * frame.u_axis[0] + dy * frame.u_axis[1] + dz * frame.u_axis[2];
  const double v = dx * frame.v_axis[0] + dy * frame.v_axis[1] + dz * frame.v_axis[2];
  return {snap_tiny(u), snap_tiny(v)};
}

std::array<double, 3> unproject_from_plane(const PlaneFrame& frame, double u, double v) noexcept {
  return {
      snap_tiny(frame.origin[0] + u * frame.u_axis[0] + v * frame.v_axis[0]),
      snap_tiny(frame.origin[1] + u * frame.u_axis[1] + v * frame.v_axis[1]),
      snap_tiny(frame.origin[2] + u * frame.u_axis[2] + v * frame.v_axis[2]),
  };
}

// ------------------------------------------------------------------ FlatBvh3D

void FlatBvh3D::clear() {
  item_count_ = 0;
  node_count_ = 0;
  leaf_count_ = 0;
  item_min_.clear();
  item_max_.clear();
  node_min_.clear();
  node_max_.clear();
  node_size_.clear();
  order_.clear();
  start_.clear();
  stop_.clear();
  left_.clear();
  right_.clear();
  leaf_.clear();
  leaf_items_.clear();
}

int32_t FlatBvh3D::build(int64_t item_count, const double* item_min, const double* item_max,
                         int64_t leaf_size, int32_t sah_bins) {
  clear();
  if (item_count < 0 || leaf_size <= 0 || sah_bins < 2) return PHX_MC_INVALID_ARGUMENT;
  if (item_count == 0) return PHX_MC_OK;
  if (item_min == nullptr || item_max == nullptr) return PHX_MC_INVALID_ARGUMENT;

  item_count_ = item_count;
  leaf_width_ = leaf_size;
  const std::size_t n = static_cast<std::size_t>(item_count);
  item_min_.assign(item_min, item_min + n * 3);
  item_max_.assign(item_max, item_max + n * 3);

  const std::size_t capacity = static_cast<std::size_t>(2 * item_count);
  order_.resize(n);
  start_.resize(capacity);
  stop_.resize(capacity);
  left_.resize(capacity);
  right_.resize(capacity);
  std::vector<int64_t> level_offsets(capacity);
  int64_t level_count = 0;

  const int32_t build_kind =
      (item_count_ > 4096) ? PHX_MC_BVH_BUILD_MEDIAN : PHX_MC_BVH_BUILD_SAH;
  const int32_t status = phx_mc_bvh_build(
      build_kind, item_count_, 3, item_min_.data(), item_max_.data(), nullptr, leaf_width_,
      sah_bins, order_.data(), start_.data(), stop_.data(), left_.data(), right_.data(),
      level_offsets.data(), &node_count_, &level_count);
  if (status != PHX_MC_OK) {
    clear();
    return status;
  }

  const std::size_t nodes = static_cast<std::size_t>(node_count_);
  start_.resize(nodes);
  stop_.resize(nodes);
  left_.resize(nodes);
  right_.resize(nodes);
  node_min_.resize(nodes * 3);
  node_max_.resize(nodes * 3);
  node_size_.resize(nodes);
  leaf_.assign(nodes, -1);

  // Assign leaf indices in ascending node order.
  leaf_count_ = 0;
  for (std::size_t u = 0; u < nodes; ++u) {
    if (left_[u] < 0) leaf_[u] = leaf_count_++;
  }
  leaf_items_.assign(static_cast<std::size_t>(leaf_count_ * leaf_width_), -1);

  // Level-ordered nodes guarantee children always have larger indices than parents.
  constexpr double kInf = std::numeric_limits<double>::infinity();
  for (int64_t u_signed = node_count_ - 1; u_signed >= 0; --u_signed) {
    const std::size_t u = static_cast<std::size_t>(u_signed);
    if (left_[u] < 0) {
      double lo[3] = {kInf, kInf, kInf};
      double hi[3] = {-kInf, -kInf, -kInf};
      const int64_t leaf_idx = leaf_[u];
      int64_t slot = 0;
      for (int64_t k = start_[u]; k < stop_[u]; ++k) {
        const int64_t item = order_[static_cast<std::size_t>(k)];
        leaf_items_[static_cast<std::size_t>(leaf_idx * leaf_width_ + slot)] = item;
        ++slot;
        const std::size_t base = static_cast<std::size_t>(item) * 3;
        for (int a = 0; a < 3; ++a) {
          lo[a] = std::min(lo[a], item_min_[base + static_cast<std::size_t>(a)]);
          hi[a] = std::max(hi[a], item_max_[base + static_cast<std::size_t>(a)]);
        }
      }
      for (int a = 0; a < 3; ++a) {
        node_min_[u * 3 + static_cast<std::size_t>(a)] = lo[a];
        node_max_[u * 3 + static_cast<std::size_t>(a)] = hi[a];
      }
    } else {
      const std::size_t l = static_cast<std::size_t>(left_[u]);
      const std::size_t r = static_cast<std::size_t>(right_[u]);
      for (int a = 0; a < 3; ++a) {
        const std::size_t off = static_cast<std::size_t>(a);
        node_min_[u * 3 + off] = std::min(node_min_[l * 3 + off], node_min_[r * 3 + off]);
        node_max_[u * 3 + off] = std::max(node_max_[l * 3 + off], node_max_[r * 3 + off]);
      }
    }
    node_size_[u] = (node_max_[u * 3 + 0] - node_min_[u * 3 + 0]) +
                    (node_max_[u * 3 + 1] - node_min_[u * 3 + 1]) +
                    (node_max_[u * 3 + 2] - node_min_[u * 3 + 2]);
  }

  const phx_mc_bvh_tree_view v = view();
  if (!bvh::tree_valid(&v, 3)) {
    clear();
    return PHX_MC_INTERNAL_ERROR;
  }
  return PHX_MC_OK;
}

phx_mc_bvh_tree_view FlatBvh3D::view() const noexcept {
  phx_mc_bvh_tree_view v{};
  v.node_count = node_count_;
  v.leaf_count = leaf_count_;
  v.leaf_width = leaf_width_;
  v.item_count = item_count_;
  v.node_min = node_min_.empty() ? nullptr : node_min_.data();
  v.node_max = node_max_.empty() ? nullptr : node_max_.data();
  v.node_size = node_size_.empty() ? nullptr : node_size_.data();
  v.left = left_.empty() ? nullptr : left_.data();
  v.right = right_.empty() ? nullptr : right_.data();
  v.leaf = leaf_.empty() ? nullptr : leaf_.data();
  v.leaf_items = leaf_items_.empty() ? nullptr : leaf_items_.data();
  v.item_min = item_min_.empty() ? nullptr : item_min_.data();
  v.item_max = item_max_.empty() ? nullptr : item_max_.data();
  return v;
}

std::vector<FacePair> FlatBvh3D::overlap_pairs(const FlatBvh3D& other, double tolerance,
                                               int32_t parallelism) const {
  std::vector<FacePair> result;
  if (empty() || other.empty()) return result;
  const double tol = tolerance < 0.0 ? 0.0 : tolerance;
  if (!boxes_overlap_3d(&node_min_[0], &node_max_[0], &other.node_min_[0], &other.node_max_[0],
                        tol)) {
    return result;
  }

  const uint32_t workers = static_cast<uint32_t>(std::max<int32_t>(parallelism, 1));
  const std::size_t target_frontier = std::max<std::size_t>(64, static_cast<std::size_t>(workers) * 16);

  struct NodePair {
    int64_t u;
    int64_t v;
  };
  std::vector<NodePair> frontier{{0, 0}};
  std::vector<NodePair> next_frontier;

  // Deterministic breadth-first frontier expansion for balanced parallel work.
  while (frontier.size() < target_frontier) {
    bool expanded_any = false;
    next_frontier.clear();
    next_frontier.reserve(frontier.size() * 2);
    for (const NodePair& np : frontier) {
      const std::size_t u = static_cast<std::size_t>(np.u);
      const std::size_t v = static_cast<std::size_t>(np.v);
      const bool u_leaf = left_[u] < 0;
      const bool v_leaf = other.left_[v] < 0;
      if (u_leaf && v_leaf) {
        next_frontier.push_back(np);
        continue;
      }
      expanded_any = true;
      if (!u_leaf && (v_leaf || node_size_[u] >= other.node_size_[v])) {
        const int64_t ul = left_[u];
        const int64_t ur = right_[u];
        if (boxes_overlap_3d(&node_min_[static_cast<std::size_t>(ul) * 3],
                             &node_max_[static_cast<std::size_t>(ul) * 3],
                             &other.node_min_[v * 3], &other.node_max_[v * 3], tol)) {
          next_frontier.push_back({ul, np.v});
        }
        if (boxes_overlap_3d(&node_min_[static_cast<std::size_t>(ur) * 3],
                             &node_max_[static_cast<std::size_t>(ur) * 3],
                             &other.node_min_[v * 3], &other.node_max_[v * 3], tol)) {
          next_frontier.push_back({ur, np.v});
        }
      } else {
        const int64_t vl = other.left_[v];
        const int64_t vr = other.right_[v];
        if (boxes_overlap_3d(&node_min_[u * 3], &node_max_[u * 3],
                             &other.node_min_[static_cast<std::size_t>(vl) * 3],
                             &other.node_max_[static_cast<std::size_t>(vl) * 3], tol)) {
          next_frontier.push_back({np.u, vl});
        }
        if (boxes_overlap_3d(&node_min_[u * 3], &node_max_[u * 3],
                             &other.node_min_[static_cast<std::size_t>(vr) * 3],
                             &other.node_max_[static_cast<std::size_t>(vr) * 3], tol)) {
          next_frontier.push_back({np.u, vr});
        }
      }
    }
    frontier.swap(next_frontier);
    if (!expanded_any || frontier.empty()) break;
  }

  if (frontier.empty()) return result;

  const auto traverse_pair = [&](NodePair root_pair, std::vector<FacePair>& local_out) {
    std::vector<NodePair> stack;
    stack.reserve(64);
    stack.push_back(root_pair);
    while (!stack.empty()) {
      const NodePair cur = stack.back();
      stack.pop_back();
      const std::size_t u = static_cast<std::size_t>(cur.u);
      const std::size_t v = static_cast<std::size_t>(cur.v);
      const bool u_leaf = left_[u] < 0;
      const bool v_leaf = other.left_[v] < 0;
      if (u_leaf && v_leaf) {
        for (int64_t ka = start_[u]; ka < stop_[u]; ++ka) {
          const int64_t ia = order_[static_cast<std::size_t>(ka)];
          const double* amin = &item_min_[static_cast<std::size_t>(ia) * 3];
          const double* amax = &item_max_[static_cast<std::size_t>(ia) * 3];
          for (int64_t kb = other.start_[v]; kb < other.stop_[v]; ++kb) {
            const int64_t ib = other.order_[static_cast<std::size_t>(kb)];
            const double* bmin = &other.item_min_[static_cast<std::size_t>(ib) * 3];
            const double* bmax = &other.item_max_[static_cast<std::size_t>(ib) * 3];
            if (boxes_overlap_3d(amin, amax, bmin, bmax, tol)) {
              local_out.push_back({static_cast<int32_t>(ia), static_cast<int32_t>(ib)});
            }
          }
        }
      } else if (!u_leaf && (v_leaf || node_size_[u] >= other.node_size_[v])) {
        const int64_t ul = left_[u];
        const int64_t ur = right_[u];
        if (boxes_overlap_3d(&node_min_[static_cast<std::size_t>(ur) * 3],
                             &node_max_[static_cast<std::size_t>(ur) * 3],
                             &other.node_min_[v * 3], &other.node_max_[v * 3], tol)) {
          stack.push_back({ur, cur.v});
        }
        if (boxes_overlap_3d(&node_min_[static_cast<std::size_t>(ul) * 3],
                             &node_max_[static_cast<std::size_t>(ul) * 3],
                             &other.node_min_[v * 3], &other.node_max_[v * 3], tol)) {
          stack.push_back({ul, cur.v});
        }
      } else {
        const int64_t vl = other.left_[v];
        const int64_t vr = other.right_[v];
        if (boxes_overlap_3d(&node_min_[u * 3], &node_max_[u * 3],
                             &other.node_min_[static_cast<std::size_t>(vr) * 3],
                             &other.node_max_[static_cast<std::size_t>(vr) * 3], tol)) {
          stack.push_back({cur.u, vr});
        }
        if (boxes_overlap_3d(&node_min_[u * 3], &node_max_[u * 3],
                             &other.node_min_[static_cast<std::size_t>(vl) * 3],
                             &other.node_max_[static_cast<std::size_t>(vl) * 3], tol)) {
          stack.push_back({cur.u, vl});
        }
      }
    }
  };

  if (workers == 1 || frontier.size() < 4) {
    for (const NodePair& np : frontier) traverse_pair(np, result);
  } else {
    const std::size_t chunk_size = 1;
    std::vector<std::vector<FacePair>> partials(frontier.size());
    ParallelRequest req{chunk_size, workers};
    parallel_for(frontier.size(), req, [&](std::size_t begin, std::size_t end, ChunkContext& ctx) {
      auto& out = partials[ctx.chunk_index];
      for (std::size_t i = begin; i < end; ++i) traverse_pair(frontier[i], out);
    });
    std::size_t total = 0;
    for (const auto& p : partials) total += p.size();
    result.reserve(total);
    for (const auto& p : partials) result.insert(result.end(), p.begin(), p.end());
  }

  std::sort(result.begin(), result.end());
  return result;
}

std::vector<FacePair> FlatBvh3D::self_overlap_pairs(double tolerance, int32_t parallelism) const {
  std::vector<FacePair> result;
  if (item_count_ < 2) return result;
  const double tol = tolerance < 0.0 ? 0.0 : tolerance;
  const uint32_t workers = static_cast<uint32_t>(std::max<int32_t>(parallelism, 1));
  const std::size_t target_frontier = std::max<std::size_t>(64, static_cast<std::size_t>(workers) * 16);

  struct NodePair {
    int64_t u;
    int64_t v;
  };
  std::vector<NodePair> frontier{{0, 0}};
  std::vector<NodePair> next_frontier;

  while (frontier.size() < target_frontier) {
    bool expanded_any = false;
    next_frontier.clear();
    next_frontier.reserve(frontier.size() * 3);
    for (const NodePair& np : frontier) {
      const std::size_t u = static_cast<std::size_t>(np.u);
      const std::size_t v = static_cast<std::size_t>(np.v);
      const bool u_leaf = left_[u] < 0;
      const bool v_leaf = left_[v] < 0;
      if (u_leaf && v_leaf) {
        next_frontier.push_back(np);
        continue;
      }
      expanded_any = true;
      if (np.u == np.v) {
        const int64_t l = left_[u];
        const int64_t r = right_[u];
        next_frontier.push_back({l, l});
        next_frontier.push_back({r, r});
        if (boxes_overlap_3d(&node_min_[static_cast<std::size_t>(l) * 3],
                             &node_max_[static_cast<std::size_t>(l) * 3],
                             &node_min_[static_cast<std::size_t>(r) * 3],
                             &node_max_[static_cast<std::size_t>(r) * 3], tol)) {
          next_frontier.push_back({l, r});
        }
      } else if (!u_leaf && (v_leaf || node_size_[u] >= node_size_[v])) {
        const int64_t ul = left_[u];
        const int64_t ur = right_[u];
        if (boxes_overlap_3d(&node_min_[static_cast<std::size_t>(ul) * 3],
                             &node_max_[static_cast<std::size_t>(ul) * 3],
                             &node_min_[v * 3], &node_max_[v * 3], tol)) {
          next_frontier.push_back({ul, np.v});
        }
        if (boxes_overlap_3d(&node_min_[static_cast<std::size_t>(ur) * 3],
                             &node_max_[static_cast<std::size_t>(ur) * 3],
                             &node_min_[v * 3], &node_max_[v * 3], tol)) {
          next_frontier.push_back({ur, np.v});
        }
      } else {
        const int64_t vl = left_[v];
        const int64_t vr = right_[v];
        if (boxes_overlap_3d(&node_min_[u * 3], &node_max_[u * 3],
                             &node_min_[static_cast<std::size_t>(vl) * 3],
                             &node_max_[static_cast<std::size_t>(vl) * 3], tol)) {
          next_frontier.push_back({np.u, vl});
        }
        if (boxes_overlap_3d(&node_min_[u * 3], &node_max_[u * 3],
                             &node_min_[static_cast<std::size_t>(vr) * 3],
                             &node_max_[static_cast<std::size_t>(vr) * 3], tol)) {
          next_frontier.push_back({np.u, vr});
        }
      }
    }
    frontier.swap(next_frontier);
    if (!expanded_any || frontier.empty()) break;
  }

  const auto traverse_self = [&](NodePair root_pair, std::vector<FacePair>& local_out) {
    std::vector<NodePair> stack;
    stack.reserve(64);
    stack.push_back(root_pair);
    while (!stack.empty()) {
      const NodePair cur = stack.back();
      stack.pop_back();
      const std::size_t u = static_cast<std::size_t>(cur.u);
      const std::size_t v = static_cast<std::size_t>(cur.v);
      const bool u_leaf = left_[u] < 0;
      const bool v_leaf = left_[v] < 0;
      if (cur.u == cur.v) {
        if (u_leaf) {
          for (int64_t ka = start_[u]; ka < stop_[u]; ++ka) {
            const int64_t ia = order_[static_cast<std::size_t>(ka)];
            const double* amin = &item_min_[static_cast<std::size_t>(ia) * 3];
            const double* amax = &item_max_[static_cast<std::size_t>(ia) * 3];
            for (int64_t kb = ka + 1; kb < stop_[u]; ++kb) {
              const int64_t ib = order_[static_cast<std::size_t>(kb)];
              const double* bmin = &item_min_[static_cast<std::size_t>(ib) * 3];
              const double* bmax = &item_max_[static_cast<std::size_t>(ib) * 3];
              if (boxes_overlap_3d(amin, amax, bmin, bmax, tol)) {
                const int32_t lo = static_cast<int32_t>(std::min(ia, ib));
                const int32_t hi = static_cast<int32_t>(std::max(ia, ib));
                local_out.push_back({lo, hi});
              }
            }
          }
        } else {
          const int64_t l = left_[u];
          const int64_t r = right_[u];
          if (boxes_overlap_3d(&node_min_[static_cast<std::size_t>(l) * 3],
                               &node_max_[static_cast<std::size_t>(l) * 3],
                               &node_min_[static_cast<std::size_t>(r) * 3],
                               &node_max_[static_cast<std::size_t>(r) * 3], tol)) {
            stack.push_back({l, r});
          }
          stack.push_back({r, r});
          stack.push_back({l, l});
        }
      } else if (u_leaf && v_leaf) {
        for (int64_t ka = start_[u]; ka < stop_[u]; ++ka) {
          const int64_t ia = order_[static_cast<std::size_t>(ka)];
          const double* amin = &item_min_[static_cast<std::size_t>(ia) * 3];
          const double* amax = &item_max_[static_cast<std::size_t>(ia) * 3];
          for (int64_t kb = start_[v]; kb < stop_[v]; ++kb) {
            const int64_t ib = order_[static_cast<std::size_t>(kb)];
            const double* bmin = &item_min_[static_cast<std::size_t>(ib) * 3];
            const double* bmax = &item_max_[static_cast<std::size_t>(ib) * 3];
            if (boxes_overlap_3d(amin, amax, bmin, bmax, tol)) {
              const int32_t lo = static_cast<int32_t>(std::min(ia, ib));
              const int32_t hi = static_cast<int32_t>(std::max(ia, ib));
              local_out.push_back({lo, hi});
            }
          }
        }
      } else if (!u_leaf && (v_leaf || node_size_[u] >= node_size_[v])) {
        const int64_t ul = left_[u];
        const int64_t ur = right_[u];
        if (boxes_overlap_3d(&node_min_[static_cast<std::size_t>(ur) * 3],
                             &node_max_[static_cast<std::size_t>(ur) * 3],
                             &node_min_[v * 3], &node_max_[v * 3], tol)) {
          stack.push_back({ur, cur.v});
        }
        if (boxes_overlap_3d(&node_min_[static_cast<std::size_t>(ul) * 3],
                             &node_max_[static_cast<std::size_t>(ul) * 3],
                             &node_min_[v * 3], &node_max_[v * 3], tol)) {
          stack.push_back({ul, cur.v});
        }
      } else {
        const int64_t vl = left_[v];
        const int64_t vr = right_[v];
        if (boxes_overlap_3d(&node_min_[u * 3], &node_max_[u * 3],
                             &node_min_[static_cast<std::size_t>(vr) * 3],
                             &node_max_[static_cast<std::size_t>(vr) * 3], tol)) {
          stack.push_back({cur.u, vr});
        }
        if (boxes_overlap_3d(&node_min_[u * 3], &node_max_[u * 3],
                             &node_min_[static_cast<std::size_t>(vl) * 3],
                             &node_max_[static_cast<std::size_t>(vl) * 3], tol)) {
          stack.push_back({cur.u, vl});
        }
      }
    }
  };

  if (workers == 1 || frontier.size() < 4) {
    for (const NodePair& np : frontier) traverse_self(np, result);
  } else {
    std::vector<std::vector<FacePair>> partials(frontier.size());
    ParallelRequest req{1, workers};
    parallel_for(frontier.size(), req, [&](std::size_t begin, std::size_t end, ChunkContext& ctx) {
      auto& out = partials[ctx.chunk_index];
      for (std::size_t i = begin; i < end; ++i) traverse_self(frontier[i], out);
    });
    std::size_t total = 0;
    for (const auto& p : partials) total += p.size();
    result.reserve(total);
    for (const auto& p : partials) result.insert(result.end(), p.begin(), p.end());
  }

  std::sort(result.begin(), result.end());
  return result;
}

void FlatBvh3D::query_box(const double box_min[3], const double box_max[3], double tolerance,
                          std::vector<int32_t>& out) const {
  out.clear();
  if (empty()) return;
  const double tol = tolerance < 0.0 ? 0.0 : tolerance;
  if (!boxes_overlap_3d(&node_min_[0], &node_max_[0], box_min, box_max, tol)) return;

  std::vector<int64_t> stack;
  stack.reserve(64);
  stack.push_back(0);
  while (!stack.empty()) {
    const std::size_t u = static_cast<std::size_t>(stack.back());
    stack.pop_back();
    if (left_[u] < 0) {
      for (int64_t k = start_[u]; k < stop_[u]; ++k) {
        const int64_t item = order_[static_cast<std::size_t>(k)];
        const std::size_t base = static_cast<std::size_t>(item) * 3;
        if (boxes_overlap_3d(&item_min_[base], &item_max_[base], box_min, box_max, tol)) {
          out.push_back(static_cast<int32_t>(item));
        }
      }
    } else {
      const int64_t l = left_[u];
      const int64_t r = right_[u];
      if (boxes_overlap_3d(&node_min_[static_cast<std::size_t>(r) * 3],
                           &node_max_[static_cast<std::size_t>(r) * 3], box_min, box_max, tol)) {
        stack.push_back(r);
      }
      if (boxes_overlap_3d(&node_min_[static_cast<std::size_t>(l) * 3],
                           &node_max_[static_cast<std::size_t>(l) * 3], box_min, box_max, tol)) {
        stack.push_back(l);
      }
    }
  }
  std::sort(out.begin(), out.end());
}

void FlatBvh3D::query_ray_plus_x(const double origin[3], double tolerance,
                                 std::vector<int32_t>& out) const {
  out.clear();
  if (empty()) return;
  const double tol = tolerance < 0.0 ? 0.0 : tolerance;
  if (!ray_plus_x_hits_box(origin, &node_min_[0], &node_max_[0], tol)) return;

  std::vector<int64_t> stack;
  stack.reserve(64);
  stack.push_back(0);
  while (!stack.empty()) {
    const std::size_t u = static_cast<std::size_t>(stack.back());
    stack.pop_back();
    if (left_[u] < 0) {
      for (int64_t k = start_[u]; k < stop_[u]; ++k) {
        const int64_t item = order_[static_cast<std::size_t>(k)];
        const std::size_t base = static_cast<std::size_t>(item) * 3;
        if (ray_plus_x_hits_box(origin, &item_min_[base], &item_max_[base], tol)) {
          out.push_back(static_cast<int32_t>(item));
        }
      }
    } else {
      const int64_t l = left_[u];
      const int64_t r = right_[u];
      if (ray_plus_x_hits_box(origin, &node_min_[static_cast<std::size_t>(r) * 3],
                              &node_max_[static_cast<std::size_t>(r) * 3], tol)) {
        stack.push_back(r);
      }
      if (ray_plus_x_hits_box(origin, &node_min_[static_cast<std::size_t>(l) * 3],
                              &node_max_[static_cast<std::size_t>(l) * 3], tol)) {
        stack.push_back(l);
      }
    }
  }
}

// ------------------------------------------------------------------ 2D Ear-Clipping

std::vector<std::array<int32_t, 3>> triangulate_polygon_with_holes_2d(
    const std::vector<std::array<double, 2>>& points, const std::vector<int32_t>& outer_in,
    const std::vector<std::vector<int32_t>>& holes_in) {
  GradualNearestScope fp_scope;
  std::vector<std::array<int32_t, 3>> triangles;
  std::vector<int32_t> ring = outer_in;
  clean_loop_duplicates(points, ring);
  if (ring.size() < 3) return triangles;

  // Sort holes by rightmost vertex descending (Eberly).
  struct HoleKey {
    double max_x;
    double max_y;
    std::size_t idx;
  };
  std::vector<std::vector<int32_t>> cleaned_holes;
  std::vector<HoleKey> hole_keys;
  cleaned_holes.reserve(holes_in.size());
  for (std::size_t h = 0; h < holes_in.size(); ++h) {
    std::vector<int32_t> hole = holes_in[h];
    clean_loop_duplicates(points, hole);
    if (hole.size() < 3) continue;
    double max_x = -std::numeric_limits<double>::infinity();
    double max_y = -std::numeric_limits<double>::infinity();
    for (int32_t vid : hole) {
      const auto& p = points[static_cast<std::size_t>(vid)];
      if (p[0] > max_x || (p[0] == max_x && p[1] > max_y)) {
        max_x = p[0];
        max_y = p[1];
      }
    }
    hole_keys.push_back({max_x, max_y, cleaned_holes.size()});
    cleaned_holes.push_back(std::move(hole));
  }
  std::sort(hole_keys.begin(), hole_keys.end(), [](const HoleKey& lhs, const HoleKey& rhs) {
    if (lhs.max_x != rhs.max_x) return lhs.max_x > rhs.max_x;
    if (lhs.max_y != rhs.max_y) return lhs.max_y > rhs.max_y;
    return lhs.idx < rhs.idx;
  });
  for (const HoleKey& hk : hole_keys) {
    splice_hole_into_polygon(points, ring, cleaned_holes[hk.idx]);
  }

  triangles.reserve(ring.size() >= 2 ? ring.size() - 2 : 0);

  auto is_valid_ear = [&](std::size_t idx) -> bool {
    const std::size_t n = ring.size();
    const std::size_t prev = (idx + n - 1) % n;
    const std::size_t next = (idx + 1) % n;
    const auto& a = points[static_cast<std::size_t>(ring[prev])];
    const auto& b = points[static_cast<std::size_t>(ring[idx])];
    const auto& c = points[static_cast<std::size_t>(ring[next])];
    if (orient2d_filtered(a.data(), b.data(), c.data()) <= 0) return false;

    for (std::size_t k = 0; k < n; ++k) {
      if (k == prev || k == idx || k == next) continue;
      const auto& p = points[static_cast<std::size_t>(ring[k])];
      if (same_point_2d(p, a) || same_point_2d(p, b) || same_point_2d(p, c)) {
        // Pinch/bridge vertex: ensure incident edges at k don't enter the open ear cone.
        const auto& p_prev = points[static_cast<std::size_t>(ring[(k + n - 1) % n])];
        const auto& p_next = points[static_cast<std::size_t>(ring[(k + 1) % n])];
        if (same_point_2d(p, b)) {
          if (ray_enters_convex_corner(a, b, c, p_prev) ||
              ray_enters_convex_corner(a, b, c, p_next)) {
            return false;
          }
        } else if (same_point_2d(p, a)) {
          if (ray_enters_convex_corner(c, a, b, p_prev) ||
              ray_enters_convex_corner(c, a, b, p_next)) {
            return false;
          }
        } else {
          if (ray_enters_convex_corner(b, c, a, p_prev) ||
              ray_enters_convex_corner(b, c, a, p_next)) {
            return false;
          }
        }
        continue;
      }
      if (point_in_closed_triangle_2d(a, b, c, p)) return false;
    }
    return true;
  };

  while (ring.size() > 3) {
    const std::size_t n = ring.size();
    // Collapse immediate 0-area hairpin spikes (ring[prev] == ring[next]).
    bool collapsed_spike = false;
    for (std::size_t i = 0; i < n; ++i) {
      const std::size_t prev = (i + n - 1) % n;
      const std::size_t next = (i + 1) % n;
      if (same_point_2d(points[static_cast<std::size_t>(ring[prev])],
                        points[static_cast<std::size_t>(ring[next])])) {
        ring.erase(ring.begin() + static_cast<std::ptrdiff_t>(i));
        collapsed_spike = true;
        break;
      }
    }
    if (collapsed_spike) continue;

    // Pick valid ear (maximize area / perimeter^2 quality on small rings for stability).
    std::size_t best_ear = n;
    double best_score = -1.0;
    for (std::size_t i = 0; i < n; ++i) {
      if (!is_valid_ear(i)) continue;
      const std::size_t prev = (i + n - 1) % n;
      const std::size_t next = (i + 1) % n;
      const auto& a = points[static_cast<std::size_t>(ring[prev])];
      const auto& b = points[static_cast<std::size_t>(ring[i])];
      const auto& c = points[static_cast<std::size_t>(ring[next])];
      const double area2 = tri_area2_2d(a, b, c);
      const double d0 = (b[0] - a[0]) * (b[0] - a[0]) + (b[1] - a[1]) * (b[1] - a[1]);
      const double d1 = (c[0] - b[0]) * (c[0] - b[0]) + (c[1] - b[1]) * (c[1] - b[1]);
      const double d2 = (a[0] - c[0]) * (a[0] - c[0]) + (a[1] - c[1]) * (a[1] - c[1]);
      const double score = area2 / (d0 + d1 + d2 + 1e-30);
      if (score > best_score) {
        best_score = score;
        best_ear = i;
        if (n > 64) break;
      }
    }

    if (best_ear != n) {
      const std::size_t prev = (best_ear + n - 1) % n;
      const std::size_t next = (best_ear + 1) % n;
      triangles.push_back({ring[prev], ring[best_ear], ring[next]});
      ring.erase(ring.begin() + static_cast<std::ptrdiff_t>(best_ear));
      continue;
    }

    // Remove a collinear flat vertex if no strict ear was found.
    bool removed_flat = false;
    for (std::size_t i = 0; i < n; ++i) {
      const std::size_t prev = (i + n - 1) % n;
      const std::size_t next = (i + 1) % n;
      const auto& a = points[static_cast<std::size_t>(ring[prev])];
      const auto& b = points[static_cast<std::size_t>(ring[i])];
      const auto& c = points[static_cast<std::size_t>(ring[next])];
      if (orient2d_filtered(a.data(), b.data(), c.data()) == 0) {
        ring.erase(ring.begin() + static_cast<std::ptrdiff_t>(i));
        removed_flat = true;
        break;
      }
    }
    if (removed_flat) continue;

    // Last-resort degenerate fallback: clip the most convex vertex to guarantee termination.
    std::size_t fallback = 0;
    double best_area = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i) {
      const std::size_t prev = (i + n - 1) % n;
      const std::size_t next = (i + 1) % n;
      const double a2 = tri_area2_2d(points[static_cast<std::size_t>(ring[prev])],
                                     points[static_cast<std::size_t>(ring[i])],
                                     points[static_cast<std::size_t>(ring[next])]);
      if (a2 > best_area) {
        best_area = a2;
        fallback = i;
      }
    }
    const std::size_t prev = (fallback + n - 1) % n;
    const std::size_t next = (fallback + 1) % n;
    if (orient2d_filtered(points[static_cast<std::size_t>(ring[prev])].data(),
                          points[static_cast<std::size_t>(ring[fallback])].data(),
                          points[static_cast<std::size_t>(ring[next])].data()) > 0) {
      triangles.push_back({ring[prev], ring[fallback], ring[next]});
    }
    ring.erase(ring.begin() + static_cast<std::ptrdiff_t>(fallback));
  }

  if (ring.size() == 3) {
    if (orient2d_filtered(points[static_cast<std::size_t>(ring[0])].data(),
                          points[static_cast<std::size_t>(ring[1])].data(),
                          points[static_cast<std::size_t>(ring[2])].data()) > 0) {
      triangles.push_back({ring[0], ring[1], ring[2]});
    }
  }
  return triangles;
}

// ------------------------------------------------------------------ ExportedCadModel

phx_mc_cad_model ExportedCadModel::view() const noexcept {
  phx_mc_cad_model m{};
  m.node_count = static_cast<int64_t>(node_kinds.size());
  m.node_kinds = node_kinds.empty() ? nullptr : node_kinds.data();
  m.node_integer_offsets = node_integer_offsets.empty() ? nullptr : node_integer_offsets.data();
  m.node_integers = node_integers.empty() ? nullptr : node_integers.data();
  m.node_real_offsets = node_real_offsets.empty() ? nullptr : node_real_offsets.data();
  m.node_reals = node_reals.empty() ? nullptr : node_reals.data();
  m.corner_count = static_cast<int64_t>(corner_points.size() / 3);
  m.corner_points = corner_points.empty() ? nullptr : corner_points.data();
  m.surface_count = static_cast<int64_t>(surface_nodes.size());
  m.surface_nodes = surface_nodes.empty() ? nullptr : surface_nodes.data();
  m.surface_orientations = surface_orientations.empty() ? nullptr : surface_orientations.data();
  m.surface_periods = surface_periods.empty() ? nullptr : surface_periods.data();
  m.surface_parameter_domains =
      surface_parameter_domains.empty() ? nullptr : surface_parameter_domains.data();
  m.curve_count = static_cast<int64_t>(curve_nodes.size());
  m.curve_nodes = curve_nodes.empty() ? nullptr : curve_nodes.data();
  m.curve_corners = curve_corners.empty() ? nullptr : curve_corners.data();
  m.curve_ranges = curve_ranges.empty() ? nullptr : curve_ranges.data();
  m.loop_count = static_cast<int64_t>(loop_surfaces.size());
  m.loop_use_offsets = loop_use_offsets.empty() ? nullptr : loop_use_offsets.data();
  m.loop_surfaces = loop_surfaces.empty() ? nullptr : loop_surfaces.data();
  m.use_count = static_cast<int64_t>(use_kinds.size());
  m.use_kinds = use_kinds.empty() ? nullptr : use_kinds.data();
  m.use_entities = use_entities.empty() ? nullptr : use_entities.data();
  m.use_senses = use_senses.empty() ? nullptr : use_senses.data();
  m.use_ranges = use_ranges.empty() ? nullptr : use_ranges.data();
  m.use_pcurve_nodes = use_pcurve_nodes.empty() ? nullptr : use_pcurve_nodes.data();
  m.region_count = region_surface_offsets.empty()
                       ? 0
                       : static_cast<int64_t>(region_surface_offsets.size()) - 1;
  m.region_surface_offsets =
      region_surface_offsets.empty() ? nullptr : region_surface_offsets.data();
  m.region_surfaces = region_surfaces.empty() ? nullptr : region_surfaces.data();
  m.region_orientations = region_orientations.empty() ? nullptr : region_orientations.data();
  return m;
}

// ------------------------------------------------------------------ BrepSession

void BrepSession::clear() {
  vertex_points_.clear();
  vertex_tolerances_.clear();
  edge_v0_.clear();
  edge_v1_.clear();
  edge_curve_node_.clear();
  edge_t0_.clear();
  edge_t1_.clear();
  edge_bbox_min_.clear();
  edge_bbox_max_.clear();
  edge_degenerate_.clear();
  coedge_edge_.clear();
  coedge_sense_.clear();
  coedge_pcurve_node_.clear();
  coedge_t0_.clear();
  coedge_t1_.clear();
  coedge_uv_offset_.clear();
  coedge_uv_count_.clear();
  coedge_uv_points_.clear();
  coedge_periodic_shift_.clear();
  loop_face_.clear();
  loop_coedge_offset_.clear();
  loop_coedge_count_.clear();
  loop_is_outer_.clear();
  face_surface_node_.clear();
  face_orientation_.clear();
  face_periods_.clear();
  face_uv_domain_.clear();
  face_bbox_min_.clear();
  face_bbox_max_.clear();
  face_loop_offset_.clear();
  face_loop_count_.clear();
  face_plane_normal_.clear();
  face_plane_offset_.clear();
  face_is_planar_.clear();
  shell_face_offset_.clear();
  shell_face_count_.clear();
  shell_faces_.clear();
  shell_face_orientations_.clear();
  shell_is_closed_.clear();
  shell_signed_volume_sign_.clear();
  shell_signed_volume_.clear();
  solid_shell_offset_.clear();
  solid_shell_count_.clear();
  solid_shells_.clear();
  cad_nodes_.clear();
  face_bvh_.clear();
  edge_bvh_.clear();
  face_triangle_offsets_.clear();
  face_triangles_.clear();
  face_solid_use_offsets_.clear();
  face_solid_uses_.clear();
}

int32_t BrepSession::add_vertex(const double point[3], double tolerance_bound) {
  const int32_t id = vertex_count();
  vertex_points_.push_back(clean_zero(point[0]));
  vertex_points_.push_back(clean_zero(point[1]));
  vertex_points_.push_back(clean_zero(point[2]));
  vertex_tolerances_.push_back(tolerance_bound);
  return id;
}

int32_t BrepSession::add_edge(int32_t v0, int32_t v1, int32_t curve_node, double t0, double t1,
                              bool degenerate, const double* explicit_bbox_min,
                              const double* explicit_bbox_max) {
  const int32_t id = edge_count();
  edge_v0_.push_back(v0);
  edge_v1_.push_back(v1);
  edge_curve_node_.push_back(curve_node);
  edge_t0_.push_back(clean_zero(t0));
  edge_t1_.push_back(clean_zero(t1));
  edge_degenerate_.push_back(degenerate ? 1u : 0u);
  if (explicit_bbox_min != nullptr && explicit_bbox_max != nullptr) {
    for (int a = 0; a < 3; ++a) {
      edge_bbox_min_.push_back(clean_zero(explicit_bbox_min[a]));
      edge_bbox_max_.push_back(clean_zero(explicit_bbox_max[a]));
    }
  } else {
    const double* p0 = vertex_point(v0);
    const double* p1 = vertex_point(v1);
    for (int a = 0; a < 3; ++a) {
      edge_bbox_min_.push_back(clean_zero(std::min(p0[a], p1[a])));
      edge_bbox_max_.push_back(clean_zero(std::max(p0[a], p1[a])));
    }
  }
  return id;
}

int32_t BrepSession::add_coedge(int32_t edge_id, int8_t sense, const double* uv_points,
                                int32_t uv_count, int32_t pcurve_node, double t0, double t1,
                                double periodic_shift_u, double periodic_shift_v) {
  const int32_t id = coedge_count();
  coedge_edge_.push_back(edge_id);
  coedge_sense_.push_back(sense >= 0 ? static_cast<int8_t>(1) : static_cast<int8_t>(-1));
  coedge_pcurve_node_.push_back(pcurve_node);
  coedge_t0_.push_back(clean_zero(t0));
  coedge_t1_.push_back(clean_zero(t1));
  const int64_t uv_off = static_cast<int64_t>(coedge_uv_points_.size() / 2);
  coedge_uv_offset_.push_back(uv_off);
  const int32_t count = (uv_points != nullptr && uv_count > 0) ? uv_count : 0;
  coedge_uv_count_.push_back(count);
  for (int32_t i = 0; i < count * 2; ++i) {
    coedge_uv_points_.push_back(clean_zero(uv_points[i]));
  }
  coedge_periodic_shift_.push_back(clean_zero(periodic_shift_u));
  coedge_periodic_shift_.push_back(clean_zero(periodic_shift_v));
  return id;
}

int32_t BrepSession::add_loop(int32_t face_id, int64_t coedge_offset, int32_t coedge_count,
                              bool is_outer) {
  const int32_t id = loop_count();
  loop_face_.push_back(face_id);
  loop_coedge_offset_.push_back(coedge_offset);
  loop_coedge_count_.push_back(coedge_count);
  loop_is_outer_.push_back(is_outer ? 1u : 0u);
  return id;
}

int32_t BrepSession::add_face(int32_t surface_node, int8_t orientation, const double periods[2],
                              const double uv_domain[4], int64_t loop_offset, int32_t loop_count,
                              bool is_planar, const double* plane_normal, double plane_offset,
                              const double* explicit_bbox_min, const double* explicit_bbox_max) {
  const int32_t id = face_count();
  face_surface_node_.push_back(surface_node);
  face_orientation_.push_back(orientation >= 0 ? static_cast<int8_t>(1) : static_cast<int8_t>(-1));
  if (periods != nullptr) {
    face_periods_.push_back(clean_zero(periods[0]));
    face_periods_.push_back(clean_zero(periods[1]));
  } else {
    face_periods_.push_back(0.0);
    face_periods_.push_back(0.0);
  }
  if (uv_domain != nullptr) {
    for (int i = 0; i < 4; ++i) face_uv_domain_.push_back(clean_zero(uv_domain[i]));
  } else {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    face_uv_domain_.push_back(-kInf);
    face_uv_domain_.push_back(kInf);
    face_uv_domain_.push_back(-kInf);
    face_uv_domain_.push_back(kInf);
  }
  face_loop_offset_.push_back(loop_offset);
  face_loop_count_.push_back(loop_count);
  face_is_planar_.push_back(is_planar ? 1u : 0u);

  if (is_planar && plane_normal != nullptr) {
    const double len = geometry::length(plane_normal);
    if (len > 0.0) {
      face_plane_normal_.push_back(snap_tiny(plane_normal[0] / len));
      face_plane_normal_.push_back(snap_tiny(plane_normal[1] / len));
      face_plane_normal_.push_back(snap_tiny(plane_normal[2] / len));
      face_plane_offset_.push_back(snap_tiny(plane_offset / len));
    } else {
      face_plane_normal_.push_back(0.0);
      face_plane_normal_.push_back(0.0);
      face_plane_normal_.push_back(1.0);
      face_plane_offset_.push_back(0.0);
    }
  } else {
    face_plane_normal_.push_back(0.0);
    face_plane_normal_.push_back(0.0);
    face_plane_normal_.push_back(0.0);
    face_plane_offset_.push_back(0.0);
  }

  if (explicit_bbox_min != nullptr && explicit_bbox_max != nullptr) {
    for (int a = 0; a < 3; ++a) {
      face_bbox_min_.push_back(clean_zero(explicit_bbox_min[a]));
      face_bbox_max_.push_back(clean_zero(explicit_bbox_max[a]));
    }
  } else {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    for (int a = 0; a < 3; ++a) {
      face_bbox_min_.push_back(kInf);
      face_bbox_max_.push_back(-kInf);
    }
  }
  return id;
}

void BrepSession::set_face_loops(int32_t face_id, int64_t loop_offset, int32_t loop_count) {
  const std::size_t idx = static_cast<std::size_t>(face_id);
  face_loop_offset_[idx] = loop_offset;
  face_loop_count_[idx] = loop_count;
}

int32_t BrepSession::add_shell(const int32_t* faces, const int8_t* orientations, int32_t count,
                               bool is_closed, int8_t signed_volume_sign, double signed_volume) {
  const int32_t id = shell_count();
  shell_face_offset_.push_back(static_cast<int64_t>(shell_faces_.size()));
  shell_face_count_.push_back(count);
  for (int32_t i = 0; i < count; ++i) {
    shell_faces_.push_back(faces[i]);
    shell_face_orientations_.push_back(
        orientations != nullptr ? orientations[i] : static_cast<int8_t>(1));
  }
  shell_is_closed_.push_back(is_closed ? 1u : 0u);
  shell_signed_volume_sign_.push_back(signed_volume_sign);
  shell_signed_volume_.push_back(clean_zero(signed_volume));
  return id;
}

int32_t BrepSession::add_solid(const int32_t* shells, int32_t count) {
  const int32_t id = solid_count();
  solid_shell_offset_.push_back(static_cast<int64_t>(solid_shells_.size()));
  solid_shell_count_.push_back(count);
  for (int32_t i = 0; i < count; ++i) {
    solid_shells_.push_back(shells[i]);
  }
  return id;
}

void BrepSession::set_shells_and_solids(const ReconstructedShells& r) {
  shell_face_offset_ = r.shell_face_offset;
  shell_face_count_ = r.shell_face_count;
  shell_faces_ = r.shell_faces;
  shell_face_orientations_ = r.shell_face_orientations;
  shell_is_closed_ = r.shell_is_closed;
  shell_signed_volume_sign_ = r.shell_signed_volume_sign;
  shell_signed_volume_ = r.shell_signed_volume;
  solid_shell_offset_ = r.solid_shell_offset;
  solid_shell_count_ = r.solid_shell_count;
  solid_shells_ = r.solid_shells;
}

bool BrepSession::face_outward_normal(int32_t face_id, double out_normal[3]) const noexcept {
  if (face_id < 0 || face_id >= face_count()) return false;
  const std::size_t f = static_cast<std::size_t>(face_id);
  if (face_is_planar_[f] == 0) return false;
  const double s = static_cast<double>(face_orientation_[f]);
  out_normal[0] = snap_tiny(s * face_plane_normal_[f * 3 + 0]);
  out_normal[1] = snap_tiny(s * face_plane_normal_[f * 3 + 1]);
  out_normal[2] = snap_tiny(s * face_plane_normal_[f * 3 + 2]);
  return true;
}

bool BrepSession::face_supporting_plane_frame(int32_t face_id, PlaneFrame& out) const noexcept {
  if (face_id < 0 || face_id >= face_count()) return false;
  const std::size_t f = static_cast<std::size_t>(face_id);
  if (face_is_planar_[f] == 0) return false;
  return make_plane_frame(&face_plane_normal_[f * 3], face_plane_offset_[f], out);
}

void BrepSession::rebuild_face_triangulations() {
  const int32_t fcount = face_count();
  face_triangle_offsets_.assign(static_cast<std::size_t>(fcount) + 1, 0);
  face_triangles_.clear();
  face_triangles_.reserve(static_cast<std::size_t>(fcount) * 2);

  std::vector<std::array<double, 2>> uv_pts;
  std::vector<int32_t> local_to_global;
  std::vector<int32_t> outer_local;
  std::vector<std::vector<int32_t>> holes_local;

  for (int32_t f = 0; f < fcount; ++f) {
    face_triangle_offsets_[static_cast<std::size_t>(f)] =
        static_cast<int64_t>(face_triangles_.size());
    const int64_t l_begin = face_loop_offset_[static_cast<std::size_t>(f)];
    const int32_t l_count = face_loop_count_[static_cast<std::size_t>(f)];
    if (l_count <= 0) continue;

    PlaneFrame frame{};
    const bool planar = face_supporting_plane_frame(f, frame);
    const int8_t f_orient = face_orientation_[static_cast<std::size_t>(f)];

    uv_pts.clear();
    local_to_global.clear();
    outer_local.clear();
    holes_local.clear();

    for (int32_t li = 0; li < l_count; ++li) {
      const std::size_t l_idx = static_cast<std::size_t>(l_begin + li);
      const int64_t c_begin = loop_coedge_offset_[l_idx];
      const int32_t c_count = loop_coedge_count_[l_idx];
      if (c_count < 3) continue;

      std::vector<int32_t> loop_local;
      loop_local.reserve(static_cast<std::size_t>(c_count));
      for (int32_t ci = 0; ci < c_count; ++ci) {
        const std::size_t c_idx = static_cast<std::size_t>(c_begin + ci);
        const int32_t e = coedge_edge_[c_idx];
        const int8_t sense = coedge_sense_[c_idx];
        const int32_t v_start =
            (sense > 0) ? edge_v0_[static_cast<std::size_t>(e)]
                        : edge_v1_[static_cast<std::size_t>(e)];
        const int32_t local_id = static_cast<int32_t>(uv_pts.size());
        local_to_global.push_back(v_start);
        if (planar) {
          uv_pts.push_back(project_to_plane(frame, vertex_point(v_start)));
        } else if (coedge_uv_count_[c_idx] > 0) {
          const std::size_t uv_off = static_cast<std::size_t>(coedge_uv_offset_[c_idx]) * 2;
          uv_pts.push_back({coedge_uv_points_[uv_off], coedge_uv_points_[uv_off + 1]});
        } else {
          const double* p = vertex_point(v_start);
          uv_pts.push_back({p[0], p[1]});
        }
        loop_local.push_back(local_id);
      }

      // If face_orientation == -1, loops are CW in underlying UV; reverse so
      // triangulate_polygon_with_holes_2d receives CCW outer / CW holes.
      if (f_orient < 0) {
        std::reverse(loop_local.begin(), loop_local.end());
      }

      if (loop_is_outer_[l_idx] != 0 && outer_local.empty()) {
        outer_local = std::move(loop_local);
      } else {
        holes_local.push_back(std::move(loop_local));
      }
    }

    if (outer_local.size() < 3) continue;

    // O(1) fast path for triangles and convex quads without holes!
    if (holes_local.empty() && outer_local.size() == 3) {
      int32_t g0 = local_to_global[static_cast<std::size_t>(outer_local[0])];
      int32_t g1 = local_to_global[static_cast<std::size_t>(outer_local[1])];
      int32_t g2 = local_to_global[static_cast<std::size_t>(outer_local[2])];
      if (f_orient < 0) std::swap(g1, g2);
      face_triangles_.push_back({g0, g1, g2});
      continue;
    }
    if (holes_local.empty() && outer_local.size() == 4) {
      const auto& p0 = uv_pts[static_cast<std::size_t>(outer_local[0])];
      const auto& p1 = uv_pts[static_cast<std::size_t>(outer_local[1])];
      const auto& p2 = uv_pts[static_cast<std::size_t>(outer_local[2])];
      const auto& p3 = uv_pts[static_cast<std::size_t>(outer_local[3])];
      if (orient2d_filtered(p0.data(), p1.data(), p2.data()) > 0 &&
          orient2d_filtered(p1.data(), p2.data(), p3.data()) > 0 &&
          orient2d_filtered(p2.data(), p3.data(), p0.data()) > 0 &&
          orient2d_filtered(p3.data(), p0.data(), p1.data()) > 0) {
        int32_t g0 = local_to_global[static_cast<std::size_t>(outer_local[0])];
        int32_t g1 = local_to_global[static_cast<std::size_t>(outer_local[1])];
        int32_t g2 = local_to_global[static_cast<std::size_t>(outer_local[2])];
        int32_t g3 = local_to_global[static_cast<std::size_t>(outer_local[3])];
        if (f_orient < 0) {
          face_triangles_.push_back({g0, g2, g1});
          face_triangles_.push_back({g0, g3, g2});
        } else {
          face_triangles_.push_back({g0, g1, g2});
          face_triangles_.push_back({g0, g2, g3});
        }
        continue;
      }
    }

    auto tris_local = triangulate_polygon_with_holes_2d(uv_pts, outer_local, holes_local);
    for (const auto& t : tris_local) {
      int32_t g0 = local_to_global[static_cast<std::size_t>(t[0])];
      int32_t g1 = local_to_global[static_cast<std::size_t>(t[1])];
      int32_t g2 = local_to_global[static_cast<std::size_t>(t[2])];
      // Flip triangle winding back so 3D normal always matches face outward normal.
      if (f_orient < 0) std::swap(g1, g2);
      face_triangles_.push_back({g0, g1, g2});
    }
  }
  face_triangle_offsets_[static_cast<std::size_t>(fcount)] =
      static_cast<int64_t>(face_triangles_.size());
}

void BrepSession::rebuild_face_solid_uses() {
  const int32_t fcount = face_count();
  const int32_t bcount = solid_count();
  std::vector<int32_t> counts(static_cast<std::size_t>(fcount), 0);

  for (int32_t b = 0; b < bcount; ++b) {
    const int64_t s_off = solid_shell_offset_[static_cast<std::size_t>(b)];
    const int32_t s_cnt = solid_shell_count_[static_cast<std::size_t>(b)];
    for (int32_t si = 0; si < s_cnt; ++si) {
      const int32_t s = solid_shells_[static_cast<std::size_t>(s_off + si)];
      const int64_t f_off = shell_face_offset_[static_cast<std::size_t>(s)];
      const int32_t f_cnt = shell_face_count_[static_cast<std::size_t>(s)];
      for (int32_t fi = 0; fi < f_cnt; ++fi) {
        const int32_t f = shell_faces_[static_cast<std::size_t>(f_off + fi)];
        if (f >= 0 && f < fcount) ++counts[static_cast<std::size_t>(f)];
      }
    }
  }

  face_solid_use_offsets_.assign(static_cast<std::size_t>(fcount) + 1, 0);
  for (int32_t f = 0; f < fcount; ++f) {
    face_solid_use_offsets_[static_cast<std::size_t>(f) + 1] =
        face_solid_use_offsets_[static_cast<std::size_t>(f)] + counts[static_cast<std::size_t>(f)];
  }
  face_solid_uses_.resize(static_cast<std::size_t>(face_solid_use_offsets_.back()));
  std::vector<int64_t> cursor = face_solid_use_offsets_;

  for (int32_t b = 0; b < bcount; ++b) {
    const int64_t s_off = solid_shell_offset_[static_cast<std::size_t>(b)];
    const int32_t s_cnt = solid_shell_count_[static_cast<std::size_t>(b)];
    for (int32_t si = 0; si < s_cnt; ++si) {
      const int32_t s = solid_shells_[static_cast<std::size_t>(s_off + si)];
      const int64_t f_off = shell_face_offset_[static_cast<std::size_t>(s)];
      const int32_t f_cnt = shell_face_count_[static_cast<std::size_t>(s)];
      for (int32_t fi = 0; fi < f_cnt; ++fi) {
        const std::size_t idx = static_cast<std::size_t>(f_off + fi);
        const int32_t f = shell_faces_[idx];
        const int8_t orient = shell_face_orientations_[idx];
        if (f >= 0 && f < fcount) {
          const int64_t dst = cursor[static_cast<std::size_t>(f)]++;
          face_solid_uses_[static_cast<std::size_t>(dst)] = {b, orient};
        }
      }
    }
  }
}

int32_t BrepSession::commit() {
  GradualNearestScope fp_scope;
  // Populate any uninitialized face AABBs from their loop edges.
  const int32_t fcount = face_count();
  for (int32_t f = 0; f < fcount; ++f) {
    const std::size_t fu = static_cast<std::size_t>(f);
    if (!std::isfinite(face_bbox_min_[fu * 3]) || !std::isfinite(face_bbox_max_[fu * 3])) {
      constexpr double kInf = std::numeric_limits<double>::infinity();
      double lo[3] = {kInf, kInf, kInf};
      double hi[3] = {-kInf, -kInf, -kInf};
      const int64_t l_begin = face_loop_offset_[fu];
      const int32_t l_count = face_loop_count_[fu];
      bool any = false;
      for (int32_t li = 0; li < l_count; ++li) {
        const std::size_t l_idx = static_cast<std::size_t>(l_begin + li);
        const int64_t c_begin = loop_coedge_offset_[l_idx];
        const int32_t c_count = loop_coedge_count_[l_idx];
        for (int32_t ci = 0; ci < c_count; ++ci) {
          const int32_t e = coedge_edge_[static_cast<std::size_t>(c_begin + ci)];
          const std::size_t eu = static_cast<std::size_t>(e);
          for (int a = 0; a < 3; ++a) {
            lo[a] = std::min(lo[a], edge_bbox_min_[eu * 3 + static_cast<std::size_t>(a)]);
            hi[a] = std::max(hi[a], edge_bbox_max_[eu * 3 + static_cast<std::size_t>(a)]);
          }
          any = true;
        }
      }
      if (!any) {
        lo[0] = lo[1] = lo[2] = 0.0;
        hi[0] = hi[1] = hi[2] = 0.0;
      }
      for (int a = 0; a < 3; ++a) {
        face_bbox_min_[fu * 3 + static_cast<std::size_t>(a)] = clean_zero(lo[a]);
        face_bbox_max_[fu * 3 + static_cast<std::size_t>(a)] = clean_zero(hi[a]);
      }
    }
  }

  // Build deterministic SAH BVHs over faces and edges.
  int32_t status = face_bvh_.build(static_cast<int64_t>(fcount),
                                   face_bbox_min_.empty() ? nullptr : face_bbox_min_.data(),
                                   face_bbox_max_.empty() ? nullptr : face_bbox_max_.data());
  if (status != PHX_MC_OK) return status;

  const int32_t ecount = edge_count();
  status = edge_bvh_.build(static_cast<int64_t>(ecount),
                           edge_bbox_min_.empty() ? nullptr : edge_bbox_min_.data(),
                           edge_bbox_max_.empty() ? nullptr : edge_bbox_max_.data());
  if (status != PHX_MC_OK) return status;

  rebuild_face_triangulations();
  rebuild_face_solid_uses();
  ++generation_;
  return PHX_MC_OK;
}

int32_t BrepSession::reconstruct_shells(const uint8_t* double_sided_faces, int32_t parallelism) {
  // Ensure face bboxes, BVH, and triangulations are up to date first.
  const int32_t prep = commit();
  if (prep != PHX_MC_OK) return prep;
  const ReconstructedShells reconstructed =
      reconstruct_shells_from_oriented_faces(*this, double_sided_faces, parallelism);
  set_shells_and_solids(reconstructed);
  rebuild_face_solid_uses();
  ++generation_;
  return PHX_MC_OK;
}

std::vector<FacePair> BrepSession::broad_phase_face_pairs(const BrepSession& other,
                                                          int32_t parallelism,
                                                          double tolerance) const {
  return face_bvh_.overlap_pairs(other.face_bvh_, tolerance, parallelism);
}

std::vector<FacePair> BrepSession::broad_phase_self_face_pairs(int32_t parallelism,
                                                               double tolerance) const {
  return face_bvh_.self_overlap_pairs(tolerance, parallelism);
}

std::vector<int32_t> BrepSession::query_faces_near_box(const double box_min[3],
                                                       const double box_max[3],
                                                       double tolerance) const {
  std::vector<int32_t> out;
  face_bvh_.query_box(box_min, box_max, tolerance, out);
  return out;
}

std::vector<int32_t> BrepSession::query_faces_near_point(const double point[3],
                                                         double radius) const {
  const double r = radius < 0.0 ? 0.0 : radius;
  const double lo[3] = {point[0] - r, point[1] - r, point[2] - r};
  const double hi[3] = {point[0] + r, point[1] + r, point[2] + r};
  std::vector<int32_t> candidates;
  face_bvh_.query_box(lo, hi, 0.0, candidates);
  std::vector<int32_t> result;
  result.reserve(candidates.size());
  for (int32_t f : candidates) {
    const int64_t t_begin = face_triangle_offsets_[static_cast<std::size_t>(f)];
    const int64_t t_end = face_triangle_offsets_[static_cast<std::size_t>(f) + 1];
    bool hit = (t_begin == t_end);
    for (int64_t t = t_begin; t < t_end; ++t) {
      const auto& tri = face_triangles_[static_cast<std::size_t>(t)];
      const double dist = geometry::point_triangle_distance(
          point, vertex_point(tri[0]), vertex_point(tri[1]), vertex_point(tri[2]));
      if (dist <= r) {
        hit = true;
        break;
      }
    }
    if (hit) result.push_back(f);
  }
  return result;
}

bool BrepSession::face_interior_sample(int32_t face_id, double out_point[3]) const noexcept {
  if (face_id < 0 || face_id >= face_count()) return false;
  const int64_t t_begin = face_triangle_offsets_[static_cast<std::size_t>(face_id)];
  const int64_t t_end = face_triangle_offsets_[static_cast<std::size_t>(face_id) + 1];
  if (t_begin >= t_end) return false;

  int64_t best_t = t_begin;
  double best_area2 = -1.0;
  for (int64_t t = t_begin; t < t_end; ++t) {
    const auto& tri = face_triangles_[static_cast<std::size_t>(t)];
    const double* a = vertex_point(tri[0]);
    const double* b = vertex_point(tri[1]);
    const double* c = vertex_point(tri[2]);
    double ab[3], ac[3], cr[3];
    geometry::difference(b, a, ab);
    geometry::difference(c, a, ac);
    geometry::cross(ab, ac, cr);
    const double area2 = geometry::dot(cr, cr);
    if (area2 > best_area2) {
      best_area2 = area2;
      best_t = t;
    }
  }
  const auto& tri = face_triangles_[static_cast<std::size_t>(best_t)];
  const double* a = vertex_point(tri[0]);
  const double* b = vertex_point(tri[1]);
  const double* c = vertex_point(tri[2]);
  constexpr double kThird = 1.0 / 3.0;
  out_point[0] = clean_zero((a[0] + b[0] + c[0]) * kThird);
  out_point[1] = clean_zero((a[1] + b[1] + c[1]) * kThird);
  out_point[2] = clean_zero((a[2] + b[2] + c[2]) * kThird);
  return true;
}

PointLocationResult BrepSession::locate_single_point(const double point[3],
                                                     double boundary_tolerance,
                                                     const double* required_coplanar_normal,
                                                     double coplanar_cos_threshold) const {
  PointLocationResult res{};
  if (solid_count() == 0 || face_bvh_.empty()) return res;
  if (!geometry::point_in_domain(point)) {
    res.status = PointSolidStatus::kUnresolved;
    return res;
  }

  const double tol = boundary_tolerance < 0.0 ? 0.0 : boundary_tolerance;

  // Thread-local scratch avoids per-query heap allocations inside parallel loops.
  thread_local std::vector<int32_t> candidates;
  thread_local std::vector<std::pair<int32_t, int32_t>> solid_deltas;

  // Step 1: Boundary hit check via BVH box query.
  face_bvh_.query_box(point, point, tol, candidates);
  for (int32_t f : candidates) {
    if (required_coplanar_normal != nullptr) {
      double fn[3];
      if (!face_outward_normal(f, fn)) continue;
      const double cos_ang = std::fabs(geometry::dot(fn, required_coplanar_normal));
      if (cos_ang < coplanar_cos_threshold) continue;
    }
    const int64_t t_begin = face_triangle_offsets_[static_cast<std::size_t>(f)];
    const int64_t t_end = face_triangle_offsets_[static_cast<std::size_t>(f) + 1];
    for (int64_t t = t_begin; t < t_end; ++t) {
      const auto& tri = face_triangles_[static_cast<std::size_t>(t)];
      const double* a = vertex_point(tri[0]);
      const double* b = vertex_point(tri[1]);
      const double* c = vertex_point(tri[2]);
      const double dist = geometry::point_triangle_distance(point, a, b, c);
      if (dist <= tol) {
        res.status = PointSolidStatus::kOnBoundary;
        res.face_id = f;
        const int64_t u_begin = face_solid_use_offsets_[static_cast<std::size_t>(f)];
        const int64_t u_end = face_solid_use_offsets_[static_cast<std::size_t>(f) + 1];
        if (u_begin < u_end) {
          res.solid_id = face_solid_uses_[static_cast<std::size_t>(u_begin)].solid_id;
        }
        return res;
      }
    }
  }

  // Step 2: Exact SoS +X ray parity via face BVH.
  face_bvh_.query_ray_plus_x(point, 0.0, candidates);
  if (candidates.empty()) return res;

  solid_deltas.clear();
  for (int32_t f : candidates) {
    const std::size_t fu = static_cast<std::size_t>(f);
    // Exact skip: a face with constant Y or constant Z has zero YZ projection area
    // and therefore identically zero +X ray winding across every triangle.
    if (face_bbox_min_[fu * 3 + 1] == face_bbox_max_[fu * 3 + 1] ||
        face_bbox_min_[fu * 3 + 2] == face_bbox_max_[fu * 3 + 2]) {
      continue;
    }
    const int64_t u_begin = face_solid_use_offsets_[fu];
    const int64_t u_end = face_solid_use_offsets_[fu + 1];
    if (u_begin == u_end) continue;

    const int64_t t_begin = face_triangle_offsets_[fu];
    const int64_t t_end = face_triangle_offsets_[fu + 1];
    int32_t face_winding = 0;
    for (int64_t t = t_begin; t < t_end; ++t) {
      const auto& tri = face_triangles_[static_cast<std::size_t>(t)];
      face_winding += ray_plus_x_triangle_winding(point, vertex_point(tri[0]),
                                                  vertex_point(tri[1]), vertex_point(tri[2]));
    }
    if (face_winding == 0) continue;

    for (int64_t u = u_begin; u < u_end; ++u) {
      const FaceSolidUse& use = face_solid_uses_[static_cast<std::size_t>(u)];
      solid_deltas.emplace_back(use.solid_id, face_winding * static_cast<int32_t>(use.orientation));
    }
  }

  if (solid_deltas.empty()) return res;
  std::sort(solid_deltas.begin(), solid_deltas.end());

  int32_t cur_solid = solid_deltas[0].first;
  int32_t cur_sum = 0;
  for (const auto& entry : solid_deltas) {
    if (entry.first != cur_solid) {
      if (cur_sum > 0) {
        res.status = PointSolidStatus::kInside;
        res.solid_id = cur_solid;
        return res;
      }
      cur_solid = entry.first;
      cur_sum = 0;
    }
    cur_sum += entry.second;
  }
  if (cur_sum > 0) {
    res.status = PointSolidStatus::kInside;
    res.solid_id = cur_solid;
  }
  return res;
}

std::vector<PointLocationResult> BrepSession::locate_point_in_solids(
    const double* points, int64_t count, int32_t parallelism, double boundary_tolerance) const {
  GradualNearestScope fp_scope;
  std::vector<PointLocationResult> results;
  if (count <= 0 || points == nullptr) return results;
  const std::size_t n = static_cast<std::size_t>(count);
  results.resize(n);

  const uint32_t workers = static_cast<uint32_t>(std::max<int32_t>(parallelism, 1));
  if (workers == 1 || n < 32) {
    for (std::size_t i = 0; i < n; ++i) {
      results[i] = locate_single_point(&points[i * 3], boundary_tolerance);
    }
  } else {
    ParallelRequest req{32, workers};
    parallel_for(n, req, [&](std::size_t begin, std::size_t end, ChunkContext&) {
      GradualNearestScope worker_fp;
      for (std::size_t i = begin; i < end; ++i) {
        results[i] = locate_single_point(&points[i * 3], boundary_tolerance);
      }
    });
  }
  return results;
}

double BrepSession::solid_volume(int32_t solid_id) const noexcept {
  if (solid_id < 0 || solid_id >= solid_count()) return 0.0;
  const int64_t s_off = solid_shell_offset_[static_cast<std::size_t>(solid_id)];
  const int32_t s_cnt = solid_shell_count_[static_cast<std::size_t>(solid_id)];
  double vol = 0.0;
  for (int32_t i = 0; i < s_cnt; ++i) {
    const int32_t s = solid_shells_[static_cast<std::size_t>(s_off + i)];
    vol += shell_signed_volume_[static_cast<std::size_t>(s)];
  }
  return clean_zero(vol);
}

double BrepSession::total_volume() const noexcept {
  double total = 0.0;
  for (int32_t b = 0; b < solid_count(); ++b) total += solid_volume(b);
  return clean_zero(total);
}

int32_t BrepSession::export_cad_model(ExportedCadModel& out) const {
  out.node_kinds = cad_nodes_.node_kinds;
  out.node_integer_offsets = cad_nodes_.node_integer_offsets;
  out.node_integers = cad_nodes_.node_integers;
  out.node_real_offsets = cad_nodes_.node_real_offsets;
  out.node_reals = cad_nodes_.node_reals;

  out.corner_points = vertex_points_;
  out.surface_nodes = face_surface_node_;
  out.surface_orientations = face_orientation_;
  out.surface_periods = face_periods_;
  out.surface_parameter_domains = face_uv_domain_;

  const int32_t ecount = edge_count();
  out.curve_nodes = edge_curve_node_;
  out.curve_corners.resize(static_cast<std::size_t>(ecount) * 2);
  out.curve_ranges.resize(static_cast<std::size_t>(ecount) * 2);
  for (int32_t e = 0; e < ecount; ++e) {
    const std::size_t eu = static_cast<std::size_t>(e);
    out.curve_corners[eu * 2 + 0] = edge_v0_[eu];
    out.curve_corners[eu * 2 + 1] = edge_v1_[eu];
    out.curve_ranges[eu * 2 + 0] = edge_t0_[eu];
    out.curve_ranges[eu * 2 + 1] = edge_t1_[eu];
  }

  const int32_t lcount = loop_count();
  out.loop_surfaces = loop_face_;
  out.loop_use_offsets.assign(static_cast<std::size_t>(lcount) + 1, 0);
  out.use_kinds.clear();
  out.use_entities.clear();
  out.use_senses.clear();
  out.use_ranges.clear();
  out.use_pcurve_nodes.clear();

  for (int32_t l = 0; l < lcount; ++l) {
    const std::size_t lu = static_cast<std::size_t>(l);
    out.loop_use_offsets[lu] = static_cast<int64_t>(out.use_kinds.size());
    const int64_t c_begin = loop_coedge_offset_[lu];
    const int32_t c_count = loop_coedge_count_[lu];
    for (int32_t ci = 0; ci < c_count; ++ci) {
      const std::size_t cu = static_cast<std::size_t>(c_begin + ci);
      const int32_t e = coedge_edge_[cu];
      const bool deg = edge_degenerate_[static_cast<std::size_t>(e)] != 0;
      out.use_kinds.push_back(deg ? static_cast<int8_t>(1) : static_cast<int8_t>(0));
      out.use_entities.push_back(deg ? edge_v0_[static_cast<std::size_t>(e)] : e);
      out.use_senses.push_back(coedge_sense_[cu]);
      out.use_ranges.push_back(coedge_t0_[cu]);
      out.use_ranges.push_back(coedge_t1_[cu]);
      out.use_pcurve_nodes.push_back(coedge_pcurve_node_[cu]);
    }
  }
  out.loop_use_offsets[static_cast<std::size_t>(lcount)] =
      static_cast<int64_t>(out.use_kinds.size());

  const int32_t bcount = solid_count();
  out.region_surface_offsets.assign(static_cast<std::size_t>(bcount) + 1, 0);
  out.region_surfaces.clear();
  out.region_orientations.clear();
  for (int32_t b = 0; b < bcount; ++b) {
    out.region_surface_offsets[static_cast<std::size_t>(b)] =
        static_cast<int64_t>(out.region_surfaces.size());
    const int64_t s_off = solid_shell_offset_[static_cast<std::size_t>(b)];
    const int32_t s_cnt = solid_shell_count_[static_cast<std::size_t>(b)];
    for (int32_t si = 0; si < s_cnt; ++si) {
      const int32_t s = solid_shells_[static_cast<std::size_t>(s_off + si)];
      const int64_t f_off = shell_face_offset_[static_cast<std::size_t>(s)];
      const int32_t f_cnt = shell_face_count_[static_cast<std::size_t>(s)];
      for (int32_t fi = 0; fi < f_cnt; ++fi) {
        const std::size_t idx = static_cast<std::size_t>(f_off + fi);
        out.region_surfaces.push_back(shell_faces_[idx]);
        out.region_orientations.push_back(shell_face_orientations_[idx]);
      }
    }
  }
  out.region_surface_offsets[static_cast<std::size_t>(bcount)] =
      static_cast<int64_t>(out.region_surfaces.size());
  return PHX_MC_OK;
}

// ------------------------------------------------------------------ Shell Reconstruction

ReconstructedShells reconstruct_shells_from_oriented_faces(
    const BrepSession& session, const uint8_t* double_sided_faces, int32_t /*parallelism*/) {
  GradualNearestScope fp_scope;
  ReconstructedShells out;
  const int32_t fcount = session.face_count();
  if (fcount == 0) return out;

  // Build half-face bank: each face emits (+1), plus (-1) if marked double-sided.
  struct HalfFace {
    int32_t face_id = -1;
    int8_t orientation = 1;
  };
  std::vector<HalfFace> half_faces;
  half_faces.reserve(static_cast<std::size_t>(fcount) * 2);
  for (int32_t f = 0; f < fcount; ++f) {
    half_faces.push_back({f, 1});
    if (double_sided_faces != nullptr && double_sided_faces[f] != 0) {
      half_faces.push_back({f, -1});
    }
  }
  const int32_t hf_count = static_cast<int32_t>(half_faces.size());

  // Compute outward normal per face (planar exact, fallback triangle normal).
  std::vector<std::array<double, 3>> face_normals(static_cast<std::size_t>(fcount), {0.0, 0.0, 1.0});
  for (int32_t f = 0; f < fcount; ++f) {
    double n[3];
    if (session.face_outward_normal(f, n)) {
      face_normals[static_cast<std::size_t>(f)] = {n[0], n[1], n[2]};
    } else {
      const int64_t t_begin = session.face_triangle_offsets()[static_cast<std::size_t>(f)];
      const int64_t t_end = session.face_triangle_offsets()[static_cast<std::size_t>(f) + 1];
      double acc[3] = {0.0, 0.0, 0.0};
      for (int64_t t = t_begin; t < t_end; ++t) {
        const auto& tri = session.face_triangles()[static_cast<std::size_t>(t)];
        double ab[3], ac[3], cr[3];
        geometry::difference(session.vertex_point(tri[1]), session.vertex_point(tri[0]), ab);
        geometry::difference(session.vertex_point(tri[2]), session.vertex_point(tri[0]), ac);
        geometry::cross(ab, ac, cr);
        acc[0] += cr[0];
        acc[1] += cr[1];
        acc[2] += cr[2];
      }
      const double len = geometry::length(acc);
      if (len > 0.0) {
        face_normals[static_cast<std::size_t>(f)] = {acc[0] / len, acc[1] / len, acc[2] / len};
      }
    }
  }

  // Collect every coedge use across all half-faces keyed by canonical undirected vertex pair.
  struct EdgeUse {
    uint64_t edge_key = 0;
    int32_t u = -1;
    int32_t v = -1;
    int32_t hf_id = -1;
    int32_t use_id = -1;
    int8_t sense = 1;  // +1 along u->v, -1 along v->u
    std::array<double, 3> inward_tangent = {0.0, 0.0, 0.0};
  };

  std::vector<EdgeUse> uses;
  uses.reserve(static_cast<std::size_t>(session.coedge_count()) * 2);
  std::vector<int32_t> hf_use_counts(static_cast<std::size_t>(hf_count), 0);

  for (int32_t hf = 0; hf < hf_count; ++hf) {
    const int32_t f = half_faces[static_cast<std::size_t>(hf)].face_id;
    const int8_t h_orient = half_faces[static_cast<std::size_t>(hf)].orientation;
    const auto& base_n = face_normals[static_cast<std::size_t>(f)];
    const double eff_n[3] = {base_n[0] * static_cast<double>(h_orient),
                             base_n[1] * static_cast<double>(h_orient),
                             base_n[2] * static_cast<double>(h_orient)};

    const int64_t l_begin = session.face_loop_offset()[static_cast<std::size_t>(f)];
    const int32_t l_count = session.face_loop_count()[static_cast<std::size_t>(f)];
    for (int32_t li = 0; li < l_count; ++li) {
      const std::size_t l_idx = static_cast<std::size_t>(l_begin + li);
      const int64_t c_begin = session.loop_coedge_offset()[l_idx];
      const int32_t c_count = session.loop_coedge_count()[l_idx];
      for (int32_t ci = 0; ci < c_count; ++ci) {
        const std::size_t c_idx = static_cast<std::size_t>(c_begin + ci);
        const int32_t e = session.coedge_edge()[c_idx];
        if (session.edge_degenerate()[static_cast<std::size_t>(e)] != 0) continue;
        const int32_t ev0 = session.edge_v0()[static_cast<std::size_t>(e)];
        const int32_t ev1 = session.edge_v1()[static_cast<std::size_t>(e)];
        if (ev0 == ev1) continue;

        const int8_t cs = session.coedge_sense()[c_idx];
        const int32_t start_v = (cs > 0) ? ev0 : ev1;
        const int32_t end_v = (cs > 0) ? ev1 : ev0;
        // Effective directed traversal after applying half-face orientation.
        const int32_t dir_v0 = (h_orient > 0) ? start_v : end_v;
        const int32_t dir_v1 = (h_orient > 0) ? end_v : start_v;

        const int32_t u = std::min(dir_v0, dir_v1);
        const int32_t v = std::max(dir_v0, dir_v1);
        const int8_t eff_sense = (dir_v0 == u) ? static_cast<int8_t>(1) : static_cast<int8_t>(-1);

        const double* pu = session.vertex_point(u);
        const double* pv = session.vertex_point(v);
        double t_vec[3];
        geometry::difference(pv, pu, t_vec);
        const double t_len = geometry::length(t_vec);
        double inward[3] = {0.0, 0.0, 0.0};
        if (t_len > 0.0) {
          const double dir_t[3] = {
              (t_vec[0] / t_len) * static_cast<double>(eff_sense),
              (t_vec[1] / t_len) * static_cast<double>(eff_sense),
              (t_vec[2] / t_len) * static_cast<double>(eff_sense),
          };
          // Face interior lies to the left of directed edge tangent when viewed from eff_n:
          // inward = eff_n x dir_t.
          geometry::cross(eff_n, dir_t, inward);
          const double b_len = geometry::length(inward);
          if (b_len > 0.0) {
            inward[0] /= b_len;
            inward[1] /= b_len;
            inward[2] /= b_len;
          }
        }

        const int32_t uid = static_cast<int32_t>(uses.size());
        uses.push_back({topology::undirected_edge(u, v), u, v, hf, uid, eff_sense,
                        {inward[0], inward[1], inward[2]}});
        ++hf_use_counts[static_cast<std::size_t>(hf)];
      }
    }
  }

  // Group edge uses by canonical edge key.
  std::sort(uses.begin(), uses.end(), [](const EdgeUse& a, const EdgeUse& b) {
    if (a.edge_key != b.edge_key) return a.edge_key < b.edge_key;
    if (a.hf_id != b.hf_id) return a.hf_id < b.hf_id;
    return a.use_id < b.use_id;
  });

  // Radial half-face pairing around every shared edge.
  std::vector<std::vector<int32_t>> adj(static_cast<std::size_t>(hf_count));
  std::vector<int32_t> hf_paired_counts(static_cast<std::size_t>(hf_count), 0);

  std::size_t idx = 0;
  while (idx < uses.size()) {
    std::size_t end = idx + 1;
    while (end < uses.size() && uses[end].edge_key == uses[idx].edge_key) ++end;
    const std::size_t m = end - idx;

    if (m == 2 && uses[idx].sense == -uses[idx + 1].sense) {
      const int32_t a_hf = uses[idx].hf_id;
      const int32_t b_hf = uses[idx + 1].hf_id;
      adj[static_cast<std::size_t>(a_hf)].push_back(b_hf);
      adj[static_cast<std::size_t>(b_hf)].push_back(a_hf);
      ++hf_paired_counts[static_cast<std::size_t>(a_hf)];
      ++hf_paired_counts[static_cast<std::size_t>(b_hf)];
    } else if (m >= 2) {
      const double* pu = session.vertex_point(uses[idx].u);
      const double* pv = session.vertex_point(uses[idx].v);
      const auto& b0 = uses[idx].inward_tangent;
      const double p0[3] = {pu[0] + b0[0], pu[1] + b0[1], pu[2] + b0[2]};

      // Exact radial order CCW around edge u -> v using orient3d_filtered.
      // For equal inward tangents (double-sided face), sense +1 precedes sense -1
      // because its material side is CW (-eps) while sense -1's material side is CCW (+eps).
      auto radial_half = [&](const EdgeUse& eu) -> int {
        const double pi[3] = {pu[0] + eu.inward_tangent[0], pu[1] + eu.inward_tangent[1],
                              pu[2] + eu.inward_tangent[2]};
        const int o = orient3d_filtered(pu, pv, p0, pi);
        if (o > 0) return 0;  // (0, pi)
        if (o < 0) return 1;  // (pi, 2pi)
        const double d = geometry::dot(b0.data(), eu.inward_tangent.data());
        return (d >= 0.0) ? 0 : 1;  // 0 deg -> 0, 180 deg -> 1
      };

      std::sort(uses.begin() + static_cast<std::ptrdiff_t>(idx),
                uses.begin() + static_cast<std::ptrdiff_t>(end),
                [&](const EdgeUse& a, const EdgeUse& b) {
                  const int ha = radial_half(a);
                  const int hb = radial_half(b);
                  if (ha != hb) return ha < hb;
                  const double pa[3] = {pu[0] + a.inward_tangent[0], pu[1] + a.inward_tangent[1],
                                        pu[2] + a.inward_tangent[2]};
                  const double pb[3] = {pu[0] + b.inward_tangent[0], pu[1] + b.inward_tangent[1],
                                        pu[2] + b.inward_tangent[2]};
                  const int o = orient3d_filtered(pu, pv, pa, pb);
                  if (o != 0) return o > 0;
                  // Equal tangent angle: sense +1 (CW side) precedes sense -1 (CCW side).
                  if (a.sense != b.sense) return a.sense > b.sense;
                  return a.hf_id < b.hf_id;
                });

      // Pair each sense = -1 half-face (material CCW) with immediately next sense = +1
      // half-face (material CW) in cyclic radial order.
      for (std::size_t k = 0; k < m; ++k) {
        const EdgeUse& cur = uses[idx + k];
        const EdgeUse& nxt = uses[idx + ((k + 1) % m)];
        if (cur.sense < 0 && nxt.sense > 0) {
          adj[static_cast<std::size_t>(cur.hf_id)].push_back(nxt.hf_id);
          adj[static_cast<std::size_t>(nxt.hf_id)].push_back(cur.hf_id);
          ++hf_paired_counts[static_cast<std::size_t>(cur.hf_id)];
          ++hf_paired_counts[static_cast<std::size_t>(nxt.hf_id)];
        }
      }
    }
    idx = end;
  }

  // Extract connected shells via BFS over paired half-faces.
  struct RawShell {
    std::vector<int32_t> faces;
    std::vector<int8_t> orientations;
    bool is_closed = false;
    int8_t vol_sign = 0;
    double volume = 0.0;
    double bbox_min[3] = {0.0, 0.0, 0.0};
    double bbox_max[3] = {0.0, 0.0, 0.0};
    double sample_point[3] = {0.0, 0.0, 0.0};
    bool has_sample = false;
  };

  std::vector<uint8_t> visited(static_cast<std::size_t>(hf_count), 0);
  std::vector<RawShell> raw_shells;
  std::queue<int32_t> q;

  for (int32_t seed = 0; seed < hf_count; ++seed) {
    if (visited[static_cast<std::size_t>(seed)] != 0) continue;
    std::vector<int32_t> comp;
    visited[static_cast<std::size_t>(seed)] = 1;
    q.push(seed);
    while (!q.empty()) {
      const int32_t cur = q.front();
      q.pop();
      comp.push_back(cur);
      for (int32_t nb : adj[static_cast<std::size_t>(cur)]) {
        if (visited[static_cast<std::size_t>(nb)] == 0) {
          visited[static_cast<std::size_t>(nb)] = 1;
          q.push(nb);
        }
      }
    }

    // Sort half-faces in the shell canonically by (face_id, orientation).
    std::sort(comp.begin(), comp.end(), [&](int32_t a, int32_t b) {
      const HalfFace& ha = half_faces[static_cast<std::size_t>(a)];
      const HalfFace& hb = half_faces[static_cast<std::size_t>(b)];
      if (ha.face_id != hb.face_id) return ha.face_id < hb.face_id;
      return ha.orientation < hb.orientation;
    });

    RawShell sh;
    sh.faces.reserve(comp.size());
    sh.orientations.reserve(comp.size());
    bool closed = !comp.empty();
    constexpr double kInf = std::numeric_limits<double>::infinity();
    sh.bbox_min[0] = sh.bbox_min[1] = sh.bbox_min[2] = kInf;
    sh.bbox_max[0] = sh.bbox_max[1] = sh.bbox_max[2] = -kInf;

    for (int32_t hf : comp) {
      const HalfFace& h = half_faces[static_cast<std::size_t>(hf)];
      sh.faces.push_back(h.face_id);
      sh.orientations.push_back(h.orientation);
      if (hf_use_counts[static_cast<std::size_t>(hf)] == 0 ||
          hf_paired_counts[static_cast<std::size_t>(hf)] !=
              hf_use_counts[static_cast<std::size_t>(hf)]) {
        closed = false;
      }
      const std::size_t fu = static_cast<std::size_t>(h.face_id);
      for (int a = 0; a < 3; ++a) {
        sh.bbox_min[a] = std::min(sh.bbox_min[a], session.face_bbox_min()[fu * 3 + static_cast<std::size_t>(a)]);
        sh.bbox_max[a] = std::max(sh.bbox_max[a], session.face_bbox_max()[fu * 3 + static_cast<std::size_t>(a)]);
      }
      if (!sh.has_sample) {
        sh.has_sample = session.face_interior_sample(h.face_id, sh.sample_point);
      }
    }
    sh.is_closed = closed;

    if (closed) {
      // Divergence theorem signed volume with origin shift to avoid cancellation.
      double ref[3] = {sh.bbox_min[0], sh.bbox_min[1], sh.bbox_min[2]};
      if (!std::isfinite(ref[0])) ref[0] = ref[1] = ref[2] = 0.0;
      double vol6 = 0.0;
      for (std::size_t i = 0; i < sh.faces.size(); ++i) {
        const int32_t f = sh.faces[i];
        const int8_t h_orient = sh.orientations[i];
        const int64_t t_begin = session.face_triangle_offsets()[static_cast<std::size_t>(f)];
        const int64_t t_end = session.face_triangle_offsets()[static_cast<std::size_t>(f) + 1];
        for (int64_t t = t_begin; t < t_end; ++t) {
          const auto& tri = session.face_triangles()[static_cast<std::size_t>(t)];
          const double* p0 = session.vertex_point(tri[0]);
          const double* p1 = session.vertex_point(h_orient > 0 ? tri[1] : tri[2]);
          const double* p2 = session.vertex_point(h_orient > 0 ? tri[2] : tri[1]);
          double a[3], b[3], c[3], cr[3];
          geometry::difference(p0, ref, a);
          geometry::difference(p1, ref, b);
          geometry::difference(p2, ref, c);
          geometry::cross(b, c, cr);
          vol6 += geometry::dot(a, cr);
        }
      }
      sh.volume = clean_zero(vol6 / 6.0);
      const double diag = geometry::length(
          std::array<double, 3>{sh.bbox_max[0] - sh.bbox_min[0], sh.bbox_max[1] - sh.bbox_min[1],
                                sh.bbox_max[2] - sh.bbox_min[2]});
      const double vol_eps = 1e-15 * diag * diag * diag;
      if (sh.volume > vol_eps) {
        sh.vol_sign = 1;
      } else if (sh.volume < -vol_eps) {
        sh.vol_sign = -1;
      } else {
        sh.vol_sign = 0;
      }
    }
    raw_shells.push_back(std::move(sh));
  }

  // Canonical sort of shells: closed first, positive before negative, then lexicographic face list.
  std::sort(raw_shells.begin(), raw_shells.end(), [](const RawShell& a, const RawShell& b) {
    if (a.is_closed != b.is_closed) return a.is_closed > b.is_closed;
    if (a.vol_sign != b.vol_sign) return a.vol_sign > b.vol_sign;
    if (a.faces != b.faces) return a.faces < b.faces;
    return a.orientations < b.orientations;
  });

  // Emit shells into output structure.
  const int32_t scount = static_cast<int32_t>(raw_shells.size());
  for (int32_t s = 0; s < scount; ++s) {
    const RawShell& sh = raw_shells[static_cast<std::size_t>(s)];
    out.shell_face_offset.push_back(static_cast<int64_t>(out.shell_faces.size()));
    out.shell_face_count.push_back(static_cast<int32_t>(sh.faces.size()));
    out.shell_faces.insert(out.shell_faces.end(), sh.faces.begin(), sh.faces.end());
    out.shell_face_orientations.insert(out.shell_face_orientations.end(), sh.orientations.begin(),
                                       sh.orientations.end());
    out.shell_is_closed.push_back(sh.is_closed ? 1u : 0u);
    out.shell_signed_volume_sign.push_back(sh.vol_sign);
    out.shell_signed_volume.push_back(sh.volume);
  }

  // Solid / cavity nesting via BVH-accelerated exact SoS +X ray parity!
  // Map every face to the positive shells that contain it.
  std::vector<int32_t> pos_shells;
  std::vector<int32_t> neg_shells;
  for (int32_t s = 0; s < scount; ++s) {
    const RawShell& sh = raw_shells[static_cast<std::size_t>(s)];
    if (!sh.is_closed) continue;
    if (sh.vol_sign > 0) {
      pos_shells.push_back(s);
    } else if (sh.vol_sign < 0) {
      neg_shells.push_back(s);
    }
  }

  // Build solid list: one solid per positive shell; attach cavities to innermost containing outer shell.
  std::vector<std::vector<int32_t>> solid_shell_lists(pos_shells.size());
  for (std::size_t i = 0; i < pos_shells.size(); ++i) {
    solid_shell_lists[i].push_back(pos_shells[i]);
  }

  if (!neg_shells.empty() && !pos_shells.empty()) {
    // Map face -> list of (pos_solid_idx, orientation) for fast ray-parity query.
    std::vector<std::vector<std::pair<int32_t, int8_t>>> face_pos_shells(
        static_cast<std::size_t>(fcount));
    for (std::size_t pi = 0; pi < pos_shells.size(); ++pi) {
      const RawShell& sh = raw_shells[static_cast<std::size_t>(pos_shells[pi])];
      for (std::size_t fi = 0; fi < sh.faces.size(); ++fi) {
        face_pos_shells[static_cast<std::size_t>(sh.faces[fi])].emplace_back(
            static_cast<int32_t>(pi), sh.orientations[fi]);
      }
    }

    std::vector<int32_t> hit_faces;
    for (int32_t cs : neg_shells) {
      const RawShell& cav = raw_shells[static_cast<std::size_t>(cs)];
      if (!cav.has_sample) continue;
      session.face_bvh().query_ray_plus_x(cav.sample_point, 0.0, hit_faces);
      std::vector<int32_t> windings(pos_shells.size(), 0);
      for (int32_t f : hit_faces) {
        const auto& owners = face_pos_shells[static_cast<std::size_t>(f)];
        if (owners.empty()) continue;
        const int64_t t_begin = session.face_triangle_offsets()[static_cast<std::size_t>(f)];
        const int64_t t_end = session.face_triangle_offsets()[static_cast<std::size_t>(f) + 1];
        int32_t fw = 0;
        for (int64_t t = t_begin; t < t_end; ++t) {
          const auto& tri = session.face_triangles()[static_cast<std::size_t>(t)];
          fw += ray_plus_x_triangle_winding(cav.sample_point, session.vertex_point(tri[0]),
                                            session.vertex_point(tri[1]),
                                            session.vertex_point(tri[2]));
        }
        if (fw == 0) continue;
        for (const auto& [pi, orient] : owners) {
          windings[static_cast<std::size_t>(pi)] += fw * static_cast<int32_t>(orient);
        }
      }

      // Select innermost enclosing positive shell (smallest positive volume).
      int32_t best_solid = -1;
      double best_vol = std::numeric_limits<double>::infinity();
      for (std::size_t pi = 0; pi < pos_shells.size(); ++pi) {
        if (windings[pi] <= 0) continue;
        const RawShell& outer = raw_shells[static_cast<std::size_t>(pos_shells[pi])];
        // Ensure cavity bbox is within outer bbox (small tolerance) and volume is strictly larger.
        if (outer.volume > -cav.volume && outer.volume < best_vol) {
          best_vol = outer.volume;
          best_solid = static_cast<int32_t>(pi);
        }
      }
      if (best_solid >= 0) {
        solid_shell_lists[static_cast<std::size_t>(best_solid)].push_back(cs);
      }
    }
  }

  for (auto& slist : solid_shell_lists) {
    if (slist.size() > 1) {
      std::sort(slist.begin() + 1, slist.end());
    }
    out.solid_shell_offset.push_back(static_cast<int64_t>(out.solid_shells.size()));
    out.solid_shell_count.push_back(static_cast<int32_t>(slist.size()));
    out.solid_shells.insert(out.solid_shells.end(), slist.begin(), slist.end());
  }

  return out;
}

// ------------------------------------------------------------------ Convenience Builders

namespace {

// Helper to add a planar face with one outer loop and optional hole loops from vertex IDs.
void add_planar_face_from_loops(BrepSession& s, KeyMap& edge_map, const double normal[3],
                                double offset, const std::vector<int32_t>& outer_vids,
                                const std::vector<std::vector<int32_t>>& hole_vids) {
  PlaneFrame frame{};
  make_plane_frame(normal, offset, frame);

  const double periods[2] = {0.0, 0.0};
  double uv_dom[4] = {
      std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
      std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
  };

  const int32_t face_id = s.face_count();
  const int64_t loop_offset = static_cast<int64_t>(s.loop_count());

  auto emit_loop = [&](const std::vector<int32_t>& vids, bool is_outer) {
    const int64_t coedge_offset = static_cast<int64_t>(s.coedge_count());
    const std::size_t n = vids.size();
    for (std::size_t i = 0; i < n; ++i) {
      const int32_t a = vids[i];
      const int32_t b = vids[(i + 1) % n];
      const int32_t u = std::min(a, b);
      const int32_t v = std::max(a, b);
      const uint64_t key = topology::undirected_edge(u, v);
      int64_t& slot = edge_map.slot(key);
      if (slot < 0) {
        slot = static_cast<int64_t>(s.add_edge(u, v));
      }
      const int32_t eid = static_cast<int32_t>(slot);
      const int8_t sense = (a == u) ? static_cast<int8_t>(1) : static_cast<int8_t>(-1);
      const auto uva = project_to_plane(frame, s.vertex_point(a));
      const auto uvb = project_to_plane(frame, s.vertex_point(b));
      uv_dom[0] = std::min({uv_dom[0], uva[0], uvb[0]});
      uv_dom[1] = std::max({uv_dom[1], uva[0], uvb[0]});
      uv_dom[2] = std::min({uv_dom[2], uva[1], uvb[1]});
      uv_dom[3] = std::max({uv_dom[3], uva[1], uvb[1]});
      const double uv_pts[4] = {uva[0], uva[1], uvb[0], uvb[1]};
      s.add_coedge(eid, sense, uv_pts, 2);
    }
    s.add_loop(face_id, coedge_offset, static_cast<int32_t>(n), is_outer);
  };

  emit_loop(outer_vids, true);
  for (const auto& h : hole_vids) emit_loop(h, false);

  s.add_face(-1, 1, periods, uv_dom, loop_offset,
             static_cast<int32_t>(1 + hole_vids.size()), true, frame.normal, frame.offset);
}

}  // namespace

BrepSession make_box_session(const double min_pt[3], const double max_pt[3]) {
  BrepSession s;
  const double x0 = min_pt[0], y0 = min_pt[1], z0 = min_pt[2];
  const double x1 = max_pt[0], y1 = max_pt[1], z1 = max_pt[2];
  const double pts[8][3] = {
      {x0, y0, z0}, {x1, y0, z0}, {x1, y1, z0}, {x0, y1, z0},
      {x0, y0, z1}, {x1, y0, z1}, {x1, y1, z1}, {x0, y1, z1},
  };
  for (int i = 0; i < 8; ++i) s.add_vertex(pts[i]);

  KeyMap edge_map(32);
  const std::vector<std::vector<int32_t>> no_holes;
  // 6 outward CCW faces:
  // -Z: (0, 3, 2, 1), normal (0, 0, -1), offset -z0
  // +Z: (4, 5, 6, 7), normal (0, 0, +1), offset +z1
  // -Y: (0, 1, 5, 4), normal (0, -1, 0), offset -y0
  // +Y: (3, 7, 6, 2), normal (0, +1, 0), offset +y1
  // -X: (0, 4, 7, 3), normal (-1, 0, 0), offset -x0
  // +X: (1, 2, 6, 5), normal (+1, 0, 0), offset +x1
  const double n_zm[3] = {0.0, 0.0, -1.0};
  const double n_zp[3] = {0.0, 0.0, 1.0};
  const double n_ym[3] = {0.0, -1.0, 0.0};
  const double n_yp[3] = {0.0, 1.0, 0.0};
  const double n_xm[3] = {-1.0, 0.0, 0.0};
  const double n_xp[3] = {1.0, 0.0, 0.0};

  add_planar_face_from_loops(s, edge_map, n_zm, -z0, {0, 3, 2, 1}, no_holes);
  add_planar_face_from_loops(s, edge_map, n_zp, z1, {4, 5, 6, 7}, no_holes);
  add_planar_face_from_loops(s, edge_map, n_ym, -y0, {0, 1, 5, 4}, no_holes);
  add_planar_face_from_loops(s, edge_map, n_yp, y1, {3, 7, 6, 2}, no_holes);
  add_planar_face_from_loops(s, edge_map, n_xm, -x0, {0, 4, 7, 3}, no_holes);
  add_planar_face_from_loops(s, edge_map, n_xp, x1, {1, 2, 6, 5}, no_holes);

  s.reconstruct_shells(nullptr, 1);
  return s;
}

BrepSession make_extruded_prism_session(
    const std::vector<std::array<double, 2>>& outer_ccw,
    const std::vector<std::vector<std::array<double, 2>>>& holes_cw, double z_min, double z_max) {
  BrepSession s;
  if (outer_ccw.size() < 3 || !(z_max > z_min)) return s;

  std::vector<std::vector<int32_t>> bot_loops;
  std::vector<std::vector<int32_t>> top_loops;

  auto add_ring = [&](const std::vector<std::array<double, 2>>& ring) {
    std::vector<int32_t> bot;
    std::vector<int32_t> top;
    bot.reserve(ring.size());
    top.reserve(ring.size());
    for (const auto& p : ring) {
      const double pb[3] = {p[0], p[1], z_min};
      const double pt[3] = {p[0], p[1], z_max};
      bot.push_back(s.add_vertex(pb));
      top.push_back(s.add_vertex(pt));
    }
    bot_loops.push_back(std::move(bot));
    top_loops.push_back(std::move(top));
  };

  add_ring(outer_ccw);
  for (const auto& h : holes_cw) {
    if (h.size() >= 3) add_ring(h);
  }

  KeyMap edge_map(static_cast<std::size_t>(s.vertex_count()) * 3);
  const std::vector<std::vector<int32_t>> no_holes;

  // Bottom face (normal -Z): reverse outer (CW in XY = CCW from -Z) and reverse holes.
  std::vector<int32_t> bot_outer = bot_loops[0];
  std::reverse(bot_outer.begin(), bot_outer.end());
  std::vector<std::vector<int32_t>> bot_holes;
  for (std::size_t h = 1; h < bot_loops.size(); ++h) {
    std::vector<int32_t> bh = bot_loops[h];
    std::reverse(bh.begin(), bh.end());
    bot_holes.push_back(std::move(bh));
  }
  const double n_zm[3] = {0.0, 0.0, -1.0};
  add_planar_face_from_loops(s, edge_map, n_zm, -z_min, bot_outer, bot_holes);

  // Top face (normal +Z): outer is already CCW in XY, holes are CW in XY.
  std::vector<std::vector<int32_t>> top_holes(top_loops.begin() + 1, top_loops.end());
  const double n_zp[3] = {0.0, 0.0, 1.0};
  add_planar_face_from_loops(s, edge_map, n_zp, z_max, top_loops[0], top_holes);

  // Side walls for outer ring and each hole ring.
  for (std::size_t r = 0; r < bot_loops.size(); ++r) {
    const auto& bot = bot_loops[r];
    const auto& top = top_loops[r];
    const std::size_t n = bot.size();
    for (std::size_t i = 0; i < n; ++i) {
      const std::size_t j = (i + 1) % n;
      const double* p0 = s.vertex_point(bot[i]);
      const double* p1 = s.vertex_point(bot[j]);
      // Side quad (bot[i], bot[j], top[j], top[i]) has outward normal (p1 - p0) x (0, 0, 1)
      // = (dy, -dx, 0), pointing outward for CCW outer ring and inward into hole for CW hole ring!
      const double dx = p1[0] - p0[0];
      const double dy = p1[1] - p0[1];
      const double n_side[3] = {dy, -dx, 0.0};
      const double len = geometry::length(n_side);
      if (!(len > 0.0)) continue;
      const double n_unit[3] = {n_side[0] / len, n_side[1] / len, 0.0};
      const double off = n_unit[0] * p0[0] + n_unit[1] * p0[1];
      add_planar_face_from_loops(s, edge_map, n_unit, off, {bot[i], bot[j], top[j], top[i]},
                                 no_holes);
    }
  }

  s.reconstruct_shells(nullptr, 1);
  return s;
}

}  // namespace phx::mc::brep
