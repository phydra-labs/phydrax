// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Native Urban GIS polygon corner pruning, deterministic CCW ear-clipping
// triangulation, and spatial-hash LoD2 shell welding.

#include "mesh_io_codecs.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "flat_hash.hpp"
#include "floating_point_mode.hpp"

namespace phx::mc::mesh_io {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

inline double dist2_2d(double ax, double ay, double bx, double by) noexcept {
  const double dx = ax - bx;
  const double dy = ay - by;
  return std::sqrt(dx * dx + dy * dy);
}

inline double dist3(const double* a, const double* b) noexcept {
  const double dx = a[0] - b[0];
  const double dy = a[1] - b[1];
  const double dz = a[2] - b[2];
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

// Match Python round(x) (round-half-to-even via std::nearbyint in round-to-nearest mode).
// Guard against float-to-int64 overflow UB and leave headroom for +/-1 neighbor lookups.
inline bool round_to_i64(double scaled, int64_t& out) noexcept {
  if (!std::isfinite(scaled) || std::fabs(scaled) >= 9.0e18) return false;
  out = static_cast<int64_t>(std::nearbyint(scaled));
  return true;
}

bool ear_clip_2d_vec(int64_t n, const double* coords, std::vector<int32_t>& out_tris) {
  out_tris.clear();
  if (n < 3) return false;
  double area = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    const int64_t j = (i + 1 == n) ? 0 : i + 1;
    area += coords[i * 2 + 0] * coords[j * 2 + 1] - coords[j * 2 + 0] * coords[i * 2 + 1];
  }
  if (std::abs(area) <= 1.0e-12) return false;

  std::vector<int32_t> order(static_cast<std::size_t>(n));
  if (area > 0.0) {
    for (int64_t i = 0; i < n; ++i)
      order[static_cast<std::size_t>(i)] = static_cast<int32_t>(i);
  } else {
    for (int64_t i = 0; i < n; ++i) {
      order[static_cast<std::size_t>(i)] = static_cast<int32_t>(n - 1 - i);
    }
  }

  out_tris.reserve(static_cast<std::size_t>(n - 2) * 3U);
  const int64_t guard = n * n + 4;
  int64_t steps = 0;
  while (order.size() > 3U && steps < guard) {
    ++steps;
    bool clipped = false;
    const std::size_t m = order.size();
    for (std::size_t pos = 0; pos < m; ++pos) {
      const int32_t ia = order[(pos + m - 1U) % m];
      const int32_t ib = order[pos];
      const int32_t ic = order[(pos + 1U) % m];
      const double ax = coords[static_cast<std::size_t>(ia) * 2U + 0U];
      const double ay = coords[static_cast<std::size_t>(ia) * 2U + 1U];
      const double bx = coords[static_cast<std::size_t>(ib) * 2U + 0U];
      const double by = coords[static_cast<std::size_t>(ib) * 2U + 1U];
      const double cx = coords[static_cast<std::size_t>(ic) * 2U + 0U];
      const double cy = coords[static_cast<std::size_t>(ic) * 2U + 1U];
      const double cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
      if (cross <= 1.0e-12) continue;

      bool inside_any = false;
      for (const int32_t other : order) {
        if (other == ia || other == ib || other == ic) continue;
        const double px = coords[static_cast<std::size_t>(other) * 2U + 0U];
        const double py = coords[static_cast<std::size_t>(other) * 2U + 1U];
        const double c1 = (bx - ax) * (py - ay) - (by - ay) * (px - ax);
        const double c2 = (cx - bx) * (py - by) - (cy - by) * (px - bx);
        const double c3 = (ax - cx) * (py - cy) - (ay - cy) * (px - cx);
        if (c1 >= -1.0e-12 && c2 >= -1.0e-12 && c3 >= -1.0e-12) {
          inside_any = true;
          break;
        }
      }
      if (!inside_any) {
        out_tris.push_back(ia);
        out_tris.push_back(ib);
        out_tris.push_back(ic);
        order.erase(order.begin() + static_cast<std::ptrdiff_t>(pos));
        clipped = true;
        break;
      }
    }
    if (!clipped) {
      for (std::size_t k = 1; k + 1U < order.size(); ++k) {
        out_tris.push_back(order[0]);
        out_tris.push_back(order[k]);
        out_tris.push_back(order[k + 1U]);
      }
      return true;
    }
  }
  out_tris.push_back(order[0]);
  out_tris.push_back(order[1]);
  out_tris.push_back(order[2]);
  return true;
}

}  // namespace

int32_t urban_prune_polygon_corners(int64_t point_count, const double* poly_xy,
                                    double duplicate_tol_m, double collinear_tol_deg,
                                    int64_t out_capacity, double* out_xy, int64_t* out_count) {
  if (out_count != nullptr) *out_count = 0;
  if (point_count < 0 || out_count == nullptr || (point_count > 0 && poly_xy == nullptr) ||
      out_capacity < 0 || !std::isfinite(duplicate_tol_m) || duplicate_tol_m < 0.0 ||
      !std::isfinite(collinear_tol_deg) || collinear_tol_deg < 0.0 || collinear_tol_deg >= 90.0) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  const GradualNearestScope fp_mode;
  if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;

  std::vector<std::array<double, 2>> work;
  work.reserve(static_cast<std::size_t>(point_count));
  for (int64_t i = 0; i < point_count; ++i) {
    const double x = poly_xy[i * 2 + 0];
    const double y = poly_xy[i * 2 + 1];
    if (!std::isfinite(x) || !std::isfinite(y)) return PHX_MC_NONFINITE_INPUT;
    if (work.empty() || dist2_2d(x, y, work.back()[0], work.back()[1]) > duplicate_tol_m) {
      work.push_back({x, y});
    }
  }
  while (work.size() > 1U && dist2_2d(work.front()[0], work.front()[1], work.back()[0],
                                      work.back()[1]) <= duplicate_tol_m) {
    work.pop_back();
  }
  if (work.size() < 3U) {
    return PHX_MC_DEGENERATE_INPUT;
  }

  const double cos_threshold = std::cos(collinear_tol_deg * (kPi / 180.0));
  bool changed = true;
  std::vector<std::array<double, 2>> next_ring;
  while (changed && work.size() > 3U) {
    changed = false;
    const std::size_t n = work.size();
    next_ring.clear();
    next_ring.reserve(n);
    for (std::size_t idx = 0; idx < n; ++idx) {
      const auto& prev_p = work[(idx + n - 1U) % n];
      const auto& curr_p = work[idx];
      const auto& next_p = work[(idx + 1U) % n];
      const double ux = curr_p[0] - prev_p[0];
      const double uy = curr_p[1] - prev_p[1];
      const double vx = next_p[0] - curr_p[0];
      const double vy = next_p[1] - curr_p[1];
      const double nu = std::sqrt(ux * ux + uy * uy);
      const double nv = std::sqrt(vx * vx + vy * vy);
      if (nu <= duplicate_tol_m || nv <= duplicate_tol_m) {
        changed = true;
        continue;
      }
      const double cos_turn = (ux * vx + uy * vy) / (nu * nv);
      if (cos_turn >= cos_threshold && (next_ring.size() + (n - idx - 1U)) >= 3U) {
        changed = true;
        continue;
      }
      next_ring.push_back(curr_p);
    }
    if (next_ring.size() >= 3U) {
      work.swap(next_ring);
    } else {
      break;
    }
  }

  const auto n_out = static_cast<int64_t>(work.size());
  *out_count = n_out;
  if (out_capacity == 0 && out_xy == nullptr) return PHX_MC_OK;
  if (out_capacity < n_out) return PHX_MC_CAPACITY_EXCEEDED;
  if (out_xy == nullptr) return PHX_MC_INVALID_ARGUMENT;
  for (int64_t i = 0; i < n_out; ++i) {
    out_xy[i * 2 + 0] = work[static_cast<std::size_t>(i)][0];
    out_xy[i * 2 + 1] = work[static_cast<std::size_t>(i)][1];
  }
  return PHX_MC_OK;
}

int32_t urban_ear_clip_2d(int64_t point_count, const double* poly_xy, int64_t tri_capacity,
                          int32_t* out_tris, int64_t* out_tri_count) {
  if (out_tri_count != nullptr) *out_tri_count = 0;
  if (point_count < 3 || poly_xy == nullptr || out_tri_count == nullptr || tri_capacity < 0) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  const GradualNearestScope fp_mode;
  if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;

  for (int64_t i = 0; i < point_count * 2; ++i) {
    if (!std::isfinite(poly_xy[i])) return PHX_MC_NONFINITE_INPUT;
  }
  std::vector<int32_t> tris;
  if (!ear_clip_2d_vec(point_count, poly_xy, tris)) {
    return PHX_MC_DEGENERATE_INPUT;
  }
  const int64_t n_tris = static_cast<int64_t>(tris.size() / 3U);
  *out_tri_count = n_tris;
  if (tri_capacity == 0 && out_tris == nullptr) return PHX_MC_OK;
  if (tri_capacity < n_tris) return PHX_MC_CAPACITY_EXCEEDED;
  if (n_tris > 0 && out_tris == nullptr) return PHX_MC_INVALID_ARGUMENT;
  if (!tris.empty()) {
    std::memcpy(out_tris, tris.data(), tris.size() * sizeof(int32_t));
  }
  return PHX_MC_OK;
}

int32_t urban_triangulate_lod2(int64_t ring_count, const int64_t* ring_offsets,
                               const double* ring_xyz, double weld_tol, UrbanLod2Result& out) {
  out = UrbanLod2Result{};
  if (ring_count < 0 || ring_offsets == nullptr || !std::isfinite(weld_tol) || weld_tol < 0.0) {
    out.error_kind = PHX_MC_IO_ERR_MALFORMED;
    out.error_message = "Invalid LoD2 triangulation arguments.";
    return PHX_MC_INVALID_INPUT;
  }
  if (ring_offsets[0] != 0) {
    out.error_kind = PHX_MC_IO_ERR_MALFORMED;
    out.error_message = "LoD2 ring_offsets must start at zero.";
    return PHX_MC_INVALID_INPUT;
  }
  for (int64_t r = 0; r < ring_count; ++r) {
    if (ring_offsets[r + 1] < ring_offsets[r]) {
      out.error_kind = PHX_MC_IO_ERR_MALFORMED;
      out.error_message = "LoD2 ring_offsets must be nondecreasing.";
      return PHX_MC_INVALID_INPUT;
    }
  }
  const int64_t total_pts = ring_offsets[ring_count];
  if (total_pts > 0 && ring_xyz == nullptr) {
    out.error_kind = PHX_MC_IO_ERR_MALFORMED;
    out.error_message = "Invalid LoD2 ring_xyz buffer.";
    return PHX_MC_INVALID_INPUT;
  }
  const GradualNearestScope fp_mode;
  if (!fp_mode.established()) {
    out.error_kind = PHX_MC_IO_ERR_MALFORMED;
    out.error_message = "Failed to establish binary64 mode.";
    return PHX_MC_INTERNAL_ERROR;
  }

  const double cell_size = std::max(weld_tol, 1.0e-6);
  const double match_tol = std::max(weld_tol, 1.0e-9);
  using CellKey = std::array<int64_t, 3>;
  // Spatial hash buckets stored via intrusive linked list for zero per-bucket vector heap churn.
  FlatHashMap<CellKey, int32_t> bucket_head;
  std::vector<int32_t> vertex_next;

  auto intern_vertex = [&](const double* pt, int32_t& out_idx) -> bool {
    int64_t gx = 0;
    int64_t gy = 0;
    int64_t gz = 0;
    if (!round_to_i64(pt[0] / cell_size, gx) || !round_to_i64(pt[1] / cell_size, gy) ||
        !round_to_i64(pt[2] / cell_size, gz)) {
      out.error_kind = PHX_MC_IO_ERR_LIMIT;
      out.error_message = "CityGML ring coordinate exceeds int64 spatial-hash grid range.";
      return false;
    }
    for (int64_t dx = -1; dx <= 1; ++dx) {
      for (int64_t dy = -1; dy <= 1; ++dy) {
        for (int64_t dz = -1; dz <= 1; ++dz) {
          const auto it = bucket_head.find(CellKey{gx + dx, gy + dy, gz + dz});
          if (it == bucket_head.end()) continue;
          for (int32_t idx = it->second; idx != -1;
               idx = vertex_next[static_cast<std::size_t>(idx)]) {
            if (dist3(out.vertices.data() + static_cast<std::size_t>(idx) * 3U, pt) <= match_tol) {
              out_idx = idx;
              return true;
            }
          }
        }
      }
    }
    const int32_t new_idx = static_cast<int32_t>(out.vertices.size() / 3U);
    out.vertices.push_back(pt[0]);
    out.vertices.push_back(pt[1]);
    out.vertices.push_back(pt[2]);
    vertex_next.push_back(-1);
    const CellKey key{gx, gy, gz};
    auto it = bucket_head.find(key);
    if (it == bucket_head.end()) {
      bucket_head.emplace(key, new_idx);
    } else {
      int32_t tail = it->second;
      while (vertex_next[static_cast<std::size_t>(tail)] != -1) {
        tail = vertex_next[static_cast<std::size_t>(tail)];
      }
      vertex_next[static_cast<std::size_t>(tail)] = new_idx;
    }
    out_idx = new_idx;
    return true;
  };

  std::vector<double> coords_2d;
  std::vector<int32_t> local_tris;
  std::vector<int32_t> ring_vids;

  for (int64_t r = 0; r < ring_count; ++r) {
    const int64_t beg = ring_offsets[r];
    const int64_t end = ring_offsets[r + 1];
    const int64_t n = end - beg;
    if (n < 3) {
      out.error_kind = PHX_MC_IO_ERR_DEGENERATE;
      out.error_message = "CityGML semantic polygon ring must have at least 3 vertices.";
      return PHX_MC_INVALID_INPUT;
    }
    const double* ring = ring_xyz + beg * 3;
    // Newell normal
    double nx = 0.0;
    double ny = 0.0;
    double nz = 0.0;
    for (int64_t i = 0; i < n; ++i) {
      const double* p = ring + i * 3;
      const double* q = ring + ((i + 1 == n) ? 0 : i + 1) * 3;
      if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) {
        out.error_kind = PHX_MC_IO_ERR_MALFORMED;
        out.error_message = "CityGML ring coordinates must be finite.";
        return PHX_MC_INVALID_INPUT;
      }
      nx += (p[1] - q[1]) * (p[2] + q[2]);
      ny += (p[2] - q[2]) * (p[0] + q[0]);
      nz += (p[0] - q[0]) * (p[1] + q[1]);
    }
    const double norm = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (norm <= 1.0e-12) {
      out.error_kind = PHX_MC_IO_ERR_DEGENERATE;
      out.error_message = "CityGML semantic polygon ring is degenerate.";
      return PHX_MC_INVALID_INPUT;
    }
    nx /= norm;
    ny /= norm;
    nz /= norm;

    const double refx = (std::abs(nx) < 0.9) ? 1.0 : 0.0;
    const double refy = (std::abs(nx) < 0.9) ? 0.0 : 1.0;
    const double refz = 0.0;
    double ux = ny * refz - nz * refy;
    double uy = nz * refx - nx * refz;
    double uz = nx * refy - ny * refx;
    const double unorm = std::sqrt(ux * ux + uy * uy + uz * uz);
    ux /= unorm;
    uy /= unorm;
    uz /= unorm;
    const double vx = ny * uz - nz * uy;
    const double vy = nz * ux - nx * uz;
    const double vz = nx * uy - ny * ux;

    coords_2d.resize(static_cast<std::size_t>(n) * 2U);
    for (int64_t k = 0; k < n; ++k) {
      const double dx = ring[k * 3 + 0] - ring[0];
      const double dy = ring[k * 3 + 1] - ring[1];
      const double dz = ring[k * 3 + 2] - ring[2];
      coords_2d[static_cast<std::size_t>(k) * 2U + 0U] = dx * ux + dy * uy + dz * uz;
      coords_2d[static_cast<std::size_t>(k) * 2U + 1U] = dx * vx + dy * vy + dz * vz;
    }
    if (!ear_clip_2d_vec(n, coords_2d.data(), local_tris)) {
      out.error_kind = PHX_MC_IO_ERR_DEGENERATE;
      out.error_message = "Polygon encloses zero area.";
      return PHX_MC_INVALID_INPUT;
    }
    ring_vids.resize(static_cast<std::size_t>(n));
    for (int64_t k = 0; k < n; ++k) {
      int32_t vid = 0;
      if (!intern_vertex(ring + k * 3, vid)) {
        return PHX_MC_RANGE_ERROR;
      }
      ring_vids[static_cast<std::size_t>(k)] = vid;
    }
    for (std::size_t t = 0; t < local_tris.size(); t += 3U) {
      const int32_t va = ring_vids[static_cast<std::size_t>(local_tris[t + 0U])];
      const int32_t vb = ring_vids[static_cast<std::size_t>(local_tris[t + 1U])];
      const int32_t vc = ring_vids[static_cast<std::size_t>(local_tris[t + 2U])];
      if (va != vb && vb != vc && vc != va) {
        out.triangles.push_back(va);
        out.triangles.push_back(vb);
        out.triangles.push_back(vc);
        out.tri_surface_ids.push_back(static_cast<int32_t>(r));
      }
    }
  }
  return PHX_MC_OK;
}

}  // namespace phx::mc::mesh_io
