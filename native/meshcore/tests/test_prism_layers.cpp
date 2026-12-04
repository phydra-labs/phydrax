//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Prism layers against closed-form references: on a sphere every level lies at
// its height by true distance; on a box (ridges and corners) every column top
// lies at the total height from each face it leaves, exactly as the inward
// offset of the box; a slab thinner than two stacks is thinned until its top
// level is embedded; corner Jacobians are recomputed independently; invalid
// walls are refused.
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

#include "check.hpp"
#include "phx_mesh_wave2.h"
#include "phydrax_meshcore.h"

namespace {

struct Surface {
  std::vector<double> x;
  std::vector<int32_t> f;
};

// Icosphere of radius 1 with `levels` midpoint subdivisions, outward.
Surface icosphere(int levels) {
  const double t = (1.0 + std::sqrt(5.0)) / 2.0;
  Surface s;
  const double base[12][3] = {{-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0},
                              {0, -1, t}, {0, 1, t}, {0, -1, -t}, {0, 1, -t},
                              {t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1}};
  for (const auto& p : base) {
    const double l = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
    s.x.insert(s.x.end(), {p[0] / l, p[1] / l, p[2] / l});
  }
  s.f = {0, 11, 5,  0, 5,  1, 0, 1, 7, 0, 7,  10, 0, 10, 11, 1, 5, 9, 5, 11,
         4, 11, 10, 2, 10, 7, 6, 7, 1, 8, 3,  9,  4, 3,  4,  2, 3, 2, 6, 3,
         6, 8,  3,  8, 9,  4, 9, 5, 2, 4, 11, 6,  2, 10, 8,  6, 7, 9, 8, 1};
  for (int level = 0; level < levels; ++level) {
    std::map<std::pair<int32_t, int32_t>, int32_t> mid;
    auto middle = [&](int32_t a, int32_t b) {
      const auto key = std::make_pair(std::min(a, b), std::max(a, b));
      const auto it = mid.find(key);
      if (it != mid.end()) return it->second;
      double p[3];
      for (int k = 0; k < 3; ++k)
        p[k] = s.x[3 * a + k] + s.x[3 * b + k];
      const double l = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
      const int32_t id = static_cast<int32_t>(s.x.size() / 3);
      s.x.insert(s.x.end(), {p[0] / l, p[1] / l, p[2] / l});
      mid.emplace(key, id);
      return id;
    };
    std::vector<int32_t> next;
    for (size_t i = 0; i < s.f.size(); i += 3) {
      const int32_t a = s.f[i], b = s.f[i + 1], c = s.f[i + 2];
      const int32_t ab = middle(a, b), bc = middle(b, c), ca = middle(c, a);
      next.insert(next.end(), {a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca});
    }
    s.f = next;
  }
  return s;
}

// Box [0, lx] x [0, ly] x [0, lz] with `n` x `n` quads per face, outward.
Surface box(double lx, double ly, double lz, int n) {
  Surface s;
  std::map<std::array<int, 3>, int32_t> ids;
  const double size[3] = {lx, ly, lz};
  auto vertex = [&](std::array<int, 3> g) {
    const auto it = ids.find(g);
    if (it != ids.end()) return it->second;
    const int32_t id = static_cast<int32_t>(s.x.size() / 3);
    for (int a = 0; a < 3; ++a)
      s.x.push_back(size[a] * g[a] / n);
    ids.emplace(g, id);
    return id;
  };
  for (int axis = 0; axis < 3; ++axis) {
    const int u = (axis + 1) % 3, v = (axis + 2) % 3;
    for (int side = 0; side <= n; side += n) {
      for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
          std::array<int32_t, 4> q;
          const int di[4] = {0, 1, 1, 0}, dj[4] = {0, 0, 1, 1};
          for (int c = 0; c < 4; ++c) {
            std::array<int, 3> g{};
            g[axis] = side;
            g[u] = i + di[c];
            g[v] = j + dj[c];
            q[c] = vertex(g);
          }
          // (u, v, axis) is right-handed: counterclockwise in (u, v) points +axis.
          if (side == n) {
            s.f.insert(s.f.end(), {q[0], q[1], q[2], q[0], q[2], q[3]});
          } else {
            s.f.insert(s.f.end(), {q[0], q[2], q[1], q[0], q[3], q[2]});
          }
        }
      }
    }
  }
  return s;
}

void flip(Surface& s) {
  for (size_t i = 0; i < s.f.size(); i += 3)
    std::swap(s.f[i + 1], s.f[i + 2]);
}

struct Layers {
  int32_t status = -1;
  std::vector<double> points, displacement, scale, stats;
  std::vector<int32_t> prisms;
  std::vector<uint8_t> kind;
};

// Source frames per triangle corner (normals (m, 3, 3), shape operators
// (m, 3, 6)), or empty for none.
struct Frames {
  std::vector<double> normals, shapes;
};

Layers grow(const Surface& s, const std::vector<double>& heights, int prove,
            double minimum_scale = 0.05, const Frames& frames = {}) {
  Layers r;
  const int64_t n = static_cast<int64_t>(s.x.size() / 3), m = static_cast<int64_t>(s.f.size() / 3);
  const int32_t layers = static_cast<int32_t>(heights.size());
  r.points.assign(static_cast<size_t>(3 * n * (layers + 1)), 0.0);
  r.prisms.assign(static_cast<size_t>(6 * m * layers), -1);
  r.displacement.assign(static_cast<size_t>(3 * n), 0.0);
  r.scale.assign(static_cast<size_t>(n), 0.0);
  r.kind.assign(static_cast<size_t>(n), 9);
  r.stats.assign(21, 0.0);
  const phx_mc_prism_layers_request request{
      n,
      s.x.data(),
      m,
      s.f.data(),
      layers,
      heights.data(),
      30.0,
      minimum_scale,
      prove,
      frames.normals.empty() ? nullptr : frames.normals.data(),
      frames.shapes.empty() ? nullptr : frames.shapes.data()};
  const phx_mc_prism_layers_result result{r.points.data(), r.prisms.data(), r.displacement.data(),
                                          r.scale.data(),  r.kind.data(),   r.stats.data()};
  r.status = phx_mc_prism_layers(&request, &result);
  return r;
}

// Corner Jacobians recomputed from the output rows (long double).
long double lowest_corner(const Layers& r) {
  long double lowest = 1.0L;
  for (size_t p = 0; p < r.prisms.size(); p += 6) {
    const double* q[6];
    for (int c = 0; c < 6; ++c)
      q[c] = &r.points[3 * static_cast<size_t>(r.prisms[p + c])];
    for (int c = 0; c < 3; ++c) {
      const int a = c, b = (c + 1) % 3, d = (c + 2) % 3;
      for (int top = 0; top < 2; ++top) {
        const int o = 3 * top;
        long double e1[3], e2[3], up[3];
        for (int k = 0; k < 3; ++k) {
          e1[k] = static_cast<long double>(q[b + o][k]) - q[a + o][k];
          e2[k] = static_cast<long double>(q[d + o][k]) - q[a + o][k];
          up[k] = static_cast<long double>(q[a + 3][k]) - q[a][k];
        }
        const long double det = up[0] * (e1[1] * e2[2] - e1[2] * e2[1]) -
                                up[1] * (e1[0] * e2[2] - e1[2] * e2[0]) +
                                up[2] * (e1[0] * e2[1] - e1[1] * e2[0]);
        if (det < lowest) lowest = det;
      }
    }
  }
  return lowest;
}

const std::vector<double> kHeights = {0.01, 0.022, 0.0364, 0.05368, 0.074416};

void sphere_levels_at_true_distance() {
  Surface s = icosphere(3);
  flip(s);  // grow inward
  const Layers r = grow(s, kHeights, 1);
  PHX_CHECK(r.status == PHX_MC_OK);
  PHX_CHECK(r.stats[16] == 1.0);  // certified
  PHX_CHECK(r.stats[14] == 0.0);  // invalid prisms
  PHX_CHECK(r.stats[15] == 0.0);  // top contacts
  PHX_CHECK(r.stats[7] == 0.0 && r.stats[8] == 0.0);
  PHX_CHECK(r.stats[10] == 0.0);  // nothing thinned
  PHX_CHECK(lowest_corner(r) > 0.0L);
  const size_t n = s.x.size() / 3;
  double worst = 0.0;
  for (size_t k = 0; k <= kHeights.size(); ++k) {
    const double h = k == 0 ? 0.0 : kHeights[k - 1];
    for (size_t v = 0; v < n; ++v) {
      const double* p = &r.points[3 * (k * n + v)];
      worst =
          std::max(worst, std::fabs(1.0 - std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) - h));
    }
  }
  PHX_CHECK(worst < 1e-3 * kHeights.back());
  for (size_t i = 0; i < 3 * n; ++i)
    PHX_CHECK(r.points[i] == s.x[i]);  // level 0 bitwise
  // prove = false constructs the same levels without the certificate.
  const Layers u = grow(s, kHeights, 0);
  PHX_CHECK(u.status == PHX_MC_OK);
  PHX_CHECK(u.stats[16] == 0.0 && u.stats[15] == -1.0);
  PHX_CHECK(u.points == r.points);
}

// Exact frames of the unit sphere grown inward: normal -x, S the tangent
// projector (curvature 1 toward the normal).
Frames inward_sphere_frames(const Surface& s) {
  Frames frames;
  for (const int32_t v : s.f) {
    const double* x = &s.x[3 * static_cast<size_t>(v)];
    frames.normals.insert(frames.normals.end(), {-x[0], -x[1], -x[2]});
    frames.shapes.insert(frames.shapes.end(), {1.0 - x[0] * x[0], -x[0] * x[1], -x[0] * x[2],
                                               1.0 - x[1] * x[1], -x[1] * x[2], 1.0 - x[2] * x[2]});
  }
  return frames;
}

void sphere_frames_place_levels_on_the_source() {
  // A coarse icosphere: the fitted normals are off, the source ones exact.
  Surface s = icosphere(1);
  flip(s);
  const Frames frames = inward_sphere_frames(s);
  const Layers r = grow(s, kHeights, 1, 0.05, frames);
  PHX_CHECK(r.status == PHX_MC_OK);
  PHX_CHECK(r.stats[16] == 1.0 && r.stats[10] == 0.0);
  const size_t n = s.x.size() / 3;
  double worst = 0.0;
  for (size_t k = 1; k <= kHeights.size(); ++k) {
    for (size_t v = 0; v < n; ++v) {
      const double* p = &r.points[3 * (k * n + v)];
      const double radius = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
      worst = std::max(worst, std::fabs(1.0 - radius - kHeights[k - 1]));
    }
  }
  PHX_CHECK(worst < 1e-14);
  // Malformed frames are refused: one array alone, a non-unit normal, a
  // zero normal with a nonzero shape operator, a nonfinite entry.
  Frames half = frames;
  half.shapes.clear();
  PHX_CHECK(grow(s, kHeights, 1, 0.05, half).status == PHX_MC_INVALID_ARGUMENT);
  Frames scaled = frames;
  scaled.normals[0] *= 1.001;
  PHX_CHECK(grow(s, kHeights, 1, 0.05, scaled).status == PHX_MC_INVALID_ARGUMENT);
  Frames dangling = frames;
  dangling.normals[0] = dangling.normals[1] = dangling.normals[2] = 0.0;
  PHX_CHECK(grow(s, kHeights, 1, 0.05, dangling).status == PHX_MC_INVALID_ARGUMENT);
  Frames nonfinite = frames;
  nonfinite.shapes[4] = std::nan("");
  PHX_CHECK(grow(s, kHeights, 1, 0.05, nonfinite).status == PHX_MC_NONFINITE_INPUT);
}

void box_tops_at_offset() {
  Surface s = box(1.0, 0.8, 0.6, 4);
  flip(s);
  const Layers r = grow(s, kHeights, 1);
  PHX_CHECK(r.status == PHX_MC_OK);
  PHX_CHECK(r.stats[16] == 1.0);
  PHX_CHECK(r.stats[10] == 0.0);
  PHX_CHECK(r.stats[8] == 8.0);         // corners
  PHX_CHECK(r.stats[7] == 12.0 * 3.0);  // ridge vertices (3 interior per edge)
  PHX_CHECK(lowest_corner(r) > 0.0L);
  // The inward offset of a box is the inner box: every top is at distance D
  // from each face plane it leaves and at least D from the others.
  const size_t n = s.x.size() / 3, top = kHeights.size() * n;
  const double d = kHeights.back(), size[3] = {1.0, 0.8, 0.6};
  double worst = 0.0;
  for (size_t v = 0; v < n; ++v) {
    const double* p = &s.x[3 * v];
    const double* q = &r.points[3 * (top + v)];
    for (int a = 0; a < 3; ++a) {
      const bool on_low = p[a] == 0.0, on_high = p[a] == size[a];
      if (on_low) worst = std::max(worst, std::fabs(q[a] - d));
      if (on_high) worst = std::max(worst, std::fabs(size[a] - q[a] - d));
      if (!on_low && !on_high) PHX_CHECK(q[a] >= d - 1e-12 && size[a] - q[a] >= d - 1e-12);
    }
  }
  PHX_CHECK(worst < 1e-12);
}

void slab_is_thinned_until_embedded() {
  // Two stacks of 0.0744 do not fit in 0.1: the top level would cross itself.
  Surface s = box(1.0, 1.0, 0.1, 6);
  flip(s);
  const Layers r = grow(s, kHeights, 1);
  PHX_CHECK(r.status == PHX_MC_OK);
  PHX_CHECK(r.stats[16] == 1.0);
  PHX_CHECK(r.stats[10] > 0.0);   // thinned columns
  PHX_CHECK(r.stats[12] < 0.68);  // 2 D s < 0.1 needs s < 0.672
  PHX_CHECK(lowest_corner(r) > 0.0L);
  // With no room to thin, the failure is reported.
  const Layers stuck = grow(s, kHeights, 1, 1.0);
  PHX_CHECK(stuck.status == PHX_MC_UNRESOLVED);
  PHX_CHECK(stuck.stats[16] == 0.0 && (stuck.stats[14] > 0.0 || stuck.stats[15] > 0.0));
}

void invalid_walls_are_refused() {
  Surface s = icosphere(1);
  Surface open = s;
  open.f.resize(open.f.size() - 3);
  PHX_CHECK(grow(open, kHeights, 1).status == PHX_MC_INVALID_INPUT);
  Surface twisted = s;
  std::swap(twisted.f[1], twisted.f[2]);
  PHX_CHECK(grow(twisted, kHeights, 1).status == PHX_MC_INVALID_INPUT);
  PHX_CHECK(grow(s, {0.02, 0.01}, 1).status == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(grow(s, kHeights, 1, 0.0).status == PHX_MC_INVALID_ARGUMENT);
}

void extreme_curvature_shape_operator_terminates_finitely() {
  // Huge negative curvature on ridge vertices previously produced +inf - +inf = NaN
  // in corrected_height and caused an infinite relaxation loop.
  Surface s = box(1.0, 1.0, 1.0, 2);
  flip(s);
  Frames frames;
  const size_t m = s.f.size() / 3;
  frames.normals.reserve(9 * m);
  frames.shapes.reserve(18 * m);
  for (size_t t = 0; t < m; ++t) {
    const double* p0 = &s.x[3 * static_cast<size_t>(s.f[3 * t])];
    const double* p1 = &s.x[3 * static_cast<size_t>(s.f[3 * t + 1])];
    const double* p2 = &s.x[3 * static_cast<size_t>(s.f[3 * t + 2])];
    const double e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
    const double e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
    double n[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2],
                   e1[0] * e2[1] - e1[1] * e2[0]};
    const double len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    for (int a = 0; a < 3; ++a)
      n[a] /= len;
    for (int c = 0; c < 3; ++c) {
      frames.normals.insert(frames.normals.end(), {n[0], n[1], n[2]});
      // Tangent-projected shape operator with huge negative curvature -1e160.
      const double k = -1.0e160;
      frames.shapes.insert(frames.shapes.end(),
                           {k * (1.0 - n[0] * n[0]), -k * n[0] * n[1], -k * n[0] * n[2],
                            k * (1.0 - n[1] * n[1]), -k * n[1] * n[2], k * (1.0 - n[2] * n[2])});
    }
  }
  const Layers r = grow(s, {0.02, 0.05}, 1, 0.05, frames);
  PHX_CHECK(r.status == PHX_MC_OK);
  for (const double v : r.points)
    PHX_CHECK(std::isfinite(v));
  for (const double v : r.displacement)
    PHX_CHECK(std::isfinite(v));
}

void graded_wall_large_triangle_crossing_grid_bounded() {
  // Strongly graded closed box: 50x1x1 thin-strip subdivision along one face vs
  // large faces across the box exercises the large-triangle crossing fallback.
  Surface s = box(10.0, 0.02, 0.02, 2);
  flip(s);
  const Layers r = grow(s, {0.001, 0.002}, 1);
  PHX_CHECK(r.status == PHX_MC_OK);
  PHX_CHECK(r.stats[16] == 1.0);
  PHX_CHECK(lowest_corner(r) > 0.0L);
}

void extended_quad_wall_open_rim_and_obstacles() {
  // Open 2x2 quad patch on z = 0 growing in +z with obstacle ceiling at z = 0.05.
  const double pts[27] = {0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.5,
                          0.0, 1.0, 0.5, 0.0, 0.0, 1.0, 0.0, 0.5, 1.0, 0.0, 1.0, 1.0, 0.0};
  const int32_t faces[16] = {0, 1, 4, 3, 1, 2, 5, 4, 3, 4, 7, 6, 4, 5, 8, 7};
  const uint8_t arity[4] = {4, 4, 4, 4};
  const uint8_t fgrow[4] = {1, 1, 1, 1};
  const double heights[3] = {0.02, 0.04, 0.08};
  // Ceiling obstacle at z = 0.05
  const double obs_v[12] = {-1.0, -1.0, 0.05, 2.0, -1.0, 0.05, 2.0, 2.0, 0.05, -1.0, 2.0, 0.05};
  const int32_t obs_t[6] = {0, 1, 2, 0, 2, 3};

  phx_mc_prism_layers_ext_request req{};
  req.vertex_count = 9;
  req.vertices = pts;
  req.face_count = 4;
  req.faces = faces;
  req.face_arity = arity;
  req.face_grow = fgrow;
  req.layer_count = 3;
  req.heights = heights;
  req.feature_angle_degrees = 30.0;
  req.minimum_scale = 0.1;
  req.reduction_factor = 0.7;
  req.smoothing_iterations = 0;
  req.collision_policy = PHX_MC_PRISM_COLLISION_TERMINATE_LOCALLY;
  req.corner_policy = PHX_MC_PRISM_CORNER_SMOOTH;
  req.prove = 1;
  req.obstacle_vertex_count = 4;
  req.obstacle_vertices = obs_v;
  req.obstacle_tri_count = 2;
  req.obstacle_triangles = obs_t;

  phx_mc_prism_layers_ext_result res{};
  PHX_CHECK(phx_mc_prism_layers_extended(&req, &res) == PHX_MC_OK);
  PHX_CHECK(res.column_count == 9);

  std::vector<double> out_pts(static_cast<std::size_t>((req.layer_count + 1) * 9 * 3));
  std::vector<int32_t> cvert(9);
  std::vector<double> disp(27);
  std::vector<double> scale(9);
  std::vector<int32_t> active(9);
  std::vector<uint8_t> vkind(9);
  std::vector<double> stats(21);
  res.column_capacity = 9;
  res.points = out_pts.data();
  res.column_vertex = cvert.data();
  res.displacement = disp.data();
  res.scale = scale.data();
  res.active_layers = active.data();
  res.vertex_kind = vkind.data();
  res.stats = stats.data();
  PHX_CHECK(phx_mc_prism_layers_extended(&req, &res) == PHX_MC_OK);
  // Layer 3 (z=0.08) collides with z=0.05 ceiling -> locally terminated to at most 2 layers!
  for (int v = 0; v < 9; ++v) {
    PHX_CHECK(active[static_cast<std::size_t>(v)] == 2);
  }
  // Rim vertices should be classified as rim (3) while interior vertex 4 is smooth (0)
  PHX_CHECK(vkind[4] == 0);
  PHX_CHECK(vkind[0] == 3);
}

void certify_tri_collisions_detects_crossing_and_permits_sliding_rim() {
  // Tri 0: horizontal (0,0,0)-(1,0,0)-(0,1,0)
  // Tri 1: piercing (0.2,0.2,-0.5)-(0.2,0.2,0.5)-(0.8,0.2,0.0) -> intersects Tri 0!
  // Tri 2: touching side sheet on z=0 plane (0,0,0)-(1,0,0)-(0.5,0,1) -> sliding contact!
  const double pts[21] = {0.0,  0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.2, 0.2,
                          -0.5, 0.2, 0.2, 0.5, 0.8, 0.2, 0.0, 0.5, 0.0, 1.0};
  const int32_t tris[9] = {0, 1, 2, 3, 4, 5, 0, 1, 6};
  const uint8_t warped[3] = {0, 0, 0};
  const uint8_t side[3] = {0, 0, 1};
  uint8_t bad[1] = {0};
  int64_t hits = 0;
  PHX_CHECK(phx_mc_prism_certify_tri_collisions(7, pts, 1, 3, 1, tris, warped, side, 2, bad,
                                                &hits) == PHX_MC_OK);
  PHX_CHECK(bad[0] == 1 && hits == 1);

  // Without the piercing triangle (only tri 0 and sliding rim tri 2): clean!
  const int32_t clean_tris[6] = {0, 1, 2, 0, 1, 6};
  const uint8_t clean_side[2] = {0, 1};
  bad[0] = 1;
  hits = -1;
  PHX_CHECK(phx_mc_prism_certify_tri_collisions(7, pts, 1, 2, 1, clean_tris, warped, clean_side, 2,
                                                bad, &hits) == PHX_MC_OK);
  PHX_CHECK(bad[0] == 0 && hits == 0);

  // Welded identical faces (same 3 vertices in opposite winding, e.g. layer-0 base on wall): clean!
  const int32_t welded_tris[6] = {0, 1, 2, 0, 2, 1};
  const uint8_t welded_side[2] = {0, 0};
  bad[0] = 1;
  hits = -1;
  PHX_CHECK(phx_mc_prism_certify_tri_collisions(7, pts, 1, 2, 1, welded_tris, warped, welded_side,
                                                2, bad, &hits) == PHX_MC_OK);
  PHX_CHECK(bad[0] == 0 && hits == 0);
}

}  // namespace

int main() {
  sphere_levels_at_true_distance();
  sphere_frames_place_levels_on_the_source();
  box_tops_at_offset();
  slab_is_thinned_until_embedded();
  invalid_walls_are_refused();
  extreme_curvature_shape_operator_terminates_finitely();
  graded_wall_large_triangle_crossing_grid_bounded();
  extended_quad_wall_open_rim_and_obstacles();
  certify_tri_collisions_detects_crossing_and_permits_sliding_rim();
  return phx::mc::test::finish("test_prism_layers");
}
