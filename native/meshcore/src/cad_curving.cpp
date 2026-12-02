// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#include "cad_curving.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <numbers>
#include <span>
#include <thread>
#include <utility>
#include <vector>

#include "capi_guard.hpp"
#include "cad_cubic_shape.hpp"
#include "cad_faces.hpp"
#include "cad_quadratic_shape.hpp"
#include "floating_point_mode.hpp"
#include "geometry3.hpp"
#include "parallel.hpp"
#include "quadratic_validity_screen.hpp"
#include "spatial_sort.hpp"

namespace phx::mc {
namespace {

using Point = std::array<double, 3>;
using Edge = std::array<int32_t, 2>;
using Face = std::array<int32_t, 3>;
constexpr int kEdgeCorners[6][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
constexpr int kFaceCorners[4][3] = {{1, 2, 3}, {0, 2, 3}, {0, 1, 3}, {0, 1, 2}};

// Jacobian columns of the P2 tetrahedron in the derivative_weights layout of
// phx_mc_quadratic_tetrahedron_validity: column c (d/dx_c on the reference
// tetrahedron), monomial p (1, x, y, z), node (corners 0..3, edges 01 02 03
// 12 13 23). With l0 = 1 - x - y - z and lk = x_k, a corner shape
// l_i (2 l_i - 1) has derivative (4 l_i - 1) dl_i and an edge shape 4 l_i l_j
// has 4 (l_j dl_i + l_i dl_j).
struct DerivativeWeights {
  std::array<int32_t, 120> values{};
  DerivativeWeights() {
    const int linear[4][4] = {{1, -1, -1, -1}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
    for (int c = 0; c < 3; ++c) {
      const auto gradient = [c](int i) { return i == 0 ? -1 : (i == c + 1 ? 1 : 0); };
      for (int p = 0; p < 4; ++p) {
        for (int i = 0; i < 4; ++i)
          values[(c * 4 + p) * 10 + i] = gradient(i) * (4 * linear[i][p] - (p == 0 ? 1 : 0));
        for (int e = 0; e < 6; ++e) {
          const int i = kEdgeCorners[e][0], j = kEdgeCorners[e][1];
          values[(c * 4 + p) * 10 + 4 + e] =
              4 * (gradient(i) * linear[j][p] + gradient(j) * linear[i][p]);
        }
      }
    }
  }
};

Point point_at(const double* points, int32_t v) noexcept {
  const int64_t i = 3 * static_cast<int64_t>(v);
  return {points[i], points[i + 1], points[i + 2]};
}

Point chord_midpoint(const double* points, int32_t a, int32_t b) noexcept {
  const Point p = point_at(points, a), q = point_at(points, b);
  return {0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1]), 0.5 * (p[2] + q[2])};
}

struct PoleAxis {
  int32_t face, corner, axis;
};

template <std::size_t N>
std::array<double, N> third_point(const std::array<double, N>& a,
                                  const std::array<double, N>& b) noexcept {
  std::array<double, N> p;
  for (std::size_t i = 0; i < N; ++i)
    p[i] = std::lerp(a[i], b[i], 1.0 / 3.0);
  return p;
}

template <std::size_t N>
std::array<double, N> centroid(const std::array<double, N>& a, const std::array<double, N>& b,
                               const std::array<double, N>& c) noexcept {
  std::array<double, N> p;
  // A constant chart coordinate stays exact, even on a domain boundary.
  for (std::size_t i = 0; i < N; ++i)
    p[i] = std::lerp(std::midpoint(a[i], b[i]), c[i], 1.0 / 3.0);
  return p;
}

template <std::size_t N>
bool finite(const std::array<double, N>& p) noexcept {
  return std::all_of(p.begin(), p.end(), [](double x) { return std::isfinite(x); });
}

using ChartPoint = std::array<double, 2>;

template <std::size_t N>
ChartPoint sphere_site(const std::array<ChartPoint, N>& corners,
                       const std::array<double, N>& weights, ChartPoint linear,
                       const double* domain) {
  constexpr double half_pi = std::numbers::pi / 2.0;
  constexpr double period = 2.0 * std::numbers::pi;
  Point direction{};
  for (std::size_t i = 0; i < N; ++i) {
    const auto [u, v] = corners[i];
    if (!(v >= -half_pi && v <= half_pi)) return linear;
    const double radial = v == -half_pi || v == half_pi ? 0.0 : std::cos(v);
    direction[0] += weights[i] * (radial * std::cos(u));
    direction[1] += weights[i] * (radial * std::sin(u));
    direction[2] += weights[i] * std::sin(v);
  }
  const double equator = std::hypot(direction[0], direction[1]);
  // An antipodal blend has no stable direction. Keep the chart interpolant
  // rather than assigning it an arbitrary longitude or latitude.
  if (!(std::hypot(equator, direction[2]) > 32.0 * std::numeric_limits<double>::epsilon()))
    return linear;
  const double u =
      equator == 0.0
          ? linear[0]
          : linear[0] + std::remainder(std::atan2(direction[1], direction[0]) - linear[0], period);
  const double v = std::atan2(direction[2], equator);
  if (domain && !(u >= domain[0] && u <= domain[1] && v >= domain[2] && v <= domain[3]))
    return linear;
  return {u, v};
}

enum class EdgeClaim { skip, lift, conflict };

class CurvingSource {
 public:
  CurvingSource(const cad::CadGeometry& geometry, const CadQuadraticInput& input)
      : geometry_(geometry),
        input_(input),
        spherical_(static_cast<std::size_t>(geometry.surface_count()), 0) {
    for (int32_t face = 0; face < geometry.surface_count(); ++face) {
      SphereChart chart;
      spherical_[static_cast<std::size_t>(face)] = sphere_chart(geometry, face, chart);
    }
  }

  template <std::size_t N>
  ChartPoint chart_site(int32_t face, const std::array<ChartPoint, N>& corners,
                        const std::array<double, N>& weights, ChartPoint linear) const {
    if (face < 0 || !spherical_[static_cast<std::size_t>(face)]) return linear;
    const double* domains = geometry_.model().surface_parameter_domains;
    // The parametric sphere is a linear image of its unit directions even
    // through an affine wrapper. Blending in physical coordinates would
    // not return a point on that chart when its frame is stretched.
    return sphere_site(corners, weights, linear,
                       domains == nullptr ? nullptr : domains + 4 * static_cast<int64_t>(face));
  }

  template <int Order>
  int32_t validate() const {
    const phx_mc_cad_model& model = geometry_.model();
    const int64_t points = input_.point_count;
    if (points > std::numeric_limits<int32_t>::max() || input_.surface_point_count > points)
      return PHX_MC_INVALID_INPUT;
    for (int64_t i = 0; i < 3 * points; ++i)
      if (!std::isfinite(input_.points[i])) return PHX_MC_NONFINITE_INPUT;
    for (int64_t i = 0; i < 4 * input_.tetrahedron_count; ++i)
      if (input_.tetrahedra[i] < 0 || input_.tetrahedra[i] >= points) return PHX_MC_INVALID_INPUT;
    for (int64_t t = 0; t < input_.tetrahedron_count; ++t) {
      const int32_t* cell = input_.tetrahedra + 4 * t;
      for (int e = 0; e < 6; ++e)
        if (cell[kEdgeCorners[e][0]] == cell[kEdgeCorners[e][1]]) return PHX_MC_INVALID_INPUT;
    }
    for (int64_t i = 0; i < input_.surface_point_count; ++i) {
      const int8_t dimension = input_.vertex_dimensions[i];
      if (dimension < 0 || dimension > 2) return PHX_MC_INVALID_INPUT;
      if constexpr (Order == 3) {
        const int64_t entity_counts[]{model.corner_count, model.curve_count, model.surface_count};
        const int32_t entity = input_.vertex_entities[i];
        if (entity < 0 || entity >= entity_counts[dimension]) return PHX_MC_INVALID_INPUT;
      }
    }
    for (int64_t t = 0; t < input_.triangle_count; ++t) {
      for (int k = 0; k < 3; ++k) {
        const int32_t v = input_.triangles[3 * t + k];
        if (v < 0 || v >= input_.surface_point_count) return PHX_MC_INVALID_INPUT;
      }
      const int32_t face = input_.triangle_patches[t];
      if (face < 0 || face >= model.surface_count) return PHX_MC_INVALID_INPUT;
      for (int k = 0; k < 6; ++k)
        if (!std::isfinite(input_.triangle_uv[6 * t + k])) return PHX_MC_NONFINITE_INPUT;
    }
    for (int64_t e = 0; e < input_.curve_edge_count; ++e) {
      for (int k = 0; k < 2; ++k) {
        const int32_t v = input_.curve_edges[2 * e + k];
        if (v < 0 || v >= input_.surface_point_count) return PHX_MC_INVALID_INPUT;
        if (!std::isfinite(input_.curve_edge_parameters[2 * e + k])) return PHX_MC_NONFINITE_INPUT;
      }
      const int32_t curve = input_.curve_edge_curves[e];
      if (curve < 0 || curve >= model.curve_count) return PHX_MC_INVALID_INPUT;
    }
    return PHX_MC_OK;
  }

  template <class Route>
  void enumerate_edges(std::vector<Edge>& edges, Route route) const {
    const int64_t cells = input_.tetrahedron_count;
    // Pack only the point ID bits in the key; equal edges keep their
    // original order by cell and local edge.
    const auto last_point = static_cast<uint64_t>(std::max(int64_t{1}, input_.point_count - 1));
    const auto bits = std::bit_width(last_point);
    const uint64_t mask = (uint64_t{1} << bits) - 1;
    std::vector<SpatialKey> slots, scratch;
    slots.reserve(static_cast<std::size_t>(6 * cells));
    for (int64_t t = 0; t < cells; ++t) {
      const int32_t* cell = input_.tetrahedra + 4 * t;
      for (int e = 0; e < 6; ++e) {
        const int32_t a = cell[kEdgeCorners[e][0]], b = cell[kEdgeCorners[e][1]];
        const auto key =
            (static_cast<uint64_t>(std::min(a, b)) << bits) | static_cast<uint64_t>(std::max(a, b));
        const auto slot = static_cast<uint64_t>(6 * t + e);
        slots.push_back({key, std::bit_cast<int32_t>(static_cast<uint32_t>(slot)),
                         static_cast<uint32_t>(slot >> 32)});
      }
    }
    radix_sort_keys(slots, scratch, true, false);
    for (const SpatialKey& entry : slots) {
      const Edge edge{static_cast<int32_t>(entry.key >> bits),
                      static_cast<int32_t>(entry.key & mask)};
      if (edges.empty() || edges.back() != edge) edges.push_back(edge);
      const uint64_t slot =
          (static_cast<uint64_t>(entry.round) << 32) | static_cast<uint32_t>(entry.index);
      route(slot, static_cast<int64_t>(edges.size()) - 1);
    }
  }

  static uint32_t curving_workers(std::size_t work_items, std::size_t min_items) noexcept {
    if (work_items < min_items) return 1u;
    const unsigned hw = std::thread::hardware_concurrency();
    return std::clamp<uint32_t>(hw == 0u ? 1u : hw, 1u, 8u);
  }

  template <int Order, class Claim>
  int32_t lift_edges(const std::vector<Edge>& edges, std::vector<Point>& nodes, Claim claim) const {
    constexpr int stride = Order - 1;
    struct CurveLiftJob {
      int64_t edge;
      int32_t carrier;
      bool reverse;
      double ta;
      double tb;
    };
    std::vector<CurveLiftJob> curve_jobs;
    curve_jobs.reserve(static_cast<std::size_t>(input_.curve_edge_count));
    for (int64_t row = 0; row < input_.curve_edge_count; ++row) {
      const int32_t a = input_.curve_edges[2 * row], b = input_.curve_edges[2 * row + 1];
      const int64_t edge = find_edge(edges, a, b);
      if (edge < 0) return PHX_MC_INVALID_INPUT;
      const int32_t curve = input_.curve_edge_curves[row];
      const EdgeClaim choice = claim(edge, PHX_MC_CAD_EDGE_CURVE, curve);
      if (choice == EdgeClaim::conflict) return PHX_MC_INVALID_INPUT;
      if (choice == EdgeClaim::skip) continue;
      const auto [ta, tb] = lifted_curve_parameters(row, curve);
      curve_jobs.push_back({edge, geometry_.curve_node(curve), a > b, ta, tb});
    }
    const uint32_t curve_workers = curving_workers(curve_jobs.size(), 64);
    if (curve_workers > 1u) {
      std::vector<int32_t> statuses(curve_jobs.size(), PHX_MC_OK);
      const std::size_t chunk_sz =
          std::max<std::size_t>(16, curve_jobs.size() / (curve_workers * 4u + 1u));
      const int32_t pst =
          parallel_for(curve_jobs.size(), ParallelRequest{chunk_sz, curve_workers},
                       [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
                         const GradualNearestScope mode;
                         if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
                         cad::EvaluationWorkspace workspace;
                         for (std::size_t idx = begin; idx < end; ++idx) {
                           const CurveLiftJob& job = curve_jobs[idx];
                           statuses[idx] = lift_edge<Order>(
                               job.carrier, std::array{job.ta}, std::array{job.tb}, job.reverse,
                               nodes.data() + stride * job.edge, workspace);
                         }
                         return PHX_MC_OK;
                       });
      if (pst != PHX_MC_OK) return pst;
      for (const int32_t st : statuses) {
        if (st != PHX_MC_OK) return st;
      }
    } else {
      cad::EvaluationWorkspace workspace;
      for (const CurveLiftJob& job : curve_jobs) {
        const int32_t status =
            lift_edge<Order>(job.carrier, std::array{job.ta}, std::array{job.tb}, job.reverse,
                             nodes.data() + stride * job.edge, workspace);
        if (status != PHX_MC_OK) return status;
      }
    }

    std::vector<PoleAxis> poles;
    const int32_t status = pole_axes<Order>(poles);
    if (status != PHX_MC_OK) return status;

    struct SurfLiftJob {
      int64_t edge;
      int32_t face;
      int32_t carrier;
      bool reverse;
      std::array<double, 2> p;
      std::array<double, 2> q;
    };
    std::vector<SurfLiftJob> surf_jobs;
    surf_jobs.reserve(static_cast<std::size_t>(input_.triangle_count) * 3 / 2);
    for (int64_t row = 0; row < input_.triangle_count; ++row) {
      const int32_t face = input_.triangle_patches[row];
      const int32_t carrier = geometry_.surface_node(face);
      const int32_t* triangle = input_.triangles + 3 * row;
      const double* uv = input_.triangle_uv + 6 * row;
      for (int i = 0; i < 3; ++i) {
        const int j = (i + 1) % 3;
        const int32_t a = triangle[i], b = triangle[j];
        const int64_t edge = find_edge(edges, a, b);
        if (edge < 0) return PHX_MC_INVALID_INPUT;
        const EdgeClaim choice = claim(edge, PHX_MC_CAD_EDGE_SURFACE, face);
        if (choice == EdgeClaim::conflict) return PHX_MC_INVALID_INPUT;
        if (choice == EdgeClaim::skip) continue;
        std::array<double, 2> p{uv[2 * i], uv[2 * i + 1]}, q{uv[2 * j], uv[2 * j + 1]};
        const int pa = pole_axis(poles, face, a), pb = pole_axis(poles, face, b);
        if (pa >= 0 && pb < 0) p[pa] = q[pa];
        if (pb >= 0 && pa < 0) q[pb] = p[pb];
        surf_jobs.push_back({edge, face, carrier, a > b, p, q});
      }
    }
    const uint32_t surf_workers = curving_workers(surf_jobs.size(), 64);
    if (surf_workers > 1u) {
      std::vector<int32_t> statuses(surf_jobs.size(), PHX_MC_OK);
      const std::size_t chunk_sz =
          std::max<std::size_t>(16, surf_jobs.size() / (surf_workers * 4u + 1u));
      const int32_t pst =
          parallel_for(surf_jobs.size(), ParallelRequest{chunk_sz, surf_workers},
                       [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
                         const GradualNearestScope mode;
                         if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
                         cad::EvaluationWorkspace workspace;
                         for (std::size_t idx = begin; idx < end; ++idx) {
                           const SurfLiftJob& job = surf_jobs[idx];
                           statuses[idx] = lift_edge<Order>(job.carrier, job.p, job.q, job.reverse,
                                                            nodes.data() + stride * job.edge,
                                                            workspace, job.face);
                         }
                         return PHX_MC_OK;
                       });
      if (pst != PHX_MC_OK) return pst;
      for (const int32_t st : statuses) {
        if (st != PHX_MC_OK) return st;
      }
    } else {
      cad::EvaluationWorkspace workspace;
      for (const SurfLiftJob& job : surf_jobs) {
        const int32_t placed =
            lift_edge<Order>(job.carrier, job.p, job.q, job.reverse,
                             nodes.data() + stride * job.edge, workspace, job.face);
        if (placed != PHX_MC_OK) return placed;
      }
    }
    return PHX_MC_OK;
  }

  // Free p-curve axis of each pole use, keyed by (face, corner).
  template <int Order>
  int32_t load_pole_axes(std::vector<PoleAxis>& poles) const {
    return pole_axes<Order>(poles);
  }

  // Computes the chart site for a cubic face interior node, aligning any pole
  // corner's degenerate free coordinate to the angular bisector of the non-pole
  // corners before averaging so non-spherical pole surfaces stay symmetric.
  ChartPoint face_chart_site(const std::vector<PoleAxis>& poles, int32_t patch,
                             const std::array<int32_t, 3>& sorted_verts,
                             std::array<ChartPoint, 3> corners) const {
    constexpr double third = 1.0 / 3.0;
    int pa[3] = {pole_axis(poles, patch, sorted_verts[0]), pole_axis(poles, patch, sorted_verts[1]),
                 pole_axis(poles, patch, sorted_verts[2])};
    int pole_count = 0;
    for (int m = 0; m < 3; ++m)
      if (pa[m] >= 0) ++pole_count;
    ChartPoint linear = centroid(corners[0], corners[1], corners[2]);
    if (pole_count == 1) {
      int p = -1, a = -1, b = -1;
      for (int m = 0; m < 3; ++m) {
        if (pa[m] >= 0)
          p = m;
        else if (a < 0)
          a = m;
        else
          b = m;
      }
      const int axis = pa[p];
      const double mid = std::midpoint(corners[a][axis], corners[b][axis]);
      corners[p][axis] = mid;
      linear = centroid(corners[0], corners[1], corners[2]);
      linear[axis] = mid;
    } else if (pole_count == 2) {
      int np = -1;
      for (int m = 0; m < 3; ++m)
        if (pa[m] < 0) np = m;
      if (np >= 0) {
        int shared_axis = -1;
        bool same_axis = true;
        for (int m = 0; m < 3; ++m) {
          if (pa[m] >= 0) {
            corners[m][pa[m]] = corners[np][pa[m]];
            if (shared_axis < 0)
              shared_axis = pa[m];
            else if (shared_axis != pa[m])
              same_axis = false;
          }
        }
        linear = centroid(corners[0], corners[1], corners[2]);
        if (same_axis && shared_axis >= 0) linear[shared_axis] = corners[np][shared_axis];
      }
    }
    return chart_site(patch, corners, {third, third, third}, linear);
  }

 private:
  static int64_t find_edge(const std::vector<Edge>& edges, int32_t a, int32_t b) {
    const Edge key{std::min(a, b), std::max(a, b)};
    const auto it = std::lower_bound(edges.begin(), edges.end(), key);
    return it != edges.end() && *it == key ? static_cast<int64_t>(it - edges.begin()) : -1;
  }

  std::array<double, 2> lifted_curve_parameters(int64_t row, int32_t curve) const {
    const phx_mc_cad_model& model = geometry_.model();
    double ta = input_.curve_edge_parameters[2 * row],
           tb = input_.curve_edge_parameters[2 * row + 1];
    const int64_t offset = 2 * static_cast<int64_t>(curve);
    const double first = model.curve_ranges[offset], last = model.curve_ranges[offset + 1];
    const double period = std::abs(last - first);
    if (model.curve_corners[offset] == model.curve_corners[offset + 1] &&
        std::abs(tb - ta) > 0.5 * period) {
      (ta < tb ? ta : tb) += period;
    }
    return {ta, tb};
  }

  template <int Order, std::size_t N>
  int32_t lift_edge(int32_t carrier, const std::array<double, N>& a, const std::array<double, N>& b,
                    bool reverse, Point* nodes, cad::EvaluationWorkspace& workspace,
                    int32_t face = -1) const {
    if constexpr (Order == 2) {
      std::array<double, N> middle;
      for (std::size_t i = 0; i < N; ++i)
        middle[i] = 0.5 * (a[i] + b[i]);
      if constexpr (N == 2) middle = chart_site(face, std::array{a, b}, {0.5, 0.5}, middle);
      Point xyz;
      if (!geometry_.jets(carrier, middle.data(), 0, xyz.data(), workspace))
        return PHX_MC_INVALID_INPUT;
      nodes[0] = xyz;
    } else {
      // Compute in physical endpoint order, retaining the owning chart.
      const auto& p = reverse ? b : a;
      const auto& q = reverse ? a : b;
      if (!finite(p) || !finite(q)) return PHX_MC_NONFINITE_INPUT;
      auto near_p = third_point(p, q);
      auto near_q = third_point(q, p);
      if constexpr (N == 2) {
        const auto ends = std::array{p, q};
        near_p = chart_site(face, ends, {2.0 / 3.0, 1.0 / 3.0}, near_p);
        near_q = chart_site(face, ends, {1.0 / 3.0, 2.0 / 3.0}, near_q);
      }
      if (!geometry_.jets(carrier, near_p.data(), 0, nodes[0].data(), workspace) ||
          !geometry_.jets(carrier, near_q.data(), 0, nodes[1].data(), workspace))
        return PHX_MC_INVALID_INPUT;
      if (!finite(nodes[0]) || !finite(nodes[1])) return PHX_MC_NONFINITE_INPUT;
    }
    return PHX_MC_OK;
  }

  // Free p-curve axis of each pole use, keyed by (face, corner).
  template <int Order>
  int32_t pole_axes(std::vector<PoleAxis>& poles) const {
    const phx_mc_cad_model& model = geometry_.model();
    cad::EvaluationWorkspace workspace;
    for (int64_t loop = 0; loop < model.loop_count; ++loop) {
      for (int64_t use = model.loop_use_offsets[loop]; use < model.loop_use_offsets[loop + 1];
           ++use) {
        if (model.use_kinds[use] != 1) continue;
        const double t = model.use_ranges[2 * use];
        double jet[4];
        if (!geometry_.jets(geometry_.pcurve_node(use), &t, 1, jet, workspace))
          return PHX_MC_INVALID_INPUT;
        if constexpr (Order == 3) {
          if (!std::all_of(jet, jet + 4, [](double x) { return std::isfinite(x); }))
            return PHX_MC_NONFINITE_INPUT;
        }
        poles.push_back({model.loop_surfaces[loop], model.use_entities[use],
                         std::abs(jet[2]) >= std::abs(jet[3]) ? 0 : 1});
      }
    }
    return PHX_MC_OK;
  }

  int pole_axis(const std::vector<PoleAxis>& poles, int32_t face, int32_t vertex) const {
    if (input_.vertex_dimensions[vertex] != 0) return -1;
    for (const PoleAxis& pole : poles)
      if (pole.face == face && pole.corner == input_.vertex_entities[vertex]) return pole.axis;
    return -1;
  }

  const cad::CadGeometry& geometry_;
  const CadQuadraticInput& input_;
  std::vector<uint8_t> spherical_;
};

class QuadraticCurving {
 public:
  QuadraticCurving(const CadQuadraticInput& input, CadQuadraticMesh& result)
      : input_(input), result_(result) {}

  int32_t run(const cad::CadGeometry& geometry) {
    const CurvingSource source(geometry, input_);
    const int32_t prepared = prepare(source);
    if (prepared != PHX_MC_OK) return prepared;
    if (input_.sampled_minimum_scaled_jacobian == 0.0 &&
        input_.sampled_minimum_determinant_ratio == 0.0)
      return repair(true);
    const int32_t sampled = polish_shape();
    if (sampled != PHX_MC_OK && sampled != PHX_MC_UNRESOLVED) return sampled;
    const int32_t validity = repair(false);
    return validity == PHX_MC_OK ? sampled : validity;
  }

  // This is a numerical lifting seed, not an issued quadratic map. The
  // caller audits the actual cubic geometry instead of proving this seed.
  int32_t seed(const CurvingSource& source) {
    const int32_t status = prepare(source);
    if (status != PHX_MC_OK) return status;
    return polish_shape();
  }

 private:
  int32_t prepare(const CurvingSource& source) {
    const int32_t status = source.validate<2>();
    if (status != PHX_MC_OK) return status;
    result_.cell_edges.resize(static_cast<std::size_t>(input_.tetrahedron_count));
    source.enumerate_edges(result_.edges, [&](uint64_t slot, int64_t edge) {
      result_.cell_edges[static_cast<std::size_t>(slot / 6)][slot % 6] = edge;
    });
    return place_nodes(source);
  }

  int32_t polish_shape() {
    std::vector<std::int64_t> touched;
    return polish_cad_quadratic_shape(
        input_, input_.length_scale, input_.sampled_minimum_scaled_jacobian,
        input_.sampled_minimum_determinant_ratio, result_, touched, result_.unmet_sampled_shape);
  }

  void prepare_incidence() {
    // Edge-to-cell incidence (CSR) in ascending cell order.
    const std::size_t edges = result_.edges.size();
    cell_offsets_.assign(edges + 1, 0);
    for (const auto& row : result_.cell_edges)
      for (int64_t e : row)
        ++cell_offsets_[static_cast<std::size_t>(e) + 1];
    for (std::size_t e = 0; e < edges; ++e)
      cell_offsets_[e + 1] += cell_offsets_[e];
    edge_cells_.resize(static_cast<std::size_t>(cell_offsets_[edges]));
    std::vector<int64_t> cursor(cell_offsets_.begin(), cell_offsets_.end() - 1);
    for (std::size_t t = 0; t < result_.cell_edges.size(); ++t)
      for (int64_t e : result_.cell_edges[static_cast<std::size_t>(t)])
        edge_cells_[static_cast<std::size_t>(cursor[static_cast<std::size_t>(e)]++)] =
            static_cast<int64_t>(t);
  }

  int32_t place_nodes(const CurvingSource& source) {
    const std::size_t edges = result_.edges.size();
    result_.nodes.resize(edges);
    result_.edge_kinds.assign(edges, PHX_MC_CAD_EDGE_INTERIOR);
    result_.edge_entities.assign(edges, -1);
    curved_.assign(edges, 0);
    for (std::size_t e = 0; e < edges; ++e)
      result_.nodes[e] = chord_midpoint(input_.points, result_.edges[e][0], result_.edges[e][1]);
    const int32_t status = source.lift_edges<2>(
        result_.edges, result_.nodes, [&](int64_t edge, int8_t kind, int32_t entity) {
          if (result_.edge_kinds[edge] != PHX_MC_CAD_EDGE_INTERIOR) return EdgeClaim::skip;
          result_.edge_kinds[edge] = kind;
          result_.edge_entities[edge] = entity;
          curved_[edge] = 1;
          return EdgeClaim::lift;
        });
    if (status != PHX_MC_OK) return status;
    for (std::size_t e = 0; e < edges; ++e) {
      if (result_.edge_kinds[e] == PHX_MC_CAD_EDGE_CURVE)
        ++result_.stats.curve_edges;
      else if (result_.edge_kinds[e] == PHX_MC_CAD_EDGE_SURFACE)
        ++result_.stats.surface_edges;
      else
        ++result_.stats.interior_edges;
    }
    return PHX_MC_OK;
  }

  void pack_cell(std::size_t id, double* row) const {
    const int32_t* cell = input_.tetrahedra + 4 * id;
    for (int i = 0; i < 4; ++i) {
      const double* point = input_.points + 3 * static_cast<int64_t>(cell[i]);
      for (int c = 0; c < 3; ++c)
        row[3 * i + c] = point[c];
    }
    const auto& edges = result_.cell_edges[id];
    for (int e = 0; e < 6; ++e)
      for (int c = 0; c < 3; ++c)
        row[12 + 3 * e + c] = result_.nodes[edges[e]][c];
  }

  int32_t decide_packed(std::size_t count, int32_t* decisions) const {
    static const DerivativeWeights weights;
    return phx_mc_quadratic_tetrahedron_validity(static_cast<int64_t>(count), buffer_.data(),
                                                 weights.values.data(), input_.relative_floor,
                                                 decisions, nullptr, nullptr);
  }

  int32_t decide_all() {
    const GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (!(input_.relative_floor >= 0.0 && input_.relative_floor < 1.0) ||
        !addressable(input_.tetrahedron_count, 30, sizeof(double)))
      return PHX_MC_INVALID_ARGUMENT;
    // CurvingSource already validated the affine points. Check each shared
    // midpoint once before presenting rows to the rigorous native screen.
    for (const Point& node : result_.nodes)
      if (!finite(node)) return PHX_MC_NONFINITE_INPUT;
    const auto count = static_cast<std::size_t>(input_.tetrahedron_count);
    result_.cell_decisions.assign(count, PHX_MC_QUADRATIC_VALIDITY_VALID);
    static const DerivativeWeights weights;
    static const QuadraticDerivativeStencil stencil(weights.values.data());
    std::vector<int64_t> unresolved;
    const uint32_t workers = CurvingSource::curving_workers(count, 256);
    if (workers > 1u) {
      std::vector<uint8_t> needs_full(count, 0u);
      const std::size_t chunk_sz = std::max<std::size_t>(64, count / (workers * 4u + 1u));
      const int32_t pst = parallel_for(
          count, ParallelRequest{chunk_sz, workers},
          [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
            const GradualNearestScope wmode;
            if (!wmode.established()) return PHX_MC_INTERNAL_ERROR;
            std::array<double, 30> packed;
            for (std::size_t row = begin; row < end; ++row) {
              pack_cell(row, packed.data());
              if (!quadratic_affine_neighborhood_screen(packed.data(), input_.relative_floor) &&
                  !quadratic_validity_screen(packed.data(), stencil, input_.relative_floor)) {
                needs_full[row] = 1u;
              }
            }
            return PHX_MC_OK;
          });
      if (pst != PHX_MC_OK) return pst;
      for (std::size_t row = 0; row < count; ++row) {
        if (needs_full[row] != 0u) unresolved.push_back(static_cast<int64_t>(row));
      }
    } else {
      std::array<double, 30> packed;
      for (std::size_t row = 0; row < count; ++row) {
        pack_cell(row, packed.data());
        if (!quadratic_affine_neighborhood_screen(packed.data(), input_.relative_floor) &&
            !quadratic_validity_screen(packed.data(), stencil, input_.relative_floor))
          unresolved.push_back(static_cast<int64_t>(row));
      }
    }
    return decide(unresolved);
  }

  // Decide `cells` (ascending) into result_.cell_decisions.
  int32_t decide(const std::vector<int64_t>& cells) {
    if (cells.empty()) return PHX_MC_OK;
    buffer_.resize(30 * cells.size());
    for (std::size_t k = 0; k < cells.size(); ++k)
      pack_cell(static_cast<std::size_t>(cells[k]), buffer_.data() + 30 * k);
    decisions_.resize(cells.size());
    const int32_t status = decide_packed(cells.size(), decisions_.data());
    if (status != PHX_MC_OK) return status;
    for (std::size_t k = 0; k < cells.size(); ++k)
      result_.cell_decisions[static_cast<std::size_t>(cells[k])] = decisions_[k];
    return PHX_MC_OK;
  }

  bool valid(int64_t cell) const {
    return result_.cell_decisions[static_cast<std::size_t>(cell)] ==
           PHX_MC_QUADRATIC_VALIDITY_VALID;
  }

  // Ascending unique cells incident to `edges`.
  std::vector<int64_t> incident_cells(const std::vector<int64_t>& edges) const {
    std::vector<int64_t> cells;
    for (int64_t e : edges)
      for (int64_t k = cell_offsets_[e]; k < cell_offsets_[e + 1]; ++k)
        cells.push_back(edge_cells_[static_cast<std::size_t>(k)]);
    std::sort(cells.begin(), cells.end());
    cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
    return cells;
  }

  // One Jacobi pass of harmonic extension of the boundary displacement over
  // the interior nodes of the failing cells and their edge neighbors: each
  // such node takes the mean displacement of the other edges of its cells.
  int32_t harmonic_pass(const std::vector<int64_t>& failing) {
    std::vector<int64_t> failing_edges;
    for (int64_t cell : failing)
      for (int64_t e : result_.cell_edges[static_cast<std::size_t>(cell)])
        failing_edges.push_back(e);
    std::vector<int64_t> moved;
    for (int64_t cell : incident_cells(failing_edges))
      for (int64_t e : result_.cell_edges[static_cast<std::size_t>(cell)])
        if (result_.edge_kinds[e] == PHX_MC_CAD_EDGE_INTERIOR) moved.push_back(e);
    std::sort(moved.begin(), moved.end());
    moved.erase(std::unique(moved.begin(), moved.end()), moved.end());
    const auto displacement = [&](int64_t e) {
      const Point middle = chord_midpoint(input_.points, result_.edges[e][0], result_.edges[e][1]);
      const Point& node = result_.nodes[e];
      return Point{node[0] - middle[0], node[1] - middle[1], node[2] - middle[2]};
    };
    std::vector<Point> updated(moved.size());
    for (std::size_t k = 0; k < moved.size(); ++k) {
      const int64_t e = moved[k];
      Point sum{0.0, 0.0, 0.0};
      int64_t count = 0;
      for (int64_t i = cell_offsets_[e]; i < cell_offsets_[e + 1]; ++i) {
        for (int64_t other : result_.cell_edges[static_cast<std::size_t>(edge_cells_[i])]) {
          if (other == e) continue;
          const Point d = displacement(other);
          for (int c = 0; c < 3; ++c)
            sum[c] += d[c];
          ++count;
        }
      }
      const Point middle = chord_midpoint(input_.points, result_.edges[e][0], result_.edges[e][1]);
      for (int c = 0; c < 3; ++c)
        updated[k][c] = middle[c] + sum[c] / static_cast<double>(count);
    }
    std::vector<int64_t> changed;
    for (std::size_t k = 0; k < moved.size(); ++k) {
      const int64_t e = moved[k];
      if (updated[k] == result_.nodes[e]) continue;
      result_.nodes[e] = updated[k];
      curved_[e] = 1;
      changed.push_back(e);
    }
    result_.stats.harmonic_nodes = static_cast<int64_t>(changed.size());
    return decide(incident_cells(changed));
  }

  int32_t repair(bool allow_wall_repair) {
    const int64_t cells = input_.tetrahedron_count;
    int32_t status = decide_all();
    if (status != PHX_MC_OK) return status;
    result_.initial_decisions = result_.cell_decisions;
    std::vector<int64_t> failing;
    for (int64_t t = 0; t < cells; ++t) {
      const int32_t decision = result_.cell_decisions[static_cast<std::size_t>(t)];
      if (decision == PHX_MC_QUADRATIC_VALIDITY_INVALID) ++result_.stats.initial_invalid;
      if (decision == PHX_MC_QUADRATIC_VALIDITY_UNRESOLVED) ++result_.stats.initial_unresolved;
      if (allow_wall_repair && decision != PHX_MC_QUADRATIC_VALIDITY_VALID) failing.push_back(t);
    }
    if (!allow_wall_repair) {
      // A sampled shape proposal keeps the authored wall fixed. Record the
      // exact verdict of the issued map without steering another proposal.
      result_.stats.final_invalid = result_.stats.initial_invalid;
      result_.stats.final_unresolved = result_.stats.initial_unresolved;
      return PHX_MC_OK;
    }
    if (!failing.empty()) {
      prepare_incidence();
      status = harmonic_pass(failing);
      if (status != PHX_MC_OK) return status;
      for (int64_t t : failing)
        result_.stats.harmonic_repaired_cells += valid(t) ? 1 : 0;
    }
    // Straighten every curved node of each failing cell with a curved node,
    // in cell order, until none remains.
    const auto has_curved = [&](int64_t cell) {
      for (int64_t e : result_.cell_edges[static_cast<std::size_t>(cell)])
        if (curved_[e]) return true;
      return false;
    };
    std::vector<int64_t> queue;
    for (int64_t t = 0; t < cells; ++t)
      if (!valid(t) && has_curved(t)) queue.push_back(t);
    while (!queue.empty()) {
      std::vector<int64_t> changed;
      for (int64_t cell : queue) {
        for (int64_t e : result_.cell_edges[static_cast<std::size_t>(cell)]) {
          if (!curved_[e]) continue;
          curved_[e] = 0;
          result_.nodes[e] =
              chord_midpoint(input_.points, result_.edges[e][0], result_.edges[e][1]);
          if (result_.edge_kinds[e] != PHX_MC_CAD_EDGE_INTERIOR)
            result_.straightened.push_back({e, cell});
          changed.push_back(e);
        }
      }
      status = decide(incident_cells(changed));
      if (status != PHX_MC_OK) return status;
      queue.clear();
      for (int64_t cell : incident_cells(changed))
        if (!valid(cell) && has_curved(cell)) queue.push_back(cell);
    }
    result_.stats.straightened_edges = static_cast<int64_t>(result_.straightened.size());
    for (int32_t decision : result_.cell_decisions) {
      if (decision == PHX_MC_QUADRATIC_VALIDITY_INVALID) ++result_.stats.final_invalid;
      if (decision == PHX_MC_QUADRATIC_VALIDITY_UNRESOLVED) ++result_.stats.final_unresolved;
    }
    return PHX_MC_OK;
  }

  const CadQuadraticInput& input_;
  CadQuadraticMesh& result_;
  std::vector<int64_t> cell_offsets_, edge_cells_;
  std::vector<uint8_t> curved_;
  std::vector<double> buffer_;
  std::vector<int32_t> decisions_;
};

bool cubic_banks_present(const CadQuadraticInput& input) {
  const auto present = [](const void* p, int64_t count) { return count == 0 || p != nullptr; };
  return addressable(input.point_count, 3, sizeof(double)) &&
         addressable(input.surface_point_count, 1, sizeof(int32_t)) &&
         addressable(input.tetrahedron_count, 16, sizeof(int64_t)) &&
         addressable(input.triangle_count, 6, sizeof(double)) &&
         addressable(input.curve_edge_count, 2, sizeof(double)) &&
         present(input.points, input.point_count) &&
         present(input.vertex_dimensions, input.surface_point_count) &&
         present(input.vertex_entities, input.surface_point_count) &&
         present(input.tetrahedra, input.tetrahedron_count) &&
         present(input.triangles, input.triangle_count) &&
         present(input.triangle_patches, input.triangle_count) &&
         present(input.triangle_uv, input.triangle_count) &&
         present(input.curve_edges, input.curve_edge_count) &&
         present(input.curve_edge_curves, input.curve_edge_count) &&
         present(input.curve_edge_parameters, input.curve_edge_count);
}

Face sorted_face(Face corners) {
  std::sort(corners.begin(), corners.end());
  return corners;
}

std::array<ChartPoint, 3> chart_corners(const int32_t* triangle, const double* uv) {
  std::array<int, 3> order{0, 1, 2};
  std::sort(order.begin(), order.end(), [&](int a, int b) { return triangle[a] < triangle[b]; });
  const auto corner = [&](int i) { return std::array{uv[2 * order[i]], uv[2 * order[i] + 1]}; };
  return {corner(0), corner(1), corner(2)};
}

Point quadratic_displacement(const CadQuadraticInput& input, const CadQuadraticMesh& seed,
                             std::size_t edge) {
  const auto [a, b] = seed.edges[edge];
  const Point middle = chord_midpoint(input.points, a, b);
  Point shift;
  geometry::difference(seed.nodes[edge].data(), middle.data(), shift.data());
  return shift;
}

template <class Displacement>
void lift_cubic_face(Point& xyz, const CadQuadraticMesh& seed, std::int64_t owner,
                     Displacement&& displacement) {
  const auto& edges = seed.cell_edges[owner / 4];
  const auto opposite = static_cast<int>(owner % 4);
  // At the face centroid each of the three edge bubbles is 4/9.
  for (int edge = 0; edge < 6; ++edge) {
    if (kEdgeCorners[edge][0] == opposite || kEdgeCorners[edge][1] == opposite) continue;
    const Point& shift = displacement(edges[edge]);
    for (int axis = 0; axis < 3; ++axis)
      xyz[axis] += (4.0 / 9.0) * shift[axis];
  }
}

std::array<Point, 2> cubic_edge_points(const CadQuadraticInput& input, const Edge& edge,
                                       const Point* displacement) {
  const Point a = point_at(input.points, edge[0]), b = point_at(input.points, edge[1]);
  std::array<Point, 2> result{third_point(a, b), third_point(b, a)};
  if (displacement != nullptr) {
    // An edge bubble has value 8/9 at both cubic trisection sites.
    for (int axis = 0; axis < 3; ++axis) {
      const double shift = (8.0 / 9.0) * (*displacement)[axis];
      result[0][axis] += shift;
      result[1][axis] += shift;
    }
  }
  return result;
}

int32_t place_cubic_faces(const cad::CadGeometry& geometry, const CurvingSource& source,
                          const CadQuadraticInput& input, std::size_t edge_nodes,
                          const CadQuadraticMesh* seed, std::span<const Point> displacement,
                          CadCubicMesh& result, std::vector<std::int64_t>* face_owners) {
  // Sort physical triples with CAD chart declarations (negative slots) before
  // cell incidences. A CAD interface may be owned by two cells; the exterior
  // must have a chart, and a face cannot declare two distinct owning rows.
  using FaceSlot = std::pair<Face, int64_t>;
  std::vector<FaceSlot> slots;
  const auto n = static_cast<std::size_t>(4 * input.tetrahedron_count + input.triangle_count);
  if (n > slots.max_size()) return PHX_MC_INDEX_RANGE_ERROR;
  slots.reserve(n);
  for (int64_t t = 0; t < input.tetrahedron_count; ++t) {
    const int32_t* cell = input.tetrahedra + 4 * t;
    for (int f = 0; f < 4; ++f) {
      const int* corners = kFaceCorners[f];
      const Face key = sorted_face({cell[corners[0]], cell[corners[1]], cell[corners[2]]});
      slots.emplace_back(key, 4 * t + f);
    }
  }
  for (int64_t t = 0; t < input.triangle_count; ++t) {
    const int32_t* triangle = input.triangles + 3 * t;
    slots.emplace_back(sorted_face({triangle[0], triangle[1], triangle[2]}), ~t);
  }
  std::sort(slots.begin(), slots.end());
  std::size_t face_count = 0;
  for (std::size_t i = 0; i < slots.size(); ++i)
    if (i == 0 || slots[i - 1].first != slots[i].first) ++face_count;
  if (edge_nodes > result.nodes.max_size() || face_count > result.nodes.max_size() - edge_nodes)
    return PHX_MC_INDEX_RANGE_ERROR;
  result.nodes.resize(edge_nodes + face_count);
  if (face_owners != nullptr) face_owners->reserve(face_count);

  std::vector<PoleAxis> poles;
  const int32_t pole_status = source.load_pole_axes<3>(poles);
  if (pole_status != PHX_MC_OK) return pole_status;
  cad::EvaluationWorkspace workspace;
  std::size_t node = edge_nodes;
  for (std::size_t first = 0; first < slots.size(); ++node) {
    const auto& [key, owner] = slots[first];
    const bool on_cad = owner < 0;
    const std::size_t begin = first + on_cad;
    std::size_t end = first + 1;
    while (end < slots.size() && slots[end].first == key)
      ++end;
    const std::size_t incidence = end - begin;
    if (incidence == 0 || incidence > 2 || (!on_cad && incidence == 1) || slots[begin].second < 0)
      return PHX_MC_INVALID_INPUT;
    if (face_owners != nullptr) face_owners->push_back(on_cad ? -1 : slots[begin].second);

    Point& xyz = result.nodes[node];
    if (on_cad) {
      const int64_t row = ~owner;
      const auto corners = chart_corners(input.triangles + 3 * row, input.triangle_uv + 6 * row);
      const auto patch = input.triangle_patches[row];
      const auto uv = source.face_chart_site(poles, patch, key, corners);
      if (!geometry.jets(geometry.surface_node(patch), uv.data(), 0, xyz.data(), workspace))
        return PHX_MC_INVALID_INPUT;
    } else {
      xyz = centroid(point_at(input.points, key[0]), point_at(input.points, key[1]),
                     point_at(input.points, key[2]));
      if (seed != nullptr) {
        lift_cubic_face(xyz, *seed, slots[begin].second,
                        [&](std::int64_t edge) -> const Point& { return displacement[edge]; });
      }
    }
    if (!finite(xyz)) return PHX_MC_NONFINITE_INPUT;
    for (std::size_t i = begin; i < end; ++i) {
      const auto slot = static_cast<std::size_t>(slots[i].second);
      result.cell_nodes[slot / 4][12 + slot % 4] = static_cast<int64_t>(node);
    }
    first = end;
  }
  return PHX_MC_OK;
}

int32_t place_cubic_edges(const CurvingSource& source, const CadQuadraticInput& input,
                          const std::vector<Edge>& edges, std::span<const Point> displacement,
                          std::vector<Point>& nodes) {
  constexpr int32_t interior = -1, unused_curve = -2, used_curve = -3;
  // Nonnegative values are the single owning patch of a non-curve edge.
  std::vector<int32_t> owners(edges.size(), interior);
  const int32_t status =
      source.lift_edges<3>(edges, nodes, [&](int64_t edge, int8_t kind, int32_t entity) {
        int32_t& owner = owners[edge];
        if (kind == PHX_MC_CAD_EDGE_CURVE) {
          if (owner != interior) return EdgeClaim::conflict;
          owner = unused_curve;
        } else if (owner == unused_curve || owner == used_curve) {
          owner = used_curve;
          return EdgeClaim::skip;
        } else if (owner != interior) {
          return owner == entity ? EdgeClaim::skip : EdgeClaim::conflict;
        } else {
          owner = entity;
        }
        return EdgeClaim::lift;
      });
  if (status != PHX_MC_OK) return status;
  for (std::size_t e = 0; e < edges.size(); ++e) {
    if (owners[e] == unused_curve) return PHX_MC_INVALID_INPUT;
    if (owners[e] != interior) continue;
    const auto placed =
        cubic_edge_points(input, edges[e], displacement.empty() ? nullptr : &displacement[e]);
    nodes[2 * e] = placed[0];
    nodes[2 * e + 1] = placed[1];
  }
  return PHX_MC_OK;
}

int32_t place_cubic_nodes(const cad::CadGeometry& geometry, const CurvingSource& source,
                          const CadQuadraticInput& input, const CadQuadraticMesh* seed,
                          CadCubicMesh& result, std::vector<std::int64_t>* face_owners = nullptr) {
  result.cell_nodes.resize(static_cast<std::size_t>(input.tetrahedron_count));
  const auto set_edge = [&](uint64_t slot, int64_t edge) {
    const auto t = static_cast<std::size_t>(slot / 6);
    const auto e = static_cast<std::size_t>(slot % 6);
    const int32_t* cell = input.tetrahedra + 4 * t;
    const bool reverse = cell[kEdgeCorners[e][0]] > cell[kEdgeCorners[e][1]];
    result.cell_nodes[t][2 * e] = 2 * edge + reverse;
    result.cell_nodes[t][2 * e + 1] = 2 * edge + !reverse;
  };
  std::vector<Edge> new_edges;
  std::vector<Point> displacement;
  const auto& edges = seed == nullptr ? new_edges : seed->edges;
  if (seed == nullptr) {
    source.enumerate_edges(new_edges, set_edge);
  } else {
    for (std::size_t t = 0; t < seed->cell_edges.size(); ++t) {
      for (std::size_t e = 0; e < 6; ++e)
        set_edge(6 * t + e, seed->cell_edges[t][e]);
    }
    displacement.reserve(edges.size());
    for (std::size_t e = 0; e < edges.size(); ++e)
      displacement.push_back(quadratic_displacement(input, *seed, e));
  }
  const int32_t faces = place_cubic_faces(geometry, source, input, 2 * edges.size(), seed,
                                          displacement, result, face_owners);
  if (faces != PHX_MC_OK) return faces;
  return place_cubic_edges(source, input, edges, displacement, result.nodes);
}

std::vector<std::int64_t> cubic_faces_changed(const CadQuadraticMesh& seed,
                                              const CadCubicMesh& result,
                                              std::span<const std::int64_t> face_owners,
                                              std::span<const std::int64_t> touched,
                                              std::span<const std::int64_t> changed) {
  const auto edge_nodes = static_cast<std::int64_t>(2 * seed.edges.size());
  std::vector<std::int64_t> faces;
  for (const std::int64_t cell : touched) {
    for (int f = 0; f < 4; ++f) {
      const std::int64_t node = result.cell_nodes[cell][12 + f];
      if (face_owners[node - edge_nodes] < 0) continue;
      const auto& edges = seed.cell_edges[cell];
      for (int e = 0; e < 6; ++e) {
        if (kEdgeCorners[e][0] == f || kEdgeCorners[e][1] == f) continue;
        if (std::binary_search(changed.begin(), changed.end(), edges[e])) {
          faces.push_back(node);
          break;
        }
      }
    }
  }
  std::sort(faces.begin(), faces.end());
  faces.erase(std::unique(faces.begin(), faces.end()), faces.end());
  return faces;
}

int32_t apply_cubic_feedback(const CadQuadraticInput& input, const CadQuadraticMesh& seed,
                             std::span<const std::int64_t> face_owners,
                             std::span<const std::int64_t> touched,
                             std::span<const std::int64_t> changed, CadCubicMesh& result) {
  const auto faces = cubic_faces_changed(seed, result, face_owners, touched, changed);
  std::vector<std::pair<std::int64_t, Point>> rollback;
  rollback.reserve(2 * changed.size() + faces.size());
  const auto replace = [&](std::int64_t id, const Point& value) {
    rollback.emplace_back(id, result.nodes[id]);
    result.nodes[id] = value;
  };
  for (const std::int64_t edge : changed) {
    const Point shift = quadratic_displacement(input, seed, edge);
    const auto xy = cubic_edge_points(input, seed.edges[edge], &shift);
    replace(2 * edge, xy[0]);
    replace(2 * edge + 1, xy[1]);
  }
  for (const std::int64_t node : faces) {
    const auto owner = face_owners[node - 2 * seed.edges.size()];
    const int32_t* cell = input.tetrahedra + 4 * (owner / 4);
    const int* local = kFaceCorners[owner % 4];
    const auto key = sorted_face({cell[local[0]], cell[local[1]], cell[local[2]]});
    Point xyz = centroid(point_at(input.points, key[0]), point_at(input.points, key[1]),
                         point_at(input.points, key[2]));
    lift_cubic_face(xyz, seed, owner,
                    [&](std::int64_t edge) { return quadratic_displacement(input, seed, edge); });
    replace(node, xyz);
  }
  // Both owners of a moved face contain one of its changed P2 edges, so
  // the P2 edge incident closure also covers all changed cubic maps.
  const auto after = sample_cad_cubic_shape(input, result, touched);
  if (after.failing_cells.empty()) {
    result.unmet_sampled_shape = {};
    return PHX_MC_OK;
  }
  for (const auto& [node, value] : rollback)
    result.nodes[node] = value;
  return PHX_MC_UNRESOLVED;
}

bool sampled_shape_met(const CadCubicShape& sample) {
  return sample.unmet[0] == 0 && sample.unmet[1] == 0;
}

}  // namespace

int32_t cad_quadratic_nodes(const cad::CadGeometry& geometry, const CadQuadraticInput& input,
                            CadQuadraticMesh& result) {
  result = CadQuadraticMesh{};
  return QuadraticCurving(input, result).run(geometry);
}

int32_t cad_cubic_nodes(const cad::CadGeometry& geometry, const CadQuadraticInput& input,
                        CadCubicMesh& result) {
  result = CadCubicMesh{};
  if (!cubic_banks_present(input)) return PHX_MC_INVALID_ARGUMENT;
  const CurvingSource source(geometry, input);
  const int32_t valid_input = source.validate<3>();
  if (valid_input != PHX_MC_OK) return valid_input;

  if (input.sampled_minimum_scaled_jacobian == 0.0 &&
      input.sampled_minimum_determinant_ratio == 0.0) {
    return place_cubic_nodes(geometry, source, input, nullptr, result);
  }
  CadQuadraticMesh seed;
  const int32_t seeded = QuadraticCurving(input, seed).seed(source);
  if (seeded != PHX_MC_OK && seeded != PHX_MC_UNRESOLVED) return seeded;
  std::vector<std::int64_t> face_owners;
  const int32_t placed = place_cubic_nodes(geometry, source, input, &seed, result, &face_owners);
  if (placed != PHX_MC_OK) return placed;
  const CadCubicShape sample = sample_cad_cubic_shape(input, result);
  result.unmet_sampled_shape = sample.unmet;
  if (sampled_shape_met(sample)) return PHX_MC_OK;

  // One bounded feedback pass accounts for the measured loss from replacing
  // the elevated trace by the CAD-owned cubic wall nodes.
  CadQuadraticInput tightened = input;
  if (sample.unmet[0] != 0) {
    tightened.sampled_minimum_scaled_jacobian = std::min(
        std::sqrt(2.0), input.sampled_minimum_scaled_jacobian +
                            2 * (input.sampled_minimum_scaled_jacobian - sample.minimum_scaled));
  }
  if (sample.unmet[1] != 0) {
    tightened.sampled_minimum_determinant_ratio =
        std::min(1.0, input.sampled_minimum_determinant_ratio +
                          2 * (input.sampled_minimum_determinant_ratio - sample.minimum_ratio));
  }
  std::vector<std::int64_t> touched, changed;
  const int32_t retried = polish_cad_quadratic_shape(
      input, input.length_scale, tightened.sampled_minimum_scaled_jacobian,
      tightened.sampled_minimum_determinant_ratio, seed, touched, seed.unmet_sampled_shape,
      &changed);
  if (retried != PHX_MC_OK && retried != PHX_MC_UNRESOLVED) return retried;
  if (changed.empty() || !std::includes(touched.begin(), touched.end(),
                                        sample.failing_cells.begin(), sample.failing_cells.end()))
    return PHX_MC_UNRESOLVED;
  return apply_cubic_feedback(input, seed, face_owners, touched, changed, result);
}

}  // namespace phx::mc

extern "C" int32_t phx_mc_cad_quadratic_nodes(const phx_mc_cad_quadratic_request* request) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (!request || !request->model || !request->edge_count || !request->record_count)
      return PHX_MC_INVALID_ARGUMENT;
    const phx_mc_cad_quadratic_request& r = *request;
    using phx::mc::addressable;
    if (!addressable(r.point_count, 3, sizeof(double)) ||
        !addressable(r.tetrahedron_count, 6, sizeof(int64_t)) ||
        !addressable(r.triangle_count, 6, sizeof(double)) ||
        !addressable(r.curve_edge_count, 2, sizeof(double)) || r.surface_point_count < 0 ||
        !addressable(r.edge_capacity, 3, sizeof(double)) ||
        !addressable(r.record_capacity, 2, sizeof(int64_t)) || !std::isfinite(r.relative_floor) ||
        r.relative_floor < 0.0 || r.relative_floor >= 1.0)
      return PHX_MC_INVALID_ARGUMENT;
    const auto present = [](const void* p, int64_t n) { return n == 0 || p != nullptr; };
    if (!present(r.points, r.point_count) || !present(r.vertex_dimensions, r.surface_point_count) ||
        !present(r.vertex_entities, r.surface_point_count) ||
        !present(r.tetrahedra, r.tetrahedron_count) || !present(r.triangles, r.triangle_count) ||
        !present(r.triangle_patches, r.triangle_count) ||
        !present(r.triangle_uv, r.triangle_count) || !present(r.curve_edges, r.curve_edge_count) ||
        !present(r.curve_edge_curves, r.curve_edge_count) ||
        !present(r.curve_edge_parameters, r.curve_edge_count) ||
        !present(r.cell_edges, r.tetrahedron_count) ||
        !present(r.cell_decisions, r.tetrahedron_count) || !present(r.edges, r.edge_capacity) ||
        !present(r.nodes, r.edge_capacity) || !present(r.edge_kinds, r.edge_capacity) ||
        !present(r.edge_entities, r.edge_capacity) || !present(r.records, r.record_capacity))
      return PHX_MC_INVALID_ARGUMENT;
    phx::mc::cad::CadGeometry geometry;
    const int32_t bound = geometry.bind(*r.model);
    if (bound != PHX_MC_OK) return bound;
    const phx::mc::CadQuadraticInput input{r.point_count,
                                           r.points,
                                           r.surface_point_count,
                                           r.vertex_dimensions,
                                           r.vertex_entities,
                                           r.tetrahedron_count,
                                           r.tetrahedra,
                                           r.triangle_count,
                                           r.triangles,
                                           r.triangle_patches,
                                           r.triangle_uv,
                                           r.curve_edge_count,
                                           r.curve_edges,
                                           r.curve_edge_curves,
                                           r.curve_edge_parameters,
                                           r.relative_floor};
    phx::mc::CadQuadraticMesh mesh;
    const int32_t status = phx::mc::cad_quadratic_nodes(geometry, input, mesh);
    if (status != PHX_MC_OK) return status;
    const auto edges = static_cast<int64_t>(mesh.edges.size());
    const auto records = static_cast<int64_t>(mesh.straightened.size());
    *r.edge_count = edges;
    *r.record_count = records;
    if (edges > r.edge_capacity || records > r.record_capacity) return PHX_MC_CAPACITY_EXCEEDED;
    for (int64_t e = 0; e < edges; ++e) {
      const auto k = static_cast<std::size_t>(e);
      r.edges[2 * e] = mesh.edges[k][0];
      r.edges[2 * e + 1] = mesh.edges[k][1];
      for (int c = 0; c < 3; ++c)
        r.nodes[3 * e + c] = mesh.nodes[k][c];
      r.edge_kinds[e] = mesh.edge_kinds[k];
      r.edge_entities[e] = mesh.edge_entities[k];
    }
    for (int64_t t = 0; t < r.tetrahedron_count; ++t) {
      const auto k = static_cast<std::size_t>(t);
      for (int e = 0; e < 6; ++e)
        r.cell_edges[6 * t + e] = mesh.cell_edges[k][e];
      r.cell_decisions[t] = mesh.cell_decisions[k];
    }
    for (int64_t i = 0; i < records; ++i) {
      r.records[2 * i] = mesh.straightened[static_cast<std::size_t>(i)][0];
      r.records[2 * i + 1] = mesh.straightened[static_cast<std::size_t>(i)][1];
    }
    if (r.stats) *r.stats = mesh.stats;
    return PHX_MC_OK;
  });
}
