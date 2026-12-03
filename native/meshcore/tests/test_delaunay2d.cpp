//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include "check.hpp"
#include "fp_hazards.hpp"
#include "phydrax_meshcore.h"
#include "predicates.hpp"
#include "spatial_sort.hpp"

namespace {

using namespace phx::mc;

double uniform(std::uint64_t& state) {
  state = splitmix64(state);
  return static_cast<double>(state >> 11) * 0x1p-53;
}

struct Result {
  int32_t status = -1;
  std::vector<double> points;
  std::vector<int32_t> cells;
  std::vector<int32_t> vertex_map;
};

Result collect(int32_t status, phx_mc_mesh* mesh) {
  Result result;
  result.status = status;
  if (mesh == nullptr) {
    return result;
  }
  PHX_CHECK(phx_mc_mesh_dimension(mesh) == 2);
  const int64_t point_count = phx_mc_mesh_point_count(mesh);
  const int64_t cell_count = phx_mc_mesh_cell_count(mesh);
  const int64_t input_count = phx_mc_mesh_input_point_count(mesh);
  result.points.resize(static_cast<std::size_t>(2 * point_count));
  result.cells.resize(static_cast<std::size_t>(3 * cell_count));
  result.vertex_map.resize(static_cast<std::size_t>(input_count));
  PHX_CHECK(phx_mc_mesh_copy_points(mesh, point_count, result.points.data()) == PHX_MC_OK);
  PHX_CHECK(phx_mc_mesh_copy_cells(mesh, cell_count, result.cells.data()) == PHX_MC_OK);
  PHX_CHECK(phx_mc_mesh_copy_vertex_map(mesh, input_count, result.vertex_map.data()) == PHX_MC_OK);
  std::vector<int32_t> segments(result.cells.size());
  PHX_CHECK(phx_mc_mesh_copy_cell_segments(mesh, cell_count, segments.data()) == PHX_MC_OK);
  PHX_CHECK(std::all_of(segments.begin(), segments.end(), [](int32_t s) { return s == -1; }));
  phx_mc_mesh_free(mesh);
  return result;
}

Result delaunay(const std::vector<double>& points) {
  phx_mc_mesh* mesh = nullptr;
  const int32_t status =
      phx_mc_delaunay_2d(static_cast<int64_t>(points.size() / 2), points.data(), &mesh);
  PHX_CHECK((status == PHX_MC_OK) == (mesh != nullptr));
  return collect(status, mesh);
}

Result regular(const std::vector<double>& points, const std::vector<double>& weights) {
  phx_mc_mesh* mesh = nullptr;
  const int32_t status = phx_mc_regular_2d(static_cast<int64_t>(points.size() / 2), points.data(),
                                           weights.data(), &mesh);
  PHX_CHECK((status == PHX_MC_OK) == (mesh != nullptr));
  return collect(status, mesh);
}

const double* at(const std::vector<double>& points, int32_t v) { return points.data() + 2 * v; }

struct HullPoint {
  double first;
  double second;
  bool operator<(const HullPoint& other) const noexcept {
    return first < other.first || (first == other.first && second < other.second);
  }
  bool operator==(const HullPoint& other) const noexcept = default;
};

// Twice the area of the convex hull (Andrew's monotone chain, exact turns).
double hull_twice_area(const std::vector<double>& points) {
  std::vector<HullPoint> p;
  p.reserve(points.size() / 2);
  for (std::size_t k = 0; k < points.size() / 2; ++k) {
    p.push_back({points[2 * k], points[2 * k + 1]});
  }
  std::sort(p.begin(), p.end());
  p.erase(std::unique(p.begin(), p.end()), p.end());
  std::vector<HullPoint> hull(2 * p.size());
  std::size_t count = 0;
  auto turn = [](const HullPoint& a, const HullPoint& b, const HullPoint& c) {
    const double pa[2] = {a.first, a.second}, pb[2] = {b.first, b.second},
                 pc[2] = {c.first, c.second};
    return orient2d(pa, pb, pc);
  };
  for (std::size_t i = 0; i < p.size(); ++i) {
    while (count >= 2 && turn(hull[count - 2], hull[count - 1], p[i]) <= 0)
      --count;
    hull[count++] = p[i];
  }
  for (std::size_t i = p.size() - 1, lower = count + 1; i-- > 0;) {
    while (count >= lower && turn(hull[count - 2], hull[count - 1], p[i]) <= 0)
      --count;
    hull[count++] = p[i];
  }
  double area = 0.0;
  for (std::size_t i = 0; i + 1 < count; ++i) {
    area += hull[i].first * hull[i + 1].second - hull[i + 1].first * hull[i].second;
  }
  return area;
}

// Orientation, canonical order, edge manifoldness, Euler relation, area.
void check_triangulation(const std::vector<double>& points, const Result& r) {
  const std::size_t count = r.cells.size() / 3;
  std::set<std::pair<int32_t, int32_t>> edges;
  std::set<int32_t> used;
  double twice_area = 0.0;
  for (std::size_t c = 0; c < count; ++c) {
    const int32_t* v = r.cells.data() + 3 * c;
    PHX_CHECK(orient2d(at(points, v[0]), at(points, v[1]), at(points, v[2])) > 0);
    PHX_CHECK(v[0] < v[1] && v[0] < v[2]);
    if (c > 0) {
      PHX_CHECK(std::lexicographical_compare(v - 3, v, v, v + 3));
    }
    for (int k = 0; k < 3; ++k) {
      PHX_CHECK(edges.insert({v[k], v[(k + 1) % 3]}).second);
      used.insert(v[k]);
    }
    const double* a = at(points, v[0]);
    const double* b = at(points, v[1]);
    const double* d = at(points, v[2]);
    twice_area += (b[0] - a[0]) * (d[1] - a[1]) - (b[1] - a[1]) * (d[0] - a[0]);
  }
  std::size_t boundary = 0;
  for (const auto& [a, b] : edges) {
    boundary += edges.count({b, a}) == 0 ? 1 : 0;
  }
  // T = 2 V - 2 - B for a triangulated convex region with B boundary edges.
  PHX_CHECK(count == 2 * used.size() - 2 - boundary);
  const double hull = hull_twice_area(points);
  PHX_CHECK_NEAR(twice_area, hull, 1e-12 * std::fabs(hull));
  for (std::size_t i = 0; i < r.vertex_map.size(); ++i) {
    const int32_t target = r.vertex_map[i];
    if (target >= 0) {
      PHX_CHECK(used.count(target) == 1);
      PHX_CHECK(at(points, target)[0] == points[2 * i] &&
                at(points, target)[1] == points[2 * i + 1]);
    }
  }
}

// Every vertex lies outside or on every circumcircle (exact).
void check_empty_circles(const std::vector<double>& points, const Result& r) {
  std::set<int32_t> used;
  for (int32_t v : r.cells)
    used.insert(v);
  for (std::size_t c = 0; c < r.cells.size() / 3; ++c) {
    const int32_t* v = r.cells.data() + 3 * c;
    for (int32_t p : used) {
      PHX_CHECK(incircle(at(points, v[0]), at(points, v[1]), at(points, v[2]), at(points, p)) <= 0);
    }
  }
}

std::vector<double> random_points(std::size_t count, std::uint64_t seed) {
  std::vector<double> points(2 * count);
  for (double& x : points)
    x = uniform(seed);
  return points;
}

void test_random_empty_circle() {
  const std::vector<double> points = random_points(500, 7);
  const Result r = delaunay(points);
  PHX_CHECK(r.status == PHX_MC_OK);
  check_triangulation(points, r);
  check_empty_circles(points, r);
  PHX_CHECK(r.points == points);
  for (std::size_t i = 0; i < r.vertex_map.size(); ++i)
    PHX_CHECK(r.vertex_map[i] == static_cast<int32_t>(i));
}

void test_lattice() {
  std::vector<double> points;
  for (int i = 0; i < 20; ++i)
    for (int j = 0; j < 20; ++j) {
      points.push_back(0.25 * i);
      points.push_back(0.25 * j);
    }
  const Result r = delaunay(points);
  PHX_CHECK(r.status == PHX_MC_OK);
  PHX_CHECK(r.cells.size() / 3 == 2 * 19 * 19);
  check_triangulation(points, r);
  check_empty_circles(points, r);
  // Every cell is a half lattice square (area 1/32).
  for (std::size_t c = 0; c < r.cells.size() / 3; ++c) {
    const double* a = at(points, r.cells[3 * c]);
    const double* b = at(points, r.cells[3 * c + 1]);
    const double* d = at(points, r.cells[3 * c + 2]);
    PHX_CHECK((b[0] - a[0]) * (d[1] - a[1]) - (b[1] - a[1]) * (d[0] - a[0]) == 0.0625);
  }
}

void test_cocircular() {
  // Twelve integer points on the circle of radius 5 plus the center.
  const std::vector<double> points = {5,  0, 4,  3,  3,  4,  0, 5,  -3, 4,  -4, 3,
                                      -5, 0, -4, -3, -3, -4, 0, -5, 3,  -4, 4,  -3};
  const Result r = delaunay(points);
  PHX_CHECK(r.status == PHX_MC_OK);
  PHX_CHECK(r.cells.size() / 3 == 10);
  check_triangulation(points, r);
  check_empty_circles(points, r);
  std::vector<double> with_center = points;
  with_center.push_back(0.0);
  with_center.push_back(0.0);
  const Result c = delaunay(with_center);
  PHX_CHECK(c.cells.size() / 3 == 12);
  check_triangulation(with_center, c);
  check_empty_circles(with_center, c);
}

void test_degenerate_and_arguments() {
  const std::vector<double> collinear = {0, 0, 1, 1, 2, 2, 3, 3, 0.5, 0.5};
  PHX_CHECK(delaunay(collinear).status == PHX_MC_DEGENERATE_INPUT);
  const std::vector<double> repeated = {1, 2, 1, 2, 1, 2, 3, 4};
  PHX_CHECK(delaunay(repeated).status == PHX_MC_DEGENERATE_INPUT);
  PHX_CHECK(delaunay({}).status == PHX_MC_DEGENERATE_INPUT);
  phx_mc_mesh* mesh = reinterpret_cast<phx_mc_mesh*>(&mesh);
  const double pts[6] = {0, 0, 1, 0, 0, 1};
  PHX_CHECK(phx_mc_delaunay_2d(-1, pts, &mesh) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(mesh == nullptr);
  PHX_CHECK(phx_mc_delaunay_2d(3, pts, nullptr) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(phx_mc_delaunay_2d(3, nullptr, &mesh) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(phx_mc_regular_2d(3, pts, nullptr, &mesh) == PHX_MC_INVALID_ARGUMENT);
  const double nan_pts[6] = {0, 0, 1, std::nan(""), 0, 1};
  PHX_CHECK(phx_mc_delaunay_2d(3, nan_pts, &mesh) == PHX_MC_NONFINITE_INPUT);
  const double big_pts[6] = {0, 0, 1e300, 0, 0, 1};
  PHX_CHECK(phx_mc_delaunay_2d(3, big_pts, &mesh) == PHX_MC_RANGE_ERROR);
  const double weights[3] = {0, 1e-200, 0};
  PHX_CHECK(phx_mc_regular_2d(3, pts, weights, &mesh) == PHX_MC_RANGE_ERROR);
  PHX_CHECK(mesh == nullptr);
}

bool same_result(const Result& left, const Result& right) {
  return left.status == right.status && left.points == right.points && left.cells == right.cells &&
         left.vertex_map == right.vertex_map;
}

// Quarter-turn images of random points: every orbit is exactly cocircular
// about the origin while coordinate differences are inexact.
std::vector<double> rotated_orbits(std::size_t orbits, std::uint64_t seed) {
  std::vector<double> points;
  for (std::size_t orbit = 0; orbit < orbits; ++orbit) {
    const double x = 2.0 * uniform(seed) - 1.0;
    const double y = 2.0 * uniform(seed) - 1.0;
    const double images[4][2] = {{x, y}, {-y, x}, {-x, -y}, {y, -x}};
    for (const auto& image : images)
      points.insert(points.end(), image, image + 2);
  }
  return points;
}

// The Delaunay and regular triangulations of exactly cocircular orbits, and the
// rejection of a subnormal coordinate or weight, do not depend on the caller's
// floating-point mode.
void test_floating_point_hazards() {
  const std::vector<double> points = rotated_orbits(40, 2026);
  const std::vector<double> zero_weights(points.size() / 2, 0.0);
  const Result reference = delaunay(points);
  PHX_CHECK(reference.status == PHX_MC_OK);
  check_triangulation(points, reference);
  check_empty_circles(points, reference);
  const Result weighted = regular(points, zero_weights);
  PHX_CHECK(weighted.status == PHX_MC_OK);
  check_triangulation(points, weighted);
  const std::vector<double> subnormal = {0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0x1p-1060, 0.5};
  const std::vector<double> subnormal_weights = {0.0, 0.0, 0x1p-1060, 0.0};
  const std::vector<double> square = {0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0};
  PHX_CHECK(delaunay(subnormal).status == PHX_MC_RANGE_ERROR);
  PHX_CHECK(regular(square, subnormal_weights).status == PHX_MC_RANGE_ERROR);
  phx::mc::test::under_floating_point_hazards([&](const phx::mc::test::FloatingPointHazard&) {
    PHX_CHECK(same_result(delaunay(points), reference));
    PHX_CHECK(same_result(regular(points, zero_weights), weighted));
    PHX_CHECK(delaunay(subnormal).status == PHX_MC_RANGE_ERROR);
    PHX_CHECK(regular(square, subnormal_weights).status == PHX_MC_RANGE_ERROR);
  });
}

void test_duplicates() {
  std::vector<double> points = random_points(50, 3);
  points.insert(points.end(),
                {points[10], points[11], points[0], points[1], points[10], points[11]});
  const Result r = delaunay(points);
  PHX_CHECK(r.status == PHX_MC_OK);
  PHX_CHECK(r.vertex_map[50] == 5);
  PHX_CHECK(r.vertex_map[51] == 0);
  PHX_CHECK(r.vertex_map[52] == 5);
  for (int32_t v : r.cells)
    PHX_CHECK(v < 50);
  check_triangulation(points, r);
  check_empty_circles(points, r);
}

std::set<std::vector<int32_t>> relabeled(const Result& r, const std::vector<int32_t>& label) {
  std::set<std::vector<int32_t>> cells;
  for (std::size_t c = 0; c < r.cells.size() / 3; ++c) {
    std::vector<int32_t> v = {label[r.cells[3 * c]], label[r.cells[3 * c + 1]],
                              label[r.cells[3 * c + 2]]};
    std::rotate(v.begin(), std::min_element(v.begin(), v.end()), v.end());
    cells.insert(v);
  }
  return cells;
}

void test_determinism() {
  const std::vector<double> points = random_points(300, 5);
  const Result first = delaunay(points);
  const Result second = delaunay(points);
  PHX_CHECK(first.cells == second.cells);
  // A permutation of generic points yields the same triangles.
  const std::size_t n = points.size() / 2;
  std::vector<int32_t> permutation(n);
  for (std::size_t i = 0; i < n; ++i)
    permutation[i] = static_cast<int32_t>((i * 7919) % n);
  std::vector<double> permuted(points.size());
  for (std::size_t i = 0; i < n; ++i) {
    permuted[2 * i] = points[2 * permutation[i]];
    permuted[2 * i + 1] = points[2 * permutation[i] + 1];
  }
  const Result third = delaunay(permuted);
  std::vector<int32_t> identity(n);
  for (std::size_t i = 0; i < n; ++i)
    identity[i] = static_cast<int32_t>(i);
  PHX_CHECK(relabeled(first, identity) == relabeled(third, permutation));
}

void test_regular_zero_weights_is_delaunay() {
  std::vector<double> points;
  for (int i = 0; i < 12; ++i)
    for (int j = 0; j < 12; ++j) {
      points.push_back(i);
      points.push_back(j);
    }
  const std::vector<double> random = random_points(100, 9);
  for (double x : random)
    points.push_back(11.0 * x);
  const std::vector<double> weights(points.size() / 2, 0.0);
  const Result d = delaunay(points);
  const Result w = regular(points, weights);
  PHX_CHECK(w.status == PHX_MC_OK);
  PHX_CHECK(d.cells == w.cells);
  PHX_CHECK(d.vertex_map == w.vertex_map);
}

void test_regular_redundant() {
  // Unit square corners with weight 1: the center with weight 0 is redundant,
  // with weight 1 it is a vertex.
  std::vector<double> points = {0, 0, 1, 0, 1, 1, 0, 1, 0.5, 0.5};
  Result r = regular(points, {1, 1, 1, 1, 0});
  PHX_CHECK(r.status == PHX_MC_OK);
  PHX_CHECK(r.vertex_map[4] == -1);
  PHX_CHECK(r.cells.size() / 3 == 2);
  r = regular(points, {1, 1, 1, 1, 1});
  PHX_CHECK(r.vertex_map[4] == 4);
  PHX_CHECK(r.cells.size() / 3 == 4);
  // Coincident lighter point -> -1; equal weight -> representative.
  points.insert(points.end(), {1, 1, 1, 1});
  r = regular(points, {1, 1, 1, 1, 1, 0.5, 1});
  PHX_CHECK(r.vertex_map[5] == -1);
  PHX_CHECK(r.vertex_map[6] == 2);
  // A vertex inserted first and swallowed later: heavy center inserted after a
  // light interior point.
  std::vector<double> swallow = {0, 0, 4, 0, 4, 4, 0, 4, 2.1, 1.9, 2, 2};
  r = regular(swallow, {0, 0, 0, 0, 0, 3});
  PHX_CHECK(r.vertex_map[4] == -1);
  PHX_CHECK(r.vertex_map[5] == 5);
  PHX_CHECK(r.cells.size() / 3 == 4);
}

// Regular triangulation property for random weights, checked exactly.
void test_regular_random() {
  std::uint64_t seed = 21;
  const std::size_t n = 400;
  std::vector<double> points(2 * n), weights(n);
  for (double& x : points)
    x = uniform(seed);
  for (double& w : weights)
    w = 0.004 * uniform(seed);
  const Result r = regular(points, weights);
  PHX_CHECK(r.status == PHX_MC_OK);
  check_triangulation(points, r);
  int redundant = 0;
  std::set<int32_t> used(r.cells.begin(), r.cells.end());
  for (std::size_t i = 0; i < n; ++i) {
    redundant += r.vertex_map[i] == -1 ? 1 : 0;
    PHX_CHECK((r.vertex_map[i] == -1) == (used.count(static_cast<int32_t>(i)) == 0));
  }
  PHX_CHECK(redundant > 0);
  for (std::size_t c = 0; c < r.cells.size() / 3; ++c) {
    const int32_t* v = r.cells.data() + 3 * c;
    for (std::size_t p = 0; p < n; ++p) {
      // No point (vertex or redundant) lies strictly below the lifted facet.
      PHX_CHECK(power2d(at(points, v[0]), at(points, v[1]), at(points, v[2]),
                        at(points, static_cast<int32_t>(p)), weights[v[0]], weights[v[1]],
                        weights[v[2]], weights[p]) <= 0);
    }
  }
}

void test_caller_owned_cells_refuse_insufficient_capacity_atomically() {
  const double points[]{0, 0, 2, 0, 0, 2, 0.5, 0.5, 0, 0};
  std::array<int32_t, 9> cells;
  std::array<int32_t, 5> vertex_map;
  cells.fill(-1);
  vertex_map.fill(-1);
  int64_t count = -1;
  PHX_CHECK(phx_mc_delaunay_2d_into(5, points, 2, cells.data(), vertex_map.data(), &count) ==
            PHX_MC_CAPACITY_EXCEEDED);
  PHX_CHECK(count == -1);
  PHX_CHECK(std::all_of(cells.begin(), cells.end(), [](int32_t value) { return value == -1; }));
  PHX_CHECK(
      std::all_of(vertex_map.begin(), vertex_map.end(), [](int32_t value) { return value == -1; }));
  PHX_CHECK(phx_mc_delaunay_2d_into(5, points, 3, cells.data(), vertex_map.data(), &count) ==
            PHX_MC_OK);
  PHX_CHECK(count == 3);
  const std::array<int32_t, 9> expected_cells{0, 1, 3, 0, 3, 2, 1, 2, 3};
  const std::array<int32_t, 5> expected_vertex_map{0, 1, 2, 3, 0};
  PHX_CHECK(cells == expected_cells);
  PHX_CHECK(vertex_map == expected_vertex_map);
}

void test_performance() {
  const std::vector<double> points = random_points(100000, 1234);
  const auto start = std::chrono::steady_clock::now();
  const Result r = delaunay(points);
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  std::printf("delaunay_2d 100k random points: %.3f s, %zu triangles\n", seconds,
              r.cells.size() / 3);
  PHX_CHECK(r.status == PHX_MC_OK);
  // The time bound applies to uninstrumented optimized builds only.
#if defined(NDEBUG) && !defined(PHX_MC_SANITIZE)
  PHX_CHECK(seconds < 1.0);
#endif
}

}  // namespace

int main() {
  test_random_empty_circle();
  test_lattice();
  test_cocircular();
  test_degenerate_and_arguments();
  test_duplicates();
  test_caller_owned_cells_refuse_insufficient_capacity_atomically();
  test_determinism();
  test_regular_zero_weights_is_delaunay();
  test_regular_redundant();
  test_regular_random();
  test_performance();
  test_floating_point_hazards();
  return phx::mc::test::finish("test_delaunay2d");
}
