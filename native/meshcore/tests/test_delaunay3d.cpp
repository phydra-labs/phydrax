//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <vector>

#include "check.hpp"
#include "fp_hazards.hpp"
#include "mesh.hpp"
#include "phydrax_meshcore.h"
#include "predicates.hpp"
#include "spatial_sort.hpp"

namespace {

using namespace phx::mc;

double uniform(std::uint64_t& state) {
  state = splitmix64(state);
  return static_cast<double>(state >> 11) * 0x1p-53;
}

std::vector<double> random_points(int64_t count, std::uint64_t seed) {
  std::vector<double> points(static_cast<std::size_t>(3 * count));
  for (double& value : points) {
    value = uniform(seed);
  }
  return points;
}

std::vector<double> lattice(int size, double offset) {
  std::vector<double> points;
  for (int i = 0; i < size; ++i) {
    for (int j = 0; j < size; ++j) {
      for (int k = 0; k < size; ++k) {
        points.insert(points.end(), {offset + i, offset + j, offset + k});
      }
    }
  }
  return points;
}

struct Result {
  int32_t status = -1;
  int64_t input_point_count = 0;
  std::vector<int32_t> cells;
  std::vector<int32_t> vertex_map;
};

// Runs the triangulation and checks the mesh handle contract (dimension, points
// copied unchanged, NULL handle on failure).
Result run(const std::vector<double>& points, const std::vector<double>* weights,
           int32_t parallelism = 1) {
  phx_mc_mesh* mesh = nullptr;
  const int64_t count = static_cast<int64_t>(points.size() / 3);
  Result result;
  result.status = weights == nullptr ? phx_mc_delaunay_3d(count, points.data(), &mesh, parallelism)
                                     : phx_mc_regular_3d(count, points.data(), weights->data(),
                                                         &mesh, parallelism);
  if (result.status != PHX_MC_OK) {
    PHX_CHECK(mesh == nullptr);
    return result;
  }
  PHX_CHECK(mesh != nullptr);
  PHX_CHECK(phx_mc_mesh_dimension(mesh) == 3);
  PHX_CHECK(phx_mc_mesh_point_count(mesh) == count);
  result.input_point_count = phx_mc_mesh_input_point_count(mesh);
  PHX_CHECK(result.input_point_count == count);
  std::vector<double> copied(points.size());
  PHX_CHECK(phx_mc_mesh_copy_points(mesh, count, copied.data()) == PHX_MC_OK);
  PHX_CHECK(copied == points);
  const int64_t cells = phx_mc_mesh_cell_count(mesh);
  result.cells.resize(static_cast<std::size_t>(4 * cells));
  PHX_CHECK(phx_mc_mesh_copy_cells(mesh, cells, result.cells.data()) == PHX_MC_OK);
  result.vertex_map.resize(static_cast<std::size_t>(count));
  PHX_CHECK(phx_mc_mesh_copy_vertex_map(mesh, count, result.vertex_map.data()) == PHX_MC_OK);
  phx_mc_mesh_free(mesh);
  return result;
}

const double* at(const std::vector<double>& points, int32_t index) {
  return points.data() + 3 * static_cast<int64_t>(index);
}

std::size_t cell_count(const Result& result) { return result.cells.size() / 4; }

const int32_t* cell(const Result& result, std::size_t c) { return result.cells.data() + 4 * c; }

// 6 * signed volume of a cell (exact for small integer coordinates).
double six_volume(const std::vector<double>& points, const int32_t* v) {
  const double* a = at(points, v[0]);
  double u[3][3];
  for (int r = 0; r < 3; ++r) {
    for (int axis = 0; axis < 3; ++axis) {
      u[r][axis] = at(points, v[r + 1])[axis] - a[axis];
    }
  }
  return u[0][0] * (u[1][1] * u[2][2] - u[1][2] * u[2][1]) -
         u[0][1] * (u[1][0] * u[2][2] - u[1][2] * u[2][0]) +
         u[0][2] * (u[1][0] * u[2][1] - u[1][1] * u[2][0]);
}

double six_volume_sum(const std::vector<double>& points, const Result& result) {
  double sum = 0.0;
  for (std::size_t c = 0; c < cell_count(result); ++c) {
    sum += six_volume(points, cell(result, c));
  }
  return sum;
}

struct Facet {
  std::array<int32_t, 3> key;
  int32_t cell;
  int32_t slot;
};

std::vector<Facet> sorted_facets(const Result& result) {
  std::vector<Facet> facets;
  facets.reserve(4 * cell_count(result));
  for (std::size_t c = 0; c < cell_count(result); ++c) {
    const int32_t* v = cell(result, c);
    for (int s = 0; s < 4; ++s) {
      std::array<int32_t, 3> key{};
      int count = 0;
      for (int r = 0; r < 4; ++r) {
        if (r != s) {
          key[static_cast<std::size_t>(count++)] = v[r];
        }
      }
      std::sort(key.begin(), key.end());
      facets.push_back({key, static_cast<int32_t>(c), s});
    }
  }
  std::sort(facets.begin(), facets.end(),
            [](const Facet& left, const Facet& right) { return left.key < right.key; });
  return facets;
}

bool in_conflict(const std::vector<double>& points, const std::vector<double>* weights,
                 const int32_t* v, int32_t q) {
  const double* p[5] = {at(points, v[0]), at(points, v[1]), at(points, v[2]), at(points, v[3]),
                        at(points, q)};
  if (weights == nullptr) {
    return insphere_sos(p[0], p[1], p[2], p[3], p[4], v[0], v[1], v[2], v[3], q) > 0;
  }
  const std::vector<double>& w = *weights;
  return power3d_sos(p[0], p[1], p[2], p[3], p[4], w[static_cast<std::size_t>(v[0])],
                     w[static_cast<std::size_t>(v[1])], w[static_cast<std::size_t>(v[2])],
                     w[static_cast<std::size_t>(v[3])], w[static_cast<std::size_t>(q)], v[0], v[1],
                     v[2], v[3], q) > 0;
}

// Structural validity of a triangulation of the convex hull of `points`:
// positively oriented cells, every facet shared by at most two cells, the
// symbolically perturbed Delaunay/regular property across every interior facet,
// boundary facets of a convex region containing every input point, Euler
// characteristic of a ball.  Returns the number of boundary facets.
std::size_t check_triangulation(const std::vector<double>& points,
                                const std::vector<double>* weights, const Result& result,
                                bool check_hull = true) {
  for (std::size_t c = 0; c < cell_count(result); ++c) {
    const int32_t* v = cell(result, c);
    PHX_CHECK(orient3d(at(points, v[0]), at(points, v[1]), at(points, v[2]), at(points, v[3])) > 0);
  }
  const std::vector<Facet> facets = sorted_facets(result);
  std::size_t boundary = 0;
  std::size_t distinct_facets = 0;
  int failures = 0;
  std::vector<const Facet*> hull;
  for (std::size_t i = 0; i < facets.size();) {
    std::size_t j = i + 1;
    while (j < facets.size() && facets[j].key == facets[i].key) {
      ++j;
    }
    ++distinct_facets;
    if (j - i == 1) {
      ++boundary;
      hull.push_back(&facets[i]);
    } else if (j - i == 2) {
      const int32_t* first = cell(result, static_cast<std::size_t>(facets[i].cell));
      const int32_t* second = cell(result, static_cast<std::size_t>(facets[i + 1].cell));
      if (in_conflict(points, weights, first, second[facets[i + 1].slot]) ||
          in_conflict(points, weights, second, first[facets[i].slot])) {
        ++failures;
      }
    } else {
      ++failures;
    }
    i = j;
  }
  PHX_CHECK(failures == 0);
  if (check_hull) {
    int outside = 0;
    const int64_t count = static_cast<int64_t>(points.size() / 3);
    for (const Facet* facet : hull) {
      const int32_t* v = cell(result, static_cast<std::size_t>(facet->cell));
      for (int32_t q = 0; q < count; ++q) {
        const double* p[4] = {at(points, v[0]), at(points, v[1]), at(points, v[2]),
                              at(points, v[3])};
        p[facet->slot] = at(points, q);
        if (orient3d(p[0], p[1], p[2], p[3]) < 0) {
          ++outside;
        }
      }
    }
    PHX_CHECK(outside == 0);
  }
  std::vector<int32_t> vertices(result.cells);
  std::sort(vertices.begin(), vertices.end());
  vertices.erase(std::unique(vertices.begin(), vertices.end()), vertices.end());
  std::vector<std::uint64_t> edges;
  for (std::size_t c = 0; c < cell_count(result); ++c) {
    const int32_t* v = cell(result, c);
    for (int r = 0; r < 4; ++r) {
      for (int s = r + 1; s < 4; ++s) {
        const auto low = static_cast<std::uint64_t>(std::min(v[r], v[s]));
        const auto high = static_cast<std::uint64_t>(std::max(v[r], v[s]));
        edges.push_back((low << 32) | high);
      }
    }
  }
  std::sort(edges.begin(), edges.end());
  edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
  const int64_t euler = static_cast<int64_t>(vertices.size()) - static_cast<int64_t>(edges.size()) +
                        static_cast<int64_t>(distinct_facets) -
                        static_cast<int64_t>(cell_count(result));
  PHX_CHECK(euler == 1);
  return boundary;
}

// Exact global emptiness: no vertex strictly inside any circumsphere
// (orthosphere), and the perturbed predicate places every other vertex
// strictly outside.  For regular triangulations every input point, including
// redundant ones, must be on or outside each orthosphere.
void check_empty_spheres(const std::vector<double>& points, const std::vector<double>* weights,
                         const Result& result) {
  const int32_t count = static_cast<int32_t>(points.size() / 3);
  int strictly_inside = 0;
  int perturbed_inside = 0;
  for (std::size_t c = 0; c < cell_count(result); ++c) {
    const int32_t* v = cell(result, c);
    const double* p[4] = {at(points, v[0]), at(points, v[1]), at(points, v[2]), at(points, v[3])};
    for (int32_t q = 0; q < count; ++q) {
      const int sign = weights == nullptr ? insphere(p[0], p[1], p[2], p[3], at(points, q))
                                          : power3d(p[0], p[1], p[2], p[3], at(points, q),
                                                    (*weights)[static_cast<std::size_t>(v[0])],
                                                    (*weights)[static_cast<std::size_t>(v[1])],
                                                    (*weights)[static_cast<std::size_t>(v[2])],
                                                    (*weights)[static_cast<std::size_t>(v[3])],
                                                    (*weights)[static_cast<std::size_t>(q)]);
      if (sign > 0) {
        ++strictly_inside;
      }
      const bool is_vertex = result.vertex_map[static_cast<std::size_t>(q)] == q;
      if (is_vertex && q != v[0] && q != v[1] && q != v[2] && q != v[3] &&
          in_conflict(points, weights, v, q)) {
        ++perturbed_inside;
      }
    }
  }
  PHX_CHECK(strictly_inside == 0);
  PHX_CHECK(perturbed_inside == 0);
}

// vertex_map[i] == i exactly for the points used by cells, and every other
// point maps to a used point or -1.
void check_vertex_map(const Result& result) {
  std::vector<char> used(result.vertex_map.size(), 0);
  for (int32_t vertex : result.cells) {
    used[static_cast<std::size_t>(vertex)] = 1;
  }
  for (std::size_t i = 0; i < used.size(); ++i) {
    const int32_t target = result.vertex_map[i];
    if (used[i] != 0) {
      PHX_CHECK(target == static_cast<int32_t>(i));
    } else {
      PHX_CHECK(target == -1 || (target >= 0 && used[static_cast<std::size_t>(target)] != 0 &&
                                 target != static_cast<int32_t>(i)));
    }
  }
}

std::vector<std::array<int32_t, 4>> sorted_cell_sets(const Result& result,
                                                     const std::vector<int32_t>& relabel) {
  std::vector<std::array<int32_t, 4>> sets;
  for (std::size_t c = 0; c < cell_count(result); ++c) {
    std::array<int32_t, 4> set{};
    for (int r = 0; r < 4; ++r) {
      set[static_cast<std::size_t>(r)] = relabel[static_cast<std::size_t>(cell(result, c)[r])];
    }
    std::sort(set.begin(), set.end());
    sets.push_back(set);
  }
  std::sort(sets.begin(), sets.end());
  return sets;
}

void test_random_points() {
  const std::vector<double> points = random_points(400, 11);
  const Result result = run(points, nullptr);
  PHX_CHECK(result.status == PHX_MC_OK);
  check_triangulation(points, nullptr, result);
  check_empty_spheres(points, nullptr, result);
  check_vertex_map(result);
  for (std::size_t i = 0; i < result.vertex_map.size(); ++i) {
    PHX_CHECK(result.vertex_map[i] == static_cast<int32_t>(i));
  }
  // Canonical form: each cell starts at its smallest vertex; cells sorted.
  for (std::size_t c = 0; c < cell_count(result); ++c) {
    const int32_t* v = cell(result, c);
    PHX_CHECK(v[0] < v[1] && v[0] < v[2] && v[0] < v[3]);
    if (c > 0) {
      PHX_CHECK(std::lexicographical_compare(v - 4, v, v, v + 4));
    }
  }
}

// Integer lattices are cospherical everywhere; ties are resolved symbolically.
void test_cubic_lattice() {
  for (const double offset : {0.0, 1024.0}) {
    const std::vector<double> points = lattice(6, offset);
    const Result result = run(points, nullptr);
    PHX_CHECK(result.status == PHX_MC_OK);
    check_triangulation(points, nullptr, result);
    check_empty_spheres(points, nullptr, result);
    check_vertex_map(result);
    PHX_CHECK(std::count(result.vertex_map.begin(), result.vertex_map.end(), -1) == 0);
    PHX_CHECK(six_volume_sum(points, result) == 750.0);
  }
  // Reversed input order changes the symbolic ranks but not validity.
  std::vector<double> reversed;
  const std::vector<double> points = lattice(5, 0.0);
  for (int64_t i = static_cast<int64_t>(points.size() / 3) - 1; i >= 0; --i) {
    reversed.insert(reversed.end(), points.begin() + 3 * i, points.begin() + 3 * i + 3);
  }
  const Result result = run(reversed, nullptr);
  PHX_CHECK(result.status == PHX_MC_OK);
  check_triangulation(reversed, nullptr, result);
  check_empty_spheres(reversed, nullptr, result);
  PHX_CHECK(six_volume_sum(reversed, result) == 384.0);
}

// Lattice coordinates moved by -1, 0 or +1 ulp: every decision is a
// near-tie that only exact arithmetic resolves consistently.
void test_perturbed_lattice() {
  std::vector<double> points = lattice(5, 1.0);
  std::uint64_t state = 99;
  for (double& value : points) {
    state = splitmix64(state);
    const int move = static_cast<int>(state % 3) - 1;
    if (move != 0) {
      value = std::nextafter(value, move > 0 ? 1e9 : -1e9);
    }
  }
  const Result result = run(points, nullptr);
  PHX_CHECK(result.status == PHX_MC_OK);
  check_triangulation(points, nullptr, result);
  check_empty_spheres(points, nullptr, result);
  PHX_CHECK_NEAR(six_volume_sum(points, result), 384.0, 1e-9);
}

// All 84 integer points of x^2 + y^2 + z^2 = 50: every five points are
// cospherical and many are coplanar.
void test_sphere_points() {
  std::vector<double> points;
  for (int x = -7; x <= 7; ++x) {
    for (int y = -7; y <= 7; ++y) {
      for (int z = -7; z <= 7; ++z) {
        if (x * x + y * y + z * z == 50) {
          points.insert(points.end(), {double(x), double(y), double(z)});
        }
      }
    }
  }
  const int32_t count = static_cast<int32_t>(points.size() / 3);
  PHX_CHECK(count == 84);
  const Result result = run(points, nullptr);
  PHX_CHECK(result.status == PHX_MC_OK);
  // Every point is extreme: the hull is a triangulated sphere with 2n - 4 facets.
  PHX_CHECK(check_triangulation(points, nullptr, result) ==
            static_cast<std::size_t>(2 * count - 4));
  check_empty_spheres(points, nullptr, result);
  check_vertex_map(result);
  PHX_CHECK(std::count(result.vertex_map.begin(), result.vertex_map.end(), -1) == 0);

  // The center lies inside every circumsphere: the triangulation is the cone
  // from the center over the hull.
  points.insert(points.end(), {0.0, 0.0, 0.0});
  const Result coned = run(points, nullptr);
  PHX_CHECK(coned.status == PHX_MC_OK);
  PHX_CHECK(check_triangulation(points, nullptr, coned) == static_cast<std::size_t>(2 * count - 4));
  PHX_CHECK(cell_count(coned) == static_cast<std::size_t>(2 * count - 4));
  for (std::size_t c = 0; c < cell_count(coned); ++c) {
    PHX_CHECK(cell(coned, c)[0] == count || cell(coned, c)[1] == count ||
              cell(coned, c)[2] == count || cell(coned, c)[3] == count);
  }
  check_empty_spheres(points, nullptr, coned);
}

void test_degenerate_inputs() {
  std::vector<double> plane;
  std::vector<double> tilted;
  for (int i = 0; i < 5; ++i) {
    for (int j = 0; j < 5; ++j) {
      plane.insert(plane.end(), {double(i), double(j), 0.0});
      tilted.insert(tilted.end(), {double(i), double(j), double(2 * i - 3 * j + 1)});
    }
  }
  PHX_CHECK(run(plane, nullptr).status == PHX_MC_DEGENERATE_INPUT);
  PHX_CHECK(run(tilted, nullptr).status == PHX_MC_DEGENERATE_INPUT);
  std::vector<double> line;
  for (int i = 0; i < 8; ++i) {
    line.insert(line.end(), {double(i), double(2 * i), 0.5 * i});
  }
  PHX_CHECK(run(line, nullptr).status == PHX_MC_DEGENERATE_INPUT);
  PHX_CHECK(run({0, 0, 0, 1, 0, 0, 0, 1, 0}, nullptr).status == PHX_MC_DEGENERATE_INPUT);
  std::vector<double> same;
  for (int i = 0; i < 10; ++i) {
    same.insert(same.end(), {0.25, 0.5, 0.75});
  }
  PHX_CHECK(run(same, nullptr).status == PHX_MC_DEGENERATE_INPUT);
  phx_mc_mesh* mesh = nullptr;
  PHX_CHECK(phx_mc_delaunay_3d(0, nullptr, &mesh, 1) == PHX_MC_DEGENERATE_INPUT);
  PHX_CHECK(mesh == nullptr);
  std::vector<double> weights(plane.size() / 3, 0.0);
  PHX_CHECK(run(plane, &weights).status == PHX_MC_DEGENERATE_INPUT);

  // A coplanar grid plus one apex: base points lie on a hull facet plane.
  std::vector<double> pyramid(plane);
  pyramid.insert(pyramid.end(), {2.0, 2.0, 1.0});
  const Result result = run(pyramid, nullptr);
  PHX_CHECK(result.status == PHX_MC_OK);
  check_triangulation(pyramid, nullptr, result);
  check_empty_spheres(pyramid, nullptr, result);
  PHX_CHECK(std::count(result.vertex_map.begin(), result.vertex_map.end(), -1) == 0);
  PHX_CHECK(six_volume_sum(pyramid, result) == 32.0);
}

void test_duplicates() {
  std::vector<double> points = random_points(60, 5);
  std::copy_n(points.begin() + 3 * 40, 3, points.begin() + 3 * 3);
  points.insert(points.end(), points.begin() + 3 * 5, points.begin() + 3 * 5 + 3);
  points.insert(points.end(), points.begin() + 3 * 17, points.begin() + 3 * 17 + 3);
  const Result result = run(points, nullptr);
  PHX_CHECK(result.status == PHX_MC_OK);
  PHX_CHECK(result.vertex_map[3] == 3);
  PHX_CHECK(result.vertex_map[40] == 3);
  PHX_CHECK(result.vertex_map[5] == 5);
  PHX_CHECK(result.vertex_map[60] == 5);
  PHX_CHECK(result.vertex_map[17] == 17);
  PHX_CHECK(result.vertex_map[61] == 17);
  check_vertex_map(result);
  for (int32_t vertex : result.cells) {
    PHX_CHECK(vertex != 40 && vertex != 60 && vertex != 61);
  }
  check_triangulation(points, nullptr, result);
  check_empty_spheres(points, nullptr, result);
}

void test_determinism() {
  const std::vector<double> points = random_points(500, 21);
  const Result first = run(points, nullptr);
  const Result second = run(points, nullptr);
  PHX_CHECK(first.status == PHX_MC_OK && second.status == PHX_MC_OK);
  PHX_CHECK(first.cells == second.cells);
  PHX_CHECK(first.vertex_map == second.vertex_map);

  // Points in general position have a unique Delaunay triangulation.
  const int32_t count = 500;
  std::vector<int32_t> permutation(count);
  std::iota(permutation.begin(), permutation.end(), 0);
  std::uint64_t state = 3;
  for (int32_t i = count - 1; i > 0; --i) {
    state = splitmix64(state);
    std::swap(permutation[static_cast<std::size_t>(i)],
              permutation[static_cast<std::size_t>(state % static_cast<std::uint64_t>(i + 1))]);
  }
  std::vector<double> shuffled(points.size());
  for (int32_t i = 0; i < count; ++i) {
    std::copy_n(at(points, permutation[static_cast<std::size_t>(i)]), 3, shuffled.begin() + 3 * i);
  }
  const Result permuted = run(shuffled, nullptr);
  PHX_CHECK(permuted.status == PHX_MC_OK);
  std::vector<int32_t> identity(count);
  std::iota(identity.begin(), identity.end(), 0);
  PHX_CHECK(sorted_cell_sets(permuted, permutation) == sorted_cell_sets(first, identity));

  const std::vector<double> grid = lattice(5, 0.0);
  PHX_CHECK(run(grid, nullptr).cells == run(grid, nullptr).cells);
}

void test_cube_volume() {
  std::vector<double> points;
  for (int corner = 0; corner < 8; ++corner) {
    points.insert(points.end(),
                  {double(corner & 1), double((corner >> 1) & 1), double((corner >> 2) & 1)});
  }
  std::uint64_t state = 77;
  for (int i = 0; i < 300; ++i) {
    for (int axis = 0; axis < 3; ++axis) {
      points.push_back(0.05 + 0.9 * uniform(state));
    }
  }
  const Result result = run(points, nullptr);
  PHX_CHECK(result.status == PHX_MC_OK);
  check_triangulation(points, nullptr, result);
  PHX_CHECK_NEAR(six_volume_sum(points, result) / 6.0, 1.0, 1e-12);
  // Every hull facet lies on a cube face.
  const std::vector<Facet> facets = sorted_facets(result);
  for (std::size_t i = 0; i < facets.size(); ++i) {
    const bool shared = (i > 0 && facets[i - 1].key == facets[i].key) ||
                        (i + 1 < facets.size() && facets[i + 1].key == facets[i].key);
    if (shared) {
      continue;
    }
    bool on_face = false;
    for (int axis = 0; axis < 3; ++axis) {
      const double value = at(points, facets[i].key[0])[axis];
      on_face = on_face ||
                ((value == 0.0 || value == 1.0) && at(points, facets[i].key[1])[axis] == value &&
                 at(points, facets[i].key[2])[axis] == value);
    }
    PHX_CHECK(on_face);
  }
}

void test_regular_zero_weights_match_delaunay() {
  for (const std::vector<double>& points : {lattice(5, 0.0), random_points(300, 8)}) {
    const std::vector<double> weights(points.size() / 3, 0.0);
    const Result delaunay = run(points, nullptr);
    const Result regular = run(points, &weights);
    PHX_CHECK(delaunay.status == PHX_MC_OK && regular.status == PHX_MC_OK);
    PHX_CHECK(delaunay.cells == regular.cells);
    PHX_CHECK(delaunay.vertex_map == regular.vertex_map);
  }
}

// Unit cube corners with zero weight lift onto the plane h(c) = 3/2 at the
// center c, whose own lift is |c|^2 - w = 3/4 - w: the center is redundant iff
// w < -3/4 and otherwise conflicts with every corner tetrahedron.
void test_regular_center_point() {
  std::vector<double> points;
  for (int corner = 0; corner < 8; ++corner) {
    points.insert(points.end(),
                  {double(corner & 1), double((corner >> 1) & 1), double((corner >> 2) & 1)});
  }
  points.insert(points.end(), {0.5, 0.5, 0.5});
  std::vector<double> weights(9, 0.0);
  weights[8] = -1.0;
  const Result redundant = run(points, &weights);
  PHX_CHECK(redundant.status == PHX_MC_OK);
  PHX_CHECK(redundant.vertex_map[8] == -1);
  PHX_CHECK(six_volume_sum(points, redundant) == 6.0);
  check_triangulation(points, &weights, redundant);
  check_empty_spheres(points, &weights, redundant);
  check_vertex_map(redundant);

  weights[8] = -0.5;
  const Result coned = run(points, &weights);
  PHX_CHECK(coned.status == PHX_MC_OK);
  PHX_CHECK(coned.vertex_map[8] == 8);
  PHX_CHECK(cell_count(coned) == 12);
  for (std::size_t c = 0; c < cell_count(coned); ++c) {
    PHX_CHECK(cell(coned, c)[0] == 8 || cell(coned, c)[1] == 8 || cell(coned, c)[2] == 8 ||
              cell(coned, c)[3] == 8);
  }
  PHX_CHECK(six_volume_sum(points, coned) == 6.0);
  check_empty_spheres(points, &weights, coned);
}

// Heavy points swallow nearby light vertices, including ones inserted earlier
// (their whole star lies in a later cavity).
void test_regular_redundant_points() {
  std::vector<double> points = random_points(400, 31);
  std::vector<double> weights(400, 0.0);
  std::uint64_t state = 41;
  for (int i = 0; i < 400; ++i) {
    weights[static_cast<std::size_t>(i)] = (i % 7 == 0) ? 0.05 * uniform(state) : 0.0;
  }
  // Coincident weighted points: the heavier one wins, equal weights merge.
  std::copy_n(points.begin() + 3 * 10, 3, points.begin() + 3 * 20);
  weights[10] = 0.001;
  weights[20] = 0.002;
  std::copy_n(points.begin() + 3 * 30, 3, points.begin() + 3 * 31);
  weights[30] = 0.0;
  weights[31] = 0.0;
  const Result result = run(points, &weights);
  PHX_CHECK(result.status == PHX_MC_OK);
  PHX_CHECK(result.vertex_map[10] == -1);
  PHX_CHECK(result.vertex_map[31] == result.vertex_map[30]);
  PHX_CHECK(result.vertex_map[30] == 30 || result.vertex_map[30] == -1);
  check_vertex_map(result);
  check_triangulation(points, &weights, result);
  check_empty_spheres(points, &weights, result);
  const auto redundant = std::count(result.vertex_map.begin(), result.vertex_map.end(), -1);
  PHX_CHECK(redundant > 10);
  std::printf("regular_3d: %lld of 400 points redundant\n", static_cast<long long>(redundant));

  const Result again = run(points, &weights);
  PHX_CHECK(again.cells == result.cells && again.vertex_map == result.vertex_map);
}

void test_status_codes() {
  const std::vector<double> points = random_points(10, 1);
  const std::vector<double> weights(10, 0.0);
  phx_mc_mesh* mesh = nullptr;
  PHX_CHECK(phx_mc_delaunay_3d(10, points.data(), nullptr, 1) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(phx_mc_delaunay_3d(10, nullptr, &mesh, 1) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(mesh == nullptr);
  PHX_CHECK(phx_mc_delaunay_3d(-1, points.data(), &mesh, 1) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(phx_mc_delaunay_3d(int64_t{1} << 31, points.data(), &mesh, 1) ==
            PHX_MC_INDEX_RANGE_ERROR);
  PHX_CHECK(phx_mc_regular_3d(10, points.data(), nullptr, &mesh, 1) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(mesh == nullptr);

  std::vector<double> bad(points);
  bad[7] = std::nan("");
  PHX_CHECK(run(bad, nullptr).status == PHX_MC_NONFINITE_INPUT);
  bad[7] = std::numeric_limits<double>::infinity();
  PHX_CHECK(run(bad, nullptr).status == PHX_MC_NONFINITE_INPUT);
  bad[7] = 1e300;
  PHX_CHECK(run(bad, nullptr).status == PHX_MC_RANGE_ERROR);
  bad[7] = 1e-300;
  PHX_CHECK(run(bad, nullptr).status == PHX_MC_RANGE_ERROR);

  std::vector<double> bad_weights(weights);
  bad_weights[4] = std::nan("");
  PHX_CHECK(run(points, &bad_weights).status == PHX_MC_NONFINITE_INPUT);
  bad_weights[4] = 1e-200;
  PHX_CHECK(run(points, &bad_weights).status == PHX_MC_RANGE_ERROR);
  bad_weights[4] = -0x1p241;
  PHX_CHECK(run(points, &bad_weights).status == PHX_MC_RANGE_ERROR);
}

bool same_result(const Result& left, const Result& right) {
  return left.status == right.status && left.input_point_count == right.input_point_count &&
         left.cells == right.cells && left.vertex_map == right.vertex_map;
}

// Cyclic coordinate permutations and negations of random points: every orbit
// of six is exactly cospherical about the origin while coordinate differences
// are inexact.
std::vector<double> permutation_orbits(int orbits, std::uint64_t seed) {
  std::vector<double> points;
  for (int orbit = 0; orbit < orbits; ++orbit) {
    const double x = 2.0 * uniform(seed) - 1.0;
    const double y = 2.0 * uniform(seed) - 1.0;
    const double z = 2.0 * uniform(seed) - 1.0;
    const double images[6][3] = {{x, y, z},    {y, z, x},    {z, x, y},
                                 {-x, -y, -z}, {-y, -z, -x}, {-z, -x, -y}};
    for (const auto& image : images)
      points.insert(points.end(), image, image + 3);
  }
  return points;
}

// The Delaunay and regular tetrahedralizations of exactly cospherical orbits,
// and the rejection of a subnormal coordinate or weight, do not depend on the
// caller's floating-point mode.
void test_floating_point_hazards() {
  const std::vector<double> points = permutation_orbits(20, 2026);
  const std::vector<double> zero_weights(points.size() / 3, 0.0);
  const Result reference = run(points, nullptr);
  PHX_CHECK(reference.status == PHX_MC_OK);
  const Result weighted = run(points, &zero_weights);
  PHX_CHECK(weighted.status == PHX_MC_OK);
  std::vector<double> subnormal = random_points(10, 1);
  subnormal[7] = 0x1p-1060;
  const std::vector<double> plain = random_points(10, 1);
  std::vector<double> subnormal_weights(10, 0.0);
  subnormal_weights[4] = 0x1p-1060;
  PHX_CHECK(run(subnormal, nullptr).status == PHX_MC_RANGE_ERROR);
  PHX_CHECK(run(plain, &subnormal_weights).status == PHX_MC_RANGE_ERROR);
  phx::mc::test::under_floating_point_hazards([&](const phx::mc::test::FloatingPointHazard&) {
    PHX_CHECK(same_result(run(points, nullptr), reference));
    PHX_CHECK(same_result(run(points, &zero_weights), weighted));
    PHX_CHECK(run(subnormal, nullptr).status == PHX_MC_RANGE_ERROR);
    PHX_CHECK(run(plain, &subnormal_weights).status == PHX_MC_RANGE_ERROR);
  });
}

bool all_coplanar(const std::vector<double>& points) {
  const int32_t count = static_cast<int32_t>(points.size() / 3);
  for (int32_t a = 0; a < count; ++a) {
    for (int32_t b = a + 1; b < count; ++b) {
      for (int32_t c = b + 1; c < count; ++c) {
        for (int32_t d = c + 1; d < count; ++d) {
          if (orient3d(at(points, a), at(points, b), at(points, c), at(points, d)) != 0) {
            return false;
          }
        }
      }
    }
  }
  return true;
}

// Random multisets of small integer lattices with quantized weights: exact
// duplicates, coplanar/collinear subsets, cospherical and equal-power ties
// everywhere, translated far from the origin in some rounds.
void test_degenerate_lattice_subsets() {
  int triangulated = 0;
  for (int round = 0; round < 400; ++round) {
    std::uint64_t state = splitmix64(1000 + static_cast<std::uint64_t>(round));
    const int side = 2 + static_cast<int>(state % 4);
    state = splitmix64(state);
    const int count = 4 + static_cast<int>(state % 40);
    const double offset = round % 3 == 0 ? 1048576.0 : 0.0;
    std::vector<double> points;
    std::vector<double> weights;
    for (int i = 0; i < count; ++i) {
      for (int axis = 0; axis < 3; ++axis) {
        state = splitmix64(state);
        points.push_back(offset + static_cast<double>(state % static_cast<std::uint64_t>(side)));
      }
      state = splitmix64(state);
      weights.push_back(0.25 * static_cast<double>(state % 5));
    }
    const bool flat = all_coplanar(points);
    for (const std::vector<double>* w : {static_cast<const std::vector<double>*>(nullptr),
                                         static_cast<const std::vector<double>*>(&weights)}) {
      const Result result = run(points, w);
      if (flat) {
        PHX_CHECK(result.status == PHX_MC_DEGENERATE_INPUT);
        continue;
      }
      PHX_CHECK(result.status == PHX_MC_OK);
      if (result.status != PHX_MC_OK) {
        continue;
      }
      ++triangulated;
      check_triangulation(points, w, result);
      check_empty_spheres(points, w, result);
      check_vertex_map(result);
      if (w == nullptr) {
        PHX_CHECK(std::count(result.vertex_map.begin(), result.vertex_map.end(), -1) == 0);
      }
    }
  }
  PHX_CHECK(triangulated > 700);
}

void test_performance() {
  const int64_t count = 100000;
  const std::vector<double> points = random_points(count, 2026);
  const auto start = std::chrono::steady_clock::now();
  const Result result = run(points, nullptr);
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  std::printf("delaunay_3d: %lld points -> %zu tetrahedra in %.3f s\n",
              static_cast<long long>(count), cell_count(result), seconds);
  PHX_CHECK(result.status == PHX_MC_OK);
  check_triangulation(points, nullptr, result);
  PHX_CHECK(std::count(result.vertex_map.begin(), result.vertex_map.end(), -1) == 0);

  std::vector<double> weights(static_cast<std::size_t>(count));
  std::uint64_t state = 5;
  for (double& w : weights) {
    w = 1e-4 * uniform(state);
  }
  const auto regular_start = std::chrono::steady_clock::now();
  const Result regular = run(points, &weights);
  const double regular_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - regular_start).count();
  std::printf(
      "regular_3d: %lld points -> %zu tetrahedra, %lld redundant in %.3f s\n",
      static_cast<long long>(count), cell_count(regular),
      static_cast<long long>(std::count(regular.vertex_map.begin(), regular.vertex_map.end(), -1)),
      regular_seconds);
  PHX_CHECK(regular.status == PHX_MC_OK);
  check_triangulation(points, &weights, regular, false);
  check_vertex_map(regular);
}

// Cells and vertex map of phx_mc_triangulate with `options`.
Result triangulate(int dimension, const std::vector<double>& points,
                   const std::vector<double>* weights, uint32_t options) {
  phx_mc_mesh* mesh = nullptr;
  const int64_t count = static_cast<int64_t>(points.size()) / dimension;
  Result result;
  result.status =
      phx_mc_triangulate(dimension, count, points.data(),
                         weights == nullptr ? nullptr : weights->data(), options, &mesh);
  if (result.status != PHX_MC_OK) {
    PHX_CHECK(mesh == nullptr);
    return result;
  }
  PHX_CHECK(phx_mc_mesh_dimension(mesh) == dimension);
  const int64_t cells = phx_mc_mesh_cell_count(mesh);
  result.cells.resize(static_cast<std::size_t>((dimension + 1) * cells));
  PHX_CHECK(phx_mc_mesh_copy_cells(mesh, cells, result.cells.data()) == PHX_MC_OK);
  result.vertex_map.resize(static_cast<std::size_t>(count));
  PHX_CHECK(phx_mc_mesh_copy_vertex_map(mesh, count, result.vertex_map.data()) == PHX_MC_OK);
  phx_mc_mesh_free(mesh);
  return result;
}

// Reference canonical form: each cell as the smallest of its orientation-
// preserving vertex orders (the cyclic rotations of a triangle, the even
// permutations of a tetrahedron), cells sorted.
std::vector<std::vector<int32_t>> canonical_set(const std::vector<int32_t>& cells, int width) {
  std::vector<std::vector<int32_t>> result;
  std::vector<std::array<int, 4>> orders;
  std::array<int, 4> order = {0, 1, 2, 3};
  do {
    int inversions = 0;
    for (int i = 0; i < width; ++i) {
      for (int j = i + 1; j < width; ++j)
        inversions += order[i] > order[j] ? 1 : 0;
    }
    if (inversions % 2 == 0) orders.push_back(order);
  } while (std::next_permutation(order.begin(), order.begin() + width));
  for (std::size_t cell = 0; cell < cells.size(); cell += static_cast<std::size_t>(width)) {
    std::vector<int32_t> best;
    for (const auto& permutation : orders) {
      std::vector<int32_t> candidate;
      candidate.reserve(static_cast<std::size_t>(width));
      for (int k = 0; k < width; ++k)
        candidate.push_back(cells[cell + permutation[k]]);
      if (best.empty() || candidate < best) best = candidate;
    }
    result.push_back(best);
  }
  std::sort(result.begin(), result.end());
  return result;
}

void test_triangulate_options() {
  for (int dimension = 2; dimension <= 3; ++dimension) {
    const int width = dimension + 1;
    std::vector<double> random = random_points(4000, 91U + static_cast<std::uint64_t>(dimension));
    random.resize(static_cast<std::size_t>(dimension) * 3000);
    // Duplicates, a cospherical lattice block and random points.
    const std::vector<double> repeated(random.begin(), random.begin() + 50 * dimension);
    random.insert(random.end(), repeated.begin(), repeated.end());
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 6; ++j) {
        for (int k = 0; k < (dimension == 3 ? 6 : 1); ++k) {
          random.insert(random.end(), {2.0 + i, 2.0 + j});
          if (dimension == 3) random.push_back(2.0 + k);
        }
      }
    }
    std::uint64_t seed = 5;
    std::vector<double> weights(random.size() / static_cast<std::size_t>(dimension));
    for (double& weight : weights)
      weight = 0.01 * uniform(seed);
    for (const std::vector<double>* weighting :
         {static_cast<const std::vector<double>*>(nullptr),
          static_cast<const std::vector<double>*>(&weights)}) {
      phx_mc_mesh* reference_mesh = nullptr;
      const int64_t count = static_cast<int64_t>(random.size()) / dimension;
      const double* weight_data = weighting == nullptr ? nullptr : weighting->data();
      int32_t status = PHX_MC_INTERNAL_ERROR;
      if (dimension == 2) {
        status = weighting == nullptr
                     ? phx_mc_delaunay_2d(count, random.data(), &reference_mesh)
                     : phx_mc_regular_2d(count, random.data(), weight_data, &reference_mesh);
      } else {
        status = weighting == nullptr
                     ? phx_mc_delaunay_3d(count, random.data(), &reference_mesh, 1)
                     : phx_mc_regular_3d(count, random.data(), weight_data, &reference_mesh, 1);
      }
      PHX_CHECK(status == PHX_MC_OK);
      const int64_t reference_count = phx_mc_mesh_cell_count(reference_mesh);
      std::vector<int32_t> reference(static_cast<std::size_t>(width * reference_count));
      std::vector<int32_t> reference_map(static_cast<std::size_t>(count));
      PHX_CHECK(phx_mc_mesh_copy_cells(reference_mesh, reference_count, reference.data()) ==
                PHX_MC_OK);
      PHX_CHECK(phx_mc_mesh_copy_vertex_map(reference_mesh, count, reference_map.data()) ==
                PHX_MC_OK);
      phx_mc_mesh_free(reference_mesh);

      const Result canonical =
          triangulate(dimension, random, weighting, PHX_MC_TRIANGULATION_CANONICAL);
      PHX_CHECK(canonical.status == PHX_MC_OK);
      PHX_CHECK(canonical.cells == reference);
      PHX_CHECK(canonical.vertex_map == reference_map);
      const Result raw = triangulate(dimension, random, weighting, 0U);
      PHX_CHECK(raw.status == PHX_MC_OK);
      PHX_CHECK(raw.vertex_map == reference_map);
      PHX_CHECK(canonical_set(raw.cells, width) == canonical_set(reference, width));
      // Every raw cell is positively oriented.
      bool positive = true;
      for (std::size_t cell = 0; cell < raw.cells.size(); cell += static_cast<std::size_t>(width)) {
        const auto at = [&](int k) {
          return random.data() + static_cast<std::ptrdiff_t>(dimension) * raw.cells[cell + k];
        };
        positive = positive && (dimension == 2 ? orient2d(at(0), at(1), at(2))
                                               : orient3d(at(0), at(1), at(2), at(3))) > 0;
      }
      PHX_CHECK(positive);
    }
  }
  const std::vector<double> points = random_points(10, 3U);
  phx_mc_mesh* mesh = nullptr;
  PHX_CHECK(phx_mc_triangulate(4, 10, points.data(), nullptr, 0U, &mesh) ==
            PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(mesh == nullptr);
  PHX_CHECK(phx_mc_triangulate(3, 10, points.data(), nullptr, 2U, &mesh) ==
            PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(mesh == nullptr);
  PHX_CHECK(phx_mc_triangulate(3, 10, points.data(), nullptr, 0U, nullptr) ==
            PHX_MC_INVALID_ARGUMENT);
}

// Rounds of conflict-free cavities give the sequential triangulation. Its
// uniqueness on degenerate inputs rests on the symbolic perturbation ordered
// by each vertex's input index, which rounds never renumber: a 30^3 integer
// lattice (cospherical and coplanar everywhere, with a duplicate), the
// integer points of the concentric spheres of squared radius 2000..2100
// (each sphere exactly cospherical), points on three planes, random points,
// and weighted random and lattice points (equal weights: every lattice cell
// degenerate) give the same canonical cells and vertex map at every
// parallelism and on repeated runs. Every set exceeds the sequential prefix
// of the rounds.
void test_parallelism() {
  std::uint64_t state = 11;
  std::vector<double> random;
  // Exercise parallel key preparation as well as the region insertion pass.
  constexpr int kRandomPoints = 70000;
  random.reserve(3 * kRandomPoints);
  for (int i = 0; i < 3 * kRandomPoints; ++i)
    random.push_back(uniform(state));
  std::vector<double> lattice;
  for (int i = 0; i < 30; ++i)
    for (int j = 0; j < 30; ++j)
      for (int k = 0; k < 30; ++k)
        lattice.insert(lattice.end(), {1.0 * i, 1.0 * j, 1.0 * k});
  lattice.insert(lattice.end(), {3.0, 4.0, 5.0});
  std::vector<double> sphere{0.0, 0.0, 0.0};
  for (int i = -46; i <= 46; ++i)
    for (int j = -46; j <= 46; ++j)
      for (int k = -46; k <= 46; ++k) {
        const int squared = i * i + j * j + k * k;
        if (squared >= 2000 && squared <= 2100) {
          sphere.insert(sphere.end(), {1.0 * i, 1.0 * j, 1.0 * k});
        }
      }
  std::vector<double> planes;
  for (int plane = 0; plane < 3; ++plane)
    for (int i = 0; i < 100; ++i)
      for (int j = 0; j < 100; ++j) {
        const double u = 0.25 * i, v = 0.25 * j;
        if (plane == 0) planes.insert(planes.end(), {u, v, 0.0});
        if (plane == 1) planes.insert(planes.end(), {u, v, 5.0});
        if (plane == 2) planes.insert(planes.end(), {u, 12.5, 0.05 * j});
      }
  std::vector<double> weights(random.size() / 3);
  for (double& weight : weights)
    weight = 1e-4 * uniform(state);
  // Check worker invariance at a size where columns meet across mixed cells.
  constexpr int kMediumPoints = 10000;
  std::vector<double> medium(random.begin(), random.begin() + 3 * kMediumPoints);
  const std::vector<double> medium_weights(weights.begin(), weights.begin() + kMediumPoints);
  const std::vector<double> equal(lattice.size() / 3, 0.25);
  PHX_CHECK(sphere.size() / 3 > 20000 && planes.size() / 3 == 30000);
  for (const auto& [points, weighting] :
       {std::pair{&random, static_cast<const std::vector<double>*>(nullptr)},
        std::pair{&medium, static_cast<const std::vector<double>*>(nullptr)},
        std::pair{&medium, &medium_weights},
        std::pair{&lattice, static_cast<const std::vector<double>*>(nullptr)},
        std::pair{&sphere, static_cast<const std::vector<double>*>(nullptr)},
        std::pair{&planes, static_cast<const std::vector<double>*>(nullptr)},
        std::pair{&random, static_cast<const std::vector<double>*>(&weights)},
        std::pair{&lattice, static_cast<const std::vector<double>*>(&equal)}}) {
    const Result serial = run(*points, weighting, 1);
    PHX_CHECK(serial.status == PHX_MC_OK);
    for (const int32_t parallelism : {2, 3, 4, 8, 8, 8}) {
      const Result parallel = run(*points, weighting, parallelism);
      PHX_CHECK(parallel.status == PHX_MC_OK && parallel.cells == serial.cells &&
                parallel.vertex_map == serial.vertex_map);
    }
  }
  phx_mc_mesh* mesh = nullptr;
  PHX_CHECK(phx_mc_delaunay_3d(4, random.data(), &mesh, 0) == PHX_MC_INVALID_ARGUMENT);
}

void test_finite_cell_budget() {
  const double points[] = {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0.125, 0.125, 0.125};
  phx_mc_mesh* output = nullptr;
  PHX_CHECK(triangulate_3d(5, points, nullptr, false, true, &output, 1, 3) ==
            PHX_MC_CAPACITY_EXCEEDED);
  PHX_CHECK(output == nullptr);
  PHX_CHECK(triangulate_3d(5, points, nullptr, false, true, &output, 1, 4) == PHX_MC_OK);
  if (output != nullptr) {
    PHX_CHECK(output->cell_count() == 4);
    phx_mc_mesh_free(output);
  }
}

}  // namespace

int main() {
  test_random_points();
  test_cubic_lattice();
  test_perturbed_lattice();
  test_sphere_points();
  test_degenerate_inputs();
  test_degenerate_lattice_subsets();
  test_duplicates();
  test_determinism();
  test_cube_volume();
  test_regular_zero_weights_match_delaunay();
  test_regular_center_point();
  test_regular_redundant_points();
  test_status_codes();
  test_finite_cell_budget();
  test_performance();
  test_floating_point_hazards();
  test_triangulate_options();
  test_parallelism();
  return phx::mc::test::finish("test_delaunay3d");
}
