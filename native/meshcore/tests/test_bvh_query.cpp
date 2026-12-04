//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// BVH point queries against brute-force references over every item.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

#include "check.hpp"
#include "phx_geom_base.h"

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr std::size_t kParallelQueryCount = 4099;
using Locator =
    std::unique_ptr<phx_mc_affine_tet_locator, decltype(&phx_mc_affine_tet_locator_free)>;

struct Tree {
  std::vector<double> node_min, node_max, node_size;
  std::vector<int64_t> left, right, leaf, leaf_items;
  std::vector<double> item_min, item_max;
  std::vector<std::vector<int64_t>> node_items;
  int64_t leaf_width = 3;

  phx_mc_bvh_tree_view view() const {
    return {static_cast<int64_t>(leaf.size()),
            static_cast<int64_t>(leaf_items.size()) / leaf_width,
            leaf_width,
            static_cast<int64_t>(item_min.size()) / 3,
            node_min.data(),
            node_max.data(),
            node_size.data(),
            left.data(),
            right.data(),
            leaf.data(),
            leaf_items.data(),
            item_min.data(),
            item_max.data()};
  }
};

// Median-split tree over the bounding boxes of simplices with `corners` vertices.
Tree build_tree(const std::vector<double>& vertices, const std::vector<int32_t>& simplices,
                int corners, int64_t leaf_width) {
  Tree tree;
  tree.leaf_width = leaf_width;
  const std::size_t count = simplices.size() / static_cast<std::size_t>(corners);
  for (std::size_t item = 0; item < count; ++item) {
    double lo[3] = {INFINITY, INFINITY, INFINITY};
    double hi[3] = {-INFINITY, -INFINITY, -INFINITY};
    for (int corner = 0; corner < corners; ++corner) {
      const double* v = &vertices[3 * static_cast<std::size_t>(
                                          simplices[item * static_cast<std::size_t>(corners) +
                                                    static_cast<std::size_t>(corner)])];
      for (int axis = 0; axis < 3; ++axis) {
        lo[axis] = std::min(lo[axis], v[axis]);
        hi[axis] = std::max(hi[axis], v[axis]);
      }
    }
    tree.item_min.insert(tree.item_min.end(), lo, lo + 3);
    tree.item_max.insert(tree.item_max.end(), hi, hi + 3);
  }
  const auto build = [&](auto&& self, std::vector<int64_t> items) -> int64_t {
    const int64_t node = static_cast<int64_t>(tree.leaf.size());
    tree.leaf.push_back(-1);
    tree.left.push_back(-1);
    tree.right.push_back(-1);
    tree.node_items.push_back(items);
    double lo[3] = {INFINITY, INFINITY, INFINITY};
    double hi[3] = {-INFINITY, -INFINITY, -INFINITY};
    for (const int64_t item : items) {
      for (int axis = 0; axis < 3; ++axis) {
        lo[axis] = std::min(lo[axis], tree.item_min[static_cast<std::size_t>(3 * item + axis)]);
        hi[axis] = std::max(hi[axis], tree.item_max[static_cast<std::size_t>(3 * item + axis)]);
      }
    }
    tree.node_min.insert(tree.node_min.end(), lo, lo + 3);
    tree.node_max.insert(tree.node_max.end(), hi, hi + 3);
    tree.node_size.push_back((hi[0] - lo[0]) + (hi[1] - lo[1]) + (hi[2] - lo[2]));
    if (static_cast<int64_t>(items.size()) <= tree.leaf_width) {
      tree.leaf[static_cast<std::size_t>(node)] =
          static_cast<int64_t>(tree.leaf_items.size()) / tree.leaf_width;
      for (int64_t slot = 0; slot < tree.leaf_width; ++slot) {
        tree.leaf_items.push_back(
            slot < static_cast<int64_t>(items.size()) ? items[static_cast<std::size_t>(slot)] : -1);
      }
      return node;
    }
    int axis = 0;
    for (int candidate = 1; candidate < 3; ++candidate) {
      if (hi[candidate] - lo[candidate] > hi[axis] - lo[axis]) axis = candidate;
    }
    std::sort(items.begin(), items.end(), [&](int64_t a, int64_t b) {
      return tree.item_min[static_cast<std::size_t>(3 * a + axis)] +
                 tree.item_max[static_cast<std::size_t>(3 * a + axis)] <
             tree.item_min[static_cast<std::size_t>(3 * b + axis)] +
                 tree.item_max[static_cast<std::size_t>(3 * b + axis)];
    });
    const auto half = static_cast<std::ptrdiff_t>(items.size() / 2);
    const int64_t l = self(self, std::vector<int64_t>(items.begin(), items.begin() + half));
    const int64_t r = self(self, std::vector<int64_t>(items.begin() + half, items.end()));
    tree.left[static_cast<std::size_t>(node)] = l;
    tree.right[static_cast<std::size_t>(node)] = r;
    return node;
  };
  std::vector<int64_t> items(count);
  for (std::size_t item = 0; item < count; ++item)
    items[item] = static_cast<int64_t>(item);
  build(build, items);
  return tree;
}

// A closed outward-oriented UV torus (R = 1, r = 0.4).
void torus(int around, std::vector<double>& vertices, std::vector<int32_t>& faces) {
  const int across = around / 2;
  for (int i = 0; i < around; ++i) {
    for (int j = 0; j < across; ++j) {
      const double u = 2.0 * kPi * i / around;
      const double w = 2.0 * kPi * j / across;
      const double ring = 1.0 + 0.4 * std::cos(w);
      vertices.insert(vertices.end(), {ring * std::cos(u), ring * std::sin(u), 0.4 * std::sin(w)});
    }
  }
  for (int i = 0; i < around; ++i) {
    for (int j = 0; j < across; ++j) {
      const int32_t a = i * across + j;
      const int32_t b = ((i + 1) % around) * across + j;
      const int32_t c = ((i + 1) % around) * across + (j + 1) % across;
      const int32_t d = i * across + (j + 1) % across;
      faces.insert(faces.end(), {a, b, c, a, c, d});
    }
  }
}

double torus_distance(const double* p) {
  const double ring = std::sqrt(p[0] * p[0] + p[1] * p[1]) - 1.0;
  return std::sqrt(ring * ring + p[2] * p[2]) - 0.4;
}

// Independent closest distance: minimum over the interior projection (Gram
// solve) and the clamped edge points.
double triangle_distance(const double* p, const double* a, const double* b, const double* c) {
  double u[3], v[3], w[3];
  for (int axis = 0; axis < 3; ++axis) {
    u[axis] = b[axis] - a[axis];
    v[axis] = c[axis] - a[axis];
    w[axis] = p[axis] - a[axis];
  }
  const auto dot = [](const double* x, const double* y) {
    return x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
  };
  const double uu = dot(u, u), uv = dot(u, v), vv = dot(v, v), wu = dot(w, u), wv = dot(w, v);
  const double det = uu * vv - uv * uv;
  const double s = (vv * wu - uv * wv) / det;
  const double t = (uu * wv - uv * wu) / det;
  double best = INFINITY;
  if (s >= 0.0 && t >= 0.0 && s + t <= 1.0) {
    double q[3];
    for (int axis = 0; axis < 3; ++axis)
      q[axis] = a[axis] + s * u[axis] + t * v[axis] - p[axis];
    best = dot(q, q);
  }
  const double* corners[3] = {a, b, c};
  for (int edge = 0; edge < 3; ++edge) {
    const double* start = corners[edge];
    const double* end = corners[(edge + 1) % 3];
    double d[3], o[3];
    for (int axis = 0; axis < 3; ++axis) {
      d[axis] = end[axis] - start[axis];
      o[axis] = p[axis] - start[axis];
    }
    const double along = std::clamp(dot(o, d) / dot(d, d), 0.0, 1.0);
    double q[3];
    for (int axis = 0; axis < 3; ++axis)
      q[axis] = start[axis] + along * d[axis] - p[axis];
    best = std::min(best, dot(q, q));
  }
  return best;
}

double solid_angle(const double* p, const double* x, const double* y, const double* z) {
  double a[3], b[3], c[3];
  for (int axis = 0; axis < 3; ++axis) {
    a[axis] = x[axis] - p[axis];
    b[axis] = y[axis] - p[axis];
    c[axis] = z[axis] - p[axis];
  }
  const auto dot = [](const double* s, const double* t) {
    return s[0] * t[0] + s[1] * t[1] + s[2] * t[2];
  };
  const double la = std::sqrt(dot(a, a)), lb = std::sqrt(dot(b, b)), lc = std::sqrt(dot(c, c));
  const double triple = a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) +
                        a[2] * (b[0] * c[1] - b[1] * c[0]);
  return 2.0 * std::atan2(triple, la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb);
}

const double* corner(const std::vector<double>& vertices, int32_t index) {
  return &vertices[3 * static_cast<std::size_t>(index)];
}

std::vector<double> random_points(std::size_t count, double extent, unsigned seed) {
  std::mt19937_64 random(seed);
  std::uniform_real_distribution<double> position(-extent, extent);
  std::vector<double> points(3 * count);
  for (double& value : points)
    value = position(random);
  return points;
}

template <class Query, class... T>
void check_query_workers(Query query, std::vector<T>&... serial) {
  // Use distinct initial values so an unwritten output cannot compare equal.
  auto trial = std::tuple{std::vector<T>(serial.size(), T{42})...};
  std::apply(
      [&](auto&... output) {
        for (const int32_t workers : {0, -1}) {
          PHX_CHECK(query(workers, output...) == PHX_MC_INVALID_ARGUMENT);
          PHX_CHECK(
              (std::all_of(output.begin(), output.end(), [](auto value) { return value == 42; }) &&
               ...));
        }
        PHX_CHECK(query(1, serial...) == PHX_MC_OK);
        for (const int32_t workers : {2, 3, 4, 8}) {
          (std::fill(output.begin(), output.end(), T{42}), ...);
          PHX_CHECK(query(workers, output...) == PHX_MC_OK);
          PHX_CHECK(
              ((std::memcmp(serial.data(), output.data(), serial.size() * sizeof(T)) == 0) && ...));
        }
      },
      trial);
}

void test_nearest_matches_brute_force() {
  std::vector<double> vertices;
  std::vector<int32_t> faces;
  torus(24, vertices, faces);
  const Tree tree = build_tree(vertices, faces, 3, 3);
  const phx_mc_bvh_tree_view view = tree.view();
  const std::size_t count = 200;
  const std::vector<double> points = random_points(count, 1.6, 7);
  const int32_t k = 3;
  std::vector<int32_t> found(count * k);
  std::vector<double> squared(count * k), closest(count * k * 3);
  std::vector<int8_t> features(count * k);
  PHX_CHECK(phx_mc_bvh_query_nearest_triangles(
                &view, static_cast<int64_t>(vertices.size() / 3), vertices.data(), faces.data(),
                static_cast<int64_t>(count), points.data(), k, found.data(), squared.data(),
                closest.data(), features.data(), 1) == PHX_MC_OK);
  const std::size_t face_count = faces.size() / 3;
  for (std::size_t query = 0; query < count; ++query) {
    std::vector<std::pair<double, int32_t>> ranked;
    ranked.reserve(face_count);
    for (std::size_t face = 0; face < face_count; ++face) {
      ranked.emplace_back(triangle_distance(&points[3 * query], corner(vertices, faces[3 * face]),
                                            corner(vertices, faces[3 * face + 1]),
                                            corner(vertices, faces[3 * face + 2])),
                          static_cast<int32_t>(face));
    }
    std::sort(ranked.begin(), ranked.end());
    for (int32_t slot = 0; slot < k; ++slot) {
      const std::size_t entry = query * k + static_cast<std::size_t>(slot);
      PHX_CHECK_NEAR(squared[entry], ranked[static_cast<std::size_t>(slot)].first, 1.0e-12);
      PHX_CHECK(features[entry] >= 0 && features[entry] < PHX_MC_BVH_FEATURE_COUNT);
      double offset = 0.0;
      for (int axis = 0; axis < 3; ++axis) {
        const double d = closest[3 * entry + static_cast<std::size_t>(axis)] -
                         points[3 * query + static_cast<std::size_t>(axis)];
        offset += d * d;
      }
      PHX_CHECK_NEAR(offset, squared[entry], 1.0e-12);
    }
    PHX_CHECK(squared[query * k] <= squared[query * k + 1]);
  }
}

void test_nearest_ties_and_padding() {
  // Two copies of one triangle: exact ties order by index; k beyond the item
  // count pads with -1 and +inf.
  const std::vector<double> vertices = {0, 0, 0, 1, 0, 0, 0, 1, 0};
  const std::vector<int32_t> faces = {0, 1, 2, 0, 1, 2};
  const Tree tree = build_tree(vertices, faces, 3, 1);
  phx_mc_bvh_tree_view view = tree.view();
  view.node_size = nullptr;  // Point-query input does not need pair ordering.
  const double samples[][3] = {{0.25, 0.25, 2.0}, {NAN, 0.0, 0.0}, {0.75, 0.75, -1.0}};
  std::vector<double> points(3 * kParallelQueryCount);
  for (std::size_t row = 0; row < kParallelQueryCount; ++row) {
    std::copy_n(samples[row % 3], 3, &points[3 * row]);
  }
  constexpr int32_t k = 3;
  std::vector<int32_t> found(kParallelQueryCount * k);
  std::vector<double> squared(kParallelQueryCount * k), closest(kParallelQueryCount * k * 3);
  std::vector<int8_t> features(kParallelQueryCount * k);
  check_query_workers(
      [&](int32_t workers, auto&... output) {
        return phx_mc_bvh_query_nearest_triangles(&view, 3, vertices.data(), faces.data(),
                                                  static_cast<int64_t>(kParallelQueryCount),
                                                  points.data(), k, output.data()..., workers);
      },
      found, squared, closest, features);
  for (std::size_t row = 0; row < kParallelQueryCount; ++row) {
    const std::size_t entry = row * k;
    if (row % 3 != 1) {
      const double distance = row % 3 == 0 ? 4.0 : 1.125;
      const int8_t feature = row % 3 == 0 ? 0 : 2;
      PHX_CHECK(found[entry] == 0 && found[entry + 1] == 1);
      PHX_CHECK(squared[entry] == distance && squared[entry + 1] == distance);
      PHX_CHECK(features[entry] == feature && features[entry + 1] == feature);
    }
    for (std::size_t slot = row % 3 == 1 ? 0 : 2; slot < k; ++slot) {
      const std::size_t padded = entry + slot;
      PHX_CHECK(found[padded] == -1 && features[padded] == -1);
      PHX_CHECK(squared[padded] == std::numeric_limits<double>::infinity());
      PHX_CHECK(std::isnan(closest[3 * padded]) && std::isnan(closest[3 * padded + 1]) &&
                std::isnan(closest[3 * padded + 2]));
    }
  }
  // Corner and edge features: beyond corner b, beside edge (a, b).
  const double beyond[6] = {2.0, -1.0, 0.0, 0.5, -1.0, 0.0};
  PHX_CHECK(phx_mc_bvh_query_nearest_triangles(&view, 3, vertices.data(), faces.data(), 2, beyond,
                                               1, found.data(), squared.data(), closest.data(),
                                               features.data(), 1) == PHX_MC_OK);
  PHX_CHECK(features[0] == 5 && features[1] == 1);
  PHX_CHECK(phx_mc_bvh_query_nearest_triangles(
                &view, 3, vertices.data(), faces.data(), 1, samples[0], 0, found.data(),
                squared.data(), closest.data(), features.data(), 1) == PHX_MC_INVALID_ARGUMENT);
  const std::vector<int32_t> bad_faces = {0, 1, 3, 0, 1, 2};
  PHX_CHECK(phx_mc_bvh_query_nearest_triangles(
                &view, 3, vertices.data(), bad_faces.data(), 1, samples[0], 1, found.data(),
                squared.data(), closest.data(), features.data(), 1) == PHX_MC_INVALID_ARGUMENT);
}

// Angle-weighted pseudonormals per (face, feature), the table of the Python owner.
std::vector<double> feature_normals(const std::vector<double>& vertices,
                                    const std::vector<int32_t>& faces) {
  const std::size_t face_count = faces.size() / 3;
  std::vector<double> unit(3 * face_count), vertex(vertices.size(), 0.0);
  std::map<std::pair<int32_t, int32_t>, std::vector<double>> edge;
  for (std::size_t face = 0; face < face_count; ++face) {
    const double* p[3] = {corner(vertices, faces[3 * face]), corner(vertices, faces[3 * face + 1]),
                          corner(vertices, faces[3 * face + 2])};
    double u[3], v[3], n[3];
    for (int axis = 0; axis < 3; ++axis) {
      u[axis] = p[1][axis] - p[0][axis];
      v[axis] = p[2][axis] - p[0][axis];
    }
    n[0] = u[1] * v[2] - u[2] * v[1];
    n[1] = u[2] * v[0] - u[0] * v[2];
    n[2] = u[0] * v[1] - u[1] * v[0];
    const double length = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    for (int axis = 0; axis < 3; ++axis)
      unit[3 * face + static_cast<std::size_t>(axis)] = n[axis] / length;
    for (int k = 0; k < 3; ++k) {
      const double* o = p[k];
      const double* x = p[(k + 1) % 3];
      const double* y = p[(k + 2) % 3];
      double e[3], f[3];
      for (int axis = 0; axis < 3; ++axis) {
        e[axis] = x[axis] - o[axis];
        f[axis] = y[axis] - o[axis];
      }
      const double angle =
          std::acos(std::clamp((e[0] * f[0] + e[1] * f[1] + e[2] * f[2]) /
                                   std::sqrt((e[0] * e[0] + e[1] * e[1] + e[2] * e[2]) *
                                             (f[0] * f[0] + f[1] * f[1] + f[2] * f[2])),
                               -1.0, 1.0));
      for (int axis = 0; axis < 3; ++axis) {
        vertex[3 * static_cast<std::size_t>(faces[3 * face + static_cast<std::size_t>(k)]) +
               static_cast<std::size_t>(axis)] +=
            angle * unit[3 * face + static_cast<std::size_t>(axis)];
      }
      const int32_t s = faces[3 * face + static_cast<std::size_t>(k)];
      const int32_t t = faces[3 * face + static_cast<std::size_t>((k + 1) % 3)];
      auto& sum = edge[{std::min(s, t), std::max(s, t)}];
      sum.resize(3, 0.0);
      for (int axis = 0; axis < 3; ++axis)
        sum[static_cast<std::size_t>(axis)] += unit[3 * face + static_cast<std::size_t>(axis)];
    }
  }
  std::vector<double> table;
  for (std::size_t face = 0; face < face_count; ++face) {
    table.insert(table.end(), &unit[3 * face], &unit[3 * face] + 3);
    for (int k = 0; k < 3; ++k) {
      const int32_t s = faces[3 * face + static_cast<std::size_t>(k)];
      const int32_t t = faces[3 * face + static_cast<std::size_t>((k + 1) % 3)];
      const auto& sum = edge[{std::min(s, t), std::max(s, t)}];
      table.insert(table.end(), sum.begin(), sum.end());
    }
    for (int k = 0; k < 3; ++k) {
      const double* n =
          &vertex[3 * static_cast<std::size_t>(faces[3 * face + static_cast<std::size_t>(k)])];
      table.insert(table.end(), n, n + 3);
    }
  }
  return table;
}

void test_signed_distance_sign() {
  std::vector<double> vertices;
  std::vector<int32_t> faces;
  torus(48, vertices, faces);
  const Tree tree = build_tree(vertices, faces, 3, 4);
  const phx_mc_bvh_tree_view view = tree.view();
  const std::vector<double> normals = feature_normals(vertices, faces);
  const std::size_t count = kParallelQueryCount;
  std::vector<double> points = random_points(count, 1.5, 11);
  points.back() = NAN;
  std::vector<double> distance(count), closest(3 * count);
  std::vector<int32_t> found(count);
  check_query_workers(
      [&](int32_t workers, auto&... output) {
        return phx_mc_bvh_query_signed_distance(
            &view, static_cast<int64_t>(vertices.size() / 3), vertices.data(), faces.data(),
            normals.data(), static_cast<int64_t>(count), points.data(), output.data()..., workers);
      },
      distance, found, closest);
  int mismatched = 0;
  for (std::size_t query = 0; query + 1 < count; ++query) {
    const double truth = torus_distance(&points[3 * query]);
    // The chord error of this torus stays below 0.02.
    if (std::fabs(truth) > 0.02 && (truth < 0.0) != (distance[query] < 0.0)) ++mismatched;
    PHX_CHECK(found[query] >= 0);
  }
  PHX_CHECK(mismatched == 0);
  PHX_CHECK(std::isnan(distance.back()) && found.back() == -1 && std::isnan(closest.back()));
}

// Oriented boundary chain of every node's patch as (offsets, edges).
void closing_fans(const Tree& tree, const std::vector<int32_t>& faces,
                  std::vector<int64_t>& offsets, std::vector<int32_t>& edges) {
  offsets.assign(1, 0);
  for (const auto& items : tree.node_items) {
    std::map<std::pair<int32_t, int32_t>, int> net;
    for (const int64_t item : items) {
      for (int k = 0; k < 3; ++k) {
        const int32_t s = faces[static_cast<std::size_t>(3 * item + k)];
        const int32_t t = faces[static_cast<std::size_t>(3 * item + (k + 1) % 3)];
        net[{std::min(s, t), std::max(s, t)}] += s < t ? 1 : -1;
      }
    }
    for (const auto& [edge, multiplicity] : net) {
      for (int copy = 0; copy < std::abs(multiplicity); ++copy) {
        if (multiplicity > 0) {
          edges.insert(edges.end(), {edge.first, edge.second});
        } else {
          edges.insert(edges.end(), {edge.second, edge.first});
        }
      }
    }
    offsets.push_back(static_cast<int64_t>(edges.size() / 2));
  }
}

void test_winding_routes() {
  std::vector<double> vertices;
  std::vector<int32_t> faces;
  torus(24, vertices, faces);
  // An open patch too: the exact route is exact for open surfaces as well.
  for (const std::size_t kept : {faces.size(), faces.size() / 2 + 9}) {
    std::vector<int32_t> surface(faces.begin(), faces.begin() + static_cast<std::ptrdiff_t>(kept));
    const Tree tree = build_tree(vertices, surface, 3, 3);
    const phx_mc_bvh_tree_view view = tree.view();
    std::vector<int64_t> offsets;
    std::vector<int32_t> edges;
    closing_fans(tree, surface, offsets, edges);
    const std::size_t count = kParallelQueryCount;
    const std::vector<double> points = random_points(count, 1.5, 5);
    std::vector<double> exact(count);
    check_query_workers(
        [&](int32_t workers, auto&... output) {
          return phx_mc_bvh_query_winding(&view, static_cast<int64_t>(vertices.size() / 3),
                                          vertices.data(), surface.data(), PHX_MC_WINDING_EXACT,
                                          offsets.data(), static_cast<int64_t>(edges.size() / 2),
                                          edges.data(), nullptr, 0.0, static_cast<int64_t>(count),
                                          points.data(), output.data()..., workers);
        },
        exact);
    for (std::size_t query = 0; query < 150; ++query) {
      double reference = 0.0;
      for (std::size_t face = 0; face < surface.size() / 3; ++face) {
        reference += solid_angle(&points[3 * query], corner(vertices, surface[3 * face]),
                                 corner(vertices, surface[3 * face + 1]),
                                 corner(vertices, surface[3 * face + 2]));
      }
      PHX_CHECK_NEAR(exact[query], reference / (4.0 * kPi), 1.0e-10);
    }
  }
  // FAST_DIPOLE: dipoles never used (huge opening angle) reproduce the exact
  // sum; at beta = 2 the sign agrees away from the surface.
  const Tree tree = build_tree(vertices, faces, 3, 3);
  const phx_mc_bvh_tree_view view = tree.view();
  std::vector<double> dipoles;
  for (std::size_t node = 0; node < tree.node_items.size(); ++node) {
    double normal[3] = {0, 0, 0}, center[3] = {0, 0, 0}, area = 0.0;
    for (const int64_t item : tree.node_items[node]) {
      const double* p[3] = {corner(vertices, faces[static_cast<std::size_t>(3 * item)]),
                            corner(vertices, faces[static_cast<std::size_t>(3 * item + 1)]),
                            corner(vertices, faces[static_cast<std::size_t>(3 * item + 2)])};
      double u[3], v[3], n[3];
      for (int axis = 0; axis < 3; ++axis) {
        u[axis] = p[1][axis] - p[0][axis];
        v[axis] = p[2][axis] - p[0][axis];
      }
      n[0] = 0.5 * (u[1] * v[2] - u[2] * v[1]);
      n[1] = 0.5 * (u[2] * v[0] - u[0] * v[2]);
      n[2] = 0.5 * (u[0] * v[1] - u[1] * v[0]);
      const double a = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
      area += a;
      for (int axis = 0; axis < 3; ++axis) {
        normal[axis] += n[axis];
        center[axis] += a * (p[0][axis] + p[1][axis] + p[2][axis]) / 3.0;
      }
    }
    double reach = 0.0;
    for (int axis = 0; axis < 3; ++axis) {
      center[axis] /= area;
      const double r = std::max(
          std::fabs(tree.node_max[3 * node + static_cast<std::size_t>(axis)] - center[axis]),
          std::fabs(center[axis] - tree.node_min[3 * node + static_cast<std::size_t>(axis)]));
      reach += r * r;
    }
    dipoles.insert(dipoles.end(), {normal[0], normal[1], normal[2], center[0], center[1], center[2],
                                   std::sqrt(reach)});
  }
  const std::size_t count = kParallelQueryCount;
  const std::vector<double> points = random_points(count, 1.5, 9);
  std::vector<double> opened(400), fast(count);
  const int64_t vertex_count = static_cast<int64_t>(vertices.size() / 3);
  PHX_CHECK(phx_mc_bvh_query_winding(&view, vertex_count, vertices.data(), faces.data(),
                                     PHX_MC_WINDING_FAST_DIPOLE, nullptr, 0, nullptr,
                                     dipoles.data(), 1.0e9, static_cast<int64_t>(opened.size()),
                                     points.data(), opened.data(), 1) == PHX_MC_OK);
  check_query_workers(
      [&](int32_t workers, auto&... output) {
        return phx_mc_bvh_query_winding(&view, vertex_count, vertices.data(), faces.data(),
                                        PHX_MC_WINDING_FAST_DIPOLE, nullptr, 0, nullptr,
                                        dipoles.data(), 2.0, static_cast<int64_t>(count),
                                        points.data(), output.data()..., workers);
      },
      fast);
  int mismatched = 0;
  for (std::size_t query = 0; query < opened.size(); ++query) {
    double reference = 0.0;
    for (std::size_t face = 0; face < faces.size() / 3; ++face) {
      reference +=
          solid_angle(&points[3 * query], corner(vertices, faces[3 * face]),
                      corner(vertices, faces[3 * face + 1]), corner(vertices, faces[3 * face + 2]));
    }
    PHX_CHECK_NEAR(opened[query], reference / (4.0 * kPi), 1.0e-10);
    const double truth = torus_distance(&points[3 * query]);
    if (std::fabs(truth) > 0.05 && (fast[query] > 0.5) != (truth < 0.0)) ++mismatched;
  }
  PHX_CHECK(mismatched == 0);
  PHX_CHECK(phx_mc_bvh_query_winding(&view, vertex_count, vertices.data(), faces.data(), 2, nullptr,
                                     0, nullptr, dipoles.data(), 2.0, 1, points.data(), fast.data(),
                                     1) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(phx_mc_bvh_query_winding(&view, vertex_count, vertices.data(), faces.data(),
                                     PHX_MC_WINDING_FAST_DIPOLE, nullptr, 0, nullptr,
                                     dipoles.data(), 0.0, 1, points.data(), fast.data(),
                                     1) == PHX_MC_INVALID_ARGUMENT);
}

// Barycentric reference coordinates of a point in one tetrahedron by Cramer's rule.
std::vector<double> reference_of(const std::vector<double>& vertices, const int32_t* cell,
                                 const double* point) {
  const double* o = corner(vertices, cell[0]);
  double e[3][3], q[3];
  for (int column = 0; column < 3; ++column) {
    for (int axis = 0; axis < 3; ++axis)
      e[column][axis] = corner(vertices, cell[column + 1])[axis] - o[axis];
  }
  for (int axis = 0; axis < 3; ++axis)
    q[axis] = point[axis] - o[axis];
  const auto det = [](const double* a, const double* b, const double* c) {
    return a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) +
           a[2] * (b[0] * c[1] - b[1] * c[0]);
  };
  const double d = det(e[0], e[1], e[2]);
  return {det(q, e[1], e[2]) / d, det(e[0], q, e[2]) / d, det(e[0], e[1], q) / d};
}

void test_tetrahedron_locate() {
  // A 3 x 3 x 3 grid of unit cubes, six positive tetrahedra per cube.
  const int n = 3;
  std::vector<double> vertices;
  for (int i = 0; i <= n; ++i) {
    for (int j = 0; j <= n; ++j) {
      for (int k = 0; k <= n; ++k)
        vertices.insert(vertices.end(), {double(i), double(j), double(k)});
    }
  }
  const auto id = [&](int i, int j, int k) {
    return static_cast<int32_t>((i * (n + 1) + j) * (n + 1) + k);
  };
  std::vector<int32_t> cells;
  const int paths[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      for (int k = 0; k < n; ++k) {
        for (const auto& path : paths) {
          int at[3] = {i, j, k};
          std::vector<int32_t> cell = {id(at[0], at[1], at[2])};
          for (const int axis : path) {
            ++at[axis];
            cell.push_back(id(at[0], at[1], at[2]));
          }
          // Orient positively.
          const double* o = corner(vertices, cell[0]);
          double e[3][3];
          for (int c = 0; c < 3; ++c) {
            for (int axis = 0; axis < 3; ++axis)
              e[c][axis] = corner(vertices, cell[static_cast<std::size_t>(c + 1)])[axis] - o[axis];
          }
          const double volume = e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1]) -
                                e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0]) +
                                e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0]);
          if (volume < 0.0) std::swap(cell[2], cell[3]);
          cells.insert(cells.end(), cell.begin(), cell.end());
        }
      }
    }
  }
  Tree tree = build_tree(vertices, cells, 4, 4);
  const phx_mc_bvh_tree_view view = tree.view();
  std::vector<double> points = random_points(kParallelQueryCount - 3, 1.6, 13);
  for (double& value : points)
    value += 1.5;
  // A shared vertex, a shared face point, and a nonfinite point.
  points.insert(points.end(), {1.0, 1.0, 1.0, 0.5, 0.5, 0.5, NAN, 0.0, 0.0});
  const std::size_t count = points.size() / 3;
  const int32_t capacity = 2;
  const double tolerance = 1.0e-12;
  std::vector<int32_t> found(count), status(count), containing(count), candidates(count * capacity);
  std::vector<double> reference(3 * count), residual(count), condition(count),
      candidate_reference(3 * count * capacity);
  const int64_t vertex_count = static_cast<int64_t>(vertices.size() / 3);
  phx_mc_affine_tet_locator* handle = nullptr;
  const int32_t prepared = phx_mc_affine_tet_locator_prepare(&view, vertex_count, vertices.data(),
                                                             cells.data(), tolerance, &handle);
  PHX_CHECK(prepared == PHX_MC_OK);
  if (prepared != PHX_MC_OK) return;
  const Locator locator(handle, phx_mc_affine_tet_locator_free);
  // Node bounds and links may be discarded after packing, unlike item banks.
  std::fill(tree.node_min.begin(), tree.node_min.end(), INFINITY);
  std::fill(tree.left.begin(), tree.left.end(), -1);
  const auto locate = [&](const uint8_t* mask, int32_t workers, auto&... output) {
    return phx_mc_affine_tet_locator_query(locator.get(), mask, static_cast<int64_t>(count),
                                           points.data(), capacity, output.data()..., workers);
  };
  check_query_workers(
      [&](int32_t workers, auto&... output) { return locate(nullptr, workers, output...); }, found,
      reference, residual, condition, status, containing, candidates, candidate_reference);
  const std::size_t cell_count = cells.size() / 4;
  // Keep the brute-force reference bounded, including the two shared-boundary points.
  constexpr std::size_t random_reference_count = 300;
  for (std::size_t sample = 0; sample < random_reference_count + 2; ++sample) {
    const std::size_t query =
        sample < random_reference_count ? sample : count - 3 + (sample - random_reference_count);
    std::vector<int32_t> containing_cells;
    for (std::size_t cell = 0; cell < cell_count; ++cell) {
      const std::vector<double> r = reference_of(vertices, &cells[4 * cell], &points[3 * query]);
      if (r[0] >= -tolerance && r[1] >= -tolerance && r[2] >= -tolerance &&
          r[0] + r[1] + r[2] <= 1.0 + tolerance) {
        containing_cells.push_back(static_cast<int32_t>(cell));
      }
    }
    PHX_CHECK(containing[query] == static_cast<int32_t>(containing_cells.size()));
    if (containing_cells.empty()) {
      PHX_CHECK(found[query] == -1 && status[query] == PHX_MC_LOCATE_OUTSIDE);
      continue;
    }
    PHX_CHECK(found[query] == containing_cells.front());
    PHX_CHECK(status[query] == PHX_MC_LOCATE_LOCATED);
    PHX_CHECK(residual[query] < 1.0e-12);
    PHX_CHECK(condition[query] >= 1.0 && std::isfinite(condition[query]));
    for (int32_t slot = 0; slot < capacity; ++slot) {
      const std::size_t entry = query * capacity + static_cast<std::size_t>(slot);
      PHX_CHECK(candidates[entry] == (static_cast<std::size_t>(slot) < containing_cells.size()
                                          ? containing_cells[static_cast<std::size_t>(slot)]
                                          : -1));
    }
  }
  PHX_CHECK(containing[count - 3] == 24);  // the interior grid vertex lies in 24 cells
  PHX_CHECK(status[count - 1] == PHX_MC_LOCATE_NONFINITE && found[count - 1] == -1);
  // Masking the lowest containing cell selects the next one.
  std::vector<uint8_t> mask(cell_count, 1);
  const int32_t first = found[count - 2];
  PHX_CHECK(first >= 0 && static_cast<std::size_t>(first) < mask.size());
  if (first >= 0 && static_cast<std::size_t>(first) < mask.size()) {
    mask[static_cast<std::size_t>(first)] = 0;
    const int32_t second = candidates[(count - 2) * capacity + 1];
    PHX_CHECK(locate(mask.data(), 4, found, reference, residual, condition, status, containing,
                     candidates, candidate_reference) == PHX_MC_OK);
    PHX_CHECK(found[count - 2] == second);
  }
  // A flattened cell is degenerate, not outside.
  std::vector<double> flat = {0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0};
  const std::vector<int32_t> flat_cell = {0, 1, 2, 3};
  const Tree flat_tree = build_tree(flat, flat_cell, 4, 1);
  const phx_mc_bvh_tree_view flat_view = flat_tree.view();
  phx_mc_affine_tet_locator* flat_handle = nullptr;
  const int32_t flat_prepared = phx_mc_affine_tet_locator_prepare(
      &flat_view, 4, flat.data(), flat_cell.data(), 0.0, &flat_handle);
  PHX_CHECK(flat_prepared == PHX_MC_OK);
  if (flat_prepared != PHX_MC_OK) return;
  const Locator flat_locator(flat_handle, phx_mc_affine_tet_locator_free);
  const double inside[3] = {0.2, 0.2, 0.0};
  PHX_CHECK(phx_mc_affine_tet_locator_query(flat_locator.get(), nullptr, 1, inside, 1, found.data(),
                                            reference.data(), residual.data(), condition.data(),
                                            status.data(), containing.data(), candidates.data(),
                                            candidate_reference.data(), 1) == PHX_MC_OK);
  PHX_CHECK(status[0] == PHX_MC_LOCATE_DEGENERATE_CELL && found[0] == -1);
  phx_mc_affine_tet_locator* rejected = nullptr;
  PHX_CHECK(phx_mc_affine_tet_locator_prepare(&flat_view, 4, flat.data(), flat_cell.data(), -1.0,
                                              &rejected) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(rejected == nullptr);
}

void test_tetrahedron_locate_refuses_malformed_input_without_writes() {
  const std::vector<double> vertices{0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1};
  const std::vector<int32_t> cells{0, 1, 2, 3, 1, 2, 3, 4};
  Tree tree = build_tree(vertices, cells, 4, 1);
  const auto valid = tree.view();
  const auto check_invalid = [&](const phx_mc_bvh_tree_view& view,
                                 const std::vector<int32_t>& rows) {
    phx_mc_affine_tet_locator* locator = nullptr;
    PHX_CHECK(phx_mc_affine_tet_locator_prepare(&view, 5, vertices.data(), rows.data(), 0.0,
                                                &locator) == PHX_MC_INVALID_ARGUMENT);
    PHX_CHECK(locator == nullptr);
  };
  auto bad_cells = cells;
  for (int32_t invalid : {-1, 5}) {
    bad_cells.back() = invalid;
    check_invalid(valid, bad_cells);
  }
  const int64_t left = tree.left[0];
  tree.left[0] = 0;  // the root refers to itself
  check_invalid(valid, cells);
  tree.left[0] = left;
  tree.right[0] = left;  // two edges reach the same leaf
  check_invalid(valid, cells);
}

void test_tetrahedron_locate_handles_empty_tree_item_banks() {
  const double lower[]{0, 0, 0}, upper[]{1, 1, 1};
  const int64_t absent = -1, leaf = 0;
  const phx_mc_bvh_tree_view view{1,       1,       1,     0,       lower,   upper,  nullptr,
                                  &absent, &absent, &leaf, &absent, nullptr, nullptr};
  phx_mc_affine_tet_locator* handle = nullptr;
  const int32_t prepared =
      phx_mc_affine_tet_locator_prepare(&view, 0, nullptr, nullptr, 0.0, &handle);
  PHX_CHECK(prepared == PHX_MC_OK);
  if (prepared != PHX_MC_OK) return;
  const Locator locator(handle, phx_mc_affine_tet_locator_free);
  const double points[]{0.2, 0.2, 0.2, NAN, 0.0, 0.0};
  int32_t found[2], status[2], containing[2], candidates[2];
  double reference[6], residual[2], condition[2], candidate_reference[6];
  const int32_t result = phx_mc_affine_tet_locator_query(
      locator.get(), nullptr, 2, points, 1, found, reference, residual, condition, status,
      containing, candidates, candidate_reference, 1);
  PHX_CHECK(result == PHX_MC_OK);
  if (result != PHX_MC_OK) return;
  PHX_CHECK(status[0] == PHX_MC_LOCATE_OUTSIDE);
  PHX_CHECK(status[1] == PHX_MC_LOCATE_NONFINITE);
  PHX_CHECK(found[0] == -1 && found[1] == -1 && containing[0] == 0 && containing[1] == 0);
}

void test_ray_queries() {
  // 1. Torus closest-hit parity against brute force + parallel worker determinism.
  std::vector<double> vertices;
  std::vector<int32_t> faces;
  torus(20, vertices, faces);
  const Tree tree = build_tree(vertices, faces, 3, 4);
  const phx_mc_bvh_tree_view view = tree.view();
  const int64_t vertex_count = static_cast<int64_t>(vertices.size() / 3);
  const std::size_t face_count = faces.size() / 3;

  const std::size_t count = kParallelQueryCount;
  std::vector<double> origins = random_points(count, 2.5, 19);
  std::vector<double> targets = random_points(count, 0.8, 23);
  std::vector<double> directions(3 * count);
  for (std::size_t idx = 0; idx < 3 * count; ++idx)
    directions[idx] = targets[idx] - origins[idx];
  // Inject edge cases in the last 3 rows: nonfinite origin, zero direction, -inf max_distance.
  origins[3 * (count - 3)] = NAN;
  directions[3 * (count - 2) + 0] = 0.0;
  directions[3 * (count - 2) + 1] = 0.0;
  directions[3 * (count - 2) + 2] = 0.0;
  std::vector<double> max_distances(count, INFINITY);
  max_distances[count - 1] = -INFINITY;

  std::vector<int32_t> triangles(count), entities(count), tie_count(count), steps(count),
      tests(count), status(count);
  std::vector<double> distances(count), points(3 * count), barycentric(3 * count),
      normals(3 * count), uniqueness_margin(count);
  std::vector<uint8_t> front_facing(count);

  check_query_workers(
      [&](int32_t workers, auto&... output) {
        return phx_mc_bvh_query_rays(&view, vertex_count, vertices.data(), faces.data(), nullptr,
                                     static_cast<int64_t>(count), origins.data(), directions.data(),
                                     max_distances.data(), 0, 64, 0, 1.0e-12, 1.0e-10, 1.0e-9,
                                     1.0e-9, output.data()..., workers);
      },
      triangles, entities, distances, points, barycentric, normals, front_facing, tie_count,
      uniqueness_margin, steps, tests, status);

  PHX_CHECK(status[count - 3] == PHX_MC_RAY_NONFINITE_INPUT);
  PHX_CHECK(status[count - 2] == PHX_MC_RAY_DEGENERATE_DIRECTION);
  PHX_CHECK(status[count - 1] == PHX_MC_RAY_NONFINITE_INPUT);

  for (std::size_t q = 0; q < 200; ++q) {
    const double* o = &origins[3 * q];
    const double* d = &directions[3 * q];
    const double dn = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    const double ud[3] = {d[0] / dn, d[1] / dn, d[2] / dn};
    double best_t = INFINITY;
    int32_t best_f = -1;
    for (std::size_t f = 0; f < face_count; ++f) {
      const double* v0 = corner(vertices, faces[3 * f]);
      const double* v1 = corner(vertices, faces[3 * f + 1]);
      const double* v2 = corner(vertices, faces[3 * f + 2]);
      double e1[3], e2[3], rel[3], p[3], qv[3];
      for (int a = 0; a < 3; ++a) {
        e1[a] = v1[a] - v0[a];
        e2[a] = v2[a] - v0[a];
        rel[a] = o[a] - v0[a];
      }
      p[0] = ud[1] * e2[2] - ud[2] * e2[1];
      p[1] = ud[2] * e2[0] - ud[0] * e2[2];
      p[2] = ud[0] * e2[1] - ud[1] * e2[0];
      const double det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];
      const double e1n2 = e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2];
      const double e2n2 = e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2];
      if (!(std::abs(det) > 1.0e-12 * std::sqrt(e1n2 * e2n2))) continue;
      const double u = (rel[0] * p[0] + rel[1] * p[1] + rel[2] * p[2]) / det;
      qv[0] = rel[1] * e1[2] - rel[2] * e1[1];
      qv[1] = rel[2] * e1[0] - rel[0] * e1[2];
      qv[2] = rel[0] * e1[1] - rel[1] * e1[0];
      const double v = (ud[0] * qv[0] + ud[1] * qv[1] + ud[2] * qv[2]) / det;
      const double t = (e2[0] * qv[0] + e2[1] * qv[1] + e2[2] * qv[2]) / det;
      if (u >= -1.0e-10 && v >= -1.0e-10 && u + v <= 1.0 + 1.0e-10 && t > 1.0e-9 && t < best_t) {
        best_t = t;
        best_f = static_cast<int32_t>(f);
      }
    }
    if (best_f < 0) {
      PHX_CHECK(status[q] == PHX_MC_RAY_MISS);
    } else if (status[q] == PHX_MC_RAY_SUCCESS) {
      PHX_CHECK_NEAR(distances[q], best_t, 1.0e-9);
      PHX_CHECK(triangles[q] >= 0);
      PHX_CHECK(tests[q] <= static_cast<int32_t>(face_count));
      PHX_CHECK(steps[q] >= 1);
    }
  }

  // 2. any_hit early exit on torus.
  std::vector<int32_t> any_tri(200), any_ent(200), any_tie(200), any_steps(200), any_tests(200),
      any_status(200);
  std::vector<double> any_dist(200), any_pts(600), any_bary(600), any_norm(600), any_margin(200);
  std::vector<uint8_t> any_front(200);
  PHX_CHECK(phx_mc_bvh_query_rays(
                &view, vertex_count, vertices.data(), faces.data(), nullptr, 200, origins.data(),
                directions.data(), nullptr, 1, 64, 0, 1.0e-12, 1.0e-10, 1.0e-9, 1.0e-9,
                any_tri.data(), any_ent.data(), any_dist.data(), any_pts.data(), any_bary.data(),
                any_norm.data(), any_front.data(), any_tie.data(), any_margin.data(),
                any_steps.data(), any_tests.data(), any_status.data(), 2) == PHX_MC_OK);
  for (std::size_t q = 0; q < 200; ++q) {
    if (status[q] == PHX_MC_RAY_SUCCESS) {
      PHX_CHECK(any_status[q] == PHX_MC_RAY_SUCCESS);
      PHX_CHECK(any_dist[q] >= distances[q] - 1.0e-9);
      PHX_CHECK(any_tests[q] <= tests[q]);
    } else if (status[q] == PHX_MC_RAY_MISS) {
      PHX_CHECK(any_status[q] == PHX_MC_RAY_MISS);
    }
  }

  // 3. Coplanar shared-edge tie, grazing ray, ray starting on triangle plane, and stack/step caps.
  const std::vector<double> quad_v = {-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0};
  const std::vector<int32_t> quad_f = {0, 1, 2, 0, 2, 3};
  const Tree quad_tree = build_tree(quad_v, quad_f, 3, 1);
  const phx_mc_bvh_tree_view quad_view = quad_tree.view();
  const int32_t same_ent[2] = {7, 7};
  const int32_t diff_ent[2] = {7, 8};
  const double tie_orig[9] = {0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0};
  const double tie_dir[9] = {0.0, 0.0, -1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0};
  int32_t qt[3], qe[3], qtie[3], qst[3], qtt[3], qs[3];
  double qd[3], qp[9], qb[9], qn[9], qm[3];
  uint8_t qf[3];
  PHX_CHECK(phx_mc_bvh_query_rays(&quad_view, 4, quad_v.data(), quad_f.data(), same_ent, 3,
                                  tie_orig, tie_dir, nullptr, 0, 16, 0, 1.0e-12, 1.0e-10, 1.0e-9,
                                  1.0e-9, qt, qe, qd, qp, qb, qn, qf, qtie, qm, qst, qtt, qs,
                                  1) == PHX_MC_OK);
  PHX_CHECK(qs[0] == PHX_MC_RAY_SUCCESS && qtie[0] == 2 && qe[0] == 7 && qf[0] == 1);
  PHX_CHECK(qs[1] == PHX_MC_RAY_MISS);  // origin on plane, forward_tolerance > 0
  PHX_CHECK(qs[2] == PHX_MC_RAY_MISS);  // grazing ray parallel to plane

  PHX_CHECK(phx_mc_bvh_query_rays(&quad_view, 4, quad_v.data(), quad_f.data(), diff_ent, 1,
                                  tie_orig, tie_dir, nullptr, 0, 16, 0, 1.0e-12, 1.0e-10, 1.0e-9,
                                  1.0e-9, qt, qe, qd, qp, qb, qn, qf, qtie, qm, qst, qtt, qs,
                                  1) == PHX_MC_OK);
  PHX_CHECK(qs[0] == PHX_MC_RAY_AMBIGUOUS_HIT && qtie[0] == 2);

  // Stack overflow (stack_capacity = 1 on a 2-leaf tree) and step cap (max_traversal_steps = 1).
  PHX_CHECK(phx_mc_bvh_query_rays(&quad_view, 4, quad_v.data(), quad_f.data(), same_ent, 1,
                                  tie_orig, tie_dir, nullptr, 0, 1, 0, 1.0e-12, 1.0e-10, 1.0e-9,
                                  1.0e-9, qt, qe, qd, qp, qb, qn, qf, qtie, qm, qst, qtt, qs,
                                  1) == PHX_MC_OK);
  PHX_CHECK(qs[0] == PHX_MC_RAY_TRAVERSAL_CAPACITY_EXHAUSTED);

  PHX_CHECK(phx_mc_bvh_query_rays(&quad_view, 4, quad_v.data(), quad_f.data(), same_ent, 1,
                                  tie_orig, tie_dir, nullptr, 0, 16, 1, 1.0e-12, 1.0e-10, 1.0e-9,
                                  1.0e-9, qt, qe, qd, qp, qb, qn, qf, qtie, qm, qst, qtt, qs,
                                  1) == PHX_MC_OK);
  PHX_CHECK(qs[0] == PHX_MC_RAY_TRAVERSAL_CAPACITY_EXHAUSTED);

  // Argument validation.
  PHX_CHECK(phx_mc_bvh_query_rays(&quad_view, 4, quad_v.data(), quad_f.data(), same_ent, 1,
                                  tie_orig, tie_dir, nullptr, 2, 16, 0, 1.0e-12, 1.0e-10, 1.0e-9,
                                  1.0e-9, qt, qe, qd, qp, qb, qn, qf, qtie, qm, qst, qtt, qs,
                                  1) == PHX_MC_INVALID_ARGUMENT);
  const int32_t neg_ent[2] = {-1, 0};
  PHX_CHECK(phx_mc_bvh_query_rays(&quad_view, 4, quad_v.data(), quad_f.data(), neg_ent, 1, tie_orig,
                                  tie_dir, nullptr, 0, 16, 0, 1.0e-12, 1.0e-10, 1.0e-9, 1.0e-9, qt,
                                  qe, qd, qp, qb, qn, qf, qtie, qm, qst, qtt, qs,
                                  1) == PHX_MC_INVALID_ARGUMENT);
}

void test_nearest_points() {
  // 1. Random point cloud brute-force parity + parallelism determinism.
  const std::size_t n_pts = 250;
  std::vector<double> cloud = random_points(n_pts, 2.0, 101);
  // Inject exact duplicates and equidistant symmetric points at the start of the cloud.
  // Point 0 and point 1 are coincident at (0, 0, 0); points 2 and 3 are at (+1, 0, 0) and (-1, 0,
  // 0).
  cloud[0] = 0.0;
  cloud[1] = 0.0;
  cloud[2] = 0.0;
  cloud[3] = 0.0;
  cloud[4] = 0.0;
  cloud[5] = 0.0;
  cloud[6] = 1.0;
  cloud[7] = 0.0;
  cloud[8] = 0.0;
  cloud[9] = -1.0;
  cloud[10] = 0.0;
  cloud[11] = 0.0;

  std::vector<int32_t> point_simplices(n_pts);
  for (std::size_t i = 0; i < n_pts; ++i) {
    point_simplices[i] = static_cast<int32_t>(i);
  }
  const Tree tree = build_tree(cloud, point_simplices, 1, 4);
  const phx_mc_bvh_tree_view view = tree.view();

  const std::size_t qcount = kParallelQueryCount;
  std::vector<double> queries = random_points(qcount, 2.2, 202);
  queries[0] = 0.0;
  queries[1] = 0.0;
  queries[2] = 0.0;
  queries[3] = std::numeric_limits<double>::quiet_NaN();
  queries[4] = 0.0;
  queries[5] = 0.0;

  const int32_t k = 5;
  std::vector<int64_t> out_idx(qcount * static_cast<std::size_t>(k));
  std::vector<double> out_d2(qcount * static_cast<std::size_t>(k));
  check_query_workers(
      [&](int32_t workers, auto&... output) {
        return phx_mc_bvh_query_nearest_points(&view, static_cast<int64_t>(n_pts), cloud.data(),
                                               static_cast<int64_t>(qcount), queries.data(), k, 0,
                                               workers, output.data()...);
      },
      out_idx, out_d2);

  // Coincident points at dist 0 retained in ascending index order (0 then 1).
  PHX_CHECK(out_idx[0] == 0 && out_d2[0] == 0.0);
  PHX_CHECK(out_idx[1] == 1 && out_d2[1] == 0.0);
  // Nonfinite query row padded with -1 and +inf.
  for (int32_t j = 0; j < k; ++j) {
    PHX_CHECK(out_idx[static_cast<std::size_t>(k + j)] == -1);
    PHX_CHECK(std::isinf(out_d2[static_cast<std::size_t>(k + j)]) &&
              out_d2[static_cast<std::size_t>(k + j)] > 0.0);
  }

  // Brute-force check on first 150 finite queries.
  for (std::size_t q = 2; q < 150; ++q) {
    std::vector<std::pair<double, int64_t>> ranked;
    ranked.reserve(n_pts);
    for (std::size_t i = 0; i < n_pts; ++i) {
      const double dx = queries[3 * q] - cloud[3 * i];
      const double dy = queries[3 * q + 1] - cloud[3 * i + 1];
      const double dz = queries[3 * q + 2] - cloud[3 * i + 2];
      ranked.emplace_back(dx * dx + dy * dy + dz * dz, static_cast<int64_t>(i));
    }
    std::sort(ranked.begin(), ranked.end());
    for (int32_t j = 0; j < k; ++j) {
      const std::size_t slot = q * static_cast<std::size_t>(k) + static_cast<std::size_t>(j);
      PHX_CHECK(out_idx[slot] == ranked[static_cast<std::size_t>(j)].second);
      PHX_CHECK_NEAR(out_d2[slot], ranked[static_cast<std::size_t>(j)].first, 1.0e-14);
    }
  }

  // 2. exclude_self_index != 0 skips item_index == query_index by index, NOT by distance!
  //    Using cloud itself as queries:
  //    - query 0 at (0,0,0) skips item 0, MUST retain coincident item 1 at dist_sq == 0!
  //    - query 1 at (0,0,0) skips item 1, MUST retain coincident item 0 at dist_sq == 0!
  //    Exact tie-breaking on a 4-point diamond where points 1, 2, 3 are all at distance 1 from 0.
  const std::vector<double> small_pts = {
      0.0,  0.0, 0.0,  // 0
      0.0,  0.0, 0.0,  // 1 (coincident with 0)
      1.0,  0.0, 0.0,  // 2 (dist_sq = 1)
      -1.0, 0.0, 0.0,  // 3 (dist_sq = 1)
      0.0,  1.0, 0.0,  // 4 (dist_sq = 1)
  };
  const std::vector<int32_t> small_idx = {0, 1, 2, 3, 4};
  const Tree small_tree = build_tree(small_pts, small_idx, 1, 2);
  const phx_mc_bvh_tree_view small_view = small_tree.view();
  std::vector<int64_t> sidx(5U * 5U);
  std::vector<double> sd2(5U * 5U);
  PHX_CHECK(phx_mc_bvh_query_nearest_points(&small_view, 5, small_pts.data(), 5, small_pts.data(),
                                            5, 1, 2, sidx.data(), sd2.data()) == PHX_MC_OK);
  // Row 0 excludes 0 -> {1 (0.0), 2 (1.0), 3 (1.0), 4 (1.0), -1 (+inf)}.
  PHX_CHECK(sidx[0] == 1 && sd2[0] == 0.0);
  PHX_CHECK(sidx[1] == 2 && sd2[1] == 1.0);
  PHX_CHECK(sidx[2] == 3 && sd2[2] == 1.0);
  PHX_CHECK(sidx[3] == 4 && sd2[3] == 1.0);
  PHX_CHECK(sidx[4] == -1 && std::isinf(sd2[4]));
  // Row 1 excludes 1 -> {0 (0.0), 2 (1.0), 3 (1.0), 4 (1.0), -1 (+inf)}.
  PHX_CHECK(sidx[5] == 0 && sd2[5] == 0.0);
  PHX_CHECK(sidx[6] == 2 && sd2[6] == 1.0);
  PHX_CHECK(sidx[7] == 3 && sd2[7] == 1.0);
  PHX_CHECK(sidx[8] == 4 && sd2[8] == 1.0);
  PHX_CHECK(sidx[9] == -1 && std::isinf(sd2[9]));
}

void test_exact_triangle_distance_bounds() {
  // 1. Torus surface: certified outward bounds [out_lower, out_upper] for point queries
  //    across parallelism = 1, 2, 3, 4, 8.
  std::vector<double> vertices;
  std::vector<int32_t> faces;
  torus(16, vertices, faces);
  const Tree tree = build_tree(vertices, faces, 3, 3);
  const phx_mc_bvh_tree_view view = tree.view();
  const int64_t vcount = static_cast<int64_t>(vertices.size() / 3);
  const std::size_t fcount = faces.size() / 3;

  const std::size_t qcount = 256;
  std::vector<double> points = random_points(qcount, 1.6, 303);
  // Put an exact vertex hit at query 0 and a nonfinite point at query 1.
  points[0] = vertices[0];
  points[1] = vertices[1];
  points[2] = vertices[2];
  points[3] = std::numeric_limits<double>::quiet_NaN();

  std::vector<double> lower(qcount), upper(qcount);
  std::vector<int32_t> nearest_face(qcount), item_status(qcount);
  check_query_workers(
      [&](int32_t workers, auto&... output) {
        return phx_mc_bvh_exact_triangle_distance_bounds(
            &view, vcount, vertices.data(), faces.data(), PHX_MC_EXACT_DIST_POINTS,
            static_cast<int64_t>(qcount), points.data(), nullptr, nullptr, workers,
            output.data()...);
      },
      lower, upper, nearest_face, item_status);

  PHX_CHECK(item_status[0] == PHX_MC_OK && lower[0] == 0.0 && upper[0] == 0.0);
  PHX_CHECK(item_status[1] == PHX_MC_NONFINITE_INPUT && std::isnan(lower[1]) &&
            std::isnan(upper[1]) && nearest_face[1] == -1);
  for (std::size_t q = 2; q < qcount; ++q) {
    PHX_CHECK(item_status[q] == PHX_MC_OK);
    PHX_CHECK(lower[q] >= 0.0 && upper[q] >= lower[q]);
    // Certified bounds must be at most 1 ULP apart when finite.
    PHX_CHECK(upper[q] == lower[q] ||
              std::nextafter(lower[q], std::numeric_limits<double>::infinity()) == upper[q]);
    double brute_sq = std::numeric_limits<double>::infinity();
    for (std::size_t f = 0; f < fcount; ++f) {
      brute_sq =
          std::min(brute_sq, triangle_distance(&points[3 * q], corner(vertices, faces[3 * f]),
                                               corner(vertices, faces[3 * f + 1]),
                                               corner(vertices, faces[3 * f + 2])));
    }
    const double approx_dist = std::sqrt(brute_sq);
    PHX_CHECK(lower[q] <= approx_dist + 1.0e-12);
    PHX_CHECK(upper[q] + 1.0e-12 >= approx_dist);
  }

  // 2. Exact analytic triangle centroid mode + hint_faces + cutoff_lower.
  //    Target triangle: z = 0, (0,0,0), (2,0,0), (0,2,0).
  const std::vector<double> tri_v = {0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0};
  const std::vector<int32_t> tri_f = {0, 1, 2};
  const Tree tri_tree = build_tree(tri_v, tri_f, 3, 1);
  const phx_mc_bvh_tree_view tri_view = tri_tree.view();
  // Query 0: triangle with centroid (1/3, 1/3, 1) -> exact distance to z=0 triangle is 1.0!
  // Query 1: triangle with centroid (0, 0, 1/3) -> exact distance is 1/3 (non-dyadic!)
  const double q_tris[18] = {
      0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0,  // centroid = (1/3, 1/3, 1)
      0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,  // centroid = (0, 0, 1/3)
  };
  const int32_t hints[2] = {0, 0};
  double c_lo[2], c_hi[2];
  int32_t c_face[2], c_st[2];
  PHX_CHECK(phx_mc_bvh_exact_triangle_distance_bounds(
                &tri_view, 3, tri_v.data(), tri_f.data(), PHX_MC_EXACT_DIST_TRIANGLE_CENTROIDS, 2,
                q_tris, hints, nullptr, 1, c_lo, c_hi, c_face, c_st) == PHX_MC_OK);
  PHX_CHECK(c_st[0] == PHX_MC_OK && c_lo[0] == 1.0 && c_hi[0] == 1.0 && c_face[0] == 0);
  PHX_CHECK(c_st[1] == PHX_MC_OK && c_face[1] == 0);
  // Exact 1/3 lies strictly between c_lo[1] and c_hi[1] with 1 ULP bracket.
  PHX_CHECK(3.0 * c_lo[1] <= 1.0 && 3.0 * c_hi[1] >= 1.0);
  PHX_CHECK(c_lo[1] < c_hi[1]);
  PHX_CHECK(std::nextafter(c_lo[1], std::numeric_limits<double>::infinity()) == c_hi[1]);

  // Cutoff early-exit: cutoff_lower = {0.5, 0.5} -> query 1 (dist 1/3 <= 0.5) proves below cutoff
  // with c_lo[1] == 0.0, while query 0 (dist 1.0 > 0.5) computes full exact [1.0, 1.0].
  const double cutoffs[2] = {0.5, 0.5};
  PHX_CHECK(phx_mc_bvh_exact_triangle_distance_bounds(
                &tri_view, 3, tri_v.data(), tri_f.data(), PHX_MC_EXACT_DIST_TRIANGLE_CENTROIDS, 2,
                q_tris, hints, cutoffs, 2, c_lo, c_hi, c_face, c_st) == PHX_MC_OK);
  PHX_CHECK(c_st[0] == PHX_MC_OK && c_lo[0] == 1.0 && c_hi[0] == 1.0);
  PHX_CHECK(c_st[1] == PHX_MC_OK && c_lo[1] == 0.0 && c_hi[1] <= 0.5);

  // 3. Extreme exponent spread triggers per-item PHX_MC_RANGE_ERROR for wide-int overflow
  //    while leaving adjacent normal items PHX_MC_OK.
  const std::vector<double> wide_v = {
      0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
  };
  const std::vector<int32_t> wide_f = {0, 1, 2};
  const Tree wide_tree = build_tree(wide_v, wide_f, 3, 1);
  const phx_mc_bvh_tree_view wide_view = wide_tree.view();
  const double wide_q[6] = {
      0.25,    0.25,     0.5,  // normal point -> PHX_MC_OK, exact dist 0.5
      1.0e200, 1.0e-200, 0.5,  // exponent span > 1300 bits -> PHX_MC_RANGE_ERROR
  };
  double w_lo[2], w_hi[2];
  int32_t w_face[2], w_st[2];
  PHX_CHECK(phx_mc_bvh_exact_triangle_distance_bounds(
                &wide_view, 3, wide_v.data(), wide_f.data(), PHX_MC_EXACT_DIST_POINTS, 2, wide_q,
                nullptr, nullptr, 1, w_lo, w_hi, w_face, w_st) == PHX_MC_OK);
  PHX_CHECK(w_st[0] == PHX_MC_OK && w_lo[0] == 0.5 && w_hi[0] == 0.5);
  PHX_CHECK(w_st[1] == PHX_MC_RANGE_ERROR && std::isnan(w_lo[1]) && std::isnan(w_hi[1]));

  // 4. C2 regression: large-scale triangle (~2^1022 .. 2^1023) where unnormalized
  //    wide_top64 ratio previously pushed half > 1030 and caused O(2^52) ULP looping.
  {
    const double s = std::ldexp(1.0, 1022);  // 2^1022; vertices at [0, 2^1022]
    const std::vector<double> big_v = {
        0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0, s, 0.0,
    };
    const std::vector<int32_t> big_f = {0, 1, 2};
    const Tree big_tree = build_tree(big_v, big_f, 3, 1);
    const phx_mc_bvh_tree_view big_view = big_tree.view();
    // Query directly above the triangle interior at z = 2^1023 -> exact distance = 2^1023!
    // Also query at (0, 0, s + 2^1021) -> exact distance = 1.5 * 2^1022, and
    // query at (0, 0, 2^1023 + 2^1022) = 1.5 * 2^1023, plus centroid mode at 2^1022.
    const double z_exact = std::ldexp(1.0, 1023);
    const double big_q[6] = {
        std::ldexp(1.0, 1020), std::ldexp(1.0, 1020), z_exact,
        std::ldexp(1.0, 1020), std::ldexp(1.0, 1020), std::ldexp(1.0, 1022),
    };
    double b_lo[2] = {}, b_hi[2] = {};
    int32_t b_face[2] = {}, b_st[2] = {};
    PHX_CHECK(phx_mc_bvh_exact_triangle_distance_bounds(
                  &big_view, 3, big_v.data(), big_f.data(), PHX_MC_EXACT_DIST_POINTS, 2, big_q,
                  nullptr, nullptr, 1, b_lo, b_hi, b_face, b_st) == PHX_MC_OK);
    PHX_CHECK(b_st[0] == PHX_MC_OK && b_face[0] == 0);
    PHX_CHECK(b_lo[0] == z_exact && b_hi[0] == z_exact);
    PHX_CHECK(b_st[1] == PHX_MC_OK && b_face[1] == 0);
    PHX_CHECK(b_lo[1] == s && b_hi[1] == s);
  }
}

}  // namespace

int main() {
  test_nearest_matches_brute_force();
  test_nearest_ties_and_padding();
  test_signed_distance_sign();
  test_winding_routes();
  test_tetrahedron_locate();
  test_tetrahedron_locate_refuses_malformed_input_without_writes();
  test_tetrahedron_locate_handles_empty_tree_item_banks();
  test_ray_queries();
  test_nearest_points();
  test_exact_triangle_distance_bounds();
  return phx::mc::test::finish("test_bvh_query");
}
