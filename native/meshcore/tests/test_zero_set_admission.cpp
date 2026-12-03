// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// kZeroSetBand admission soundness (sphere and torus fields against their exact
// distance functions), and the zero-set remesh and certification C entries.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

#include "check.hpp"
#include "elementary.hpp"
#include "phydrax_meshcore.h"
#include "zero_set_admission.hpp"
#include "zero_set_tube.hpp"

namespace {
using phx::mc::remesh::IntervalBoxProgram;
using phx::mc::remesh::Point;
using phx::mc::remesh::VertexEvidence;
using phx::mc::remesh::ZeroSetBandAdmission;

constexpr int64_t kAdd = 2;
constexpr int64_t kSubtract = 3;
constexpr int64_t kMultiply = 5;
constexpr int64_t kReduceSum = 7;
constexpr int64_t kSqrt = 10;
constexpr int64_t kReciprocal = 11;
constexpr int64_t kSquare = 12;
constexpr int64_t kCompare = 13;
constexpr int64_t kSelect = 14;
constexpr int64_t kMaximum = 15;
constexpr double kGamma = 1.0e-15;  // >= 3u / (1 - 3u) for the short reductions
constexpr double kPi = 3.141592653589793;
constexpr double kInfinity = std::numeric_limits<double>::infinity();

// A hand-lowered program in the native layout: box at [0, 3), seeds after it.
struct Program {
  std::vector<int64_t> rows;
  std::vector<int64_t> indices;
  std::vector<double> parameters{kGamma};
  std::vector<double> lower, upper;
  std::vector<int64_t> outputs;
  // Branch-evidence event rows (kind, test, size, a, a_index, boxes).
  std::vector<int64_t> events;
  // Guard entries (real-power domain flags): lower end must be >= 0.
  std::vector<int64_t> guards;

  void row(int64_t opcode, int64_t out, int64_t size, int64_t a, int64_t a_index, int64_t b,
           int64_t b_index, int64_t aux) {
    rows.insert(rows.end(), {opcode, out, size, a, a_index, b, b_index, aux});
  }
  phx_mc_interval_box_program view() const {
    return {rows.data(),
            static_cast<int64_t>(rows.size() / 8),
            indices.data(),
            static_cast<int64_t>(indices.size()),
            parameters.data(),
            static_cast<int64_t>(parameters.size()),
            lower.data(),
            upper.data(),
            static_cast<int64_t>(lower.size()),
            outputs.data(),
            static_cast<int64_t>(outputs.size()),
            guards.data(),
            static_cast<int64_t>(guards.size())};
  }
  bool bind(IntervalBoxProgram& program) const {
    const auto v = view();
    return program.bind(v.instructions, v.instruction_count, v.indices, v.index_count, v.parameters,
                        v.parameter_count, v.workspace_lower, v.workspace_upper, v.workspace_size,
                        v.outputs, v.output_count, v.guards, v.guard_count) == PHX_MC_OK;
  }
};

Program seeded(std::initializer_list<double> seeds, int64_t size) {
  Program program;
  program.lower.assign(static_cast<size_t>(size), 0.0);
  size_t at = 3;
  for (double seed : seeds)
    program.lower[at++] = seed;
  program.upper = program.lower;
  return program;
}

// f = x^2 + y^2 + z^2 - 1 and grad f = 2 (x, y, z).
Program sphere_value() {
  Program p = seeded({1.0}, 9);
  p.row(kSquare, 4, 3, 0, -1, -1, -1, 0);
  p.row(kReduceSum, 7, 1, 4, -1, -1, 0, 3);
  p.row(kSubtract, 8, 1, 7, -1, 3, -1, 0);
  p.outputs = {8};
  return p;
}
Program sphere_gradient() {
  Program p = seeded({2.0}, 7);
  p.indices = {0, 0, 0};
  p.row(kMultiply, 4, 3, 0, -1, 3, 0, 0);
  p.outputs = {4, 5, 6};
  return p;
}

// f = (s - 1)(s - 4), s = x^2 + y^2 + z^2: zero on the unit sphere and the
// sphere of radius 2; grad f = 2 (2 s - 5) (x, y, z).
Program two_sphere_value() {
  Program p = seeded({1.0, 4.0}, 12);
  p.row(kSquare, 5, 3, 0, -1, -1, -1, 0);
  p.row(kReduceSum, 8, 1, 5, -1, -1, 0, 3);
  p.row(kSubtract, 9, 1, 8, -1, 3, -1, 0);
  p.row(kSubtract, 10, 1, 8, -1, 4, -1, 0);
  p.row(kMultiply, 11, 1, 9, -1, 10, -1, 0);
  p.outputs = {11};
  return p;
}
Program two_sphere_gradient() {
  Program p = seeded({2.0, 5.0}, 17);
  p.indices = {0, 0, 0};
  p.row(kSquare, 5, 3, 0, -1, -1, -1, 0);
  p.row(kReduceSum, 8, 1, 5, -1, -1, 0, 3);
  p.row(kMultiply, 9, 1, 8, -1, 3, -1, 0);
  p.row(kSubtract, 10, 1, 9, -1, 4, -1, 0);
  p.row(kMultiply, 11, 3, 0, -1, 10, 0, 0);
  p.row(kMultiply, 14, 3, 11, -1, 3, 0, 0);
  p.outputs = {14, 15, 16};
  return p;
}

// f = (s - R)^2 + z^2 - r^2 with s = |(x, y)|, R = 1, r = 0.4;
// grad f = (2 (s - R) x / s, 2 (s - R) y / s, 2 z).
constexpr double kMajor = 1.0, kMinor = 0.4;
Program torus_value() {
  Program p = seeded({kMajor, kMinor * kMinor}, 14);
  p.row(kSquare, 5, 2, 0, -1, -1, -1, 0);
  p.row(kReduceSum, 7, 1, 5, -1, -1, 0, 2);
  p.row(kSqrt, 8, 1, 7, -1, -1, -1, 0);
  p.row(kSubtract, 9, 1, 8, -1, 3, -1, 0);
  p.row(kSquare, 10, 1, 9, -1, -1, -1, 0);
  p.row(kSquare, 11, 1, 2, -1, -1, -1, 0);
  p.row(kAdd, 12, 1, 10, -1, 11, -1, 0);
  p.row(kSubtract, 13, 1, 12, -1, 4, -1, 0);
  p.outputs = {13};
  return p;
}
Program torus_gradient() {
  Program p = seeded({kMajor, 2.0}, 16);
  p.indices = {0, 0};
  p.row(kSquare, 5, 2, 0, -1, -1, -1, 0);
  p.row(kReduceSum, 7, 1, 5, -1, -1, 0, 2);
  p.row(kSqrt, 8, 1, 7, -1, -1, -1, 0);
  p.row(kSubtract, 9, 1, 8, -1, 3, -1, 0);
  p.row(kReciprocal, 10, 1, 8, -1, -1, -1, 0);
  p.row(kMultiply, 11, 1, 9, -1, 10, -1, 0);
  p.row(kMultiply, 12, 1, 11, -1, 4, -1, 0);
  p.row(kMultiply, 13, 2, 0, -1, 12, 0, 0);
  p.row(kMultiply, 15, 1, 2, -1, 4, -1, 0);
  p.outputs = {13, 14, 15};
  return p;
}

double sphere_distance(const Point& p) { return std::fabs(std::hypot(p[0], p[1], p[2]) - 1.0); }
double torus_distance(const Point& p) {
  return std::fabs(std::hypot(std::hypot(p[0], p[1]) - kMajor, p[2]) - kMinor);
}
// Sines and cosines of the generated surfaces from the interval kernel (its
// lower endpoint): the test meshes are the same doubles on every platform, so
// the remeshing results printed below can be compared between machines.
double surface_sine(double x) { return phx::mc::elementary::sin(x, x).lower; }
double surface_cosine(double x) { return phx::mc::elementary::cos(x, x).lower; }
Point sphere_point(double theta, double phi) {
  return {surface_sine(theta) * surface_cosine(phi), surface_sine(theta) * surface_sine(phi),
          surface_cosine(theta)};
}
Point torus_point(double u, double v) {
  return {(kMajor + kMinor * surface_cosine(v)) * surface_cosine(u),
          (kMajor + kMinor * surface_cosine(v)) * surface_sine(u), kMinor * surface_sine(v)};
}
Point outward_torus(double u, double v) {
  return {surface_cosine(v) * surface_cosine(u), surface_cosine(v) * surface_sine(u),
          surface_sine(v)};
}

Point combine(const Point& a, const Point& b, const Point& c, double s, double t) {
  Point x{};
  for (int d = 0; d < 3; ++d)
    x[d] = (1 - s - t) * a[d] + s * b[d] + t * c[d];
  return x;
}

// Distance from p to the closed triangle (a, b, c), by the plane foot when it
// lies inside, else the nearest edge (independent of the meshcore kernels).
double triangle_distance(const Point& p, const Point& a, const Point& b, const Point& c) {
  const auto sub = [](const Point& u, const Point& v) {
    return Point{u[0] - v[0], u[1] - v[1], u[2] - v[2]};
  };
  const auto dot = [](const Point& u, const Point& v) {
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  };
  const auto cross = [](const Point& u, const Point& v) {
    return Point{u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
  };
  const auto segment = [&](const Point& u, const Point& v) {
    const Point uv = sub(v, u);
    const double s = std::clamp(dot(sub(p, u), uv) / dot(uv, uv), 0.0, 1.0);
    const Point d = sub(p, {u[0] + s * uv[0], u[1] + s * uv[1], u[2] + s * uv[2]});
    return std::sqrt(dot(d, d));
  };
  const Point n = cross(sub(b, a), sub(c, a));
  const double h = dot(sub(p, a), n) / dot(n, n);
  const Point foot{p[0] - h * n[0], p[1] - h * n[1], p[2] - h * n[2]};
  if (dot(cross(sub(b, a), sub(foot, a)), n) >= 0 && dot(cross(sub(c, b), sub(foot, b)), n) >= 0 &&
      dot(cross(sub(a, c), sub(foot, c)), n) >= 0)
    return std::fabs(h) * std::sqrt(dot(n, n));
  return std::min({segment(a, b), segment(b, c), segment(c, a)});
}

std::array<VertexEvidence, 3> evidence_of(const ZeroSetBandAdmission& admission, const Point& a,
                                          const Point& b, const Point& c) {
  return {admission.evaluate(a), admission.evaluate(b), admission.evaluate(c)};
}

// Random small triangles near a surface: every admitted triangle lies within
// the tolerance of the exact zero set at dense samples, and within its own
// certified distance bound; refusals must also occur (the test is not vacuous).
template <class Sample, class Normal, class Distance>
void admission_soundness(const IntervalBoxProgram& value, const IntervalBoxProgram& gradient,
                         Sample sample, Normal normal, Distance distance, unsigned seed) {
  constexpr double tolerance = 0.03;
  const ZeroSetBandAdmission admission(value, gradient, tolerance, 1);
  std::mt19937_64 random(seed);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  int admitted = 0, refused = 0, reversed_admitted = 0;
  for (int trial = 0; trial < 1500; ++trial) {
    const double u = 2 * kPi * unit(random), v = 2 * kPi * unit(random);
    const Point base = sample(u, v);
    const Point n = normal(u, v);
    const double lift = 0.08 * (2 * unit(random) - 1);
    const double size = 0.01 + 0.15 * unit(random);
    // Tangent frame at the base point.
    Point e1 = std::fabs(n[2]) < 0.9 ? Point{-n[1], n[0], 0} : Point{0, -n[2], n[1]};
    const double e1n = std::hypot(e1[0], e1[1], e1[2]);
    for (double& c : e1)
      c /= e1n;
    const Point e2{n[1] * e1[2] - n[2] * e1[1], n[2] * e1[0] - n[0] * e1[2],
                   n[0] * e1[1] - n[1] * e1[0]};
    std::array<Point, 3> corners{};
    for (int k = 0; k < 3; ++k) {
      const double angle = 2 * kPi * k / 3 + 0.6 * unit(random);
      const double tilt = 0.3 * (2 * unit(random) - 1);
      for (int d = 0; d < 3; ++d)
        corners[k][d] = base[d] + lift * n[d] +
                        size * (std::cos(angle) * e1[d] + std::sin(angle) * e2[d] + tilt * n[d]);
    }
    const bool flip = unit(random) < 0.2;
    if (flip) std::swap(corners[1], corners[2]);
    const auto& [a, b, c] = corners;
    const auto evidence = evidence_of(admission, a, b, c);
    if (!admission.admits(a, b, c, evidence)) {
      ++refused;
      continue;
    }
    ++admitted;
    if (flip) ++reversed_admitted;
    const double bound = admission.distance_bound(a, b, c, evidence);
    PHX_CHECK(bound <= tolerance);
    for (int i = 0; i <= 12; ++i)
      for (int j = 0; i + j <= 12; ++j) {
        const double sampled = distance(combine(a, b, c, i / 12.0, j / 12.0));
        PHX_CHECK(sampled <= bound * (1 + 1e-9) + 1e-14);
      }
  }
  PHX_CHECK(admitted > 100);
  PHX_CHECK(refused > 100);
  PHX_CHECK(reversed_admitted == 0);  // orientation-reversed triangles are never admitted
}

void sphere_cases() {
  IntervalBoxProgram value, gradient;
  PHX_CHECK(sphere_value().bind(value));
  PHX_CHECK(sphere_gradient().bind(gradient));
  const ZeroSetBandAdmission admission(value, gradient, 0.02, 1);
  // A small outward-facing triangle on the sphere near the north pole.
  const Point a = sphere_point(0.05, 0.0), b = sphere_point(0.05, 2.1), c = sphere_point(0.05, 4.2);
  PHX_CHECK(admission.admits(a, b, c, evidence_of(admission, a, b, c)));
  PHX_CHECK(admission.transversal_sign(a, b, c) == 1);
  // Reversed orientation and a parallel copy lifted outside the band refuse.
  PHX_CHECK(!admission.admits(a, c, b, evidence_of(admission, a, c, b)));
  const Point la{a[0], a[1], a[2] + 0.3}, lb{b[0], b[1], b[2] + 0.3}, lc{c[0], c[1], c[2] + 0.3};
  PHX_CHECK(!admission.admits(la, lb, lc, evidence_of(admission, la, lb, lc)));
  // A triangle through the center has no certified gradient lower bound.
  const Point o1{-0.1, -0.1, 0.0}, o2{0.1, -0.1, 0.0}, o3{0.0, 0.1, 0.0};
  PHX_CHECK(admission.distance_bound(o1, o2, o3, evidence_of(admission, o1, o2, o3)) ==
            std::numeric_limits<double>::infinity());
  admission_soundness(
      value, gradient, [](double u, double v) { return sphere_point(0.5 * v, u); },
      [](double u, double v) { return sphere_point(0.5 * v, u); }, sphere_distance, 7u);
}

void torus_cases() {
  IntervalBoxProgram value, gradient;
  PHX_CHECK(torus_value().bind(value));
  PHX_CHECK(torus_gradient().bind(gradient));
  const ZeroSetBandAdmission admission(value, gradient, 0.02, 1);
  // A triangle outside the band refuses; one on the torus admits.
  for (const double v : {0.0, 1.5, kPi, 4.0}) {
    Point a = torus_point(0.7, v), b = torus_point(0.75, v), c = torus_point(0.7, v + 0.05);
    // Outward by the exact torus normal, independent of the admission.
    const Point n = outward_torus(0.7, v);
    const Point e{b[0] - a[0], b[1] - a[1], b[2] - a[2]}, f{c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    const Point cross{e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2],
                      e[0] * f[1] - e[1] * f[0]};
    if (cross[0] * n[0] + cross[1] * n[1] + cross[2] * n[2] < 0) std::swap(b, c);
    PHX_CHECK(admission.admits(a, b, c, evidence_of(admission, a, b, c)));
    const auto lift = [&](const Point& p) {
      return Point{p[0] + 0.07 * n[0], p[1] + 0.07 * n[1], p[2] + 0.07 * n[2]};
    };
    const Point la = lift(a), lb = lift(b), lc = lift(c);
    PHX_CHECK(!admission.admits(la, lb, lc, evidence_of(admission, la, lb, lc)));
  }
  admission_soundness(value, gradient, torus_point, outward_torus, torus_distance, 11u);
}

void near_band_distance_cases() {
  IntervalBoxProgram value, gradient;
  PHX_CHECK(sphere_value().bind(value));
  PHX_CHECK(sphere_gradient().bind(gradient));
  constexpr double tolerance = 0.02;
  const ZeroSetBandAdmission admission(value, gradient, tolerance, 1);
  const Point a{0.0, 0.0, 1.0199}, b{0.001, 0.0, 1.0199}, c{0.0, 0.001, 1.0199};
  // The entire triangle has 1 < z <= |x| <= max(vertex norms) < 1+tolerance.
  // The tolerance-wide gradient-flow ratio nevertheless exceeds tolerance,
  // even at a single vertex: subdivision alone cannot close that gap.
  const double independent_upper =
      std::max({sphere_distance(a), sphere_distance(b), sphere_distance(c)});
  PHX_CHECK(independent_upper < tolerance);
  const double bound = admission.distance_bound(a, b, c, evidence_of(admission, a, b, c));
  PHX_CHECK(independent_upper <= bound && bound <= tolerance);
  PHX_CHECK(admission.admits(a, b, c, evidence_of(admission, a, b, c)));
  PHX_CHECK(!admission.admits(a, c, b, evidence_of(admission, a, c, b)));
  const double outside_z = std::nextafter(1.0 + tolerance, std::numeric_limits<double>::infinity());
  const Point outside_a{0.0, 0.0, outside_z}, outside_b{0.001, 0.0, outside_z},
      outside_c{0.0, 0.001, outside_z};
  PHX_CHECK(!admission.admits(outside_a, outside_b, outside_c,
                              evidence_of(admission, outside_a, outside_b, outside_c)));
  PHX_CHECK(admission.distance_barycentric().has_value());
  PHX_CHECK(!admission.admits(outside_a, outside_c, outside_b,
                              evidence_of(admission, outside_a, outside_c, outside_b)));
  PHX_CHECK(!admission.distance_barycentric());
}

void whole_piece_bracketing_cases() {
  // f=z-x*y*(1-x-y): all three corners lie on Z, but the triangle's center
  // has no zero in its tolerance ball. Corner-only brackets are insufficient.
  Program field = seeded({1.0}, 9);
  field.row(kAdd, 4, 1, 0, -1, 1, -1, 0);
  field.row(kSubtract, 5, 1, 3, -1, 4, -1, 0);
  field.row(kMultiply, 6, 1, 0, -1, 1, -1, 0);
  field.row(kMultiply, 7, 1, 6, -1, 5, -1, 0);
  field.row(kSubtract, 8, 1, 2, -1, 7, -1, 0);
  field.outputs = {8};
  Program derivative = seeded({1.0, 2.0, -1.0}, 16);
  derivative.row(kMultiply, 6, 1, 0, -1, 4, -1, 0);
  derivative.row(kSubtract, 7, 1, 3, -1, 6, -1, 0);
  derivative.row(kSubtract, 8, 1, 7, -1, 1, -1, 0);
  derivative.row(kMultiply, 9, 1, 1, -1, 8, -1, 0);
  derivative.row(kMultiply, 10, 1, 9, -1, 5, -1, 0);
  derivative.row(kMultiply, 11, 1, 1, -1, 4, -1, 0);
  derivative.row(kSubtract, 12, 1, 3, -1, 0, -1, 0);
  derivative.row(kSubtract, 13, 1, 12, -1, 11, -1, 0);
  derivative.row(kMultiply, 14, 1, 0, -1, 13, -1, 0);
  derivative.row(kMultiply, 15, 1, 14, -1, 5, -1, 0);
  derivative.outputs = {10, 15, 3};
  IntervalBoxProgram value, gradient;
  PHX_CHECK(field.bind(value));
  PHX_CHECK(derivative.bind(gradient));
  constexpr double tolerance = 0.01;
  const ZeroSetBandAdmission admission(value, gradient, tolerance, 1);
  const Point a{0.0, 0.0, 0.0}, b{1.0, 0.0, 0.0}, c{0.0, 1.0, 0.0};
  // In the center's enclosing radius-0.01 box, x,y>0.32 and
  // 1-x-y>0.31, hence f < 0.01-0.32*0.32*0.31 < 0 everywhere.
  PHX_CHECK(admission.transversal_sign(a, b, c) == 1);
  PHX_CHECK(!admission.admits(a, b, c, evidence_of(admission, a, b, c)));
  PHX_CHECK(admission.distance_barycentric().has_value());
  if (admission.distance_barycentric()) {
    const auto& weights = *admission.distance_barycentric();
    PHX_CHECK(std::all_of(weights.begin(), weights.end(),
                          [](double weight) { return std::isfinite(weight) && weight >= 0; }));
    PHX_CHECK(std::fabs(weights[0] + weights[1] + weights[2] - 1) <=
              4 * std::numeric_limits<double>::epsilon());
    const double x = weights[1], y = weights[2];
    PHX_CHECK(-x * y * (1 - x - y) < -tolerance);
  }
  const Point small_b{0.001, 0.0, 0.0}, small_c{0.0, 0.001, 0.0};
  PHX_CHECK(admission.admits(a, small_b, small_c, evidence_of(admission, a, small_b, small_c)));
  PHX_CHECK(!admission.distance_barycentric());
}

struct Surface {
  std::vector<double> vertices;
  std::vector<int64_t> triangles;
};

// The int32 index array of the compact entry.
std::vector<int32_t> compact_indices(const std::vector<int64_t>& indices) {
  std::vector<int32_t> compact;
  compact.reserve(indices.size());
  for (int64_t index : indices)
    compact.push_back(static_cast<int32_t>(index));
  return compact;
}

// UV sphere: slivers at both poles (minimum angle ~ 4.5 degrees).
Surface uv_sphere(int rings, int segments) {
  Surface s;
  auto add = [&](const Point& p) {
    s.vertices.insert(s.vertices.end(), p.begin(), p.end());
    return static_cast<int64_t>(s.vertices.size() / 3 - 1);
  };
  const int64_t north = add({0, 0, 1});
  std::vector<std::vector<int64_t>> ring(static_cast<size_t>(rings - 1));
  for (int k = 1; k < rings; ++k)
    for (int j = 0; j < segments; ++j)
      ring[static_cast<size_t>(k - 1)].push_back(
          add(sphere_point(kPi * k / rings, 2 * kPi * j / segments)));
  const int64_t south = add({0, 0, -1});
  auto tri = [&](int64_t a, int64_t b, int64_t c) {
    s.triangles.insert(s.triangles.end(), {a, b, c});
  };
  for (int j = 0; j < segments; ++j) {
    const size_t n = static_cast<size_t>((j + 1) % segments), m = static_cast<size_t>(j);
    tri(north, ring.front()[m], ring.front()[n]);
    for (size_t k = 0; k + 1 < ring.size(); ++k) {
      tri(ring[k][m], ring[k + 1][m], ring[k + 1][n]);
      tri(ring[k][m], ring[k + 1][n], ring[k][n]);
    }
    tri(south, ring.back()[n], ring.back()[m]);
  }
  return s;
}

double minimum_angle(const std::vector<double>& v, const std::vector<int64_t>& t) {
  double result = 180;
  for (size_t f = 0; f < t.size(); f += 3)
    for (int k = 0; k < 3; ++k) {
      const double* p = &v[3 * static_cast<size_t>(t[f + static_cast<size_t>(k)])];
      const double* q = &v[3 * static_cast<size_t>(t[f + static_cast<size_t>((k + 1) % 3)])];
      const double* r = &v[3 * static_cast<size_t>(t[f + static_cast<size_t>((k + 2) % 3)])];
      const double u[3] = {q[0] - p[0], q[1] - p[1], q[2] - p[2]};
      const double w[3] = {r[0] - p[0], r[1] - p[1], r[2] - p[2]};
      const double cosine = (u[0] * w[0] + u[1] * w[1] + u[2] * w[2]) /
                            (std::hypot(u[0], u[1], u[2]) * std::hypot(w[0], w[1], w[2]));
      result = std::min(result, std::acos(std::clamp(cosine, -1.0, 1.0)) * 180 / kPi);
    }
  return result;
}

double signed_volume(const std::vector<double>& v, const std::vector<int64_t>& t) {
  double volume = 0;
  for (size_t f = 0; f < t.size(); f += 3) {
    const double* a = &v[3 * static_cast<size_t>(t[f])];
    const double* b = &v[3 * static_cast<size_t>(t[f + 1])];
    const double* c = &v[3 * static_cast<size_t>(t[f + 2])];
    volume += a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) +
              a[2] * (b[0] * c[1] - b[1] * c[0]);
  }
  return volume / 6;
}

struct Remeshed {
  int32_t status = PHX_MC_INTERNAL_ERROR;
  std::vector<double> vertices;
  std::vector<int64_t> triangles;
  std::array<int64_t, 8> counters{};
};

// phx_mc_zero_set_remesh (or the int32 entry) on a carrier; arrays copied out.
Remeshed construct(const Surface& input, const Program& value, double tolerance, double edge,
                   bool compact = false) {
  Remeshed out;
  void* handle = nullptr;
  const std::vector<int32_t> narrow = compact_indices(input.triangles);
  const phx_mc_zero_set_remesh_request request{
      input.vertices.data(),
      static_cast<int64_t>(input.vertices.size() / 3),
      compact ? reinterpret_cast<const int64_t*>(narrow.data()) : input.triangles.data(),
      static_cast<int64_t>(input.triangles.size() / 3),
      value.view(),
      tolerance,
      tolerance,
      edge,
      30.0,
      &handle,
      out.counters.data()};
  out.status = compact ? phx_mc_zero_set_remesh_i32(&request) : phx_mc_zero_set_remesh(&request);
  if (out.status != PHX_MC_OK) {
    PHX_CHECK(handle == nullptr);
    return out;
  }
  std::array<int64_t, 2> sizes{};
  PHX_CHECK(phx_mc_surface_result_sizes(handle, sizes.data()) == PHX_MC_OK);
  out.vertices.resize(static_cast<size_t>(3 * sizes[0]));
  out.triangles.resize(static_cast<size_t>(3 * sizes[1]));
  PHX_CHECK(phx_mc_surface_result_arrays(handle, sizes[0] - 1, sizes[1], out.vertices.data(),
                                         out.triangles.data()) == PHX_MC_CAPACITY_EXCEEDED);
  PHX_CHECK(phx_mc_surface_result_arrays(handle, sizes[0], sizes[1], out.vertices.data(),
                                         out.triangles.data()) == PHX_MC_OK);
  phx_mc_surface_result_free(handle);
  return out;
}

// (transversality, distance and embedding refusals over every round, carrier
// triangles, repair splits, rounds, tube triangles refused, cover leaves left
// outside by the last cover run, the reverse proof: 1 tube, 2 cover, boxes
// the covers evaluated)
using Failures = std::array<int64_t, 10>;

// The cover budget of the certificates below unless a test sets its own.
constexpr int64_t kCoverBudget = int64_t{1} << 23;

// The domain of the certificates below: it holds the sphere and the lens.
constexpr std::array<double, 6> kDomain{-2.0, -2.0, -2.0, 2.0, 2.0, 2.0};

// phx_mc_zero_set_certify over kDomain with the triangles of `carrier` (if
// any) witnessed by their bounding boxes widened by `widen` on every side,
// their continuity decided by `value`'s branch events, at `edge` (repair
// target and tube length) and `budget` boxes per cover run; the certified
// surface is copied into `certified`, its carried flags into `carried` and
// the zero set -> surface bound into `reverse` when given.
int32_t certify(const std::vector<double>& vertices, const std::vector<int64_t>& triangles,
                const Program& value, const Program& gradient, double tolerance,
                int32_t orientation, double& distance, Failures& failures,
                const Surface* carrier = nullptr, double widen = 0, Surface* certified = nullptr,
                std::vector<uint8_t>* carried = nullptr, double* reverse = nullptr,
                double edge = 0.3, int64_t budget = kCoverBudget,
                const double* domain = kDomain.data()) {
  std::vector<double> boxes;
  if (carrier != nullptr)
    for (size_t f = 0; f < carrier->triangles.size(); f += 3) {
      std::array<double, 6> box{kInfinity,  kInfinity,  kInfinity,
                                -kInfinity, -kInfinity, -kInfinity};
      for (size_t k = 0; k < 3; ++k) {
        const int64_t v = carrier->triangles[f + k];
        // An index outside the carrier is the caller's malformed input.
        if (v < 0 || 3 * static_cast<size_t>(v) >= carrier->vertices.size()) continue;
        for (size_t d = 0; d < 3; ++d) {
          const double x = carrier->vertices[3 * static_cast<size_t>(v) + d];
          box[d] = std::min(box[d], x - widen);
          box[3 + d] = std::max(box[3 + d], x + widen);
        }
      }
      boxes.insert(boxes.end(), box.begin(), box.end());
    }
  void* handle = nullptr;
  std::array<double, 2> distances{-1, -1};
  const phx_mc_zero_set_certify_request request{
      vertices.data(),
      static_cast<int64_t>(vertices.size() / 3),
      triangles.data(),
      static_cast<int64_t>(triangles.size() / 3),
      value.view(),
      gradient.view(),
      value.events.data(),
      static_cast<int64_t>(value.events.size() / 6),
      tolerance,
      orientation,
      carrier == nullptr ? nullptr : carrier->vertices.data(),
      carrier == nullptr ? 0 : static_cast<int64_t>(carrier->vertices.size() / 3),
      carrier == nullptr ? nullptr : carrier->triangles.data(),
      carrier == nullptr ? 0 : static_cast<int64_t>(carrier->triangles.size() / 3),
      carrier == nullptr ? nullptr : boxes.data(),
      domain,
      edge,
      30.0,
      budget,
      &handle,
      distances.data(),
      failures.data()};
  const int32_t status = phx_mc_zero_set_certify(&request);
  distance = distances[0];
  if (reverse != nullptr) *reverse = distances[1];
  PHX_CHECK((status == PHX_MC_OK) == (handle != nullptr));
  if (handle == nullptr) return status;
  std::array<int64_t, 2> sizes{};
  PHX_CHECK(phx_mc_surface_result_sizes(handle, sizes.data()) == PHX_MC_OK);
  if (certified != nullptr) {
    certified->vertices.resize(static_cast<size_t>(3 * sizes[0]));
    certified->triangles.resize(static_cast<size_t>(3 * sizes[1]));
    PHX_CHECK(phx_mc_surface_result_arrays(handle, sizes[0], sizes[1], certified->vertices.data(),
                                           certified->triangles.data()) == PHX_MC_OK);
  }
  if (carried != nullptr) {
    carried->resize(static_cast<size_t>(sizes[1]));
    PHX_CHECK(phx_mc_surface_result_carried(handle, sizes[1], carried->data()) == PHX_MC_OK);
  }
  phx_mc_surface_result_free(handle);
  return status;
}

// Every directed edge appears once and reversed once.
bool closed_oriented(const std::vector<int64_t>& triangles) {
  std::map<std::pair<int64_t, int64_t>, int> directed;
  for (size_t f = 0; f < triangles.size(); f += 3)
    for (size_t k = 0; k < 3; ++k)
      ++directed[{triangles[f + k], triangles[f + (k + 1) % 3]}];
  bool closed = !directed.empty();
  for (const auto& [edge, count] : directed)
    closed = closed && count == 1 && directed.count({edge.second, edge.first}) == 1;
  return closed;
}

// A coarse UV sphere (slivers at the poles) remeshed toward edge 0.3: a closed
// outward surface on the sphere with its slivers gone, which certification
// accepts within the tolerance; both entries agree, and malformed requests
// are refused before construction.
void remesh_sphere_carrier() {
  const Surface input = uv_sphere(8, 40);
  PHX_CHECK(signed_volume(input.vertices, input.triangles) > 0);
  const double before = minimum_angle(input.vertices, input.triangles);
  const Program value = sphere_value(), gradient = sphere_gradient();
  constexpr double tolerance = 0.05;
  const Remeshed wide = construct(input, value, tolerance, 0.3);
  PHX_CHECK(wide.status == PHX_MC_OK);
  if (wide.status != PHX_MC_OK) return;
  PHX_CHECK(wide.counters[5] == 1);
  PHX_CHECK(wide.counters[1] > 0);
  PHX_CHECK(closed_oriented(wide.triangles));
  PHX_CHECK(signed_volume(wide.vertices, wide.triangles) > 0);
  for (size_t v = 0; v < wide.vertices.size(); v += 3)
    PHX_CHECK(sphere_distance({wide.vertices[v], wide.vertices[v + 1], wide.vertices[v + 2]}) <=
              1e-9);
  const double after = minimum_angle(wide.vertices, wide.triangles);
  std::printf("sphere carrier: min angle %.2f -> %.2f deg, %lld -> %lld triangles, below %lld\n",
              before, after, static_cast<long long>(input.triangles.size() / 3),
              static_cast<long long>(wide.triangles.size() / 3),
              static_cast<long long>(wide.counters[4]));
  PHX_CHECK(before < 10.0);
  PHX_CHECK(after >= 30.0);
  PHX_CHECK(wide.counters[4] == 0);
  double distance = -1, reverse = -1;
  Failures failures{};
  PHX_CHECK(certify(wide.vertices, wide.triangles, value, gradient, tolerance,
                    static_cast<int32_t>(wide.counters[5]), distance, failures, nullptr, 0, nullptr,
                    nullptr, &reverse) == PHX_MC_OK);
  PHX_CHECK(distance >= 0 && distance <= tolerance);
  PHX_CHECK(failures[2] == 0 && failures[3] == 0);
  PHX_CHECK(failures[6] == 0 && failures[7] == 0 && failures[8] == 1);
  // Zero set -> surface: every point of the unit sphere is within `reverse`
  // of the certified surface (brute force over a sphere grid).
  double sampled = 0;
  for (int i = 0; i <= 40; ++i)
    for (int j = 0; j < 80; ++j) {
      const Point p = sphere_point(kPi * i / 40, 2 * kPi * j / 80);
      double nearest = kInfinity;
      for (size_t f = 0; f < wide.triangles.size(); f += 3) {
        const auto at = [&](size_t k) {
          const size_t v = 3 * static_cast<size_t>(wide.triangles[f + k]);
          return Point{wide.vertices[v], wide.vertices[v + 1], wide.vertices[v + 2]};
        };
        nearest = std::min(nearest, triangle_distance(p, at(0), at(1), at(2)));
      }
      sampled = std::max(sampled, nearest);
    }
  std::printf(
      "sphere two-way: forward %.3g reverse %.3g sampled reverse %.3g, tube refused "
      "%lld, leaves outside %lld\n",
      distance, reverse, sampled, static_cast<long long>(failures[6]),
      static_cast<long long>(failures[7]));
  // The tube refines its residual toward the tolerance (0.05).
  PHX_CHECK(reverse >= sampled && reverse <= tolerance);
  // The same surface against f = (s - 1)(s - 4): it certifies near the unit
  // sphere (one way, with the gradient's sign there), but the radius-2
  // sphere of zeros lies far outside its tube and its tolerance, so both
  // covers leave leaves outside.
  const Program two_value = two_sphere_value(), two_gradient = two_sphere_gradient();
  PHX_CHECK(certify(wide.vertices, wide.triangles, two_value, two_gradient, tolerance, -1, distance,
                    failures) == PHX_MC_UNRESOLVED);
  PHX_CHECK(failures[1] == 0 && failures[6] == 0 && failures[7] > 0 && failures[8] == 0);
  // A domain that does not hold the surface must be refused (-3, no proof).
  const std::array<double, 6> elsewhere{5.0, 5.0, 5.0, 6.0, 6.0, 6.0};
  PHX_CHECK(certify(wide.vertices, wide.triangles, value, gradient, tolerance, 1, distance,
                    failures, nullptr, 0, nullptr, nullptr, nullptr, 0.3, kCoverBudget,
                    elsewhere.data()) == PHX_MC_UNRESOLVED);
  PHX_CHECK(failures[7] == -3 && failures[8] == 0);
  const Remeshed narrow = construct(input, value, tolerance, 0.3, true);
  PHX_CHECK(narrow.status == PHX_MC_OK);
  PHX_CHECK(narrow.vertices == wide.vertices);
  PHX_CHECK(narrow.triangles == wide.triangles);
  PHX_CHECK(narrow.counters == wide.counters);
  // Malformed requests.
  std::array<int64_t, 8> counters{};
  void* handle = nullptr;
  phx_mc_zero_set_remesh_request request{input.vertices.data(),
                                         static_cast<int64_t>(input.vertices.size() / 3),
                                         input.triangles.data(),
                                         static_cast<int64_t>(input.triangles.size() / 3),
                                         gradient.view(),
                                         tolerance,
                                         tolerance,
                                         0.3,
                                         30.0,
                                         &handle,
                                         counters.data()};
  PHX_CHECK(phx_mc_zero_set_remesh(&request) == PHX_MC_INVALID_ARGUMENT);  // three outputs
  request.value = value.view();
  request.edge_length = 0;
  PHX_CHECK(phx_mc_zero_set_remesh(&request) == PHX_MC_INVALID_ARGUMENT);
  request.edge_length = 0.3;
  PHX_CHECK(phx_mc_zero_set_remesh(nullptr) == PHX_MC_INVALID_ARGUMENT);
  auto nonfinite = input.vertices;
  nonfinite[0] = std::numeric_limits<double>::infinity();
  request.vertices = nonfinite.data();
  PHX_CHECK(phx_mc_zero_set_remesh(&request) == PHX_MC_NONFINITE_INPUT);
  request.vertices = input.vertices.data();
  auto outside = input.triangles;
  outside[0] = -1;
  request.triangles = outside.data();
  PHX_CHECK(phx_mc_zero_set_remesh(&request) == PHX_MC_INVALID_INPUT);
  // The carrier must be closed: one triangle left out (a border) or one
  // repeated (an edge held twice in one direction) is refused.
  for (const bool repeated : {false, true}) {
    std::vector<int64_t> defective = input.triangles;
    if (repeated)
      defective.insert(defective.end(), input.triangles.begin(), input.triangles.begin() + 3);
    else
      defective.resize(defective.size() - 3);
    request.triangles = defective.data();
    request.triangle_count = static_cast<int64_t>(defective.size() / 3);
    PHX_CHECK(phx_mc_zero_set_remesh(&request) == PHX_MC_INVALID_INPUT);
  }
  PHX_CHECK(handle == nullptr);
}

// Certification refuses what it cannot prove or repair: a vertex lifted out
// of the band (distance), the opposite orientation (transversality), and
// malformed requests. A triangle whose proof fails is accepted from the
// carrier only when identical to one of its triangles (any starting corner,
// same orientation) and proved by its witness box, at the box diagonal even
// beyond the tolerance; a box without a sign change proves nothing.
void certify_refusals() {
  const Surface input = uv_sphere(8, 40);
  const Program value = sphere_value(), gradient = sphere_gradient();
  constexpr double tolerance = 0.05;
  const Remeshed remeshed = construct(input, value, tolerance, 0.3);
  PHX_CHECK(remeshed.status == PHX_MC_OK);
  if (remeshed.status != PHX_MC_OK) return;
  double distance = -1;
  Failures failures{};
  auto lifted = remeshed.vertices;
  for (size_t d = 0; d < 3; ++d)
    lifted[d] *= 1.2;
  PHX_CHECK(certify(lifted, remeshed.triangles, value, gradient, tolerance, 1, distance,
                    failures) == PHX_MC_UNRESOLVED);
  std::printf("lifted vertex: refusals %lld %lld, splits %lld, rounds %lld\n",
              static_cast<long long>(failures[0]), static_cast<long long>(failures[1]),
              static_cast<long long>(failures[4]), static_cast<long long>(failures[5]));
  // The lifted star refuses for distance; splits near the lifted vertex are
  // refused by the 60 degree orientation guard once its star is steep, so the
  // repair stops when no split is left (or the rounds are spent) with the
  // refusal standing. Which round that is depends on the constructed star.
  PHX_CHECK(failures[1] > 0 && failures[5] >= 1 && failures[5] <= 4);
  PHX_CHECK(certify(remeshed.vertices, remeshed.triangles, value, gradient, tolerance, -1, distance,
                    failures) == PHX_MC_UNRESOLVED);
  PHX_CHECK(failures[0] > 0);
  // Provable triangles are proved even when the carrier holds them.
  const Surface own{remeshed.vertices, remeshed.triangles};
  PHX_CHECK(certify(remeshed.vertices, remeshed.triangles, value, gradient, tolerance, 1, distance,
                    failures, &own, 0.01) == PHX_MC_OK);
  PHX_CHECK(failures[3] == 0 && distance <= tolerance);
  // A surface with one vertex lifted by 3% (out of a 0.02 band) as its own
  // carrier, listed from other corners: the lifted vertex's star fails its
  // proof and is accepted from the carrier, witnessed by boxes widened by 0.1
  // (they reach inside the sphere), flagged as carried. But the sphere under
  // the lifted star lies farther than 0.02 from the surface, and both
  // directions must hold within the tolerance: the tube bounds the zero set
  // beyond it, the one repair into the tighter band cannot bring the lifted
  // star closer (its triangles are carried, not split), and the zero set ->
  // surface direction refuses (no proof), with the carried triangles counted.
  constexpr double tight = 0.02, widen = 0.1;
  auto nudged = remeshed.vertices;
  for (size_t d = 0; d < 3; ++d)
    nudged[d] *= 1.03;
  const Surface lifted_carrier{lifted, remeshed.triangles};
  const Surface nudged_carrier{nudged, remeshed.triangles};
  auto rotated = remeshed.triangles;
  for (size_t f = 0; f < rotated.size(); f += 3)
    std::rotate(&rotated[f], &rotated[f + 1], &rotated[f + 3]);
  PHX_CHECK(certify(nudged, rotated, value, gradient, tight, 1, distance, failures, &nudged_carrier,
                    widen) == PHX_MC_UNRESOLVED);
  PHX_CHECK(failures[1] > 0 && failures[3] > 0 && failures[8] == 0);
  // The whole surface scaled three times out of the sphere as its own
  // carrier: every witness box lies outside it (its nearest corner is more
  // than 1 from the origin, so f > 0 at every corner), nothing is carried
  // and the refusals stand.
  auto outward = remeshed.vertices;
  for (double& x : outward)
    x *= 3.0;
  const Surface outward_carrier{outward, remeshed.triangles};
  PHX_CHECK(certify(outward, remeshed.triangles, value, gradient, tolerance, 1, distance, failures,
                    &outward_carrier, 0.01) == PHX_MC_UNRESOLVED);
  PHX_CHECK(failures[3] == 0);
  // The unlifted carrier does not hold the lifted triangles.
  PHX_CHECK(certify(lifted, remeshed.triangles, value, gradient, tolerance, 1, distance, failures,
                    &own, 0.01) == PHX_MC_UNRESOLVED);
  PHX_CHECK(failures[1] > 0 && failures[3] == 0);
  PHX_CHECK(certify(remeshed.vertices, remeshed.triangles, value, gradient, tolerance, 0, distance,
                    failures) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(certify(remeshed.vertices, remeshed.triangles, value, value, tolerance, 1, distance,
                    failures) == PHX_MC_INVALID_ARGUMENT);
  // A carrier triangle whose box misses its corners proves nothing.
  PHX_CHECK(certify(lifted, rotated, value, gradient, tolerance, 1, distance, failures,
                    &lifted_carrier, -2 * tolerance) == PHX_MC_UNRESOLVED);
  PHX_CHECK(failures[3] == 0);
  auto outside = remeshed.triangles;
  outside[0] = static_cast<int64_t>(remeshed.vertices.size() / 3);
  PHX_CHECK(certify(remeshed.vertices, outside, value, gradient, tolerance, 1, distance,
                    failures) == PHX_MC_INVALID_INPUT);
  const Surface broken{remeshed.vertices, outside};
  PHX_CHECK(certify(remeshed.vertices, remeshed.triangles, value, gradient, tolerance, 1, distance,
                    failures, &broken, 0.01) == PHX_MC_INVALID_INPUT);
  PHX_CHECK(phx_mc_zero_set_certify(nullptr) == PHX_MC_INVALID_ARGUMENT);
}

// A witness box needs f proved continuous in it by its branch evidence.
// f = 1 / x (a pole, event: a jump where x meets 0) and f = where(x > 0, 1,
// -1) (a jump where the comparison is undecided; its gradient program is 0,
// finite) both have corner values -1 and +1 on [-1, 1]^3 but no zero there,
// so a tetrahedron around the origin as its own carrier has nothing accepted
// from it. The same boxes for f = x (no events, a zero at x = 0) do accept
// carrier triangles.
void witness_needs_continuity() {
  constexpr int64_t kCompareRow = 13, kSelectRow = 14, kJump = 1, kMeetsZero = 0, kUndecided = 3;
  Surface tetrahedron{{0.5, 0.5, 0.5, 0.5, -0.5, -0.5, -0.5, 0.5, -0.5, -0.5, -0.5, 0.5},
                      {0, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2}};
  if (signed_volume(tetrahedron.vertices, tetrahedron.triangles) < 0)
    for (size_t f = 0; f < tetrahedron.triangles.size(); f += 3)
      std::swap(tetrahedron.triangles[f + 1], tetrahedron.triangles[f + 2]);
  Program pole = seeded({}, 4);
  pole.row(kReciprocal, 3, 1, 0, -1, -1, -1, 0);
  pole.outputs = {3};
  pole.events = {kJump, kMeetsZero, 1, 0, -1, -1};
  // grad (1 / x) = (0 - 1 / x^2, 0, 0) with the seed 0 at entry 3.
  Program pole_gradient = seeded({0.0}, 7);
  pole_gradient.row(kSquare, 4, 1, 0, -1, -1, -1, 0);
  pole_gradient.row(kReciprocal, 5, 1, 4, -1, -1, -1, 0);
  pole_gradient.row(kSubtract, 6, 1, 3, -1, 5, -1, 0);
  pole_gradient.outputs = {6, 3, 3};
  // where(x > 0, 1, -1): seeds 0, -1, 1 at 3, 4, 5; x > 0 at 6; select at 7.
  Program step = seeded({0.0, -1.0, 1.0}, 8);
  step.row(kCompareRow, 6, 1, 0, -1, 3, -1, 0);
  step.row(kSelectRow, 7, 1, 6, -1, 4, -1, 1);
  step.outputs = {7};
  step.events = {kJump, kUndecided, 1, 6, -1, -1};
  Program step_gradient = seeded({0.0}, 5);
  step_gradient.row(kAdd, 4, 1, 3, -1, 3, -1, 0);
  step_gradient.outputs = {4, 4, 4};
  Program plane = seeded({0.0}, 5);
  plane.row(kSubtract, 4, 1, 0, -1, 3, -1, 0);
  plane.outputs = {4};
  // grad x = (1, 0, 0): the seeds 1 and 0, copied by adding 0.
  Program plane_gradient = seeded({1.0, 0.0}, 7);
  plane_gradient.row(kAdd, 5, 1, 3, -1, 4, -1, 0);
  plane_gradient.row(kAdd, 6, 1, 4, -1, 4, -1, 0);
  plane_gradient.outputs = {5, 6, 6};
  const std::array<std::pair<const Program*, const Program*>, 3> fields{
      {{&pole, &pole_gradient}, {&step, &step_gradient}, {&plane, &plane_gradient}}};
  for (size_t k = 0; k < fields.size(); ++k) {
    double distance = -1;
    Failures failures{};
    const int32_t status =
        certify(tetrahedron.vertices, tetrahedron.triangles, *fields[k].first, *fields[k].second,
                0.05, 1, distance, failures, &tetrahedron, 0.5);
    PHX_CHECK(status == PHX_MC_OK || status == PHX_MC_UNRESOLVED);
    PHX_CHECK(k == 2 ? failures[3] > 0 : failures[3] == 0);
  }
}

// A surface constructed for a looser tolerance is repaired to a tighter one:
// the refused triangles are split and their midpoints projected until every
// triangle certifies. Once a repair is needed, every triangle is held to 0.8
// of the tolerance too, so the zero set leaves the reverse proof room: both
// directions certify (repaired only to the tolerance itself, the tube's
// reverse bound came out at 0.0089 against 0.008 and the certificate
// refused).
void certify_repairs_locally() {
  const Surface input = uv_sphere(8, 40);
  const Program value = sphere_value(), gradient = sphere_gradient();
  const Remeshed remeshed = construct(input, value, 0.05, 0.3);
  PHX_CHECK(remeshed.status == PHX_MC_OK);
  if (remeshed.status != PHX_MC_OK) return;
  // Sides near 0.3 on the unit sphere leave sagittas near 0.015.
  constexpr double tighter = 0.008;
  double distance = -1, reverse = -1;
  Failures failures{};
  Surface certified;
  const int32_t status = certify(remeshed.vertices, remeshed.triangles, value, gradient, tighter, 1,
                                 distance, failures, nullptr, 0, &certified, nullptr, &reverse);
  std::printf("certify repair: %lld splits, %lld rounds, forward %.6g, reverse %.6g, proof %lld\n",
              static_cast<long long>(failures[4]), static_cast<long long>(failures[5]), distance,
              reverse, static_cast<long long>(failures[8]));
  PHX_CHECK(status == PHX_MC_OK);
  PHX_CHECK(failures[1] > 0 && failures[4] > 0 && failures[5] > 1);
  PHX_CHECK(distance <= tighter && reverse <= tighter && failures[8] > 0);
  PHX_CHECK(certified.triangles.size() > remeshed.triangles.size());
}

// Octahedron subdivided `levels` times onto the unit sphere, every coordinate
// then moved by a deterministic jitter. Only +, *, / and sqrt in a fixed
// order: the carrier is the same binary64 array on every platform.
Surface jittered_octasphere(int levels, double jitter, uint64_t seed) {
  std::vector<Point> points{{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
  std::vector<std::array<int64_t, 3>> triangles{{0, 2, 4}, {2, 1, 4}, {1, 3, 4}, {3, 0, 4},
                                                {2, 0, 5}, {1, 2, 5}, {3, 1, 5}, {0, 3, 5}};
  for (int level = 0; level < levels; ++level) {
    std::map<std::pair<int64_t, int64_t>, int64_t> middle;
    auto split = [&](int64_t a, int64_t b) {
      const auto key = std::minmax(a, b);
      const auto found = middle.find(key);
      if (found != middle.end()) return found->second;
      const Point p = points[static_cast<size_t>(key.first)];
      const Point q = points[static_cast<size_t>(key.second)];
      const Point m{(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, (p[2] + q[2]) / 2};
      const double r = std::sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
      points.push_back({m[0] / r, m[1] / r, m[2] / r});
      return middle[key] = static_cast<int64_t>(points.size()) - 1;
    };
    std::vector<std::array<int64_t, 3>> refined;
    for (const auto& t : triangles) {
      const int64_t ab = split(t[0], t[1]), bc = split(t[1], t[2]), ca = split(t[2], t[0]);
      refined.push_back({t[0], ab, ca});
      refined.push_back({ab, t[1], bc});
      refined.push_back({ca, bc, t[2]});
      refined.push_back({ab, bc, ca});
    }
    triangles = refined;
  }
  uint64_t state = seed;
  Surface surface;
  for (const Point& p : points)
    for (double coordinate : p) {
      state = state * 6364136223846793005ull + 1442695040888963407ull;
      const double unit = static_cast<double>(state >> 11) * 0x1p-53 * 2 - 1;
      surface.vertices.push_back(coordinate + jitter * unit);
    }
  for (const auto& t : triangles)
    surface.triangles.insert(surface.triangles.end(), t.begin(), t.end());
  return surface;
}

// A jittered carrier (every coordinate moved up to 0.01 off the sphere) is
// projected and remeshed within the tolerance, and certified.
void remesh_jittered_carrier() {
  const Surface input = jittered_octasphere(3, 0.01, 1);
  const Program value = sphere_value(), gradient = sphere_gradient();
  constexpr double tolerance = 0.05;
  const Remeshed remeshed = construct(input, value, tolerance, 0.4);
  PHX_CHECK(remeshed.status == PHX_MC_OK);
  if (remeshed.status != PHX_MC_OK) return;
  PHX_CHECK(closed_oriented(remeshed.triangles));
  PHX_CHECK(signed_volume(remeshed.vertices, remeshed.triangles) > 0);
  double distance = -1;
  Failures failures{};
  PHX_CHECK(certify(remeshed.vertices, remeshed.triangles, value, gradient, tolerance,
                    static_cast<int32_t>(remeshed.counters[5]), distance, failures, nullptr, 0,
                    nullptr, nullptr, nullptr, 0.4) == PHX_MC_OK);
  PHX_CHECK(distance <= tolerance);
}

// f = (p - 1)(2 - p) with p = m^0.5 by the real power (opcode 27) and m = x x
// + y y + z z by products, guarded on the power's domain flag (no branch
// events: continuous by the caller's assertion). A box whose m enclosure
// reaches below 0 has the flag's lower end at -1 and a placeholder p.
Program guarded_root() {
  constexpr int64_t kPower = 27;
  Program root = seeded({1.0, 2.0, 0.5}, 15);
  root.row(kMultiply, 6, 3, 0, -1, 0, -1, 0);
  root.row(kReduceSum, 9, 1, 6, -1, -1, 0, 3);
  root.row(kPower, 10, 1, 9, -1, 5, -1, 0);
  root.row(kSubtract, 12, 1, 10, -1, 3, -1, 0);
  root.row(kSubtract, 13, 1, 4, -1, 10, -1, 0);
  root.row(kMultiply, 14, 1, 12, -1, 13, -1, 0);
  root.outputs = {14};
  root.guards = {11};
  return root;
}

// Counterexample to a cover without guards:
// ignoring the guard dropped every box straddling a coordinate plane, down to
// the whole domain. The zeros of guarded_root include the sphere of radius 2,
// about 1 from an octasphere on the unit sphere: the certificate refuses from
// the cover (the gradient here is only a direction, which the cover does not
// read).
void cover_keeps_guarded_boxes() {
  const Program root = guarded_root();
  const Program gradient = sphere_gradient();
  const Surface surface = jittered_octasphere(4, 0.0, 1);
  double distance = -1;
  Failures failures{};
  const int32_t status = certify(surface.vertices, surface.triangles, root, gradient, 0.01, 1,
                                 distance, failures, nullptr, 0, nullptr, nullptr, nullptr, 0.3);
  std::printf("guarded cover: certify %d, leaves outside %lld, proof %lld\n", status,
              static_cast<long long>(failures[7]), static_cast<long long>(failures[8]));
  PHX_CHECK(status == PHX_MC_UNRESOLVED);
  PHX_CHECK(failures[7] != 0 && failures[8] == 0);
}

// A witness box must pass the gated evaluation (review of c44caf2db): a small
// sphere of radius 0.3 (far from every zero, so every triangle fails its
// proof) as its own carrier, with boxes widened by 1.0 so that each holds the
// origin (the guard fails there) and has corners on both sides of the
// sphere of radius 2 (opposite signs). Without the guard check each triangle
// was accepted from the carrier; now none is.
void witness_respects_guards() {
  const Program root = guarded_root();
  const Program gradient = sphere_gradient();
  Surface small = jittered_octasphere(2, 0.0, 1);
  for (double& x : small.vertices)
    x *= 0.3;
  double distance = -1;
  Failures failures{};
  const int32_t status = certify(small.vertices, small.triangles, root, gradient, 0.01, 1, distance,
                                 failures, &small, 1.0);
  PHX_CHECK(status == PHX_MC_UNRESOLVED);
  PHX_CHECK(failures[1] > 0 && failures[3] == 0);
}

// Rebinding a program clears its required continuity (review of c44caf2db):
// with the pointer left set, a rebind would have read "continuous
// everywhere" from events it no longer holds. The program is neither copied
// nor moved, so the pointer cannot dangle or alias a copy.
static_assert(!std::is_copy_constructible_v<IntervalBoxProgram> &&
              !std::is_move_constructible_v<IntervalBoxProgram> &&
              !std::is_copy_assignable_v<IntervalBoxProgram> &&
              !std::is_move_assignable_v<IntervalBoxProgram>);
void rebinding_clears_continuity() {
  const Program value = sphere_value();
  IntervalBoxProgram program;
  PHX_CHECK(value.bind(program));
  PHX_CHECK(program.bind_events(nullptr, 0) == PHX_MC_OK);
  program.require_continuity(&program);
  PHX_CHECK(program.checks_branches());
  PHX_CHECK(value.bind(program));
  PHX_CHECK(!program.checks_branches());
}

// Lens: intersection of the unit balls centered at (0, 0, -+kLensShift),
// f = max(f1, f2) with f1 = |x - c1|^2 - 1, f2 = |x - c2|^2 - 1. The caps meet on
// the circle z = 0 of radius 0.6 with a 106 degree normal turn (a CSG crease).
constexpr double kLensShift = 0.8;
Program lens_value() {
  Program p = seeded({kLensShift, 1.0}, 17);
  p.row(kAdd, 5, 1, 2, -1, 3, -1, 0);       // z + shift
  p.row(kSubtract, 6, 1, 2, -1, 3, -1, 0);  // z - shift
  p.row(kSquare, 7, 2, 0, -1, -1, -1, 0);
  p.row(kReduceSum, 9, 1, 7, -1, -1, 0, 2);
  p.row(kSquare, 10, 1, 5, -1, -1, -1, 0);
  p.row(kSquare, 11, 1, 6, -1, -1, -1, 0);
  p.row(kAdd, 12, 1, 9, -1, 10, -1, 0);
  p.row(kAdd, 13, 1, 9, -1, 11, -1, 0);
  p.row(kSubtract, 14, 1, 12, -1, 4, -1, 0);  // f1
  p.row(kSubtract, 15, 1, 13, -1, 4, -1, 0);  // f2
  p.row(kMaximum, 16, 1, 14, -1, 15, -1, 0);
  p.outputs = {16};
  return p;
}
// grad f = grad f1 where f1 > f2 (z > 0), else grad f2; the hull of both on an
// undecided box.
Program lens_gradient() {
  Program p = seeded({kLensShift, 2.0, 0.0}, 20);
  p.indices = {0, 0, 0};
  p.row(kAdd, 6, 1, 2, -1, 3, -1, 0);
  p.row(kSubtract, 7, 1, 2, -1, 3, -1, 0);
  p.row(kMultiply, 8, 2, 0, -1, 4, 0, 0);  // case 0: grad f2
  p.row(kMultiply, 10, 1, 7, -1, 4, -1, 0);
  p.row(kMultiply, 11, 2, 0, -1, 4, 0, 0);  // case 1: grad f1
  p.row(kMultiply, 13, 1, 6, -1, 4, -1, 0);
  p.row(kCompare, 14, 3, 2, 0, 5, 0, 0);  // z > 0
  p.row(kSelect, 17, 3, 14, -1, 8, -1, 3);
  p.outputs = {17, 18, 19};
  return p;
}
Point lens_point(int ring, int rings, double phi) {
  // Rings 1..rings run down the upper cap to the crease, then up the lower cap.
  const double crease = phx::mc::elementary::acos(kLensShift, kLensShift).lower;
  const bool upper = ring <= rings;
  const double theta = crease * (upper ? ring : 2 * rings - ring) / rings;
  const double z = surface_cosine(theta) - kLensShift;
  return {surface_sine(theta) * surface_cosine(phi), surface_sine(theta) * surface_sine(phi),
          upper ? z : -z};
}
Surface lens_surface(int rings, int segments) {
  Surface s;
  auto add = [&](const Point& p) {
    s.vertices.insert(s.vertices.end(), p.begin(), p.end());
    return static_cast<int64_t>(s.vertices.size() / 3 - 1);
  };
  const int64_t north = add({0, 0, 1 - kLensShift});
  std::vector<std::vector<int64_t>> ring(static_cast<size_t>(2 * rings - 1));
  for (int k = 1; k < 2 * rings; ++k)
    for (int j = 0; j < segments; ++j)
      ring[static_cast<size_t>(k - 1)].push_back(add(lens_point(k, rings, 2 * kPi * j / segments)));
  const int64_t south = add({0, 0, kLensShift - 1});
  auto tri = [&](int64_t a, int64_t b, int64_t c) {
    s.triangles.insert(s.triangles.end(), {a, b, c});
  };
  for (int j = 0; j < segments; ++j) {
    const size_t n = static_cast<size_t>((j + 1) % segments), m = static_cast<size_t>(j);
    tri(north, ring.front()[m], ring.front()[n]);
    for (size_t k = 0; k + 1 < ring.size(); ++k) {
      tri(ring[k][m], ring[k + 1][m], ring[k + 1][n]);
      tri(ring[k][m], ring[k + 1][n], ring[k][n]);
    }
    tri(south, ring.back()[n], ring.back()[m]);
  }
  return s;
}

// Largest angle (degrees) between the normals of two triangles sharing an edge.
double maximum_turn(const std::vector<double>& v, const std::vector<int64_t>& t) {
  auto normal = [&](size_t f) {
    const double* a = &v[3 * static_cast<size_t>(t[f])];
    const double* b = &v[3 * static_cast<size_t>(t[f + 1])];
    const double* c = &v[3 * static_cast<size_t>(t[f + 2])];
    const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    const double w[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    Point n{u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
    const double length = std::hypot(n[0], n[1], n[2]);
    for (double& x : n)
      x /= length;
    return n;
  };
  std::map<std::pair<int64_t, int64_t>, std::vector<size_t>> edges;
  for (size_t f = 0; f < t.size(); f += 3)
    for (size_t k = 0; k < 3; ++k) {
      const int64_t a = t[f + k], b = t[f + (k + 1) % 3];
      edges[{std::min(a, b), std::max(a, b)}].push_back(f);
    }
  double turn = 0;
  for (const auto& [edge, faces] : edges) {
    if (faces.size() != 2) continue;
    const Point n = normal(faces[0]), m = normal(faces[1]);
    const double cosine = std::clamp(n[0] * m[0] + n[1] * m[1] + n[2] * m[2], -1.0, 1.0);
    turn = std::max(turn, std::acos(cosine) * 180 / kPi);
  }
  return turn;
}

// The afba level-0 sphere carrier (radius 0.371) scaled to the unit sphere: a
// graded rosette of 29.1-29.4 degree triangles with edges down to 0.0016
// around (-0.018, 0.738, -0.674), which refuses every single and relaxed
// collapse under the preserve admission.
const std::vector<double> kRosettePoints{
    0x1.eeda6ae2d21c0p-4,  0x1.3250dd65e43d6p-1,  0x1.a3b00cacfb909p-1,  -0x1.1539ba00cd504p-3,
    0x1.28e732f4b620fp-2,  0x1.effd5df9a051fp-1,  0x1.1a1f1704eebbdp-2,  0x1.8c7c41da36572p-3,
    0x1.ea0beccb18aa1p-1,  0x1.04371bd452169p-1,  0x1.f43bcd08d2226p-2,  0x1.7c7eda30a5fd3p-1,
    0x1.eee818a03aa26p-1,  0x1.3948d3559920ap-4,  0x1.3b3a453f17ed2p-2,  0x1.65bd6bb620306p-1,
    0x1.d274fbdf966adp-4,  0x1.74bc80912193fp-1,  0x1.94961f2d94024p-1,  -0x1.25f71de0f3e0cp-2,
    0x1.243605e728a0ap-1,  -0x1.58ae4facd1ae1p-1, -0x1.35de981d47246p-1, -0x1.067eb178479f7p-1,
    -0x1.d2ebac70dec87p-2, -0x1.c449b23d2875fp-1, -0x1.b333bba8ebb8fp-3, -0x1.9aa59ca85d442p-1,
    -0x1.3efc5bc2f02dep-1, -0x1.858b26c3dddbfp-6, -0x1.fec32face981dp-1, -0x1.a96b6cc0af127p-3,
    0x1.57019b7ce1807p-3,  -0x1.63fbe33476659p-1, -0x1.240f5676c4fa6p-1, 0x1.e45da359f5054p-2,
    -0x1.e87d7b2cc9214p-1, -0x1.5f4c4212d333cp-3, -0x1.5c05057b75b94p-2, -0x1.9bb1ce742cf48p-1,
    -0x1.c1c2d1aa0d3d4p-4, 0x1.3db776fae2b83p-1,  -0x1.e463a2eda8133p-1, 0x1.a293598d3c9fep-3,
    0x1.4ed63f7eb314ap-2,  -0x1.76e9f932c9bd7p-1, 0x1.782673623c1ccp-2,  0x1.40ac7e8c23b75p-1,
    -0x1.0c49e0ff5f7ebp-1, 0x1.7b3177608bff0p-4,  0x1.c3f12395360a4p-1,  -0x1.5efa3d1f7f214p-2,
    0x1.289bd88cd786bp-1,  0x1.8cad6d6d155b4p-1,  -0x1.0b5aca318d79bp-4, 0x1.b1cf6a23946a8p-1,
    0x1.226eba51f8332p-1,  -0x1.d76fdb1bcd301p-2, 0x1.9ce816013265fp-1,  0x1.c7dcbaee794c1p-2,
    -0x1.9717944071b25p-2, -0x1.d59b0bee86c68p-1, 0x1.8b71401e2c755p-3,  0x1.877bd2b9a9512p-2,
    0x1.c1ec43500e0d2p-1,  0x1.a2e85cd842e22p-2,  0x1.e3d53cb95eaa9p-1,  -0x1.9f33b82ce78b1p-2,
    0x1.5fbb622e4bdd5p-3,  -0x1.c0c3a62a60e98p-2, -0x1.95f3f4440889bp-2, 0x1.a72547328598dp-1,
    -0x1.21224031d36b8p-2, -0x1.8f16ebc17bc2bp-1, 0x1.2dbb50677f9cap-1,  0x1.1151c5b0c39a0p-3,
    -0x1.e97c56b38993cp-1, 0x1.51d6d6063a479p-2,  0x1.33424e9ccaa0ap-4,  -0x1.4cd46d259462ep-1,
    0x1.922d5bbd5dc3bp-1,  0x1.2a80155ca0a14p-1,  -0x1.5a1fb3fe15c17p-1, 0x1.f703c785b15bcp-2,
    -0x1.2a2dce78bed9dp-4, -0x1.22f300bbbc5c8p-3, 0x1.010e6bc07c6d7p+0,  0x1.be7e68880fd60p-2,
    -0x1.351f538ba2173p-2, 0x1.bd38b7d38b247p-1,  0x1.6511c9f42c247p-5,  -0x1.01f6b8f080fa6p+0,
    -0x1.44affc2f2d413p-3, 0x1.344e15cee2adap-1,  -0x1.a4dc439e91b85p-1, -0x1.744958f89911ap-7,
    -0x1.5dfe212f829c0p-1, -0x1.55aea0e320c9dp-3, -0x1.7f65e977a3085p-1, -0x1.a41641b3288c3p-1,
    0x1.471c09abe96d3p-2,  -0x1.1ca30af5a24f5p-1, -0x1.b6a3b7181eb52p-2, 0x1.30d1c0928a491p-1,
    -0x1.6d2df8c77a297p-1, -0x1.09f6f03cf6ac7p-1, 0x1.a26e20453ec5ep-3,  -0x1.b81d817bc57ccp-1,
    -0x1.7dd7aed8cb54dp-3, 0x1.7374de04c0621p-1,  -0x1.586669a0d0b99p-1, -0x1.e112520b5c729p-5,
    0x1.417b59422c6b1p-1,  -0x1.914f0eb71437fp-1, -0x1.14e8b0cf0884fp-4, 0x1.7024be3a40682p-1,
    -0x1.62728985e2fa9p-1, -0x1.e37497eee1e07p-5, 0x1.87c968f526c11p-1,  -0x1.48e7da2a93fa4p-1,
    -0x1.1e7a06578f006p-5, 0x1.7b720e78c8beep-1,  -0x1.57496a43f9a60p-1, -0x1.4ff0f5b5e1ca1p-6,
    0x1.7c288b984c37fp-1,  -0x1.56cd6167cbe72p-1, -0x1.7a8ba54082a3fp-6, 0x1.79ca2f7b1a8f2p-1,
    -0x1.595e2a2b8fec0p-1, -0x1.4616ac7bd699ep-6, 0x1.7abe0c56886d4p-1,  -0x1.5860f7d3d4065p-1,
    -0x1.7b733a0aee504p-6, 0x1.745bb57536ac2p-1,  -0x1.5f1d57e812aafp-1, -0x1.cd7c68bedcc0dp-7,
    0x1.78a4b2ae9f2a9p-1,  -0x1.5ac9228cf7931p-1, -0x1.196d2e08cc41bp-6, 0x1.7a1c0015c2671p-1,
    -0x1.591b5b621b3e7p-1, -0x1.dcc4084b0f46ep-7, 0x1.7a18505c16649p-1,  -0x1.59274f7947650p-1,
    -0x1.6ddb1ad6c7c71p-7, 0x1.7b0588d4ee328p-1,  -0x1.582bdf17000f3p-1, -0x1.18e172d25be0dp-6,
    0x1.7aacb3bd5ffe2p-1,  -0x1.587e37302d7bap-1, -0x1.1f1ed9e9e9d5bp-6, 0x1.812ab7483756bp-1,
    -0x1.51484d4eb1673p-1, -0x1.96ca428c19d60p-2, 0x1.b7ee1b1a4093ep-1,  -0x1.962458a80720bp-2,
    -0x1.f9c433610cb75p-1, 0x1.2c711184bd531p-2,  -0x1.88c2762fb18dfp-4, -0x1.7535e7b93af33p-1,
    0x1.614d84c139e75p-1,  -0x1.03fd01b7644f5p-2, -0x1.933157b31e546p-1, 0x1.49d29dea4762bp-1,
    0x1.8e531c6b42da1p-3,  -0x1.d6ffe9531fab5p-2, 0x1.d683575467c06p-1,  0x1.38d603a4f55e8p-8,
    -0x1.52f3dc02fc5e8p-2, -0x1.08a4e56bc60d9p-1, -0x1.ab05dda445b51p-1, -0x1.0adc4d05b99f7p-3,
    -0x1.aa5d9559e90a3p-1, -0x1.3132240740c40p-1, -0x1.df03365ef0029p-3, -0x1.5fd7ae5d19a62p-3,
    -0x1.fe57ea82b1eb8p-1, 0x1.08aff7e7e1d67p-1,  -0x1.7ed6317851ec2p-1, -0x1.0324032cf0721p-1,
    0x1.bbb773d6992bbp-1,  -0x1.e71bc2b32f214p-2, -0x1.07fa1c476f699p-2, -0x1.3bde7ac19454bp-3,
    0x1.5d12ee23f9477p-2,  -0x1.e889a7d475336p-1, 0x1.c2462ca517c2ep-3,  0x1.b6e31a4d2c469p-4,
    -0x1.003f79aea7b1ep+0, 0x1.0737baa1a23b5p-2,  -0x1.b64404c08465ap-2, -0x1.cce057712edaap-1,
    -0x1.3278b5811ee38p-7, 0x1.677a33e7b8ab2p-1,  -0x1.6e100028dfe34p-1, -0x1.aae47cc5181d6p-12,
    0x1.77a8e678cb6ecp-1,  -0x1.5bcaa804c8d40p-1, 0x1.cc7e47085c51ep-7,  0x1.7f4152df2dee8p-1,
    -0x1.53c29719c157ep-1, 0x1.5514ccd043626p-5,  0x1.7766e6047b359p-1,  -0x1.5b7486e53c7a5p-1,
    0x1.67185b39f91e8p-7,  0x1.92cb1c6b2dd11p-1,  -0x1.3c733d4d25fadp-1, 0x1.35b782e21ece9p-4,
    0x1.86eae5fab735bp-1,  -0x1.47ede0040dcb2p-1, 0x1.255986670b4d8p-3,  0x1.9dafafac3df0fp-1,
    -0x1.2cc20289cf6bfp-1, 0x1.e09ee90a7fcc7p-4,  0x1.6b34a9c1ca917p-1,  -0x1.67126f30a0320p-1,
    0x1.03dcccc8b916ep-3,  0x1.2106a2082a38fp-1,  -0x1.a86d82892f41dp-1, -0x1.215da30f53b98p-4,
    0x1.b663bef97d458p-1,  -0x1.0e1f5008e8a5bp-1, -0x1.44bc84f605a98p-4, 0x1.f94d1dc0508fdp-1,
    -0x1.1a6e2aa72b64ap-2, 0x1.2f71f9f20ba02p-1,  0x1.483c747cf8a91p-7,  -0x1.b5da3ae38bb9dp-1,
    0x1.92491fdd0eb43p-1,  -0x1.ee1564b519c7bp-3, -0x1.3981a2d50ebcep-1, 0x1.e5bd5882747e0p-2,
    0x1.82aa2403130c3p-2,  -0x1.a8b5303ae0f4ep-1, 0x1.9b0bea8db080cp-1,  0x1.6c77c8d6eb7dfp-2,
    -0x1.1bbb89267ca71p-1, 0x1.99fc66b5a9e84p-2,  0x1.6ed2af77f6d3cp-1,  -0x1.3c6f22c83565ep-1,
    0x1.60f6f85cbbdbbp-1,  0x1.69b4888837a53p-1,  -0x1.2e1a711f02a63p-2, -0x1.11bacb87e81b1p-4,
    0x1.05a49b1139b46p+0,  0x1.66f79a4dc4832p-3,  0x1.6158522ee03a9p-2,  0x1.ed0218167a92fp-1,
    -0x1.6ca7986b488edp-3, 0x1.05fd2ae034fbdp+0,  -0x1.50323c2acbcb7p-6, -0x1.9ff869c30b015p-3,
    0x1.e263e3cc86963p-1,  0x1.afbd1108acd3cp-2,  -0x1.7220e24775550p-4, 0x1.9c956a31e7721p-1,
    0x1.0487406aca354p-1,  0x1.b0f400e9f564fp-2,  0x1.5f064c3baf1afp-1,  0x1.867efa1af3b5fp-1,
    0x1.3a4b84e909539p-4,
};
const std::vector<int64_t> kRosetteTriangles{
    0,  1,  2,  3,  0,  2,  4,  5,  6,  5,  3,  2,  7,  8,  9,  10, 9,  11, 7,  9,  12, 10, 12, 9,
    11, 13, 10, 10, 13, 14, 15, 14, 13, 13, 16, 15, 1,  0,  17, 0,  18, 17, 1,  17, 16, 15, 16, 17,
    17, 18, 19, 17, 19, 15, 8,  20, 9,  11, 9,  20, 0,  21, 18, 0,  3,  21, 4,  6,  22, 23, 13, 11,
    23, 16, 13, 11, 20, 24, 23, 11, 24, 20, 25, 24, 25, 26, 24, 23, 24, 26, 25, 27, 26, 2,  1,  28,
    28, 1,  16, 23, 28, 16, 23, 26, 28, 6,  5,  29, 29, 5,  2,  6,  29, 27, 27, 29, 26, 29, 2,  28,
    29, 28, 26, 6,  27, 22, 20, 8,  30, 20, 30, 25, 30, 31, 25, 25, 31, 27, 31, 22, 27, 12, 32, 7,
    33, 32, 12, 34, 35, 33, 32, 33, 35, 34, 36, 37, 36, 38, 37, 36, 39, 38, 40, 41, 42, 38, 39, 40,
    42, 41, 43, 40, 42, 44, 44, 38, 40, 44, 42, 45, 42, 43, 46, 42, 46, 45, 45, 47, 48, 45, 46, 47,
    49, 41, 48, 43, 41, 49, 43, 49, 46, 49, 48, 47, 46, 49, 47, 50, 48, 41, 40, 50, 41, 40, 39, 50,
    36, 34, 51, 12, 10, 52, 52, 10, 14, 33, 12, 52, 34, 33, 53, 34, 53, 51, 33, 52, 53, 15, 54, 14,
    19, 54, 15, 52, 14, 54, 54, 53, 52, 51, 53, 55, 55, 54, 19, 54, 55, 53, 32, 56, 7,  8,  7,  57,
    30, 8,  57, 7,  56, 57, 58, 32, 35, 58, 56, 32, 30, 59, 31, 30, 57, 59, 31, 60, 22, 59, 60, 31,
    61, 35, 34, 61, 34, 37, 58, 35, 61, 58, 61, 62, 56, 63, 57, 56, 58, 63, 63, 59, 57, 63, 58, 62,
    38, 64, 37, 38, 44, 64, 45, 48, 65, 44, 45, 65, 64, 44, 65, 66, 48, 50, 48, 66, 65, 65, 67, 64,
    66, 67, 65, 39, 68, 50, 50, 68, 66, 66, 69, 67, 70, 69, 68, 66, 68, 69, 71, 64, 67, 70, 71, 69,
    67, 69, 71, 61, 37, 72, 62, 61, 72, 37, 64, 72, 72, 64, 71, 36, 73, 39, 36, 51, 73, 68, 73, 70,
    73, 68, 39, 51, 55, 74, 74, 70, 73, 73, 51, 74, 75, 63, 62, 76, 60, 59, 76, 59, 63, 75, 76, 63,
    62, 72, 77, 75, 62, 77, 78, 76, 75, 78, 75, 77, 71, 70, 79, 72, 71, 79, 77, 72, 79, 78, 77, 79,
    80, 78, 79, 19, 18, 81, 21, 81, 18, 55, 19, 81, 55, 81, 74, 82, 70, 74, 82, 79, 70, 79, 82, 80,
    81, 21, 82, 81, 82, 74, 4,  22, 83, 83, 22, 60, 76, 83, 60, 76, 78, 83, 78, 80, 84, 83, 84, 4,
    83, 78, 84, 85, 5,  4,  5,  85, 3,  85, 21, 3,  84, 85, 4,  21, 86, 82, 86, 80, 82, 80, 86, 84,
    86, 21, 85, 85, 84, 86,
};

// Coarsening that carrier toward a length 300 times the rosette core's edges
// (and a tolerance loose enough for that length): the core is absorbed, so no
// edge of its scale survives. Every triangle and the tube are certified, but
// at edges of half the radius the zero set lies farther from the surface
// than the tube's clearance reaches: the cover within rho leaves leaves
// outside, and the cover alone within the tolerance certifies (proof 2), its
// bound at least the sampled distance from the sphere to the surface.
void remesh_coarsening_absorbs_rosette() {
  PHX_CHECK(signed_volume(kRosettePoints, kRosetteTriangles) > 0);
  PHX_CHECK(minimum_angle(kRosettePoints, kRosetteTriangles) < 29.2);
  const Program value = sphere_value(), gradient = sphere_gradient();
  constexpr double tolerance = 0.1, edge = 0.5;
  const Remeshed remeshed = construct({kRosettePoints, kRosetteTriangles}, value, tolerance, edge);
  PHX_CHECK(remeshed.status == PHX_MC_OK);
  if (remeshed.status != PHX_MC_OK) return;
  PHX_CHECK(remeshed.counters[4] == 0);
  PHX_CHECK(remeshed.counters[5] == 1);
  PHX_CHECK(closed_oriented(remeshed.triangles));
  PHX_CHECK(signed_volume(remeshed.vertices, remeshed.triangles) > 0);
  PHX_CHECK(minimum_angle(remeshed.vertices, remeshed.triangles) >= 30.0);
  double distance = -1, reverse = -1;
  Failures failures{};
  PHX_CHECK(certify(remeshed.vertices, remeshed.triangles, value, gradient, tolerance, 1, distance,
                    failures, nullptr, 0, nullptr, nullptr, &reverse, edge) == PHX_MC_OK);
  PHX_CHECK(failures[0] == 0 && failures[1] == 0 && failures[6] == 0 && failures[7] == 0 &&
            failures[8] == 2);
  double sampled = 0;
  for (int i = 0; i <= 40; ++i)
    for (int j = 0; j < 80; ++j) {
      const Point p = sphere_point(kPi * i / 40, 2 * kPi * j / 80);
      double nearest = kInfinity;
      for (size_t f = 0; f < remeshed.triangles.size(); f += 3) {
        const auto at = [&](size_t k) {
          const size_t v = 3 * static_cast<size_t>(remeshed.triangles[f + k]);
          return Point{remeshed.vertices[v], remeshed.vertices[v + 1], remeshed.vertices[v + 2]};
        };
        nearest = std::min(nearest, triangle_distance(p, at(0), at(1), at(2)));
      }
      sampled = std::max(sampled, nearest);
    }
  std::printf("rosette cover proof: reverse %.4g sampled %.4g\n", reverse, sampled);
  PHX_CHECK(reverse >= sampled && reverse < tolerance);
  double shortest = std::numeric_limits<double>::infinity();
  const auto& t = remeshed.triangles;
  for (size_t f = 0; f < t.size(); f += 3)
    for (size_t k = 0; k < 3; ++k) {
      const double* p = &remeshed.vertices[3 * static_cast<size_t>(t[f + k])];
      const double* q = &remeshed.vertices[3 * static_cast<size_t>(t[f + (k + 1) % 3])];
      shortest = std::min(shortest, std::hypot(q[0] - p[0], q[1] - p[1], q[2] - p[2]));
    }
  // The rosette core's edges reach 0.0016 (0.003 of the requested length);
  // no edge of that scale survives.
  PHX_CHECK(shortest > 0.2 * edge);
  PHX_CHECK(remeshed.vertices.size() < kRosettePoints.size());
}

// The crease of a CSG lens (input dihedral above 45 degrees) is a feature:
// its vertices stay on it and its edges are neither split nor flipped, so the
// sharp turn survives, while the rest of the lens is remeshed and certified
// within the tolerance. The kept crease triangles are accepted from the
// carrier by witness boxes (their boxes widened by the tolerance, which
// straddle the zero set), at those boxes' diagonals: beyond the tolerance,
// and flagged.
void remesh_lens_crease() {
  const Surface input = lens_surface(4, 24);
  PHX_CHECK(signed_volume(input.vertices, input.triangles) > 0);
  PHX_CHECK(maximum_turn(input.vertices, input.triangles) > 100);
  const Program value = lens_value(), gradient = lens_gradient();
  constexpr double tolerance = 0.02;
  const Remeshed remeshed = construct(input, value, tolerance, 0.2);
  PHX_CHECK(remeshed.status == PHX_MC_OK);
  if (remeshed.status != PHX_MC_OK) return;
  const double turn = maximum_turn(remeshed.vertices, remeshed.triangles);
  double distance = -1, reverse = -1;
  Failures failures{};
  std::vector<uint8_t> carried;
  Surface certified;
  const int32_t status = certify(remeshed.vertices, remeshed.triangles, value, gradient, tolerance,
                                 static_cast<int32_t>(remeshed.counters[5]), distance, failures,
                                 &input, tolerance, &certified, &carried, &reverse);
  std::printf(
      "lens crease: %lld -> %lld triangles, max turn %.1f deg, below %lld, above %lld, "
      "certify %d distance %.3g refusals %lld %lld %lld kept %lld splits %lld\n",
      static_cast<long long>(input.triangles.size() / 3),
      static_cast<long long>(remeshed.triangles.size() / 3), turn,
      static_cast<long long>(remeshed.counters[4]), static_cast<long long>(remeshed.counters[6]),
      status, distance, static_cast<long long>(failures[0]), static_cast<long long>(failures[1]),
      static_cast<long long>(failures[2]), static_cast<long long>(failures[3]),
      static_cast<long long>(failures[4]));
  // The forward certificate carries the crease triangles and the tube
  // refuses there; the cover alone within the tolerance proves the zero set
  // -> surface direction (proof 2).
  PHX_CHECK(failures[3] > 0);
  PHX_CHECK(closed_oriented(remeshed.triangles));
  PHX_CHECK(status == PHX_MC_OK);
  PHX_CHECK(failures[6] > 0 && failures[7] == 0 && failures[8] == 2 && failures[9] > 0);
  PHX_CHECK(reverse >= 0 && reverse < tolerance);
  PHX_CHECK(turn > 100);
  // Carried triangles are flagged and accepted at their witness boxes'
  // diagonals (each triangle's box widened by the tolerance): the forward
  // distance is the widest of them.
  int64_t flagged = 0;
  double widest = 0;
  for (size_t t = 0; t < carried.size(); ++t) {
    flagged += carried[t];
    if (carried[t] == 0) continue;
    double low[3], high[3];
    for (size_t d = 0; d < 3; ++d) {
      low[d] = kInfinity;
      high[d] = -kInfinity;
      for (size_t k = 0; k < 3; ++k) {
        const double x =
            certified.vertices[3 * static_cast<size_t>(certified.triangles[3 * t + k]) + d];
        low[d] = std::min(low[d], x - tolerance);
        high[d] = std::max(high[d], x + tolerance);
      }
    }
    widest = std::max(widest, std::hypot(high[0] - low[0], high[1] - low[1], high[2] - low[2]));
  }
  PHX_CHECK(flagged == failures[3]);
  // The native diagonal is rounded up; hypot is within an ulp of exact.
  PHX_CHECK(distance > tolerance && distance >= widest * (1 - 1e-12) &&
            distance <= widest * (1 + 1e-12));
  // The same cover under a budget below the boxes it evaluates: refused
  // before the run exceeds it, reported as -2, no result.
  const int64_t evaluated = failures[9];
  std::printf("lens cover proof: reverse %.4g, %lld boxes evaluated\n", reverse,
              static_cast<long long>(evaluated));
  PHX_CHECK(certify(remeshed.vertices, remeshed.triangles, value, gradient, tolerance,
                    static_cast<int32_t>(remeshed.counters[5]), distance, failures, &input,
                    tolerance, nullptr, nullptr, nullptr, 0.3, evaluated / 2) == PHX_MC_UNRESOLVED);
  PHX_CHECK(failures[7] == -2 && failures[8] == 0 && failures[9] <= evaluated / 2);
}

// The tube of an octasphere with corners on the unit sphere (2,048
// triangles): certified with caps clear of the mesh (rho > 0), and its
// reverse bound is at least the brute-force distance from sampled sphere
// points to the mesh, and within a few sagittas. With the orientation
// reversed every w_i points against grad f, and no round certifies.
void tube_cases() {
  using phx::mc::remesh::certify_tube;
  using phx::mc::remesh::Triangle;
  using phx::mc::remesh::TubeCertificate;
  IntervalBoxProgram value, gradient;
  PHX_CHECK(sphere_value().bind(value));
  PHX_CHECK(sphere_gradient().bind(gradient));
  const Surface surface = jittered_octasphere(4, 0.0, 1);
  std::vector<Point> points(surface.vertices.size() / 3);
  for (size_t v = 0; v < points.size(); ++v)
    points[v] = {surface.vertices[3 * v], surface.vertices[3 * v + 1], surface.vertices[3 * v + 2]};
  std::vector<Triangle> triangles(surface.triangles.size() / 3);
  for (size_t t = 0; t < triangles.size(); ++t)
    triangles[t] = {surface.triangles[3 * t], surface.triangles[3 * t + 1],
                    surface.triangles[3 * t + 2]};
  TubeCertificate certificate;
  PHX_CHECK(certify_tube(points, triangles, value, gradient, 1, 0.05, 0.01, certificate) ==
            PHX_MC_OK);
  PHX_CHECK(certificate.refused == 0 && certificate.rho > 0);
  double sampled = 0;
  for (int i = 1; i < 40; ++i)
    for (int j = 0; j < 80; ++j) {
      const Point p = sphere_point(kPi * i / 40, 2 * kPi * j / 80);
      double nearest = std::numeric_limits<double>::infinity();
      for (const Triangle& f : triangles)
        nearest = std::min(nearest, triangle_distance(p, points[static_cast<size_t>(f[0])],
                                                      points[static_cast<size_t>(f[1])],
                                                      points[static_cast<size_t>(f[2])]));
      sampled = std::max(sampled, nearest);
    }
  std::printf("tube: rho %.3g reverse %.3g sampled %.3g rounds %lld\n", certificate.rho,
              certificate.reverse, sampled, static_cast<long long>(certificate.rounds));
  PHX_CHECK(certificate.reverse >= sampled);
  // The tube refines its residual toward the tolerance (0.01).
  PHX_CHECK(certificate.reverse <= 0.01);
  TubeCertificate reversed;
  PHX_CHECK(certify_tube(points, triangles, value, gradient, -1, 0.05, 0.01, reversed) ==
            PHX_MC_UNRESOLVED);
  PHX_CHECK(reversed.refused == static_cast<int64_t>(triangles.size()));
}

// Branch evidence gates the triangle proofs. f = x + select(x > 0, c, -c)
// (c = 0.05) has no zero at all, but its enclosure over a triangle in the
// plane x = 0 is [-c, c] with |grad f| = 1, so without evidence the distance
// proof bounds that triangle by about c; with f's events (a jump where the
// comparison is undecided) required continuous, it refuses. f = x + 0.1 |y|
// is continuous with a kink at y = 0: its gradient enclosure still gives a
// transversal sign over a triangle crossing the kink, which smoothness (its
// kink event) withholds once required.
void branch_evidence_gates_admission() {
  constexpr int64_t kCompareRow = 13, kSelectRow = 14, kAbsoluteRow = 20, kJump = 1, kKink = 0,
                    kMeetsZero = 0, kUndecided = 3;
  constexpr double c = 0.05;
  Program jump = seeded({0.0, -c, c}, 9);
  jump.row(kCompareRow, 6, 1, 0, -1, 3, -1, 0);
  jump.row(kSelectRow, 7, 1, 6, -1, 4, -1, 1);
  jump.row(kAdd, 8, 1, 0, -1, 7, -1, 0);
  jump.outputs = {8};
  jump.events = {kJump, kUndecided, 1, 6, -1, -1};
  // grad = (1, 0, 0): seeds 1 and 0 copied by adding 0.
  Program unit_x = seeded({1.0, 0.0}, 7);
  unit_x.row(kAdd, 5, 1, 3, -1, 4, -1, 0);
  unit_x.row(kAdd, 6, 1, 4, -1, 4, -1, 0);
  unit_x.outputs = {5, 6, 6};
  const Point a{0, 0, 0}, b{0, 1, 0}, d{0, 0, 1};
  for (const bool required : {false, true}) {
    IntervalBoxProgram value, gradient;
    PHX_CHECK(jump.bind(value) && unit_x.bind(gradient));
    PHX_CHECK(value.bind_events(jump.events.data(), 1) == PHX_MC_OK);
    if (required) {
      value.require_continuity(&value);
      gradient.require_continuity(&value);
    }
    const ZeroSetBandAdmission admission(value, gradient, 0.1, 1);
    const double bound = admission.distance_bound(a, b, d, evidence_of(admission, a, b, d));
    PHX_CHECK(required ? bound == kInfinity : bound <= 2 * c);
  }
  Program kink = seeded({0.1}, 7);
  kink.row(kAbsoluteRow, 4, 1, 1, -1, -1, -1, 0);
  kink.row(kMultiply, 5, 1, 4, -1, 3, -1, 0);
  kink.row(kAdd, 6, 1, 0, -1, 5, -1, 0);
  kink.outputs = {6};
  kink.events = {kKink, kMeetsZero, 1, 1, -1, -1};
  // grad = (1, [-0.1, 0.1], 0): the hull of both sides of the kink.
  Program hull = seeded({1.0, 0.0, 0.0}, 9);
  hull.lower[4] = -0.1;
  hull.upper[4] = 0.1;
  hull.row(kAdd, 6, 1, 3, -1, 5, -1, 0);
  hull.row(kAdd, 7, 1, 4, -1, 5, -1, 0);
  hull.row(kAdd, 8, 1, 5, -1, 5, -1, 0);
  hull.outputs = {6, 7, 8};
  const Point p{0, -0.5, 0}, q{0, 0.5, 0}, r{0, 0, 1};
  for (const bool required : {false, true}) {
    IntervalBoxProgram value, gradient;
    PHX_CHECK(kink.bind(value) && hull.bind(gradient));
    PHX_CHECK(value.bind_events(kink.events.data(), 1) == PHX_MC_OK);
    if (required) {
      value.require_continuity(&value);
      gradient.require_continuity(&value);
    }
    const ZeroSetBandAdmission admission(value, gradient, 0.1, 1);
    PHX_CHECK(admission.transversal_sign(p, q, r) == (required ? 0 : 1));
  }
}

// Counterexample to tube proofs without branch evidence:
// f = s - 1 for s < 1.05 and s - 1.1 for s >= 1.05 (s =
// |x|^2) with gradient 2x and its honest jump event. Its zeros are the unit
// sphere and the sphere of radius sqrt(1.1) ~ 1.0488, at least 0.0488 from an
// octasphere on the unit sphere; prisms of length 0.3 cross the jump. The
// certificate must not report a reverse distance below that: it refuses.
void jump_beyond_the_surface_refuses() {
  constexpr int64_t kCompareRow = 13, kSelectRow = 14, kJump = 1, kUndecided = 3;
  Program step = seeded({1.0, 1.05, 1.1}, 14);
  step.row(kSquare, 6, 3, 0, -1, -1, -1, 0);
  step.row(kReduceSum, 9, 1, 6, -1, -1, 0, 3);
  step.row(kSubtract, 10, 1, 9, -1, 3, -1, 0);
  step.row(kSubtract, 11, 1, 9, -1, 5, -1, 0);
  step.row(kCompareRow, 12, 1, 9, -1, 4, -1, 1);
  step.row(kSelectRow, 13, 1, 12, -1, 10, -1, 1);
  step.outputs = {13};
  step.events = {kJump, kUndecided, 1, 12, -1, -1};
  const Program gradient = sphere_gradient();
  const Surface surface = jittered_octasphere(4, 0.0, 1);
  double distance = -1, reverse = -1;
  Failures failures{};
  const int32_t status = certify(surface.vertices, surface.triangles, step, gradient, 0.01, 1,
                                 distance, failures, nullptr, 0, nullptr, nullptr, &reverse, 0.3);
  std::printf(
      "jump beyond the surface: certify %d, refusals %lld %lld %lld, tube refused %lld, "
      "leaves outside %lld\n",
      status, static_cast<long long>(failures[0]), static_cast<long long>(failures[1]),
      static_cast<long long>(failures[2]), static_cast<long long>(failures[6]),
      static_cast<long long>(failures[7]));
  PHX_CHECK(status == PHX_MC_UNRESOLVED);
}

// box_reach is an outward bound of the distance from a box to the mesh. A
// tetrahedron whose bottom face lies on z = 0 under the boxes: a point at
// height 0.1 is exactly 0.1 from it, and the box [0.2, 0.3]^2 x [0.1, 0.2]
// reaches exactly 0.2 (its top corners project into the face). A leaf whose
// exact distance sits at or just above a radius D is never within D.
void box_reach_bounds_distance() {
  using phx::mc::remesh::box_reach;
  using phx::mc::remesh::MeshSource;
  using phx::mc::remesh::Triangle;
  MeshSource mesh;
  PHX_CHECK(mesh.bind({{-1, -1, 0}, {3, -1, 0}, {-1, 3, 0}, {0, 0, -1}},
                      {Triangle{0, 2, 1}, Triangle{0, 1, 3}, Triangle{1, 2, 3},
                       Triangle{2, 0, 3}}) == PHX_MC_OK);
  const double at_point = box_reach(mesh, {0.25, 0.25, 0.1}, {0.25, 0.25, 0.1});
  PHX_CHECK(at_point >= 0.1 && at_point <= 0.1 * (1 + 1e-14));
  const double at_box = box_reach(mesh, {0.2, 0.2, 0.1}, {0.3, 0.3, 0.2});
  PHX_CHECK(at_box >= 0.2 && at_box < 0.25);
  // Exact distance 0.2 against D = 0.2 and D = next_down(0.2): not within.
  PHX_CHECK(!(at_box < 0.2) && !(at_box < std::nextafter(0.2, 0.0)));
  // A degenerate box is refused (+inf), never accepted.
  PHX_CHECK(box_reach(mesh, {0.3, 0.2, 0.1}, {0.2, 0.3, 0.2}) == kInfinity);
  // At a mesh vertex (barycentric weights such as (0, 1, 0)) the bound is
  // finite and tiny, not refused when 1 - s rounds below 0 at s = 1.
  for (const Point& v : mesh.points()) {
    const double at_vertex = box_reach(mesh, v, v);
    std::printf("box_reach at vertex: %.3g\n", at_vertex);
    // A few roundings of coordinates up to 3 in size.
    PHX_CHECK(at_vertex >= 0 && at_vertex <= 1e-14);
  }
}

// A constant workspace enclosure spanning [-1e308, +1e308] has exact midpoint 0;
// computing lower + (upper - lower) / 2 would overflow to +inf and break oracle
// projection inside phx_mc_zero_set_remesh.
void extreme_finite_seed_midpoint_no_overflow() {
  Program value = seeded({1.0, 0.0}, 11);
  value.lower[4] = -1.0e308;
  value.upper[4] = 1.0e308;
  value.row(kSquare, 5, 3, 0, -1, -1, -1, 0);
  value.row(kReduceSum, 8, 1, 5, -1, -1, 0, 3);
  value.row(kSubtract, 9, 1, 8, -1, 3, -1, 0);
  value.row(kAdd, 10, 1, 9, -1, 4, -1, 0);
  value.outputs = {10};
  const Surface input = uv_sphere(8, 24);
  const Remeshed remeshed = construct(input, value, 0.05, 0.3);
  PHX_CHECK(remeshed.status == PHX_MC_OK);
  PHX_CHECK(!remeshed.triangles.empty());
}

}  // namespace

int main() {
  sphere_cases();
  rebinding_clears_continuity();
  torus_cases();
  near_band_distance_cases();
  cover_keeps_guarded_boxes();
  whole_piece_bracketing_cases();
  remesh_sphere_carrier();
  certify_refusals();
  witness_needs_continuity();
  witness_respects_guards();
  certify_repairs_locally();
  remesh_jittered_carrier();
  remesh_coarsening_absorbs_rosette();
  remesh_lens_crease();
  tube_cases();
  box_reach_bounds_distance();
  branch_evidence_gates_admission();
  jump_beyond_the_surface_refuses();
  extreme_finite_seed_midpoint_no_overflow();
  return phx::mc::test::finish("test_zero_set_admission");
}
