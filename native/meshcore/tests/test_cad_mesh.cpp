// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <tuple>
#include <vector>

#include "cad_faces.hpp"
#include "cad_mesh.hpp"
#include "check.hpp"
#include "predicates.hpp"
#include "cad_quadric_model.inc"

namespace {

using phx::mc::CadCurveDiscretization;
using phx::mc::CadFaceMesh;
using phx::mc::cad::CadGeometry;
static_assert(sizeof(phx_mc_cad_face_failure) == 144);
static_assert(offsetof(phx_mc_cad_face_failure, face) == 0);
static_assert(offsetof(phx_mc_cad_face_failure, loop) == 4);
static_assert(offsetof(phx_mc_cad_face_failure, use) == 8);
static_assert(offsetof(phx_mc_cad_face_failure, axis) == 12);
static_assert(offsetof(phx_mc_cad_face_failure, reason) == 16);
static_assert(offsetof(phx_mc_cad_face_failure, turns) == 24);
static_assert(offsetof(phx_mc_cad_face_failure, parameter) == 32);
static_assert(offsetof(phx_mc_cad_face_failure, triangle) == 40);
static_assert(offsetof(phx_mc_cad_face_failure, bad_size) == 44);
static_assert(offsetof(phx_mc_cad_face_failure, bad_angle) == 48);
static_assert(offsetof(phx_mc_cad_face_failure, refusal_kind) == 52);
static_assert(offsetof(phx_mc_cad_face_failure, curve) == 56);
static_assert(offsetof(phx_mc_cad_face_failure, curve_segment) == 60);
static_assert(offsetof(phx_mc_cad_face_failure, candidate_uv) == 64);
static_assert(offsetof(phx_mc_cad_face_failure, triangle_uv) == 80);
static_assert(offsetof(phx_mc_cad_face_failure, segment_parameters) == 128);

struct PlaneWithHole {
  std::vector<int32_t> kinds, surface_nodes, curve_nodes, pcurve_nodes;
  std::vector<int64_t> integer_offsets{0}, integers, real_offsets{0};
  std::vector<double> reals;
  std::vector<double> corners, ranges, use_ranges;
  std::vector<int32_t> curve_corners, use_entities;
  std::vector<int8_t> use_kinds, senses;
  std::vector<int64_t> loop_offsets{0, 4, 8}, region_offsets{0};
  std::vector<int32_t> loop_surfaces{0, 0};
  std::vector<int8_t> orientation{1};
  std::vector<double> periods{0, 0}, domains{-2, 2, -2, 2};
  std::vector<int64_t> sample_offsets{0};
  std::vector<double> samples;

  int32_t add(const char* name, const std::vector<double>& values) {
    const int32_t kind = phx::mc::cad::template_index(name);
    PHX_CHECK(kind >= 0);
    kinds.push_back(PHX_MC_CAD_NODE_TEMPLATE);
    integers.push_back(kind);
    integer_offsets.push_back(static_cast<int64_t>(integers.size()));
    reals.insert(reals.end(), values.begin(), values.end());
    real_offsets.push_back(static_cast<int64_t>(reals.size()));
    return static_cast<int32_t>(kinds.size() - 1);
  }
  int32_t mapped(int32_t surface, int32_t pcurve) {
    kinds.push_back(PHX_MC_CAD_NODE_SURFACE_MAPPED);
    integers.insert(integers.end(), {surface, pcurve});
    integer_offsets.push_back(static_cast<int64_t>(integers.size()));
    real_offsets.push_back(static_cast<int64_t>(reals.size()));
    return static_cast<int32_t>(kinds.size() - 1);
  }

  PlaneWithHole() {
    surface_nodes.push_back(add("plane", {0, 0, 0, 1, 0, 0, 0, 1, 0}));
    const std::array<std::array<double, 2>, 8> p{
        {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}, {-0.3, -0.3}, {-0.3, 0.3}, {0.3, 0.3}, {0.3, -0.3}}};
    for (const auto& q : p)
      corners.insert(corners.end(), {q[0], q[1], 0});
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t j = i < 4 ? (i + 1) % 4 : 4 + (i - 3) % 4;
      const double dx = p[j][0] - p[i][0], dy = p[j][1] - p[i][1];
      curve_nodes.push_back(add("line3", {p[i][0], p[i][1], 0, dx, dy, 0}));
      pcurve_nodes.push_back(add("line2", {p[i][0], p[i][1], dx, dy}));
      curve_corners.insert(curve_corners.end(), {i, j});
      ranges.insert(ranges.end(), {0, 1});
      use_ranges.insert(use_ranges.end(), {0, 1});
      use_entities.push_back(i);
      use_kinds.push_back(0);
      senses.push_back(1);
      for (int k = 0; k <= 8; ++k)
        samples.push_back(k / 8.0);
      sample_offsets.push_back(static_cast<int64_t>(samples.size()));
    }
  }

  phx_mc_cad_model model() const {
    phx_mc_cad_model m{};
    m.node_count = static_cast<int64_t>(kinds.size());
    m.node_kinds = kinds.data();
    m.node_integer_offsets = integer_offsets.data();
    m.node_integers = integers.data();
    m.node_real_offsets = real_offsets.data();
    m.node_reals = reals.data();
    m.corner_count = 8;
    m.corner_points = corners.data();
    m.surface_count = 1;
    m.surface_nodes = surface_nodes.data();
    m.surface_orientations = orientation.data();
    m.surface_periods = periods.data();
    m.surface_parameter_domains = domains.data();
    m.curve_count = 8;
    m.curve_nodes = curve_nodes.data();
    m.curve_corners = curve_corners.data();
    m.curve_ranges = ranges.data();
    m.loop_count = 2;
    m.loop_use_offsets = loop_offsets.data();
    m.loop_surfaces = loop_surfaces.data();
    m.use_count = 8;
    m.use_kinds = use_kinds.data();
    m.use_entities = use_entities.data();
    m.use_senses = senses.data();
    m.use_ranges = use_ranges.data();
    m.use_pcurve_nodes = pcurve_nodes.data();
    m.region_surface_offsets = region_offsets.data();
    return m;
  }
};

bool angle_ok(const std::array<double, 3>& p, const std::array<double, 3>& q,
              const std::array<double, 3>& r) {
  const std::array<double, 3> a{q[0] - p[0], q[1] - p[1], q[2] - p[2]};
  const std::array<double, 3> b{r[0] - p[0], r[1] - p[1], r[2] - p[2]};
  const double dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const double aa = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
  const double bb = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
  return aa > 0 && bb > 0 &&
         dot / std::sqrt(aa * bb) <= std::cos(25.0 * 3.14159265358979323846 / 180) + 1e-12;
}

void check_angle(const std::array<double, 3>& p, const std::array<double, 3>& q,
                 const std::array<double, 3>& r) {
  PHX_CHECK(angle_ok(p, q, r));
}

void check_loop(const CadFaceMesh& mesh, std::size_t begin, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) {
    const auto& edge = mesh.boundary_edges[begin + i];
    const auto& next = mesh.boundary_edges[begin + (i + 1) % count];
    PHX_CHECK(edge.vertices[1] == next.vertices[0]);
  }
}

void plane_with_hole() {
  PlaneWithHole fixture;
  // The following use starts one ulp away from the preceding use's end.
  // Closure must choose the preceding endpoint for this corner occurrence.
  const auto offset = fixture.real_offsets[fixture.pcurve_nodes[1]];
  fixture.reals[offset] = std::nextafter(fixture.reals[offset], 2.0);
  const phx_mc_cad_model model = fixture.model();
  CadGeometry geometry;
  PHX_CHECK(geometry.bind(model) == PHX_MC_OK);
  const CadCurveDiscretization curves{fixture.sample_offsets.data(), fixture.samples.data()};
  PHX_CHECK(phx::mc::validate_cad_curve_discretization(model, curves) == PHX_MC_OK);
  CadFaceMesh result;
  PHX_CHECK(phx::mc::cad_mesh_face(geometry, curves, 0, 0.4, 0.1, 0.5, result) == PHX_MC_OK);
  PHX_CHECK(result.boundary_edges.size() == 64);
  PHX_CHECK(result.slivers.empty());
  PHX_CHECK(!result.triangles.empty());
  check_loop(result, 0, 32);
  check_loop(result, 32, 32);
  PHX_CHECK(result.vertices[result.boundary_edges[8].vertices[0]].uv[0] == 1.0);
  for (const auto& triangle : result.triangles) {
    const auto& a = result.vertices[triangle[0]].uv;
    const auto& b = result.vertices[triangle[1]].uv;
    const auto& c = result.vertices[triangle[2]].uv;
    PHX_CHECK(phx::mc::orient2d(a.data(), b.data(), c.data()) > 0);
    const std::array<double, 3> pa{a[0], a[1], 0}, pb{b[0], b[1], 0}, pc{c[0], c[1], 0};
    check_angle(pa, pb, pc);
    check_angle(pb, pc, pa);
    check_angle(pc, pa, pb);
    const double x = (a[0] + b[0] + c[0]) / 3;
    const double y = (a[1] + b[1] + c[1]) / 3;
    PHX_CHECK(std::abs(x) >= 0.3 || std::abs(y) >= 0.3);
  }
  // A missing carve would leave triangle centroids inside the square hole.
}

// A .02 boundary chord at the corner (-1,-1) meets a .25 chord (curve 0) and a
// .23 chord (curve 3); every chord is a fixed shared sample. Grading from the
// .02 spacing alone asks for triangles below .25 along both long chords, which
// the kernel cannot create without entering their diametral disks: nine
// records, eight of them bad_size. The chord floor removes every size record
// at the corner. The triangle on the .02 chord stays a bad-angle record for
// any size field: its apex must lie outside both long chords' diametral disks,
// and the best such apex gives a smallest angle of about 5 degrees (grid
// search over [-1,-.6]^2) against the 25-degree target.
// The triangle (-.3,0) (-.3,.075) (-.384,.0877) on the hole chord (bad_size only,
// R/h = .719 > 1/sqrt(2)) used to stay unresolved: its frontal candidate lies .491 h
// from (-.3,.075), inside the .5 h proximity radius, and the kernel tried no
// fallback after a proximity refusal. The kernel now tries the admissible
// circumcenter (-.3487,.0375) there, so only the forced corner record remains.
void short_long_corner() {
  PlaneWithHole fixture;
  fixture.samples.clear();
  fixture.sample_offsets = {0};
  for (int curve = 0; curve < 8; ++curve) {
    for (int k = 0; k <= 8; ++k)
      fixture.samples.push_back(k / 8.0);
    if (curve == 3) fixture.samples.insert(fixture.samples.end() - 1, 0.99);
    fixture.sample_offsets.push_back(static_cast<int64_t>(fixture.samples.size()));
  }
  const phx_mc_cad_model model = fixture.model();
  CadGeometry geometry;
  PHX_CHECK(geometry.bind(model) == PHX_MC_OK);
  const CadCurveDiscretization curves{fixture.sample_offsets.data(), fixture.samples.data()};
  CadFaceMesh result;
  const int32_t status = phx::mc::cad_mesh_face(geometry, curves, 0, 0.4, 0.1, 0.5, result);
  PHX_CHECK(status == PHX_MC_UNRESOLVED);
  PHX_CHECK(result.stats.unresolved_triangles == 1);
  PHX_CHECK(result.refinement_failures.size() == 1);
  PHX_CHECK(result.boundary_edges.size() == 65);
  if (result.boundary_edges.size() == 65) {
    check_loop(result, 0, 33);
    check_loop(result, 33, 32);
  }
  int corner_records = 0;
  for (const auto& failure : result.refinement_failures) {
    bool corner = false, short_a = false, short_b = false;
    for (int k = 0; k < 3; ++k) {
      const double u = failure.triangle_uv[2 * k], v = failure.triangle_uv[2 * k + 1];
      corner = corner || std::hypot(u + 1.0, v + 1.0) < 0.8;
      short_a = short_a || (u == -1.0 && v == -1.0);
      short_b = short_b || (u == -1.0 && std::abs(v + 0.98) < 1e-12);
    }
    PHX_CHECK(corner);
    ++corner_records;
    PHX_CHECK(!failure.bad_size && failure.bad_angle && short_a && short_b);
    PHX_CHECK(failure.refusal_kind ==
              static_cast<int32_t>(phx::mc::CadRefine2DRefusal::encroachment));
    PHX_CHECK(failure.curve == 0 && failure.curve_segment == 0);
  }
  PHX_CHECK(corner_records == 1);
}

// A noninteger one-ulp closure gap on a periodic axis is rounding, not a wrap.
void periodic_rounding_gap() {
  PlaneWithHole fixture;
  fixture.periods = {10.0, 0.0};
  fixture.reals[fixture.real_offsets[fixture.pcurve_nodes[3]] + 2] = 0x1p-53;
  const phx_mc_cad_model model = fixture.model();
  CadGeometry geometry;
  PHX_CHECK(geometry.bind(model) == PHX_MC_OK);
  const CadCurveDiscretization curves{fixture.sample_offsets.data(), fixture.samples.data()};
  CadFaceMesh result;
  PHX_CHECK(phx::mc::cad_mesh_face(geometry, curves, 0, 0.4, 0.1, 0.5, result) == PHX_MC_OK);
  PHX_CHECK(result.failure.reason == 0);
  PHX_CHECK(result.periodic_corner_gaps == 1);
  PHX_CHECK(result.max_periodic_corner_gap_ulps == 1);
}
// A single closed square use has one in-use sheet jump. Its raw endpoint
// differs by one period, but lifting the later spans cancels that turn.
void cancelling_sheet_jump(bool huge = false, bool wrapped = false) {
  PlaneWithHole bank;
  bank.kinds.clear();
  bank.integers.clear();
  bank.reals.clear();
  bank.integer_offsets = {0};
  bank.real_offsets = {0};
  bank.surface_nodes = {bank.add("plane", {0, 0, 0, 1, 0, 0, 0, 1, 0})};
  const auto spline = [&](int dimension, const std::vector<double>& data, int count) {
    bank.kinds.push_back(PHX_MC_CAD_NODE_BSPLINE_CURVE);
    bank.integers.insert(bank.integers.end(), {1, count, dimension});
    bank.integer_offsets.push_back(static_cast<int64_t>(bank.integers.size()));
    bank.reals.insert(bank.reals.end(), data.begin(), data.end());
    bank.real_offsets.push_back(static_cast<int64_t>(bank.reals.size()));
    return static_cast<int32_t>(bank.kinds.size() - 1);
  };
  bank.curve_nodes = {spline(3, {0, 0, .25, .5, .75, 1,  1,  -1, -1, 0, 1, -1, 0, 1,
                                 1, 0, -1,  1,  0,   -1, -1, 0,  1,  1, 1, 1,  1},
                             5)};
  const double shift = huge ? 0x1p55 : 4.0;
  bank.pcurve_nodes = {spline(2, {0,
                                  0,
                                  .25,
                                  .5,
                                  .5,
                                  .75,
                                  1,
                                  1,
                                  -1,
                                  -1,
                                  1,
                                  -1,
                                  (wrapped ? shift + 1 : 1.0),
                                  1,
                                  shift + 1,
                                  1,
                                  shift - 1,
                                  1,
                                  shift - 1,
                                  -1,
                                  1,
                                  1,
                                  1,
                                  1,
                                  1,
                                  1},
                              6)};
  bank.corners = {-1, -1, 0};
  bank.curve_corners = {0, 0};
  bank.ranges = {0, 1};
  bank.use_ranges = {0, 1};
  bank.use_kinds = {0};
  bank.use_entities = {0};
  bank.senses = {1};
  bank.loop_offsets = {0, 1};
  bank.loop_surfaces = {0};
  bank.periods = {4, 0};
  bank.domains = {-1, 3, -1, 1};
  bank.samples = {0, .125, .25, .375, .5, .625, .75, .875, 1};
  bank.sample_offsets = {0, 9};
  auto model = bank.model();
  model.corner_count = 1;
  model.curve_count = 1;
  model.loop_count = 1;
  model.use_count = 1;
  CadGeometry geometry;
  PHX_CHECK(geometry.bind(model) == PHX_MC_OK);
  const CadCurveDiscretization curves{bank.sample_offsets.data(), bank.samples.data()};
  CadFaceMesh mesh;
  const int32_t status = phx::mc::cad_mesh_face(geometry, curves, 0, 1.0, 1.0, 0.5, mesh);
  if (wrapped) {
    PHX_CHECK(status == PHX_MC_UNRESOLVED);
    PHX_CHECK(mesh.failure.reason == PHX_MC_CAD_FACE_PERIODIC_WRAP);
    PHX_CHECK(mesh.failure.face == 0 && mesh.failure.loop == 0 && mesh.failure.axis == 0 &&
              mesh.failure.turns == 1);
  } else if (huge) {
    PHX_CHECK(status == PHX_MC_UNRESOLVED);
    PHX_CHECK(mesh.failure.reason == PHX_MC_CAD_FACE_SHIFT_UNREPRESENTABLE);
    PHX_CHECK(mesh.failure.face == 0 && mesh.failure.use == 0 && mesh.failure.axis == 0);
  } else {
    PHX_CHECK(status == PHX_MC_OK);
    PHX_CHECK(mesh.failure.reason == 0);
    PHX_CHECK(!mesh.triangles.empty());
    for (const auto& t : mesh.triangles)
      PHX_CHECK(phx::mc::orient2d(mesh.vertices[t[0]].uv.data(), mesh.vertices[t[1]].uv.data(),
                                  mesh.vertices[t[2]].uv.data()) > 0);
  }
}

struct SurfaceArrays {
  std::vector<double> points, parameters, uv, sliver_uv, edge_parameters;
  std::vector<int8_t> dimensions;
  std::vector<int32_t> entities, triangles, patches, uses, regions, sliver_patches, edges,
      edge_curves;
  std::vector<phx_mc_cad_face_stats> stats;
  std::vector<int64_t> curve_offsets, sag_splits;
  std::vector<double> curve_parameters;
  std::vector<phx_mc_cad_curve_failure> curve_failures;
  std::vector<phx_mc_cad_face_failure> face_failures;
  phx_mc_cad_curve_statistics curve_stats{};
};
// Closed-form first fundamental forms, independent of the CAD jet evaluator.
void check_boundary_lengths(const phx_mc_cad_model& model, const SurfaceArrays& mesh, double size) {
  std::vector<double> maximum(static_cast<std::size_t>(model.surface_count), 0.0);
  const std::size_t vertex_count = mesh.points.size() / 3;
  std::vector<std::vector<double>> spacing(
      static_cast<std::size_t>(model.surface_count),
      std::vector<double>(vertex_count, std::numeric_limits<double>::infinity()));
  std::vector<std::vector<std::array<int, 2>>> chords(
      static_cast<std::size_t>(model.surface_count));
  for (std::size_t t = 0; t < mesh.patches.size(); ++t) {
    for (int k = 0; k < 3; ++k) {
      if (mesh.uses[3 * t + k] < 0) continue;
      const int a = mesh.triangles[3 * t + k], b = mesh.triangles[3 * t + (k + 1) % 3];
      const double* x = mesh.points.data() + 3 * a;
      const double* y = mesh.points.data() + 3 * b;
      const double length = std::hypot(std::hypot(x[0] - y[0], x[1] - y[1]), x[2] - y[2]);
      if (!(length > 0.0)) continue;
      auto& row = spacing[mesh.patches[t]];
      row[a] = std::min(row[a], length);
      row[b] = std::min(row[b], length);
      chords[mesh.patches[t]].push_back({a, b});
    }
  }
  for (std::size_t t = 0; t < mesh.patches.size(); ++t) {
    const int face = mesh.patches[t];
    const int32_t node = model.surface_nodes[face];
    const bool quadric = model.node_kinds[node] != PHX_MC_CAD_NODE_TEMPLATE;
    if (quadric) {
      PHX_CHECK(model.node_count == static_cast<int64_t>(quadric_node_kinds.size()));
      PHX_CHECK(model.surface_count == 3);
    }
    const int kind =
        quadric ? -1 : static_cast<int>(model.node_integers[model.node_integer_offsets[node]]);
    const double* c = model.node_reals + model.node_real_offsets[node];
    for (int k = 0; k < 3; ++k) {
      if (mesh.uses[3 * t + k] < 0) continue;
      const int next = (k + 1) % 3;
      const double u = (mesh.uv[6 * t + 2 * k] + mesh.uv[6 * t + 2 * next]) / 2;
      const double v = (mesh.uv[6 * t + 2 * k + 1] + mesh.uv[6 * t + 2 * next + 1]) / 2;
      const double du = mesh.uv[6 * t + 2 * k] - mesh.uv[6 * t + 2 * next];
      const double dv = mesh.uv[6 * t + 2 * k + 1] - mesh.uv[6 * t + 2 * next + 1];
      // Every parametrization here is orthogonal with principal directions u
      // and v (principal curvatures k_u, k_v).
      double length_u2 = 0.0, length_v2 = 0.0;
      std::array<double, 3> midpoint{};
      double curvature_u = 0.0, curvature_v = 0.0;
      if (quadric) {
        const double e = face == 2 ? 0.36 : 1.0, g = face == 2 ? 9.0 : 5.76;
        length_u2 = e * du * du;
        length_v2 = g * dv * dv;
        if (face == 2) {
          midpoint = {-1.5 + 3 * v, -0.6 * std::sin(u), 0.6 * std::cos(u)};
          curvature_u = 1.0 / 0.6;
        } else {
          midpoint = {-std::sin(u), std::cos(u), -1.2 + 2.4 * v};
          curvature_u = 1.0;
        }
      } else {
        const bool plane = kind == phx::mc::cad::template_index("plane");
        const bool cylinder = kind == phx::mc::cad::template_index("cylinder");
        const bool sphere = kind == phx::mc::cad::template_index("sphere");
        const bool cone = kind == phx::mc::cad::template_index("cone");
        const bool torus = kind == phx::mc::cad::template_index("torus");
        PHX_CHECK(plane || cylinder || sphere || cone || torus);
        if (sphere || cylinder) curvature_u = 1.0 / c[12];
        if (sphere) curvature_v = 1.0 / c[12];
        if (cone) curvature_u = std::cos(c[13]) / std::abs(c[12] + v * std::tan(c[13]));
        if (torus) {
          curvature_u = std::abs(std::cos(v) / (c[12] + c[13] * std::cos(v)));
          curvature_v = 1.0 / c[13];
        }
        for (int j = 0; j < 3; ++j) {
          const double radial = std::cos(u) * c[3 + j] + std::sin(u) * c[6 + j];
          const double tangent = -std::sin(u) * c[3 + j] + std::cos(u) * c[6 + j];
          double su = c[3 + j], sv = c[6 + j];
          midpoint[j] = c[j] + u * c[3 + j] + v * c[6 + j];
          if (cylinder) midpoint[j] = c[j] + c[12] * radial + v * c[9 + j];
          if (sphere) midpoint[j] = c[j] + c[12] * (std::cos(v) * radial + std::sin(v) * c[9 + j]);
          if (cone) midpoint[j] = c[j] + (c[12] + v * std::tan(c[13])) * radial + v * c[9 + j];
          if (torus)
            midpoint[j] =
                c[j] + (c[12] + c[13] * std::cos(v)) * radial + c[13] * std::sin(v) * c[9 + j];
          if (cylinder) {
            su = c[12] * tangent;
            sv = c[9 + j];
          }
          if (sphere) {
            su = c[12] * std::cos(v) * tangent;
            sv = c[12] * (-std::sin(v) * radial + std::cos(v) * c[9 + j]);
          }
          if (cone) {
            const double slope = std::tan(c[13]);
            su = (c[12] + v * slope) * tangent;
            sv = c[9 + j] + slope * radial;
          }
          if (torus) {
            su = (c[12] + c[13] * std::cos(v)) * tangent;
            sv = c[13] * (-std::sin(v) * radial + std::cos(v) * c[9 + j]);
          }
          length_u2 += su * du * su * du;
          length_v2 += sv * dv * sv * dv;
        }
      }
      const double metric_length = std::sqrt(length_u2 + length_v2);
      // Curves take the face's smallest size min(h, sqrt(4 theta tol / k_max)),
      // theta tol = .5 * .4.
      const double curvature = std::max(curvature_u, curvature_v);
      double local_size = size;
      if (curvature > 0.0) local_size = std::min(local_size, std::sqrt(0.8 / curvature));
      const double ungraded = local_size;
      for (std::size_t vertex = 0; vertex < vertex_count; ++vertex) {
        if (!std::isfinite(spacing[face][vertex])) continue;
        const double* p = mesh.points.data() + 3 * vertex;
        const double distance =
            std::hypot(std::hypot(midpoint[0] - p[0], midpoint[1] - p[1]), midpoint[2] - p[2]);
        local_size = std::min(local_size, spacing[face][vertex] + 0.3 * distance);
      }
      // Chord floor: max over the face's chords of L - .3 d(midpoint, chord).
      for (const auto& chord : chords[face]) {
        const double* a = mesh.points.data() + 3 * chord[0];
        const double* b = mesh.points.data() + 3 * chord[1];
        double ab[3], am[3], dot = 0.0, norm = 0.0;
        for (int j = 0; j < 3; ++j) {
          ab[j] = b[j] - a[j];
          am[j] = midpoint[j] - a[j];
          dot += ab[j] * am[j];
          norm += ab[j] * ab[j];
        }
        const double s = std::clamp(dot / norm, 0.0, 1.0);
        double d2 = 0.0;
        for (int j = 0; j < 3; ++j)
          d2 += (am[j] - s * ab[j]) * (am[j] - s * ab[j]);
        local_size =
            std::max(local_size, std::min(ungraded, std::sqrt(norm) - 0.3 * std::sqrt(d2)));
      }
      maximum[face] = std::max(maximum[face], metric_length / local_size);
    }
  }
  for (std::size_t face = 0; face < maximum.size(); ++face) {
    std::fprintf(stderr, "assembly h=%.17g face=%zu max_boundary_metric_length=%.17g\n", size, face,
                 maximum[face]);
    PHX_CHECK(maximum[face] > 0.0);
    PHX_CHECK(maximum[face] <= 1.0 + 1e-12);
  }
}

void check_chart(const phx_mc_cad_model& model, const phx::mc::CadSurfaceMesh& mesh) {
  const auto& chart = mesh.chart;
  const std::size_t n = chart.triangles.size();
  PHX_CHECK(n == mesh.triangles.size() + mesh.sliver_uv.size());
  PHX_CHECK(chart.edge_chord.size() == n);
  std::vector<int> seen(mesh.triangles.size(), 0);
  for (std::size_t t = 0; t < n; ++t) {
    const int64_t mapped = chart.chart_to_mesh[t];
    if (mapped >= 0 && static_cast<std::size_t>(mapped) < mesh.triangles.size()) {
      ++seen[static_cast<std::size_t>(mapped)];
      for (int k = 0; k < 3; ++k)
        PHX_CHECK(chart.triangles[t][k] == mesh.triangles[static_cast<std::size_t>(mapped)][k]);
    } else {
      PHX_CHECK(mapped == -1);
      bool pole_chord = false;
      for (int k = 0; k < 3; ++k) {
        const int64_t chord = chart.edge_chord[t][k];
        if (chord >= 0 && model.use_kinds[chart.chord_use[chord]] == 1 &&
            chart.triangles[t][k] == chart.triangles[t][(k + 1) % 3])
          pole_chord = true;
      }
      PHX_CHECK(pole_chord);
    }
  }
  for (int count : seen)
    PHX_CHECK(count == 1);
  std::vector<phx_mc_chart_failure> findings(3 * n + chart.chord_use.size() + 10);
  int64_t count = 0;
  const int32_t status = phx_mc_verify_chart_partition(
      model.surface_count, static_cast<int64_t>(n), chart.patches.data(),
      chart.uv.empty() ? nullptr : chart.uv.front().data(), model.use_count, chart.use_patch.data(),
      chart.use_range.empty() ? nullptr : chart.use_range.front().data(), model.loop_count,
      static_cast<int64_t>(chart.chord_use.size()), chart.chord_use.data(), chart.chord_loop.data(),
      chart.chord_uv.empty() ? nullptr : chart.chord_uv.front().data(),
      chart.chord_range.empty() ? nullptr : chart.chord_range.front().data(),
      static_cast<int64_t>(findings.size()), findings.data(), &count);
  PHX_CHECK(status == PHX_MC_OK);
  for (int64_t i = 0; i < count && i < static_cast<int64_t>(findings.size()); ++i)
    std::fprintf(stderr, "chart finding kind=%d patch=%lld row=%lld other=%lld\n", findings[i].kind,
                 static_cast<long long>(findings[i].patch), static_cast<long long>(findings[i].row),
                 static_cast<long long>(findings[i].other));
  PHX_CHECK(count == 0);
}

SurfaceArrays assemble_surface(const phx_mc_cad_model& model, double size,
                               int32_t parallelism = 1) {
  const std::vector<double> sizes(static_cast<std::size_t>(model.surface_count), size);
  const std::vector<double> tolerances(static_cast<std::size_t>(model.surface_count), 0.4);
  const std::vector<double> curve_tolerances(static_cast<std::size_t>(model.curve_count),
                                             std::numeric_limits<double>::infinity());
  const phx_mc_cad_surface_controls controls{
      sizes.data(), tolerances.data(), curve_tolerances.data(), 0.5, 1.3, 1e-8};
  phx_mc_cad_surface_result* handle = nullptr;
  const int32_t status = phx_mc_cad_mesh_surface(&model, &controls, &handle, parallelism);
  if (status != PHX_MC_OK)
    std::fprintf(stderr, "assembly faces=%lld curves=%lld status=%d handle=%d\n",
                 static_cast<long long>(model.surface_count),
                 static_cast<long long>(model.curve_count), status, handle != nullptr);
  PHX_CHECK(status == PHX_MC_OK);
  if (!handle) return {};
  int64_t counts[9]{};
  PHX_CHECK(phx_mc_cad_surface_result_sizes(handle, counts) == PHX_MC_OK);
  const auto v = static_cast<std::size_t>(counts[0]), t = static_cast<std::size_t>(counts[1]);
  const auto s = static_cast<std::size_t>(counts[2]), e = static_cast<std::size_t>(counts[3]);
  const auto f = static_cast<std::size_t>(counts[4]);
  SurfaceArrays result;
  result.points.resize(3 * v);
  result.dimensions.resize(v);
  result.entities.resize(v);
  result.parameters.resize(2 * v);
  result.triangles.resize(3 * t);
  result.patches.resize(t);
  result.uv.resize(6 * t);
  result.uses.resize(3 * t);
  result.regions.resize(2 * t);
  result.sliver_uv.resize(6 * s);
  result.sliver_patches.resize(s);
  result.edges.resize(2 * e);
  result.edge_curves.resize(e);
  result.edge_parameters.resize(2 * e);
  result.stats.resize(f);
  result.curve_offsets.resize(static_cast<std::size_t>(counts[5]) + 1);
  result.curve_parameters.resize(static_cast<std::size_t>(counts[6]));
  result.sag_splits.resize(static_cast<std::size_t>(counts[5]));
  result.curve_failures.resize(static_cast<std::size_t>(counts[7]));
  result.face_failures.resize(static_cast<std::size_t>(counts[8]));
  phx_mc_cad_surface_arrays arrays{counts[0],
                                   counts[1],
                                   counts[2],
                                   counts[3],
                                   counts[4],
                                   counts[5],
                                   counts[6],
                                   counts[7],
                                   counts[8],
                                   result.points.data(),
                                   result.dimensions.data(),
                                   result.entities.data(),
                                   result.parameters.data(),
                                   result.triangles.data(),
                                   result.patches.data(),
                                   result.uv.data(),
                                   result.uses.data(),
                                   result.regions.data(),
                                   result.sliver_uv.data(),
                                   result.sliver_patches.data(),
                                   result.edges.data(),
                                   result.edge_curves.data(),
                                   result.edge_parameters.data(),
                                   result.stats.data(),
                                   result.curve_offsets.data(),
                                   result.curve_parameters.data(),
                                   result.sag_splits.data(),
                                   result.curve_failures.data(),
                                   &result.curve_stats,
                                   result.face_failures.data()};
  phx_mc_cad_surface_arrays short_arrays = arrays;
  short_arrays.triangle_capacity = counts[1] - 1;
  if (!result.points.empty()) result.points[0] = 42.0;
  PHX_CHECK(phx_mc_cad_surface_result_export(handle, &short_arrays) == PHX_MC_CAPACITY_EXCEEDED);
  if (!result.points.empty()) PHX_CHECK(result.points[0] == 42.0);
  PHX_CHECK(phx_mc_cad_surface_result_export(handle, &arrays) == PHX_MC_OK);
  CadGeometry chart_geometry;
  PHX_CHECK(chart_geometry.bind(model) == PHX_MC_OK);
  const CadCurveDiscretization chart_curves{result.curve_offsets.data(),
                                            result.curve_parameters.data()};
  phx::mc::CadSurfaceMesh chart_mesh;
  PHX_CHECK(phx::mc::cad_mesh_surface(chart_geometry, chart_curves, sizes.data(), tolerances.data(),
                                      0.5, chart_mesh) == PHX_MC_OK);
  check_chart(model, chart_mesh);
  int64_t chart_sizes[3]{};
  PHX_CHECK(phx_mc_cad_chart_sizes(handle, chart_sizes) == PHX_MC_OK);
  phx::mc::CadChartEvidence exported;
  exported.triangles.resize(chart_sizes[0]);
  exported.patches.resize(chart_sizes[0]);
  exported.uv.resize(chart_sizes[0]);
  exported.chart_to_mesh.resize(chart_sizes[0]);
  exported.edge_chord.resize(chart_sizes[0]);
  exported.use_patch.resize(chart_sizes[1]);
  exported.use_range.resize(chart_sizes[1]);
  exported.chord_use.resize(chart_sizes[2]);
  exported.chord_loop.resize(chart_sizes[2]);
  exported.chord_uv.resize(chart_sizes[2]);
  exported.chord_range.resize(chart_sizes[2]);
  phx_mc_cad_chart_arrays chart_arrays{chart_sizes[0],
                                       chart_sizes[1],
                                       chart_sizes[2],
                                       exported.triangles.front().data(),
                                       exported.patches.data(),
                                       exported.uv.front().data(),
                                       exported.chart_to_mesh.data(),
                                       exported.edge_chord.front().data(),
                                       exported.use_patch.data(),
                                       exported.use_range.front().data(),
                                       exported.chord_use.data(),
                                       exported.chord_loop.data(),
                                       exported.chord_uv.front().data(),
                                       exported.chord_range.front().data()};
  auto short_chart = chart_arrays;
  --short_chart.triangle_capacity;
  exported.patches[0] = 12345;
  PHX_CHECK(phx_mc_cad_chart_export(handle, &short_chart) == PHX_MC_CAPACITY_EXCEEDED);
  PHX_CHECK(exported.patches[0] == 12345);
  PHX_CHECK(phx_mc_cad_chart_export(handle, &chart_arrays) == PHX_MC_OK);
  PHX_CHECK(exported.triangles == chart_mesh.chart.triangles);
  PHX_CHECK(exported.patches == chart_mesh.chart.patches);
  PHX_CHECK(exported.uv == chart_mesh.chart.uv);
  PHX_CHECK(exported.chart_to_mesh == chart_mesh.chart.chart_to_mesh);
  PHX_CHECK(exported.edge_chord == chart_mesh.chart.edge_chord);
  PHX_CHECK(exported.use_patch == chart_mesh.chart.use_patch);
  PHX_CHECK(exported.use_range == chart_mesh.chart.use_range);
  PHX_CHECK(exported.chord_use == chart_mesh.chart.chord_use);
  PHX_CHECK(exported.chord_loop == chart_mesh.chart.chord_loop);
  PHX_CHECK(exported.chord_uv == chart_mesh.chart.chord_uv);
  PHX_CHECK(exported.chord_range == chart_mesh.chart.chord_range);
  check_boundary_lengths(model, result, size);
  for (const auto& failure : result.face_failures)
    std::fprintf(stderr,
                 "failure face=%d loop=%d use=%d axis=%d reason=%d turns=%lld parameter=%.17g\n",
                 failure.face, failure.loop, failure.use, failure.axis, failure.reason,
                 static_cast<long long>(failure.turns), failure.parameter);
  if (status != PHX_MC_OK) {
    for (std::size_t i = 0; i < result.stats.size(); ++i)
      std::fprintf(stderr, "  face=%zu unresolved=%lld lens=%lld proximity=%lld excluded=%lld\n", i,
                   static_cast<long long>(result.stats[i].unresolved_triangles),
                   static_cast<long long>(result.stats[i].encroachment_refusals),
                   static_cast<long long>(result.stats[i].proximity_refusals),
                   static_cast<long long>(result.stats[i].excluded_refusals));
    std::fprintf(stderr, "  curve unresolved=%lld sag_splits=%lld\n",
                 static_cast<long long>(result.curve_stats.unresolved_count),
                 static_cast<long long>(result.curve_stats.sag_splits));
  }
  phx_mc_cad_surface_result_free(handle);
  return result;
}

template <class T>
bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) {
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

void check_deterministic(const SurfaceArrays& a, const SurfaceArrays& b) {
  PHX_CHECK(same_bytes(a.points, b.points) && same_bytes(a.parameters, b.parameters) &&
            same_bytes(a.uv, b.uv) && same_bytes(a.sliver_uv, b.sliver_uv) &&
            same_bytes(a.edge_parameters, b.edge_parameters) &&
            same_bytes(a.dimensions, b.dimensions) && same_bytes(a.entities, b.entities) &&
            same_bytes(a.triangles, b.triangles) && same_bytes(a.patches, b.patches) &&
            same_bytes(a.uses, b.uses) && same_bytes(a.regions, b.regions) &&
            same_bytes(a.sliver_patches, b.sliver_patches) && same_bytes(a.edges, b.edges) &&
            same_bytes(a.edge_curves, b.edge_curves) && same_bytes(a.stats, b.stats) &&
            same_bytes(a.curve_offsets, b.curve_offsets) &&
            same_bytes(a.curve_parameters, b.curve_parameters) &&
            same_bytes(a.sag_splits, b.sag_splits) &&
            std::memcmp(&a.curve_stats, &b.curve_stats, sizeof(a.curve_stats)) == 0);
}

void check_surface_embedding(const std::vector<double>& points,
                             const std::vector<int32_t>& triangles,
                             std::vector<std::pair<int64_t, int64_t>> expected_edges = {}) {
  const std::vector<int64_t> indices(triangles.begin(), triangles.end());
  std::vector<phx_mc_surface_finding> findings(3 * triangles.size() + 1);
  phx_mc_surface_embedding_verdict verdict{};
  PHX_CHECK(phx_mc_verify_surface_embedding(static_cast<int64_t>(points.size() / 3), points.data(),
                                            static_cast<int64_t>(indices.size() / 3),
                                            indices.data(), static_cast<int64_t>(findings.size()),
                                            findings.data(), &verdict) == PHX_MC_OK);
  std::vector<std::pair<int64_t, int64_t>> actual_edges;
  for (int64_t i = 0; i < verdict.finding_count; ++i) {
    const auto& finding = findings[static_cast<std::size_t>(i)];
    if (finding.kind != PHX_MC_SURFACE_EDGE)
      std::fprintf(stderr, "surface finding kind=%d first=%lld second=%lld\n", finding.kind,
                   static_cast<long long>(finding.first), static_cast<long long>(finding.second));
    PHX_CHECK(finding.kind == PHX_MC_SURFACE_EDGE);
    actual_edges.emplace_back(finding.first, finding.second);
  }
  std::sort(expected_edges.begin(), expected_edges.end());
  std::sort(actual_edges.begin(), actual_edges.end());
  PHX_CHECK(actual_edges == expected_edges);
  PHX_CHECK(verdict.status ==
            (expected_edges.empty() ? PHX_MC_VERDICT_CERTIFIED : PHX_MC_VERDICT_VIOLATED));
}

void check_closed(const SurfaceArrays& mesh, int expected_euler) {
  check_surface_embedding(mesh.points, mesh.triangles);
  std::map<std::pair<int32_t, int32_t>, std::pair<int, int>> edges;
  for (std::size_t i = 0; i < mesh.triangles.size(); i += 3)
    for (int k = 0; k < 3; ++k) {
      const int32_t a = mesh.triangles[i + k], b = mesh.triangles[i + (k + 1) % 3];
      auto& entry = edges[std::minmax(a, b)];
      ++entry.first;
      entry.second += a < b ? 1 : -1;
    }
  for (const auto& [edge, incidence] : edges) {
    (void)edge;
    PHX_CHECK(incidence.first == 2 && incidence.second == 0);
  }
  PHX_CHECK(static_cast<int64_t>(mesh.points.size() / 3) - static_cast<int64_t>(edges.size()) +
                static_cast<int64_t>(mesh.triangles.size() / 3) ==
            expected_euler);
}

void check_outward(const SurfaceArrays& mesh, bool torus) {
  for (std::size_t i = 0; i < mesh.patches.size(); ++i) {
    const double* a = mesh.points.data() + 3 * mesh.triangles[3 * i];
    const double* b = mesh.points.data() + 3 * mesh.triangles[3 * i + 1];
    const double* c = mesh.points.data() + 3 * mesh.triangles[3 * i + 2];
    const double x = (a[0] + b[0] + c[0]) / 3, y = (a[1] + b[1] + c[1]) / 3,
                 z = (a[2] + b[2] + c[2]) / 3;
    const double ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
    const double vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
    const double nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    if (torus) {
      const double radial = std::hypot(x, y);
      PHX_CHECK(nx * x * (radial - 2) / radial + ny * y * (radial - 2) / radial + nz * z > 0);
    } else if (mesh.patches[i] == 0) {
      PHX_CHECK(nx * x + ny * y > 0);
    } else {
      PHX_CHECK(nz * (mesh.patches[i] == 1 ? -1 : 1) > 0);
    }
  }
}

void check_torus_assembly(const phx_mc_cad_model& model, double size) {
  const SurfaceArrays mesh = assemble_surface(model, size);
  const SurfaceArrays again = assemble_surface(model, size);
  check_deterministic(mesh, again);
  check_closed(mesh, 0);
  check_outward(mesh, true);
  for (std::size_t i = 0; i < mesh.points.size(); i += 3) {
    const double radial = std::hypot(mesh.points[i], mesh.points[i + 1]);
    PHX_CHECK(std::abs((radial - 2) * (radial - 2) + mesh.points[i + 2] * mesh.points[i + 2] -
                       0.25) < 4e-15);
  }
}

void check_cylinder_assembly(PlaneWithHole bank, double size) {
  constexpr double turn = 6.28318530717958647692;
  bank.surface_nodes.push_back(bank.add("plane", {0, 0, 0, 1, 0, 0, 0, 1, 0}));
  bank.surface_nodes.push_back(bank.add("plane", {0, 0, 1, 1, 0, 0, 0, 1, 0}));
  bank.orientation = {1, -1, 1};
  bank.periods = {turn, 0, 0, 0, 0, 0};
  bank.domains = {0, turn, 0, 1, -1, 1, -1, 1, -1, 1, -1, 1};
  for (int face = 1; face <= 2; ++face) {
    bank.pcurve_nodes.push_back(bank.add("circle2", {0, 0, 1, 0, 0, 1, 1}));
    bank.use_entities.push_back(face == 1 ? 0 : 2);
    bank.use_kinds.push_back(0);
    bank.senses.push_back(1);
    bank.use_ranges.insert(bank.use_ranges.end(), {0, turn});
  }
  bank.loop_offsets = {0, 4, 5, 6};
  bank.loop_surfaces = {0, 1, 2};
  phx_mc_cad_model model = bank.model();
  model.corner_count = 2;
  model.surface_count = 3;
  model.curve_count = 3;
  model.loop_count = 3;
  model.use_count = 6;
  const SurfaceArrays mesh = assemble_surface(model, size);
  const SurfaceArrays again = assemble_surface(model, size);
  check_deterministic(mesh, again);
  check_closed(mesh, 2);
  check_outward(mesh, false);
  for (std::size_t i = 0; i < mesh.points.size(); i += 3) {
    const double radius = std::hypot(mesh.points[i], mesh.points[i + 1]);
    PHX_CHECK(std::abs(radius - 1.0) < 4e-15 || std::abs(mesh.points[i + 2]) < 4e-15 ||
              std::abs(mesh.points[i + 2] - 1.0) < 4e-15);
  }
}

void check_sphere_assembly(PlaneWithHole bank, double size) {
  constexpr double pi = 3.14159265358979323846;
  bank.curve_nodes = {bank.add("circle3", {0, 0, 0, 1, 0, 0, 0, 0, 1, 1})};
  bank.corners = {0, 0, -1, 0, 0, 1};
  bank.curve_corners = {0, 1};
  bank.ranges = {-pi / 2, pi / 2};
  bank.pcurve_nodes = {bank.add("line2", {0, -pi / 2, 1, 0}), bank.add("line2", {2 * pi, 0, 0, 1}),
                       bank.add("line2", {0, pi / 2, 1, 0}), bank.add("line2", {0, 0, 0, 1})};
  bank.use_kinds = {1, 0, 1, 0};
  bank.use_entities = {0, 0, 1, 0};
  bank.senses = {1, 1, -1, -1};
  bank.use_ranges = {0, 2 * pi, -pi / 2, pi / 2, 0, 2 * pi, -pi / 2, pi / 2};
  bank.loop_offsets = {0, 4};
  bank.loop_surfaces = {0};
  bank.periods = {2 * pi, 0};
  bank.domains = {0, 2 * pi, -pi / 2, pi / 2};
  bank.samples.clear();
  bank.sample_offsets = {0};
  const int n = static_cast<int>(std::ceil(pi / size));
  for (int i = 0; i <= n; ++i)
    bank.samples.push_back(static_cast<double>(i) / n);
  bank.sample_offsets.push_back(static_cast<int64_t>(bank.samples.size()));
  phx_mc_cad_model model = bank.model();
  model.corner_count = 2;
  model.surface_count = 1;
  model.curve_count = 1;
  model.loop_count = 1;
  model.use_count = 4;
  const SurfaceArrays mesh = assemble_surface(model, size);
  const SurfaceArrays again = assemble_surface(model, size);
  check_deterministic(mesh, again);
  check_closed(mesh, 2);
  for (std::size_t i = 0; i < mesh.points.size(); i += 3)
    PHX_CHECK(std::abs(mesh.points[i] * mesh.points[i] + mesh.points[i + 1] * mesh.points[i + 1] +
                       mesh.points[i + 2] * mesh.points[i + 2] - 1.0) < 4e-15);
  for (std::size_t i = 0; i < mesh.triangles.size(); i += 3) {
    const double* a = mesh.points.data() + 3 * mesh.triangles[i];
    const double* b = mesh.points.data() + 3 * mesh.triangles[i + 1];
    const double* c = mesh.points.data() + 3 * mesh.triangles[i + 2];
    const double ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
    const double vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
    PHX_CHECK((uy * vz - uz * vy) * a[0] + (uz * vx - ux * vz) * a[1] + (ux * vy - uy * vx) * a[2] >
              0);
  }
}

void check_cone_assembly(PlaneWithHole bank, double size) {
  constexpr double pi = 3.14159265358979323846;
  bank.surface_nodes.push_back(bank.add("plane", {0, 0, 1, 1, 0, 0, 0, 1, 0}));
  bank.orientation = {1, 1};
  bank.periods = {2 * pi, 0, 0, 0};
  bank.domains = {0, 2 * pi, 0, 1, -1, 1, -1, 1};
  bank.pcurve_nodes.push_back(bank.add("circle2", {0, 0, 1, 0, 0, 1, 1}));
  bank.use_entities.push_back(0);
  bank.use_kinds.push_back(0);
  bank.senses.push_back(1);
  bank.use_ranges.insert(bank.use_ranges.end(), {0, 2 * pi});
  bank.loop_offsets = {0, 4, 5};
  bank.loop_surfaces = {0, 1};
  phx_mc_cad_model model = bank.model();
  model.corner_count = 2;
  model.surface_count = 2;
  model.curve_count = 2;
  model.loop_count = 2;
  model.use_count = 5;
  const SurfaceArrays mesh = assemble_surface(model, size);
  const SurfaceArrays again = assemble_surface(model, size);
  check_deterministic(mesh, again);
  check_closed(mesh, 2);
  for (std::size_t i = 0; i < mesh.points.size(); i += 3) {
    const double r = std::hypot(mesh.points[i], mesh.points[i + 1]);
    PHX_CHECK(std::abs(r - mesh.points[i + 2]) < 4e-15 ||
              std::abs(mesh.points[i + 2] - 1.0) < 4e-15);
  }
  for (std::size_t i = 0; i < mesh.patches.size(); ++i) {
    const double* a = mesh.points.data() + 3 * mesh.triangles[3 * i];
    const double* b = mesh.points.data() + 3 * mesh.triangles[3 * i + 1];
    const double* c = mesh.points.data() + 3 * mesh.triangles[3 * i + 2];
    const double ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
    const double vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
    const double nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    if (mesh.patches[i] == 0)
      PHX_CHECK(nx * (a[0] + b[0] + c[0]) + ny * (a[1] + b[1] + c[1]) - nz * (a[2] + b[2] + c[2]) >
                0);
    else
      PHX_CHECK(nz > 0);
  }
}

// Rectangular charts of a cylinder and a torus. Opposite chart sides reuse
// the same curve row but have distinct UVs; this catches accidental seam welds.
void periodic_patch(bool torus, bool ungraded = false) {
  constexpr double pi = 3.14159265358979323846;
  constexpr double turn = 2 * pi;
  PlaneWithHole bank;
  bank.kinds.clear();
  bank.integers.clear();
  bank.reals.clear();
  bank.integer_offsets = {0};
  bank.real_offsets = {0};
  bank.surface_nodes.clear();
  bank.curve_nodes.clear();
  bank.pcurve_nodes.clear();
  const std::vector<double> frame{0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1};
  std::vector<double> coefficients = frame;
  coefficients.push_back(torus ? 2.0 : 1.0);
  if (torus) coefficients.push_back(0.5);
  bank.surface_nodes.push_back(bank.add(torus ? "torus" : "cylinder", coefficients));
  if (torus) {
    bank.curve_nodes.push_back(bank.add("circle3", {0, 0, 0, 1, 0, 0, 0, 1, 0, 2.5}));
    bank.curve_nodes.push_back(bank.add("circle3", {2, 0, 0, 1, 0, 0, 0, 0, 1, 0.5}));
    bank.corners = {2.5, 0, 0};
    bank.curve_corners = {0, 0, 0, 0};
    bank.ranges = {0, turn, 0, turn};
  } else {
    bank.curve_nodes.push_back(bank.add("circle3", {0, 0, 0, 1, 0, 0, 0, 1, 0, 1}));
    bank.curve_nodes.push_back(bank.add("line3", {1, 0, 0, 0, 0, 1}));
    bank.curve_nodes.push_back(bank.add("circle3", {0, 0, 1, 1, 0, 0, 0, 1, 0, 1}));
    bank.corners = {1, 0, 0, 1, 0, 1};
    bank.curve_corners = {0, 0, 0, 1, 1, 1};
    bank.ranges = {0, turn, 0, 1, 0, turn};
  }
  const double height = torus ? turn : 1.0;
  bank.pcurve_nodes.push_back(bank.add("line2", {0, 0, 1, 0}));
  bank.pcurve_nodes.push_back(bank.add("line2", {turn, 0, 0, 1}));
  bank.pcurve_nodes.push_back(bank.add("line2", {0, height, 1, 0}));
  bank.pcurve_nodes.push_back(bank.add("line2", {0, 0, 0, 1}));
  bank.use_entities = torus ? std::vector<int32_t>{0, 1, 0, 1} : std::vector<int32_t>{0, 1, 2, 1};
  bank.use_kinds = {0, 0, 0, 0};
  bank.senses = {1, 1, -1, -1};
  bank.use_ranges = {0, turn, 0, height, 0, turn, 0, height};
  bank.loop_offsets = {0, 4};
  bank.loop_surfaces = {0};
  bank.periods = {turn, torus ? turn : 0};
  bank.domains = {0, turn, 0, height};
  const double requested_size = ungraded ? 0.3 : 0.1;
  const double curvature_size = std::sqrt(4.0 * 0.5 * 0.4 / (torus ? 2.0 : 1.0));
  const double boundary_size = std::min(requested_size, curvature_size);
  bank.samples.clear();
  bank.sample_offsets = {0};
  for (std::size_t i = 0; i < bank.curve_nodes.size(); ++i) {
    const double length = torus ? (i == 0 ? 2.5 * turn : 0.5 * turn) : (i == 1 ? 1.0 : turn);
    // Independent analytic arclength integration: ceil(length / h) gives
    // every segment metric length <= 1 in the requested/curvature size field.
    const int n = ungraded ? 80 : static_cast<int>(std::ceil(length / boundary_size));
    if (!ungraded) PHX_CHECK(length / n <= boundary_size);
    for (int j = 0; j <= n; ++j)
      bank.samples.push_back(static_cast<double>(j) / n);
    bank.sample_offsets.push_back(static_cast<int64_t>(bank.samples.size()));
  }
  phx_mc_cad_model model = bank.model();
  model.corner_count = torus ? 1 : 2;
  model.curve_count = static_cast<int64_t>(bank.curve_nodes.size());
  model.loop_count = 1;
  model.use_count = 4;
  CadGeometry geometry;
  PHX_CHECK(geometry.bind(model) == PHX_MC_OK);
  const CadCurveDiscretization curves{bank.sample_offsets.data(), bank.samples.data()};
  PHX_CHECK(phx::mc::validate_cad_curve_discretization(model, curves) == PHX_MC_OK);
  if (torus && !ungraded) check_torus_assembly(model, requested_size);
  if (!torus && !ungraded) check_cylinder_assembly(bank, requested_size);
  CadFaceMesh result;
  const int32_t status =
      phx::mc::cad_mesh_face(geometry, curves, 0, requested_size, 0.4, 0.5, result);
  if (status != (ungraded ? PHX_MC_UNRESOLVED : PHX_MC_OK)) {
    std::fprintf(stderr,
                 "%s status=%d triangles=%zu unresolved=%lld lens=%lld outside=%lld proximity=%lld "
                 "nonstar=%lld\n",
                 ungraded ? "torus-80x80"
                 : torus  ? "torus"
                          : "cylinder",
                 status, result.triangles.size(),
                 static_cast<long long>(result.stats.unresolved_triangles),
                 static_cast<long long>(result.stats.encroachment_refusals),
                 static_cast<long long>(result.stats.outside_refusals),
                 static_cast<long long>(result.stats.proximity_refusals),
                 static_cast<long long>(result.stats.nonstar_refusals));
  }
  if (ungraded) {
    PHX_CHECK(status == PHX_MC_UNRESOLVED);
    PHX_CHECK(result.stats.encroachment_refusals > 0);
    PHX_CHECK(result.stats.unresolved_triangles > 0);
    PHX_CHECK(result.refinement_failures.size() ==
              static_cast<std::size_t>(result.stats.unresolved_triangles));
    int encroachments = 0;
    for (const auto& failure : result.refinement_failures) {
      PHX_CHECK(failure.face == 0 && failure.reason == PHX_MC_CAD_FACE_REFINEMENT);
      PHX_CHECK(failure.triangle >= 0 && (failure.bad_size || failure.bad_angle));
      PHX_CHECK(phx::mc::orient2d(failure.triangle_uv, failure.triangle_uv + 2,
                                  failure.triangle_uv + 4) > 0);
      if (failure.refusal_kind != PHX_MC_CAD_REFUSAL_ENCROACHMENT) continue;
      ++encroachments;
      PHX_CHECK(failure.loop == 0 && failure.use >= 0 && failure.use < model.use_count);
      if (failure.use < 0 || failure.use >= model.use_count) continue;
      PHX_CHECK(failure.curve == model.use_entities[failure.use]);
      PHX_CHECK(failure.curve_segment >= 0);
      if (failure.curve < 0 || failure.curve >= model.curve_count || failure.curve_segment < 0)
        continue;
      const int64_t first = bank.sample_offsets[failure.curve] + failure.curve_segment;
      PHX_CHECK(first + 1 < bank.sample_offsets[failure.curve + 1]);
      if (first + 1 >= bank.sample_offsets[failure.curve + 1]) continue;
      PHX_CHECK(std::min(failure.segment_parameters[0], failure.segment_parameters[1]) ==
                bank.samples[first]);
      PHX_CHECK(std::max(failure.segment_parameters[0], failure.segment_parameters[1]) ==
                bank.samples[first + 1]);
      PHX_CHECK(std::isfinite(failure.candidate_uv[0]) && std::isfinite(failure.candidate_uv[1]));
    }
    PHX_CHECK(encroachments > 0);
    phx::mc::CadSurfaceMesh assembled;
    const double sizes[]{requested_size}, tolerances[]{0.4};
    PHX_CHECK(phx::mc::cad_mesh_surface(geometry, curves, sizes, tolerances, 0.5, assembled) ==
              PHX_MC_UNRESOLVED);
    PHX_CHECK(assembled.face_failures.size() == result.refinement_failures.size());
    for (std::size_t i = 0; i < assembled.face_failures.size(); ++i) {
      PHX_CHECK(assembled.face_failures[i].triangle == result.refinement_failures[i].triangle);
      PHX_CHECK(assembled.face_failures[i].curve_segment ==
                result.refinement_failures[i].curve_segment);
    }
  } else {
    PHX_CHECK(status == PHX_MC_OK);
  }
  std::size_t expected_edges = 0;
  for (int32_t use : bank.use_entities)
    expected_edges += bank.sample_offsets[use + 1] - bank.sample_offsets[use] - 1;
  PHX_CHECK(result.boundary_edges.size() == expected_edges);
  PHX_CHECK(result.slivers.empty());
  check_loop(result, 0, result.boundary_edges.size());
  for (const auto& edge : result.boundary_edges) {
    const int32_t curve = bank.use_entities[edge.use];
    PHX_CHECK(edge.curve == curve);
    const auto begin = bank.samples.begin() + bank.sample_offsets[curve];
    const auto end = bank.samples.begin() + bank.sample_offsets[curve + 1];
    const auto a = std::find(begin, end, edge.parameters[0]);
    const auto b = std::find(begin, end, edge.parameters[1]);
    PHX_CHECK(a != end && b != end);
    if (a != end && b != end) PHX_CHECK(std::abs(a - b) == 1);
  }
  // Every seam interior is represented by two distinct UV points with the
  // same curve row and sample index, rather than welded in the chart.
  for (int32_t seam = 0; seam < static_cast<int32_t>(bank.curve_nodes.size()); ++seam) {
    if (!torus && seam != 1) continue;
    const int64_t count = bank.sample_offsets[seam + 1] - bank.sample_offsets[seam];
    for (int32_t index = 1; index < count - 1; ++index) {
      int copies = 0;
      std::array<double, 2> first{};
      for (const auto& vertex : result.vertices) {
        if (vertex.dimension != 1 || vertex.entity != seam || vertex.curve_index != index) continue;
        if (copies == 0)
          first = vertex.uv;
        else
          PHX_CHECK(vertex.uv != first);
        ++copies;
      }
      PHX_CHECK(copies == 2);
    }
  }
  for (const auto& triangle : result.triangles) {
    const auto& a = result.vertices[triangle[0]].uv;
    const auto& b = result.vertices[triangle[1]].uv;
    const auto& c = result.vertices[triangle[2]].uv;
    PHX_CHECK(phx::mc::orient2d(a.data(), b.data(), c.data()) > 0);
    const auto position = [torus](const std::array<double, 2>& uv) {
      const double radial = torus ? 2.0 + 0.5 * std::cos(uv[1]) : 1.0;
      return std::array<double, 3>{radial * std::cos(uv[0]), radial * std::sin(uv[0]),
                                   torus ? 0.5 * std::sin(uv[1]) : uv[1]};
    };
    const auto x = position(a), y = position(b), z = position(c);
    if (!ungraded) {
      check_angle(x, y, z);
      check_angle(y, z, x);
      check_angle(z, x, y);
    }
    const double px = (x[0] + y[0] + z[0]) / 3;
    const double py = (x[1] + y[1] + z[1]) / 3;
    const double pz = (x[2] + y[2] + z[2]) / 3;
    const double radial = std::hypot(px, py);
    const double error =
        torus ? std::abs(std::hypot(radial - 2.0, pz) - 0.5) : std::abs(radial - 1.0);
    PHX_CHECK(error < 0.2);
  }
}

// The kernel's position hook must report, at every final face vertex chart,
// exactly the 3D point that surface assembly emits for that vertex.
void check_position_hook(const CadGeometry& geometry, const CadCurveDiscretization& curves,
                         const double* sizes, const double* tolerances) {
  phx::mc::CadSurfaceMesh mesh;
  const int32_t assembled =
      phx::mc::cad_mesh_surface(geometry, curves, sizes, tolerances, 0.5, mesh);
  PHX_CHECK(assembled == PHX_MC_OK || assembled == PHX_MC_UNRESOLVED);
  if (assembled != PHX_MC_OK && assembled != PHX_MC_UNRESOLVED) return;
  // Assembly reorders rows; match them by classification and parameters.
  std::map<std::tuple<int8_t, int32_t, double, double>, int32_t> rows;
  for (std::size_t row = 0; row < mesh.points.size(); ++row) {
    const int8_t dimension = mesh.vertex_dimensions[row];
    const auto& parameters = mesh.vertex_parameters[row];
    rows[{dimension, mesh.vertex_entities[row], dimension == 0 ? 0.0 : parameters[0],
          dimension == 2 ? parameters[1] : 0.0}] = static_cast<int32_t>(row);
  }
  const auto& model = geometry.model();
  for (int32_t face = 0; face < geometry.surface_count(); ++face) {
    CadFaceMesh local;
    std::vector<std::array<double, 5>> calls;
    const int32_t status = phx::mc::cad_mesh_face(geometry, curves, face, sizes[face],
                                                  tolerances[face], 0.5, local, nullptr, &calls);
    PHX_CHECK(status == PHX_MC_OK || status == PHX_MC_UNRESOLVED);
    std::sort(calls.begin(), calls.end());
    for (const auto& vertex : local.vertices) {
      double first = 0.0, second = 0.0;
      if (vertex.dimension == 1) {
        const int32_t c = vertex.entity;
        const double s = curves.parameters[curves.offsets[c] + vertex.curve_index];
        const double low = model.curve_ranges[2 * c], high = model.curve_ranges[2 * c + 1];
        first = s == 0.0 ? low : s == 1.0 ? high : low + s * (high - low);
      } else if (vertex.dimension == 2) {
        first = vertex.uv[0];
        second = vertex.uv[1];
      }
      const int32_t entity = vertex.dimension == 2 ? face : vertex.entity;
      const auto found = rows.find({vertex.dimension, entity, first, second});
      const int32_t row = found == rows.end() ? -1 : found->second;
      PHX_CHECK(row >= 0);
      if (row < 0) continue;
      const auto& point = mesh.points[static_cast<std::size_t>(row)];
      const std::array<double, 5> low{vertex.uv[0], vertex.uv[1], -INFINITY, -INFINITY, -INFINITY};
      auto it = std::lower_bound(calls.begin(), calls.end(), low);
      PHX_CHECK(it != calls.end() && (*it)[0] == vertex.uv[0] && (*it)[1] == vertex.uv[1]);
      for (; it != calls.end() && (*it)[0] == vertex.uv[0] && (*it)[1] == vertex.uv[1]; ++it)
        PHX_CHECK((*it)[2] == point[0] && (*it)[3] == point[1] && (*it)[4] == point[2]);
    }
  }
}

void polar_patch(bool cone, bool trim = false, double size = 0.2, double trim_top = 1.45,
                 bool probe = false) {
  constexpr double pi = 3.14159265358979323846;
  constexpr double turn = 2.0 * pi;
  constexpr double angle = 0.78539816339744830962;
  const double low = cone ? 1.0 : 0.5;
  const double pole = cone ? 0.0 : pi / 2.0;
  const double radius = cone ? std::tan(angle) : std::cos(low);
  const double height = cone ? low : std::sin(low);
  PlaneWithHole bank;
  bank.kinds.clear();
  bank.integers.clear();
  bank.reals.clear();
  bank.integer_offsets = {0};
  bank.real_offsets = {0};
  bank.surface_nodes.clear();
  bank.curve_nodes.clear();
  bank.pcurve_nodes.clear();
  std::vector<double> frame{0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1};
  if (cone) {
    frame.push_back(0);
    frame.push_back(angle);
  } else
    frame.push_back(1);
  bank.surface_nodes.push_back(bank.add(cone ? "cone" : "sphere", frame));
  bank.curve_nodes.push_back(bank.add("circle3", {0, 0, height, 1, 0, 0, 0, 1, 0, radius}));
  if (cone)
    bank.curve_nodes.push_back(bank.add("line3", {0, 0, 0, std::tan(angle), 0, 1}));
  else
    bank.curve_nodes.push_back(bank.add("circle3", {0, 0, 0, 1, 0, 0, 0, 0, 1, 1}));
  bank.corners = {radius, 0, height, 0, 0, cone ? 0.0 : 1.0};
  bank.curve_corners = {0, 0, 0, 1};
  bank.ranges = {0, turn, low, pole};
  bank.pcurve_nodes.push_back(bank.add("line2", {0, low, 1, 0}));
  bank.pcurve_nodes.push_back(bank.add("line2", {turn, 0, 0, 1}));
  bank.pcurve_nodes.push_back(bank.add("line2", {0, pole, 1, 0}));
  bank.pcurve_nodes.push_back(bank.add("line2", {0, 0, 0, 1}));
  bank.use_entities = {0, 1, 1, 1};
  bank.use_kinds = {0, 0, 1, 0};
  bank.senses = {1, 1, -1, -1};
  bank.use_ranges = {0, turn, low, pole, 0, turn, low, pole};
  bank.loop_offsets = {0, 4};
  bank.loop_surfaces = {0};
  bank.periods = {turn, 0};
  bank.domains = {0, turn, std::min(low, pole), std::max(low, pole)};
  const double meridian = std::abs(pole - low) * (cone ? 1 / std::cos(angle) : 1);
  const int counts[2] = {static_cast<int>(std::ceil(turn * radius / size)),
                         static_cast<int>(std::ceil(meridian / size))};
  bank.samples.clear();
  bank.sample_offsets = {0};
  for (int n : counts) {
    for (int i = 0; i <= n; ++i)
      bank.samples.push_back(static_cast<double>(i) / n);
    bank.sample_offsets.push_back(static_cast<int64_t>(bank.samples.size()));
  }
  if (trim) {
    const std::array<std::array<double, 2>, 4> uv{
        {{2, 1.0}, {2, trim_top}, {3, trim_top}, {3, 1.0}}};
    for (const auto& p : uv)
      bank.corners.insert(bank.corners.end(), {std::cos(p[1]) * std::cos(p[0]),
                                               std::cos(p[1]) * std::sin(p[0]), std::sin(p[1])});
    for (int32_t i = 0; i < 4; ++i) {
      const int32_t j = (i + 1) % 4;
      const double du = uv[j][0] - uv[i][0], dv = uv[j][1] - uv[i][1];
      const int32_t pcurve = bank.add("line2", {uv[i][0], uv[i][1], du, dv});
      bank.pcurve_nodes.push_back(pcurve);
      bank.curve_nodes.push_back(bank.mapped(bank.surface_nodes[0], pcurve));
      bank.curve_corners.insert(bank.curve_corners.end(), {2 + i, 2 + j});
      bank.ranges.insert(bank.ranges.end(), {0, 1});
      bank.use_entities.push_back(2 + i);
      bank.use_kinds.push_back(0);
      bank.senses.push_back(1);
      bank.use_ranges.insert(bank.use_ranges.end(), {0, 1});
      const double length = du == 0 ? std::abs(dv) : std::abs(du * std::cos(uv[i][1]));
      const int n = static_cast<int>(std::ceil(length / size));
      for (int k = 0; k <= n; ++k)
        bank.samples.push_back(static_cast<double>(k) / n);
      bank.sample_offsets.push_back(static_cast<int64_t>(bank.samples.size()));
    }
    bank.loop_offsets = {0, 4, 8};
    bank.loop_surfaces = {0, 0};
  }
  phx_mc_cad_model model = bank.model();
  model.corner_count = trim ? 6 : 2;
  model.curve_count = trim ? 6 : 2;
  model.loop_count = trim ? 2 : 1;
  model.use_count = trim ? 8 : 4;
  CadGeometry geometry;
  PHX_CHECK(geometry.bind(model) == PHX_MC_OK);
  if (!cone && !trim) check_sphere_assembly(bank, size);
  if (cone) check_cone_assembly(bank, size);
  const auto original_samples = bank.samples;
  {
    const double tolerance = 0.4;
    check_position_hook(geometry, {bank.sample_offsets.data(), bank.samples.data()}, &size,
                        &tolerance);
  }
  const CadCurveDiscretization curves{bank.sample_offsets.data(), bank.samples.data()};
  if (trim) {
    phx::mc::CadSurfaceMesh mesh;
    const double tolerance = 0.4;
    PHX_CHECK(phx::mc::cad_mesh_surface(geometry, curves, &size, &tolerance, 0.5, mesh) ==
              PHX_MC_OK);
    check_chart(model, mesh);
    std::vector<double> xyz;
    std::vector<int32_t> triangles;
    std::vector<std::pair<int64_t, int64_t>> expected;
    for (const auto& point : mesh.points)
      xyz.insert(xyz.end(), point.begin(), point.end());
    for (const auto& cell : mesh.triangles)
      triangles.insert(triangles.end(), cell.begin(), cell.end());
    for (std::size_t i = 0; i < mesh.curve_edges.size(); ++i) {
      if (mesh.curve_edge_curves[i] == 1) continue;  // Shared seam is interior.
      const auto& edge = mesh.curve_edges[i];
      expected.emplace_back(std::min(edge[0], edge[1]), std::max(edge[0], edge[1]));
    }
    check_surface_embedding(xyz, triangles, expected);
  }
  std::vector<std::array<double, 2>> metric_points;
  CadFaceMesh result;
  const int32_t status =
      phx::mc::cad_mesh_face(geometry, curves, 0, size, 0.4, 0.5, result, &metric_points);
  PHX_CHECK(bank.samples == original_samples);
  PHX_CHECK(result.pole_sectors.size() == 1);
  if (!result.pole_sectors.empty()) {
    const auto& sectors = result.pole_sectors.front();
    PHX_CHECK(sectors.use == 2);
    PHX_CHECK(sectors.fixed + sectors.free >= 8);
    if (!trim) PHX_CHECK(sectors.fixed > 0);
  }
  for (const auto& edge : result.boundary_edges) {
    if (edge.curve < 0) continue;
    const auto first = bank.samples.begin() + bank.sample_offsets[edge.curve];
    const auto last = bank.samples.begin() + bank.sample_offsets[edge.curve + 1];
    PHX_CHECK(std::find(first, last, edge.parameters[0]) != last);
    PHX_CHECK(std::find(first, last, edge.parameters[1]) != last);
  }
  if (status != PHX_MC_OK) {
    std::fprintf(stderr, "trim probe h=%.17g top=%.17g\n", size, trim_top);
    std::fprintf(stderr,
                 "%s status=%d faces=%zu slivers=%zu omitted=%lld fixed=%lld excluded=%lld "
                 "unresolved=%lld lens=%lld outside=%lld proximity=%lld nonstar=%lld\n",
                 trim   ? "sphere-trim"
                 : cone ? "cone"
                        : "sphere-cap",
                 status, result.triangles.size(), result.slivers.size(),
                 static_cast<long long>(result.omitted_pole_points),
                 static_cast<long long>(result.stats.fixed_triangles_skipped),
                 static_cast<long long>(result.stats.excluded_refusals),
                 static_cast<long long>(result.stats.unresolved_triangles),
                 static_cast<long long>(result.stats.encroachment_refusals),
                 static_cast<long long>(result.stats.outside_refusals),
                 static_cast<long long>(result.stats.proximity_refusals),
                 static_cast<long long>(result.stats.nonstar_refusals));
  }
  if (probe) {
    PHX_CHECK(status == PHX_MC_OK);
    PHX_CHECK(result.stats.unresolved_triangles == 0);
    PHX_CHECK(result.stats.encroachment_refusals == 0);
  } else if (trim) {
    PHX_CHECK(status == PHX_MC_OK);
    PHX_CHECK(result.stats.unresolved_triangles == 0);
    PHX_CHECK(result.stats.encroachment_refusals == 0);
    PHX_CHECK(result.stats.excluded_refusals == 0);
    PHX_CHECK(result.stats.proximity_refusals == 0);
    PHX_CHECK(result.omitted_pole_points > 0);
  } else {
    PHX_CHECK(status == PHX_MC_OK);
  }
  PHX_CHECK(!result.slivers.empty());
  PHX_CHECK(result.stats.fixed_triangles_skipped > 0);
  PHX_CHECK(!metric_points.empty());
  const double nominal_spacing = size * (cone ? std::cos(angle) : 1.0);
  const double adjacent = low + (static_cast<double>(counts[1] - 1) / counts[1]) * (pole - low);
  const double adjacent_spacing = std::abs(adjacent - pole);
  const double ring_spacing =
      adjacent_spacing >= 0.5 * nominal_spacing && adjacent_spacing <= nominal_spacing
          ? adjacent_spacing
          : nominal_spacing;
  {
    // Solid route (graded_pole_rings): the graded base size at the pole is
    // the seam's chord next to it (uniform seam samples: 2 sin(d/2) on the
    // unit sphere, d / cos(angle) along the cone's straight meridian, both
    // over the latitude speed), and the first ring snaps to the seam's first
    // vertex (offset d, the arc) since d is within the ungraded spacing; the
    // next ring steps by at least that chord and at most d. Fails if the
    // snap compares the arc against the chord (the ring then sits 2e-4 short
    // of the seam vertex on the sphere and the ring points beside the seam
    // are omitted) or rings jump to the request.
    CadFaceMesh graded;
    PHX_CHECK(phx::mc::cad_mesh_face(geometry, curves, 0, size, 0.4, 0.5, graded, nullptr, nullptr,
                                     true) == PHX_MC_OK);
    std::vector<double> offsets;
    for (const auto& v : graded.vertices)
      if (v.dimension == 2) offsets.push_back(std::abs(v.uv[1] - pole));
    std::sort(offsets.begin(), offsets.end());
    const double chord = cone ? adjacent_spacing : 2 * std::sin(adjacent_spacing / 2);
    PHX_CHECK(offsets.size() > 3);
    if (offsets.size() > 3) {
      PHX_CHECK(std::abs(offsets.front() - adjacent_spacing) < 1e-12);
      if (!trim) {
        const auto ring = std::find_if(offsets.begin(), offsets.end(),
                                       [&](double x) { return x > offsets.front() + 1e-12; });
        PHX_CHECK(ring != offsets.end() && *ring - offsets.front() >= chord - 1e-12 &&
                  *ring - offsets.front() <= adjacent_spacing + 1e-12);
      }
    }
  }
  for (const auto& uv : metric_points)
    PHX_CHECK(std::abs(uv[1] - pole) >= ring_spacing);
  int bad_angles = 0;
  int first_ring_fan_triangles = 0;
  int protected_triangles = 0, free_triangles = 0;
  double min_fan_angle[2] = {180.0, 180.0}, max_fan_distance[2] = {0.0, 0.0};
  for (const auto& cell : result.triangles) {
    const auto& a = result.vertices[cell[0]].uv;
    const auto& b = result.vertices[cell[1]].uv;
    const auto& c = result.vertices[cell[2]].uv;
    int pole_vertices = 0, ring_vertices = 0;
    for (const int32_t vertex : cell) {
      const auto& v = result.vertices[vertex];
      pole_vertices += v.dimension == 0 && v.entity == 1;
      ring_vertices += std::abs(std::abs(v.uv[1] - pole) - ring_spacing) < 1e-12;
    }
    if (pole_vertices == 1 && ring_vertices == 2) ++first_ring_fan_triangles;
    PHX_CHECK(phx::mc::orient2d(a.data(), b.data(), c.data()) > 0);
    const auto position = [cone](const std::array<double, 2>& uv) {
      const double r = cone ? uv[1] : std::cos(uv[1]);
      return std::array<double, 3>{r * std::cos(uv[0]), r * std::sin(uv[0]),
                                   cone ? uv[1] : std::sin(uv[1])};
    };
    const auto x = position(a), y = position(b), z = position(c);
    const std::array<std::array<double, 3>, 3> xyz{x, y, z};
    if (pole_vertices == 1) {
      bool protected_fan = false;
      for (const auto& edge : result.protected_pole_edges) {
        const bool first = std::find(cell.begin(), cell.end(), edge[0]) != cell.end();
        const bool second = std::find(cell.begin(), cell.end(), edge[1]) != cell.end();
        protected_fan |= first && second;
      }
      const int group = protected_fan ? 0 : 1;
      protected_triangles += protected_fan;
      free_triangles += !protected_fan;
      for (int i = 0; i < 3; ++i) {
        double dot = 0.0, aa = 0.0, bb = 0.0;
        for (int k = 0; k < 3; ++k) {
          const double da = xyz[(i + 1) % 3][k] - xyz[i][k];
          const double db = xyz[(i + 2) % 3][k] - xyz[i][k];
          dot += da * db;
          aa += da * da;
          bb += db * db;
        }
        min_fan_angle[group] =
            std::min(min_fan_angle[group],
                     std::acos(std::clamp(dot / std::sqrt(aa * bb), -1.0, 1.0)) * 180.0 / pi);
      }
      for (int i = 0; i <= 6; ++i)
        for (int j = 0; j <= 6 - i; ++j) {
          const double w0 = i / 6.0, w1 = j / 6.0, w2 = 1.0 - w0 - w1;
          const double px = w0 * x[0] + w1 * y[0] + w2 * z[0];
          const double py = w0 * x[1] + w1 * y[1] + w2 * z[1];
          const double pz = w0 * x[2] + w1 * y[2] + w2 * z[2];
          const double error = cone ? std::abs(std::hypot(px, py) - pz) / std::sqrt(2.0)
                                    : std::abs(std::hypot(std::hypot(px, py), pz) - 1.0);
          max_fan_distance[group] = std::max(max_fan_distance[group], error);
        }
    }
    for (int i = 0; i < 3; ++i) {
      if (!angle_ok(xyz[i], xyz[(i + 1) % 3], xyz[(i + 2) % 3])) {
        ++bad_angles;
        std::fprintf(
            stderr,
            "bad polar angle cone=%d trim=%d h=%g uv=(%.17g %.17g) (%.17g %.17g) (%.17g %.17g)\n",
            cone, trim, size, a[0], a[1], b[0], b[1], c[0], c[1]);
      }
    }
    const double px = (x[0] + y[0] + z[0]) / 3, py = (x[1] + y[1] + z[1]) / 3;
    const double pz = (x[2] + y[2] + z[2]) / 3;
    const double error = cone ? std::abs(std::hypot(px, py) - pz) / std::sqrt(2.0)
                              : std::abs(std::hypot(std::hypot(px, py), pz) - 1.0);
    PHX_CHECK(error < 0.2);
  }
  if (!result.pole_sectors.empty())
    PHX_CHECK(first_ring_fan_triangles >= result.pole_sectors.front().fixed);
  if (!result.pole_sectors.empty()) {
    const auto& s = result.pole_sectors.front();
    PHX_CHECK(protected_triangles == s.fixed);
    std::fprintf(stderr,
                 "polar quality cone=%d trim=%d h=%.3g top=%.3g sectors=%lld/%lld "
                 "protected=%d angle=%.9g distance=%.9g free=%d angle=%.9g distance=%.9g\n",
                 cone, trim, size, trim_top, static_cast<long long>(s.fixed),
                 static_cast<long long>(s.free), protected_triangles, min_fan_angle[0],
                 max_fan_distance[0], free_triangles, min_fan_angle[1], max_fan_distance[1]);
  }
  if (!trim) PHX_CHECK(bad_angles == 0);
}

// A full cylinder turn with no seam is not a closed lifted chart loop. The
// failure must survive the C entry without fabricating a surface candidate.
void periodic_wrap_failure(bool huge = false) {
  constexpr double turn = 6.28318530717958647692;
  PlaneWithHole bank;
  bank.kinds.clear();
  bank.integers.clear();
  bank.reals.clear();
  bank.integer_offsets = {0};
  bank.real_offsets = {0};
  bank.surface_nodes = {bank.add("cylinder", {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1})};
  bank.curve_nodes = {bank.add("circle3", {0, 0, 0, 1, 0, 0, 0, 1, 0, 1})};
  bank.pcurve_nodes = {bank.add("line2", {0, 0, 1, 0})};
  bank.corners = {1, 0, 0};
  bank.curve_corners = {0, 0};
  bank.ranges = {0, turn};
  bank.use_kinds = {0};
  bank.use_entities = {0};
  bank.senses = {1};
  bank.use_ranges = {0, turn};
  bank.loop_offsets = {0, 1};
  bank.loop_surfaces = {0};
  bank.orientation = {1};
  bank.periods = {huge ? std::ldexp(turn, -53) : turn, 0};
  bank.domains = {0, turn, -1, 1};
  phx_mc_cad_model model = bank.model();
  model.corner_count = 1;
  model.surface_count = 1;
  model.curve_count = 1;
  model.loop_count = 1;
  model.use_count = 1;
  const double size = 0.2, tolerance = 0.4, curve_tolerance = 1.0;
  const phx_mc_cad_surface_controls controls{&size, &tolerance, &curve_tolerance, 0.5, 1.3, 1e-8};
  phx_mc_cad_surface_result* handle = nullptr;
  PHX_CHECK(phx_mc_cad_mesh_surface(&model, &controls, &handle, 1) == PHX_MC_UNRESOLVED);
  PHX_CHECK(handle != nullptr);
  if (!handle) return;
  int64_t counts[9]{};
  PHX_CHECK(phx_mc_cad_surface_result_sizes(handle, counts) == PHX_MC_OK);
  PHX_CHECK(counts[0] == 0 && counts[1] == 0 && counts[8] == 1);
  std::vector<int64_t> offsets(static_cast<std::size_t>(counts[5]) + 1), splits(counts[5]);
  std::vector<double> parameters(counts[6]);
  std::vector<phx_mc_cad_curve_failure> curve_failures(counts[7]);
  phx_mc_cad_curve_statistics curve_stats{};
  phx_mc_cad_face_failure failure{};
  phx_mc_cad_surface_arrays arrays{};
  arrays.curve_capacity = counts[5];
  arrays.parameter_capacity = counts[6];
  arrays.failure_capacity = counts[7];
  arrays.face_failure_capacity = 1;
  arrays.curve_offsets = offsets.data();
  arrays.curve_parameters = parameters.data();
  arrays.curve_sag_splits = splits.data();
  arrays.curve_failures = curve_failures.data();
  arrays.curve_statistics = &curve_stats;
  arrays.face_failures = &failure;
  PHX_CHECK(phx_mc_cad_surface_result_export(handle, &arrays) == PHX_MC_OK);
  PHX_CHECK(failure.face == 0 && failure.loop == 0 && failure.axis == 0);
  if (huge)
    PHX_CHECK(failure.reason == PHX_MC_CAD_FACE_SHIFT_UNREPRESENTABLE);
  else
    PHX_CHECK(failure.reason == PHX_MC_CAD_FACE_PERIODIC_WRAP && failure.turns == 1);
  phx_mc_cad_surface_result_free(handle);
}

void quadric_assembly() {
  phx_mc_cad_model model{};
  model.node_count = quadric_node_kinds.size();
  model.node_kinds = quadric_node_kinds.data();
  model.node_integer_offsets = quadric_node_integer_offsets.data();
  model.node_integers = quadric_node_integers.data();
  model.node_real_offsets = quadric_node_real_offsets.data();
  model.node_reals = quadric_node_reals.data();
  model.corner_count = quadric_corner_points.size() / 3;
  model.corner_points = quadric_corner_points.data();
  model.surface_count = quadric_surface_nodes.size();
  model.surface_nodes = quadric_surface_nodes.data();
  model.surface_orientations = quadric_surface_orientations.data();
  model.surface_periods = quadric_surface_periods.data();
  model.surface_parameter_domains = quadric_surface_parameter_domains.data();
  model.curve_count = quadric_curve_nodes.size();
  model.curve_nodes = quadric_curve_nodes.data();
  model.curve_corners = quadric_curve_corners.data();
  model.curve_ranges = quadric_curve_ranges.data();
  model.loop_count = quadric_loop_surfaces.size();
  model.loop_use_offsets = quadric_loop_use_offsets.data();
  model.loop_surfaces = quadric_loop_surfaces.data();
  model.use_count = quadric_use_kinds.size();
  model.use_kinds = quadric_use_kinds.data();
  model.use_entities = quadric_use_entities.data();
  model.use_senses = quadric_use_senses.data();
  model.use_ranges = quadric_use_ranges.data();
  model.use_pcurve_nodes = quadric_use_pcurve_nodes.data();
  model.region_count = quadric_region_surface_offsets.size() - 1;
  model.region_surface_offsets = quadric_region_surface_offsets.data();
  model.region_surfaces = quadric_region_surfaces.data();
  model.region_orientations = quadric_region_orientations.data();
  CadGeometry geometry;
  PHX_CHECK(geometry.bind(model) == PHX_MC_OK);
  constexpr double spacing = 0.12;
  constexpr int intervals = 4096;
  std::vector<int64_t> offsets{0};
  std::vector<double> samples;
  phx::mc::cad::EvaluationWorkspace workspace;
  for (int32_t curve = 0; curve < model.curve_count; ++curve) {
    std::array<double, intervals + 1> cumulative{};
    const double first = model.curve_ranges[2 * curve], last = model.curve_ranges[2 * curve + 1];
    for (int i = 0; i < intervals; ++i) {
      const double parameter = first + (last - first) * (i + 0.5) / intervals;
      double jet[6];
      PHX_CHECK(geometry.jets(geometry.curve_node(curve), &parameter, 1, jet, workspace));
      cumulative[i + 1] = cumulative[i] + std::hypot(std::hypot(jet[3], jet[4]), jet[5]) *
                                              std::abs(last - first) / intervals;
    }
    std::vector<double> breaks{0.0, 1.0};
    for (int64_t use = 0; use < model.use_count; ++use) {
      if (model.use_kinds[use] != 0 || model.use_entities[use] != curve) continue;
      int degree = 0;
      geometry.curve_breakpoints(geometry.pcurve_node(use), model.use_ranges[2 * use],
                                 model.use_ranges[2 * use + 1], breaks, degree);
    }
    std::sort(breaks.begin(), breaks.end());
    breaks.erase(std::unique(breaks.begin(), breaks.end()), breaks.end());
    const auto arc = [&](double s) {
      const double position = s * intervals;
      const int j = std::min(static_cast<int>(position), intervals - 1);
      return cumulative[j] + (position - j) * (cumulative[j + 1] - cumulative[j]);
    };
    samples.push_back(0.0);
    for (std::size_t span = 1; span < breaks.size(); ++span) {
      const double low = arc(breaks[span - 1]), high = arc(breaks[span]);
      const int count = std::max(1, static_cast<int>(std::ceil((high - low) / spacing)));
      for (int i = 1; i < count; ++i) {
        const double target = low + (high - low) * i / count;
        const auto it = std::lower_bound(cumulative.begin(), cumulative.end(), target);
        const int j = static_cast<int>(it - cumulative.begin());
        const double fraction = (target - cumulative[j - 1]) / (cumulative[j] - cumulative[j - 1]);
        samples.push_back((j - 1 + fraction) / intervals);
      }
      samples.push_back(breaks[span]);
    }
    offsets.push_back(static_cast<int64_t>(samples.size()));
  }
  const CadCurveDiscretization input{offsets.data(), samples.data()};
  const double sizes[3]{spacing, spacing, spacing}, tolerances[3]{0.4, 0.4, 0.4};
  const auto run = [&]() {
    phx::mc::CadSurfaceMesh native;
    PHX_CHECK(phx::mc::cad_mesh_surface(geometry, input, sizes, tolerances, 0.5, native) ==
              PHX_MC_OK);
    SurfaceArrays out;
    for (const auto& p : native.points)
      out.points.insert(out.points.end(), p.begin(), p.end());
    for (const auto& t : native.triangles)
      out.triangles.insert(out.triangles.end(), t.begin(), t.end());
    for (const auto& u : native.triangle_uv)
      out.uv.insert(out.uv.end(), u.begin(), u.end());
    for (const auto& r : native.facet_regions)
      out.regions.insert(out.regions.end(), r.begin(), r.end());
    out.patches = native.triangle_patches;
    return out;
  };
  const SurfaceArrays mesh = run(), again = run();
  check_position_hook(geometry, input, sizes, tolerances);
  check_deterministic(mesh, again);
  check_closed(mesh, 2);
  const SurfaceArrays generated = assemble_surface(model, spacing);
  check_closed(generated, 2);
  for (const int32_t workers : {2, 3, 4, 8}) {
    const SurfaceArrays threaded = assemble_surface(model, spacing, workers);
    check_deterministic(generated, threaded);
  }
  for (std::size_t i = 0; i < mesh.regions.size(); i += 2)
    PHX_CHECK(mesh.regions[i] == -1 && mesh.regions[i + 1] == 0);
  for (std::size_t i = 0; i < mesh.points.size(); i += 3) {
    const double x = mesh.points[i], y = mesh.points[i + 1], z = mesh.points[i + 2];
    const double first = std::abs(x * x + y * y - 1.0);
    const double second = std::abs(y * y + z * z - 0.36);
    PHX_CHECK(std::min(first, second) < 8e-15);
  }
  for (std::size_t i = 0; i < mesh.patches.size(); ++i) {
    const double* a = mesh.points.data() + 3 * mesh.triangles[3 * i];
    const double* b = mesh.points.data() + 3 * mesh.triangles[3 * i + 1];
    const double* c = mesh.points.data() + 3 * mesh.triangles[3 * i + 2];
    const double ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
    const double vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
    const double nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const double x = a[0] + b[0] + c[0], y = a[1] + b[1] + c[1], z = a[2] + b[2] + c[2];
    PHX_CHECK(mesh.patches[i] < 2 ? nx * x + ny * y > 0 : ny * y + nz * z > 0);
  }
}

void pole_chord_contacts() {
  using phx::mc::cad_face_segments_conflict;
  const std::array<double, 2> a{0, 0}, b{2, 0}, middle{1, 0}, above{1, 1};
  const std::array<double, 2> end_above{2, 1}, beyond{3, 0};
  // The seam endpoint touches the ring interior, but has a different ID.
  PHX_CHECK(cad_face_segments_conflict(0, 1, a, b, 2, 3, middle, above));
  PHX_CHECK(!cad_face_segments_conflict(0, 1, a, b, 1, 3, b, end_above));
  PHX_CHECK(!cad_face_segments_conflict(0, 1, a, b, 1, 0, b, a));
  PHX_CHECK(cad_face_segments_conflict(0, 1, a, b, 2, 3, middle, beyond));
  PHX_CHECK(cad_face_segments_conflict(0, 1, a, b, 1, 3, b, middle));
}

void split_surface_edge_atomic_and_periodic_alignment() {
  // Build a minimal periodic cylinder surface model with a seam curve at u = 0 / 2*pi.
  constexpr double kPi = 3.14159265358979323846;
  constexpr double kTurn = 2.0 * kPi;
  PlaneWithHole bank;
  bank.loop_offsets = {0, 4};
  bank.loop_surfaces = {0};
  bank.orientation = {1};
  bank.periods = {kTurn, 0.0};
  bank.domains = {0.0, kTurn, 0.0, 1.0};
  bank.surface_nodes = {bank.add("cylinder", {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1.0})};
  bank.curve_nodes = {bank.add("line3", {1, 0, 0, 0, 0, 1})};
  bank.corners = {1, 0, 0, 1, 0, 1};
  bank.curve_corners = {0, 1};
  bank.ranges = {0.0, 1.0};
  // Use 0: seam at u = 0, Use 1: seam at u = 2*pi (same 3D curve, period-shifted UV).
  bank.pcurve_nodes = {
      bank.add("line2", {0.0, 0.0, 0.0, 1.0}), bank.add("line2", {kTurn, 0.0, 0.0, 1.0}),
      bank.add("line2", {0.0, 0.0, 1.0, 0.0}), bank.add("line2", {0.0, 1.0, 1.0, 0.0})};
  bank.use_kinds = {0, 0, 0, 0};
  bank.use_entities = {0, 0, 0, 0};
  bank.senses = {1, -1, 1, -1};
  bank.use_ranges = {0.0, 1.0, 0.0, 1.0, 0.0, kTurn, 0.0, kTurn};
  bank.region_offsets = {0, 1};
  const std::vector<int32_t> region_surfaces{0};
  const std::vector<int8_t> region_orientations{1};

  phx_mc_cad_model m{};
  m.node_count = static_cast<int64_t>(bank.kinds.size());
  m.node_kinds = bank.kinds.data();
  m.node_integer_offsets = bank.integer_offsets.data();
  m.node_integers = bank.integers.data();
  m.node_real_offsets = bank.real_offsets.data();
  m.node_reals = bank.reals.data();
  m.corner_count = 2;
  m.corner_points = bank.corners.data();
  m.surface_count = 1;
  m.surface_nodes = bank.surface_nodes.data();
  m.surface_orientations = bank.orientation.data();
  m.surface_periods = bank.periods.data();
  m.surface_parameter_domains = bank.domains.data();
  m.curve_count = 1;
  m.curve_nodes = bank.curve_nodes.data();
  m.curve_corners = bank.curve_corners.data();
  m.curve_ranges = bank.ranges.data();
  m.loop_count = 1;
  m.loop_use_offsets = bank.loop_offsets.data();
  m.loop_surfaces = bank.loop_surfaces.data();
  m.use_count = 4;
  m.use_kinds = bank.use_kinds.data();
  m.use_entities = bank.use_entities.data();
  m.use_senses = bank.senses.data();
  m.use_ranges = bank.use_ranges.data();
  m.use_pcurve_nodes = bank.pcurve_nodes.data();
  m.region_count = 1;
  m.region_surface_offsets = bank.region_offsets.data();
  m.region_surfaces = region_surfaces.data();
  m.region_orientations = region_orientations.data();

  CadGeometry geometry;
  PHX_CHECK(geometry.bind(m) == PHX_MC_OK);

  auto make_mesh = [&](bool break_second_chord) {
    phx::mc::CadSurfaceMesh mesh;
    mesh.points = {{1, 0, 0},
                   {1, 0, 1},
                   {std::cos(0.5), std::sin(0.5), 0.5},
                   {std::cos(-0.5), std::sin(-0.5), 0.5}};
    mesh.vertex_dimensions = {0, 0, 2, 2};
    mesh.vertex_entities = {0, 1, 0, 0};
    mesh.vertex_parameters = {{0, 0}, {1, 0}, {0.5, 0.5}, {kTurn - 0.5, 0.5}};
    // Triangle 0 uses seam edge (0, 1) at u = 0; Triangle 1 uses seam edge (1, 0) at u = 2*pi,
    // while chord 1 is stored in the shifted period copy u = 0 (offset by -2*pi from triangle 1!).
    mesh.triangles = {{0, 1, 2}, {1, 0, 3}};
    mesh.triangle_patches = {0, 0};
    mesh.triangle_uv = {{0.0, 0.0, 0.0, 1.0, 0.5, 0.5}, {kTurn, 1.0, kTurn, 0.0, kTurn - 0.5, 0.5}};
    mesh.triangle_edge_uses = {{0, -1, -1}, {1, -1, -1}};
    mesh.facet_regions = {{-1, 0}, {-1, 0}};
    mesh.curve_edges = {{0, 1}};
    mesh.curve_edge_curves = {0};
    mesh.curve_edge_parameters = {{0.0, 1.0}};
    mesh.chart.triangles = {{0, 1, 2}, {1, 0, 3}};
    mesh.chart.patches = {0, 0};
    mesh.chart.uv = mesh.triangle_uv;
    mesh.chart.chart_to_mesh = {0, 1};
    mesh.chart.edge_chord = {{0, -1, -1}, {1, -1, -1}};
    mesh.chart.chord_use = {0, 1};
    mesh.chart.chord_loop = {0, 0};
    // Chord 0 goes (0, 0) -> (0, 1) (forward for tri 0's edge 0->1).
    // Chord 1 goes (0, 0) -> (0, 1) in period-0 coordinates (reversed wrt tri 1's edge 1->0
    // at u = 2*pi: start (0,0) aligns with uy=(2*pi,0), end (0,1) aligns with ux=(2*pi,1)).
    mesh.chart.chord_uv = {{0.0, 0.0, 0.0, 1.0}, {0.0, 0.0, 0.0, 1.0}};
    mesh.chart.chord_range = {{0.0, 1.0},
                              break_second_chord ? std::array<double, 2>{std::nan(""), std::nan("")}
                                                 : std::array<double, 2>{0.0, 1.0}};
    return mesh;
  };

  // Case A: Mid-split pcurve evaluation failure on side i = 1 must leave mesh & curves untouched.
  {
    phx::mc::CadSurfaceMesh mesh = make_mesh(true);
    const auto saved_points = mesh.points;
    const auto saved_triangles = mesh.triangles;
    const auto saved_chart_tris = mesh.chart.triangles;
    const auto saved_chords = mesh.chart.chord_uv;
    phx::mc::cad::CurveDiscretization curves;
    curves.offsets = {0, 2};
    curves.parameters = {0.0, 1.0};
    phx_mc_cad_boundary_split rec{};
    PHX_CHECK(phx::mc::cad_split_surface_edge(geometry, curves, mesh, 0, 1, rec) ==
              PHX_MC_INVALID_INPUT);
    PHX_CHECK(mesh.points == saved_points);
    PHX_CHECK(mesh.triangles == saved_triangles);
    PHX_CHECK(mesh.chart.triangles == saved_chart_tris);
    PHX_CHECK(mesh.chart.chord_uv == saved_chords);
    PHX_CHECK(curves.parameters.size() == 2);
  }

  // Case B: Periodic-shifted chord_uv on side i = 1 must align chord orientation cleanly
  // (chord_xm carries (1->m) = (0,1)->(0,0.5) and chord_my carries (m->0) = (0,0.5)->(0,0)).
  {
    phx::mc::CadSurfaceMesh mesh = make_mesh(false);
    phx::mc::cad::CurveDiscretization curves;
    curves.offsets = {0, 2};
    curves.parameters = {0.0, 1.0};
    phx_mc_cad_boundary_split rec{};
    PHX_CHECK(phx::mc::cad_split_surface_edge(geometry, curves, mesh, 0, 1, rec) == PHX_MC_OK);
    PHX_CHECK(mesh.triangles.size() == 4);
    // Side 1 replaced chart_row 1 with (1, m, 3) and appended (m, 0, 3).
    // Since chord 1 ran 0->1 (v: 0->1) while side 1's edge ran 1->0 (v: 1->0),
    // side 1 is reversed: chord_xm must be the upper half [0.5, 1.0], chord_my the lower [0.0,
    // 0.5].
    const int64_t chord_1m = mesh.chart.edge_chord[1][0];
    const int64_t chord_m0 = mesh.chart.edge_chord[3][0];
    PHX_CHECK(chord_1m >= 0 && chord_m0 >= 0 && chord_1m != chord_m0);
    PHX_CHECK(std::abs(mesh.chart.chord_uv[chord_1m][1] - 0.5) < 1e-12 &&
              std::abs(mesh.chart.chord_uv[chord_1m][3] - 1.0) < 1e-12);
    PHX_CHECK(std::abs(mesh.chart.chord_uv[chord_m0][1] - 0.0) < 1e-12 &&
              std::abs(mesh.chart.chord_uv[chord_m0][3] - 0.5) < 1e-12);
    // Chord UVs must stay in their own period copy (no 2*pi seam jump).
    PHX_CHECK(std::abs(mesh.chart.chord_uv[chord_1m][0] - mesh.chart.chord_uv[chord_1m][2]) <
              1e-12);
    PHX_CHECK(std::abs(mesh.chart.chord_uv[chord_m0][0] - mesh.chart.chord_uv[chord_m0][2]) <
              1e-12);
  }
}

}  // namespace

int main() {
  pole_chord_contacts();
  split_surface_edge_atomic_and_periodic_alignment();
  plane_with_hole();
  short_long_corner();
  periodic_rounding_gap();
  cancelling_sheet_jump();
  cancelling_sheet_jump(true);
  cancelling_sheet_jump(false, true);
  periodic_patch(false);
  periodic_patch(true);
  periodic_patch(true, true);
  polar_patch(false);
  polar_patch(false, true);
  polar_patch(false, true, 0.19, 1.44, true);
  polar_patch(false, true, 0.21, 1.46, true);
  polar_patch(false, true, 0.20, 1.40, true);
  polar_patch(true);
  periodic_wrap_failure();
  periodic_wrap_failure(true);
  quadric_assembly();
  return phx::mc::test::finish("test_cad_mesh");
}
