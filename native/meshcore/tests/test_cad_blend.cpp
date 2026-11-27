// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <vector>

#include "cad_blend.hpp"
#include "cad_geometry.hpp"
#include "cad_krawczyk.hpp"
#include "check.hpp"
#include "elementary.hpp"

namespace {

using namespace phx::mc::cad;

constexpr double kHalfPi = phx::mc::elementary::constants::kHalfPi.high;
constexpr double kPi = 2.0 * kHalfPi;

double dot3(const double a[3], const double b[3]) noexcept {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

void cross3(const double a[3], const double b[3], double out[3]) noexcept {
  out[0] = a[1] * b[2] - a[2] * b[1];
  out[1] = a[2] * b[0] - a[0] * b[2];
  out[2] = a[0] * b[1] - a[1] * b[0];
}

double norm3(const double v[3]) noexcept { return std::sqrt(dot3(v, v)); }

double dist3(const double a[3], const double b[3]) noexcept {
  const double dx = a[0] - b[0];
  const double dy = a[1] - b[1];
  const double dz = a[2] - b[2];
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

bool normalize3(const double v[3], double out[3]) noexcept {
  const double l = norm3(v);
  if (!(l > 0.0)) return false;
  out[0] = v[0] / l;
  out[1] = v[1] / l;
  out[2] = v[2] / l;
  return true;
}

bool bits_equal(double a, double b) noexcept {
  return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
}

bool vec_bits_equal(const std::vector<double>& a, const std::vector<double>& b) noexcept {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (!bits_equal(a[i], b[i])) return false;
  }
  return true;
}

bool rail_bits_equal(const BlendRailCurveData& a, const BlendRailCurveData& b) noexcept {
  return a.degree == b.degree && a.count == b.count && vec_bits_equal(a.knots, b.knots) &&
         vec_bits_equal(a.ctrl_3d, b.ctrl_3d) && vec_bits_equal(a.ctrl_uv, b.ctrl_uv);
}

bool result_bits_equal(const BlendRibbonResult& a, const BlendRibbonResult& b) noexcept {
  if (a.status != b.status || a.regularity_certified != b.regularity_certified ||
      a.non_self_intersection_certified != b.non_self_intersection_certified ||
      !bits_equal(a.failure_s, b.failure_s) ||
      !bits_equal(a.certified_position_bound, b.certified_position_bound) ||
      !bits_equal(a.certified_g1_angle_bound, b.certified_g1_angle_bound) ||
      !bits_equal(a.certified_g2_curvature_bound, b.certified_g2_curvature_bound) ||
      !bits_equal(a.max_radius_curvature_product, b.max_radius_curvature_product) ||
      !bits_equal(a.minimum_jacobian_lower_bound, b.minimum_jacobian_lower_bound)) {
    return false;
  }
  if (a.ribbon.u_degree != b.ribbon.u_degree || a.ribbon.v_degree != b.ribbon.v_degree ||
      a.ribbon.num_u != b.ribbon.num_u || a.ribbon.num_v != b.ribbon.num_v ||
      !vec_bits_equal(a.ribbon.u_knots, b.ribbon.u_knots) ||
      !vec_bits_equal(a.ribbon.v_knots, b.ribbon.v_knots) ||
      !vec_bits_equal(a.ribbon.control_points, b.ribbon.control_points) ||
      !vec_bits_equal(a.ribbon.weights, b.ribbon.weights)) {
    return false;
  }
  if (!rail_bits_equal(a.rail1, b.rail1) || !rail_bits_equal(a.rail2, b.rail2) ||
      !rail_bits_equal(a.spine_curve, b.spine_curve)) {
    return false;
  }
  if (a.samples.size() != b.samples.size()) return false;
  for (std::size_t i = 0; i < a.samples.size(); ++i) {
    const auto& sa = a.samples[i];
    const auto& sb = b.samples[i];
    if (!bits_equal(sa.s, sb.s) || !bits_equal(sa.radius, sb.radius) ||
        !bits_equal(sa.kappa1_max, sb.kappa1_max) || !bits_equal(sa.kappa2_max, sb.kappa2_max) ||
        sa.krawczyk_certified != sb.krawczyk_certified) {
      return false;
    }
    for (int c = 0; c < 3; ++c) {
      if (!bits_equal(sa.spine[c], sb.spine[c]) || !bits_equal(sa.p1[c], sb.p1[c]) ||
          !bits_equal(sa.p2[c], sb.p2[c]) || !bits_equal(sa.n1[c], sb.n1[c]) ||
          !bits_equal(sa.n2[c], sb.n2[c])) {
        return false;
      }
    }
    for (int c = 0; c < 2; ++c) {
      if (!bits_equal(sa.uv1[c], sb.uv1[c]) || !bits_equal(sa.uv2[c], sb.uv2[c])) return false;
    }
  }
  return true;
}

// Convert a cubic polynomial on [a, b] given by values at 4 uniform nodes into exact Bezier
// control points on [a, b] (exact reproduction for any polynomial of degree <= 3).
std::array<double, 4> cubic_bezier_from_samples(double y0, double y1, double y2, double y3) {
  // Inverse of Bernstein evaluation matrix at t = {0, 1/3, 2/3, 1}.
  // B(0)   = c0
  // B(1/3) = (8 c0 + 12 c1 + 6 c2 + c3) / 27
  // B(2/3) = (c0 + 6 c1 + 12 c2 + 8 c3) / 27
  // B(1)   = c3
  const double c0 = y0;
  const double c3 = y3;
  const double r1 = 27.0 * y1 - 8.0 * c0 - c3;   // = 12 c1 + 6 c2
  const double r2 = 27.0 * y2 - c0 - 8.0 * c3;   // = 6 c1 + 12 c2
  const double c1 = (2.0 * r1 - r2) / 18.0;
  const double c2 = (2.0 * r2 - r1) / 18.0;
  return {c0, c1, c2, c3};
}

struct ModelBuilder {
  std::vector<int32_t> node_kinds;
  std::vector<int64_t> int_offsets{0};
  std::vector<int64_t> ints;
  std::vector<int64_t> real_offsets{0};
  std::vector<double> reals;
  std::vector<int64_t> loop_use_offsets{0};
  std::vector<int64_t> region_surface_offsets{0};

  int32_t add_raw(int32_t kind, const std::vector<int64_t>& node_ints,
                  const std::vector<double>& node_reals) {
    const auto id = static_cast<int32_t>(node_kinds.size());
    node_kinds.push_back(kind);
    ints.insert(ints.end(), node_ints.begin(), node_ints.end());
    int_offsets.push_back(static_cast<int64_t>(ints.size()));
    reals.insert(reals.end(), node_reals.begin(), node_reals.end());
    real_offsets.push_back(static_cast<int64_t>(reals.size()));
    return id;
  }

  int32_t add_template(const char* name, std::initializer_list<double> coeffs) {
    const int32_t tid = template_index(name);
    PHX_CHECK(tid >= 0);
    return add_raw(PHX_MC_CAD_NODE_TEMPLATE, {tid}, std::vector<double>(coeffs));
  }

  int32_t add_plane(double ox, double oy, double oz, double e1x, double e1y, double e1z, double e2x,
                    double e2y, double e2z) {
    return add_template("plane", {ox, oy, oz, e1x, e1y, e1z, e2x, e2y, e2z});
  }

  int32_t add_cylinder(double ox, double oy, double oz, double e1x, double e1y, double e1z,
                       double e2x, double e2y, double e2z, double ax, double ay, double az,
                       double radius) {
    return add_template("cylinder",
                        {ox, oy, oz, e1x, e1y, e1z, e2x, e2y, e2z, ax, ay, az, radius});
  }

  int32_t add_line3(double ox, double oy, double oz, double dx, double dy, double dz) {
    return add_template("line3", {ox, oy, oz, dx, dy, dz});
  }

  int32_t add_circle3(double cx, double cy, double cz, double e1x, double e1y, double e1z,
                      double e2x, double e2y, double e2z, double radius) {
    return add_template("circle3", {cx, cy, cz, e1x, e1y, e1z, e2x, e2y, e2z, radius});
  }

  // Adds an exact cubic B-spline 3D curve reproducing any degree <= 3 polynomial fn(t) on [t0, t1].
  int32_t add_cubic_bspline_curve3(double t0, double t1,
                                   const std::function<std::array<double, 3>(double)>& fn) {
    std::array<std::array<double, 3>, 4> samples{};
    for (int i = 0; i < 4; ++i) {
      const double t = t0 + (t1 - t0) * (static_cast<double>(i) / 3.0);
      samples[static_cast<std::size_t>(i)] = fn(t);
    }
    std::vector<double> r = {t0, t0, t0, t0, t1, t1, t1, t1};
    std::array<std::array<double, 4>, 3> ctrl{};
    for (int c = 0; c < 3; ++c) {
      ctrl[static_cast<std::size_t>(c)] = cubic_bezier_from_samples(
          samples[0][static_cast<std::size_t>(c)], samples[1][static_cast<std::size_t>(c)],
          samples[2][static_cast<std::size_t>(c)], samples[3][static_cast<std::size_t>(c)]);
    }
    for (int i = 0; i < 4; ++i) {
      for (int c = 0; c < 3; ++c) {
        r.push_back(ctrl[static_cast<std::size_t>(c)][static_cast<std::size_t>(i)]);
      }
    }
    for (int i = 0; i < 4; ++i) r.push_back(1.0);
    return add_raw(PHX_MC_CAD_NODE_BSPLINE_CURVE, {3, 4, 3}, r);
  }

  // Adds an exact bicubic B-spline surface reproducing any degree <= (3, 3) polynomial fn(u, v)
  // on [u0, u1] x [v0, v1].
  int32_t add_bicubic_bspline_surface(
      double u0, double u1, double v0, double v1,
      const std::function<std::array<double, 3>(double, double)>& fn) {
    double grid[4][4][3]{};
    for (int i = 0; i < 4; ++i) {
      const double u = u0 + (u1 - u0) * (static_cast<double>(i) / 3.0);
      for (int j = 0; j < 4; ++j) {
        const double v = v0 + (v1 - v0) * (static_cast<double>(j) / 3.0);
        const auto p = fn(u, v);
        for (int c = 0; c < 3; ++c) grid[i][j][c] = p[static_cast<std::size_t>(c)];
      }
    }
    // Transform along v first, then along u.
    double tmp[4][4][3]{}, ctrl[4][4][3]{};
    for (int i = 0; i < 4; ++i) {
      for (int c = 0; c < 3; ++c) {
        const auto cv =
            cubic_bezier_from_samples(grid[i][0][c], grid[i][1][c], grid[i][2][c], grid[i][3][c]);
        for (int j = 0; j < 4; ++j) tmp[i][j][c] = cv[static_cast<std::size_t>(j)];
      }
    }
    for (int j = 0; j < 4; ++j) {
      for (int c = 0; c < 3; ++c) {
        const auto cu =
            cubic_bezier_from_samples(tmp[0][j][c], tmp[1][j][c], tmp[2][j][c], tmp[3][j][c]);
        for (int i = 0; i < 4; ++i) ctrl[i][j][c] = cu[static_cast<std::size_t>(i)];
      }
    }
    std::vector<double> r = {u0, u0, u0, u0, u1, u1, u1, u1, v0, v0, v0, v0, v1, v1, v1, v1};
    for (int i = 0; i < 4; ++i) {
      for (int j = 0; j < 4; ++j) {
        for (int c = 0; c < 3; ++c) r.push_back(ctrl[i][j][c]);
      }
    }
    for (int k = 0; k < 16; ++k) r.push_back(1.0);
    return add_raw(PHX_MC_CAD_NODE_BSPLINE_SURFACE, {3, 3, 4, 4}, r);
  }

  int32_t add_blend_patch(const BlendSurfacePatchData& patch) {
    std::vector<double> r;
    r.reserve(patch.u_knots.size() + patch.v_knots.size() + patch.control_points.size() +
              patch.weights.size());
    r.insert(r.end(), patch.u_knots.begin(), patch.u_knots.end());
    r.insert(r.end(), patch.v_knots.begin(), patch.v_knots.end());
    r.insert(r.end(), patch.control_points.begin(), patch.control_points.end());
    r.insert(r.end(), patch.weights.begin(), patch.weights.end());
    return add_raw(PHX_MC_CAD_NODE_BSPLINE_SURFACE,
                   {patch.u_degree, patch.v_degree, patch.num_u, patch.num_v}, r);
  }

  phx_mc_cad_model view() const {
    phx_mc_cad_model m{};
    m.node_count = static_cast<int64_t>(node_kinds.size());
    m.node_kinds = node_kinds.data();
    m.node_integer_offsets = int_offsets.data();
    m.node_integers = ints.data();
    m.node_real_offsets = real_offsets.data();
    m.node_reals = reals.data();
    m.loop_use_offsets = loop_use_offsets.data();
    m.region_surface_offsets = region_surface_offsets.data();
    return m;
  }
};

// Independent normal curvature check for G2 surfaces along u = u_rail at parameter v.
double measure_g2_curvature_mismatch(const CadGeometry& geom, int32_t surf_node, int8_t surf_sign,
                                     const BlendSurfacePatchData& ribbon,
                                     const BlendRailCurveData& rail, double u_rail,
                                     double ribbon_orient, double v) {
  EvaluationWorkspace ws;
  double rjet[18], uv[2], sjet[18];
  PHX_CHECK(evaluate_blend_surface(ribbon, u_rail, v, 2, rjet));
  PHX_CHECK(evaluate_blend_rail_uv(rail, v, 0, uv));
  PHX_CHECK(geom.jets(surf_node, uv, 2, sjet, ws));
  double rn[3];
  cross3(rjet + 3, rjet + 6, rn);
  PHX_CHECK(normalize3(rn, rn));
  for (int c = 0; c < 3; ++c) rn[c] *= ribbon_orient;
  const double ru2 = dot3(rjet + 3, rjet + 3);
  const double k_rib = dot3(rjet + 9, rn) / ru2;

  SurfaceDifferential sd{};
  PHX_CHECK(surface_differential(sjet, sd));
  double t_hat[3];
  PHX_CHECK(normalize3(rjet + 3, t_hat));
  const double e = sd.first_form[0], f = sd.first_form[1], g = sd.first_form[2];
  const double det = e * g - f * f;
  const double b0 = dot3(t_hat, sjet + 3), b1 = dot3(t_hat, sjet + 6);
  const double du = (g * b0 - f * b1) / det;
  const double dv = (e * b1 - f * b0) / det;
  const double k_surf = static_cast<double>(surf_sign) *
                        (sd.second_form[0] * du * du + 2.0 * sd.second_form[1] * du * dv +
                         sd.second_form[2] * dv * dv);
  return std::fabs(k_rib - k_surf);
}

void test_radius_law_evaluations() {
  // Cubic Hermite: 0.10 -> 0.25 (at s = 0.5) -> 0.12.
  RadiusLaw herm;
  herm.kind = RadiusLawKind::kCubicHermite;
  herm.r0 = 0.10;
  herm.r1 = 0.12;
  herm.dr0 = 0.58;
  herm.dr1 = -0.54;
  double r = 0.0, dr = 0.0, d2r = 0.0;
  PHX_CHECK(herm.evaluate(0.0, r, dr, d2r));
  PHX_CHECK_NEAR(r, 0.10, 1e-15);
  PHX_CHECK_NEAR(dr, 0.58, 1e-15);
  PHX_CHECK(herm.evaluate(0.5, r, dr, d2r));
  PHX_CHECK_NEAR(r, 0.25, 1e-15);
  PHX_CHECK(herm.evaluate(1.0, r, dr, d2r));
  PHX_CHECK_NEAR(r, 0.12, 1e-15);
  PHX_CHECK_NEAR(dr, -0.54, 1e-15);

  // Finite-difference check for B-spline radius law.
  RadiusLaw bsp;
  bsp.kind = RadiusLawKind::kBSpline;
  bsp.degree = 3;
  bsp.knots = {0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0};
  bsp.control_values = {0.10, 0.18, 0.26, 0.20, 0.12};
  for (double s : {0.1, 0.35, 0.62, 0.88}) {
    PHX_CHECK(bsp.evaluate(s, r, dr, d2r));
    const double h = 1e-5;
    double rp = 0.0, rm = 0.0, d_tmp = 0.0, d2_tmp = 0.0;
    PHX_CHECK(bsp.evaluate(s + h, rp, d_tmp, d2_tmp));
    PHX_CHECK(bsp.evaluate(s - h, rm, d_tmp, d2_tmp));
    PHX_CHECK_NEAR(dr, (rp - rm) / (2.0 * h), 1e-7);
    PHX_CHECK_NEAR(d2r, (rp - 2.0 * r + rm) / (h * h), 1e-5);
  }
}

void test_plane_to_plane_constant_g1() {
  ModelBuilder mb;
  // Plane 1: z = 0, normal +z. Plane 2: y = 0, normal (1,0,0) x (0,0,1) = (0,-1,0) => sign2 = -1.
  const int32_t plane_xy = mb.add_plane(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0);
  const int32_t plane_xz = mb.add_plane(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
  const int32_t edge = mb.add_line3(0.0, 0.0, 0.0, 2.0, 0.0, 0.0);

  CadGeometry geom;
  PHX_CHECK(geom.bind(mb.view()) == PHX_MC_OK);

  BlendGuide guide;
  guide.edge_node = edge;
  guide.edge_t0 = 0.0;
  guide.edge_t1 = 1.0;

  BlendOptions opts;
  opts.profile = BlendProfileKind::kCircularG1;
  opts.radius_law.kind = RadiusLawKind::kConstant;
  opts.radius_law.r0 = 0.25;
  opts.sign1 = 1;
  opts.sign2 = -1;
  opts.min_samples = 9;
  opts.max_samples = 65;

  const BlendRibbonResult res = trace_rolling_ball_ribbon(geom, plane_xy, plane_xz, guide, opts);
  if (res.status != BlendStatus::kCertified) {
    std::fprintf(stderr, "plane-plane failed: status=%d failure_s=%.6g reason=%s\n",
                 static_cast<int>(res.status), res.failure_s, res.reason.c_str());
  }
  PHX_CHECK(res.status == BlendStatus::kCertified);
  if (res.status != BlendStatus::kCertified) return;
  PHX_CHECK(res.regularity_certified);
  PHX_CHECK(res.non_self_intersection_certified);
  PHX_CHECK(res.minimum_jacobian_lower_bound > 0.0);
  PHX_CHECK(res.certified_position_bound < 1e-12);
  PHX_CHECK(res.certified_g1_angle_bound < 1e-12);
  PHX_CHECK(res.ribbon.u_degree == 2);
  PHX_CHECK(res.ribbon.v_degree == 3);
  PHX_CHECK(res.ribbon.num_u == 3);
  PHX_CHECK(res.samples.size() == 9);
  for (const auto& smp : res.samples) {
    PHX_CHECK(smp.krawczyk_certified);
    PHX_CHECK_NEAR(smp.radius, 0.25, 1e-15);
    PHX_CHECK_NEAR(smp.spine[1], 0.25, 1e-13);
    PHX_CHECK_NEAR(smp.spine[2], 0.25, 1e-13);
    PHX_CHECK_NEAR(smp.p1[1], 0.25, 1e-13);
    PHX_CHECK_NEAR(smp.p1[2], 0.0, 1e-13);
    PHX_CHECK_NEAR(smp.p2[1], 0.0, 1e-13);
    PHX_CHECK_NEAR(smp.p2[2], 0.25, 1e-13);
  }
  // Exact weight w1 = cos(pi/4) = sqrt(2)/2 along the middle row!
  for (int32_t j = 0; j < res.ribbon.num_v; ++j) {
    PHX_CHECK_NEAR(res.ribbon.weights[static_cast<std::size_t>(res.ribbon.num_v + j)],
                   std::sqrt(0.5), 1e-13);
  }
  // Every point (u, v) on the rational circular ribbon lies at exact distance R = 0.25 from spine!
  for (int iu = 0; iu <= 10; ++iu) {
    const double u = static_cast<double>(iu) / 10.0;
    for (int iv = 0; iv <= 10; ++iv) {
      const double v = static_cast<double>(iv) / 10.0;
      double rjet[9], sp[3];
      PHX_CHECK(evaluate_blend_surface(res.ribbon, u, v, 1, rjet));
      PHX_CHECK(evaluate_blend_rail_3d(res.spine_curve, v, 0, sp));
      PHX_CHECK_NEAR(dist3(rjet, sp), 0.25, 1e-13);
      PHX_CHECK_NEAR(rjet[0], 2.0 * v, 1e-13);
    }
  }
  // Verify BlendSurfacePatchData binds cleanly into CadGeometry as a native BSPLINE_SURFACE!
  {
    ModelBuilder mb_patch;
    const int32_t patch_node = mb_patch.add_blend_patch(res.ribbon);
    CadGeometry geom2;
    PHX_CHECK(geom2.bind(mb_patch.view()) == PHX_MC_OK);
    EvaluationWorkspace ws;
    const double uv_test[2] = {0.37, 0.61};
    double j_cad[18], j_eval[18];
    PHX_CHECK(geom2.jets(patch_node, uv_test, 2, j_cad, ws));
    PHX_CHECK(evaluate_blend_surface(res.ribbon, uv_test[0], uv_test[1], 2, j_eval));
    for (int k = 0; k < 18; ++k) PHX_CHECK_NEAR(j_cad[k], j_eval[k], 1e-13);
  }

  // Verify standalone solve_rolling_ball_station and seed-only guide (edge_node < 0).
  BlendRibbonSample single{};
  PHX_CHECK(solve_rolling_ball_station(geom, plane_xy, plane_xz, guide, opts, 0.5, nullptr, nullptr,
                                       nullptr, nullptr, 0, single) == BlendStatus::kCertified);
  PHX_CHECK(single.krawczyk_certified);
  PHX_CHECK_NEAR(single.spine[0], 1.0, 1e-13);
  PHX_CHECK_NEAR(single.spine[1], 0.25, 1e-13);
  PHX_CHECK_NEAR(single.spine[2], 0.25, 1e-13);

  BlendGuide seed_guide;
  seed_guide.edge_node = -1;
  seed_guide.has_seed_start = true;
  seed_guide.seed_uv1_start[0] = 0.0, seed_guide.seed_uv1_start[1] = 0.25;
  seed_guide.seed_uv2_start[0] = 0.0, seed_guide.seed_uv2_start[1] = 0.25;
  seed_guide.has_seed_end = true;
  seed_guide.seed_uv1_end[0] = 2.0, seed_guide.seed_uv1_end[1] = 0.25;
  seed_guide.seed_uv2_end[0] = 2.0, seed_guide.seed_uv2_end[1] = 0.25;
  const BlendRibbonResult seed_res =
      trace_rolling_ball_ribbon(geom, plane_xy, plane_xz, seed_guide, opts);
  PHX_CHECK(seed_res.status == BlendStatus::kCertified);
  PHX_CHECK(seed_res.certified_position_bound < 1e-12);
  PHX_CHECK(seed_res.certified_g1_angle_bound < 1e-12);
}

void test_plane_to_cylinder_g1_and_g2() {
  ModelBuilder mb;
  const int32_t cyl =
      mb.add_cylinder(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0);
  const int32_t plane_xy = mb.add_plane(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0);
  const int32_t edge_arc =
      mb.add_circle3(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0);

  CadGeometry geom;
  PHX_CHECK(geom.bind(mb.view()) == PHX_MC_OK);

  BlendGuide guide;
  guide.edge_node = edge_arc;
  guide.edge_t0 = 0.0;
  guide.edge_t1 = kHalfPi;
  guide.domain1_lo[0] = -1.0, guide.domain1_hi[0] = 3.0;
  guide.domain1_lo[1] = -2.0, guide.domain1_hi[1] = 2.0;
  guide.domain2_lo[0] = -3.0, guide.domain2_hi[0] = 3.0;
  guide.domain2_lo[1] = -3.0, guide.domain2_hi[1] = 3.0;

  // 1. Exterior circular G1 fillet around cylinder base (R = 0.2).
  {
    BlendOptions opts;
    opts.profile = BlendProfileKind::kCircularG1;
    opts.radius_law.kind = RadiusLawKind::kConstant;
    opts.radius_law.r0 = 0.2;
    opts.sign1 = 1;
    opts.sign2 = 1;
    opts.position_tolerance = 1e-6;
    opts.angular_tolerance = 1e-5;
    opts.min_samples = 17;
    opts.max_samples = 65;

    const BlendRibbonResult res = trace_rolling_ball_ribbon(geom, cyl, plane_xy, guide, opts);
    PHX_CHECK(res.status == BlendStatus::kCertified);
    PHX_CHECK(res.regularity_certified);
    PHX_CHECK(res.non_self_intersection_certified);
    PHX_CHECK(res.certified_position_bound < 1e-6);
    PHX_CHECK(res.certified_g1_angle_bound < 1e-5);
    for (const auto& smp : res.samples) {
      PHX_CHECK(smp.krawczyk_certified);
      const double r_spine = std::hypot(smp.spine[0], smp.spine[1]);
      PHX_CHECK_NEAR(r_spine, 1.2, 1e-12);
      PHX_CHECK_NEAR(smp.spine[2], 0.2, 1e-12);
      PHX_CHECK_NEAR(smp.p1[2], 0.2, 1e-12);
      PHX_CHECK_NEAR(std::hypot(smp.p2[0], smp.p2[1]), 1.2, 1e-12);
    }
  }

  // 2. Exterior quintic G2 fillet around cylinder base (R = 0.2).
  {
    BlendOptions opts;
    opts.profile = BlendProfileKind::kQuinticG2;
    opts.radius_law.kind = RadiusLawKind::kConstant;
    opts.radius_law.r0 = 0.2;
    opts.sign1 = 1;
    opts.sign2 = 1;
    opts.position_tolerance = 1e-6;
    opts.angular_tolerance = 1e-5;
    opts.min_samples = 17;
    opts.max_samples = 65;

    const BlendRibbonResult res = trace_rolling_ball_ribbon(geom, cyl, plane_xy, guide, opts);
    PHX_CHECK(res.status == BlendStatus::kCertified);
    PHX_CHECK(res.regularity_certified);
    PHX_CHECK(res.non_self_intersection_certified);
    PHX_CHECK(res.ribbon.u_degree == 5);
    PHX_CHECK(res.ribbon.num_u == 6);
    PHX_CHECK(res.certified_position_bound < 1e-6);
    PHX_CHECK(res.certified_g1_angle_bound < 1e-5);
    PHX_CHECK(res.certified_g2_curvature_bound < 1e-4);

    // Independently check G2 curvature continuity along both rails!
    EvaluationWorkspace ws;
    double rjet[9], uv1[2], sjet[18];
    PHX_CHECK(evaluate_blend_surface(res.ribbon, 0.0, 0.5, 1, rjet));
    PHX_CHECK(evaluate_blend_rail_uv(res.rail1, 0.5, 0, uv1));
    PHX_CHECK(geom.jets(cyl, uv1, 2, sjet, ws));
    double rn[3];
    cross3(rjet + 3, rjet + 6, rn);
    SurfaceDifferential sd{};
    PHX_CHECK(surface_differential(sjet, sd));
    const double orient = (dot3(rn, sd.normal) >= 0.0) ? 1.0 : -1.0;
    for (double v : {0.1, 0.35, 0.5, 0.72, 0.9}) {
      PHX_CHECK(measure_g2_curvature_mismatch(geom, cyl, 1, res.ribbon, res.rail1, 0.0, orient,
                                              v) < 1e-5);
      PHX_CHECK(measure_g2_curvature_mismatch(geom, plane_xy, 1, res.ribbon, res.rail2, 1.0,
                                              orient, v) < 1e-5);
    }
  }
}

void test_nurbs_to_plane_g1_g2_and_variable_radius() {
  ModelBuilder mb;
  // Curved bicubic NURBS wall S1(u, v) = (u, 0.12*u*(1-u) + 0.14*v^2 - 0.04*u*(1-u)*v, v)
  // meeting plane z = 0 along the curved edge E(t) = (t, 0.12*t*(1-t), 0).
  // S1_u ~ (1, 0.12*(1-2u), 0), S1_v ~ (0, 0.28*v - 0.04*u*(1-u), 1)
  // => N1 = S1_u x S1_v ~ (..., -1, ...) => sign1 = -1 points toward +y!
  const int32_t nurbs1 = mb.add_bicubic_bspline_surface(
      -0.25, 1.25, -0.15, 0.90, [](double u, double v) -> std::array<double, 3> {
        const double y = 0.12 * u * (1.0 - u) + 0.14 * v * v - 0.04 * u * (1.0 - u) * v;
        return {u, y, v};
      });
  const int32_t plane_z0 = mb.add_plane(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0);
  const int32_t edge = mb.add_cubic_bspline_curve3(0.0, 1.0, [](double t) -> std::array<double, 3> {
    return {t, 0.12 * t * (1.0 - t), 0.0};
  });

  CadGeometry geom;
  PHX_CHECK(geom.bind(mb.view()) == PHX_MC_OK);

  BlendGuide guide;
  guide.edge_node = edge;
  guide.edge_t0 = 0.0;
  guide.edge_t1 = 1.0;
  guide.domain1_lo[0] = -0.25, guide.domain1_hi[0] = 1.25;
  guide.domain1_lo[1] = -0.15, guide.domain1_hi[1] = 0.90;
  guide.domain2_lo[0] = -1.0, guide.domain2_hi[0] = 2.0;
  guide.domain2_lo[1] = -1.0, guide.domain2_hi[1] = 2.0;

  // 1. Constant-radius NURBS-to-plane G1 and G2 fillets (nonzero normal curvature on NURBS!).
  for (BlendProfileKind prof : {BlendProfileKind::kCircularG1, BlendProfileKind::kQuinticG2}) {
    BlendOptions opts;
    opts.profile = prof;
    opts.radius_law.kind = RadiusLawKind::kConstant;
    opts.radius_law.r0 = 0.16;
    opts.sign1 = -1;
    opts.sign2 = 1;
    opts.position_tolerance = 1e-6;
    opts.angular_tolerance = 1e-5;
    opts.min_samples = 17;
    opts.max_samples = 97;

    const BlendRibbonResult res = trace_rolling_ball_ribbon(geom, nurbs1, plane_z0, guide, opts);
    PHX_CHECK(res.status == BlendStatus::kCertified);
    PHX_CHECK(res.regularity_certified);
    PHX_CHECK(res.non_self_intersection_certified);
    PHX_CHECK(res.certified_position_bound < 1e-6);
    PHX_CHECK(res.certified_g1_angle_bound < 1e-5);
    if (prof == BlendProfileKind::kQuinticG2) {
      PHX_CHECK(res.certified_g2_curvature_bound < 1e-3);
      EvaluationWorkspace ws;
      double rjet[9], uv1[2], sjet[18];
      PHX_CHECK(evaluate_blend_surface(res.ribbon, 0.0, 0.5, 1, rjet));
      PHX_CHECK(evaluate_blend_rail_uv(res.rail1, 0.5, 0, uv1));
      PHX_CHECK(geom.jets(nurbs1, uv1, 2, sjet, ws));
      double rn[3];
      cross3(rjet + 3, rjet + 6, rn);
      SurfaceDifferential sd{};
      PHX_CHECK(surface_differential(sjet, sd));
      const double orient = (-dot3(rn, sd.normal) >= 0.0) ? 1.0 : -1.0;
      for (double v : {0.15, 0.5, 0.85}) {
        PHX_CHECK(measure_g2_curvature_mismatch(geom, nurbs1, -1, res.ribbon, res.rail1, 0.0,
                                                orient, v) < 1e-4);
        PHX_CHECK(measure_g2_curvature_mismatch(geom, plane_z0, 1, res.ribbon, res.rail2, 1.0,
                                                orient, v) < 1e-4);
      }
    }
  }

  // 2. Variable-radius Cubic Hermite fillet (R smoothly 0.10 -> 0.25 -> 0.12)!
  {
    BlendOptions opts;
    opts.profile = BlendProfileKind::kCircularG1;
    opts.radius_law.kind = RadiusLawKind::kCubicHermite;
    opts.radius_law.r0 = 0.10;
    opts.radius_law.r1 = 0.12;
    opts.radius_law.dr0 = 0.58;
    opts.radius_law.dr1 = -0.54;
    opts.sign1 = -1;
    opts.sign2 = 1;
    opts.position_tolerance = 1e-6;
    opts.angular_tolerance = 1e-5;
    opts.min_samples = 17;
    opts.max_samples = 129;

    const BlendRibbonResult res = trace_rolling_ball_ribbon(geom, nurbs1, plane_z0, guide, opts);
    PHX_CHECK(res.status == BlendStatus::kCertified);
    PHX_CHECK(res.regularity_certified);
    PHX_CHECK(res.non_self_intersection_certified);
    PHX_CHECK(res.certified_position_bound < 1e-6);
    PHX_CHECK(res.certified_g1_angle_bound < 1e-5);
    PHX_CHECK(res.minimum_jacobian_lower_bound > 0.0);

    // Independently verify envelope tangency C'(s) . U_i(s) + R'(s) = 0 (where U_i = (P_i - C)/R
    // = -sign_i * N_i) and moving-sphere characteristic-circle geometry across v in [0, 1]!
    EvaluationWorkspace ws;
    double max_env_err = 0.0;
    double max_sphere_err = 0.0;
    double max_char_plane_err = 0.0;
    for (int k = 1; k < 20; ++k) {
      const double v = static_cast<double>(k) / 20.0;
      double r = 0.0, dr = 0.0, d2r = 0.0;
      PHX_CHECK(opts.radius_law.evaluate(v, r, dr, d2r));
      double sp_jet[9], uv1[2], uv2[2], j1[18], j2[18];
      PHX_CHECK(evaluate_blend_rail_3d(res.spine_curve, v, 1, sp_jet));
      PHX_CHECK(evaluate_blend_rail_uv(res.rail1, v, 0, uv1));
      PHX_CHECK(evaluate_blend_rail_uv(res.rail2, v, 0, uv2));
      PHX_CHECK(geom.jets(nurbs1, uv1, 2, j1, ws));
      PHX_CHECK(geom.jets(plane_z0, uv2, 2, j2, ws));
      SurfaceDifferential sd1{}, sd2{};
      PHX_CHECK(surface_differential(j1, sd1));
      PHX_CHECK(surface_differential(j2, sd2));

      // Sphere outward contact normals U_i = -sign_i * N_i = (P_i - C) / R.
      const double u1[3] = {-opts.sign1 * sd1.normal[0], -opts.sign1 * sd1.normal[1],
                            -opts.sign1 * sd1.normal[2]};
      const double u2[3] = {-opts.sign2 * sd2.normal[0], -opts.sign2 * sd2.normal[1],
                            -opts.sign2 * sd2.normal[2]};
      const double env1 = std::fabs(dot3(sp_jet + 3, u1) + dr);
      const double env2 = std::fabs(dot3(sp_jet + 3, u2) + dr);
      max_env_err = std::max({max_env_err, env1, env2});

      // Verify interior cross-section points lie on the moving sphere AND characteristic plane!
      for (double u : {0.25, 0.5, 0.75}) {
        double x[3];
        PHX_CHECK(evaluate_blend_surface(res.ribbon, u, v, 0, x));
        const double diff[3] = {x[0] - sp_jet[0], x[1] - sp_jet[1], x[2] - sp_jet[2]};
        max_sphere_err = std::max(max_sphere_err, std::fabs(norm3(diff) - r));
        max_char_plane_err =
            std::max(max_char_plane_err, std::fabs(dot3(diff, sp_jet + 3) + r * dr));
      }
    }
    PHX_CHECK(max_env_err < 1e-4);
    PHX_CHECK(max_sphere_err < 1e-5);
    PHX_CHECK(max_char_plane_err < 1e-5);
  }

  // 3. Variable-radius Linear and B-Spline laws also certify cleanly!
  {
    BlendOptions opts;
    opts.profile = BlendProfileKind::kCircularG1;
    opts.radius_law.kind = RadiusLawKind::kBSpline;
    opts.radius_law.degree = 3;
    opts.radius_law.knots = {0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0};
    opts.radius_law.control_values = {0.10, 0.16, 0.22, 0.18, 0.12};
    opts.sign1 = -1;
    opts.sign2 = 1;
    opts.position_tolerance = 1e-6;
    opts.angular_tolerance = 1e-4;
    const BlendRibbonResult res = trace_rolling_ball_ribbon(geom, nurbs1, plane_z0, guide, opts);
    PHX_CHECK(res.status == BlendStatus::kCertified);
    PHX_CHECK(res.regularity_certified);
    PHX_CHECK(res.non_self_intersection_certified);
  }
}

void test_nurbs_to_nurbs_freeform() {
  ModelBuilder mb;
  // Two doubly-curved bicubic NURBS sheets intersecting along the curved 3D cubic edge
  // E(t) = (t, 0.15*t*(1-t), 0.12*t*(1-t)).
  auto edge_fn = [](double t) -> std::array<double, 3> {
    return {t, 0.15 * t * (1.0 - t), 0.12 * t * (1.0 - t)};
  };
  const int32_t nurbs1 = mb.add_bicubic_bspline_surface(
      -0.25, 1.25, -0.15, 0.85, [&](double u, double v) -> std::array<double, 3> {
        const auto e = edge_fn(u);
        return {e[0], e[1] + v, e[2] + 0.10 * v * v - 0.06 * u * (1.0 - u) * v};
      });
  const int32_t nurbs2 = mb.add_bicubic_bspline_surface(
      -0.25, 1.25, -0.15, 0.85, [&](double u, double v) -> std::array<double, 3> {
        const auto e = edge_fn(u);
        return {e[0], e[1] + 0.10 * v * v + 0.05 * u * (1.0 - u) * v, e[2] + v};
      });
  const int32_t edge = mb.add_cubic_bspline_curve3(0.0, 1.0, edge_fn);

  CadGeometry geom;
  PHX_CHECK(geom.bind(mb.view()) == PHX_MC_OK);

  BlendGuide guide;
  guide.edge_node = edge;
  guide.edge_t0 = 0.0;
  guide.edge_t1 = 1.0;
  guide.domain1_lo[0] = -0.25, guide.domain1_hi[0] = 1.25;
  guide.domain1_lo[1] = -0.15, guide.domain1_hi[1] = 0.85;
  guide.domain2_lo[0] = -0.25, guide.domain2_hi[0] = 1.25;
  guide.domain2_lo[1] = -0.15, guide.domain2_hi[1] = 0.85;

  // Constant-radius G1 and G2 freeform NURBS-to-NURBS fillets!
  for (BlendProfileKind prof : {BlendProfileKind::kCircularG1, BlendProfileKind::kQuinticG2}) {
    BlendOptions opts;
    opts.profile = prof;
    opts.radius_law.kind = RadiusLawKind::kConstant;
    opts.radius_law.r0 = 0.15;
    opts.sign1 = 1;
    opts.sign2 = -1;
    opts.position_tolerance = 1e-6;
    opts.angular_tolerance = 1e-4;
    opts.min_samples = 17;
    opts.max_samples = 97;

    const BlendRibbonResult res = trace_rolling_ball_ribbon(geom, nurbs1, nurbs2, guide, opts);
    PHX_CHECK(res.status == BlendStatus::kCertified);
    PHX_CHECK(res.regularity_certified);
    PHX_CHECK(res.non_self_intersection_certified);
    PHX_CHECK(res.certified_position_bound < 1e-6);
    PHX_CHECK(res.certified_g1_angle_bound < 1e-4);
    for (const auto& smp : res.samples) PHX_CHECK(smp.krawczyk_certified);
    if (prof == BlendProfileKind::kQuinticG2) {
      PHX_CHECK(res.certified_g2_curvature_bound < 1e-3);
    }
  }
}

void test_chamfers_on_cylinder_plane_edge() {
  ModelBuilder mb;
  const int32_t cyl =
      mb.add_cylinder(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0);
  const int32_t plane_xy = mb.add_plane(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0);
  const int32_t edge_arc =
      mb.add_circle3(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0);

  CadGeometry geom;
  PHX_CHECK(geom.bind(mb.view()) == PHX_MC_OK);

  BlendGuide guide;
  guide.edge_node = edge_arc;
  guide.edge_t0 = 0.0;
  guide.edge_t1 = kHalfPi;
  guide.domain1_lo[0] = -1.0, guide.domain1_hi[0] = 3.0;
  guide.domain1_lo[1] = -2.0, guide.domain1_hi[1] = 2.0;
  guide.domain2_lo[0] = -3.0, guide.domain2_hi[0] = 3.0;
  guide.domain2_lo[1] = -3.0, guide.domain2_hi[1] = 3.0;

  // 1. Two-distance chamfer (d1 = 0.15 along cylinder, d2 = 0.25 along plane).
  {
    BlendOptions opts;
    opts.profile = BlendProfileKind::kChamferTwoDistance;
    opts.chamfer_d1 = 0.15;
    opts.chamfer_d2 = 0.25;
    opts.sign1 = 1;
    opts.sign2 = 1;
    opts.position_tolerance = 1e-6;
    opts.min_samples = 17;
    opts.max_samples = 65;

    const BlendRibbonResult res = trace_rolling_ball_ribbon(geom, cyl, plane_xy, guide, opts);
    PHX_CHECK(res.status == BlendStatus::kCertified);
    PHX_CHECK(res.regularity_certified);
    PHX_CHECK(res.non_self_intersection_certified);
    PHX_CHECK(res.certified_position_bound < 1e-6);
    PHX_CHECK(res.ribbon.u_degree == 1);
    PHX_CHECK(res.ribbon.num_u == 2);
    for (const auto& smp : res.samples) {
      PHX_CHECK(smp.krawczyk_certified);
      PHX_CHECK_NEAR(dist3(smp.p1, smp.spine), 0.15, 1e-12);
      PHX_CHECK_NEAR(dist3(smp.p2, smp.spine), 0.25, 1e-12);
      PHX_CHECK_NEAR(smp.p1[2], 0.15, 1e-12);
      PHX_CHECK_NEAR(std::hypot(smp.p2[0], smp.p2[1]), 1.25, 1e-12);
    }
  }

  // 2. Distance-angle chamfer (d1 = 0.20, angle = pi/6 => d2 = 0.20 * tan(pi/6)).
  {
    BlendOptions opts;
    opts.profile = BlendProfileKind::kChamferDistanceAngle;
    opts.chamfer_d1 = 0.20;
    opts.chamfer_angle = kPi / 6.0;
    opts.sign1 = 1;
    opts.sign2 = 1;
    opts.position_tolerance = 1e-6;
    opts.min_samples = 17;
    opts.max_samples = 65;

    const BlendRibbonResult res = trace_rolling_ball_ribbon(geom, cyl, plane_xy, guide, opts);
    PHX_CHECK(res.status == BlendStatus::kCertified);
    PHX_CHECK(res.regularity_certified);
    PHX_CHECK(res.non_self_intersection_certified);
    PHX_CHECK(res.certified_position_bound < 1e-6);
    const double d2_expected = 0.20 * std::tan(kPi / 6.0);
    for (const auto& smp : res.samples) {
      PHX_CHECK(smp.krawczyk_certified);
      PHX_CHECK_NEAR(dist3(smp.p1, smp.spine), 0.20, 1e-12);
      PHX_CHECK_NEAR(dist3(smp.p2, smp.spine), d2_expected, 1e-12);
    }
  }
}

void test_curvature_limit_refusal() {
  ModelBuilder mb;
  // Cylinder of radius R_cyl = 0.5 meeting plane z = 0 on the CONCAVE interior (sign1 = -1).
  const double r_cyl = 0.5;
  const int32_t cyl =
      mb.add_cylinder(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, r_cyl);
  const int32_t plane_xy = mb.add_plane(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0);
  const int32_t edge_arc =
      mb.add_circle3(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, r_cyl);

  CadGeometry geom;
  PHX_CHECK(geom.bind(mb.view()) == PHX_MC_OK);

  BlendGuide guide;
  guide.edge_node = edge_arc;
  guide.edge_t0 = 0.0;
  guide.edge_t1 = kHalfPi;
  guide.domain1_lo[0] = -1.0, guide.domain1_hi[0] = 3.0;
  guide.domain1_lo[1] = -2.0, guide.domain1_hi[1] = 2.0;
  guide.domain2_lo[0] = -2.0, guide.domain2_hi[0] = 2.0;
  guide.domain2_lo[1] = -2.0, guide.domain2_hi[1] = 2.0;

  // Case 1: R = 0.60 > R_cyl = 0.50 MUST fail closed with kCurvatureViolation!
  {
    BlendOptions opts;
    opts.profile = BlendProfileKind::kCircularG1;
    opts.radius_law.kind = RadiusLawKind::kConstant;
    opts.radius_law.r0 = 0.60;
    opts.sign1 = -1;
    opts.sign2 = 1;
    const BlendRibbonResult res = trace_rolling_ball_ribbon(geom, cyl, plane_xy, guide, opts);
    PHX_CHECK(res.status == BlendStatus::kCurvatureViolation);
    PHX_CHECK(res.max_radius_curvature_product >= opts.curvature_safety_factor);
    PHX_CHECK(!res.reason.empty());
  }

  // Case 2: R = 0.496 < R_cyl = 0.50, but R / R_cyl = 0.992 >= safety_factor (0.99)!
  {
    BlendOptions opts;
    opts.profile = BlendProfileKind::kCircularG1;
    opts.radius_law.kind = RadiusLawKind::kConstant;
    opts.radius_law.r0 = 0.496;
    opts.sign1 = -1;
    opts.sign2 = 1;
    opts.curvature_safety_factor = 0.99;
    const BlendRibbonResult res = trace_rolling_ball_ribbon(geom, cyl, plane_xy, guide, opts);
    PHX_CHECK(res.status == BlendStatus::kCurvatureViolation);
    PHX_CHECK(res.max_radius_curvature_product >= opts.curvature_safety_factor);
  }

  // Case 3: Variable-radius linear fillet crossing the curvature limit partway along s!
  // R(s) = 0.15 + 0.50 * s => crosses 0.99 * 0.50 = 0.495 at s = 0.69.
  {
    BlendOptions opts;
    opts.profile = BlendProfileKind::kCircularG1;
    opts.radius_law.kind = RadiusLawKind::kLinear;
    opts.radius_law.r0 = 0.15;
    opts.radius_law.r1 = 0.65;
    opts.sign1 = -1;
    opts.sign2 = 1;
    opts.min_samples = 17;
    const BlendRibbonResult res = trace_rolling_ball_ribbon(geom, cyl, plane_xy, guide, opts);
    PHX_CHECK(res.status == BlendStatus::kCurvatureViolation);
    PHX_CHECK(res.failure_s > 0.5 && res.failure_s < 0.85);
    PHX_CHECK(res.max_radius_curvature_product >= opts.curvature_safety_factor);
  }

  // Case 4: Valid interior fillet R = 0.20 < R_cyl = 0.50 certifies cleanly!
  {
    BlendOptions opts;
    opts.profile = BlendProfileKind::kCircularG1;
    opts.radius_law.kind = RadiusLawKind::kConstant;
    opts.radius_law.r0 = 0.20;
    opts.sign1 = -1;
    opts.sign2 = 1;
    const BlendRibbonResult res = trace_rolling_ball_ribbon(geom, cyl, plane_xy, guide, opts);
    PHX_CHECK(res.status == BlendStatus::kCertified);
    PHX_CHECK_NEAR(res.max_radius_curvature_product, 0.40, 1e-2);
    PHX_CHECK(res.regularity_certified);
    PHX_CHECK(res.non_self_intersection_certified);
  }
}

void test_parallel_worker_invariance() {
  ModelBuilder mb;
  const int32_t nurbs1 = mb.add_bicubic_bspline_surface(
      -0.25, 1.25, -0.15, 0.90, [](double u, double v) -> std::array<double, 3> {
        const double y = 0.12 * u * (1.0 - u) + 0.14 * v * v - 0.04 * u * (1.0 - u) * v;
        return {u, y, v};
      });
  const int32_t plane_z0 = mb.add_plane(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0);
  const int32_t edge = mb.add_cubic_bspline_curve3(0.0, 1.0, [](double t) -> std::array<double, 3> {
    return {t, 0.12 * t * (1.0 - t), 0.0};
  });

  CadGeometry geom;
  PHX_CHECK(geom.bind(mb.view()) == PHX_MC_OK);

  BlendGuide guide;
  guide.edge_node = edge;
  guide.edge_t0 = 0.0;
  guide.edge_t1 = 1.0;
  guide.domain1_lo[0] = -0.25, guide.domain1_hi[0] = 1.25;
  guide.domain1_lo[1] = -0.15, guide.domain1_hi[1] = 0.90;
  guide.domain2_lo[0] = -1.0, guide.domain2_hi[0] = 2.0;
  guide.domain2_lo[1] = -1.0, guide.domain2_hi[1] = 2.0;

  BlendOptions opts;
  opts.profile = BlendProfileKind::kCircularG1;
  opts.radius_law.kind = RadiusLawKind::kCubicHermite;
  opts.radius_law.r0 = 0.10;
  opts.radius_law.r1 = 0.12;
  opts.radius_law.dr0 = 0.58;
  opts.radius_law.dr1 = -0.54;
  opts.sign1 = -1;
  opts.sign2 = 1;
  opts.position_tolerance = 1e-6;
  opts.angular_tolerance = 1e-5;
  opts.min_samples = 17;
  opts.max_samples = 129;

  const uint32_t workers[4] = {1u, 2u, 4u, 8u};
  BlendRibbonResult ref{};
  for (uint32_t w : workers) {
    opts.parallelism = w;
    const BlendRibbonResult cur = trace_rolling_ball_ribbon(geom, nurbs1, plane_z0, guide, opts);
    PHX_CHECK(cur.status == BlendStatus::kCertified);
    if (w == 1u) {
      ref = cur;
    } else {
      PHX_CHECK(result_bits_equal(ref, cur));
    }
  }
}

void test_audit_regressions() {
  ModelBuilder mb;
  const int32_t bsp_unit = mb.add_bicubic_bspline_surface(
      0.0, 1.0, 0.0, 1.0, [](double u, double v) -> std::array<double, 3> { return {u, 0.0, v}; });
  const int32_t plane_z0 = mb.add_plane(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0);
  const int32_t edge_x = mb.add_line3(0.0, 0.0, 0.0, 1.0, 0.0, 0.0);
  // Clamped B-spline plane starting at v = 0.200000001 (true rolling-ball contact for R=0.20 is v=0.20,
  // strictly outside the spline knot domain -> Krawczyk MUST NOT falsely certify via kContracted!).
  const int32_t bsp_wall = mb.add_bicubic_bspline_surface(
      -0.2, 1.2, 0.200000001, 1.2,
      [](double u, double v) -> std::array<double, 3> { return {u, 0.0, v}; });
  // C0 creased B-spline surface (degree 3 with interior knot multiplicity 3 at u = 0.5) where the
  // vertical wall folds sharply at u = 0.5 along the blend rail path.
  int32_t bsp_creased = -1;
  {
    std::vector<double> data = {0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0,
                                0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0};
    const double u_x[7] = {0.0, 1.0 / 6.0, 1.0 / 3.0, 0.5, 2.0 / 3.0, 5.0 / 6.0, 1.0};
    const double u_y[7] = {0.0, 0.0, 0.0, 0.0, 0.08, 0.16, 0.24};
    for (int i = 0; i < 7; ++i) {
      for (int j = 0; j < 4; ++j) {
        data.push_back(u_x[i]);
        data.push_back(u_y[i]);
        data.push_back(static_cast<double>(j) / 3.0);
      }
    }
    data.insert(data.end(), 28, 1.0);
    bsp_creased = mb.add_raw(PHX_MC_CAD_NODE_BSPLINE_SURFACE, {3, 3, 7, 4}, data);
  }

  CadGeometry geom;
  PHX_CHECK(geom.bind(mb.view()) == PHX_MC_OK);

  // H15: Disjoint guide vs B-spline knot domain returns kInvalidInput cleanly (no std::clamp UB).
  {
    BlendGuide guide;
    guide.edge_node = edge_x;
    guide.edge_t0 = 0.0;
    guide.edge_t1 = 1.0;
    guide.domain1_lo[0] = 2.0, guide.domain1_hi[0] = 3.0;
    guide.domain1_lo[1] = 2.0, guide.domain1_hi[1] = 3.0;
    guide.domain2_lo[0] = -1.0, guide.domain2_hi[0] = 2.0;
    guide.domain2_lo[1] = -1.0, guide.domain2_hi[1] = 2.0;
    BlendOptions opts;
    opts.radius_law.kind = RadiusLawKind::kConstant;
    opts.radius_law.r0 = 0.2;
    const BlendRibbonResult res = trace_rolling_ball_ribbon(geom, bsp_unit, plane_z0, guide, opts);
    PHX_CHECK(res.status == BlendStatus::kInvalidInput);
  }

  // H17: Cubic Hermite RadiusLaw positive at endpoints {0, 1} but dipping <= 0 in interior rejected.
  {
    BlendGuide guide;
    guide.edge_node = edge_x;
    guide.edge_t0 = 0.1;
    guide.edge_t1 = 0.9;
    guide.domain1_lo[0] = 0.0, guide.domain1_hi[0] = 1.0;
    guide.domain1_lo[1] = 0.0, guide.domain1_hi[1] = 1.0;
    guide.domain2_lo[0] = -1.0, guide.domain2_hi[0] = 2.0;
    guide.domain2_lo[1] = -1.0, guide.domain2_hi[1] = 2.0;
    BlendOptions opts;
    opts.profile = BlendProfileKind::kCircularG1;
    opts.radius_law.kind = RadiusLawKind::kCubicHermite;
    opts.radius_law.r0 = 0.1;
    opts.radius_law.r1 = 0.1;
    opts.radius_law.dr0 = -1.5;
    opts.radius_law.dr1 = 1.5;
    opts.sign1 = -1;
    opts.sign2 = 1;
    const BlendRibbonResult res = trace_rolling_ball_ribbon(geom, bsp_unit, plane_z0, guide, opts);
    PHX_CHECK(res.status == BlendStatus::kInvalidInput);
  }

  // C4: Clamped boundary root slightly outside spline knot domain must NOT certify via kContracted.
  {
    BlendGuide guide;
    guide.edge_node = edge_x;
    guide.edge_t0 = 0.1;
    guide.edge_t1 = 0.9;
    guide.domain1_lo[0] = -0.2, guide.domain1_hi[0] = 1.2;
    guide.domain1_lo[1] = 0.200000001, guide.domain1_hi[1] = 1.2;
    guide.domain2_lo[0] = -1.0, guide.domain2_hi[0] = 2.0;
    guide.domain2_lo[1] = -1.0, guide.domain2_hi[1] = 2.0;
    BlendOptions opts;
    opts.profile = BlendProfileKind::kCircularG1;
    opts.radius_law.kind = RadiusLawKind::kConstant;
    opts.radius_law.r0 = 0.2;
    opts.sign1 = -1;
    opts.sign2 = 1;
    BlendRibbonSample sample{};
    const BlendStatus st = solve_rolling_ball_station(geom, bsp_wall, plane_z0, guide, opts, 0.5,
                                                      nullptr, nullptr, nullptr, nullptr, 0,
                                                      sample);
    PHX_CHECK(st != BlendStatus::kCertified || !sample.krawczyk_certified);
  }

  // C6: C0 creased B-spline surface must NOT falsely certify smooth G1 blend across crease.
  {
    BlendGuide guide;
    guide.edge_node = edge_x;
    guide.edge_t0 = 0.1;
    guide.edge_t1 = 0.9;
    guide.domain1_lo[0] = 0.0, guide.domain1_hi[0] = 1.0;
    guide.domain1_lo[1] = 0.0, guide.domain1_hi[1] = 1.0;
    guide.domain2_lo[0] = -1.0, guide.domain2_hi[0] = 2.0;
    guide.domain2_lo[1] = -1.0, guide.domain2_hi[1] = 2.0;
    BlendOptions opts;
    opts.profile = BlendProfileKind::kCircularG1;
    opts.radius_law.kind = RadiusLawKind::kConstant;
    opts.radius_law.r0 = 0.2;
    opts.sign1 = -1;
    opts.sign2 = 1;
    opts.position_tolerance = 1e-6;
    opts.angular_tolerance = 1e-4;
    opts.min_samples = 9;
    opts.max_samples = 17;
    const BlendRibbonResult res =
        trace_rolling_ball_ribbon(geom, bsp_creased, plane_z0, guide, opts);
    PHX_CHECK(res.status != BlendStatus::kCertified);
  }

  // M1: C-ABI phx_mc_cad_trace_blend_ribbon zeroes summary on error & rejects NaN/negative fields.
  {
    const phx_mc_cad_model mv = mb.view();
    phx_mc_cad_blend_request req{};
    req.model = &mv;
    req.surf1 = bsp_unit;
    req.surf2 = plane_z0;
    req.edge_node = edge_x;
    req.edge_t0 = 0.1, req.edge_t1 = 0.9;
    req.domain1_lo[0] = 0.0, req.domain1_hi[0] = 1.0, req.domain1_lo[1] = 0.0, req.domain1_hi[1] = 1.0;
    req.domain2_lo[0] = -1.0, req.domain2_hi[0] = 2.0, req.domain2_lo[1] = -1.0, req.domain2_hi[1] = 2.0;
    req.r0 = 0.2;
    req.position_tolerance = std::numeric_limits<double>::quiet_NaN();
    phx_mc_cad_blend_result* handle = nullptr;
    phx_mc_cad_blend_summary summary{};
    std::memset(&summary, 0x5A, sizeof(summary));
    PHX_CHECK(phx_mc_cad_trace_blend_ribbon(&req, &handle, &summary) == PHX_MC_INVALID_ARGUMENT);
    PHX_CHECK(handle == nullptr);
    PHX_CHECK(summary.status == 0 && summary.num_u == 0 && summary.sample_count == 0);

    req.position_tolerance = 1e-6;
    req.radius_knot_count = -1;
    std::memset(&summary, 0x5A, sizeof(summary));
    PHX_CHECK(phx_mc_cad_trace_blend_ribbon(&req, &handle, &summary) == PHX_MC_INVALID_ARGUMENT);
    PHX_CHECK(summary.status == 0 && summary.num_u == 0);

    req.radius_knot_count = 0;
    req.coeff_count = 1;
    req.coeff_lo = nullptr;
    req.coeff_hi = nullptr;
    std::memset(&summary, 0x5A, sizeof(summary));
    PHX_CHECK(phx_mc_cad_trace_blend_ribbon(&req, &handle, &summary) == PHX_MC_INVALID_ARGUMENT);
    PHX_CHECK(summary.status == 0);
  }

  // Boundary-pinned AFFINE-wrapped cubic B-spline surface (contacts at exact knot walls v=0, v=1):
  // strict Krawczyk kUnique certifies both G1/G2 fillets and two-distance chamfers cleanly,
  // and exact B-spline convex-hull rail bounds avoid spurious 1-ULP domain-wall excursions.
  {
    ModelBuilder mb_b;
    const double kn4[8] = {0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0};
    const double kn5[9] = {0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0};
    const double u4[4] = {0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0};
    const double v5[5] = {0.0, 1.0 / 6.0, 0.5, 5.0 / 6.0, 1.0};
    const double zp[5] = {4.0, 4.0, 4.25, 4.0, 4.0};
    std::vector<double> r_top(kn4, kn4 + 8);
    r_top.insert(r_top.end(), kn5, kn5 + 9);
    for (int i = 0; i < 4; ++i) {
      for (int j = 0; j < 5; ++j) {
        r_top.push_back(2.0 * u4[i]);
        r_top.push_back(3.0 * v5[j]);
        r_top.push_back(zp[j]);
      }
    }
    r_top.insert(r_top.end(), 20, 1.0);
    const int32_t raw_top = mb_b.add_raw(PHX_MC_CAD_NODE_BSPLINE_SURFACE, {3, 3, 4, 5}, r_top);
    const std::vector<double> id_aff = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                                        0.0, 0.0, 1.0, 0.0, 0.0, 0.0};
    const int32_t aff_top = mb_b.add_raw(PHX_MC_CAD_NODE_AFFINE, {raw_top, 3}, id_aff);
    const int32_t raw_right = mb_b.add_plane(2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    const int32_t aff_right = mb_b.add_raw(PHX_MC_CAD_NODE_AFFINE, {raw_right, 3}, id_aff);
    std::vector<double> r_edge(kn5, kn5 + 9);
    for (int j = 0; j < 5; ++j) {
      r_edge.push_back(2.0);
      r_edge.push_back(3.0 * v5[j]);
      r_edge.push_back(zp[j]);
    }
    r_edge.insert(r_edge.end(), 5, 1.0);
    const int32_t raw_edge = mb_b.add_raw(PHX_MC_CAD_NODE_BSPLINE_CURVE, {3, 5, 3}, r_edge);
    const int32_t aff_edge = mb_b.add_raw(PHX_MC_CAD_NODE_AFFINE, {raw_edge, 3}, id_aff);

    CadGeometry g_b;
    PHX_CHECK(g_b.bind(mb_b.view()) == PHX_MC_OK);
    BlendGuide guide;
    guide.edge_node = aff_edge;
    guide.edge_t0 = 0.0, guide.edge_t1 = 1.0;
    guide.domain1_lo[0] = 0.0, guide.domain1_lo[1] = 0.0;
    guide.domain1_hi[0] = 1.0, guide.domain1_hi[1] = 1.0;
    guide.domain2_lo[0] = -0.1, guide.domain2_lo[1] = -0.1;
    guide.domain2_hi[0] = 3.1, guide.domain2_hi[1] = 4.6;

    for (BlendProfileKind prof :
         {BlendProfileKind::kCircularG1, BlendProfileKind::kQuinticG2,
          BlendProfileKind::kChamferTwoDistance}) {
      BlendOptions opts;
      opts.profile = prof;
      opts.radius_law.kind = RadiusLawKind::kConstant;
      opts.radius_law.r0 = 0.2;
      opts.chamfer_d1 = 0.16;
      opts.chamfer_d2 = 0.24;
      opts.sign1 = -1;
      opts.sign2 = -1;
      opts.position_tolerance = 1e-6;
      opts.angular_tolerance = 1e-4;
      const BlendRibbonResult res =
          trace_rolling_ball_ribbon(g_b, aff_top, aff_right, guide, opts);
      PHX_CHECK(res.status == BlendStatus::kCertified);
      PHX_CHECK(res.regularity_certified);
      PHX_CHECK(res.non_self_intersection_certified);
    }
  }

  // Oblique diagonal pyramid edge (Plane x Plane along (1, 1, 2.5), R=0.08):
  // global univalence + centered-form separating plane certifies non-self-intersection cleanly.
  {
    ModelBuilder mb_pyr;
    auto add_plane_from_3pts = [&](const double a[3], const double b[3],
                                   const double c[3]) -> int32_t {
      double e1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
      const double l1 = std::sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
      for (int k = 0; k < 3; ++k) e1[k] /= l1;
      const double ac[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
      double n[3] = {e1[1] * ac[2] - e1[2] * ac[1], e1[2] * ac[0] - e1[0] * ac[2],
                     e1[0] * ac[1] - e1[1] * ac[0]};
      const double ln = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
      for (int k = 0; k < 3; ++k) n[k] /= ln;
      const double e2[3] = {n[1] * e1[2] - n[2] * e1[1], n[2] * e1[0] - n[0] * e1[2],
                            n[0] * e1[1] - n[1] * e1[0]};
      return mb_pyr.add_plane(a[0], a[1], a[2], e1[0], e1[1], e1[2], e2[0], e2[1], e2[2]);
    };
    const double v0[3] = {-1.0, -1.0, 0.0};
    const double v1[3] = {1.0, -1.0, 0.0};
    const double v3[3] = {-1.0, 1.0, 0.0};
    const double apex[3] = {0.0, 0.0, 2.5};
    const int32_t pl0 = add_plane_from_3pts(v0, v1, apex);
    const int32_t pl3 = add_plane_from_3pts(v3, v0, apex);
    const int32_t e_diag = mb_pyr.add_line3(-1.0, -1.0, 0.0, 1.0, 1.0, 2.5);

    CadGeometry g_pyr;
    PHX_CHECK(g_pyr.bind(mb_pyr.view()) == PHX_MC_OK);
    BlendGuide guide;
    guide.edge_node = e_diag;
    guide.edge_t0 = 0.0, guide.edge_t1 = 1.0;
    guide.domain1_lo[0] = -4.0, guide.domain1_lo[1] = -4.0;
    guide.domain1_hi[0] = 4.0, guide.domain1_hi[1] = 4.0;
    guide.domain2_lo[0] = -4.0, guide.domain2_lo[1] = -4.0;
    guide.domain2_hi[0] = 4.0, guide.domain2_hi[1] = 4.0;
    BlendOptions opts;
    opts.profile = BlendProfileKind::kCircularG1;
    opts.radius_law.kind = RadiusLawKind::kConstant;
    opts.radius_law.r0 = 0.08;
    opts.sign1 = -1;
    opts.sign2 = -1;
    opts.min_samples = 17;
    const BlendRibbonResult res = trace_rolling_ball_ribbon(g_pyr, pl0, pl3, guide, opts);
    PHX_CHECK(res.status == BlendStatus::kCertified);
    PHX_CHECK(res.regularity_certified);
    PHX_CHECK(res.non_self_intersection_certified);
  }
}

}  // namespace

int main() {
  test_radius_law_evaluations();
  test_plane_to_plane_constant_g1();
  test_plane_to_cylinder_g1_and_g2();
  test_nurbs_to_plane_g1_g2_and_variable_radius();
  test_nurbs_to_nurbs_freeform();
  test_chamfers_on_cylinder_plane_edge();
  test_curvature_limit_refusal();
  test_parallel_worker_invariance();
  test_audit_regressions();
  return phx::mc::test::finish("test_cad_blend");
}
