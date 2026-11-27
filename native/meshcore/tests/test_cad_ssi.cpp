// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <vector>

#include "brep_boolean.hpp"
#include "brep_session.hpp"
#include "cad_geometry.hpp"
#include "cad_krawczyk.hpp"
#include "cad_ssi.hpp"
#include "cad_subdivide.hpp"
#include "check.hpp"
#include "elementary.hpp"
#include "floating_point_mode.hpp"

namespace {

using namespace phx::mc::cad;

constexpr double kPi = 2.0 * phx::mc::elementary::constants::kHalfPi.high;
constexpr double kTwoPi = 4.0 * phx::mc::elementary::constants::kHalfPi.high;

struct ModelBuilder {
  std::vector<int32_t> node_kinds;
  std::vector<int64_t> int_offsets{0};
  std::vector<int64_t> ints;
  std::vector<int64_t> real_offsets{0};
  std::vector<double> reals;
  std::vector<int64_t> loop_use_offsets{0};
  std::vector<int64_t> region_surface_offsets{0};

  int32_t add_node(int32_t kind, const std::vector<int64_t>& node_ints,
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
    return add_node(PHX_MC_CAD_NODE_TEMPLATE, {tid}, std::vector<double>(coeffs));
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

  int32_t add_cone(double ox, double oy, double oz, double e1x, double e1y, double e1z, double e2x,
                   double e2y, double e2z, double ax, double ay, double az, double r0,
                   double semi_angle) {
    return add_template("cone",
                        {ox, oy, oz, e1x, e1y, e1z, e2x, e2y, e2z, ax, ay, az, r0, semi_angle});
  }

  int32_t add_sphere(double cx, double cy, double cz, double e1x, double e1y, double e1z,
                     double e2x, double e2y, double e2z, double ax, double ay, double az,
                     double radius) {
    return add_template("sphere", {cx, cy, cz, e1x, e1y, e1z, e2x, e2y, e2z, ax, ay, az, radius});
  }

  int32_t add_torus(double cx, double cy, double cz, double e1x, double e1y, double e1z, double e2x,
                    double e2y, double e2z, double ax, double ay, double az, double major_r,
                    double minor_r) {
    return add_template(
        "torus", {cx, cy, cz, e1x, e1y, e1z, e2x, e2y, e2z, ax, ay, az, major_r, minor_r});
  }

  int32_t add_offset_surface(int32_t base_surf, double offset) {
    return add_node(PHX_MC_CAD_NODE_OFFSET_SURFACE, {base_surf}, {offset});
  }

  // Exact biquadratic B-spline paraboloid S(u, v) = (u, v, z0 + s * (u^2 + v^2)) on [-1, 1]^2.
  int32_t add_paraboloid_bspline(double z0, double s) {
    // On t in [-1, 1], Bezier control points of t are (-1, 0, 1) and of t^2 are (1, -1, 1).
    const double u_ctrl[3] = {-1.0, 0.0, 1.0};
    const double sq_ctrl[3] = {1.0, -1.0, 1.0};
    std::vector<double> r;
    // u_knots (nu=3, p=2 => 6 knots) and v_knots (nv=3, q=2 => 6 knots) on [-1, 1].
    const double knots[6] = {-1.0, -1.0, -1.0, 1.0, 1.0, 1.0};
    r.insert(r.end(), knots, knots + 6);
    r.insert(r.end(), knots, knots + 6);
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        r.push_back(u_ctrl[i]);
        r.push_back(u_ctrl[j]);
        r.push_back(z0 + s * (sq_ctrl[i] + sq_ctrl[j]));
      }
    }
    for (int k = 0; k < 9; ++k) r.push_back(1.0);
    return add_node(PHX_MC_CAD_NODE_BSPLINE_SURFACE, {2, 2, 3, 3}, r);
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

double dist3(const double a[3], const double b[3]) {
  const double dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

void verify_all_branches_on_surfaces(const CadGeometry& geom, int32_t s1, int32_t s2,
                                     const SsiResult& res, double tol = 1e-8) {
  EvaluationWorkspace ws;
  for (const SsiBranchResult& br : res.branches) {
    PHX_CHECK(br.branch.complete);
    PHX_CHECK(!br.branch.charts.empty());
    for (std::size_t i = 0; i < br.branch.charts.size(); ++i) {
      const SsiChart& ch = br.branch.charts[i];
      PHX_CHECK(ch.contraction < 1.0);
      double p1a[3], p2a[3], p1b[3], p2b[3];
      PHX_CHECK(geom.jets(s1, ch.start, 0, p1a, ws));
      PHX_CHECK(geom.jets(s2, ch.start + 2, 0, p2a, ws));
      PHX_CHECK(geom.jets(s1, ch.end, 0, p1b, ws));
      PHX_CHECK(geom.jets(s2, ch.end + 2, 0, p2b, ws));
      PHX_CHECK(dist3(p1a, p2a) <= tol);
      PHX_CHECK(dist3(p1b, p2b) <= tol);
      if (i > 0) {
        double p_prev[3];
        PHX_CHECK(geom.jets(s1, br.branch.charts[i - 1].end, 0, p_prev, ws));
        PHX_CHECK(dist3(p_prev, p1a) <= 1e-7);
      }
    }
    if (br.branch.closed) {
      double p_first[3], p_last[3];
      PHX_CHECK(geom.jets(s1, br.branch.charts.front().start, 0, p_first, ws));
      PHX_CHECK(geom.jets(s1, br.branch.charts.back().end, 0, p_last, ws));
      PHX_CHECK(dist3(p_first, p_last) <= 1e-7);
    }
  }
}

void eval_cubic_bspline(const std::vector<double>& knots, const std::vector<double>& ctrl,
                        int dim, double t, double* out) {
  const auto n_ctrl = static_cast<int>(ctrl.size()) / dim;
  const int span = std::clamp(
      static_cast<int>(std::upper_bound(knots.begin(), knots.end(), t) - knots.begin()) - 1, 3,
      n_ctrl - 1);
  double b[4]{};
  double left[4]{}, right[4]{};
  b[0] = 1.0;
  for (int j = 1; j <= 3; ++j) {
    left[j] = t - knots[static_cast<std::size_t>(span + 1 - j)];
    right[j] = knots[static_cast<std::size_t>(span + j)] - t;
    double saved = 0.0;
    for (int r = 0; r < j; ++r) {
      const double temp = b[r] / (right[r + 1] + left[j - r]);
      b[r] = saved + right[r + 1] * temp;
      saved = left[j - r] * temp;
    }
    b[j] = saved;
  }
  for (int c = 0; c < dim; ++c) out[c] = 0.0;
  for (int j = 0; j < 4; ++j) {
    const auto row = static_cast<std::size_t>(span - 3 + j);
    for (int c = 0; c < dim; ++c) {
      out[c] += b[j] * ctrl[row * static_cast<std::size_t>(dim) + static_cast<std::size_t>(c)];
    }
  }
}

bool double_bit_eq(double a, double b) noexcept {
  return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
}

bool ssi_result_bit_equal(const SsiResult& a, const SsiResult& b) {
  if (a.status != b.status) return false;
  if (a.overlap.coincident != b.overlap.coincident ||
      a.overlap.normal_sign != b.overlap.normal_sign ||
      !double_bit_eq(a.overlap.max_residual_upper, b.overlap.max_residual_upper)) {
    return false;
  }
  if (a.singularities.size() != b.singularities.size() ||
      a.branches.size() != b.branches.size() || a.unresolved.size() != b.unresolved.size()) {
    return false;
  }
  for (std::size_t i = 0; i < a.singularities.size(); ++i) {
    const auto& sa = a.singularities[i];
    const auto& sb = b.singularities[i];
    if (sa.kind != sb.kind || sa.certified != sb.certified) return false;
    for (int k = 0; k < 4; ++k) {
      if (!double_bit_eq(sa.q[k], sb.q[k])) return false;
      if (!double_bit_eq(sa.branch_tangents[0][k], sb.branch_tangents[0][k])) return false;
      if (!double_bit_eq(sa.branch_tangents[1][k], sb.branch_tangents[1][k])) return false;
    }
    for (int c = 0; c < 3; ++c) {
      if (!double_bit_eq(sa.point[c], sb.point[c]) || !double_bit_eq(sa.normal[c], sb.normal[c])) {
        return false;
      }
    }
  }
  for (std::size_t i = 0; i < a.branches.size(); ++i) {
    const auto& ba = a.branches[i];
    const auto& bb = b.branches[i];
    if (ba.branch.closed != bb.branch.closed || ba.branch.complete != bb.branch.complete ||
        ba.start_singularity != bb.start_singularity || ba.end_singularity != bb.end_singularity ||
        ba.has_fitted != bb.has_fitted || ba.branch.charts.size() != bb.branch.charts.size()) {
      return false;
    }
    for (std::size_t c = 0; c < ba.branch.charts.size(); ++c) {
      const auto& ca = ba.branch.charts[c];
      const auto& cb = bb.branch.charts[c];
      if (ca.axis != cb.axis || !double_bit_eq(ca.contraction, cb.contraction)) return false;
      for (int k = 0; k < 4; ++k) {
        if (!double_bit_eq(ca.start[k], cb.start[k]) || !double_bit_eq(ca.end[k], cb.end[k]) ||
            !double_bit_eq(ca.lower[k], cb.lower[k]) || !double_bit_eq(ca.upper[k], cb.upper[k])) {
          return false;
        }
      }
      for (int j = 0; j < 9; ++j) {
        if (!double_bit_eq(ca.preconditioner[j], cb.preconditioner[j])) return false;
      }
    }
    if (ba.has_fitted) {
      const auto& fa = ba.fitted;
      const auto& fb = bb.fitted;
      if (fa.degree != fb.degree || fa.certified != fb.certified ||
          !double_bit_eq(fa.certified_position_bound, fb.certified_position_bound) ||
          !double_bit_eq(fa.certified_angular_bound, fb.certified_angular_bound) ||
          fa.knots.size() != fb.knots.size() || fa.ctrl_3d.size() != fb.ctrl_3d.size() ||
          fa.ctrl_uv1.size() != fb.ctrl_uv1.size() || fa.ctrl_uv2.size() != fb.ctrl_uv2.size()) {
        return false;
      }
      for (std::size_t k = 0; k < fa.knots.size(); ++k) {
        if (!double_bit_eq(fa.knots[k], fb.knots[k])) return false;
      }
      for (std::size_t k = 0; k < fa.ctrl_3d.size(); ++k) {
        if (!double_bit_eq(fa.ctrl_3d[k], fb.ctrl_3d[k])) return false;
      }
      for (std::size_t k = 0; k < fa.ctrl_uv1.size(); ++k) {
        if (!double_bit_eq(fa.ctrl_uv1[k], fb.ctrl_uv1[k])) return false;
      }
      for (std::size_t k = 0; k < fa.ctrl_uv2.size(); ++k) {
        if (!double_bit_eq(fa.ctrl_uv2[k], fb.ctrl_uv2[k])) return false;
      }
    }
  }
  return true;
}

void test_sturm_polynomial_isolation() {
  // 1. Quartic with 4 distinct simple roots: (t+2)(t+0.5)(t-1)(t-3).
  // = (t^2 + 2.5t + 1)(t^2 - 4t + 3) = t^4 - 1.5t^3 - 6t^2 + 3.5t + 3.
  const std::vector<double> p4 = {3.0, 3.5, -6.0, -1.5, 1.0};
  std::vector<double> roots;
  std::vector<bool> mult;
  isolate_polynomial_roots_sturm(p4, 1.0, -1.0, roots, &mult);
  PHX_CHECK(roots.size() == 4);
  if (roots.size() == 4) {
    PHX_CHECK_NEAR(roots[0], -2.0, 1e-12);
    PHX_CHECK_NEAR(roots[1], -0.5, 1e-12);
    PHX_CHECK_NEAR(roots[2], 1.0, 1e-12);
    PHX_CHECK_NEAR(roots[3], 3.0, 1e-12);
    for (bool m : mult) PHX_CHECK(!m);
  }

  // 2. Quartic with exact double root: (t - 1)^2 * (t + 2)^2.
  // = (t^2 + t - 2)^2 = t^4 + 2t^3 - 3t^2 - 4t + 4.
  const std::vector<double> p_dbl = {4.0, -4.0, -3.0, 2.0, 1.0};
  isolate_polynomial_roots_sturm(p_dbl, 1.0, -1.0, roots, &mult);
  PHX_CHECK(roots.size() == 2);
  if (roots.size() == 2) {
    PHX_CHECK_NEAR(roots[0], -2.0, 1e-10);
    PHX_CHECK_NEAR(roots[1], 1.0, 1e-10);
    PHX_CHECK(mult[0] && mult[1]);
  }
}

void test_equal_and_unequal_cylinders() {
  ModelBuilder mb;
  const int32_t cyl_z1 =
      mb.add_cylinder(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0);
  const int32_t cyl_x1 =
      mb.add_cylinder(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0);
  const int32_t cyl_z_small =
      mb.add_cylinder(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.5);

  CadGeometry geom;
  PHX_CHECK(geom.bind(mb.view()) == PHX_MC_OK);
  const int64_t nreals = static_cast<int64_t>(mb.reals.size());
  const double b_lo[2] = {0.0, -2.0}, b_hi[2] = {kTwoPi, 2.0};
  const double per[2] = {kTwoPi, 0.0};

  // 1. Equal-radius orthogonal cylinders (Hyperbolic X-crossing):
  //    2 singular points at (0, +-1, 0) + 4 complete branches forming 2 ellipses, 0 unresolved!
  {
    SsiOptions opts;
    opts.step_size = 0.15;
    opts.parallelism = 2;
    SsiResult res;
    PHX_CHECK(intersect_surfaces(geom, cyl_z1, b_lo, b_hi, per, cyl_x1, b_lo, b_hi, per,
                                 mb.reals.data(), mb.reals.data(), nreals, opts, res) == PHX_MC_OK);
    PHX_CHECK(res.status == SsiStatus::kComplete);
    PHX_CHECK(res.unresolved.empty());
    PHX_CHECK(res.singularities.size() == 2);
    for (const SsiSingularity& s : res.singularities) {
      PHX_CHECK(s.kind == SingularityKind::kHyperbolic);
      PHX_CHECK(s.certified);
      PHX_CHECK_NEAR(s.point[0], 0.0, 1e-9);
      PHX_CHECK_NEAR(std::fabs(s.point[1]), 1.0, 1e-9);
      PHX_CHECK_NEAR(s.point[2], 0.0, 1e-9);
    }
    PHX_CHECK(res.branches.size() == 4);
    verify_all_branches_on_surfaces(geom, cyl_z1, cyl_x1, res);
    for (const SsiBranchResult& br : res.branches) {
      PHX_CHECK(!br.branch.closed);
      PHX_CHECK(br.start_singularity >= 0 && br.end_singularity >= 0);
      PHX_CHECK(br.start_singularity != br.end_singularity);
    }
  }

  // 2. Unequal-radius intersecting cylinders: 2 closed loops, 0 singularities, 0 unresolved!
  {
    SsiOptions opts;
    opts.step_size = 0.15;
    opts.parallelism = 2;
    SsiResult res;
    PHX_CHECK(intersect_surfaces(geom, cyl_z_small, b_lo, b_hi, per, cyl_x1, b_lo, b_hi, per,
                                 mb.reals.data(), mb.reals.data(), nreals, opts, res) == PHX_MC_OK);
    PHX_CHECK(res.status == SsiStatus::kComplete);
    PHX_CHECK(res.unresolved.empty());
    PHX_CHECK(res.singularities.empty());
    PHX_CHECK(res.branches.size() == 2);
    for (const SsiBranchResult& br : res.branches) {
      PHX_CHECK(br.branch.closed);
      PHX_CHECK(br.branch.complete);
    }
    verify_all_branches_on_surfaces(geom, cyl_z_small, cyl_x1, res);
  }

  // 3. Viviani's curve: Sphere(R=2, pole along Y) x Cylinder(r=1, center (1,0,0), axis Z).
  //    Classic figure-8 hyperbolic self-crossing at (2, 0, 0) -> 1 hyperbolic singularity,
  //    2 branches each starting & ending at the singularity, 0 unresolved!
  {
    const int32_t sph_viv =
        mb.add_sphere(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0);
    const int32_t cyl_viv =
        mb.add_cylinder(1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0);
    const int32_t cone_z =
        mb.add_cone(0.0, 0.0, -2.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.4);
    const int32_t cyl_x05 =
        mb.add_cylinder(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.5);
    CadGeometry geom_extra;
    PHX_CHECK(geom_extra.bind(mb.view()) == PHX_MC_OK);
    const int64_t nr2 = static_cast<int64_t>(mb.reals.size());

    const double s_lo[2] = {-kPi, -1.0}, s_hi[2] = {kPi, 1.0};
    const double c_lo[2] = {-kPi, -2.2}, c_hi[2] = {kPi, 2.2};
    SsiOptions opts;
    opts.step_size = 0.15;
    opts.parallelism = 2;
    SsiResult res;
    PHX_CHECK(intersect_surfaces(geom_extra, sph_viv, s_lo, s_hi, per, cyl_viv, c_lo, c_hi, per,
                                 mb.reals.data(), mb.reals.data(), nr2, opts, res) == PHX_MC_OK);
    PHX_CHECK(res.status == SsiStatus::kComplete);
    PHX_CHECK(res.unresolved.empty());
    PHX_CHECK(res.singularities.size() == 1);
    if (res.singularities.size() == 1) {
      PHX_CHECK(res.singularities[0].kind == SingularityKind::kHyperbolic);
      PHX_CHECK(res.singularities[0].certified);
      PHX_CHECK_NEAR(res.singularities[0].point[0], 2.0, 1e-9);
      PHX_CHECK_NEAR(res.singularities[0].point[1], 0.0, 1e-9);
      PHX_CHECK_NEAR(res.singularities[0].point[2], 0.0, 1e-9);
    }
    PHX_CHECK(res.branches.size() == 2);
    verify_all_branches_on_surfaces(geom_extra, sph_viv, cyl_viv, res);
    for (const SsiBranchResult& br : res.branches) {
      PHX_CHECK(br.start_singularity == 0 && br.end_singularity == 0);
    }

    // 4. Cone x Cylinder (transversal) -> 2 closed loops, 0 unresolved!
    const double cn_lo[2] = {-kPi, 0.5}, cn_hi[2] = {kPi, 3.5};
    const double cx_lo[2] = {-kPi, -2.5}, cx_hi[2] = {kPi, 2.5};
    SsiResult res_cc;
    PHX_CHECK(intersect_surfaces(geom_extra, cone_z, cn_lo, cn_hi, per, cyl_x05, cx_lo, cx_hi, per,
                                 mb.reals.data(), mb.reals.data(), nr2, opts, res_cc) == PHX_MC_OK);
    PHX_CHECK(res_cc.status == SsiStatus::kComplete);
    PHX_CHECK(res_cc.unresolved.empty());
    PHX_CHECK(res_cc.branches.size() == 2);
    for (const auto& br : res_cc.branches) PHX_CHECK(br.branch.closed);
    verify_all_branches_on_surfaces(geom_extra, cone_z, cyl_x05, res_cc);
  }
}

void test_tangent_elliptic_and_parabolic() {
  ModelBuilder mb;
  // Elliptic: externally tangent spheres of radius 1 at (0, 0, 0), axis = X so contact is at equator.
  const int32_t sph_low =
      mb.add_sphere(0.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0);
  const int32_t sph_high =
      mb.add_sphere(0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0);
  // Parabolic: cylinder x^2 + (y - 1)^2 = 1 tangent to plane y = 0 along line (0, 0, z).
  const int32_t cyl_tan =
      mb.add_cylinder(0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0);
  const int32_t plane_y0 = mb.add_plane(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);

  CadGeometry geom;
  PHX_CHECK(geom.bind(mb.view()) == PHX_MC_OK);
  const int64_t nreals = static_cast<int64_t>(mb.reals.size());

  // 1. Elliptic tangent spheres -> 1 certified elliptic singularity, 0 branches, 0 unresolved!
  {
    const double s_lo[2] = {-1.0, -1.0}, s_hi[2] = {1.0, 1.0};
    const double no_per[2] = {0.0, 0.0};
    SsiOptions opts;
    opts.step_size = 0.1;
    opts.parallelism = 2;
    SsiResult res;
    PHX_CHECK(intersect_surfaces(geom, sph_low, s_lo, s_hi, no_per, sph_high, s_lo, s_hi, no_per,
                                 mb.reals.data(), mb.reals.data(), nreals, opts, res) == PHX_MC_OK);
    PHX_CHECK(res.status == SsiStatus::kComplete);
    PHX_CHECK(res.unresolved.empty());
    PHX_CHECK(res.branches.empty());
    PHX_CHECK(res.singularities.size() == 1);
    if (res.singularities.size() == 1) {
      PHX_CHECK(res.singularities[0].kind == SingularityKind::kElliptic);
      PHX_CHECK(res.singularities[0].certified);
      PHX_CHECK_NEAR(res.singularities[0].point[0], 0.0, 1e-9);
      PHX_CHECK_NEAR(res.singularities[0].point[1], 0.0, 1e-9);
      PHX_CHECK_NEAR(res.singularities[0].point[2], 0.0, 1e-9);
    }
  }

  // 2. Parabolic tangent cylinder-plane -> 1 parabolic singularity + 1 complete contact line!
  {
    const double c_lo[2] = {-1.0, -1.0}, c_hi[2] = {1.0, 1.0};
    const double p_lo[2] = {-1.0, -1.0}, p_hi[2] = {1.0, 1.0};
    const double no_per[2] = {0.0, 0.0};
    SsiOptions opts;
    opts.step_size = 0.2;
    opts.parallelism = 2;
    SsiResult res;
    PHX_CHECK(intersect_surfaces(geom, cyl_tan, c_lo, c_hi, no_per, plane_y0, p_lo, p_hi, no_per,
                                 mb.reals.data(), mb.reals.data(), nreals, opts, res) == PHX_MC_OK);
    PHX_CHECK(res.status == SsiStatus::kComplete);
    PHX_CHECK(res.unresolved.empty());
    PHX_CHECK(res.singularities.size() == 1);
    if (!res.singularities.empty()) {
      PHX_CHECK(res.singularities[0].kind == SingularityKind::kParabolic);
      PHX_CHECK(res.singularities[0].certified);
    }
    PHX_CHECK(res.branches.size() == 1);
    verify_all_branches_on_surfaces(geom, cyl_tan, plane_y0, res);
    if (res.branches.size() == 1) {
      EvaluationWorkspace ws;
      double p0[3], p1[3];
      PHX_CHECK(geom.jets(cyl_tan, res.branches[0].branch.charts.front().start, 0, p0, ws));
      PHX_CHECK(geom.jets(cyl_tan, res.branches[0].branch.charts.back().end, 0, p1, ws));
      PHX_CHECK_NEAR(p0[0], 0.0, 1e-9);
      PHX_CHECK_NEAR(p0[1], 0.0, 1e-9);
      PHX_CHECK_NEAR(p0[2], -1.0, 1e-8);
      PHX_CHECK_NEAR(p1[0], 0.0, 1e-9);
      PHX_CHECK_NEAR(p1[1], 0.0, 1e-9);
      PHX_CHECK_NEAR(p1[2], 1.0, 1e-8);
    }
  }
}

void test_torus_ssi_matrix() {
  ModelBuilder mb;
  // Torus 1: center (0,0,0), axis Z, R=2.0, r=0.5.
  const int32_t torus1 =
      mb.add_torus(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.5);
  // Horizontal plane z = 0.25 -> 2 exact concentric circles.
  const int32_t plane_horiz = mb.add_plane(0.0, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0);
  // Tilted Cassini/Spiric plane z = 0.1 * x -> 2 closed loops (outer + inner).
  const int32_t plane_cassini = mb.add_plane(0.0, 0.0, 0.0, 1.0, 0.0, 0.1, 0.0, 1.0, 0.0);
  // Exact Villarceau bitangent plane for R=2.0, r=0.5: tan(alpha) = r / sqrt(R^2 - r^2) = 1/sqrt(15).
  const double slope_v = 0.5 / std::sqrt(2.0 * 2.0 - 0.5 * 0.5);
  const int32_t plane_villarceau = mb.add_plane(0.0, 0.0, 0.0, 1.0, 0.0, slope_v, 0.0, 1.0, 0.0);
  // Cylinder piercing torus tube at (2.0, 0, 0), radius 0.35, axis Z.
  const int32_t cyl_pierce =
      mb.add_cylinder(2.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.35);
  // Sphere centered on torus tube at (2.0, 0, 0), radius 0.8 (single clean closed loop!).
  const int32_t sph_torus =
      mb.add_sphere(2.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.8);
  // Second torus shifted along X by 4.4 (outer tubes overlap transversely in 1 clean closed loop).
  const int32_t torus2 =
      mb.add_torus(4.4, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.5);
  // Cone piercing torus tube cleanly top & bottom at (2.0, 0, 0).
  const int32_t cone_pierce =
      mb.add_cone(2.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.15, 0.15);

  CadGeometry geom;
  PHX_CHECK(geom.bind(mb.view()) == PHX_MC_OK);
  const int64_t nreals = static_cast<int64_t>(mb.reals.size());

  const double t_lo[2] = {-kPi, -kPi}, t_hi[2] = {kPi, kPi};
  const double t_per[2] = {kTwoPi, kTwoPi};
  const double p_lo[2] = {-4.0, -4.0}, p_hi[2] = {4.0, 4.0};
  const double no_per[2] = {0.0, 0.0};

  // 1. Torus x Horizontal Plane -> 2 exact closed circles!
  {
    SsiOptions opts;
    opts.step_size = 0.2;
    opts.parallelism = 2;
    SsiResult res;
    PHX_CHECK(intersect_surfaces(geom, torus1, t_lo, t_hi, t_per, plane_horiz, p_lo, p_hi, no_per,
                                 mb.reals.data(), mb.reals.data(), nreals, opts, res) == PHX_MC_OK);
    PHX_CHECK(res.status == SsiStatus::kComplete);
    PHX_CHECK(res.unresolved.empty());
    PHX_CHECK(res.branches.size() == 2);
    for (const auto& br : res.branches) PHX_CHECK(br.branch.closed);
    verify_all_branches_on_surfaces(geom, torus1, plane_horiz, res);
  }

  // 2. Torus x Tilted Cassini/Spiric Plane -> 2 closed loops!
  {
    SsiOptions opts;
    opts.step_size = 0.2;
    opts.parallelism = 2;
    SsiResult res;
    PHX_CHECK(intersect_surfaces(geom, torus1, t_lo, t_hi, t_per, plane_cassini, p_lo, p_hi, no_per,
                                 mb.reals.data(), mb.reals.data(), nreals, opts, res) == PHX_MC_OK);
    PHX_CHECK(res.status == SsiStatus::kComplete);
    PHX_CHECK(res.unresolved.empty());
    PHX_CHECK(res.branches.size() == 2);
    for (const auto& br : res.branches) PHX_CHECK(br.branch.closed);
    verify_all_branches_on_surfaces(geom, torus1, plane_cassini, res);
  }

  // 3. Torus x Bitangent Villarceau Plane -> 2 hyperbolic bitangent crossings + 4 arcs!
  {
    SsiOptions opts;
    opts.step_size = 0.2;
    opts.parallelism = 2;
    SsiResult res;
    PHX_CHECK(intersect_surfaces(geom, torus1, t_lo, t_hi, t_per, plane_villarceau, p_lo, p_hi,
                                 no_per, mb.reals.data(), mb.reals.data(), nreals, opts,
                                 res) == PHX_MC_OK);
    PHX_CHECK(res.status == SsiStatus::kComplete);
    PHX_CHECK(res.unresolved.empty());
    PHX_CHECK(res.singularities.size() == 2);
    for (const auto& s : res.singularities) {
      PHX_CHECK(s.kind == SingularityKind::kHyperbolic);
      PHX_CHECK(s.certified);
    }
    PHX_CHECK(res.branches.size() == 4);
    verify_all_branches_on_surfaces(geom, torus1, plane_villarceau, res);
  }

  // 4. Torus x Cylinder -> 2 closed loops (top & bottom piercing of the torus tube)!
  {
    const double c_lo[2] = {-kPi, -1.5}, c_hi[2] = {kPi, 1.5};
    const double c_per[2] = {kTwoPi, 0.0};
    SsiOptions opts;
    opts.step_size = 0.12;
    opts.parallelism = 2;
    SsiResult res;
    PHX_CHECK(intersect_surfaces(geom, torus1, t_lo, t_hi, t_per, cyl_pierce, c_lo, c_hi, c_per,
                                 mb.reals.data(), mb.reals.data(), nreals, opts, res) == PHX_MC_OK);
    PHX_CHECK(res.status == SsiStatus::kComplete);
    PHX_CHECK(res.unresolved.empty());
    PHX_CHECK(res.branches.size() == 2);
    for (const auto& br : res.branches) PHX_CHECK(br.branch.closed);
    verify_all_branches_on_surfaces(geom, torus1, cyl_pierce, res);
  }

  // 5. Torus x Sphere -> 2 closed loops (sphere radius 0.8 cuts through both sides of tube)!
  {
    const double s_lo[2] = {-kPi, -1.4}, s_hi[2] = {kPi, 1.4};
    const double s_per[2] = {kTwoPi, 0.0};
    SsiOptions opts;
    opts.step_size = 0.15;
    opts.parallelism = 2;
    SsiResult res;
    PHX_CHECK(intersect_surfaces(geom, torus1, t_lo, t_hi, t_per, sph_torus, s_lo, s_hi, s_per,
                                 mb.reals.data(), mb.reals.data(), nreals, opts, res) == PHX_MC_OK);
    PHX_CHECK(res.status == SsiStatus::kComplete);
    PHX_CHECK(res.unresolved.empty());
    PHX_CHECK(res.branches.size() == 2);
    for (const auto& br : res.branches) PHX_CHECK(br.branch.closed);
    verify_all_branches_on_surfaces(geom, torus1, sph_torus, res);
  }

  // 6. Torus x Torus -> 1 clean closed intersection loop where outer tubes meet!
  {
    SsiOptions opts;
    opts.step_size = 0.15;
    opts.parallelism = 2;
    SsiResult res;
    PHX_CHECK(intersect_surfaces(geom, torus1, t_lo, t_hi, t_per, torus2, t_lo, t_hi, t_per,
                                 mb.reals.data(), mb.reals.data(), nreals, opts, res) == PHX_MC_OK);
    PHX_CHECK(res.status == SsiStatus::kComplete);
    PHX_CHECK(res.unresolved.empty());
    PHX_CHECK(res.branches.size() == 1);
    if (res.branches.size() == 1) PHX_CHECK(res.branches[0].branch.closed);
    verify_all_branches_on_surfaces(geom, torus1, torus2, res);
  }

  // 7. Torus x Cone -> 2 clean closed intersection loops (top & bottom piercing of the torus tube)!
  {
    const double cn_lo[2] = {-kPi, 0.0}, cn_hi[2] = {kPi, 2.0};
    const double cn_per[2] = {kTwoPi, 0.0};
    SsiOptions opts;
    opts.step_size = 0.12;
    opts.parallelism = 2;
    SsiResult res;
    PHX_CHECK(intersect_surfaces(geom, torus1, t_lo, t_hi, t_per, cone_pierce, cn_lo, cn_hi, cn_per,
                                 mb.reals.data(), mb.reals.data(), nreals, opts, res) == PHX_MC_OK);
    PHX_CHECK(res.status == SsiStatus::kComplete);
    PHX_CHECK(res.unresolved.empty());
    PHX_CHECK(res.branches.size() == 2);
    for (const auto& br : res.branches) PHX_CHECK(br.branch.closed);
    verify_all_branches_on_surfaces(geom, torus1, cone_pierce, res);
  }
}

void test_freeform_nurbs_interior_loop_and_offset() {
  ModelBuilder mb;
  // B-spline dome z = 1 - u^2 - v^2 on [-1, 1]^2.
  const int32_t dome = mb.add_paraboloid_bspline(1.0, -1.0);
  // B-spline bowl z = -0.2 + 0.5*(u^2 + v^2) on [-1, 1]^2.
  // Intersects dome where 1 - r^2 = -0.2 + 0.5 r^2 => 1.5 r^2 = 1.2 => r^2 = 0.8 (r ~= 0.894 < 1)!
  const int32_t bowl = mb.add_paraboloid_bspline(-0.2, 0.5);
  // Horizontal plane z = 0.5 -> cuts dome in interior circle r^2 = 0.5 (ZERO boundary crossings!).
  const int32_t plane_z05 = mb.add_plane(0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0);
  // OffsetSurface of cylinder (R=1.0, offset=+0.25 => effective radius 1.25).
  const int32_t cyl_base =
      mb.add_cylinder(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0);
  const int32_t cyl_offset = mb.add_offset_surface(cyl_base, 0.25);
  // Orthogonal cylinder radius 0.6 along X (pierces offset cylinder in 2 closed loops!).
  const int32_t cyl_x06 =
      mb.add_cylinder(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.6);

  CadGeometry geom;
  PHX_CHECK(geom.bind(mb.view()) == PHX_MC_OK);
  const int64_t nreals = static_cast<int64_t>(mb.reals.size());
  const double dom_lo[2] = {-1.0, -1.0}, dom_hi[2] = {1.0, 1.0};
  const double no_per[2] = {0.0, 0.0};

  // 1. B-spline dome x Plane z=0.5 (ZERO boundary crossings -> pure 4x4 critical-point Krawczyk!).
  {
    SsiOptions opts;
    opts.step_size = 0.15;
    opts.parallelism = 2;
    SsiResult res;
    PHX_CHECK(intersect_surfaces(geom, dome, dom_lo, dom_hi, no_per, plane_z05, dom_lo, dom_hi,
                                 no_per, mb.reals.data(), mb.reals.data(), nreals, opts,
                                 res) == PHX_MC_OK);
    PHX_CHECK(res.status == SsiStatus::kComplete);
    PHX_CHECK(res.unresolved.empty());
    PHX_CHECK(res.branches.size() == 1);
    if (res.branches.size() == 1) {
      PHX_CHECK(res.branches[0].branch.closed);
      EvaluationWorkspace ws;
      for (const SsiChart& ch : res.branches[0].branch.charts) {
        double p[3];
        PHX_CHECK(geom.jets(dome, ch.start, 0, p, ws));
        PHX_CHECK_NEAR(p[0] * p[0] + p[1] * p[1], 0.5, 1e-8);
        PHX_CHECK_NEAR(p[2], 0.5, 1e-8);
      }
    }
    verify_all_branches_on_surfaces(geom, dome, plane_z05, res);
  }

  // 2. NURBS dome x NURBS bowl interior closed loop (ZERO boundary crossings, both freeform!).
  {
    SsiOptions opts;
    opts.step_size = 0.15;
    opts.parallelism = 2;
    SsiResult res;
    PHX_CHECK(intersect_surfaces(geom, dome, dom_lo, dom_hi, no_per, bowl, dom_lo, dom_hi, no_per,
                                 mb.reals.data(), mb.reals.data(), nreals, opts, res) == PHX_MC_OK);
    PHX_CHECK(res.status == SsiStatus::kComplete);
    PHX_CHECK(res.unresolved.empty());
    PHX_CHECK(res.branches.size() == 1);
    if (res.branches.size() == 1) {
      PHX_CHECK(res.branches[0].branch.closed);
      EvaluationWorkspace ws;
      for (const SsiChart& ch : res.branches[0].branch.charts) {
        double p[3];
        PHX_CHECK(geom.jets(dome, ch.start, 0, p, ws));
        PHX_CHECK_NEAR(p[0] * p[0] + p[1] * p[1], 0.8, 1e-8);
        PHX_CHECK_NEAR(p[2], 0.2, 1e-8);
      }
    }
    verify_all_branches_on_surfaces(geom, dome, bowl, res);
  }

  // 3. OffsetSurface (cylinder R=1 + offset 0.25 => R=1.25) x Plane z=0.5.
  {
    const double c_lo[2] = {-kPi, -1.0}, c_hi[2] = {kPi, 1.0};
    const double c_per[2] = {kTwoPi, 0.0};
    const double p_lo[2] = {-2.0, -2.0}, p_hi[2] = {2.0, 2.0};
    SsiOptions opts;
    opts.step_size = 0.2;
    opts.parallelism = 2;
    SsiResult res;
    PHX_CHECK(intersect_surfaces(geom, cyl_offset, c_lo, c_hi, c_per, plane_z05, p_lo, p_hi, no_per,
                                 mb.reals.data(), mb.reals.data(), nreals, opts, res) == PHX_MC_OK);
    PHX_CHECK(res.status == SsiStatus::kComplete);
    PHX_CHECK(res.unresolved.empty());
    PHX_CHECK(res.branches.size() == 1);
    if (res.branches.size() == 1) {
      PHX_CHECK(res.branches[0].branch.closed);
      EvaluationWorkspace ws;
      for (const SsiChart& ch : res.branches[0].branch.charts) {
        double p[3];
        PHX_CHECK(geom.jets(cyl_offset, ch.start, 0, p, ws));
        PHX_CHECK_NEAR(std::hypot(p[0], p[1]), 1.25, 1e-8);
        PHX_CHECK_NEAR(p[2], 0.5, 1e-8);
      }
    }
    verify_all_branches_on_surfaces(geom, cyl_offset, plane_z05, res);
  }

  // 4. OffsetSurface (cylinder R=1.25) x Cylinder (R=0.6 along X) -> 2 closed loops!
  {
    const double c_lo[2] = {-kPi, -2.0}, c_hi[2] = {kPi, 2.0};
    const double c_per[2] = {kTwoPi, 0.0};
    SsiOptions opts;
    opts.step_size = 0.15;
    opts.parallelism = 2;
    SsiResult res;
    PHX_CHECK(intersect_surfaces(geom, cyl_offset, c_lo, c_hi, c_per, cyl_x06, c_lo, c_hi, c_per,
                                 mb.reals.data(), mb.reals.data(), nreals, opts, res) == PHX_MC_OK);
    PHX_CHECK(res.status == SsiStatus::kComplete);
    PHX_CHECK(res.unresolved.empty());
    PHX_CHECK(res.branches.size() == 2);
    for (const auto& br : res.branches) PHX_CHECK(br.branch.closed);
    verify_all_branches_on_surfaces(geom, cyl_offset, cyl_x06, res);
  }
}

void test_coincident_curved_surfaces() {
  ModelBuilder mb;
  const int32_t cyl_a =
      mb.add_cylinder(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.5);
  // Same cylinder, shifted origin along axis & rotated e1/e2 (same outward normal!).
  const int32_t cyl_b =
      mb.add_cylinder(0.0, 0.0, 0.5, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.5);
  // Opposite orientation cylinder (flipped axis -> opposite outward normal!).
  const int32_t cyl_opp =
      mb.add_cylinder(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 1.5);
  // Different radius coaxial cylinder -> empty, NOT coincident!
  const int32_t cyl_diff =
      mb.add_cylinder(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.6);
  // Two identical B-spline dome patches (general freeform coincidence!).
  const int32_t bsp_a = mb.add_paraboloid_bspline(1.0, -1.0);
  const int32_t bsp_b = mb.add_paraboloid_bspline(1.0, -1.0);

  CadGeometry geom;
  PHX_CHECK(geom.bind(mb.view()) == PHX_MC_OK);
  const int64_t nreals = static_cast<int64_t>(mb.reals.size());
  const double per[2] = {kTwoPi, 0.0};
  const double no_per[2] = {0.0, 0.0};

  // 1. Overlapping coaxial equal-radius cylinders (same normal sign +1).
  {
    const double a_lo[2] = {0.0, -1.0}, a_hi[2] = {3.0, 1.5};
    const double b_lo[2] = {0.0, -1.0}, b_hi[2] = {3.0, 1.5};
    SsiResult res;
    PHX_CHECK(intersect_surfaces(geom, cyl_a, a_lo, a_hi, per, cyl_b, b_lo, b_hi, per,
                                 mb.reals.data(), mb.reals.data(), nreals, SsiOptions{},
                                 res) == PHX_MC_OK);
    PHX_CHECK(res.status == SsiStatus::kCoincident);
    PHX_CHECK(res.overlap.coincident);
    PHX_CHECK(res.overlap.normal_sign == 1);
    PHX_CHECK(res.overlap.max_residual_upper <= 1e-8);
  }

  // 2. Overlapping coaxial equal-radius cylinders (opposite normal sign -1).
  {
    const double a_lo[2] = {0.0, -1.0}, a_hi[2] = {2.0, 1.0};
    SsiResult res;
    PHX_CHECK(intersect_surfaces(geom, cyl_a, a_lo, a_hi, per, cyl_opp, a_lo, a_hi, per,
                                 mb.reals.data(), mb.reals.data(), nreals, SsiOptions{},
                                 res) == PHX_MC_OK);
    PHX_CHECK(res.status == SsiStatus::kCoincident);
    PHX_CHECK(res.overlap.coincident);
    PHX_CHECK(res.overlap.normal_sign == -1);
    PHX_CHECK(res.overlap.max_residual_upper <= 1e-8);
  }

  // 3. Different-radius coaxial cylinders -> kEmpty (NOT coincident!).
  {
    const double a_lo[2] = {0.0, -1.0}, a_hi[2] = {2.0, 1.0};
    SsiResult res;
    PHX_CHECK(intersect_surfaces(geom, cyl_a, a_lo, a_hi, per, cyl_diff, a_lo, a_hi, per,
                                 mb.reals.data(), mb.reals.data(), nreals, SsiOptions{},
                                 res) == PHX_MC_OK);
    PHX_CHECK(res.status == SsiStatus::kEmpty);
    PHX_CHECK(!res.overlap.coincident);
  }

  // 4. Coincident freeform B-spline patches -> kCoincident!
  {
    const double d_lo[2] = {-1.0, -1.0}, d_hi[2] = {1.0, 1.0};
    const double sub_lo[2] = {-0.6, -0.6}, sub_hi[2] = {0.8, 0.8};
    SsiResult res;
    PHX_CHECK(intersect_surfaces(geom, bsp_a, d_lo, d_hi, no_per, bsp_b, sub_lo, sub_hi, no_per,
                                 mb.reals.data(), mb.reals.data(), nreals, SsiOptions{},
                                 res) == PHX_MC_OK);
    PHX_CHECK(res.status == SsiStatus::kCoincident);
    PHX_CHECK(res.overlap.coincident);
    PHX_CHECK(res.overlap.normal_sign == 1);
    PHX_CHECK(res.overlap.max_residual_upper <= 1e-6);
  }
}

void test_certified_spline_fitting() {
  ModelBuilder mb;
  const int32_t torus =
      mb.add_torus(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.5);
  const int32_t plane_tilt = mb.add_plane(0.0, 0.0, 0.0, 1.0, 0.0, 0.1, 0.0, 1.0, 0.0);
  const int32_t dome = mb.add_paraboloid_bspline(1.0, -1.0);
  const int32_t plane_z05 = mb.add_plane(0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0);

  CadGeometry geom;
  PHX_CHECK(geom.bind(mb.view()) == PHX_MC_OK);
  const int64_t nreals = static_cast<int64_t>(mb.reals.size());

  auto check_fitted_case = [&](int32_t s1, const double b1_lo[2], const double b1_hi[2],
                               const double p1[2], int32_t s2, const double b2_lo[2],
                               const double b2_hi[2], const double p2[2], std::size_t exp_branches) {
    SsiOptions opts;
    opts.step_size = 0.25;
    opts.fit_splines = true;
    opts.fit_position_tolerance = 1e-6;
    opts.fit_angular_tolerance = 1e-4;
    opts.parallelism = 2;
    SsiResult res;
    PHX_CHECK(intersect_surfaces(geom, s1, b1_lo, b1_hi, p1, s2, b2_lo, b2_hi, p2, mb.reals.data(),
                                 mb.reals.data(), nreals, opts, res) == PHX_MC_OK);
    PHX_CHECK(res.status == SsiStatus::kComplete);
    PHX_CHECK(res.unresolved.empty());
    PHX_CHECK(res.branches.size() == exp_branches);
    EvaluationWorkspace ws;
    for (const SsiBranchResult& br : res.branches) {
      PHX_CHECK(br.has_fitted);
      PHX_CHECK(br.fitted.degree == 3);
      PHX_CHECK(br.fitted.certified);
      PHX_CHECK(br.fitted.certified_position_bound <= 1e-6);
      PHX_CHECK(br.fitted.certified_angular_bound <= 1e-4);
      // Independently evaluate the fitted B-spline at 101 points in [0, 1] and verify error!
      for (int i = 0; i <= 100; ++i) {
        const double t = static_cast<double>(i) / 100.0;
        double c3[3], uv1[2], uv2[2], p1_pt[3], p2_pt[3];
        eval_cubic_bspline(br.fitted.knots, br.fitted.ctrl_3d, 3, t, c3);
        eval_cubic_bspline(br.fitted.knots, br.fitted.ctrl_uv1, 2, t, uv1);
        eval_cubic_bspline(br.fitted.knots, br.fitted.ctrl_uv2, 2, t, uv2);
        PHX_CHECK(geom.jets(s1, uv1, 0, p1_pt, ws));
        PHX_CHECK(geom.jets(s2, uv2, 0, p2_pt, ws));
        PHX_CHECK(dist3(c3, p1_pt) <= br.fitted.certified_position_bound + 1e-12);
        PHX_CHECK(dist3(c3, p2_pt) <= br.fitted.certified_position_bound + 1e-12);
      }
    }
  };

  const double t_lo[2] = {-kPi, -kPi}, t_hi[2] = {kPi, kPi}, t_per[2] = {kTwoPi, kTwoPi};
  const double p_lo[2] = {-4.0, -4.0}, p_hi[2] = {4.0, 4.0}, no_per[2] = {0.0, 0.0};
  check_fitted_case(torus, t_lo, t_hi, t_per, plane_tilt, p_lo, p_hi, no_per, 2);

  const double d_lo[2] = {-1.0, -1.0}, d_hi[2] = {1.0, 1.0};
  check_fitted_case(dome, d_lo, d_hi, no_per, plane_z05, d_lo, d_hi, no_per, 1);
}

void test_brep_boolean_callback_bridge() {
  ModelBuilder mb_a, mb_b;
  const int32_t cyl_a =
      mb_a.add_cylinder(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0);
  const int32_t plane_b = mb_b.add_plane(0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0);
  const int32_t cyl_b_same =
      mb_b.add_cylinder(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0);

  CadGeometry geom_a, geom_b;
  PHX_CHECK(geom_a.bind(mb_a.view()) == PHX_MC_OK);
  PHX_CHECK(geom_b.bind(mb_b.view()) == PHX_MC_OK);

  phx::mc::brep::BrepSession sess_a, sess_b;
  const double p_cyl[2] = {kTwoPi, 0.0};
  const double dom_cyl[4] = {-kPi, kPi, -1.0, 1.0};
  const double no_per[2] = {0.0, 0.0};
  const double dom_plane[4] = {-2.0, 2.0, -2.0, 2.0};
  const double bbox_min[3] = {-2.0, -2.0, -2.0}, bbox_max[3] = {2.0, 2.0, 2.0};
  const int32_t fa = sess_a.add_face(cyl_a, 1, p_cyl, dom_cyl, 0, 0, false, nullptr, 0.0,
                                     bbox_min, bbox_max);
  const int32_t fb_plane = sess_b.add_face(plane_b, 1, no_per, dom_plane, 0, 0, true, nullptr, 0.0,
                                           bbox_min, bbox_max);
  const int32_t fb_coinc = sess_b.add_face(cyl_b_same, -1, p_cyl, dom_cyl, 0, 0, false, nullptr,
                                           0.0, bbox_min, bbox_max);

  SsiOptions opts;
  opts.step_size = 0.2;
  auto cb = make_cad_ssi_callback(geom_a, geom_b, opts);

  // 1. Transversal curved SSI across two distinct CadGeometry graphs!
  {
    phx::mc::brep::FacePairSsiResult out;
    PHX_CHECK(cb(sess_a, fa, sess_b, fb_plane, out));
    PHX_CHECK(!out.coincident);
    PHX_CHECK(out.segments.size() == 1);
    if (out.segments.size() == 1) {
      PHX_CHECK(out.segments[0].uv_a.size() >= 6);
      PHX_CHECK(out.segments[0].uv_b.size() == out.segments[0].uv_a.size());
      PHX_CHECK_NEAR(out.segments[0].p0[2], 0.5, 1e-8);
    }
  }

  // 2. Coincident curved cylinder faces with opposite face orientation -> normal_sign == -1!
  {
    phx::mc::brep::FacePairSsiResult out;
    PHX_CHECK(cb(sess_a, fa, sess_b, fb_coinc, out));
    PHX_CHECK(out.coincident);
    PHX_CHECK(out.coincident_normal_sign == -1);
  }
}

void test_worker_bit_invariance() {
  ModelBuilder mb;
  const int32_t cyl_z =
      mb.add_cylinder(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0);
  const int32_t cyl_x =
      mb.add_cylinder(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0);
  const int32_t torus =
      mb.add_torus(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.5);
  const int32_t plane_tilt = mb.add_plane(0.0, 0.0, 0.0, 1.0, 0.0, 0.1, 0.0, 1.0, 0.0);
  const int32_t dome = mb.add_paraboloid_bspline(1.0, -1.0);
  const int32_t plane_z05 = mb.add_plane(0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0);

  CadGeometry geom;
  PHX_CHECK(geom.bind(mb.view()) == PHX_MC_OK);
  const int64_t nreals = static_cast<int64_t>(mb.reals.size());
  const uint32_t workers[4] = {1u, 2u, 4u, 8u};

  auto check_invariant = [&](int32_t s1, const double b1_lo[2], const double b1_hi[2],
                             const double p1[2], int32_t s2, const double b2_lo[2],
                             const double b2_hi[2], const double p2[2], bool fit_splines) {
    SsiResult ref;
    for (uint32_t w : workers) {
      SsiOptions opts;
      opts.step_size = 0.2;
      opts.fit_splines = fit_splines;
      opts.parallelism = w;
      SsiResult res;
      PHX_CHECK(intersect_surfaces(geom, s1, b1_lo, b1_hi, p1, s2, b2_lo, b2_hi, p2,
                                   mb.reals.data(), mb.reals.data(), nreals, opts,
                                   res) == PHX_MC_OK);
      PHX_CHECK(res.status == SsiStatus::kComplete);
      PHX_CHECK(res.unresolved.empty());
      if (w == 1u) {
        ref = res;
      } else {
        PHX_CHECK(ssi_result_bit_equal(ref, res));
      }
    }
  };

  const double c_lo[2] = {0.0, -2.0}, c_hi[2] = {kTwoPi, 2.0}, c_per[2] = {kTwoPi, 0.0};
  check_invariant(cyl_z, c_lo, c_hi, c_per, cyl_x, c_lo, c_hi, c_per, false);

  const double t_lo[2] = {-kPi, -kPi}, t_hi[2] = {kPi, kPi}, t_per[2] = {kTwoPi, kTwoPi};
  const double p_lo[2] = {-4.0, -4.0}, p_hi[2] = {4.0, 4.0}, no_per[2] = {0.0, 0.0};
  check_invariant(torus, t_lo, t_hi, t_per, plane_tilt, p_lo, p_hi, no_per, true);

  const double d_lo[2] = {-1.0, -1.0}, d_hi[2] = {1.0, 1.0};
  check_invariant(dome, d_lo, d_hi, no_per, plane_z05, d_lo, d_hi, no_per, true);
}

void test_audit_regressions() {
  ModelBuilder mb;
  // 1. Identical spheres with non-parallel pole axes (Z vs X).
  const int32_t sph_z =
      mb.add_sphere(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0);
  const int32_t sph_x =
      mb.add_sphere(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0);
  // 2. Identical cylinders for partial vs full coincidence extent checks.
  const int32_t cyl_a =
      mb.add_cylinder(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0);
  const int32_t cyl_b =
      mb.add_cylinder(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0);
  // 3. Two B-spline paraboloids separated by 1e-9 (must NOT certify coincident!).
  const int32_t dome_0 = mb.add_paraboloid_bspline(1.0, -1.0);
  const int32_t dome_sep = mb.add_paraboloid_bspline(1.0 + 1e-9, -1.0);
  // 4. Perpendicular planes for step-budget failure check (must return kUnresolved, not kEmpty!).
  const int32_t plane_xy = mb.add_plane(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0);
  const int32_t plane_xz = mb.add_plane(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
  // 5. Tangent cylinder-plane for verify_fitted_spline_interval 0 in N1 x N2 check.
  const int32_t cyl_tan =
      mb.add_cylinder(0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0);
  const int32_t plane_y0 = mb.add_plane(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);

  CadGeometry geom;
  PHX_CHECK(geom.bind(mb.view()) == PHX_MC_OK);
  const int64_t nreals = static_cast<int64_t>(mb.reals.size());
  const double no_per[2] = {0.0, 0.0};
  const double c_per[2] = {kTwoPi, 0.0};

  // H6: Coincident spheres with non-parallel pole axes certify kCoincident.
  {
    const double s_lo[2] = {-kPi, -1.2}, s_hi[2] = {kPi, 1.2};
    SsiOptions opts;
    SsiResult res;
    PHX_CHECK(intersect_surfaces(geom, sph_z, s_lo, s_hi, c_per, sph_x, s_lo, s_hi, c_per,
                                 mb.reals.data(), mb.reals.data(), nreals, opts, res) == PHX_MC_OK);
    PHX_CHECK(res.status == SsiStatus::kCoincident);
    PHX_CHECK(res.overlap.coincident);
  }

  // B 2.9: Partial vs full coincidence extents & partial flag.
  {
    const double a_lo[2] = {0.0, 0.0}, a_hi[2] = {kTwoPi, 2.0};
    const double b_part_lo[2] = {0.0, 1.0}, b_part_hi[2] = {kTwoPi, 3.0};
    SsiOverlapCertificate ov_part;
    PHX_CHECK(certify_coincident_surfaces(geom, cyl_a, a_lo, a_hi, c_per, cyl_b, b_part_lo,
                                          b_part_hi, c_per, mb.reals.data(), mb.reals.data(),
                                          nreals, ov_part));
    PHX_CHECK(ov_part.coincident);
    PHX_CHECK(ov_part.partial);
    PHX_CHECK_NEAR(ov_part.overlap_b1_lo[1], 1.0, 1e-9);
    PHX_CHECK_NEAR(ov_part.overlap_b1_hi[1], 2.0, 1e-9);
    PHX_CHECK_NEAR(ov_part.overlap_b2_lo[1], 1.0, 1e-9);
    PHX_CHECK_NEAR(ov_part.overlap_b2_hi[1], 2.0, 1e-9);

    SsiOverlapCertificate ov_full;
    PHX_CHECK(certify_coincident_surfaces(geom, cyl_a, a_lo, a_hi, c_per, cyl_b, a_lo, a_hi, c_per,
                                          mb.reals.data(), mb.reals.data(), nreals, ov_full));
    PHX_CHECK(ov_full.coincident);
    PHX_CHECK(!ov_full.partial);
  }

  // C3: 1e-9 separated B-splines must NOT certify coincident.
  {
    const double d_lo[2] = {-1.0, -1.0}, d_hi[2] = {1.0, 1.0};
    SsiOverlapCertificate ov;
    PHX_CHECK(!certify_coincident_surfaces(geom, dome_0, d_lo, d_hi, no_per, dome_sep, d_lo, d_hi,
                                           no_per, mb.reals.data(), mb.reals.data(), nreals, ov));
  }

  // B 10.1: Uncertain coefficient enclosures (coeff_lo < coeff_hi) on coaxial cylinders refuse
  // coincidence and return kUnresolved.
  {
    std::vector<double> clo = mb.reals, chi = mb.reals;
    for (std::size_t i = 0; i < clo.size(); ++i) {
      clo[i] -= 1e-13;
      chi[i] += 1e-13;
    }
    const double a_lo[2] = {0.0, 0.0}, a_hi[2] = {1.0, 1.0};
    SsiOptions opts;
    opts.max_depth = 6;
    opts.max_boxes = 64;
    SsiResult res;
    const int32_t rc = intersect_surfaces(geom, cyl_a, a_lo, a_hi, no_per, cyl_b, a_lo, a_hi,
                                          no_per, clo.data(), chi.data(), nreals, opts, res);
    PHX_CHECK(rc == PHX_MC_UNRESOLVED);
    PHX_CHECK(res.status == SsiStatus::kUnresolved);
    PHX_CHECK(!res.overlap.coincident);
  }

  // B 2.8: Failed regular march under small step budget returns kUnresolved, NEVER kEmpty.
  {
    const double p1_lo[2] = {-5.0, -5.0}, p1_hi[2] = {5.0, 5.0};
    const double p2_lo[2] = {-10.0, -10.0}, p2_hi[2] = {10.0, 10.0};
    SsiOptions opts;
    opts.step_size = 0.2;
    opts.max_steps = 2;
    SsiResult res;
    const int32_t rc = intersect_surfaces(geom, plane_xy, p1_lo, p1_hi, no_per, plane_xz, p2_lo,
                                          p2_hi, no_per, mb.reals.data(), mb.reals.data(), nreals,
                                          opts, res);
    PHX_CHECK(rc == PHX_MC_UNRESOLVED);
    PHX_CHECK(res.status == SsiStatus::kUnresolved);
    PHX_CHECK(!res.unresolved.empty());
  }

  // H8: Fitting a non-parabolic branch where 0 in N1 x N2 fails closed on angular bound.
  {
    SsiBranch synthetic;
    synthetic.complete = true;
    for (int i = 0; i < 4; ++i) {
      SsiChart ch{};
      ch.axis = 1;
      const double z0 = -1.0 + 0.5 * i;
      const double z1 = z0 + 0.5;
      ch.start[0] = 0.0, ch.start[1] = z0, ch.start[2] = 0.0, ch.start[3] = z0;
      ch.end[0] = 0.0, ch.end[1] = z1, ch.end[2] = 0.0, ch.end[3] = z1;
      ch.lower[0] = -1e-3, ch.upper[0] = 1e-3;
      ch.lower[1] = z0, ch.upper[1] = z1;
      ch.lower[2] = -1e-3, ch.upper[2] = 1e-3;
      ch.lower[3] = z0, ch.upper[3] = z1;
      ch.contraction = 0.1;
      synthetic.charts.push_back(ch);
    }
    SsiFittedSpline fitted;
    const bool cert = fit_ssi_branch_spline(geom, cyl_tan, plane_y0, mb.reals.data(),
                                            mb.reals.data(), nreals, synthetic,
                                            /*is_parabolic=*/false, nullptr, nullptr, no_per,
                                            no_per, 1e-6, 1e-4, fitted);
    PHX_CHECK(!cert);
    PHX_CHECK(!fitted.certified);
  }

  // M1: C-ABI phx_mc_cad_intersect_surfaces zeroes summary on errors and rejects NaN/negative opts.
  {
    const phx_mc_cad_model mv = mb.view();
    phx_mc_cad_ssi_request req{};
    req.model = &mv;
    req.surf1 = plane_xy;
    req.surf2 = plane_xz;
    req.b1_lo[0] = -1.0, req.b1_lo[1] = -1.0, req.b1_hi[0] = 1.0, req.b1_hi[1] = 1.0;
    req.b2_lo[0] = -1.0, req.b2_lo[1] = -1.0, req.b2_hi[0] = 1.0, req.b2_hi[1] = 1.0;
    req.step_size = -0.1;
    phx_mc_cad_ssi_result* handle = nullptr;
    phx_mc_cad_ssi_summary summary{};
    std::memset(&summary, 0x5A, sizeof(summary));
    PHX_CHECK(phx_mc_cad_intersect_surfaces(&req, &handle, &summary) == PHX_MC_INVALID_ARGUMENT);
    PHX_CHECK(handle == nullptr);
    PHX_CHECK(summary.status == 0 && summary.branch_count == 0 && summary.unresolved_count == 0);

    req.step_size = std::numeric_limits<double>::quiet_NaN();
    std::memset(&summary, 0x5A, sizeof(summary));
    PHX_CHECK(phx_mc_cad_intersect_surfaces(&req, &handle, &summary) == PHX_MC_INVALID_ARGUMENT);
    PHX_CHECK(summary.branch_count == 0);

    req.step_size = 0.1;
    req.coeff_count = -1;
    std::memset(&summary, 0x5A, sizeof(summary));
    PHX_CHECK(phx_mc_cad_intersect_surfaces(&req, &handle, &summary) == PHX_MC_INVALID_ARGUMENT);
    PHX_CHECK(summary.branch_count == 0);
  }

  // Simultaneous codimension-2 boundary corner entry/exit with 1-ULP coeff_lo < coeff_hi:
  // flat surface z = 0 on [0, 1]^2 (x = 2u-1, y = 2v-1, extrapolable outside [0, 1] like a
  // T-spline) vs tilted B-spline z = y on exact knot domain [-1, 1]^2.
  {
    ModelBuilder mb_corner;
    const double knots_ext[6] = {-0.25, -0.25, -0.25, 1.25, 1.25, 1.25};
    const double knots11[6] = {-1.0, -1.0, -1.0, 1.0, 1.0, 1.0};
    const double ctrl_ext[3] = {-1.5, 0.0, 1.5};
    const double ctrl[3] = {-1.0, 0.0, 1.0};
    std::vector<double> r_flat;
    r_flat.insert(r_flat.end(), knots_ext, knots_ext + 6);
    r_flat.insert(r_flat.end(), knots_ext, knots_ext + 6);
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        r_flat.push_back(ctrl_ext[i]);
        r_flat.push_back(ctrl_ext[j]);
        r_flat.push_back(0.0);
      }
    }
    for (int k = 0; k < 9; ++k) r_flat.push_back(1.0);
    const int32_t s_flat = mb_corner.add_node(PHX_MC_CAD_NODE_BSPLINE_SURFACE, {2, 2, 3, 3}, r_flat);

    std::vector<double> r_tilt;
    r_tilt.insert(r_tilt.end(), knots11, knots11 + 6);
    r_tilt.insert(r_tilt.end(), knots11, knots11 + 6);
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        r_tilt.push_back(ctrl[i]);
        r_tilt.push_back(ctrl[j]);
        r_tilt.push_back(ctrl[j]);
      }
    }
    for (int k = 0; k < 9; ++k) r_tilt.push_back(1.0);
    const int32_t s_tilt = mb_corner.add_node(PHX_MC_CAD_NODE_BSPLINE_SURFACE, {2, 2, 3, 3}, r_tilt);

    CadGeometry g_corner;
    PHX_CHECK(g_corner.bind(mb_corner.view()) == PHX_MC_OK);
    std::vector<double> clo = mb_corner.reals, chi = mb_corner.reals;
    const int64_t flat_end = mb_corner.real_offsets[1];
    for (int64_t r = 12; r < flat_end - 9; ++r) {
      clo[static_cast<std::size_t>(r)] = std::nextafter(clo[static_cast<std::size_t>(r)], -1e300);
      chi[static_cast<std::size_t>(r)] = std::nextafter(chi[static_cast<std::size_t>(r)], 1e300);
    }
    const double b1_lo[2] = {0.0, 0.0}, b1_hi[2] = {1.0, 1.0};
    const double b2_lo[2] = {-1.0, -1.0}, b2_hi[2] = {1.0, 1.0};
    SsiOptions opts;
    opts.step_size = 0.15;
    SsiResult res;
    const int32_t rc = intersect_surfaces(g_corner, s_flat, b1_lo, b1_hi, no_per, s_tilt, b2_lo,
                                          b2_hi, no_per, clo.data(), chi.data(),
                                          static_cast<int64_t>(clo.size()), opts, res);
    PHX_CHECK(rc == PHX_MC_OK);
    PHX_CHECK(res.status == SsiStatus::kComplete);
    PHX_CHECK(res.unresolved.empty());
    PHX_CHECK(res.branches.size() == 1);
    if (res.branches.size() == 1) {
      PHX_CHECK(!res.branches[0].branch.closed);
    }
    verify_all_branches_on_surfaces(g_corner, s_flat, s_tilt, res);
  }
}

}  // namespace

int main() {
  test_sturm_polynomial_isolation();
  test_equal_and_unequal_cylinders();
  test_tangent_elliptic_and_parabolic();
  test_torus_ssi_matrix();
  test_freeform_nurbs_interior_loop_and_offset();
  test_coincident_curved_surfaces();
  test_certified_spline_fitting();
  test_brep_boolean_callback_bridge();
  test_worker_bit_invariance();
  test_audit_regressions();
  return phx::mc::test::finish("test_cad_ssi");
}
