// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#include "cad_pcurve_recover.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <string>
#include <utility>
#include <vector>

#include "cad_krawczyk.hpp"
#include "directed_interval.hpp"
#include "elementary.hpp"
#include "floating_point_mode.hpp"
#include "geometry3.hpp"
#include "parallel.hpp"
#include "predicates.hpp"
#include "topology_keys.hpp"

namespace phx::mc::cad {

namespace {

using remesh::add;
using remesh::enclosed_difference;
using remesh::finite;
using remesh::Interval;
using remesh::IntervalVector;
using remesh::magnitude;
using remesh::mignitude;
using remesh::multiply;
using remesh::norm_lower;
using remesh::norm_upper;
using remesh::point;
using remesh::subtract;

constexpr double kPi = 2.0 * elementary::constants::kHalfPi.high;

inline double clean_zero(double x) noexcept { return x == 0.0 ? 0.0 : x; }

inline double dot3(const double a[3], const double b[3]) noexcept {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline void cross3(const double a[3], const double b[3], double out[3]) noexcept {
  out[0] = a[1] * b[2] - a[2] * b[1];
  out[1] = a[2] * b[0] - a[0] * b[2];
  out[2] = a[0] * b[1] - a[1] * b[0];
}

inline double norm3(const double v[3]) noexcept { return std::sqrt(dot3(v, v)); }

inline double dist3(const double a[3], const double b[3]) noexcept {
  const double dx = a[0] - b[0];
  const double dy = a[1] - b[1];
  const double dz = a[2] - b[2];
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

inline double dist3_upper(const double a[3], const double b[3]) noexcept {
  if (a[0] == b[0] && a[1] == b[1] && a[2] == b[2]) return 0.0;
  const std::array<double, 3> pa = {a[0], a[1], a[2]};
  const std::array<double, 3> pb = {b[0], b[1], b[2]};
  return norm_upper(enclosed_difference(pa, pb));
}

inline bool solve_2x2(double a00, double a01, double a10, double a11, double b0, double b1,
                      double& x0, double& x1) noexcept {
  const double det = a00 * a11 - a01 * a10;
  if (!(std::fabs(det) > 0.0) || !std::isfinite(det)) return false;
  x0 = (a11 * b0 - a01 * b1) / det;
  x1 = (a00 * b1 - a10 * b0) / det;
  return std::isfinite(x0) && std::isfinite(x1);
}

inline bool solve_3x3(const double col0[3], const double col1[3], const double col2[3],
                      const double rhs[3], double sol[3]) noexcept {
  const double m[9] = {
      col0[0], col1[0], col2[0],
      col0[1], col1[1], col2[1],
      col0[2], col1[2], col2[2],
  };
  return solve_dense_linear(3, m, rhs, sol);
}

// --------------------------------------------------- Surface Domain & Pole Helpers

struct SurfaceDomainInfo {
  double uv_lo[2]{};
  double uv_hi[2]{};
  double search_lo[2]{};
  double search_hi[2]{};
  double periods[2]{};
  bool clamp_axis[2]{false, false};
};

SurfaceDomainInfo analyze_surface_domain(const CadGeometry& geom, int32_t surface_node,
                                         const double uv_lo[2], const double uv_hi[2],
                                         const double periods[2]) {
  SurfaceDomainInfo info{};
  const Node& snode = geom.node(surface_node);
  double intrinsic_lo[2] = {-std::numeric_limits<double>::infinity(),
                            -std::numeric_limits<double>::infinity()};
  double intrinsic_hi[2] = {std::numeric_limits<double>::infinity(),
                            std::numeric_limits<double>::infinity()};
  if (snode.kind == PHX_MC_CAD_NODE_BSPLINE_SURFACE) {
    const int64_t p = snode.integers[0], q = snode.integers[1];
    const int64_t nu = snode.integers[2], nv = snode.integers[3];
    const double* u_knots = snode.reals;
    const double* v_knots = u_knots + nu + p + 1;
    intrinsic_lo[0] = u_knots[p];
    intrinsic_hi[0] = u_knots[nu];
    intrinsic_lo[1] = v_knots[q];
    intrinsic_hi[1] = v_knots[nv];
  } else if (snode.kind == PHX_MC_CAD_NODE_TSPLINE_SURFACE && !snode.u_breaks.empty() &&
             !snode.v_breaks.empty()) {
    intrinsic_lo[0] = snode.u_breaks.front();
    intrinsic_hi[0] = snode.u_breaks.back();
    intrinsic_lo[1] = snode.v_breaks.front();
    intrinsic_hi[1] = snode.v_breaks.back();
  }

  for (int a = 0; a < 2; ++a) {
    info.periods[a] = (periods != nullptr && periods[a] > 0.0) ? periods[a] : 0.0;
    info.uv_lo[a] = std::max(uv_lo[a], intrinsic_lo[a]);
    info.uv_hi[a] = std::min(uv_hi[a], intrinsic_hi[a]);
    if (info.uv_lo[a] > info.uv_hi[a]) {
      info.uv_lo[a] = uv_lo[a];
      info.uv_hi[a] = uv_hi[a];
    }
    const bool fin_lo = std::isfinite(info.uv_lo[a]);
    const bool fin_hi = std::isfinite(info.uv_hi[a]);
    if (fin_lo && fin_hi) {
      info.search_lo[a] = info.uv_lo[a];
      info.search_hi[a] = info.uv_hi[a];
    } else if (info.periods[a] > 0.0) {
      const double base = fin_lo ? info.uv_lo[a] : (fin_hi ? info.uv_hi[a] - info.periods[a] : 0.0);
      info.search_lo[a] = base;
      info.search_hi[a] = base + info.periods[a];
    } else if (fin_lo) {
      info.search_lo[a] = info.uv_lo[a];
      info.search_hi[a] = info.uv_lo[a] + 10.0;
    } else if (fin_hi) {
      info.search_lo[a] = info.uv_hi[a] - 10.0;
      info.search_hi[a] = info.uv_hi[a];
    } else {
      info.search_lo[a] = -10.0;
      info.search_hi[a] = 10.0;
    }
    // Periodic axes are tracked continuously without clamping across seams;
    // intrinsic spline domains or finite non-periodic domains are clamped.
    info.clamp_axis[a] = (info.periods[a] == 0.0) && (fin_lo || fin_hi);
  }
  return info;
}

inline void clamp_nonperiodic(const SurfaceDomainInfo& dom, double uv[2]) noexcept {
  for (int a = 0; a < 2; ++a) {
    if (!dom.clamp_axis[a]) continue;
    if (std::isfinite(dom.uv_lo[a]) && uv[a] < dom.uv_lo[a]) uv[a] = dom.uv_lo[a];
    if (std::isfinite(dom.uv_hi[a]) && uv[a] > dom.uv_hi[a]) uv[a] = dom.uv_hi[a];
  }
}

inline double shift_into_sheet(double val, double base, double period) noexcept {
  if (!(period > 0.0)) return val;
  const double k = std::floor((val - base) / period);
  return val - k * period;
}

inline double unwrap_nearest(double val, double ref, double period) noexcept {
  if (!(period > 0.0)) return val;
  const double k = std::round((ref - val) / period);
  return val + k * period;
}

// Returns: 0 = regular, 1 = u-degenerate pole (|Su| -> 0), 2 = v-degenerate pole (|Sv| -> 0),
// 3 = general Jacobian degeneracy (|Su x Sv| -> 0).
int detect_pole_kind(const double* surf_jet) noexcept {
  const double* su = surf_jet + 3;
  const double* sv = surf_jet + 6;
  const double nu = norm3(su);
  const double nv = norm3(sv);
  const double scale = std::max({nu, nv, 1e-12});
  if (nu <= 1e-7 * scale && nv > 1e-12) return 1;
  if (nv <= 1e-7 * scale && nu > 1e-12) return 2;
  double cr[3];
  cross3(su, sv, cr);
  const double ncr = norm3(cr);
  if (ncr <= 1e-10 * nu * nv) return 3;
  return 0;
}

// --------------------------------------------------- Closed-Form & General Projection

bool closed_form_project(const CadGeometry& geom, int32_t surface_node, const double target[3],
                         const SurfaceDomainInfo& dom, double uv_out[2], bool& is_pole) {
  is_pole = false;
  const Node& node = geom.node(surface_node);
  if (node.closed == ClosedForm::kNone) return false;
  const double* data = node.closed_data;
  const double *origin = data, *e1 = data + 3, *e2 = data + 6, *axis = data + 9;
  const double rel[3] = {target[0] - origin[0], target[1] - origin[1], target[2] - origin[2]};

  switch (node.closed) {
    case ClosedForm::kPlane: {
      const double a00 = dot3(e1, e1), a01 = dot3(e1, e2), a11 = dot3(e2, e2);
      const double b0 = dot3(rel, e1), b1 = dot3(rel, e2);
      if (!solve_2x2(a00, a01, a01, a11, b0, b1, uv_out[0], uv_out[1])) return false;
      clamp_nonperiodic(dom, uv_out);
      return true;
    }
    case ClosedForm::kCylinder: {
      const double radius = data[12];
      double c[3];
      if (!solve_3x3(e1, e2, axis, rel, c)) return false;
      const double sgn = (radius >= 0.0) ? 1.0 : -1.0;
      const double rho = std::sqrt(c[0] * c[0] + c[1] * c[1]);
      uv_out[0] = (rho > 0.0) ? std::atan2(sgn * c[1], sgn * c[0]) : 0.0;
      uv_out[1] = c[2];
      if (dom.periods[0] > 0.0) {
        const double base = std::isfinite(dom.uv_lo[0]) ? dom.uv_lo[0] : 0.0;
        uv_out[0] = shift_into_sheet(uv_out[0], base, dom.periods[0]);
      }
      clamp_nonperiodic(dom, uv_out);
      return true;
    }
    case ClosedForm::kCone: {
      const double r0 = data[12], slope = data[13];
      double c[3];
      if (!solve_3x3(e1, e2, axis, rel, c)) return false;
      const double rho = std::sqrt(c[0] * c[0] + c[1] * c[1]);
      const double denom = 1.0 + slope * slope;
      if (rho <= 1e-12 * std::max({1.0, std::fabs(r0), std::fabs(c[2])})) {
        is_pole = true;
        uv_out[0] = std::isfinite(dom.uv_lo[0]) ? dom.uv_lo[0] : 0.0;
        uv_out[1] = (std::fabs(slope) > 1e-14) ? (-r0 / slope) : c[2];
        clamp_nonperiodic(dom, uv_out);
        return true;
      }
      const double u_pos = std::atan2(c[1], c[0]);
      const double v_pos = (c[2] + slope * (rho - r0)) / denom;
      const double u_neg = std::atan2(-c[1], -c[0]);
      const double v_neg = (c[2] + slope * (-rho - r0)) / denom;
      double cand[2][2] = {{u_pos, v_pos}, {u_neg, v_neg}};
      double best_d = std::numeric_limits<double>::infinity();
      int best_i = 0;
      EvaluationWorkspace ws;
      for (int i = 0; i < 2; ++i) {
        if (dom.periods[0] > 0.0) {
          const double base = std::isfinite(dom.uv_lo[0]) ? dom.uv_lo[0] : 0.0;
          cand[i][0] = shift_into_sheet(cand[i][0], base, dom.periods[0]);
        }
        clamp_nonperiodic(dom, cand[i]);
        double pt[3];
        if (geom.jets(surface_node, cand[i], 0, pt, ws)) {
          const double d = dist3(pt, target);
          if (d < best_d) {
            best_d = d;
            best_i = i;
          }
        }
      }
      uv_out[0] = cand[best_i][0];
      uv_out[1] = cand[best_i][1];
      if (std::fabs(r0 + uv_out[1] * slope) <= 1e-9 * std::max(1.0, std::fabs(r0))) is_pole = true;
      return true;
    }
    case ClosedForm::kSphere: {
      const double radius = data[12];
      double c[3];
      if (!solve_3x3(e1, e2, axis, rel, c)) return false;
      const double sgn = (radius >= 0.0) ? 1.0 : -1.0;
      c[0] *= sgn;
      c[1] *= sgn;
      c[2] *= sgn;
      const double rho = std::sqrt(c[0] * c[0] + c[1] * c[1]);
      const double len = std::sqrt(rho * rho + c[2] * c[2]);
      if (!(len > 0.0)) return false;
      uv_out[1] = std::atan2(c[2], rho);
      if (rho <= 1e-11 * len) {
        is_pole = true;
        uv_out[0] = std::isfinite(dom.uv_lo[0]) ? dom.uv_lo[0] : 0.0;
      } else {
        uv_out[0] = std::atan2(c[1], c[0]);
      }
      if (dom.periods[0] > 0.0) {
        const double base = std::isfinite(dom.uv_lo[0]) ? dom.uv_lo[0] : 0.0;
        uv_out[0] = shift_into_sheet(uv_out[0], base, dom.periods[0]);
      }
      clamp_nonperiodic(dom, uv_out);
      return true;
    }
    case ClosedForm::kTorus: {
      const double major = data[12], minor = data[13];
      double c[3];
      if (!solve_3x3(e1, e2, axis, rel, c)) return false;
      const double rho = std::sqrt(c[0] * c[0] + c[1] * c[1]);
      const double sgn_r = (minor >= 0.0) ? 1.0 : -1.0;
      const double u0 = (rho > 0.0) ? std::atan2(c[1], c[0]) : 0.0;
      const double v0 = std::atan2(sgn_r * c[2], sgn_r * (rho - major));
      const double u1 = u0 + kPi;
      const double v1 = std::atan2(sgn_r * c[2], sgn_r * (-rho - major));
      double cand[2][2] = {{u0, v0}, {u1, v1}};
      double best_d = std::numeric_limits<double>::infinity();
      int best_i = 0;
      EvaluationWorkspace ws;
      for (int i = 0; i < 2; ++i) {
        for (int a = 0; a < 2; ++a) {
          if (dom.periods[a] > 0.0) {
            const double base = std::isfinite(dom.uv_lo[a]) ? dom.uv_lo[a] : 0.0;
            cand[i][a] = shift_into_sheet(cand[i][a], base, dom.periods[a]);
          }
        }
        clamp_nonperiodic(dom, cand[i]);
        double pt[3];
        if (geom.jets(surface_node, cand[i], 0, pt, ws)) {
          const double d = dist3(pt, target);
          if (d < best_d) {
            best_d = d;
            best_i = i;
          }
        }
      }
      uv_out[0] = cand[best_i][0];
      uv_out[1] = cand[best_i][1];
      return true;
    }
    case ClosedForm::kLineRevolution:
    case ClosedForm::kNone:
      return false;
  }
  return false;
}

// Damped full-Newton / Levenberg-Marquardt surface projection polish.
// Handles degenerate poles cleanly via 1D polish along the non-degenerate axis.
bool newton_project_point(const CadGeometry& geom, int32_t surface_node, const double target[3],
                          const SurfaceDomainInfo& dom, double uv[2], double& residual_out,
                          int& pole_kind_out, EvaluationWorkspace& ws) {
  pole_kind_out = 0;
  residual_out = std::numeric_limits<double>::infinity();
  clamp_nonperiodic(dom, uv);
  double jet[18];
  if (!geom.jets(surface_node, uv, 2, jet, ws)) return false;
  double cur_d2 = geometry::squared_distance(jet, target);
  if (!std::isfinite(cur_d2)) return false;

  for (int iter = 0; iter < 24; ++iter) {
    const double d[3] = {jet[0] - target[0], jet[1] - target[1], jet[2] - target[2]};
    const double* su = jet + 3;
    const double* sv = jet + 6;
    const double* suu = jet + 9;
    const double* suv = jet + 12;
    const double* svv = jet + 15;
    const int pkind = detect_pole_kind(jet);
    pole_kind_out = pkind;

    double step[2] = {0.0, 0.0};
    if (pkind == 1) {
      // u is degenerate (|Su| -> 0); 1D Newton along v.
      const double g1 = dot3(d, sv);
      const double h11 = dot3(sv, sv) + dot3(d, svv);
      const double gn11 = dot3(sv, sv);
      const double denom = (h11 > 0.25 * gn11 && h11 > 0.0) ? h11 : gn11;
      if (!(denom > 0.0)) break;
      step[1] = -g1 / denom;
    } else if (pkind == 2) {
      // v is degenerate (|Sv| -> 0); 1D Newton along u.
      const double g0 = dot3(d, su);
      const double h00 = dot3(su, su) + dot3(d, suu);
      const double gn00 = dot3(su, su);
      const double denom = (h00 > 0.25 * gn00 && h00 > 0.0) ? h00 : gn00;
      if (!(denom > 0.0)) break;
      step[0] = -g0 / denom;
    } else {
      const double g0 = dot3(d, su);
      const double g1 = dot3(d, sv);
      const double gn00 = dot3(su, su);
      const double gn01 = dot3(su, sv);
      const double gn11 = dot3(sv, sv);
      const double h00 = gn00 + dot3(d, suu);
      const double h01 = gn01 + dot3(d, suv);
      const double h11 = gn11 + dot3(d, svv);
      const double hdet = h00 * h11 - h01 * h01;
      bool solved = false;
      if (h00 > 0.0 && hdet > 1e-14 * std::max(1.0, h00 * h11)) {
        if (solve_2x2(h00, h01, h01, h11, -g0, -g1, step[0], step[1]) &&
            (step[0] * g0 + step[1] * g1 <= 0.0)) {
          solved = true;
        }
      }
      if (!solved) {
        const double gndet = gn00 * gn11 - gn01 * gn01;
        if (gndet > 1e-20 * std::max(1.0, gn00 * gn11)) {
          solved = solve_2x2(gn00, gn01, gn01, gn11, -g0, -g1, step[0], step[1]);
        }
      }
      if (!solved) {
        const double reg = 1e-8 * std::max({1.0, gn00, gn11});
        if (!solve_2x2(gn00 + reg, gn01, gn01, gn11 + reg, -g0, -g1, step[0], step[1])) break;
      }
    }

    const double step_norm = std::sqrt(step[0] * step[0] + step[1] * step[1]);
    if (!std::isfinite(step_norm)) break;
    if (step_norm <= 1e-14 * std::max({1.0, std::fabs(uv[0]), std::fabs(uv[1])})) break;

    double alpha = 1.0;
    bool accepted = false;
    double next_uv[2] = {uv[0], uv[1]};
    double next_jet[18];
    for (int ls = 0; ls < 12; ++ls) {
      next_uv[0] = uv[0] + alpha * step[0];
      next_uv[1] = uv[1] + alpha * step[1];
      clamp_nonperiodic(dom, next_uv);
      if (geom.jets(surface_node, next_uv, 2, next_jet, ws)) {
        const double nd2 = geometry::squared_distance(next_jet, target);
        if (std::isfinite(nd2) && nd2 <= cur_d2 + 1e-26 * std::max(1.0, cur_d2)) {
          const double actual_move = std::hypot(next_uv[0] - uv[0], next_uv[1] - uv[1]);
          uv[0] = next_uv[0];
          uv[1] = next_uv[1];
          for (int k = 0; k < 18; ++k) jet[k] = next_jet[k];
          cur_d2 = nd2;
          accepted = true;
          if (actual_move <= 1e-14 * std::max({1.0, std::fabs(uv[0]), std::fabs(uv[1])})) {
            iter = 24;  // Converged against domain boundary or machine epsilon.
          }
          break;
        }
      }
      alpha *= 0.5;
    }
    if (!accepted) break;
  }

  pole_kind_out = detect_pole_kind(jet);
  residual_out = std::sqrt(std::max(0.0, cur_d2));
  return std::isfinite(residual_out);
}

// Local 2D Krawczyk polish around a non-degenerate Newton root.
void krawczyk_refine_projection(const CadGeometry& geom, int32_t surface_node,
                                const double target[3], const SurfaceDomainInfo& dom, double uv[2],
                                IntervalEvaluationWorkspace& iv_ws, EvaluationWorkspace& pt_ws) {
  double jet[9];
  if (!geom.jets(surface_node, uv, 1, jet, pt_ws)) return;
  if (detect_pole_kind(jet) != 0) return;

  const double hu = 1e-6 * std::max(1.0, std::fabs(uv[0]));
  const double hv = 1e-6 * std::max(1.0, std::fabs(uv[1]));
  double lo[2] = {uv[0] - hu, uv[1] - hv};
  double hi[2] = {uv[0] + hu, uv[1] + hv};
  for (int a = 0; a < 2; ++a) {
    if (dom.clamp_axis[a]) {
      if (std::isfinite(dom.uv_lo[a])) lo[a] = std::max(lo[a], dom.uv_lo[a]);
      if (std::isfinite(dom.uv_hi[a])) hi[a] = std::min(hi[a], dom.uv_hi[a]);
      if (!(lo[a] < hi[a])) return;
    }
  }
  KrawczykBox kbox;
  KrawczykStatus ks = krawczyk_point_projection_2d(geom, surface_node, target, lo, hi, iv_ws, kbox);
  if (ks != KrawczykStatus::kUnique) return;
  for (int it = 0; it < 4; ++it) {
    KrawczykBox next;
    const KrawczykStatus ns =
        krawczyk_point_projection_2d(geom, surface_node, target, kbox.lower, kbox.upper, iv_ws, next);
    if (ns != KrawczykStatus::kUnique && ns != KrawczykStatus::kContracted) break;
    kbox = next;
  }
  const double cand[2] = {interval_midpoint({kbox.lower[0], kbox.upper[0]}),
                          interval_midpoint({kbox.lower[1], kbox.upper[1]})};
  double p_old[3], p_new[3];
  if (geom.jets(surface_node, uv, 0, p_old, pt_ws) &&
      geom.jets(surface_node, cand, 0, p_new, pt_ws)) {
    if (dist3(p_new, target) <= dist3(p_old, target) + 1e-14) {
      uv[0] = cand[0];
      uv[1] = cand[1];
    }
  }
}

// General global projection onto any surface kind (closed-form first, else multi-start grid
// + damped Newton + Krawczyk polish).
bool general_project_point(const CadGeometry& geom, int32_t surface_node, const double target[3],
                           const SurfaceDomainInfo& dom, double uv_out[2], double& residual_out,
                           int& pole_kind_out, EvaluationWorkspace& pt_ws,
                           IntervalEvaluationWorkspace& iv_ws) {
  residual_out = std::numeric_limits<double>::infinity();
  pole_kind_out = 0;

  // 1. Try closed-form analytic projection first when available.
  bool cf_pole = false;
  double cf_uv[2] = {0.0, 0.0};
  if (closed_form_project(geom, surface_node, target, dom, cf_uv, cf_pole)) {
    double res = 0.0;
    int pkind = 0;
    if (newton_project_point(geom, surface_node, target, dom, cf_uv, res, pkind, pt_ws)) {
      if (pkind == 0) {
        krawczyk_refine_projection(geom, surface_node, target, dom, cf_uv, iv_ws, pt_ws);
        double p[3];
        if (geom.jets(surface_node, cf_uv, 0, p, pt_ws)) res = dist3(p, target);
      }
      uv_out[0] = cf_uv[0];
      uv_out[1] = cf_uv[1];
      residual_out = res;
      pole_kind_out = cf_pole ? std::max(pkind, 1) : pkind;
      if (res <= 1e-9 * std::max(1.0, norm3(target))) return true;
    }
  }

  // 2. Deterministic multi-start coarse grid search over finite search domain.
  constexpr int kGrid = 17;
  struct SeedCand {
    double d2;
    double u;
    double v;
  };
  std::vector<SeedCand> grid;
  grid.reserve(kGrid * kGrid);
  for (int iu = 0; iu < kGrid; ++iu) {
    const double fu = static_cast<double>(iu) / static_cast<double>(kGrid - 1);
    const double u = dom.search_lo[0] + fu * (dom.search_hi[0] - dom.search_lo[0]);
    for (int iv = 0; iv < kGrid; ++iv) {
      const double fv = static_cast<double>(iv) / static_cast<double>(kGrid - 1);
      const double v = dom.search_lo[1] + fv * (dom.search_hi[1] - dom.search_lo[1]);
      const double uv[2] = {u, v};
      double p[3];
      if (!geom.jets(surface_node, uv, 0, p, pt_ws)) continue;
      const double d2 = geometry::squared_distance(p, target);
      if (std::isfinite(d2)) grid.push_back({d2, u, v});
    }
  }
  std::sort(grid.begin(), grid.end(), [](const SeedCand& a, const SeedCand& b) {
    if (a.d2 != b.d2) return a.d2 < b.d2;
    if (a.u != b.u) return a.u < b.u;
    return a.v < b.v;
  });

  const double sep_u = 0.05 * (dom.search_hi[0] - dom.search_lo[0]);
  const double sep_v = 0.05 * (dom.search_hi[1] - dom.search_lo[1]);
  std::vector<SeedCand> seeds;
  for (const SeedCand& c : grid) {
    bool distinct = true;
    for (const SeedCand& s : seeds) {
      if (std::fabs(c.u - s.u) < sep_u && std::fabs(c.v - s.v) < sep_v) {
        distinct = false;
        break;
      }
    }
    if (distinct) {
      seeds.push_back(c);
      if (seeds.size() >= 8) break;
    }
  }

  for (const SeedCand& s : seeds) {
    double cand_uv[2] = {s.u, s.v};
    double res = 0.0;
    int pkind = 0;
    if (!newton_project_point(geom, surface_node, target, dom, cand_uv, res, pkind, pt_ws)) {
      continue;
    }
    if (pkind == 0) {
      krawczyk_refine_projection(geom, surface_node, target, dom, cand_uv, iv_ws, pt_ws);
      double p[3];
      if (geom.jets(surface_node, cand_uv, 0, p, pt_ws)) res = dist3(p, target);
    }
    if (res < residual_out) {
      residual_out = res;
      uv_out[0] = cand_uv[0];
      uv_out[1] = cand_uv[1];
      pole_kind_out = pkind;
    }
  }
  return std::isfinite(residual_out);
}

// Computes duv/dt = I^{-1} [C'.Su, C'.Sv]^T at (t, uv).
bool compute_uv_velocity(const CadGeometry& geom, int32_t curve_node, int32_t surface_node,
                         double t, const double uv[2], double duv_dt[2],
                         EvaluationWorkspace& ws) {
  double cjet[6], sjet[9];
  if (!geom.jets(curve_node, &t, 1, cjet, ws) || !geom.jets(surface_node, uv, 1, sjet, ws)) {
    return false;
  }
  if (detect_pole_kind(sjet) != 0) return false;
  const double* cp = cjet + 3;
  const double* su = sjet + 3;
  const double* sv = sjet + 6;
  const double e = dot3(su, su), f = dot3(su, sv), g = dot3(sv, sv);
  const double det = e * g - f * f;
  if (!(det > 1e-18 * std::max(1.0, e * g))) return false;
  return solve_2x2(e, f, f, g, dot3(cp, su), dot3(cp, sv), duv_dt[0], duv_dt[1]);
}

// Tracks from known (t_prev, uv_prev) to t_next using RK2 predictor + Newton/Krawczyk corrector
// with continuous periodic unwrapping.
bool track_step(const CadGeometry& geom, int32_t curve_node, int32_t surface_node,
                const SurfaceDomainInfo& dom, double t_prev, const double uv_prev[2],
                double t_next, double uv_out[2], double& residual_out, int& pole_kind_out,
                double tol_hint, EvaluationWorkspace& pt_ws, IntervalEvaluationWorkspace& iv_ws) {
  double target[3];
  if (!geom.jets(curve_node, &t_next, 0, target, pt_ws)) return false;

  const double dt = t_next - t_prev;
  double uv_pred[2] = {uv_prev[0], uv_prev[1]};
  double v0[2];
  if (compute_uv_velocity(geom, curve_node, surface_node, t_prev, uv_prev, v0, pt_ws)) {
    double uv_half[2] = {uv_prev[0] + 0.5 * dt * v0[0], uv_prev[1] + 0.5 * dt * v0[1]};
    clamp_nonperiodic(dom, uv_half);
    double vhalf[2];
    if (compute_uv_velocity(geom, curve_node, surface_node, t_prev + 0.5 * dt, uv_half, vhalf,
                            pt_ws)) {
      uv_pred[0] = uv_prev[0] + dt * vhalf[0];
      uv_pred[1] = uv_prev[1] + dt * vhalf[1];
    } else {
      uv_pred[0] = uv_prev[0] + dt * v0[0];
      uv_pred[1] = uv_prev[1] + dt * v0[1];
    }
    clamp_nonperiodic(dom, uv_pred);
  }

  double cand[2] = {uv_pred[0], uv_pred[1]};
  double res = std::numeric_limits<double>::infinity();
  int pkind = 0;
  bool ok = newton_project_point(geom, surface_node, target, dom, cand, res, pkind, pt_ws);
  if (ok && pkind == 0) {
    krawczyk_refine_projection(geom, surface_node, target, dom, cand, iv_ws, pt_ws);
    double p[3];
    if (geom.jets(surface_node, cand, 0, p, pt_ws)) res = dist3(p, target);
  }

  // Fallback to global projection + periodic unwrap if predictor landed in wrong basin.
  const double fallback_thresh = std::max(1e-4, 10.0 * tol_hint);
  if (!ok || res > fallback_thresh) {
    double g_uv[2] = {0.0, 0.0};
    double g_res = std::numeric_limits<double>::infinity();
    int g_pkind = 0;
    if (general_project_point(geom, surface_node, target, dom, g_uv, g_res, g_pkind, pt_ws,
                              iv_ws)) {
      for (int a = 0; a < 2; ++a) {
        if (dom.periods[a] > 0.0) g_uv[a] = unwrap_nearest(g_uv[a], uv_pred[a], dom.periods[a]);
      }
      double polish_res = g_res;
      int polish_pk = g_pkind;
      if (newton_project_point(geom, surface_node, target, dom, g_uv, polish_res, polish_pk,
                               pt_ws)) {
        g_res = polish_res;
        g_pkind = polish_pk;
      }
      if (!ok || g_res + 1e-12 < res) {
        cand[0] = g_uv[0];
        cand[1] = g_uv[1];
        res = g_res;
        pkind = g_pkind;
        ok = true;
      }
    }
  }
  if (!ok) return false;

  // Enforce continuous unwrapping relative to uv_prev (prevents +-period mid-edge jumps).
  for (int a = 0; a < 2; ++a) {
    if (dom.periods[a] > 0.0) {
      cand[a] = unwrap_nearest(cand[a], uv_prev[a], dom.periods[a]);
    }
  }
  uv_out[0] = cand[0];
  uv_out[1] = cand[1];
  residual_out = res;
  pole_kind_out = pkind;
  return true;
}

// Smoothly assigns free azimuth coordinate(s) at pole samples using tiny interior tangent probes
// and linear extrapolation from adjacent interior samples so the p-curve stays smooth at poles.
void assign_pole_azimuths(const CadGeometry& geom, int32_t curve_node, int32_t surface_node,
                          const SurfaceDomainInfo& dom, const std::vector<double>& ts,
                          std::vector<std::array<double, 2>>& uvs,
                          const std::vector<int>& pole_kinds, double tol_hint,
                          EvaluationWorkspace& pt_ws, IntervalEvaluationWorkspace& iv_ws) {
  const std::size_t n = ts.size();
  for (std::size_t k = 0; k < n; ++k) {
    const int pk = pole_kinds[k];
    if (pk != 1 && pk != 2) continue;
    const int free_axis = (pk == 1) ? 0 : 1;

    // Locate nearest non-pole neighbor to determine interior approach direction.
    std::size_t adj = n;
    for (std::size_t d = 1; d < n; ++d) {
      if (k >= d && pole_kinds[k - d] == 0) {
        adj = k - d;
        break;
      }
      if (k + d < n && pole_kinds[k + d] == 0) {
        adj = k + d;
        break;
      }
    }
    if (adj == n) continue;

    // Probe two tiny interior parameters approaching t_k from the side of adj to obtain
    // the exact limiting azimuth even when d(azimuth)/dt != 0 at the pole.
    const double dt_adj = ts[adj] - ts[k];
    const double t1 = ts[k] + 1e-4 * dt_adj;
    const double t2 = ts[k] + 2e-4 * dt_adj;
    double uv2[2] = {0.0, 0.0}, uv1[2] = {0.0, 0.0};
    double r2 = 0.0, r1 = 0.0;
    int pk2 = 0, pk1 = 0;
    bool extrapolated = false;
    if (track_step(geom, curve_node, surface_node, dom, ts[adj], uvs[adj].data(), t2, uv2, r2,
                   pk2, tol_hint, pt_ws, iv_ws) &&
        pk2 == 0 &&
        track_step(geom, curve_node, surface_node, dom, t2, uv2, t1, uv1, r1, pk1, tol_hint,
                   pt_ws, iv_ws) &&
        pk1 == 0) {
      const double lim = 2.0 * uv1[free_axis] - uv2[free_axis];
      if (std::isfinite(lim)) {
        uvs[k][static_cast<std::size_t>(free_axis)] =
            (dom.periods[free_axis] > 0.0)
                ? unwrap_nearest(lim, uvs[adj][static_cast<std::size_t>(free_axis)],
                                 dom.periods[free_axis])
                : lim;
        extrapolated = true;
      }
    }
    if (!extrapolated) {
      uvs[k][static_cast<std::size_t>(free_axis)] = uvs[adj][static_cast<std::size_t>(free_axis)];
    }
  }
}

// --------------------------------------------------- Clamped B-Spline Fitting & Eval

int find_knot_span(int degree, int ctrl_count, const double* knots, double t) noexcept {
  if (t >= knots[ctrl_count]) return ctrl_count - 1;
  if (t <= knots[degree]) return degree;
  const double* it = std::upper_bound(knots + degree, knots + ctrl_count + 1, t);
  const int span = static_cast<int>(it - knots) - 1;
  return std::clamp(span, degree, ctrl_count - 1);
}

void bspline_basis(int degree, int span, const double* knots, double t, double* basis) noexcept {
  double left[8]{}, right[8]{};
  basis[0] = 1.0;
  for (int j = 1; j <= degree; ++j) {
    left[j] = t - knots[span + 1 - j];
    right[j] = knots[span + j] - t;
    double saved = 0.0;
    for (int r = 0; r < j; ++r) {
      const double denom = right[r + 1] + left[j - r];
      const double temp = (denom > 0.0) ? (basis[r] / denom) : 0.0;
      basis[r] = saved + right[r + 1] * temp;
      saved = left[j - r] * temp;
    }
    basis[j] = saved;
  }
}

// Global clamped B-spline interpolation (Piegl & Tiller A9.1 with knot averaging Eq. 9.8).
// Solves banded collocation system with partial pivoting for 2D control points.
bool fit_clamped_bspline_2d(int degree, const std::vector<double>& params,
                            const std::vector<std::array<double, 2>>& pts,
                            std::vector<double>& knots_out, std::vector<double>& ctrl_uv_out) {
  const int n = static_cast<int>(params.size());
  if (n < 2 || static_cast<int>(pts.size()) != n || degree < 1 || degree > 3 || n <= degree) {
    return false;
  }
  const double t0 = params.front();
  const double t1 = params.back();
  if (!(t0 < t1)) return false;

  knots_out.assign(static_cast<std::size_t>(n + degree + 1), 0.0);
  for (int i = 0; i <= degree; ++i) knots_out[static_cast<std::size_t>(i)] = t0;
  for (int j = 1; j <= n - degree - 1; ++j) {
    double sum = 0.0;
    for (int i = j; i < j + degree; ++i) sum += params[static_cast<std::size_t>(i)];
    knots_out[static_cast<std::size_t>(j + degree)] = sum / static_cast<double>(degree);
  }
  for (int i = n; i <= n + degree; ++i) knots_out[static_cast<std::size_t>(i)] = t1;

  // Dense/banded solve: n <= 257 is small, and banded partial pivoting keeps O(n * p^2).
  // For row r and column c in [r - kl, r + kl + ku], (c - r + kl) lies in [0, 2*kl + ku].
  const int kl = degree;
  const int ku = degree;
  const int width = 2 * kl + ku + 1;  // Extra kl superdiagonals for row pivoting.
  const int diag_col = kl;
  std::vector<double> band(static_cast<std::size_t>(n) * static_cast<std::size_t>(width), 0.0);
  std::vector<double> rhs_u(static_cast<std::size_t>(n), 0.0);
  std::vector<double> rhs_v(static_cast<std::size_t>(n), 0.0);

  auto at = [&](int row, int col) -> double& {
    return band[static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
                static_cast<std::size_t>(col - row + diag_col)];
  };

  for (int i = 0; i < n; ++i) {
    const double t = params[static_cast<std::size_t>(i)];
    const int span = find_knot_span(degree, n, knots_out.data(), t);
    double basis[8]{};
    bspline_basis(degree, span, knots_out.data(), t, basis);
    for (int j = 0; j <= degree; ++j) {
      const int col = span - degree + j;
      if (col >= i - kl && col <= i + ku) {
        at(i, col) = basis[j];
      }
    }
    rhs_u[static_cast<std::size_t>(i)] = pts[static_cast<std::size_t>(i)][0];
    rhs_v[static_cast<std::size_t>(i)] = pts[static_cast<std::size_t>(i)][1];
  }

  // Banded Gaussian elimination with partial pivoting.
  for (int k = 0; k < n; ++k) {
    const int max_row = std::min(n - 1, k + kl);
    int piv = k;
    double best = std::fabs(at(k, k));
    for (int r = k + 1; r <= max_row; ++r) {
      const double cand = std::fabs(at(r, k));
      if (cand > best) {
        best = cand;
        piv = r;
      }
    }
    if (!(best > 0.0) || !std::isfinite(best)) return false;
    const int max_col = std::min(n - 1, k + kl + ku);
    if (piv != k) {
      for (int c = k; c <= max_col; ++c) std::swap(at(k, c), at(piv, c));
      std::swap(rhs_u[static_cast<std::size_t>(k)], rhs_u[static_cast<std::size_t>(piv)]);
      std::swap(rhs_v[static_cast<std::size_t>(k)], rhs_v[static_cast<std::size_t>(piv)]);
    }
    const double pivot = at(k, k);
    for (int r = k + 1; r <= max_row; ++r) {
      const double factor = at(r, k) / pivot;
      if (factor == 0.0) continue;
      at(r, k) = 0.0;
      for (int c = k + 1; c <= max_col; ++c) {
        at(r, c) -= factor * at(k, c);
      }
      rhs_u[static_cast<std::size_t>(r)] -= factor * rhs_u[static_cast<std::size_t>(k)];
      rhs_v[static_cast<std::size_t>(r)] -= factor * rhs_v[static_cast<std::size_t>(k)];
    }
  }

  std::vector<double> sol_u(static_cast<std::size_t>(n), 0.0);
  std::vector<double> sol_v(static_cast<std::size_t>(n), 0.0);
  for (int i = n - 1; i >= 0; --i) {
    const int max_col = std::min(n - 1, i + kl + ku);
    double su = rhs_u[static_cast<std::size_t>(i)];
    double sv = rhs_v[static_cast<std::size_t>(i)];
    for (int c = i + 1; c <= max_col; ++c) {
      const double aic = at(i, c);
      su -= aic * sol_u[static_cast<std::size_t>(c)];
      sv -= aic * sol_v[static_cast<std::size_t>(c)];
    }
    const double diag = at(i, i);
    sol_u[static_cast<std::size_t>(i)] = su / diag;
    sol_v[static_cast<std::size_t>(i)] = sv / diag;
    if (!std::isfinite(sol_u[static_cast<std::size_t>(i)]) ||
        !std::isfinite(sol_v[static_cast<std::size_t>(i)])) {
      return false;
    }
  }

  ctrl_uv_out.resize(static_cast<std::size_t>(n) * 2);
  for (int i = 0; i < n; ++i) {
    ctrl_uv_out[static_cast<std::size_t>(i) * 2 + 0] = clean_zero(sol_u[static_cast<std::size_t>(i)]);
    ctrl_uv_out[static_cast<std::size_t>(i) * 2 + 1] = clean_zero(sol_v[static_cast<std::size_t>(i)]);
  }
  return true;
}

// -------------------------------------------- Outward-Rounded Bernstein Certification

struct BezierSpan2D {
  int degree = 0;
  double t_lo = 0.0;
  double t_hi = 0.0;
  Interval b_uv[2][4]{};   // 0th derivative Bézier control points (deg d)
  Interval d1_uv[2][3]{};  // 1st derivative Bézier control points (deg d-1)
  Interval d2_uv[2][2]{};  // 2nd derivative Bézier control points (deg d-2)
};

// Exact Boehm knot insertion in outward-rounded interval arithmetic to extract
// the Bézier polynomial representation of a B-spline span [U[s], U[s+1]].
bool extract_bezier_span_iv(int degree, const std::vector<double>& knots,
                            const std::vector<double>& ctrl_uv, int span, BezierSpan2D& out) {
  const double a = knots[static_cast<std::size_t>(span)];
  const double b = knots[static_cast<std::size_t>(span + 1)];
  if (!(a < b)) return false;

  out = BezierSpan2D{};
  out.degree = degree;
  out.t_lo = a;
  out.t_hi = b;

  // Local active control points Q[0..d] and knots T[1..2d] = knots[span - d + 1 .. span + d].
  Interval q[2][5]{};
  double t[9]{};
  for (int j = 0; j <= degree; ++j) {
    const std::size_t idx = static_cast<std::size_t>(span - degree + j);
    q[0][j] = point(ctrl_uv[idx * 2 + 0]);
    q[1][j] = point(ctrl_uv[idx * 2 + 1]);
  }
  for (int j = 1; j <= 2 * degree; ++j) {
    t[j] = knots[static_cast<std::size_t>(span - degree + j)];
  }

  // Insert left endpoint `a` until T[1] == ... == T[degree] == a.
  int mult_left = 0;
  for (int j = 1; j <= degree; ++j) {
    if (t[j] == a) ++mult_left;
  }
  for (int ins = mult_left; ins < degree; ++ins) {
    Interval r[2][5]{};
    r[0][0] = q[0][0];
    r[1][0] = q[1][0];
    for (int i = 1; i <= degree; ++i) {
      if (t[i] == a) {
        r[0][i] = q[0][i - 1];
        r[1][i] = q[1][i - 1];
      } else {
        const Interval num = subtract(point(a), point(t[i]));
        const Interval den = subtract(point(t[i + degree]), point(t[i]));
        Interval alpha;
        if (!interval_div(num, den, alpha)) return false;
        const Interval one_minus = subtract(point(1.0), alpha);
        for (int c = 0; c < 2; ++c) {
          r[c][i] = add(multiply(alpha, q[c][i]), multiply(one_minus, q[c][i - 1]));
        }
      }
    }
    r[0][degree + 1] = q[0][degree];
    r[1][degree + 1] = q[1][degree];
    // Shift left by 1 to retain span [a, b].
    for (int j = 0; j <= degree; ++j) {
      q[0][j] = r[0][j + 1];
      q[1][j] = r[1][j + 1];
    }
    for (int j = 1; j < degree; ++j) t[j] = t[j + 1];
    t[degree] = a;
  }

  // Insert right endpoint `b` until T[degree + 1] == ... == T[2 * degree] == b.
  int mult_right = 0;
  for (int j = degree + 1; j <= 2 * degree; ++j) {
    if (t[j] == b) ++mult_right;
  }
  for (int ins = mult_right; ins < degree; ++ins) {
    Interval r[2][5]{};
    r[0][0] = q[0][0];
    r[1][0] = q[1][0];
    for (int i = 1; i <= degree; ++i) {
      if (t[i + degree] == b) {
        r[0][i] = q[0][i];
        r[1][i] = q[1][i];
      } else {
        const Interval num = subtract(point(b), point(t[i]));
        const Interval den = subtract(point(t[i + degree]), point(t[i]));
        Interval alpha;
        if (!interval_div(num, den, alpha)) return false;
        const Interval one_minus = subtract(point(1.0), alpha);
        for (int c = 0; c < 2; ++c) {
          r[c][i] = add(multiply(alpha, q[c][i]), multiply(one_minus, q[c][i - 1]));
        }
      }
    }
    // Retain left span [a, b] (keep R[0..degree]).
    for (int j = 0; j <= degree; ++j) {
      q[0][j] = r[0][j];
      q[1][j] = r[1][j];
    }
    for (int j = 2 * degree; j > degree + 1; --j) t[j] = t[j - 1];
    t[degree + 1] = b;
  }

  const Interval len = subtract(point(b), point(a));
  Interval inv_len;
  if (!interval_div(point(1.0), len, inv_len)) return false;

  for (int c = 0; c < 2; ++c) {
    for (int j = 0; j <= degree; ++j) {
      if (!finite(q[c][j])) return false;
      out.b_uv[c][j] = q[c][j];
    }
    const Interval deg_iv = point(static_cast<double>(degree));
    for (int j = 0; j < degree; ++j) {
      out.d1_uv[c][j] = multiply(deg_iv, multiply(subtract(q[c][j + 1], q[c][j]), inv_len));
      if (!finite(out.d1_uv[c][j])) return false;
    }
    if (degree >= 2) {
      const Interval dm1_iv = point(static_cast<double>(degree - 1));
      for (int j = 0; j < degree - 1; ++j) {
        out.d2_uv[c][j] =
            multiply(dm1_iv, multiply(subtract(out.d1_uv[c][j + 1], out.d1_uv[c][j]), inv_len));
        if (!finite(out.d2_uv[c][j])) return false;
      }
    } else {
      out.d2_uv[c][0] = point(0.0);
    }
  }
  return true;
}

// Blossom restriction of a degree-d univariate interval Bernstein polynomial to [alpha, beta].
void restrict_bernstein_iv(const Interval* in, int degree, double alpha, double beta,
                           Interval* out) noexcept {
  if (degree <= 0) {
    out[0] = in[0];
    return;
  }
  for (int k = 0; k <= degree; ++k) {
    Interval work[4];
    for (int i = 0; i <= degree; ++i) work[i] = in[i];
    for (int step = 0; step < degree; ++step) {
      const double s = (step < degree - k) ? alpha : beta;
      const Interval w = point(s);
      const Interval om = subtract(point(1.0), w);
      for (int i = 0; i < degree - step; ++i) {
        work[i] = add(multiply(om, work[i]), multiply(w, work[i + 1]));
      }
    }
    out[k] = work[0];
  }
}

Interval bernstein_hull_iv(const Interval* coeffs, int degree, double alpha, double beta) noexcept {
  Interval restricted[4];
  restrict_bernstein_iv(coeffs, degree, alpha, beta, restricted);
  Interval hull = restricted[0];
  for (int i = 1; i <= degree; ++i) hull = interval_hull(hull, restricted[i]);
  return hull;
}

Interval eval_bernstein_iv(const Interval* coeffs, int degree, const Interval& s) noexcept {
  if (degree <= 0) return coeffs[0];
  Interval work[4];
  for (int i = 0; i <= degree; ++i) work[i] = coeffs[i];
  const Interval om = subtract(point(1.0), s);
  for (int step = 0; step < degree; ++step) {
    for (int i = 0; i < degree - step; ++i) {
      work[i] = add(multiply(om, work[i]), multiply(s, work[i + 1]));
    }
  }
  return work[0];
}

// Determines guaranteed C^k smoothness order (0, 1, or 2) of a CAD surface over [uv_lo, uv_hi].
int surface_smoothness_order(const CadGeometry& geom, int32_t node_idx, const double uv_lo[2],
                             const double uv_hi[2]) {
  const Node& node = geom.node(node_idx);
  switch (node.kind) {
    case PHX_MC_CAD_NODE_TEMPLATE:
      return 2;
    case PHX_MC_CAD_NODE_AFFINE:
      return surface_smoothness_order(geom, static_cast<int32_t>(node.integers[0]), uv_lo, uv_hi);
    case PHX_MC_CAD_NODE_OFFSET_SURFACE: {
      const int base =
          surface_smoothness_order(geom, static_cast<int32_t>(node.integers[0]), uv_lo, uv_hi);
      return std::max(0, base - 1);
    }
    case PHX_MC_CAD_NODE_BSPLINE_SURFACE: {
      const int p = static_cast<int>(node.integers[0]);
      const int q = static_cast<int>(node.integers[1]);
      const int nu = static_cast<int>(node.integers[2]);
      const int nv = static_cast<int>(node.integers[3]);
      const double* uk = node.reals;
      const double* vk = uk + nu + p + 1;
      int order = 2;
      if (uv_lo[0] < uk[p] || uv_hi[0] > uk[nu]) order = std::min(order, 1);
      if (uv_lo[1] < vk[q] || uv_hi[1] > vk[nv]) order = std::min(order, 1);
      auto check_knots = [&](const double* kvec, int deg, int cnt, double lo, double hi) {
        int i = deg + 1;
        while (i < cnt) {
          const double val = kvec[i];
          int j = i + 1;
          while (j < cnt && kvec[j] == val) ++j;
          const int mult = j - i;
          if (val > lo && val < hi) {
            order = std::min(order, std::max(0, deg - mult));
          }
          i = j;
        }
      };
      check_knots(uk, p, nu, uv_lo[0], uv_hi[0]);
      check_knots(vk, q, nv, uv_lo[1], uv_hi[1]);
      return order;
    }
    case PHX_MC_CAD_NODE_TSPLINE_SURFACE:
      return 2;
    case PHX_MC_CAD_NODE_EXTRUSION:
    case PHX_MC_CAD_NODE_RULED:
    case PHX_MC_CAD_NODE_REVOLUTION:
      return 1;
    default:
      return 0;
  }
}

struct GapBound {
  double upper = std::numeric_limits<double>::infinity();
  double lower = 0.0;
  bool valid = false;
};

// Rigorous outward-rounded gap bound on sub-interval [a, b] subseteq [span.t_lo, span.t_hi]:
// combines 0th-order direct enclosure, 1st-order Mean-Value form, and 2nd-order Taylor form
// (gated by certified surface smoothness) over the Bernstein convex hull of p([a, b]).
GapBound bound_span_subinterval(const CadGeometry& geom, int32_t curve_node, int32_t surface_node,
                                const BezierSpan2D& span, double a, double b,
                                IntervalEvaluationWorkspace& iv_ws) {
  GapBound res{};
  const Interval span_len = subtract(point(span.t_hi), point(span.t_lo));
  Interval alpha_iv, beta_iv;
  if (!interval_div(subtract(point(a), point(span.t_lo)), span_len, alpha_iv) ||
      !interval_div(subtract(point(b), point(span.t_lo)), span_len, beta_iv)) {
    return res;
  }
  const double alpha_lo = std::clamp(alpha_iv.lower, 0.0, 1.0);
  const double beta_hi = std::clamp(beta_iv.upper, 0.0, 1.0);
  if (!(alpha_lo <= beta_hi)) return res;

  // Bernstein convex hull of p([a, b]), p'([a, b]), and p''([a, b]).
  Interval uv_hull[2], duv_hull[2], d2uv_hull[2];
  for (int c = 0; c < 2; ++c) {
    uv_hull[c] = bernstein_hull_iv(span.b_uv[c], span.degree, alpha_lo, beta_hi);
    duv_hull[c] = bernstein_hull_iv(span.d1_uv[c], span.degree - 1, alpha_lo, beta_hi);
    d2uv_hull[c] = (span.degree >= 2)
                       ? bernstein_hull_iv(span.d2_uv[c], span.degree - 2, alpha_lo, beta_hi)
                       : point(0.0);
    if (!finite(uv_hull[c]) || !finite(duv_hull[c]) || !finite(d2uv_hull[c])) return res;
  }
  const double uv_lo[2] = {uv_hull[0].lower, uv_hull[1].lower};
  const double uv_hi[2] = {uv_hull[0].upper, uv_hull[1].upper};

  const int max_smooth = surface_smoothness_order(geom, surface_node, uv_lo, uv_hi);

  // Evaluate C_3d and S over [a, b] and uv_hull at highest supported order <= max_smooth.
  double c_lo[9]{}, c_hi[9]{}, s_lo[18]{}, s_hi[18]{};
  int box_order = max_smooth;
  bool box_ok = false;
  while (box_order >= 0) {
    if (eval_interval_jets_tight(geom, curve_node, &a, &b, box_order, c_lo, c_hi, iv_ws) &&
        eval_interval_jets_tight(geom, surface_node, uv_lo, uv_hi, box_order, s_lo, s_hi, iv_ws)) {
      box_ok = true;
      break;
    }
    --box_order;
  }
  if (!box_ok) return res;

  // 0th-order direct enclosure: g([a, b]) in C([a, b]) - S(uv_hull).
  IntervalVector g_enc;
  for (int c = 0; c < 3; ++c) {
    g_enc[static_cast<std::size_t>(c)] =
        subtract(Interval{c_lo[c], c_hi[c]}, Interval{s_lo[c], s_hi[c]});
    if (!finite(g_enc[static_cast<std::size_t>(c)])) return res;
  }

  // Midpoint enclosure g(m) (also provides a certified lower bound on max_{t in [a,b]} ||g(t)||).
  const double m = interval_midpoint({a, b});
  Interval xi_m;
  if (interval_div(subtract(point(m), point(span.t_lo)), span_len, xi_m)) {
    xi_m.lower = std::clamp(xi_m.lower, 0.0, 1.0);
    xi_m.upper = std::clamp(xi_m.upper, 0.0, 1.0);
    const Interval pm_u = eval_bernstein_iv(span.b_uv[0], span.degree, xi_m);
    const Interval pm_v = eval_bernstein_iv(span.b_uv[1], span.degree, xi_m);
    const double pm_lo[2] = {pm_u.lower, pm_v.lower};
    const double pm_hi[2] = {pm_u.upper, pm_v.upper};

    const int mid_req = (box_order >= 2) ? 1 : 0;
    double cm_lo[6]{}, cm_hi[6]{}, sm_lo[9]{}, sm_hi[9]{};
    int mid_order = mid_req;
    bool mid_ok = false;
    while (mid_order >= 0) {
      if (eval_interval_jets_tight(geom, curve_node, &m, &m, mid_order, cm_lo, cm_hi, iv_ws) &&
          eval_interval_jets_tight(geom, surface_node, pm_lo, pm_hi, mid_order, sm_lo, sm_hi,
                                   iv_ws)) {
        mid_ok = true;
        break;
      }
      --mid_order;
    }

    if (mid_ok) {
      IntervalVector g_mid;
      bool mid_fin = true;
      for (int c = 0; c < 3; ++c) {
        g_mid[static_cast<std::size_t>(c)] =
            subtract(Interval{cm_lo[c], cm_hi[c]}, Interval{sm_lo[c], sm_hi[c]});
        if (!finite(g_mid[static_cast<std::size_t>(c)])) mid_fin = false;
      }
      if (mid_fin) {
        res.lower = norm_lower(g_mid);
        const Interval dt = subtract(Interval{a, b}, point(m));

        // 1st-order Mean-Value Form: g(t) = g(m) + g'(xi) * (t - m).
        if (box_order >= 1) {
          for (int c = 0; c < 3; ++c) {
            const Interval cp{c_lo[3 + c], c_hi[3 + c]};
            const Interval su{s_lo[3 + c], s_hi[3 + c]};
            const Interval sv{s_lo[6 + c], s_hi[6 + c]};
            const Interval ds = add(multiply(su, duv_hull[0]), multiply(sv, duv_hull[1]));
            const Interval gp = subtract(cp, ds);
            const Interval mvt = add(g_mid[static_cast<std::size_t>(c)], multiply(gp, dt));
            Interval inter;
            if (finite(mvt) && interval_intersect(g_enc[static_cast<std::size_t>(c)], mvt, inter)) {
              g_enc[static_cast<std::size_t>(c)] = inter;
            }
          }
        }

        // 2nd-order Taylor Form: g(t) = g(m) + g'(m)*(t-m) + 0.5 * g''(xi) * (t-m)^2.
        if (box_order >= 2 && mid_order >= 1) {
          const Interval dpm_u = eval_bernstein_iv(span.d1_uv[0], span.degree - 1, xi_m);
          const Interval dpm_v = eval_bernstein_iv(span.d1_uv[1], span.degree - 1, xi_m);
          const Interval dt2 = interval_sq(dt);
          const Interval half_dt2 = multiply(point(0.5), dt2);
          const Interval u1_sq = interval_sq(duv_hull[0]);
          const Interval v1_sq = interval_sq(duv_hull[1]);
          const Interval two_u1v1 = multiply(point(2.0), multiply(duv_hull[0], duv_hull[1]));
          for (int c = 0; c < 3; ++c) {
            const Interval gpm = subtract(
                Interval{cm_lo[3 + c], cm_hi[3 + c]},
                add(multiply(Interval{sm_lo[3 + c], sm_hi[3 + c]}, dpm_u),
                    multiply(Interval{sm_lo[6 + c], sm_hi[6 + c]}, dpm_v)));
            const Interval su{s_lo[3 + c], s_hi[3 + c]};
            const Interval sv{s_lo[6 + c], s_hi[6 + c]};
            const Interval suu{s_lo[9 + c], s_hi[9 + c]};
            const Interval suv{s_lo[12 + c], s_hi[12 + c]};
            const Interval svv{s_lo[15 + c], s_hi[15 + c]};
            const Interval s_dd =
                add(add(add(multiply(suu, u1_sq), multiply(suv, two_u1v1)),
                        multiply(svv, v1_sq)),
                    add(multiply(su, d2uv_hull[0]), multiply(sv, d2uv_hull[1])));
            const Interval gpp = subtract(Interval{c_lo[6 + c], c_hi[6 + c]}, s_dd);
            const Interval t2_enc =
                add(add(g_mid[static_cast<std::size_t>(c)], multiply(gpm, dt)),
                    multiply(gpp, half_dt2));
            Interval inter;
            if (finite(t2_enc) &&
                interval_intersect(g_enc[static_cast<std::size_t>(c)], t2_enc, inter)) {
              g_enc[static_cast<std::size_t>(c)] = inter;
            }
          }
        }
      }
    }
  }

  res.upper = norm_upper(g_enc);
  res.valid = std::isfinite(res.upper);
  return res;
}

struct SpanCertResult {
  double max_upper = std::numeric_limits<double>::infinity();
  double max_lower = 0.0;
  bool valid = false;
};

// Recursively subdivides a single polynomial span [a0, b0] up to `max_depth` to tighten
// the certified upper bound below `target_tol` (or tighten around a proven excess gap).
SpanCertResult certify_single_span(const CadGeometry& geom, int32_t curve_node,
                                   int32_t surface_node, const BezierSpan2D& span, double a0,
                                   double b0, double target_tol, int32_t max_depth,
                                   IntervalEvaluationWorkspace& iv_ws) {
  struct SubItem {
    double a;
    double b;
    int32_t depth;
  };
  std::vector<SubItem> stack;
  stack.reserve(static_cast<std::size_t>(max_depth) * 2 + 4);
  stack.push_back({a0, b0, 0});

  SpanCertResult out{};
  out.max_upper = 0.0;
  out.max_lower = 0.0;
  out.valid = true;

  while (!stack.empty()) {
    const SubItem cur = stack.back();
    stack.pop_back();
    const GapBound gb =
        bound_span_subinterval(geom, curve_node, surface_node, span, cur.a, cur.b, iv_ws);
    if (!gb.valid) {
      out.valid = false;
      out.max_upper = std::numeric_limits<double>::infinity();
      return out;
    }
    out.max_lower = std::max(out.max_lower, gb.lower);

    // Accept this subinterval if already certified within target_tol, OR if it is already
    // proven above target_tol and tightened to within 5% of its certified lower bound.
    const bool within_tol = (gb.upper <= target_tol);
    const bool proven_exceeded_tight =
        (gb.lower > target_tol) &&
        (gb.upper <= std::max(gb.lower * 1.05, gb.lower + 1e-7));
    if (within_tol || proven_exceeded_tight || cur.depth >= max_depth) {
      out.max_upper = std::max(out.max_upper, gb.upper);
      continue;
    }
    const double mid = interval_midpoint({cur.a, cur.b});
    if (!(mid > cur.a && mid < cur.b)) {
      out.max_upper = std::max(out.max_upper, gb.upper);
      continue;
    }
    stack.push_back({mid, cur.b, cur.depth + 1});
    stack.push_back({cur.a, mid, cur.depth + 1});
  }
  return out;
}

// Whole-domain parallel interval certification across all knot spans (also split at C_3d breaks).
struct WholeDomainCert {
  double max_upper = std::numeric_limits<double>::infinity();
  double max_lower = 0.0;
  bool valid = false;
  std::vector<double> sub_a;
  std::vector<double> sub_b;
  std::vector<SpanCertResult> sub_res;
};

WholeDomainCert certify_pcurve_whole_domain(
    const CadGeometry& geom, int32_t curve_node, int32_t surface_node, int degree,
    const std::vector<double>& knots, const std::vector<double>& ctrl_uv,
    const std::vector<double>& curve_breaks, const double* coeff_lo, const double* coeff_hi,
    int64_t coeff_count, double target_tol, int32_t max_depth, uint32_t parallelism) {
  WholeDomainCert result{};
  const int ctrl_count = static_cast<int>(ctrl_uv.size() / 2);
  if (ctrl_count <= degree) return result;

  // Extract each non-empty knot span and subdivide at any C_3d breakpoints inside it.
  std::vector<BezierSpan2D> spans;
  std::vector<int> task_span_idx;
  for (int s = degree; s < ctrl_count; ++s) {
    const double a = knots[static_cast<std::size_t>(s)];
    const double b = knots[static_cast<std::size_t>(s + 1)];
    if (!(a < b)) continue;
    BezierSpan2D bspan;
    if (!extract_bezier_span_iv(degree, knots, ctrl_uv, s, bspan)) return result;
    const int sid = static_cast<int>(spans.size());
    spans.push_back(bspan);

    std::vector<double> pts{a};
    for (double brk : curve_breaks) {
      if (brk > a && brk < b) pts.push_back(brk);
    }
    pts.push_back(b);
    std::sort(pts.begin(), pts.end());
    pts.erase(std::unique(pts.begin(), pts.end()), pts.end());
    for (std::size_t k = 0; k + 1 < pts.size(); ++k) {
      if (pts[k] < pts[k + 1]) {
        task_span_idx.push_back(sid);
        result.sub_a.push_back(pts[k]);
        result.sub_b.push_back(pts[k + 1]);
      }
    }
  }
  if (task_span_idx.empty()) return result;

  const std::size_t task_count = task_span_idx.size();
  result.sub_res.resize(task_count);
  const uint32_t workers = std::max<uint32_t>(1u, parallelism);
  const std::size_t chunk_size = std::max<std::size_t>(1, task_count / (workers * 4u + 1u));

  const int32_t status = parallel_for(
      task_count, ParallelRequest{chunk_size, workers},
      [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
        const GradualNearestScope mode;
        if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
        IntervalEvaluationWorkspace iv_ws;
        bind_interval_workspace(iv_ws, coeff_lo, coeff_hi, coeff_count);
        for (std::size_t i = begin; i < end; ++i) {
          result.sub_res[i] = certify_single_span(
              geom, curve_node, surface_node,
              spans[static_cast<std::size_t>(task_span_idx[i])], result.sub_a[i], result.sub_b[i],
              target_tol, max_depth, iv_ws);
        }
        return PHX_MC_OK;
      });
  if (status != PHX_MC_OK) return result;

  result.max_upper = 0.0;
  result.max_lower = 0.0;
  result.valid = true;
  for (std::size_t i = 0; i < task_count; ++i) {
    if (!result.sub_res[i].valid) {
      result.valid = false;
      result.max_upper = std::numeric_limits<double>::infinity();
      return result;
    }
    result.max_upper = std::max(result.max_upper, result.sub_res[i].max_upper);
    result.max_lower = std::max(result.max_lower, result.sub_res[i].max_lower);
  }
  return result;
}

// =================================================== Editable B-Rep Topology Healing

struct WorkVertex {
  double pt[3]{0.0, 0.0, 0.0};
  double tol = 1e-9;
  bool alive = true;
  std::vector<int32_t> sources;
};

struct WorkEdge {
  int32_t v0 = -1;
  int32_t v1 = -1;
  int32_t curve_node = -1;
  double t0 = 0.0;
  double t1 = 1.0;
  bool degenerate = false;
  bool has_explicit_bbox = false;
  double bbox_min[3]{0.0, 0.0, 0.0};
  double bbox_max[3]{0.0, 0.0, 0.0};
  bool alive = true;
  // Original endpoint positions (for true Hausdorff edge-gap measurement).
  double orig_p0[3]{0.0, 0.0, 0.0};
  double orig_p1[3]{0.0, 0.0, 0.0};
};

struct WorkCoedge {
  int32_t edge_id = -1;
  int8_t sense = 1;
  int32_t pcurve_node = -1;
  double t0 = 0.0;
  double t1 = 1.0;
  std::vector<std::array<double, 2>> uv_points;
  double periodic_shift[2]{0.0, 0.0};
};

struct WorkLoop {
  bool is_outer = true;
  std::vector<WorkCoedge> coedges;
};

struct WorkFace {
  int32_t surface_node = -1;
  int8_t orientation = 1;
  double periods[2]{0.0, 0.0};
  double uv_domain[4]{0.0, 0.0, 0.0, 0.0};
  bool is_planar = false;
  double plane_normal[3]{0.0, 0.0, 0.0};
  double plane_offset = 0.0;
  bool has_explicit_bbox = false;
  double bbox_min[3]{0.0, 0.0, 0.0};
  double bbox_max[3]{0.0, 0.0, 0.0};
  std::vector<WorkLoop> loops;
  bool alive = true;
};

struct WorkShell {
  std::vector<int32_t> faces;
  std::vector<int8_t> orientations;
  bool is_closed = false;
  int8_t signed_volume_sign = 0;
  double signed_volume = 0.0;
};

struct WorkSolid {
  std::vector<int32_t> shells;
};

struct EditableBrep {
  std::vector<std::array<double, 3>> orig_pts;
  std::vector<WorkVertex> verts;
  std::vector<WorkEdge> edges;
  std::vector<WorkFace> faces;
  std::vector<WorkShell> shells;
  std::vector<WorkSolid> solids;
  brep::OwnedCadNodes cad_nodes;

  void load(const brep::BrepSession& in) {
    const int32_t vc = in.vertex_count();
    orig_pts.resize(static_cast<std::size_t>(vc));
    verts.resize(static_cast<std::size_t>(vc));
    for (int32_t v = 0; v < vc; ++v) {
      const std::size_t vu = static_cast<std::size_t>(v);
      const double* p = in.vertex_point(v);
      orig_pts[vu] = {p[0], p[1], p[2]};
      verts[vu].pt[0] = p[0];
      verts[vu].pt[1] = p[1];
      verts[vu].pt[2] = p[2];
      verts[vu].tol = in.vertex_tolerances()[vu];
      verts[vu].alive = true;
      verts[vu].sources = {v};
    }

    const int32_t ec = in.edge_count();
    edges.resize(static_cast<std::size_t>(ec));
    for (int32_t e = 0; e < ec; ++e) {
      const std::size_t eu = static_cast<std::size_t>(e);
      edges[eu].v0 = in.edge_v0()[eu];
      edges[eu].v1 = in.edge_v1()[eu];
      edges[eu].curve_node = in.edge_curve_node()[eu];
      edges[eu].t0 = in.edge_t0()[eu];
      edges[eu].t1 = in.edge_t1()[eu];
      edges[eu].degenerate = (in.edge_degenerate()[eu] != 0);
      edges[eu].has_explicit_bbox = (edges[eu].curve_node >= 0);
      for (int a = 0; a < 3; ++a) {
        edges[eu].bbox_min[a] = in.edge_bbox_min()[eu * 3 + static_cast<std::size_t>(a)];
        edges[eu].bbox_max[a] = in.edge_bbox_max()[eu * 3 + static_cast<std::size_t>(a)];
        edges[eu].orig_p0[a] = orig_pts[static_cast<std::size_t>(edges[eu].v0)][static_cast<std::size_t>(a)];
        edges[eu].orig_p1[a] = orig_pts[static_cast<std::size_t>(edges[eu].v1)][static_cast<std::size_t>(a)];
      }
      edges[eu].alive = true;
    }

    const int32_t fc = in.face_count();
    faces.resize(static_cast<std::size_t>(fc));
    for (int32_t f = 0; f < fc; ++f) {
      const std::size_t fu = static_cast<std::size_t>(f);
      WorkFace& wf = faces[fu];
      wf.surface_node = in.face_surface_node()[fu];
      wf.orientation = in.face_orientation()[fu];
      wf.periods[0] = in.face_periods()[fu * 2 + 0];
      wf.periods[1] = in.face_periods()[fu * 2 + 1];
      for (int k = 0; k < 4; ++k) {
        wf.uv_domain[k] = in.face_uv_domain()[fu * 4 + static_cast<std::size_t>(k)];
      }
      wf.is_planar = (in.face_is_planar()[fu] != 0);
      for (int a = 0; a < 3; ++a) {
        wf.plane_normal[a] = in.face_plane_normal()[fu * 3 + static_cast<std::size_t>(a)];
        wf.bbox_min[a] = in.face_bbox_min()[fu * 3 + static_cast<std::size_t>(a)];
        wf.bbox_max[a] = in.face_bbox_max()[fu * 3 + static_cast<std::size_t>(a)];
      }
      wf.plane_offset = in.face_plane_offset()[fu];
      wf.has_explicit_bbox = (!wf.is_planar && wf.surface_node >= 0 && std::isfinite(wf.bbox_min[0]));

      const int64_t l_begin = in.face_loop_offset()[fu];
      const int32_t l_count = in.face_loop_count()[fu];
      wf.loops.resize(static_cast<std::size_t>(l_count));
      for (int32_t li = 0; li < l_count; ++li) {
        const std::size_t lu = static_cast<std::size_t>(l_begin + li);
        WorkLoop& wl = wf.loops[static_cast<std::size_t>(li)];
        wl.is_outer = (in.loop_is_outer()[lu] != 0);
        const int64_t c_begin = in.loop_coedge_offset()[lu];
        const int32_t c_count = in.loop_coedge_count()[lu];
        wl.coedges.resize(static_cast<std::size_t>(c_count));
        for (int32_t ci = 0; ci < c_count; ++ci) {
          const std::size_t cu = static_cast<std::size_t>(c_begin + ci);
          WorkCoedge& wc = wl.coedges[static_cast<std::size_t>(ci)];
          wc.edge_id = in.coedge_edge()[cu];
          wc.sense = in.coedge_sense()[cu];
          wc.pcurve_node = in.coedge_pcurve_node()[cu];
          wc.t0 = in.coedge_t0()[cu];
          wc.t1 = in.coedge_t1()[cu];
          wc.periodic_shift[0] = in.coedge_periodic_shift()[cu * 2 + 0];
          wc.periodic_shift[1] = in.coedge_periodic_shift()[cu * 2 + 1];
          const int64_t uv_off = in.coedge_uv_offset()[cu];
          const int32_t uv_cnt = in.coedge_uv_count()[cu];
          wc.uv_points.resize(static_cast<std::size_t>(uv_cnt));
          for (int32_t uvi = 0; uvi < uv_cnt; ++uvi) {
            const std::size_t pos = static_cast<std::size_t>(uv_off + uvi) * 2;
            wc.uv_points[static_cast<std::size_t>(uvi)] = {in.coedge_uv_points()[pos],
                                                           in.coedge_uv_points()[pos + 1]};
          }
        }
      }
      wf.alive = true;
    }

    const int32_t sc = in.shell_count();
    shells.resize(static_cast<std::size_t>(sc));
    for (int32_t s = 0; s < sc; ++s) {
      const std::size_t su = static_cast<std::size_t>(s);
      const int64_t f_off = in.shell_face_offset()[su];
      const int32_t f_cnt = in.shell_face_count()[su];
      shells[su].faces.assign(in.shell_faces().begin() + f_off,
                              in.shell_faces().begin() + f_off + f_cnt);
      shells[su].orientations.assign(in.shell_face_orientations().begin() + f_off,
                                     in.shell_face_orientations().begin() + f_off + f_cnt);
      shells[su].is_closed = (in.shell_is_closed()[su] != 0);
      shells[su].signed_volume_sign = in.shell_signed_volume_sign()[su];
      shells[su].signed_volume = in.shell_signed_volume()[su];
    }

    const int32_t bc = in.solid_count();
    solids.resize(static_cast<std::size_t>(bc));
    for (int32_t b = 0; b < bc; ++b) {
      const std::size_t bu = static_cast<std::size_t>(b);
      const int64_t s_off = in.solid_shell_offset()[bu];
      const int32_t s_cnt = in.solid_shell_count()[bu];
      solids[bu].shells.assign(in.solid_shells().begin() + s_off,
                               in.solid_shells().begin() + s_off + s_cnt);
    }

    cad_nodes = in.cad_nodes();
  }

  // Recomputes planar coedge UVs from current vertex positions to keep planar triangulations valid.
  void refresh_planar_face_uvs() {
    for (WorkFace& f : faces) {
      if (!f.alive || !f.is_planar) continue;
      brep::PlaneFrame frame{};
      if (!brep::make_plane_frame(f.plane_normal, f.plane_offset, frame)) continue;
      double uv_dom[4] = {
          std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
          std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
      };
      bool any = false;
      for (WorkLoop& l : f.loops) {
        for (WorkCoedge& c : l.coedges) {
          const WorkEdge& e = edges[static_cast<std::size_t>(c.edge_id)];
          const int32_t va = (c.sense > 0) ? e.v0 : e.v1;
          const int32_t vb = (c.sense > 0) ? e.v1 : e.v0;
          const auto uva = brep::project_to_plane(frame, verts[static_cast<std::size_t>(va)].pt);
          const auto uvb = brep::project_to_plane(frame, verts[static_cast<std::size_t>(vb)].pt);
          c.uv_points = {uva, uvb};
          uv_dom[0] = std::min({uv_dom[0], uva[0], uvb[0]});
          uv_dom[1] = std::max({uv_dom[1], uva[0], uvb[0]});
          uv_dom[2] = std::min({uv_dom[2], uva[1], uvb[1]});
          uv_dom[3] = std::max({uv_dom[3], uva[1], uvb[1]});
          any = true;
        }
      }
      if (any) {
        for (int k = 0; k < 4; ++k) f.uv_domain[k] = uv_dom[k];
      }
    }
  }

  // Computes proposed merged position (exact midpoint for 2 sources; best of average / bbox center
  // for >= 3 sources) and certified maximum displacement over all original source vertices.
  double propose_merge_position(const std::vector<int32_t>& src_a,
                                const std::vector<int32_t>& src_b, double pos_out[3]) const {
    const std::size_t total = src_a.size() + src_b.size();
    double sum[3] = {0.0, 0.0, 0.0};
    double lo[3] = {std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity()};
    double hi[3] = {-std::numeric_limits<double>::infinity(),
                    -std::numeric_limits<double>::infinity(),
                    -std::numeric_limits<double>::infinity()};
    auto accum = [&](int32_t vid) {
      const auto& p = orig_pts[static_cast<std::size_t>(vid)];
      for (int a = 0; a < 3; ++a) {
        sum[a] += p[static_cast<std::size_t>(a)];
        lo[a] = std::min(lo[a], p[static_cast<std::size_t>(a)]);
        hi[a] = std::max(hi[a], p[static_cast<std::size_t>(a)]);
      }
    };
    for (int32_t v : src_a) accum(v);
    for (int32_t v : src_b) accum(v);

    double m_avg[3], m_box[3];
    for (int a = 0; a < 3; ++a) {
      m_avg[a] = clean_zero(sum[a] / static_cast<double>(total));
      m_box[a] = clean_zero(0.5 * lo[a] + 0.5 * hi[a]);
    }
    auto eval_max = [&](const double cand[3]) {
      double md = 0.0;
      for (int32_t v : src_a) md = std::max(md, dist3_upper(orig_pts[static_cast<std::size_t>(v)].data(), cand));
      for (int32_t v : src_b) md = std::max(md, dist3_upper(orig_pts[static_cast<std::size_t>(v)].data(), cand));
      return md;
    };
    const double d_avg = eval_max(m_avg);
    if (total <= 2) {
      for (int a = 0; a < 3; ++a) pos_out[a] = m_avg[a];
      return d_avg;
    }
    const double d_box = eval_max(m_box);
    if (d_box < d_avg) {
      for (int a = 0; a < 3; ++a) pos_out[a] = m_box[a];
      return d_box;
    }
    for (int a = 0; a < 3; ++a) pos_out[a] = m_avg[a];
    return d_avg;
  }

  // Flips face f's outward orientation cleanly while preserving all BrepSession invariants.
  void flip_face(int32_t f_id) {
    WorkFace& f = faces[static_cast<std::size_t>(f_id)];
    f.orientation = static_cast<int8_t>(-f.orientation);
    for (WorkLoop& l : f.loops) {
      std::reverse(l.coedges.begin(), l.coedges.end());
      for (WorkCoedge& c : l.coedges) {
        c.sense = static_cast<int8_t>(-c.sense);
        std::reverse(c.uv_points.begin(), c.uv_points.end());
      }
    }
  }

  // Merges edge `drop_e` into `keep_e` across all alive faces (flipping sense when reversed).
  void merge_edge_into(int32_t keep_e, int32_t drop_e, bool reversed) {
    if (keep_e == drop_e) return;
    for (WorkFace& f : faces) {
      if (!f.alive) continue;
      for (WorkLoop& l : f.loops) {
        for (WorkCoedge& c : l.coedges) {
          if (c.edge_id == drop_e) {
            c.edge_id = keep_e;
            if (reversed) c.sense = static_cast<int8_t>(-c.sense);
          }
        }
      }
    }
    edges[static_cast<std::size_t>(drop_e)].alive = false;
  }

  // Exports compacted alive topology into a BrepSession. Returns edge ID map (old -> new).
  std::vector<int32_t> export_to(brep::BrepSession& out, bool rebuild_shells,
                                 int32_t parallelism) const {
    out.clear();
    out.cad_nodes() = cad_nodes;

    // Mark vertices and edges referenced by alive faces.
    std::vector<uint8_t> edge_used(edges.size(), 0);
    std::vector<uint8_t> vert_used(verts.size(), 0);
    for (const WorkFace& f : faces) {
      if (!f.alive) continue;
      for (const WorkLoop& l : f.loops) {
        for (const WorkCoedge& c : l.coedges) {
          if (c.edge_id >= 0 && static_cast<std::size_t>(c.edge_id) < edges.size()) {
            const std::size_t eu = static_cast<std::size_t>(c.edge_id);
            edge_used[eu] = 1;
            vert_used[static_cast<std::size_t>(edges[eu].v0)] = 1;
            vert_used[static_cast<std::size_t>(edges[eu].v1)] = 1;
          }
        }
      }
    }

    std::vector<int32_t> vmap(verts.size(), -1);
    for (std::size_t v = 0; v < verts.size(); ++v) {
      if (!verts[v].alive || vert_used[v] == 0) continue;
      vmap[v] = out.add_vertex(verts[v].pt, verts[v].tol);
    }

    std::vector<int32_t> emap(edges.size(), -1);
    for (std::size_t e = 0; e < edges.size(); ++e) {
      if (!edges[e].alive || edge_used[e] == 0) continue;
      const int32_t nv0 = vmap[static_cast<std::size_t>(edges[e].v0)];
      const int32_t nv1 = vmap[static_cast<std::size_t>(edges[e].v1)];
      const double* bmin = edges[e].has_explicit_bbox ? edges[e].bbox_min : nullptr;
      const double* bmax = edges[e].has_explicit_bbox ? edges[e].bbox_max : nullptr;
      emap[e] = out.add_edge(nv0, nv1, edges[e].curve_node, edges[e].t0, edges[e].t1,
                             edges[e].degenerate, bmin, bmax);
    }

    std::vector<int32_t> fmap(faces.size(), -1);
    for (std::size_t f = 0; f < faces.size(); ++f) {
      if (!faces[f].alive) continue;
      const int32_t new_fid = out.face_count();
      fmap[f] = new_fid;
      const int64_t loop_off = static_cast<int64_t>(out.loop_count());
      for (const WorkLoop& l : faces[f].loops) {
        const int64_t coedge_off = static_cast<int64_t>(out.coedge_count());
        for (const WorkCoedge& c : l.coedges) {
          const int32_t ne = emap[static_cast<std::size_t>(c.edge_id)];
          std::vector<double> flat_uv;
          flat_uv.reserve(c.uv_points.size() * 2);
          for (const auto& uv : c.uv_points) {
            flat_uv.push_back(uv[0]);
            flat_uv.push_back(uv[1]);
          }
          out.add_coedge(ne, c.sense, flat_uv.empty() ? nullptr : flat_uv.data(),
                         static_cast<int32_t>(c.uv_points.size()), c.pcurve_node, c.t0, c.t1,
                         c.periodic_shift[0], c.periodic_shift[1]);
        }
        out.add_loop(new_fid, coedge_off, static_cast<int32_t>(l.coedges.size()), l.is_outer);
      }
      const double* fbmin = faces[f].has_explicit_bbox ? faces[f].bbox_min : nullptr;
      const double* fbmax = faces[f].has_explicit_bbox ? faces[f].bbox_max : nullptr;
      out.add_face(faces[f].surface_node, faces[f].orientation, faces[f].periods,
                   faces[f].uv_domain, loop_off, static_cast<int32_t>(faces[f].loops.size()),
                   faces[f].is_planar, faces[f].is_planar ? faces[f].plane_normal : nullptr,
                   faces[f].plane_offset, fbmin, fbmax);
    }

    if (rebuild_shells) {
      out.reconstruct_shells(nullptr, parallelism);
    } else {
      std::vector<int32_t> smap(shells.size(), -1);
      for (std::size_t s = 0; s < shells.size(); ++s) {
        std::vector<int32_t> sf;
        std::vector<int8_t> so;
        for (std::size_t k = 0; k < shells[s].faces.size(); ++k) {
          const int32_t nf = fmap[static_cast<std::size_t>(shells[s].faces[k])];
          if (nf >= 0) {
            sf.push_back(nf);
            so.push_back(shells[s].orientations[k]);
          }
        }
        if (!sf.empty()) {
          smap[s] = out.add_shell(sf.data(), so.data(), static_cast<int32_t>(sf.size()),
                                  shells[s].is_closed, shells[s].signed_volume_sign,
                                  shells[s].signed_volume);
        }
      }
      for (const WorkSolid& b : solids) {
        std::vector<int32_t> bs;
        for (int32_t s : b.shells) {
          const int32_t ns = smap[static_cast<std::size_t>(s)];
          if (ns >= 0) bs.push_back(ns);
        }
        if (!bs.empty()) out.add_solid(bs.data(), static_cast<int32_t>(bs.size()));
      }
      out.commit();
    }
    return emap;
  }
};

struct EdgeUseSummary {
  int32_t total = 0;
  int32_t pos = 0;
  int32_t neg = 0;
};

std::vector<EdgeUseSummary> compute_edge_uses(const EditableBrep& brep) {
  std::vector<EdgeUseSummary> uses(brep.edges.size());
  for (const WorkFace& f : brep.faces) {
    if (!f.alive) continue;
    for (const WorkLoop& l : f.loops) {
      for (const WorkCoedge& c : l.coedges) {
        if (c.edge_id < 0 || static_cast<std::size_t>(c.edge_id) >= brep.edges.size()) continue;
        EdgeUseSummary& u = uses[static_cast<std::size_t>(c.edge_id)];
        ++u.total;
        if (c.sense > 0) {
          ++u.pos;
        } else {
          ++u.neg;
        }
      }
    }
  }
  return uses;
}

void compute_vertex_displacements(const EditableBrep& brep, HealingReport& report) {
  report.vertex_displacements.clear();
  report.max_vertex_displacement = 0.0;
  const std::size_t nv = brep.orig_pts.size();
  std::vector<double> disp(nv, 0.0);
  for (const WorkVertex& wv : brep.verts) {
    if (!wv.alive) continue;
    for (int32_t orig_id : wv.sources) {
      const double d =
          dist3_upper(brep.orig_pts[static_cast<std::size_t>(orig_id)].data(), wv.pt);
      disp[static_cast<std::size_t>(orig_id)] = d;
      report.max_vertex_displacement = std::max(report.max_vertex_displacement, d);
    }
  }
  for (std::size_t i = 0; i < nv; ++i) {
    if (disp[i] > 0.0) {
      report.vertex_displacements.push_back({static_cast<int32_t>(i), disp[i]});
    }
  }
}

// Certified Hausdorff distance bound between two 3D edges (line segments or CAD curves).
// Returns outward-rounded upper bound on max_s ||C_a(s) - C_b(s)|| (using the best alignment).
double certified_edge_hausdorff_gap(const EditableBrep& brep, const CadGeometry* cad_geom,
                                    const double* coeff_lo, const double* coeff_hi,
                                    int64_t coeff_count, int32_t ea_id, int32_t eb_id,
                                    bool reversed) {
  const WorkEdge& ea = brep.edges[static_cast<std::size_t>(ea_id)];
  const WorkEdge& eb = brep.edges[static_cast<std::size_t>(eb_id)];
  const double* a0 = ea.orig_p0;
  const double* a1 = ea.orig_p1;
  const double* b0 = reversed ? eb.orig_p1 : eb.orig_p0;
  const double* b1 = reversed ? eb.orig_p0 : eb.orig_p1;

  // Straight line segments: ||(1-s)(a0-b0) + s(a1-b1)|| is convex in s, so max occurs at endpoints.
  if (cad_geom == nullptr || ea.curve_node < 0 || eb.curve_node < 0) {
    return std::max(dist3_upper(a0, b0), dist3_upper(a1, b1));
  }

  IntervalEvaluationWorkspace iv_ws;
  bind_interval_workspace(iv_ws, coeff_lo, coeff_hi, coeff_count);
  constexpr int kSteps = 16;
  double worst = 0.0;
  for (int i = 0; i < kSteps; ++i) {
    const double s0 = static_cast<double>(i) / static_cast<double>(kSteps);
    const double s1 = static_cast<double>(i + 1) / static_cast<double>(kSteps);
    const double ta_lo = ea.t0 + s0 * (ea.t1 - ea.t0);
    const double ta_hi = ea.t0 + s1 * (ea.t1 - ea.t0);
    const double tb_s0 = reversed ? (1.0 - s1) : s0;
    const double tb_s1 = reversed ? (1.0 - s0) : s1;
    const double tb_lo = eb.t0 + tb_s0 * (eb.t1 - eb.t0);
    const double tb_hi = eb.t0 + tb_s1 * (eb.t1 - eb.t0);
    const double alo = std::min(ta_lo, ta_hi), ahi = std::max(ta_lo, ta_hi);
    const double blo = std::min(tb_lo, tb_hi), bhi = std::max(tb_lo, tb_hi);
    double ca_lo[6]{}, ca_hi[6]{}, cb_lo[6]{}, cb_hi[6]{};
    if (!eval_interval_jets_tight(*cad_geom, ea.curve_node, &alo, &ahi, 1, ca_lo, ca_hi, iv_ws) ||
        !eval_interval_jets_tight(*cad_geom, eb.curve_node, &blo, &bhi, 1, cb_lo, cb_hi, iv_ws)) {
      return std::numeric_limits<double>::infinity();
    }
    IntervalVector diff;
    for (int c = 0; c < 3; ++c) {
      diff[static_cast<std::size_t>(c)] =
          subtract(Interval{ca_lo[c], ca_hi[c]}, Interval{cb_lo[c], cb_hi[c]});
    }
    // Tighten via 1st-order MVT at subinterval midpoint.
    const double am = interval_midpoint({alo, ahi});
    const double bm = interval_midpoint({blo, bhi});
    double cam_lo[3]{}, cam_hi[3]{}, cbm_lo[3]{}, cbm_hi[3]{};
    if (eval_interval_jets_tight(*cad_geom, ea.curve_node, &am, &am, 0, cam_lo, cam_hi, iv_ws) &&
        eval_interval_jets_tight(*cad_geom, eb.curve_node, &bm, &bm, 0, cbm_lo, cbm_hi, iv_ws)) {
      const double ds = 0.5 * (s1 - s0);
      const Interval dsi{-ds, ds};
      const Interval scale_a = point(ea.t1 - ea.t0);
      const Interval scale_b = point(reversed ? -(eb.t1 - eb.t0) : (eb.t1 - eb.t0));
      for (int c = 0; c < 3; ++c) {
        const Interval gmid =
            subtract(Interval{cam_lo[c], cam_hi[c]}, Interval{cbm_lo[c], cbm_hi[c]});
        const Interval gder =
            subtract(multiply(Interval{ca_lo[3 + c], ca_hi[3 + c]}, scale_a),
                     multiply(Interval{cb_lo[3 + c], cb_hi[3 + c]}, scale_b));
        const Interval mvt = add(gmid, multiply(gder, dsi));
        Interval inter;
        if (finite(mvt) && interval_intersect(diff[static_cast<std::size_t>(c)], mvt, inter)) {
          diff[static_cast<std::size_t>(c)] = inter;
        }
      }
    }
    worst = std::max(worst, norm_upper(diff));
  }
  return worst;
}

// --------------------------------------------------- Pass 1: Stitch Gaps

void run_stitch_gapped_topology(EditableBrep& brep, const HealingOptions& opts,
                                HealingReport& report) {
  const double tol = opts.max_healing_tolerance;
  const int32_t workers = std::max<int32_t>(1, opts.parallelism);

  // Step 1a: Find all boundary vertices (endpoints of open edges) and cluster within tol via BVH.
  auto uses = compute_edge_uses(brep);
  std::vector<uint8_t> is_bvert(brep.verts.size(), 0);
  for (std::size_t e = 0; e < brep.edges.size(); ++e) {
    if (!brep.edges[e].alive || brep.edges[e].degenerate || brep.edges[e].v0 == brep.edges[e].v1) {
      continue;
    }
    if (uses[e].total == 1) {
      is_bvert[static_cast<std::size_t>(brep.edges[e].v0)] = 1;
      is_bvert[static_cast<std::size_t>(brep.edges[e].v1)] = 1;
    }
  }
  std::vector<int32_t> bverts;
  for (std::size_t v = 0; v < brep.verts.size(); ++v) {
    if (brep.verts[v].alive && is_bvert[v] != 0) bverts.push_back(static_cast<int32_t>(v));
  }

  if (bverts.size() >= 2) {
    std::vector<double> vmin(bverts.size() * 3), vmax(bverts.size() * 3);
    for (std::size_t i = 0; i < bverts.size(); ++i) {
      const double* p = brep.verts[static_cast<std::size_t>(bverts[i])].pt;
      for (int a = 0; a < 3; ++a) {
        vmin[i * 3 + static_cast<std::size_t>(a)] = p[a];
        vmax[i * 3 + static_cast<std::size_t>(a)] = p[a];
      }
    }
    brep::FlatBvh3D vbvh;
    if (vbvh.build(static_cast<int64_t>(bverts.size()), vmin.data(), vmax.data()) == PHX_MC_OK) {
      const auto raw_pairs = vbvh.self_overlap_pairs(tol, workers);

      struct VertPair {
        double dist;
        int32_t va;
        int32_t vb;
      };
      std::vector<VertPair> cands;
      cands.reserve(raw_pairs.size());
      for (const brep::FacePair& fp : raw_pairs) {
        const int32_t va = bverts[static_cast<std::size_t>(fp.a)];
        const int32_t vb = bverts[static_cast<std::size_t>(fp.b)];
        const double d = dist3_upper(brep.verts[static_cast<std::size_t>(va)].pt,
                                     brep.verts[static_cast<std::size_t>(vb)].pt);
        if (d <= tol) {
          cands.push_back({d, std::min(va, vb), std::max(va, vb)});
        }
      }
      std::sort(cands.begin(), cands.end(), [](const VertPair& x, const VertPair& y) {
        if (x.dist != y.dist) return x.dist < y.dist;
        if (x.va != y.va) return x.va < y.va;
        return x.vb < y.vb;
      });

      // Avoid merging two distinct endpoints of the same edge unless its length <= tol.
      std::vector<uint64_t> long_edge_keys;
      for (const WorkEdge& e : brep.edges) {
        if (!e.alive || e.degenerate || e.v0 == e.v1) continue;
        if (dist3_upper(brep.verts[static_cast<std::size_t>(e.v0)].pt,
                        brep.verts[static_cast<std::size_t>(e.v1)].pt) > tol) {
          long_edge_keys.push_back(topology::undirected_edge(e.v0, e.v1));
        }
      }
      std::sort(long_edge_keys.begin(), long_edge_keys.end());
      long_edge_keys.erase(std::unique(long_edge_keys.begin(), long_edge_keys.end()),
                           long_edge_keys.end());

      std::vector<int32_t> parent(brep.verts.size());
      std::iota(parent.begin(), parent.end(), 0);
      std::vector<std::vector<int32_t>> cluster_src(brep.verts.size());
      std::vector<std::array<double, 3>> cluster_pos(brep.verts.size());
      for (std::size_t v = 0; v < brep.verts.size(); ++v) {
        cluster_src[v] = brep.verts[v].sources;
        cluster_pos[v] = {brep.verts[v].pt[0], brep.verts[v].pt[1], brep.verts[v].pt[2]};
      }

      for (const VertPair& vp : cands) {
        int32_t ra = topology::find_root(parent, vp.va);
        int32_t rb = topology::find_root(parent, vp.vb);
        if (ra == rb) continue;
        if (ra > rb) std::swap(ra, rb);
        const uint64_t ek = topology::undirected_edge(vp.va, vp.vb);
        if (std::binary_search(long_edge_keys.begin(), long_edge_keys.end(), ek)) continue;

        double merged_pos[3];
        const double max_d = brep.propose_merge_position(
            cluster_src[static_cast<std::size_t>(ra)], cluster_src[static_cast<std::size_t>(rb)],
            merged_pos);
        if (max_d > tol) continue;

        parent[static_cast<std::size_t>(rb)] = ra;
        auto& sa = cluster_src[static_cast<std::size_t>(ra)];
        auto& sb = cluster_src[static_cast<std::size_t>(rb)];
        sa.insert(sa.end(), sb.begin(), sb.end());
        sb.clear();
        cluster_pos[static_cast<std::size_t>(ra)] = {merged_pos[0], merged_pos[1], merged_pos[2]};
      }

      // Commit merged clusters into EditableBrep.
      for (std::size_t v = 0; v < brep.verts.size(); ++v) {
        if (!brep.verts[v].alive) continue;
        const int32_t r = topology::find_root(parent, static_cast<int32_t>(v));
        if (r == static_cast<int32_t>(v)) {
          if (cluster_src[v].size() > brep.verts[v].sources.size()) {
            brep.verts[v].sources = cluster_src[v];
            for (int a = 0; a < 3; ++a) brep.verts[v].pt[a] = cluster_pos[v][static_cast<std::size_t>(a)];
            brep.verts[v].tol = std::max(brep.verts[v].tol, tol);
          }
        } else {
          brep.verts[v].alive = false;
          brep.verts[v].sources.clear();
          ++report.vertices_merged;
        }
      }
      for (WorkEdge& e : brep.edges) {
        if (!e.alive) continue;
        e.v0 = topology::find_root(parent, e.v0);
        e.v1 = topology::find_root(parent, e.v1);
      }
    }
  }

  // Step 1b: Pair open edges into manifold twin edges with certified Hausdorff edge gap bound.
  uses = compute_edge_uses(brep);
  std::vector<int32_t> open_edges;
  for (std::size_t e = 0; e < brep.edges.size(); ++e) {
    if (!brep.edges[e].alive || brep.edges[e].degenerate || brep.edges[e].v0 == brep.edges[e].v1) {
      continue;
    }
    if (uses[e].total == 1) open_edges.push_back(static_cast<int32_t>(e));
  }

  if (open_edges.size() >= 2) {
    std::vector<double> emin(open_edges.size() * 3), emax(open_edges.size() * 3);
    for (std::size_t i = 0; i < open_edges.size(); ++i) {
      const WorkEdge& e = brep.edges[static_cast<std::size_t>(open_edges[i])];
      const double* p0 = brep.verts[static_cast<std::size_t>(e.v0)].pt;
      const double* p1 = brep.verts[static_cast<std::size_t>(e.v1)].pt;
      for (int a = 0; a < 3; ++a) {
        double lo = std::min(p0[a], p1[a]);
        double hi = std::max(p0[a], p1[a]);
        if (e.has_explicit_bbox) {
          lo = std::min(lo, e.bbox_min[a]);
          hi = std::max(hi, e.bbox_max[a]);
        }
        emin[i * 3 + static_cast<std::size_t>(a)] = lo;
        emax[i * 3 + static_cast<std::size_t>(a)] = hi;
      }
    }

    brep::FlatBvh3D ebvh;
    if (ebvh.build(static_cast<int64_t>(open_edges.size()), emin.data(), emax.data()) == PHX_MC_OK) {
      const auto raw_pairs = ebvh.self_overlap_pairs(tol, workers);

      // Optional CAD geometry binding for curved edge Hausdorff certification.
      CadGeometry cad_geom;
      const CadGeometry* cad_ptr = nullptr;
      std::vector<int64_t> dummy_zero{0};
      if (brep.cad_nodes.node_count() > 0) {
        phx_mc_cad_model m{};
        m.node_count = brep.cad_nodes.node_count();
        m.node_kinds = brep.cad_nodes.node_kinds.data();
        m.node_integer_offsets = brep.cad_nodes.node_integer_offsets.data();
        m.node_integers =
            brep.cad_nodes.node_integers.empty() ? nullptr : brep.cad_nodes.node_integers.data();
        m.node_real_offsets = brep.cad_nodes.node_real_offsets.data();
        m.node_reals =
            brep.cad_nodes.node_reals.empty() ? nullptr : brep.cad_nodes.node_reals.data();
        m.loop_use_offsets = dummy_zero.data();
        m.region_surface_offsets = dummy_zero.data();
        if (cad_geom.bind(m) == PHX_MC_OK) cad_ptr = &cad_geom;
      }

      struct EdgeCand {
        double gap = std::numeric_limits<double>::infinity();
        double edge_disp = 0.0;
        int32_t ea = -1;
        int32_t eb = -1;
        bool reversed = false;
        bool valid = false;
      };
      std::vector<EdgeCand> evals(raw_pairs.size());
      const std::size_t n_pairs = raw_pairs.size();
      const uint32_t uworkers = static_cast<uint32_t>(workers);
      const std::size_t chunk_size = std::max<std::size_t>(1, n_pairs / (uworkers * 4u + 1u));

      parallel_for(
          n_pairs, ParallelRequest{chunk_size, uworkers},
          [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
            const GradualNearestScope mode;
            if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
            for (std::size_t i = begin; i < end; ++i) {
              const int32_t ea_id = open_edges[static_cast<std::size_t>(raw_pairs[i].a)];
              const int32_t eb_id = open_edges[static_cast<std::size_t>(raw_pairs[i].b)];
              const WorkEdge& ea = brep.edges[static_cast<std::size_t>(ea_id)];
              const WorkEdge& eb = brep.edges[static_cast<std::size_t>(eb_id)];
              bool matched = false;
              bool rev = false;
              if (ea.v0 == eb.v0 && ea.v1 == eb.v1) {
                matched = true;
                rev = false;
              } else if (ea.v0 == eb.v1 && ea.v1 == eb.v0) {
                matched = true;
                rev = true;
              }
              if (!matched) continue;
              const double h_gap = certified_edge_hausdorff_gap(
                  brep, cad_ptr,
                  brep.cad_nodes.node_reals.empty() ? nullptr : brep.cad_nodes.node_reals.data(),
                  brep.cad_nodes.node_reals.empty() ? nullptr : brep.cad_nodes.node_reals.data(),
                  static_cast<int64_t>(brep.cad_nodes.node_reals.size()), ea_id, eb_id, rev);
              if (h_gap <= tol) {
                const double disp_a =
                    std::max(dist3_upper(ea.orig_p0, brep.verts[static_cast<std::size_t>(ea.v0)].pt),
                             dist3_upper(ea.orig_p1, brep.verts[static_cast<std::size_t>(ea.v1)].pt));
                const double disp_b =
                    std::max(dist3_upper(eb.orig_p0, brep.verts[static_cast<std::size_t>(eb.v0)].pt),
                             dist3_upper(eb.orig_p1, brep.verts[static_cast<std::size_t>(eb.v1)].pt));
                evals[i] = {h_gap, std::max({disp_a, disp_b, 0.5 * h_gap}),
                            std::min(ea_id, eb_id), std::max(ea_id, eb_id), rev, true};
              }
            }
            return PHX_MC_OK;
          });

      std::vector<EdgeCand> valid_cands;
      valid_cands.reserve(evals.size());
      for (const EdgeCand& c : evals) {
        if (c.valid) valid_cands.push_back(c);
      }
      std::sort(valid_cands.begin(), valid_cands.end(),
                [](const EdgeCand& x, const EdgeCand& y) {
                  if (x.gap != y.gap) return x.gap < y.gap;
                  if (x.ea != y.ea) return x.ea < y.ea;
                  return x.eb < y.eb;
                });

      std::vector<uint8_t> paired(brep.edges.size(), 0);
      for (const EdgeCand& c : valid_cands) {
        if (paired[static_cast<std::size_t>(c.ea)] != 0 ||
            paired[static_cast<std::size_t>(c.eb)] != 0) {
          continue;
        }
        brep.merge_edge_into(c.ea, c.eb, c.reversed);
        paired[static_cast<std::size_t>(c.ea)] = 1;
        paired[static_cast<std::size_t>(c.eb)] = 1;
        ++report.edges_stitched;
        report.max_edge_displacement = std::max(report.max_edge_displacement, c.edge_disp);
      }
    }
  }

  brep.refresh_planar_face_uvs();
}

// --------------------------------------------------- Pass 2: Micro-Edge Collapse

// Collapses edge `e_id` (merging v0 and v1 to midpoint M) if topological link condition and
// displacement budget hold cleanly without creating non-manifold edges.
bool try_collapse_edge(EditableBrep& brep, int32_t e_id, double max_tol, HealingReport& report) {
  const WorkEdge& edge = brep.edges[static_cast<std::size_t>(e_id)];
  if (!edge.alive || edge.degenerate || edge.v0 == edge.v1) return false;
  const int32_t u = std::min(edge.v0, edge.v1);
  const int32_t v = std::max(edge.v0, edge.v1);
  if (!brep.verts[static_cast<std::size_t>(u)].alive ||
      !brep.verts[static_cast<std::size_t>(v)].alive) {
    return false;
  }
  const double len = dist3_upper(brep.verts[static_cast<std::size_t>(u)].pt,
                                 brep.verts[static_cast<std::size_t>(v)].pt);
  if (0.5 * len > max_tol) return false;

  double merged_pos[3];
  const double max_d = brep.propose_merge_position(
      brep.verts[static_cast<std::size_t>(u)].sources,
      brep.verts[static_cast<std::size_t>(v)].sources, merged_pos);
  if (max_d > max_tol) return false;

  // Inspect every loop containing e_id.
  struct TriCollapse {
    int32_t face_id = -1;
    int32_t e_keep = -1;
    int32_t e_drop = -1;
    bool reversed = false;
  };
  std::vector<TriCollapse> tri_collapses;
  std::vector<int32_t> collapsed_faces;

  auto uses = compute_edge_uses(brep);

  for (std::size_t fi = 0; fi < brep.faces.size(); ++fi) {
    const WorkFace& f = brep.faces[fi];
    if (!f.alive) continue;
    for (std::size_t li = 0; li < f.loops.size(); ++li) {
      const WorkLoop& l = f.loops[li];
      int count_in_loop = 0;
      for (const WorkCoedge& c : l.coedges) {
        if (c.edge_id == e_id) ++count_in_loop;
      }
      if (count_in_loop == 0) continue;
      if (count_in_loop > 1) return false;  // Seam self-use: refuse collapse.
      if (l.coedges.size() <= 2) return false;
      if (l.coedges.size() == 3) {
        if (!l.is_outer) return false;  // Do not destroy an entire face for a hole loop.
        // Identify the two remaining edges (e_u incident to u, e_v incident to v).
        int32_t other[2] = {-1, -1};
        int oi = 0;
        for (const WorkCoedge& c : l.coedges) {
          if (c.edge_id != e_id && oi < 2) {
            other[oi++] = c.edge_id;
          }
        }
        if (oi != 2 || other[0] == other[1]) return false;
        const int32_t ek = std::min(other[0], other[1]);
        const int32_t ed = std::max(other[0], other[1]);
        // External uses on ek and ed outside this collapsing triangle must sum to <= 2.
        const int32_t ext_uses = (uses[static_cast<std::size_t>(ek)].total - 1) +
                                 (uses[static_cast<std::size_t>(ed)].total - 1);
        if (ext_uses > 2) return false;
        // Determine whether ed runs opposite to ek once u and v merge.
        // In the 3-edge loop of this face, other[0] and other[1] traverse u->w and w->v
        // (opposite to each other after u==v), so after mapping v->u, ek and ed are aligned
        // iff other_sense[0] != other_sense[1]? Let's compute directly from endpoints!
        const WorkEdge& wek = brep.edges[static_cast<std::size_t>(ek)];
        const WorkEdge& wed = brep.edges[static_cast<std::size_t>(ed)];
        const int32_t ek_v0 = (wek.v0 == v) ? u : wek.v0;
        const int32_t ek_v1 = (wek.v1 == v) ? u : wek.v1;
        const int32_t ed_v0 = (wed.v0 == v) ? u : wed.v0;
        const int32_t ed_v1 = (wed.v1 == v) ? u : wed.v1;
        bool rev = false;
        if (ek_v0 == ed_v0 && ek_v1 == ed_v1) {
          rev = false;
        } else if (ek_v0 == ed_v1 && ek_v1 == ed_v0) {
          rev = true;
        } else {
          return false;
        }
        tri_collapses.push_back({static_cast<int32_t>(fi), ek, ed, rev});
        collapsed_faces.push_back(static_cast<int32_t>(fi));
      }
    }
  }

  // Link condition check: no OTHER pair of distinct edges (u, w) and (v, w) may collide
  // into a non-manifold edge once v is remapped to u.
  std::vector<int32_t> u_nbrs, v_nbrs;
  for (std::size_t ei = 0; ei < brep.edges.size(); ++ei) {
    if (!brep.edges[ei].alive || static_cast<int32_t>(ei) == e_id) continue;
    const WorkEdge& we = brep.edges[ei];
    if (we.v0 == u && we.v1 != v) u_nbrs.push_back(we.v1);
    if (we.v1 == u && we.v0 != v) u_nbrs.push_back(we.v0);
    if (we.v0 == v && we.v1 != u) v_nbrs.push_back(we.v1);
    if (we.v1 == v && we.v0 != u) v_nbrs.push_back(we.v0);
  }
  std::sort(u_nbrs.begin(), u_nbrs.end());
  u_nbrs.erase(std::unique(u_nbrs.begin(), u_nbrs.end()), u_nbrs.end());
  std::sort(v_nbrs.begin(), v_nbrs.end());
  v_nbrs.erase(std::unique(v_nbrs.begin(), v_nbrs.end()), v_nbrs.end());
  for (int32_t w : u_nbrs) {
    if (!std::binary_search(v_nbrs.begin(), v_nbrs.end(), w)) continue;
    // w is a common neighbor of u and v: must be explained by a collapsing triangle.
    bool explained = false;
    for (const TriCollapse& tc : tri_collapses) {
      const WorkEdge& we = brep.edges[static_cast<std::size_t>(tc.e_keep)];
      if (we.v0 == w || we.v1 == w) {
        explained = true;
        break;
      }
    }
    if (!explained) return false;
  }

  // Execute collapse cleanly.
  WorkVertex& wu = brep.verts[static_cast<std::size_t>(u)];
  WorkVertex& wv = brep.verts[static_cast<std::size_t>(v)];
  for (int a = 0; a < 3; ++a) wu.pt[a] = merged_pos[a];
  wu.sources.insert(wu.sources.end(), wv.sources.begin(), wv.sources.end());
  wu.tol = std::max(wu.tol, max_tol);
  wv.sources.clear();
  wv.alive = false;

  // Kill collapsed 3-edge faces and stitch their twin edges.
  for (const TriCollapse& tc : tri_collapses) {
    brep.faces[static_cast<std::size_t>(tc.face_id)].alive = false;
  }
  for (const TriCollapse& tc : tri_collapses) {
    brep.merge_edge_into(tc.e_keep, tc.e_drop, tc.reversed);
  }

  // Remove e_id from surviving loops with >= 4 coedges.
  for (WorkFace& f : brep.faces) {
    if (!f.alive) continue;
    for (WorkLoop& l : f.loops) {
      l.coedges.erase(
          std::remove_if(l.coedges.begin(), l.coedges.end(),
                         [e_id](const WorkCoedge& c) { return c.edge_id == e_id; }),
          l.coedges.end());
    }
  }

  // Remap vertex v -> u on all surviving edges and retire e_id.
  for (WorkEdge& we : brep.edges) {
    if (!we.alive) continue;
    if (we.v0 == v) we.v0 = u;
    if (we.v1 == v) we.v1 = u;
  }
  brep.edges[static_cast<std::size_t>(e_id)].alive = false;
  ++report.vertices_merged;
  ++report.micro_edges_collapsed;
  return true;
}

void run_collapse_micro_edges(EditableBrep& brep, const HealingOptions& opts,
                              HealingReport& report) {
  if (!(opts.min_edge_length > 0.0)) return;
  const double max_tol = opts.max_healing_tolerance;

  bool progress = true;
  while (progress) {
    progress = false;
    struct MicroCand {
      double len;
      int32_t eid;
    };
    std::vector<MicroCand> cands;
    for (std::size_t e = 0; e < brep.edges.size(); ++e) {
      const WorkEdge& we = brep.edges[e];
      if (!we.alive || we.degenerate || we.v0 == we.v1) continue;
      const double len = dist3_upper(brep.verts[static_cast<std::size_t>(we.v0)].pt,
                                     brep.verts[static_cast<std::size_t>(we.v1)].pt);
      if (len < opts.min_edge_length && 0.5 * len <= max_tol) {
        cands.push_back({len, static_cast<int32_t>(e)});
      }
    }
    std::sort(cands.begin(), cands.end(), [](const MicroCand& a, const MicroCand& b) {
      if (a.len != b.len) return a.len < b.len;
      return a.eid < b.eid;
    });
    for (const MicroCand& c : cands) {
      if (try_collapse_edge(brep, c.eid, max_tol, report)) {
        progress = true;
        break;  // Re-evaluate sorted lengths after topology update.
      }
    }
  }
  brep.refresh_planar_face_uvs();
}

// --------------------------------------------------- Pass 3: Sliver-Face Removal

double compute_face_max_width(const EditableBrep& brep, int32_t f_id) {
  const WorkFace& f = brep.faces[static_cast<std::size_t>(f_id)];
  if (!f.alive || f.loops.size() != 1 || !f.loops[0].is_outer) {
    return std::numeric_limits<double>::infinity();
  }
  // Guard: non-planar curved faces with CAD surface nodes are not planar slivers.
  if (!f.is_planar && f.surface_node >= 0) {
    return std::numeric_limits<double>::infinity();
  }
  const WorkLoop& l = f.loops[0];
  const std::size_t m = l.coedges.size();
  if (m < 2) return 0.0;

  std::vector<const double*> pts(m);
  for (std::size_t i = 0; i < m; ++i) {
    const WorkEdge& e = brep.edges[static_cast<std::size_t>(l.coedges[i].edge_id)];
    const int32_t v = (l.coedges[i].sense > 0) ? e.v0 : e.v1;
    pts[i] = brep.verts[static_cast<std::size_t>(v)].pt;
  }

  // Find longest edge direction and overall diameter direction.
  double best_edge_len = -1.0;
  double edge_dir[3] = {1.0, 0.0, 0.0};
  double edge_origin[3] = {pts[0][0], pts[0][1], pts[0][2]};
  for (std::size_t i = 0; i < m; ++i) {
    const double* a = pts[i];
    const double* b = pts[(i + 1) % m];
    const double len = dist3(a, b);
    if (len > best_edge_len) {
      best_edge_len = len;
      if (len > 0.0) {
        for (int c = 0; c < 3; ++c) {
          edge_dir[c] = (b[c] - a[c]) / len;
          edge_origin[c] = a[c];
        }
      }
    }
  }
  if (!(best_edge_len > 0.0)) return 0.0;

  // Compute maximum transverse distance between projected points orthogonal to edge_dir.
  std::vector<std::array<double, 3>> perp(m);
  for (std::size_t i = 0; i < m; ++i) {
    const double rel[3] = {pts[i][0] - edge_origin[0], pts[i][1] - edge_origin[1],
                           pts[i][2] - edge_origin[2]};
    const double proj = dot3(rel, edge_dir);
    for (int c = 0; c < 3; ++c) {
      perp[i][static_cast<std::size_t>(c)] = rel[c] - proj * edge_dir[c];
    }
  }
  double width = 0.0;
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = i + 1; j < m; ++j) {
      width = std::max(width, dist3_upper(perp[i].data(), perp[j].data()));
    }
  }
  return width;
}

bool try_remove_sliver_face(EditableBrep& brep, int32_t f_id, double max_tol,
                            HealingReport& report) {
  const WorkFace& f = brep.faces[static_cast<std::size_t>(f_id)];
  if (!f.alive || f.loops.size() != 1 || !f.loops[0].is_outer) return false;
  const WorkLoop& l = f.loops[0];
  const std::size_t m = l.coedges.size();

  auto uses = compute_edge_uses(brep);

  // Case A: 2-edge degenerate lens sliver.
  if (m == 2) {
    const int32_t e0 = l.coedges[0].edge_id;
    const int32_t e1 = l.coedges[1].edge_id;
    if (e0 == e1) {
      brep.faces[static_cast<std::size_t>(f_id)].alive = false;
      ++report.sliver_faces_removed;
      return true;
    }
    const int32_t ek = std::min(e0, e1);
    const int32_t ed = std::max(e0, e1);
    const WorkEdge& wek = brep.edges[static_cast<std::size_t>(ek)];
    const WorkEdge& wed = brep.edges[static_cast<std::size_t>(ed)];
    bool rev = false;
    if (wek.v0 == wed.v0 && wek.v1 == wed.v1) {
      rev = false;
    } else if (wek.v0 == wed.v1 && wek.v1 == wed.v0) {
      rev = true;
    } else {
      return false;
    }
    const int32_t ext = (uses[static_cast<std::size_t>(ek)].total - 1) +
                        (uses[static_cast<std::size_t>(ed)].total - 1);
    if (ext > 2) return false;
    brep.faces[static_cast<std::size_t>(f_id)].alive = false;
    brep.merge_edge_into(ek, ed, rev);
    ++report.sliver_faces_removed;
    ++report.edges_stitched;
    return true;
  }

  // Case B: 3-edge sliver (needle triangle with 1 short edge <= tol, OR flat cap triangle).
  if (m == 3) {
    double lens[3];
    int32_t eids[3];
    int32_t verts_loop[3];
    for (int i = 0; i < 3; ++i) {
      eids[i] = l.coedges[static_cast<std::size_t>(i)].edge_id;
      const WorkEdge& we = brep.edges[static_cast<std::size_t>(eids[i])];
      verts_loop[i] = (l.coedges[static_cast<std::size_t>(i)].sense > 0) ? we.v0 : we.v1;
      lens[i] = dist3_upper(brep.verts[static_cast<std::size_t>(we.v0)].pt,
                            brep.verts[static_cast<std::size_t>(we.v1)].pt);
    }
    int short_idx = 0;
    for (int i = 1; i < 3; ++i) {
      if (lens[i] < lens[short_idx]) short_idx = i;
    }
    if (lens[short_idx] <= max_tol) {
      // Needle triangle: collapse its shortest edge (which removes this sliver face and stitches
      // its two opposite long edges cleanly).
      const int64_t prev_micro = report.micro_edges_collapsed;
      if (try_collapse_edge(brep, eids[short_idx], max_tol, report)) {
        // Attribute this removal to sliver_faces_removed (restore micro_edges_collapsed count).
        report.micro_edges_collapsed = prev_micro;
        ++report.sliver_faces_removed;
        ++report.edges_stitched;
        report.max_edge_displacement = std::max(report.max_edge_displacement, 0.5 * lens[short_idx]);
        return true;
      }
    }

    // Flat cap triangle: find longest edge e_long = (va -> vb) and opposite vertex vc.
    int long_idx = 0;
    for (int i = 1; i < 3; ++i) {
      if (lens[i] > lens[long_idx]) long_idx = i;
    }
    const int32_t e_long = eids[long_idx];
    const int32_t e_next = eids[(long_idx + 1) % 3];
    const int32_t e_prev = eids[(long_idx + 2) % 3];
    const int32_t va = verts_loop[long_idx];
    const int32_t vb = verts_loop[(long_idx + 1) % 3];
    const int32_t vc = verts_loop[(long_idx + 2) % 3];
    const double* pa = brep.verts[static_cast<std::size_t>(va)].pt;
    const double* pb = brep.verts[static_cast<std::size_t>(vb)].pt;
    const double* pc = brep.verts[static_cast<std::size_t>(vc)].pt;
    const double ab[3] = {pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]};
    const double ac[3] = {pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]};
    const double ab2 = dot3(ab, ab);
    if (!(ab2 > 0.0)) return false;
    const double s = std::clamp(dot3(ac, ab) / ab2, 0.0, 1.0);
    const double proj[3] = {pa[0] + s * ab[0], pa[1] + s * ab[1], pa[2] + s * ab[2]};
    double max_vc_disp = 0.0;
    for (int32_t orig_id : brep.verts[static_cast<std::size_t>(vc)].sources) {
      max_vc_disp =
          std::max(max_vc_disp, dist3_upper(brep.orig_pts[static_cast<std::size_t>(orig_id)].data(), proj));
    }
    if (max_vc_disp > max_tol) return false;
    if (uses[static_cast<std::size_t>(e_long)].total != 2) return false;

    // Move vc onto proj, delete sliver face, and replace e_long in the opposite face with
    // the 2-edge chain (vb -> vc -> va) using e_next and e_prev.
    for (int a = 0; a < 3; ++a) brep.verts[static_cast<std::size_t>(vc)].pt[a] = clean_zero(proj[a]);
    const int8_t s_long_in_f = l.coedges[static_cast<std::size_t>(long_idx)].sense;
    const int8_t s_next_in_f = l.coedges[static_cast<std::size_t>((long_idx + 1) % 3)].sense;
    const int8_t s_prev_in_f = l.coedges[static_cast<std::size_t>((long_idx + 2) % 3)].sense;
    brep.faces[static_cast<std::size_t>(f_id)].alive = false;
    for (WorkFace& of : brep.faces) {
      if (!of.alive) continue;
      for (WorkLoop& ol : of.loops) {
        for (std::size_t ci = 0; ci < ol.coedges.size(); ++ci) {
          if (ol.coedges[ci].edge_id != e_long) continue;
          const bool opp_dir = (ol.coedges[ci].sense != s_long_in_f);
          WorkCoedge c1{}, c2{};
          if (opp_dir) {
            // Opposite face goes vb -> va; replace with (vb -> vc) then (vc -> va).
            c1.edge_id = e_next;
            c1.sense = s_next_in_f;
            c2.edge_id = e_prev;
            c2.sense = s_prev_in_f;
          } else {
            // Same dir va -> vb; replace with (va -> vc) then (vc -> vb).
            c1.edge_id = e_prev;
            c1.sense = static_cast<int8_t>(-s_prev_in_f);
            c2.edge_id = e_next;
            c2.sense = static_cast<int8_t>(-s_next_in_f);
          }
          ol.coedges[ci] = c1;
          ol.coedges.insert(ol.coedges.begin() + static_cast<std::ptrdiff_t>(ci + 1), c2);
          break;
        }
      }
    }
    brep.edges[static_cast<std::size_t>(e_long)].alive = false;
    ++report.sliver_faces_removed;
    ++report.edges_stitched;
    report.max_edge_displacement = std::max(report.max_edge_displacement, max_vc_disp);
    return true;
  }

  // Case C: 4-edge thin rectangular/trapezoidal sliver strip (2 short end-caps <= tol,
  // 2 long opposite boundary edges).
  if (m == 4) {
    double lens[4];
    int32_t eids[4];
    for (int i = 0; i < 4; ++i) {
      eids[i] = l.coedges[static_cast<std::size_t>(i)].edge_id;
      const WorkEdge& we = brep.edges[static_cast<std::size_t>(eids[i])];
      lens[i] = dist3_upper(brep.verts[static_cast<std::size_t>(we.v0)].pt,
                            brep.verts[static_cast<std::size_t>(we.v1)].pt);
    }
    // Check which opposite pair (0, 2) or (1, 3) are the short end-cap edges.
    int short_pair = -1;
    if (lens[1] <= max_tol && lens[3] <= max_tol &&
        (lens[0] > max_tol || lens[2] > max_tol || (lens[1] + lens[3] <= lens[0] + lens[2]))) {
      short_pair = 1;
    } else if (lens[0] <= max_tol && lens[2] <= max_tol) {
      short_pair = 0;
    }
    if (short_pair >= 0) {
      const int s0 = short_pair;
      const int s1 = short_pair + 2;
      const int l0 = (short_pair + 1) % 4;
      const int l1 = (short_pair + 3) % 4;
      const int32_t es0 = eids[s0];
      const int32_t es1 = eids[s1];
      const int32_t el0 = eids[l0];
      const int32_t el1 = eids[l1];
      // Verify external uses of the two long opposite edges stay manifold (<= 2).
      const int32_t ext_long = (uses[static_cast<std::size_t>(el0)].total - 1) +
                               (uses[static_cast<std::size_t>(el1)].total - 1);
      if (ext_long > 2) return false;

      // Verify both short end-caps can collapse within displacement budget.
      const WorkEdge& wes0 = brep.edges[static_cast<std::size_t>(es0)];
      const WorkEdge& wes1 = brep.edges[static_cast<std::size_t>(es1)];
      if (wes0.v0 == wes1.v0 || wes0.v0 == wes1.v1 || wes0.v1 == wes1.v0 || wes0.v1 == wes1.v1) {
        return false;
      }
      double m0[3], m1[3];
      const double d0 = brep.propose_merge_position(
          brep.verts[static_cast<std::size_t>(wes0.v0)].sources,
          brep.verts[static_cast<std::size_t>(wes0.v1)].sources, m0);
      const double d1 = brep.propose_merge_position(
          brep.verts[static_cast<std::size_t>(wes1.v0)].sources,
          brep.verts[static_cast<std::size_t>(wes1.v1)].sources, m1);
      if (d0 > max_tol || d1 > max_tol) return false;

      // Collapse first short edge (turns 4-gon sliver into 3-gon needle triangle),
      // then collapse second short edge (deletes the needle & stitches el0 and el1!).
      const int64_t prev_micro = report.micro_edges_collapsed;
      if (try_collapse_edge(brep, es0, max_tol, report)) {
        if (try_collapse_edge(brep, es1, max_tol, report)) {
          report.micro_edges_collapsed = prev_micro;
          ++report.sliver_faces_removed;
          ++report.edges_stitched;
          report.max_edge_displacement =
              std::max({report.max_edge_displacement, 0.5 * lens[s0], 0.5 * lens[s1]});
          return true;
        }
      }
    }
  }
  return false;
}

void run_remove_sliver_faces(EditableBrep& brep, const HealingOptions& opts,
                             HealingReport& report) {
  const double tol = opts.max_healing_tolerance;
  bool progress = true;
  while (progress) {
    progress = false;
    struct SliverCand {
      double width;
      int32_t fid;
    };
    std::vector<SliverCand> cands;
    for (std::size_t f = 0; f < brep.faces.size(); ++f) {
      if (!brep.faces[f].alive) continue;
      const double w = compute_face_max_width(brep, static_cast<int32_t>(f));
      if (w <= tol) {
        cands.push_back({w, static_cast<int32_t>(f)});
      }
    }
    std::sort(cands.begin(), cands.end(), [](const SliverCand& a, const SliverCand& b) {
      if (a.width != b.width) return a.width < b.width;
      return a.fid < b.fid;
    });
    for (const SliverCand& c : cands) {
      if (try_remove_sliver_face(brep, c.fid, tol, report)) {
        progress = true;
        break;
      }
    }
  }
  brep.refresh_planar_face_uvs();
}

// --------------------------------------------------- Pass 4: Periodic Seam Normalization

void run_normalize_periodic_seams(EditableBrep& brep, const HealingOptions& opts,
                                  HealingReport& report) {
  const std::size_t fc = brep.faces.size();
  if (fc == 0) return;

  std::vector<int64_t> face_repairs(fc, 0);
  const uint32_t workers = static_cast<uint32_t>(std::max<int32_t>(1, opts.parallelism));
  const std::size_t chunk_size = std::max<std::size_t>(1, fc / (workers * 4u + 1u));

  parallel_for(
      fc, ParallelRequest{chunk_size, workers},
      [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
        const GradualNearestScope mode;
        if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
        for (std::size_t fi = begin; fi < end; ++fi) {
          WorkFace& f = brep.faces[fi];
          if (!f.alive) continue;
          const bool per[2] = {f.periods[0] > 0.0, f.periods[1] > 0.0};
          if (!per[0] && !per[1]) continue;

          int64_t repairs = 0;
          double new_dom[4] = {
              std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
              std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
          };
          bool any_uv = false;

          for (WorkLoop& l : f.loops) {
            if (l.coedges.empty()) continue;

            // Step 4a: Unwrap internal polyline jumps within each coedge.
            for (WorkCoedge& c : l.coedges) {
              if (c.uv_points.size() < 2) continue;
              for (int a = 0; a < 2; ++a) {
                if (!per[a]) continue;
                const double P = f.periods[a];
                for (std::size_t k = 1; k < c.uv_points.size(); ++k) {
                  const double prev = c.uv_points[k - 1][static_cast<std::size_t>(a)];
                  const double cur = c.uv_points[k][static_cast<std::size_t>(a)];
                  const double unwrapped = unwrap_nearest(cur, prev, P);
                  if (unwrapped != cur) {
                    const double delta = unwrapped - cur;
                    for (std::size_t j = k; j < c.uv_points.size(); ++j) {
                      c.uv_points[j][static_cast<std::size_t>(a)] =
                          clean_zero(c.uv_points[j][static_cast<std::size_t>(a)] + delta);
                    }
                    ++repairs;
                  }
                }
              }
            }

            // Step 4b: Repair split seam chains by unwrapping consecutive coedges into one
            // continuous UV chain around the loop.
            for (std::size_t ci = 1; ci < l.coedges.size(); ++ci) {
              WorkCoedge& prev_c = l.coedges[ci - 1];
              WorkCoedge& cur_c = l.coedges[ci];
              if (prev_c.uv_points.empty() || cur_c.uv_points.empty()) continue;
              for (int a = 0; a < 2; ++a) {
                if (!per[a]) continue;
                const double P = f.periods[a];
                const double prev_end = prev_c.uv_points.back()[static_cast<std::size_t>(a)];
                const double cur_start = cur_c.uv_points.front()[static_cast<std::size_t>(a)];
                const double k_shift = std::round((prev_end - cur_start) / P);
                if (k_shift != 0.0) {
                  const double shift = k_shift * P;
                  for (auto& pt : cur_c.uv_points) {
                    pt[static_cast<std::size_t>(a)] =
                        clean_zero(pt[static_cast<std::size_t>(a)] + shift);
                  }
                  cur_c.periodic_shift[a] = clean_zero(cur_c.periodic_shift[a] + shift);
                  ++repairs;
                }
              }
            }

            // Step 4c: Shift entire loop into canonical single-period sheet [base, base + P].
            for (int a = 0; a < 2; ++a) {
              if (!per[a]) continue;
              const double P = f.periods[a];
              const double base =
                  std::isfinite(f.uv_domain[a * 2]) ? f.uv_domain[a * 2] : 0.0;
              double lo = std::numeric_limits<double>::infinity();
              double hi = -std::numeric_limits<double>::infinity();
              for (const WorkCoedge& c : l.coedges) {
                for (const auto& pt : c.uv_points) {
                  lo = std::min(lo, pt[static_cast<std::size_t>(a)]);
                  hi = std::max(hi, pt[static_cast<std::size_t>(a)]);
                }
              }
              if (!std::isfinite(lo) || !std::isfinite(hi)) continue;
              const double mid = 0.5 * (lo + hi);
              double k = std::floor((lo - base) / P);
              if (hi - k * P > base + P + 1e-9 * P) {
                k = std::floor((mid - base) / P);
              }
              if (k != 0.0) {
                const double shift = -k * P;
                for (WorkCoedge& c : l.coedges) {
                  for (auto& pt : c.uv_points) {
                    pt[static_cast<std::size_t>(a)] =
                        clean_zero(pt[static_cast<std::size_t>(a)] + shift);
                  }
                  c.periodic_shift[a] = clean_zero(c.periodic_shift[a] + shift);
                }
                ++repairs;
              }
            }

            // Step 4d: Merge consecutive split collinear seam coedges sharing a valence-2
            // interior seam vertex on the same topological seam edge.
            if (l.coedges.size() >= 2) {
              for (std::size_t ci = 0; ci < l.coedges.size(); ++ci) {
                WorkCoedge& ca = l.coedges[ci];
                WorkCoedge& cb = l.coedges[(ci + 1) % l.coedges.size()];
                if (ca.edge_id == cb.edge_id && ca.sense == cb.sense &&
                    ca.uv_points.size() >= 2 && cb.uv_points.size() >= 2 &&
                    ci + 1 < l.coedges.size()) {
                  ca.uv_points.insert(ca.uv_points.end(), cb.uv_points.begin() + 1,
                                      cb.uv_points.end());
                  ca.t1 = cb.t1;
                  l.coedges.erase(l.coedges.begin() + static_cast<std::ptrdiff_t>(ci + 1));
                  ++repairs;
                }
              }
            }

            for (const WorkCoedge& c : l.coedges) {
              for (const auto& pt : c.uv_points) {
                new_dom[0] = std::min(new_dom[0], pt[0]);
                new_dom[1] = std::max(new_dom[1], pt[0]);
                new_dom[2] = std::min(new_dom[2], pt[1]);
                new_dom[3] = std::max(new_dom[3], pt[1]);
                any_uv = true;
              }
            }
          }

          if (any_uv && repairs > 0) {
            for (int k = 0; k < 4; ++k) f.uv_domain[k] = clean_zero(new_dom[k]);
          }
          face_repairs[fi] = repairs;
        }
        return PHX_MC_OK;
      });

  for (int64_t r : face_repairs) report.seams_normalized += r;
}

// --------------------------------------------------- Pass 5: General Shell Orientation

// Gauss-Legendre 4-point rule on [0, 1] for accurate divergence-theorem integration on curved faces.
constexpr double kGlNodes[4] = {
    0.069431844202973712,
    0.330009478207571867,
    0.669990521792428133,
    0.930568155797026288,
};
constexpr double kGlWeights[4] = {
    0.173927422568726929,
    0.326072577431273071,
    0.326072577431273071,
    0.173927422568726929,
};

double curved_face_signed_volume_contrib(const CadGeometry& geom, const WorkFace& f,
                                         const double ref[3], EvaluationWorkspace& ws) {
  if (f.surface_node < 0 || !std::isfinite(f.uv_domain[0]) || !std::isfinite(f.uv_domain[1]) ||
      !std::isfinite(f.uv_domain[2]) || !std::isfinite(f.uv_domain[3])) {
    return 0.0;
  }
  const double u0 = f.uv_domain[0], u1 = f.uv_domain[1];
  const double v0 = f.uv_domain[2], v1 = f.uv_domain[3];
  const double du = u1 - u0, dv = v1 - v0;
  if (!(du > 0.0) || !(dv > 0.0)) return 0.0;

  constexpr int kSub = 4;
  const double hu = du / static_cast<double>(kSub);
  const double hv = dv / static_cast<double>(kSub);
  double integral = 0.0;
  for (int iu = 0; iu < kSub; ++iu) {
    const double ua = u0 + static_cast<double>(iu) * hu;
    for (int iv = 0; iv < kSub; ++iv) {
      const double va = v0 + static_cast<double>(iv) * hv;
      for (int gu = 0; gu < 4; ++gu) {
        const double u = ua + kGlNodes[gu] * hu;
        for (int gv = 0; gv < 4; ++gv) {
          const double v = va + kGlNodes[gv] * hv;
          const double uv[2] = {u, v};
          double jet[9];
          if (!geom.jets(f.surface_node, uv, 1, jet, ws)) continue;
          const double rel[3] = {jet[0] - ref[0], jet[1] - ref[1], jet[2] - ref[2]};
          double cr[3];
          cross3(jet + 3, jet + 6, cr);
          integral += (kGlWeights[gu] * hu) * (kGlWeights[gv] * hv) * dot3(rel, cr);
        }
      }
    }
  }
  return (static_cast<double>(f.orientation) / 3.0) * integral;
}

void run_orient_general_shells(EditableBrep& brep, const HealingOptions& opts,
                               HealingReport& report) {
  const std::size_t fc = brep.faces.size();
  if (fc == 0) return;

  // Ensure planar faces have face.orientation synchronized with their outer loop 3D winding
  // before BFS coorientation, so rebuild_face_triangulations always succeeds cleanly.
  for (std::size_t fi = 0; fi < fc; ++fi) {
    WorkFace& f = brep.faces[fi];
    if (!f.alive || !f.is_planar || f.loops.empty()) continue;
    brep::PlaneFrame frame{};
    if (!brep::make_plane_frame(f.plane_normal, f.plane_offset, frame)) continue;
    for (const WorkLoop& l : f.loops) {
      if (!l.is_outer || l.coedges.size() < 3) continue;
      double area2 = 0.0;
      const std::size_t m = l.coedges.size();
      for (std::size_t ci = 0; ci < m; ++ci) {
        const WorkEdge& e = brep.edges[static_cast<std::size_t>(l.coedges[ci].edge_id)];
        const int32_t va = (l.coedges[ci].sense > 0) ? e.v0 : e.v1;
        const int32_t vb = (l.coedges[ci].sense > 0) ? e.v1 : e.v0;
        const auto pa = brep::project_to_plane(frame, brep.verts[static_cast<std::size_t>(va)].pt);
        const auto pb = brep::project_to_plane(frame, brep.verts[static_cast<std::size_t>(vb)].pt);
        area2 += pa[0] * pb[1] - pb[0] * pa[1];
      }
      if (area2 > 0.0 && f.orientation < 0) f.orientation = 1;
      if (area2 < 0.0 && f.orientation > 0) f.orientation = -1;
      break;
    }
  }

  // Step 5a: Build topological manifold edge-to-face adjacency.
  struct FaceEdgeInc {
    int32_t face_id = -1;
    int8_t sense = 1;
  };
  std::vector<std::vector<FaceEdgeInc>> edge_faces(brep.edges.size());
  for (std::size_t fi = 0; fi < fc; ++fi) {
    const WorkFace& f = brep.faces[fi];
    if (!f.alive) continue;
    for (const WorkLoop& l : f.loops) {
      for (const WorkCoedge& c : l.coedges) {
        const std::size_t eu = static_cast<std::size_t>(c.edge_id);
        if (!brep.edges[eu].alive || brep.edges[eu].degenerate ||
            brep.edges[eu].v0 == brep.edges[eu].v1) {
          continue;
        }
        edge_faces[eu].push_back({static_cast<int32_t>(fi), c.sense});
      }
    }
  }

  struct AdjLink {
    int32_t nb_face = -1;
    int32_t edge_id = -1;
    int8_t rel_parity = 1;  // +1 if senses already opposite, -1 if senses match (need flip)
  };
  std::vector<std::vector<AdjLink>> adj(fc);
  std::vector<uint8_t> face_has_open_edge(fc, 0);

  for (std::size_t ei = 0; ei < brep.edges.size(); ++ei) {
    const auto& inc = edge_faces[ei];
    if (inc.empty()) continue;
    if (inc.size() == 2) {
      if (inc[0].face_id != inc[1].face_id) {
        const int8_t rel = (inc[0].sense != inc[1].sense) ? static_cast<int8_t>(1)
                                                          : static_cast<int8_t>(-1);
        adj[static_cast<std::size_t>(inc[0].face_id)].push_back(
            {inc[1].face_id, static_cast<int32_t>(ei), rel});
        adj[static_cast<std::size_t>(inc[1].face_id)].push_back(
            {inc[0].face_id, static_cast<int32_t>(ei), rel});
      } else if (inc[0].sense == inc[1].sense) {
        face_has_open_edge[static_cast<std::size_t>(inc[0].face_id)] = 1;
      }
    } else {
      for (const FaceEdgeInc& fi : inc) {
        face_has_open_edge[static_cast<std::size_t>(fi.face_id)] = 1;
      }
    }
  }
  for (auto& nb_list : adj) {
    std::sort(nb_list.begin(), nb_list.end(), [](const AdjLink& a, const AdjLink& b) {
      if (a.nb_face != b.nb_face) return a.nb_face < b.nb_face;
      return a.edge_id < b.edge_id;
    });
  }

  // Connected-component manifold edge-BFS coorientation.
  struct ShellComp {
    std::vector<int32_t> faces;
    bool is_closed = false;
    double signed_vol = 0.0;
    int8_t vol_sign = 0;
    double bbox_min[3]{0.0, 0.0, 0.0};
    double bbox_max[3]{0.0, 0.0, 0.0};
    double sample_pt[3]{0.0, 0.0, 0.0};
    bool has_sample = false;
  };
  std::vector<ShellComp> comps;
  std::vector<int8_t> flip_mark(fc, 0);
  std::queue<int32_t> q;

  for (std::size_t seed = 0; seed < fc; ++seed) {
    if (!brep.faces[seed].alive || flip_mark[seed] != 0) continue;
    ShellComp comp;
    comp.is_closed = true;
    flip_mark[seed] = 1;
    q.push(static_cast<int32_t>(seed));
    int64_t pos_cnt = 0, neg_cnt = 0;

    while (!q.empty()) {
      const int32_t cur = q.front();
      q.pop();
      comp.faces.push_back(cur);
      if (flip_mark[static_cast<std::size_t>(cur)] > 0) {
        ++pos_cnt;
      } else {
        ++neg_cnt;
      }
      if (face_has_open_edge[static_cast<std::size_t>(cur)] != 0) comp.is_closed = false;
      for (const AdjLink& lk : adj[static_cast<std::size_t>(cur)]) {
        const std::size_t nbu = static_cast<std::size_t>(lk.nb_face);
        const int8_t expected =
            static_cast<int8_t>(flip_mark[static_cast<std::size_t>(cur)] * lk.rel_parity);
        if (flip_mark[nbu] == 0) {
          flip_mark[nbu] = expected;
          q.push(lk.nb_face);
        } else if (flip_mark[nbu] != expected) {
          // Non-orientable Mobius junction: cannot orient as closed shell.
          comp.is_closed = false;
        }
      }
    }

    // Align minority faces to majority so coherently inverted shells keep all faces intact
    // until the signed-volume + nesting-parity flip pass.
    const int8_t majority = (pos_cnt >= neg_cnt) ? static_cast<int8_t>(1) : static_cast<int8_t>(-1);
    std::sort(comp.faces.begin(), comp.faces.end());
    for (int32_t fid : comp.faces) {
      if (flip_mark[static_cast<std::size_t>(fid)] != majority) {
        brep.flip_face(fid);
      }
    }
    comps.push_back(std::move(comp));
  }

  brep.refresh_planar_face_uvs();

  // Build committed working BrepSession to obtain face triangles, AABBs, and interior samples.
  brep::BrepSession probe_base;
  brep.export_to(probe_base, false, opts.parallelism);

  // Build compacted face index map (WorkFace index -> probe_base face index).
  std::vector<int32_t> fmap(fc, -1);
  {
    int32_t next_fid = 0;
    for (std::size_t f = 0; f < fc; ++f) {
      if (brep.faces[f].alive) fmap[f] = next_fid++;
    }
  }

  // Optional CAD geometry binding for curved divergence-theorem volume integration.
  CadGeometry cad_geom;
  const CadGeometry* cad_ptr = nullptr;
  std::vector<int64_t> dummy_zero{0};
  if (brep.cad_nodes.node_count() > 0) {
    phx_mc_cad_model m{};
    m.node_count = brep.cad_nodes.node_count();
    m.node_kinds = brep.cad_nodes.node_kinds.data();
    m.node_integer_offsets = brep.cad_nodes.node_integer_offsets.data();
    m.node_integers =
        brep.cad_nodes.node_integers.empty() ? nullptr : brep.cad_nodes.node_integers.data();
    m.node_real_offsets = brep.cad_nodes.node_real_offsets.data();
    m.node_reals = brep.cad_nodes.node_reals.empty() ? nullptr : brep.cad_nodes.node_reals.data();
    m.loop_use_offsets = dummy_zero.data();
    m.region_surface_offsets = dummy_zero.data();
    if (cad_geom.bind(m) == PHX_MC_OK) cad_ptr = &cad_geom;
  }

  // Step 5b: Parallel signed volume computation via divergence theorem.
  const std::size_t n_comps = comps.size();
  const uint32_t workers = static_cast<uint32_t>(std::max<int32_t>(1, opts.parallelism));
  const std::size_t comp_chunk = std::max<std::size_t>(1, n_comps / (workers * 4u + 1u));

  parallel_for(
      n_comps, ParallelRequest{comp_chunk, workers},
      [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
        const GradualNearestScope mode;
        if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
        EvaluationWorkspace ev_ws;
        for (std::size_t ci = begin; ci < end; ++ci) {
          ShellComp& comp = comps[ci];
          constexpr double kInf = std::numeric_limits<double>::infinity();
          comp.bbox_min[0] = comp.bbox_min[1] = comp.bbox_min[2] = kInf;
          comp.bbox_max[0] = comp.bbox_max[1] = comp.bbox_max[2] = -kInf;
          for (int32_t wf_id : comp.faces) {
            const int32_t pf = fmap[static_cast<std::size_t>(wf_id)];
            if (pf < 0) continue;
            const std::size_t pfu = static_cast<std::size_t>(pf);
            for (int a = 0; a < 3; ++a) {
              comp.bbox_min[a] =
                  std::min(comp.bbox_min[a],
                           probe_base.face_bbox_min()[pfu * 3 + static_cast<std::size_t>(a)]);
              comp.bbox_max[a] =
                  std::max(comp.bbox_max[a],
                           probe_base.face_bbox_max()[pfu * 3 + static_cast<std::size_t>(a)]);
            }
            if (!comp.has_sample) {
              comp.has_sample = probe_base.face_interior_sample(pf, comp.sample_pt);
            }
          }
          if (!comp.is_closed) continue;

          double ref[3] = {comp.bbox_min[0], comp.bbox_min[1], comp.bbox_min[2]};
          if (!std::isfinite(ref[0])) ref[0] = ref[1] = ref[2] = 0.0;
          double vol = 0.0;
          for (int32_t wf_id : comp.faces) {
            const WorkFace& wf = brep.faces[static_cast<std::size_t>(wf_id)];
            const int32_t pf = fmap[static_cast<std::size_t>(wf_id)];
            if (pf < 0) continue;
            if (!wf.is_planar && wf.surface_node >= 0 && cad_ptr != nullptr) {
              vol += curved_face_signed_volume_contrib(*cad_ptr, wf, ref, ev_ws);
            } else {
              const int64_t tb = probe_base.face_triangle_offsets()[static_cast<std::size_t>(pf)];
              const int64_t te =
                  probe_base.face_triangle_offsets()[static_cast<std::size_t>(pf) + 1];
              double vol6 = 0.0;
              for (int64_t t = tb; t < te; ++t) {
                const auto& tri = probe_base.face_triangles()[static_cast<std::size_t>(t)];
                const double* p0 = probe_base.vertex_point(tri[0]);
                const double* p1 = probe_base.vertex_point(tri[1]);
                const double* p2 = probe_base.vertex_point(tri[2]);
                double a[3], b[3], c[3], cr[3];
                geometry::difference(p0, ref, a);
                geometry::difference(p1, ref, b);
                geometry::difference(p2, ref, c);
                geometry::cross(b, c, cr);
                vol6 += geometry::dot(a, cr);
              }
              vol += vol6 / 6.0;
            }
          }
          comp.signed_vol = clean_zero(vol);
          const double diag =
              norm3(std::array<double, 3>{comp.bbox_max[0] - comp.bbox_min[0],
                                          comp.bbox_max[1] - comp.bbox_min[1],
                                          comp.bbox_max[2] - comp.bbox_min[2]}
                        .data());
          const double eps = 1e-15 * diag * diag * diag;
          if (comp.signed_vol > eps) {
            comp.vol_sign = 1;
          } else if (comp.signed_vol < -eps) {
            comp.vol_sign = -1;
          } else {
            comp.vol_sign = 0;
          }
        }
        return PHX_MC_OK;
      });

  // Step 5c: Nesting parity via BVH exact ray parity (`locate_single_point`).
  // For each closed shell S_j with non-zero volume, build a positively-oriented single-solid
  // probe session so locate_single_point classifies containment of every other shell S_i.
  std::vector<int32_t> closed_idx;
  for (std::size_t ci = 0; ci < n_comps; ++ci) {
    if (comps[ci].is_closed && comps[ci].vol_sign != 0 && comps[ci].has_sample) {
      closed_idx.push_back(static_cast<int32_t>(ci));
    }
  }

  const std::size_t n_closed = closed_idx.size();
  std::vector<int32_t> nesting_depth(n_comps, 0);

  if (n_closed >= 2) {
    // Prepare one positively-oriented single-solid probe session containing ONLY shell j's faces
    // so locate_single_point never hits another shell's own boundary in Step 1.
    std::vector<brep::BrepSession> probes(n_closed);
    for (std::size_t j = 0; j < n_closed; ++j) {
      const ShellComp& cj = comps[static_cast<std::size_t>(closed_idx[j])];
      brep::BrepSession& pj = probes[j];
      std::vector<int32_t> vmap(brep.verts.size(), -1);
      std::vector<int32_t> emap(brep.edges.size(), -1);
      const bool need_flip = (cj.vol_sign < 0);
      std::vector<int32_t> sfaces;
      std::vector<int8_t> sorients;
      sfaces.reserve(cj.faces.size());
      sorients.reserve(cj.faces.size());

      auto map_vert = [&](int32_t v) -> int32_t {
        int32_t& slot = vmap[static_cast<std::size_t>(v)];
        if (slot < 0) slot = pj.add_vertex(brep.verts[static_cast<std::size_t>(v)].pt);
        return slot;
      };
      auto map_edge = [&](int32_t e) -> int32_t {
        int32_t& slot = emap[static_cast<std::size_t>(e)];
        if (slot < 0) {
          const WorkEdge& we = brep.edges[static_cast<std::size_t>(e)];
          slot = pj.add_edge(map_vert(we.v0), map_vert(we.v1), we.curve_node, we.t0, we.t1,
                             we.degenerate, we.has_explicit_bbox ? we.bbox_min : nullptr,
                             we.has_explicit_bbox ? we.bbox_max : nullptr);
        }
        return slot;
      };

      for (int32_t wf_id : cj.faces) {
        const WorkFace& wf = brep.faces[static_cast<std::size_t>(wf_id)];
        const int32_t new_fid = pj.face_count();
        const int64_t loop_off = static_cast<int64_t>(pj.loop_count());
        for (const WorkLoop& wl : wf.loops) {
          const int64_t coedge_off = static_cast<int64_t>(pj.coedge_count());
          const std::size_t m = wl.coedges.size();
          for (std::size_t k = 0; k < m; ++k) {
            const WorkCoedge& wc = wl.coedges[need_flip ? (m - 1 - k) : k];
            const int32_t ne = map_edge(wc.edge_id);
            const int8_t ns = need_flip ? static_cast<int8_t>(-wc.sense) : wc.sense;
            std::vector<double> flat_uv;
            flat_uv.reserve(wc.uv_points.size() * 2);
            if (need_flip) {
              for (auto it = wc.uv_points.rbegin(); it != wc.uv_points.rend(); ++it) {
                flat_uv.push_back((*it)[0]);
                flat_uv.push_back((*it)[1]);
              }
            } else {
              for (const auto& pt : wc.uv_points) {
                flat_uv.push_back(pt[0]);
                flat_uv.push_back(pt[1]);
              }
            }
            pj.add_coedge(ne, ns, flat_uv.empty() ? nullptr : flat_uv.data(),
                          static_cast<int32_t>(wc.uv_points.size()), wc.pcurve_node, wc.t0, wc.t1,
                          wc.periodic_shift[0], wc.periodic_shift[1]);
          }
          pj.add_loop(new_fid, coedge_off, static_cast<int32_t>(m), wl.is_outer);
        }
        const int8_t nf_orient =
            need_flip ? static_cast<int8_t>(-wf.orientation) : wf.orientation;
        pj.add_face(wf.surface_node, nf_orient, wf.periods, wf.uv_domain, loop_off,
                    static_cast<int32_t>(wf.loops.size()), wf.is_planar,
                    wf.is_planar ? wf.plane_normal : nullptr, wf.plane_offset,
                    wf.has_explicit_bbox ? wf.bbox_min : nullptr,
                    wf.has_explicit_bbox ? wf.bbox_max : nullptr);
        sfaces.push_back(new_fid);
        sorients.push_back(1);
      }

      brep::ReconstructedShells rs;
      rs.shell_face_offset = {0};
      rs.shell_face_count = {static_cast<int32_t>(sfaces.size())};
      rs.shell_faces = std::move(sfaces);
      rs.shell_face_orientations = std::move(sorients);
      rs.shell_is_closed = {1u};
      rs.shell_signed_volume_sign = {1};
      rs.shell_signed_volume = {std::fabs(cj.signed_vol)};
      rs.solid_shell_offset = {0};
      rs.solid_shell_count = {1};
      rs.solid_shells = {0};
      pj.set_shells_and_solids(rs);
      pj.commit();
    }

    const std::size_t pchunk = std::max<std::size_t>(1, n_closed / (workers * 4u + 1u));
    parallel_for(
        n_closed, ParallelRequest{pchunk, workers},
        [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
          const GradualNearestScope mode;
          if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
          for (std::size_t i = begin; i < end; ++i) {
            const std::size_t ci_idx = static_cast<std::size_t>(closed_idx[i]);
            const ShellComp& ci = comps[ci_idx];
            int32_t depth = 0;
            for (std::size_t j = 0; j < n_closed; ++j) {
              if (i == j) continue;
              const ShellComp& cj = comps[static_cast<std::size_t>(closed_idx[j])];
              if (!(std::fabs(cj.signed_vol) > std::fabs(ci.signed_vol))) continue;
              if (ci.sample_pt[0] < cj.bbox_min[0] || ci.sample_pt[0] > cj.bbox_max[0] ||
                  ci.sample_pt[1] < cj.bbox_min[1] || ci.sample_pt[1] > cj.bbox_max[1] ||
                  ci.sample_pt[2] < cj.bbox_min[2] || ci.sample_pt[2] > cj.bbox_max[2]) {
                continue;
              }
              const brep::PointLocationResult loc =
                  probes[j].locate_single_point(ci.sample_pt, 1e-12);
              if (loc.status == brep::PointSolidStatus::kInside) ++depth;
            }
            nesting_depth[ci_idx] = depth;
          }
          return PHX_MC_OK;
        });
  }

  // Flip every closed shell whose signed volume sign disagrees with its nesting parity:
  // even depth => outer shell (+1); odd depth => internal cavity shell (-1).
  for (std::size_t ci = 0; ci < n_comps; ++ci) {
    const ShellComp& comp = comps[ci];
    if (!comp.is_closed || comp.vol_sign == 0) continue;
    const int8_t desired =
        ((nesting_depth[ci] % 2) == 0) ? static_cast<int8_t>(1) : static_cast<int8_t>(-1);
    if (comp.vol_sign != desired) {
      for (int32_t fid : comp.faces) brep.flip_face(fid);
      ++report.shells_flipped;
    }
  }
  brep.refresh_planar_face_uvs();
}

}  // namespace

// =================================================== Public API: P-Curve Recovery

bool eval_bspline_2d(int32_t degree, const std::vector<double>& knots,
                     const std::vector<double>& ctrl_uv, double t, double uv_out[2]) noexcept {
  if (degree < 1 || degree > 3 || uv_out == nullptr) return false;
  const int ctrl_count = static_cast<int>(ctrl_uv.size() / 2);
  if (ctrl_count <= degree ||
      static_cast<int>(knots.size()) != ctrl_count + degree + 1 ||
      !std::isfinite(t)) {
    return false;
  }
  const double tc = std::clamp(t, knots[static_cast<std::size_t>(degree)],
                               knots[static_cast<std::size_t>(ctrl_count)]);
  const int span = find_knot_span(degree, ctrl_count, knots.data(), tc);
  double basis[8]{};
  bspline_basis(degree, span, knots.data(), tc, basis);
  double u = 0.0, v = 0.0;
  for (int j = 0; j <= degree; ++j) {
    const std::size_t idx = static_cast<std::size_t>(span - degree + j);
    u += basis[j] * ctrl_uv[idx * 2 + 0];
    v += basis[j] * ctrl_uv[idx * 2 + 1];
  }
  uv_out[0] = clean_zero(u);
  uv_out[1] = clean_zero(v);
  return std::isfinite(uv_out[0]) && std::isfinite(uv_out[1]);
}

PCurveRecoverResult recover_certified_pcurve(
    const CadGeometry& geom, int32_t curve_node, double t0, double t1, int32_t surface_node,
    const double uv_lo[2], const double uv_hi[2], const double periods[2], const double* coeff_lo,
    const double* coeff_hi, int64_t coeff_count, const PCurveRecoverOptions& opts) {
  PCurveRecoverResult out{};
  const GradualNearestScope fp_scope;
  if (!fp_scope.established()) {
    out.status = PCurveRecoverStatus::kUnresolved;
    return out;
  }

  // Input contract validation.
  const phx_mc_cad_model& m = geom.model();
  if (curve_node < 0 || curve_node >= m.node_count || surface_node < 0 ||
      surface_node >= m.node_count || uv_lo == nullptr || uv_hi == nullptr ||
      !std::isfinite(t0) || !std::isfinite(t1) || !(t0 < t1) ||
      !std::isfinite(opts.max_healing_tolerance) || opts.max_healing_tolerance < 0.0 ||
      opts.min_samples < 2 || opts.max_samples < opts.min_samples || opts.degree < 1 ||
      opts.degree > 3 || opts.cert_max_depth < 0 || opts.cert_max_depth > 24 ||
      coeff_count < m.node_real_offsets[m.node_count] ||
      (coeff_count > 0 && (coeff_lo == nullptr || coeff_hi == nullptr))) {
    out.status = PCurveRecoverStatus::kInvalidInput;
    return out;
  }
  const Node& cnode = geom.node(curve_node);
  const Node& snode = geom.node(surface_node);
  if (cnode.inputs != 1 || cnode.outputs != 3 || snode.inputs != 2 || snode.outputs != 3) {
    out.status = PCurveRecoverStatus::kInvalidInput;
    return out;
  }
  for (int a = 0; a < 2; ++a) {
    if (std::isnan(uv_lo[a]) || std::isnan(uv_hi[a]) || !(uv_lo[a] <= uv_hi[a])) {
      out.status = PCurveRecoverStatus::kInvalidInput;
      return out;
    }
    if (periods != nullptr && (!std::isfinite(periods[a]) || periods[a] < 0.0)) {
      out.status = PCurveRecoverStatus::kInvalidInput;
      return out;
    }
  }

  const SurfaceDomainInfo dom = analyze_surface_domain(geom, surface_node, uv_lo, uv_hi, periods);

  // Collect curve representation breakpoints mapped into [t0, t1].
  std::vector<double> rel_breaks;
  int curve_deg = 1;
  geom.curve_breakpoints(curve_node, t0, t1, rel_breaks, curve_deg);
  std::vector<double> curve_breaks;
  curve_breaks.reserve(rel_breaks.size());
  for (double s : rel_breaks) {
    const double t = t0 + s * (t1 - t0);
    if (t > t0 && t < t1) curve_breaks.push_back(t);
  }
  std::sort(curve_breaks.begin(), curve_breaks.end());
  curve_breaks.erase(std::unique(curve_breaks.begin(), curve_breaks.end()), curve_breaks.end());

  // Build initial parameter grid with at least opts.min_samples points (plus breakpoints).
  const int32_t init_n = std::clamp(opts.min_samples, 2, opts.max_samples);
  std::vector<double> ts;
  ts.reserve(static_cast<std::size_t>(init_n) + curve_breaks.size());
  for (int32_t i = 0; i < init_n; ++i) {
    const double s = static_cast<double>(i) / static_cast<double>(init_n - 1);
    ts.push_back(t0 + s * (t1 - t0));
  }
  ts.front() = t0;
  ts.back() = t1;
  for (double brk : curve_breaks) {
    bool near = false;
    for (double t : ts) {
      if (std::fabs(t - brk) <= 1e-12 * (t1 - t0)) {
        near = true;
        break;
      }
    }
    if (!near && static_cast<int32_t>(ts.size()) < opts.max_samples) ts.push_back(brk);
  }
  std::sort(ts.begin(), ts.end());

  EvaluationWorkspace pt_ws;
  IntervalEvaluationWorkspace iv_ws;
  bind_interval_workspace(iv_ws, coeff_lo, coeff_hi, coeff_count);

  // Helper to track continuously across all ts[0..n-1].
  auto track_full_sequence = [&](const std::vector<double>& params,
                                 std::vector<std::array<double, 2>>& uvs,
                                 std::vector<int>& pole_kinds, double& max_pt_res) -> bool {
    const std::size_t n = params.size();
    uvs.assign(n, {0.0, 0.0});
    pole_kinds.assign(n, 0);
    max_pt_res = 0.0;

    // Seed at the first non-pole sample (preferring index 0).
    std::size_t seed_idx = n;
    for (std::size_t k = 0; k < n; ++k) {
      double p3[3];
      if (!geom.jets(curve_node, &params[k], 0, p3, pt_ws)) return false;
      double uv[2] = {0.0, 0.0};
      double res = 0.0;
      int pkind = 0;
      if (!general_project_point(geom, surface_node, p3, dom, uv, res, pkind, pt_ws, iv_ws)) {
        return false;
      }
      uvs[k] = {uv[0], uv[1]};
      pole_kinds[k] = pkind;
      max_pt_res = std::max(max_pt_res, res);
      if (pkind == 0) {
        seed_idx = k;
        break;
      }
    }

    if (seed_idx == n) {
      // Every sample lies at a pole (constant pole curve).
      return true;
    }

    // Track backward from seed_idx down to 0 (if t0 was at a pole).
    for (std::size_t k = seed_idx; k > 0; --k) {
      double uv[2] = {0.0, 0.0};
      double res = 0.0;
      int pkind = 0;
      if (!track_step(geom, curve_node, surface_node, dom, params[k], uvs[k].data(), params[k - 1],
                      uv, res, pkind, opts.max_healing_tolerance, pt_ws, iv_ws)) {
        return false;
      }
      uvs[k - 1] = {uv[0], uv[1]};
      pole_kinds[k - 1] = pkind;
      max_pt_res = std::max(max_pt_res, res);
    }

    // Track forward from seed_idx to n - 1.
    for (std::size_t k = seed_idx; k + 1 < n; ++k) {
      double uv[2] = {0.0, 0.0};
      double res = 0.0;
      int pkind = 0;
      if (!track_step(geom, curve_node, surface_node, dom, params[k], uvs[k].data(), params[k + 1],
                      uv, res, pkind, opts.max_healing_tolerance, pt_ws, iv_ws)) {
        return false;
      }
      uvs[k + 1] = {uv[0], uv[1]};
      pole_kinds[k + 1] = pkind;
      max_pt_res = std::max(max_pt_res, res);
    }

    // Assign smooth free azimuths at any pole samples.
    assign_pole_azimuths(geom, curve_node, surface_node, dom, params, uvs, pole_kinds,
                         opts.max_healing_tolerance, pt_ws, iv_ws);
    return true;
  };

  std::vector<std::array<double, 2>> uvs;
  std::vector<int> pole_kinds;
  double max_pt_res = 0.0;
  if (!track_full_sequence(ts, uvs, pole_kinds, max_pt_res)) {
    out.status = PCurveRecoverStatus::kUnresolved;
    return out;
  }

  // Adaptive B-spline fitting & whole-domain interval certification loop.
  std::vector<double> knots;
  std::vector<double> ctrl_uv;
  int fit_deg = std::min(opts.degree, static_cast<int32_t>(ts.size()) - 1);
  WholeDomainCert cert{};

  for (int round = 0; round < 8; ++round) {
    fit_deg = std::min(opts.degree, static_cast<int32_t>(ts.size()) - 1);
    if (!fit_clamped_bspline_2d(fit_deg, ts, uvs, knots, ctrl_uv)) {
      out.status = PCurveRecoverStatus::kUnresolved;
      return out;
    }

    cert = certify_pcurve_whole_domain(
        geom, curve_node, surface_node, fit_deg, knots, ctrl_uv, curve_breaks, coeff_lo, coeff_hi,
        coeff_count, opts.max_healing_tolerance, opts.cert_max_depth, opts.parallelism);
    if (!cert.valid) {
      out.status = PCurveRecoverStatus::kUnresolved;
      return out;
    }
    if (cert.max_upper <= opts.max_healing_tolerance) break;

    // If the true projected point gap already exceeds max_healing_tolerance, refining the spline
    // cannot reduce the geometric distance between C_3d and S; return fail-closed immediately.
    if (max_pt_res > opts.max_healing_tolerance * 1.01 &&
        cert.max_lower > opts.max_healing_tolerance) {
      break;
    }

    if (static_cast<int32_t>(ts.size()) >= opts.max_samples) break;

    // Adaptively insert midpoints of every sample interval [ts[k], ts[k+1]] overlapping a
    // failing certification span (guaranteed strictly new, including end spans [t0, t2]).
    std::vector<double> new_ts;
    for (std::size_t i = 0; i < cert.sub_res.size(); ++i) {
      if (cert.sub_res[i].max_upper <= opts.max_healing_tolerance) continue;
      const double sa = cert.sub_a[i];
      const double sb = cert.sub_b[i];
      for (std::size_t k = 0; k + 1 < ts.size(); ++k) {
        if (ts[k + 1] > sa && ts[k] < sb) {
          const double mid = 0.5 * (ts[k] + ts[k + 1]);
          if (mid > ts[k] && mid < ts[k + 1]) new_ts.push_back(mid);
        }
      }
    }
    std::sort(new_ts.begin(), new_ts.end());
    new_ts.erase(std::unique(new_ts.begin(), new_ts.end()), new_ts.end());
    if (new_ts.empty()) break;

    // Merge new parameters into ts (respecting max_samples budget).
    std::size_t added = 0;
    for (double nt : new_ts) {
      if (static_cast<int32_t>(ts.size()) >= opts.max_samples) break;
      const auto it = std::lower_bound(ts.begin(), ts.end(), nt);
      const bool dup_right = (it != ts.end() && std::fabs(*it - nt) <= 1e-13 * (t1 - t0));
      const bool dup_left = (it != ts.begin() && std::fabs(*(it - 1) - nt) <= 1e-13 * (t1 - t0));
      if (dup_left || dup_right) continue;

      const std::size_t ins_pos = static_cast<std::size_t>(it - ts.begin());
      const std::size_t ref_pos = (ins_pos > 0) ? (ins_pos - 1) : 0;
      double nuv[2] = {0.0, 0.0};
      double nres = 0.0;
      int npk = 0;
      if (!track_step(geom, curve_node, surface_node, dom, ts[ref_pos], uvs[ref_pos].data(), nt,
                      nuv, nres, npk, opts.max_healing_tolerance, pt_ws, iv_ws)) {
        continue;
      }
      ts.insert(ts.begin() + static_cast<std::ptrdiff_t>(ins_pos), nt);
      uvs.insert(uvs.begin() + static_cast<std::ptrdiff_t>(ins_pos), {nuv[0], nuv[1]});
      pole_kinds.insert(pole_kinds.begin() + static_cast<std::ptrdiff_t>(ins_pos), npk);
      max_pt_res = std::max(max_pt_res, nres);
      ++added;
    }
    if (added == 0) break;
    assign_pole_azimuths(geom, curve_node, surface_node, dom, ts, uvs, pole_kinds,
                         opts.max_healing_tolerance, pt_ws, iv_ws);
  }

  // Detect pole contact and periodic seam crossings.
  bool touches_pole = false;
  for (int pk : pole_kinds) {
    if (pk != 0) {
      touches_pole = true;
      break;
    }
  }
  bool crosses_seam = false;
  for (int a = 0; a < 2; ++a) {
    if (!(dom.periods[a] > 0.0)) continue;
    const double P = dom.periods[a];
    const double base = std::isfinite(dom.uv_lo[a]) ? dom.uv_lo[a] : 0.0;
    double lo = std::numeric_limits<double>::infinity();
    double hi = -std::numeric_limits<double>::infinity();
    for (const auto& uv : uvs) {
      lo = std::min(lo, uv[static_cast<std::size_t>(a)]);
      hi = std::max(hi, uv[static_cast<std::size_t>(a)]);
    }
    const double eps = 1e-11 * P;
    if (hi - lo > 2.0 * eps) {
      const double sheet_lo = std::floor((lo + eps - base) / P);
      const double sheet_hi = std::floor((hi - eps - base) / P);
      if (sheet_lo != sheet_hi) crosses_seam = true;
    }
  }

  out.degree = fit_deg;
  out.knots = std::move(knots);
  out.ctrl_uv = std::move(ctrl_uv);
  out.certified_max_gap = cert.max_upper;
  out.crosses_seam = crosses_seam;
  out.touches_pole = touches_pole;
  out.status = (cert.max_upper <= opts.max_healing_tolerance)
                   ? PCurveRecoverStatus::kCertified
                   : PCurveRecoverStatus::kToleranceExceeded;
  return out;
}

// =================================================== Public API: Topology Healing

int32_t heal_brep_session(const brep::BrepSession& input, const HealingOptions& opts,
                          brep::BrepSession& output, HealingReport& report) {
  report = HealingReport{};
  const GradualNearestScope fp_scope;
  if (!fp_scope.established()) {
    report.succeeded = false;
    report.reason = "failed to establish round-to-nearest floating-point mode";
    return PHX_MC_INTERNAL_ERROR;
  }
  if (!std::isfinite(opts.max_healing_tolerance) || opts.max_healing_tolerance < 0.0 ||
      !std::isfinite(opts.min_edge_length) || opts.min_edge_length < 0.0 ||
      opts.parallelism < 1) {
    report.succeeded = false;
    report.reason = "invalid healing options";
    return PHX_MC_INVALID_ARGUMENT;
  }

  EditableBrep brep;
  brep.load(input);

  if (opts.stitch_gaps) {
    run_stitch_gapped_topology(brep, opts, report);
  }
  if (opts.collapse_micro_edges) {
    run_collapse_micro_edges(brep, opts, report);
  }
  if (opts.remove_sliver_faces) {
    run_remove_sliver_faces(brep, opts, report);
  }
  if (opts.normalize_periodic_seams) {
    run_normalize_periodic_seams(brep, opts, report);
  }
  if (opts.orient_shells) {
    run_orient_general_shells(brep, opts, report);
  }

  compute_vertex_displacements(brep, report);

  const bool topology_changed = opts.stitch_gaps || opts.collapse_micro_edges ||
                                opts.remove_sliver_faces || opts.orient_shells;
  const std::vector<int32_t> emap = brep.export_to(output, topology_changed, opts.parallelism);

  // Report any remaining unhealed open edges (in compacted output edge ID order).
  const auto final_uses = compute_edge_uses(brep);
  for (std::size_t e = 0; e < brep.edges.size(); ++e) {
    if (!brep.edges[e].alive || brep.edges[e].degenerate || brep.edges[e].v0 == brep.edges[e].v1) {
      continue;
    }
    if (final_uses[e].total == 1 && emap[e] >= 0) {
      report.unhealed_open_edges.push_back(emap[e]);
    }
  }
  std::sort(report.unhealed_open_edges.begin(), report.unhealed_open_edges.end());

  if (opts.stitch_gaps && !report.unhealed_open_edges.empty()) {
    report.succeeded = false;
    report.reason = "unhealed open edges exceed max_healing_tolerance";
    return PHX_MC_UNRESOLVED;
  }

  report.succeeded = true;
  report.reason.clear();
  return PHX_MC_OK;
}

int32_t stitch_gapped_topology(const brep::BrepSession& input, const HealingOptions& opts,
                               brep::BrepSession& output, HealingReport& report) {
  HealingOptions pass{};
  pass.max_healing_tolerance = opts.max_healing_tolerance;
  pass.stitch_gaps = true;
  pass.parallelism = opts.parallelism;
  return heal_brep_session(input, pass, output, report);
}

int32_t collapse_micro_edges(const brep::BrepSession& input, const HealingOptions& opts,
                             brep::BrepSession& output, HealingReport& report) {
  HealingOptions pass{};
  pass.max_healing_tolerance = opts.max_healing_tolerance;
  pass.min_edge_length = opts.min_edge_length;
  pass.collapse_micro_edges = true;
  pass.parallelism = opts.parallelism;
  return heal_brep_session(input, pass, output, report);
}

int32_t remove_sliver_faces(const brep::BrepSession& input, const HealingOptions& opts,
                            brep::BrepSession& output, HealingReport& report) {
  HealingOptions pass{};
  pass.max_healing_tolerance = opts.max_healing_tolerance;
  pass.remove_sliver_faces = true;
  pass.parallelism = opts.parallelism;
  return heal_brep_session(input, pass, output, report);
}

int32_t normalize_periodic_seams(const brep::BrepSession& input, const HealingOptions& opts,
                                 brep::BrepSession& output, HealingReport& report) {
  HealingOptions pass{};
  pass.max_healing_tolerance = opts.max_healing_tolerance;
  pass.normalize_periodic_seams = true;
  pass.parallelism = opts.parallelism;
  return heal_brep_session(input, pass, output, report);
}

int32_t orient_general_shells(const brep::BrepSession& input, const HealingOptions& opts,
                              brep::BrepSession& output, HealingReport& report) {
  HealingOptions pass{};
  pass.max_healing_tolerance = opts.max_healing_tolerance;
  pass.orient_shells = true;
  pass.parallelism = opts.parallelism;
  return heal_brep_session(input, pass, output, report);
}

}  // namespace phx::mc::cad
