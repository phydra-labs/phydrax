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

#include "cad_bspline_eval.hpp"
#include "cad_krawczyk.hpp"
#include "cad_math.hpp"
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
using remesh::finite;
using remesh::Interval;
using remesh::IntervalVector;
using remesh::multiply;
using remesh::norm_lower;
using remesh::norm_upper;
using remesh::point;
using remesh::subtract;

constexpr double kPi = 2.0 * elementary::constants::kHalfPi.high;

inline bool solve_3x3(const double col0[3], const double col1[3], const double col2[3],
                      const double rhs[3], double sol[3]) noexcept {
  const double m[9] = {
      col0[0], col1[0], col2[0], col0[1], col1[1], col2[1], col0[2], col1[2], col2[2],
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
                         const SurfaceDomainInfo& dom, double uv_out[2], bool& is_pole,
                         EvaluationWorkspace& ws) {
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
          for (int k = 0; k < 18; ++k)
            jet[k] = next_jet[k];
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
    const KrawczykStatus ns = krawczyk_point_projection_2d(geom, surface_node, target, kbox.lower,
                                                           kbox.upper, iv_ws, next);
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
  if (closed_form_project(geom, surface_node, target, dom, cf_uv, cf_pole, pt_ws)) {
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
                         double t, const double uv[2], double duv_dt[2], EvaluationWorkspace& ws) {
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
                const SurfaceDomainInfo& dom, double t_prev, const double uv_prev[2], double t_next,
                double uv_out[2], double& residual_out, int& pole_kind_out, double tol_hint,
                EvaluationWorkspace& pt_ws, IntervalEvaluationWorkspace& iv_ws) {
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
    if (track_step(geom, curve_node, surface_node, dom, ts[adj], uvs[adj].data(), t2, uv2, r2, pk2,
                   tol_hint, pt_ws, iv_ws) &&
        pk2 == 0 &&
        track_step(geom, curve_node, surface_node, dom, t2, uv2, t1, uv1, r1, pk1, tol_hint, pt_ws,
                   iv_ws) &&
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
  for (int i = 0; i <= degree; ++i)
    knots_out[static_cast<std::size_t>(i)] = t0;
  for (int j = 1; j <= n - degree - 1; ++j) {
    double sum = 0.0;
    for (int i = j; i < j + degree; ++i)
      sum += params[static_cast<std::size_t>(i)];
    knots_out[static_cast<std::size_t>(j + degree)] = sum / static_cast<double>(degree);
  }
  for (int i = n; i <= n + degree; ++i)
    knots_out[static_cast<std::size_t>(i)] = t1;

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
    const int span = find_knot_span(knots_out.data(), degree, n, t);
    double basis[8]{};
    bspline_basis(knots_out.data(), span, degree, t, basis);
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
      for (int c = k; c <= max_col; ++c)
        std::swap(at(k, c), at(piv, c));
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
    ctrl_uv_out[static_cast<std::size_t>(i) * 2 + 0] =
        clean_zero(sol_u[static_cast<std::size_t>(i)]);
    ctrl_uv_out[static_cast<std::size_t>(i) * 2 + 1] =
        clean_zero(sol_v[static_cast<std::size_t>(i)]);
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
    for (int j = 1; j < degree; ++j)
      t[j] = t[j + 1];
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
    for (int j = 2 * degree; j > degree + 1; --j)
      t[j] = t[j - 1];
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
// Uses exact identity shortcuts at s = 0, 1 and intersects each convex combination step with the
// operand hull so outward rounding cannot leak outside the original control-point convex hull.
void restrict_bernstein_iv(const Interval* in, int degree, double alpha, double beta,
                           Interval* out) noexcept {
  if (degree <= 0) {
    out[0] = in[0];
    return;
  }
  for (int k = 0; k <= degree; ++k) {
    Interval work[4];
    for (int i = 0; i <= degree; ++i)
      work[i] = in[i];
    for (int step = 0; step < degree; ++step) {
      const double s = (step < degree - k) ? alpha : beta;
      if (s == 0.0) {
        continue;
      }
      if (s == 1.0) {
        for (int i = 0; i < degree - step; ++i)
          work[i] = work[i + 1];
        continue;
      }
      const Interval w = point(s);
      const Interval om = subtract(point(1.0), w);
      for (int i = 0; i < degree - step; ++i) {
        const double hull_lo = std::min(work[i].lower, work[i + 1].lower);
        const double hull_hi = std::max(work[i].upper, work[i + 1].upper);
        Interval next = add(multiply(om, work[i]), multiply(w, work[i + 1]));
        if (s > 0.0 && s < 1.0 && finite(next)) {
          next.lower = std::max(next.lower, hull_lo);
          next.upper = std::min(next.upper, hull_hi);
        }
        work[i] = next;
      }
    }
    out[k] = work[0];
  }
}

Interval bernstein_hull_iv(const Interval* coeffs, int degree, double alpha, double beta) noexcept {
  Interval restricted[4];
  restrict_bernstein_iv(coeffs, degree, alpha, beta, restricted);
  Interval hull = restricted[0];
  for (int i = 1; i <= degree; ++i)
    hull = interval_hull(hull, restricted[i]);
  return hull;
}

Interval eval_bernstein_iv(const Interval* coeffs, int degree, const Interval& s) noexcept {
  if (degree <= 0) return coeffs[0];
  if (s.lower == 0.0 && s.upper == 0.0) return coeffs[0];
  if (s.lower == 1.0 && s.upper == 1.0) return coeffs[degree];
  Interval work[4];
  for (int i = 0; i <= degree; ++i)
    work[i] = coeffs[i];
  const bool in_unit = (s.lower >= 0.0 && s.upper <= 1.0);
  const Interval om = subtract(point(1.0), s);
  for (int step = 0; step < degree; ++step) {
    for (int i = 0; i < degree - step; ++i) {
      const double hull_lo = std::min(work[i].lower, work[i + 1].lower);
      const double hull_hi = std::max(work[i].upper, work[i + 1].upper);
      Interval next = add(multiply(om, work[i]), multiply(s, work[i + 1]));
      if (in_unit && finite(next)) {
        next.lower = std::max(next.lower, hull_lo);
        next.upper = std::min(next.upper, hull_hi);
      }
      work[i] = next;
    }
  }
  return work[0];
}

// Determines guaranteed C^k smoothness order (0, 1, or 2) of a CAD curve over [t_lo, t_hi].
int curve_smoothness_order(const CadGeometry& geom, int32_t node_idx, double t_lo, double t_hi,
                           IntervalEvaluationWorkspace* iv_ws = nullptr) {
  const Node& node = geom.node(node_idx);
  switch (node.kind) {
    case PHX_MC_CAD_NODE_TEMPLATE:
      return 2;
    case PHX_MC_CAD_NODE_AFFINE:
      return curve_smoothness_order(geom, static_cast<int32_t>(node.integers[0]), t_lo, t_hi,
                                    iv_ws);
    case PHX_MC_CAD_NODE_OFFSET_CURVE: {
      const int base =
          curve_smoothness_order(geom, static_cast<int32_t>(node.integers[0]), t_lo, t_hi, iv_ws);
      return std::max(0, base - 1);
    }
    case PHX_MC_CAD_NODE_REPARAMETERIZED: {
      const double delta = node.reals[1] - node.reals[0];
      const bool reversed = node.integers[1] != 0;
      const double s0 = node.reals[0] + (reversed ? (1.0 - t_lo) : t_lo) * delta;
      const double s1 = node.reals[0] + (reversed ? (1.0 - t_hi) : t_hi) * delta;
      return curve_smoothness_order(geom, static_cast<int32_t>(node.integers[0]), std::min(s0, s1),
                                    std::max(s0, s1), iv_ws);
    }
    case PHX_MC_CAD_NODE_BSPLINE_CURVE: {
      const int p = static_cast<int>(node.integers[0]);
      const int n = static_cast<int>(node.integers[1]);
      const double* kv = node.reals;
      int order = 2;
      if (t_lo < kv[p] || t_hi > kv[n]) order = std::min(order, 1);
      int i = p + 1;
      while (i < n) {
        const double val = kv[i];
        int j = i + 1;
        while (j < n && kv[j] == val)
          ++j;
        const int mult = j - i;
        if (val > t_lo && val < t_hi) {
          order = std::min(order, std::max(0, p - mult));
        }
        i = j;
      }
      return order;
    }
    case PHX_MC_CAD_NODE_ISOPARAMETRIC: {
      const int fixed = static_cast<int>(node.integers[1]);
      double s_lo[2], s_hi[2];
      s_lo[fixed] = s_hi[fixed] = node.reals[0];
      s_lo[1 - fixed] = t_lo;
      s_hi[1 - fixed] = t_hi;
      return surface_smoothness_order(geom, static_cast<int32_t>(node.integers[0]), s_lo, s_hi,
                                      /*allow_swept_c1=*/true);
    }
    case PHX_MC_CAD_NODE_SURFACE_MAPPED: {
      const int32_t host_id = static_cast<int32_t>(node.integers[0]);
      const int32_t pcurve_id = static_cast<int32_t>(node.integers[1]);
      const int p_ord = curve_smoothness_order(geom, pcurve_id, t_lo, t_hi, iv_ws);
      if (p_ord == 0) return 0;
      const Node& host = geom.node(host_id);
      if (host.kind == PHX_MC_CAD_NODE_TEMPLATE) return p_ord;
      if (iv_ws != nullptr) {
        double p_lo[2]{}, p_hi[2]{};
        if (eval_interval_jets_tight(geom, pcurve_id, &t_lo, &t_hi, 0, p_lo, p_hi, *iv_ws) &&
            std::isfinite(p_lo[0]) && std::isfinite(p_hi[0]) && std::isfinite(p_lo[1]) &&
            std::isfinite(p_hi[1])) {
          return std::min(p_ord, surface_smoothness_order(geom, host_id, p_lo, p_hi,
                                                          /*allow_swept_c1=*/true));
        }
      }
      return 0;
    }
    case PHX_MC_CAD_NODE_INTERSECTION:
      return 1;
    default:
      return 0;
  }
}

void collect_surface_axis_breaks(const CadGeometry& geom, int32_t surf_idx, int free_axis,
                                 double t0, double t1, std::vector<double>& out) {
  const Node& node = geom.node(surf_idx);
  switch (node.kind) {
    case PHX_MC_CAD_NODE_BSPLINE_SURFACE: {
      const int p = static_cast<int>(node.integers[0]);
      const int q = static_cast<int>(node.integers[1]);
      const int nu = static_cast<int>(node.integers[2]);
      const int nv = static_cast<int>(node.integers[3]);
      const double* kv = (free_axis == 0) ? node.reals : (node.reals + nu + p + 1);
      const int count = (free_axis == 0) ? (nu + p + 1) : (nv + q + 1);
      for (int i = 0; i < count; ++i) {
        if (kv[i] > t0 && kv[i] < t1) out.push_back(kv[i]);
      }
      break;
    }
    case PHX_MC_CAD_NODE_TSPLINE_SURFACE: {
      const auto& brks = (free_axis == 0) ? node.u_breaks : node.v_breaks;
      for (double v : brks) {
        if (v > t0 && v < t1) out.push_back(v);
      }
      break;
    }
    case PHX_MC_CAD_NODE_AFFINE:
    case PHX_MC_CAD_NODE_OFFSET_SURFACE:
      collect_surface_axis_breaks(geom, static_cast<int32_t>(node.integers[0]), free_axis, t0, t1,
                                  out);
      break;
    default:
      break;
  }
}

// Collect exact breakpoints in [t0, t1] directly without (knot - t0)/(t1 - t0) ULP drift,
// including ISOPARAMETRIC host surface knots and SURFACE_MAPPED p-curve knots.
void collect_curve_breakpoints_exact(const CadGeometry& geom, int32_t node_idx, double t0,
                                     double t1, std::vector<double>& out) {
  const Node& node = geom.node(node_idx);
  switch (node.kind) {
    case PHX_MC_CAD_NODE_BSPLINE_CURVE: {
      const int64_t knot_count = node.integers[0] + node.integers[1] + 1;
      for (int64_t i = 0; i < knot_count; ++i) {
        const double val = node.reals[i];
        if (val > t0 && val < t1) out.push_back(val);
      }
      break;
    }
    case PHX_MC_CAD_NODE_AFFINE:
    case PHX_MC_CAD_NODE_OFFSET_CURVE:
      collect_curve_breakpoints_exact(geom, static_cast<int32_t>(node.integers[0]), t0, t1, out);
      break;
    case PHX_MC_CAD_NODE_SURFACE_MAPPED:
      collect_curve_breakpoints_exact(geom, static_cast<int32_t>(node.integers[1]), t0, t1, out);
      break;
    case PHX_MC_CAD_NODE_ISOPARAMETRIC: {
      const int free_axis = 1 - static_cast<int>(node.integers[1]);
      collect_surface_axis_breaks(geom, static_cast<int32_t>(node.integers[0]), free_axis, t0, t1,
                                  out);
      break;
    }
    case PHX_MC_CAD_NODE_REPARAMETERIZED: {
      const double delta = node.reals[1] - node.reals[0];
      if (delta == 0.0) break;
      const bool reversed = node.integers[1] != 0;
      const double s0 = node.reals[0] + (reversed ? (1.0 - t0) : t0) * delta;
      const double s1 = node.reals[0] + (reversed ? (1.0 - t1) : t1) * delta;
      std::vector<double> child_brks;
      collect_curve_breakpoints_exact(geom, static_cast<int32_t>(node.integers[0]),
                                      std::min(s0, s1), std::max(s0, s1), child_brks);
      for (double sb : child_brks) {
        const double u = (sb - node.reals[0]) / delta;
        const double tb = reversed ? (1.0 - u) : u;
        if (tb > t0 && tb < t1) out.push_back(tb);
      }
      break;
    }
    default: {
      std::vector<double> rel;
      int deg = 1;
      geom.curve_breakpoints(node_idx, t0, t1, rel, deg);
      for (double s : rel) {
        const double t = t0 + s * (t1 - t0);
        if (t > t0 && t < t1) out.push_back(t);
      }
      break;
    }
  }
}

struct GapBound {
  double upper = std::numeric_limits<double>::infinity();
  double lower = 0.0;
  bool valid = false;
};

// Rigorous outward-rounded gap bound on sub-interval [a, b] subseteq [span.t_lo, span.t_hi]:
// combines 0th-order direct enclosure, 1st-order Mean-Value form, and 2nd-order Taylor form
// (gated by certified surface AND curve smoothness) over the Bernstein convex hull of p([a, b]).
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

  const int max_smooth =
      std::min(surface_smoothness_order(geom, surface_node, uv_lo, uv_hi, /*allow_swept_c1=*/true),
               curve_smoothness_order(geom, curve_node, a, b, &iv_ws));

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
            const Interval gpm =
                subtract(Interval{cm_lo[3 + c], cm_hi[3 + c]},
                         add(multiply(Interval{sm_lo[3 + c], sm_hi[3 + c]}, dpm_u),
                             multiply(Interval{sm_lo[6 + c], sm_hi[6 + c]}, dpm_v)));
            const Interval su{s_lo[3 + c], s_hi[3 + c]};
            const Interval sv{s_lo[6 + c], s_hi[6 + c]};
            const Interval suu{s_lo[9 + c], s_hi[9 + c]};
            const Interval suv{s_lo[12 + c], s_hi[12 + c]};
            const Interval svv{s_lo[15 + c], s_hi[15 + c]};
            const Interval s_dd =
                add(add(add(multiply(suu, u1_sq), multiply(suv, two_u1v1)), multiply(svv, v1_sq)),
                    add(multiply(su, d2uv_hull[0]), multiply(sv, d2uv_hull[1])));
            const Interval gpp = subtract(Interval{c_lo[6 + c], c_hi[6 + c]}, s_dd);
            const Interval t2_enc = add(add(g_mid[static_cast<std::size_t>(c)], multiply(gpm, dt)),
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
        (gb.lower > target_tol) && (gb.upper <= std::max(gb.lower * 1.05, gb.lower + 1e-7));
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

// Bounds ||C_3d(t) - S(p_node(t))|| over [a, b] for any 1D->2D CadGeometry pcurve_node.
GapBound bound_node_subinterval(const CadGeometry& geom, int32_t curve_node, int32_t pcurve_node,
                                int32_t surface_node, double a, double b,
                                IntervalEvaluationWorkspace& iv_ws) {
  GapBound res{};
  const int p_smooth = curve_smoothness_order(geom, pcurve_node, a, b, &iv_ws);
  const int c_smooth = curve_smoothness_order(geom, curve_node, a, b, &iv_ws);
  double p_lo[6]{}, p_hi[6]{};
  int p_order = p_smooth;
  bool p_ok = false;
  while (p_order >= 0) {
    if (eval_interval_jets_tight(geom, pcurve_node, &a, &b, p_order, p_lo, p_hi, iv_ws)) {
      p_ok = true;
      break;
    }
    --p_order;
  }
  if (!p_ok) return res;
  const Interval uv_hull[2] = {{p_lo[0], p_hi[0]}, {p_lo[1], p_hi[1]}};
  if (!finite(uv_hull[0]) || !finite(uv_hull[1])) return res;
  const double uv_lo[2] = {uv_hull[0].lower, uv_hull[1].lower};
  const double uv_hi[2] = {uv_hull[0].upper, uv_hull[1].upper};

  const int s_smooth =
      surface_smoothness_order(geom, surface_node, uv_lo, uv_hi, /*allow_swept_c1=*/true);
  int box_order = std::min({p_order, c_smooth, s_smooth});
  double c_lo[9]{}, c_hi[9]{}, s_lo[18]{}, s_hi[18]{};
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

  IntervalVector g_enc;
  for (int c = 0; c < 3; ++c) {
    g_enc[static_cast<std::size_t>(c)] =
        subtract(Interval{c_lo[c], c_hi[c]}, Interval{s_lo[c], s_hi[c]});
    if (!finite(g_enc[static_cast<std::size_t>(c)])) return res;
  }

  const double m = interval_midpoint({a, b});
  const int mid_req = (box_order >= 2) ? 1 : 0;
  double pm_lo[4]{}, pm_hi[4]{}, cm_lo[6]{}, cm_hi[6]{}, sm_lo[9]{}, sm_hi[9]{};
  int mid_order = mid_req;
  bool mid_ok = false;
  while (mid_order >= 0) {
    if (eval_interval_jets_tight(geom, pcurve_node, &m, &m, mid_order, pm_lo, pm_hi, iv_ws) &&
        finite(Interval{pm_lo[0], pm_hi[0]}) && finite(Interval{pm_lo[1], pm_hi[1]}) &&
        eval_interval_jets_tight(geom, curve_node, &m, &m, mid_order, cm_lo, cm_hi, iv_ws) &&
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
      if (box_order >= 1) {
        const Interval duv_hull[2] = {{p_lo[2], p_hi[2]}, {p_lo[3], p_hi[3]}};
        if (finite(duv_hull[0]) && finite(duv_hull[1])) {
          for (int c = 0; c < 3; ++c) {
            const Interval cp{c_lo[3 + c], c_hi[3 + c]};
            const Interval su{s_lo[3 + c], s_hi[3 + c]};
            const Interval sv{s_lo[6 + c], s_hi[6 + c]};
            const Interval gp =
                subtract(cp, add(multiply(su, duv_hull[0]), multiply(sv, duv_hull[1])));
            const Interval mvt = add(g_mid[static_cast<std::size_t>(c)], multiply(gp, dt));
            Interval inter;
            if (finite(mvt) && interval_intersect(g_enc[static_cast<std::size_t>(c)], mvt, inter)) {
              g_enc[static_cast<std::size_t>(c)] = inter;
            }
          }
          if (box_order >= 2 && mid_order >= 1) {
            const Interval d2uv_hull[2] = {{p_lo[4], p_hi[4]}, {p_lo[5], p_hi[5]}};
            const Interval dpm_u{pm_lo[2], pm_hi[2]};
            const Interval dpm_v{pm_lo[3], pm_hi[3]};
            if (finite(d2uv_hull[0]) && finite(d2uv_hull[1]) && finite(dpm_u) && finite(dpm_v)) {
              const Interval half_dt2 = multiply(point(0.5), interval_sq(dt));
              const Interval u1_sq = interval_sq(duv_hull[0]);
              const Interval v1_sq = interval_sq(duv_hull[1]);
              const Interval two_u1v1 = multiply(point(2.0), multiply(duv_hull[0], duv_hull[1]));
              for (int c = 0; c < 3; ++c) {
                const Interval gpm =
                    subtract(Interval{cm_lo[3 + c], cm_hi[3 + c]},
                             add(multiply(Interval{sm_lo[3 + c], sm_hi[3 + c]}, dpm_u),
                                 multiply(Interval{sm_lo[6 + c], sm_hi[6 + c]}, dpm_v)));
                const Interval su{s_lo[3 + c], s_hi[3 + c]};
                const Interval sv{s_lo[6 + c], s_hi[6 + c]};
                const Interval suu{s_lo[9 + c], s_hi[9 + c]};
                const Interval suv{s_lo[12 + c], s_hi[12 + c]};
                const Interval svv{s_lo[15 + c], s_hi[15 + c]};
                const Interval s_dd = add(
                    add(add(multiply(suu, u1_sq), multiply(suv, two_u1v1)), multiply(svv, v1_sq)),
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
    }
  }

  res.upper = norm_upper(g_enc);
  res.valid = std::isfinite(res.upper);
  return res;
}

SpanCertResult certify_single_node_span(const CadGeometry& geom, int32_t curve_node,
                                        int32_t pcurve_node, int32_t surface_node, double a0,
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
        bound_node_subinterval(geom, curve_node, pcurve_node, surface_node, cur.a, cur.b, iv_ws);
    if (!gb.valid) {
      out.valid = false;
      out.max_upper = std::numeric_limits<double>::infinity();
      return out;
    }
    out.max_lower = std::max(out.max_lower, gb.lower);
    const bool within_tol = (gb.upper <= target_tol);
    const bool proven_exceeded_tight =
        (gb.lower > target_tol) && (gb.upper <= std::max(gb.lower * 1.05, gb.lower + 1e-7));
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
        edges[eu].orig_p0[a] =
            orig_pts[static_cast<std::size_t>(edges[eu].v0)][static_cast<std::size_t>(a)];
        edges[eu].orig_p1[a] =
            orig_pts[static_cast<std::size_t>(edges[eu].v1)][static_cast<std::size_t>(a)];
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
      wf.has_explicit_bbox =
          (!wf.is_planar && wf.surface_node >= 0 && std::isfinite(wf.bbox_min[0]));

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

  // Recomputes planar coedge UVs ONLY for coedges that lack UV lifts or whose endpoints
  // moved from their original coordinates; preserves authored bowed/circular planar coedges
  // and face domains unchanged when no edit touched them.
  void refresh_planar_face_uvs() {
    auto vertex_moved = [&](int32_t vid) -> bool {
      const WorkVertex& wv = verts[static_cast<std::size_t>(vid)];
      if (wv.sources.size() != 1) return true;
      const auto& op = orig_pts[static_cast<std::size_t>(wv.sources[0])];
      return wv.pt[0] != op[0] || wv.pt[1] != op[1] || wv.pt[2] != op[2];
    };
    for (WorkFace& f : faces) {
      if (!f.alive || !f.is_planar) continue;
      brep::PlaneFrame frame{};
      if (!brep::make_plane_frame(f.plane_normal, f.plane_offset, frame)) continue;
      bool face_touched = false;
      for (WorkLoop& l : f.loops) {
        for (WorkCoedge& c : l.coedges) {
          const WorkEdge& e = edges[static_cast<std::size_t>(c.edge_id)];
          const int32_t va = (c.sense > 0) ? e.v0 : e.v1;
          const int32_t vb = (c.sense > 0) ? e.v1 : e.v0;
          const bool missing_uv = (c.uv_points.size() < 2);
          const bool moved = vertex_moved(va) || vertex_moved(vb);
          if (!missing_uv && !moved) continue;
          const auto uva = brep::project_to_plane(frame, verts[static_cast<std::size_t>(va)].pt);
          const auto uvb = brep::project_to_plane(frame, verts[static_cast<std::size_t>(vb)].pt);
          if (missing_uv || c.uv_points.size() == 2) {
            c.uv_points = {uva, uvb};
          } else {
            // Preserve intermediate bowed points while updating only moved endpoints.
            c.uv_points.front() = uva;
            c.uv_points.back() = uvb;
          }
          face_touched = true;
        }
      }
      if (face_touched) {
        double uv_dom[4] = {
            std::numeric_limits<double>::infinity(),
            -std::numeric_limits<double>::infinity(),
            std::numeric_limits<double>::infinity(),
            -std::numeric_limits<double>::infinity(),
        };
        bool any = false;
        for (const WorkLoop& l : f.loops) {
          for (const WorkCoedge& c : l.coedges) {
            for (const auto& pt : c.uv_points) {
              uv_dom[0] = std::min(uv_dom[0], pt[0]);
              uv_dom[1] = std::max(uv_dom[1], pt[0]);
              uv_dom[2] = std::min(uv_dom[2], pt[1]);
              uv_dom[3] = std::max(uv_dom[3], pt[1]);
              any = true;
            }
          }
        }
        if (any) {
          for (int k = 0; k < 4; ++k)
            f.uv_domain[k] = uv_dom[k];
        }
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
    for (int32_t v : src_a)
      accum(v);
    for (int32_t v : src_b)
      accum(v);

    double m_avg[3], m_box[3];
    for (int a = 0; a < 3; ++a) {
      m_avg[a] = clean_zero(sum[a] / static_cast<double>(total));
      m_box[a] = clean_zero(0.5 * lo[a] + 0.5 * hi[a]);
    }
    auto eval_max = [&](const double cand[3]) {
      double md = 0.0;
      for (int32_t v : src_a)
        md = std::max(md, dist3_upper(orig_pts[static_cast<std::size_t>(v)].data(), cand));
      for (int32_t v : src_b)
        md = std::max(md, dist3_upper(orig_pts[static_cast<std::size_t>(v)].data(), cand));
      return md;
    };
    const double d_avg = eval_max(m_avg);
    if (total <= 2) {
      for (int a = 0; a < 3; ++a)
        pos_out[a] = m_avg[a];
      return d_avg;
    }
    const double d_box = eval_max(m_box);
    if (d_box < d_avg) {
      for (int a = 0; a < 3; ++a)
        pos_out[a] = m_box[a];
      return d_box;
    }
    for (int a = 0; a < 3; ++a)
      pos_out[a] = m_avg[a];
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

  // Exports compacted alive topology into a BrepSession. Returns edge ID map (old -> new)
  // and optionally writes surviving vertex source provenance maps.
  std::vector<int32_t> export_to(brep::BrepSession& out, bool rebuild_shells, int32_t parallelism,
                                 std::vector<int32_t>* out_vertex_sources = nullptr,
                                 std::vector<int32_t>* in_to_out_vertex = nullptr) const {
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
            if (!edges[eu].alive) continue;
            edge_used[eu] = 1;
            vert_used[static_cast<std::size_t>(edges[eu].v0)] = 1;
            vert_used[static_cast<std::size_t>(edges[eu].v1)] = 1;
          }
        }
      }
    }

    std::vector<int32_t> vmap(verts.size(), -1);
    std::vector<int32_t> vertex_sources;
    std::vector<int32_t> in_to_out(orig_pts.size(), -1);
    for (std::size_t v = 0; v < verts.size(); ++v) {
      if (!verts[v].alive || vert_used[v] == 0) continue;
      const int32_t nv = out.add_vertex(verts[v].pt, verts[v].tol);
      vmap[v] = nv;
      int32_t canon_src = static_cast<int32_t>(v);
      if (!verts[v].sources.empty()) {
        canon_src = *std::min_element(verts[v].sources.begin(), verts[v].sources.end());
        for (int32_t src_id : verts[v].sources) {
          if (src_id >= 0 && static_cast<std::size_t>(src_id) < in_to_out.size()) {
            in_to_out[static_cast<std::size_t>(src_id)] = nv;
          }
        }
      }
      vertex_sources.push_back(canon_src);
    }
    out.set_vertex_source_ids(vertex_sources);
    if (out_vertex_sources != nullptr) *out_vertex_sources = std::move(vertex_sources);
    if (in_to_out_vertex != nullptr) *in_to_out_vertex = std::move(in_to_out);

    std::vector<int32_t> emap(edges.size(), -1);
    for (std::size_t e = 0; e < edges.size(); ++e) {
      if (!edges[e].alive || edge_used[e] == 0) continue;
      const int32_t nv0 = vmap[static_cast<std::size_t>(edges[e].v0)];
      const int32_t nv1 = vmap[static_cast<std::size_t>(edges[e].v1)];
      if (nv0 < 0 || nv1 < 0) continue;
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
      int32_t emitted_loops = 0;
      for (const WorkLoop& l : faces[f].loops) {
        const int64_t coedge_off = static_cast<int64_t>(out.coedge_count());
        int32_t emitted_coedges = 0;
        for (const WorkCoedge& c : l.coedges) {
          if (c.edge_id < 0 || static_cast<std::size_t>(c.edge_id) >= emap.size()) continue;
          const int32_t ne = emap[static_cast<std::size_t>(c.edge_id)];
          if (ne < 0) continue;
          std::vector<double> flat_uv;
          flat_uv.reserve(c.uv_points.size() * 2);
          for (const auto& uv : c.uv_points) {
            flat_uv.push_back(uv[0]);
            flat_uv.push_back(uv[1]);
          }
          out.add_coedge(ne, c.sense, flat_uv.empty() ? nullptr : flat_uv.data(),
                         static_cast<int32_t>(c.uv_points.size()), c.pcurve_node, c.t0, c.t1,
                         c.periodic_shift[0], c.periodic_shift[1]);
          ++emitted_coedges;
        }
        out.add_loop(new_fid, coedge_off, emitted_coedges, l.is_outer);
        ++emitted_loops;
      }
      const double* fbmin = faces[f].has_explicit_bbox ? faces[f].bbox_min : nullptr;
      const double* fbmax = faces[f].has_explicit_bbox ? faces[f].bbox_max : nullptr;
      out.add_face(faces[f].surface_node, faces[f].orientation, faces[f].periods,
                   faces[f].uv_domain, loop_off, emitted_loops, faces[f].is_planar,
                   faces[f].is_planar ? faces[f].plane_normal : nullptr, faces[f].plane_offset,
                   fbmin, fbmax);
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
      const double d = dist3_upper(brep.orig_pts[static_cast<std::size_t>(orig_id)].data(), wv.pt);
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

// Certified Hausdorff distance bound between two 3D edges (line segments, CAD curves, or mixed).
// Returns outward-rounded upper bound on max_s ||C_a(s) - C_b(s)|| (using the given alignment).
// Fail-closed: returns +inf whenever either edge is curved (curve_node >= 0) and no CAD graph
// is bound (never certifies curved edges from endpoint distances alone).
double certified_edge_hausdorff_gap(const EditableBrep& brep, const CadGeometry* cad_geom,
                                    IntervalEvaluationWorkspace& iv_ws, int32_t ea_id,
                                    int32_t eb_id, bool reversed, double stop_tol = 0.0) {
  const WorkEdge& ea = brep.edges[static_cast<std::size_t>(ea_id)];
  const WorkEdge& eb = brep.edges[static_cast<std::size_t>(eb_id)];
  const double* a0 = ea.orig_p0;
  const double* a1 = ea.orig_p1;
  const double* b0 = reversed ? eb.orig_p1 : eb.orig_p0;
  const double* b1 = reversed ? eb.orig_p0 : eb.orig_p1;

  const bool a_curved = (ea.curve_node >= 0);
  const bool b_curved = (eb.curve_node >= 0);

  // Both straight line segments: ||(1-s)(a0-b0) + s(a1-b1)|| is convex in s, max at endpoints.
  if (!a_curved && !b_curved) {
    return std::max(dist3_upper(a0, b0), dist3_upper(a1, b1));
  }

  // At least one edge has a CAD curve carrier: require a bound CAD geometry graph.
  if (cad_geom == nullptr) {
    return std::numeric_limits<double>::infinity();
  }
  const int64_t n_nodes = cad_geom->model().node_count;
  if ((a_curved && (ea.curve_node >= n_nodes || cad_geom->node(ea.curve_node).inputs != 1 ||
                    cad_geom->node(ea.curve_node).outputs != 3)) ||
      (b_curved && (eb.curve_node >= n_nodes || cad_geom->node(eb.curve_node).inputs != 1 ||
                    cad_geom->node(eb.curve_node).outputs != 3))) {
    return std::numeric_limits<double>::infinity();
  }

  const Interval dt_a = subtract(point(ea.t1), point(ea.t0));
  const Interval dt_b = subtract(point(eb.t1), point(eb.t0));
  const Interval scale_a = dt_a;
  const Interval scale_b = reversed ? Interval{-dt_b.upper, -dt_b.lower} : dt_b;
  if (!finite(scale_a) || !finite(scale_b)) return std::numeric_limits<double>::infinity();

  auto eval_edge_iv = [&](const WorkEdge& e, bool is_curved, const double* p0, const double* p1,
                          const Interval& s_iv, bool rev_flag, int req_order, Interval out_val[3],
                          Interval out_der[3], Interval out_d2[3], int& out_smooth) -> bool {
    if (!is_curved) {
      const Interval om = subtract(point(1.0), s_iv);
      for (int c = 0; c < 3; ++c) {
        out_val[c] = add(multiply(om, point(p0[c])), multiply(s_iv, point(p1[c])));
        out_der[c] = subtract(point(p1[c]), point(p0[c]));
        out_d2[c] = point(0.0);
        if (!finite(out_val[c]) || !finite(out_der[c])) return false;
      }
      out_smooth = 2;
      return true;
    }
    const Interval s_eff = rev_flag ? subtract(point(1.0), s_iv) : s_iv;
    const Interval t_iv = add(point(e.t0), multiply(s_eff, subtract(point(e.t1), point(e.t0))));
    if (!finite(t_iv)) return false;
    out_smooth = curve_smoothness_order(*cad_geom, e.curve_node, t_iv.lower, t_iv.upper, &iv_ws);
    int eval_ord = std::min(req_order, out_smooth);
    double clo[9]{}, chi[9]{};
    bool ok = false;
    while (eval_ord >= 0) {
      if (eval_interval_jets_tight(*cad_geom, e.curve_node, &t_iv.lower, &t_iv.upper, eval_ord, clo,
                                   chi, iv_ws)) {
        ok = true;
        break;
      }
      --eval_ord;
    }
    if (!ok) return false;
    out_smooth = eval_ord;
    const Interval dt_e = subtract(point(e.t1), point(e.t0));
    const Interval sc = rev_flag ? Interval{-dt_e.upper, -dt_e.lower} : dt_e;
    const Interval sc2 = multiply(sc, sc);
    for (int c = 0; c < 3; ++c) {
      out_val[c] = Interval{clo[c], chi[c]};
      if (!finite(out_val[c])) return false;
      if (eval_ord >= 1) {
        out_der[c] = multiply(Interval{clo[3 + c], chi[3 + c]}, sc);
        if (!finite(out_der[c])) return false;
      } else {
        out_der[c] = point(0.0);
      }
      if (eval_ord >= 2) {
        out_d2[c] = multiply(Interval{clo[6 + c], chi[6 + c]}, sc2);
        if (!finite(out_d2[c])) return false;
      } else {
        out_d2[c] = point(0.0);
      }
    }
    return true;
  };

  auto eval_sub = [&](double s0, double s1, double& out_lb, double& out_ub) -> bool {
    const Interval s_iv{s0, s1};
    Interval va[3], da[3], d2a[3], vb[3], db[3], d2b[3];
    int smooth_a = 0, smooth_b = 0;
    if (!eval_edge_iv(ea, a_curved, a0, a1, s_iv, false, 2, va, da, d2a, smooth_a) ||
        !eval_edge_iv(eb, b_curved, b0, b1, s_iv, reversed, 2, vb, db, d2b, smooth_b)) {
      return false;
    }
    IntervalVector diff;
    for (int c = 0; c < 3; ++c) {
      diff[static_cast<std::size_t>(c)] = subtract(va[c], vb[c]);
      if (!finite(diff[static_cast<std::size_t>(c)])) return false;
    }

    const int smooth = std::min(smooth_a, smooth_b);
    out_lb = 0.0;
    const double sm = interval_midpoint(s_iv);
    const Interval sm_iv = point(sm);
    Interval vam[3], dam[3], d2am[3], vbm[3], dbm[3], d2bm[3];
    int sm_a = 0, sm_b = 0;
    const int mid_ord = (smooth >= 2) ? 1 : 0;
    if (eval_edge_iv(ea, a_curved, a0, a1, sm_iv, false, mid_ord, vam, dam, d2am, sm_a) &&
        eval_edge_iv(eb, b_curved, b0, b1, sm_iv, reversed, mid_ord, vbm, dbm, d2bm, sm_b)) {
      IntervalVector gmid_vec;
      for (int c = 0; c < 3; ++c) {
        gmid_vec[static_cast<std::size_t>(c)] = subtract(vam[c], vbm[c]);
      }
      out_lb = norm_lower(gmid_vec);
      const Interval dsi = subtract(s_iv, sm_iv);
      if (smooth >= 1) {
        for (int c = 0; c < 3; ++c) {
          const Interval gder = subtract(da[c], db[c]);
          const Interval mvt = add(gmid_vec[static_cast<std::size_t>(c)], multiply(gder, dsi));
          Interval inter;
          if (finite(mvt) && interval_intersect(diff[static_cast<std::size_t>(c)], mvt, inter)) {
            diff[static_cast<std::size_t>(c)] = inter;
          }
        }
      }
      if (smooth >= 2 && sm_a >= 1 && sm_b >= 1) {
        const Interval dsi2 = multiply(dsi, dsi);
        const Interval half_dsi2 = multiply(point(0.5), dsi2);
        for (int c = 0; c < 3; ++c) {
          const Interval g1m = subtract(dam[c], dbm[c]);
          const Interval g2_iv = subtract(d2a[c], d2b[c]);
          const Interval taylor =
              add(add(gmid_vec[static_cast<std::size_t>(c)], multiply(g1m, dsi)),
                  multiply(half_dsi2, g2_iv));
          Interval inter;
          if (finite(taylor) &&
              interval_intersect(diff[static_cast<std::size_t>(c)], taylor, inter)) {
            diff[static_cast<std::size_t>(c)] = inter;
          }
        }
      }
    }
    out_ub = norm_upper(diff);
    return std::isfinite(out_ub);
  };

  struct SubItem {
    double s0;
    double s1;
    int depth;
  };
  constexpr int kInitSteps = 8;
  constexpr int kMaxDepth = 10;
  constexpr int kMaxPops = 256;
  std::vector<SubItem> stack;
  stack.reserve(64);
  for (int i = kInitSteps - 1; i >= 0; --i) {
    stack.push_back({static_cast<double>(i) / static_cast<double>(kInitSteps),
                     static_cast<double>(i + 1) / static_cast<double>(kInitSteps), 0});
  }

  double worst_ub = 0.0;
  int pops = 0;
  while (!stack.empty()) {
    const SubItem cur = stack.back();
    stack.pop_back();
    ++pops;

    double lb = 0.0, ub = 0.0;
    if (!eval_sub(cur.s0, cur.s1, lb, ub)) {
      return std::numeric_limits<double>::infinity();
    }
    if (stop_tol > 0.0 && lb > stop_tol) {
      return lb;
    }
    const bool accept_tol = (stop_tol > 0.0) ? (ub <= stop_tol) : (ub - lb <= 1e-6);
    if (accept_tol || cur.depth >= kMaxDepth || pops >= kMaxPops) {
      worst_ub = std::max(worst_ub, ub);
      continue;
    }
    const double sm = 0.5 * (cur.s0 + cur.s1);
    if (!(sm > cur.s0 && sm < cur.s1)) {
      worst_ub = std::max(worst_ub, ub);
      continue;
    }
    stack.push_back({sm, cur.s1, cur.depth + 1});
    stack.push_back({cur.s0, sm, cur.depth + 1});
  }
  return worst_ub;
}

// --------------------------------------------------- Pass 1: Stitch Gaps

int32_t run_stitch_gapped_topology(EditableBrep& brep, const HealingOptions& opts,
                                   HealingReport& report) {
  const double tol = opts.max_healing_tolerance;
  const int32_t workers = std::max<int32_t>(1, opts.parallelism);
  bool any_mutated = false;

  // Step 1a: Find all boundary vertices (endpoints of open edges) and cluster within tol via BVH.
  auto uses = compute_edge_uses(brep);
  std::vector<uint8_t> is_bvert(brep.verts.size(), 0);
  for (std::size_t e = 0; e < brep.edges.size(); ++e) {
    if (!brep.edges[e].alive || brep.edges[e].degenerate) continue;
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
      std::vector<std::vector<int32_t>> cluster_verts(brep.verts.size());
      std::vector<std::array<double, 3>> cluster_pos(brep.verts.size());
      for (std::size_t v = 0; v < brep.verts.size(); ++v) {
        cluster_src[v] = brep.verts[v].sources;
        cluster_verts[v] = {static_cast<int32_t>(v)};
        cluster_pos[v] = {brep.verts[v].pt[0], brep.verts[v].pt[1], brep.verts[v].pt[2]};
      }

      for (const VertPair& vp : cands) {
        int32_t ra = topology::find_root(parent, vp.va);
        int32_t rb = topology::find_root(parent, vp.vb);
        if (ra == rb) continue;
        if (ra > rb) std::swap(ra, rb);

        // Check ALL cross-cluster vertex pairs against long_edge_keys so transitive merges
        // cannot collapse a long edge (u, v) into v0 == v1.
        bool collapses_long_edge = false;
        if (!long_edge_keys.empty()) {
          for (int32_t u : cluster_verts[static_cast<std::size_t>(ra)]) {
            for (int32_t v : cluster_verts[static_cast<std::size_t>(rb)]) {
              if (std::binary_search(long_edge_keys.begin(), long_edge_keys.end(),
                                     topology::undirected_edge(u, v))) {
                collapses_long_edge = true;
                break;
              }
            }
            if (collapses_long_edge) break;
          }
        }
        if (collapses_long_edge) continue;

        double merged_pos[3];
        const double max_d =
            brep.propose_merge_position(cluster_src[static_cast<std::size_t>(ra)],
                                        cluster_src[static_cast<std::size_t>(rb)], merged_pos);
        if (max_d > tol) continue;

        parent[static_cast<std::size_t>(rb)] = ra;
        auto& sa = cluster_src[static_cast<std::size_t>(ra)];
        auto& sb = cluster_src[static_cast<std::size_t>(rb)];
        sa.insert(sa.end(), sb.begin(), sb.end());
        sb.clear();
        auto& va_list = cluster_verts[static_cast<std::size_t>(ra)];
        auto& vb_list = cluster_verts[static_cast<std::size_t>(rb)];
        va_list.insert(va_list.end(), vb_list.begin(), vb_list.end());
        vb_list.clear();
        cluster_pos[static_cast<std::size_t>(ra)] = {merged_pos[0], merged_pos[1], merged_pos[2]};
      }

      // Commit merged clusters into EditableBrep.
      for (std::size_t v = 0; v < brep.verts.size(); ++v) {
        if (!brep.verts[v].alive) continue;
        const int32_t r = topology::find_root(parent, static_cast<int32_t>(v));
        if (r == static_cast<int32_t>(v)) {
          if (cluster_src[v].size() > brep.verts[v].sources.size()) {
            brep.verts[v].sources = cluster_src[v];
            for (int a = 0; a < 3; ++a)
              brep.verts[v].pt[a] = cluster_pos[v][static_cast<std::size_t>(a)];
            brep.verts[v].tol = std::max(brep.verts[v].tol, tol);
            any_mutated = true;
          }
        } else {
          brep.verts[v].alive = false;
          brep.verts[v].sources.clear();
          ++report.vertices_merged;
          any_mutated = true;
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
    if (!brep.edges[e].alive || brep.edges[e].degenerate) continue;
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
    if (ebvh.build(static_cast<int64_t>(open_edges.size()), emin.data(), emax.data()) ==
        PHX_MC_OK) {
      const auto raw_pairs = ebvh.self_overlap_pairs(tol, workers);

      // Optional CAD geometry binding for curved edge Hausdorff certification.
      CadGeometry cad_geom;
      const CadGeometry* cad_ptr =
          bind_cad_geometry(brep.cad_nodes, cad_geom) ? &cad_geom : nullptr;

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
      const double* clo =
          brep.cad_nodes.node_reals.empty() ? nullptr : brep.cad_nodes.node_reals.data();
      const int64_t ccnt = static_cast<int64_t>(brep.cad_nodes.node_reals.size());

      const int32_t pf_rc = parallel_for(
          n_pairs, ParallelRequest{chunk_size, uworkers},
          [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
            const GradualNearestScope mode;
            if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
            IntervalEvaluationWorkspace iv_ws;
            bind_interval_workspace(iv_ws, clo, clo, ccnt);
            for (std::size_t i = begin; i < end; ++i) {
              const int32_t ea_id = open_edges[static_cast<std::size_t>(raw_pairs[i].a)];
              const int32_t eb_id = open_edges[static_cast<std::size_t>(raw_pairs[i].b)];
              const WorkEdge& ea = brep.edges[static_cast<std::size_t>(ea_id)];
              const WorkEdge& eb = brep.edges[static_cast<std::size_t>(eb_id)];

              bool matched = false;
              bool rev = false;
              double h_gap = std::numeric_limits<double>::infinity();
              if (ea.v0 == ea.v1 && eb.v0 == eb.v1 && ea.v0 == eb.v0) {
                // Non-degenerate closed curves sharing seam vertex: test both orientations.
                matched = true;
                const double g_fwd =
                    certified_edge_hausdorff_gap(brep, cad_ptr, iv_ws, ea_id, eb_id, false, tol);
                const double g_rev =
                    certified_edge_hausdorff_gap(brep, cad_ptr, iv_ws, ea_id, eb_id, true, tol);
                if (g_rev < g_fwd) {
                  rev = true;
                  h_gap = g_rev;
                } else {
                  rev = false;
                  h_gap = g_fwd;
                }
              } else if (ea.v0 == eb.v0 && ea.v1 == eb.v1) {
                matched = true;
                rev = false;
                h_gap =
                    certified_edge_hausdorff_gap(brep, cad_ptr, iv_ws, ea_id, eb_id, false, tol);
              } else if (ea.v0 == eb.v1 && ea.v1 == eb.v0) {
                matched = true;
                rev = true;
                h_gap = certified_edge_hausdorff_gap(brep, cad_ptr, iv_ws, ea_id, eb_id, true, tol);
              }
              if (!matched) continue;
              if (h_gap <= tol) {
                const double disp_a = std::max(
                    dist3_upper(ea.orig_p0, brep.verts[static_cast<std::size_t>(ea.v0)].pt),
                    dist3_upper(ea.orig_p1, brep.verts[static_cast<std::size_t>(ea.v1)].pt));
                const double disp_b = std::max(
                    dist3_upper(eb.orig_p0, brep.verts[static_cast<std::size_t>(eb.v0)].pt),
                    dist3_upper(eb.orig_p1, brep.verts[static_cast<std::size_t>(eb.v1)].pt));
                // merge_edge_into discards eb outright and keeps ea unmoved, so eb's interior
                // displaces by the full Hausdorff gap h_gap (not 0.5 * h_gap).
                evals[i] = {h_gap,
                            std::max({disp_a, disp_b, h_gap}),
                            std::min(ea_id, eb_id),
                            std::max(ea_id, eb_id),
                            rev,
                            true};
              }
            }
            return PHX_MC_OK;
          });
      if (pf_rc != PHX_MC_OK) return pf_rc;

      std::vector<EdgeCand> valid_cands;
      valid_cands.reserve(evals.size());
      for (const EdgeCand& c : evals) {
        if (c.valid) valid_cands.push_back(c);
      }
      std::sort(valid_cands.begin(), valid_cands.end(), [](const EdgeCand& x, const EdgeCand& y) {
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
        any_mutated = true;
      }
    }
  }

  if (any_mutated) brep.refresh_planar_face_uvs();
  return PHX_MC_OK;
}

// --------------------------------------------------- Pass 2: Micro-Edge Collapse

// Maintained local vertex->edge and edge->face incidence index avoiding O(E^2 F) scans.
struct EditableBrepIncidence {
  std::vector<std::vector<int32_t>> vert_edges;
  std::vector<std::vector<int32_t>> edge_faces;
  std::vector<int32_t> edge_use_count;

  static void add_unique(std::vector<int32_t>& vec, int32_t val) {
    if (std::find(vec.begin(), vec.end(), val) == vec.end()) vec.push_back(val);
  }
  static void erase_val(std::vector<int32_t>& vec, int32_t val) {
    vec.erase(std::remove(vec.begin(), vec.end(), val), vec.end());
  }

  void build(const EditableBrep& brep) {
    vert_edges.assign(brep.verts.size(), {});
    edge_faces.assign(brep.edges.size(), {});
    edge_use_count.assign(brep.edges.size(), 0);
    for (std::size_t ei = 0; ei < brep.edges.size(); ++ei) {
      const WorkEdge& we = brep.edges[ei];
      if (!we.alive) continue;
      if (we.v0 >= 0 && static_cast<std::size_t>(we.v0) < vert_edges.size()) {
        add_unique(vert_edges[static_cast<std::size_t>(we.v0)], static_cast<int32_t>(ei));
      }
      if (we.v1 >= 0 && static_cast<std::size_t>(we.v1) < vert_edges.size()) {
        add_unique(vert_edges[static_cast<std::size_t>(we.v1)], static_cast<int32_t>(ei));
      }
    }
    for (std::size_t fi = 0; fi < brep.faces.size(); ++fi) {
      const WorkFace& f = brep.faces[fi];
      if (!f.alive) continue;
      for (const WorkLoop& l : f.loops) {
        for (const WorkCoedge& c : l.coedges) {
          if (c.edge_id < 0 || static_cast<std::size_t>(c.edge_id) >= edge_faces.size()) continue;
          const std::size_t eu = static_cast<std::size_t>(c.edge_id);
          if (!brep.edges[eu].alive) continue;
          ++edge_use_count[eu];
          add_unique(edge_faces[eu], static_cast<int32_t>(fi));
        }
      }
    }
  }

  void unlink_face(const EditableBrep& brep, int32_t fid) {
    const WorkFace& f = brep.faces[static_cast<std::size_t>(fid)];
    for (const WorkLoop& l : f.loops) {
      for (const WorkCoedge& c : l.coedges) {
        if (c.edge_id < 0 || static_cast<std::size_t>(c.edge_id) >= edge_faces.size()) continue;
        const std::size_t eu = static_cast<std::size_t>(c.edge_id);
        if (edge_use_count[eu] > 0) --edge_use_count[eu];
        erase_val(edge_faces[eu], fid);
      }
    }
  }

  void link_face(const EditableBrep& brep, int32_t fid) {
    const WorkFace& f = brep.faces[static_cast<std::size_t>(fid)];
    if (!f.alive) return;
    for (const WorkLoop& l : f.loops) {
      for (const WorkCoedge& c : l.coedges) {
        if (c.edge_id < 0 || static_cast<std::size_t>(c.edge_id) >= edge_faces.size()) continue;
        const std::size_t eu = static_cast<std::size_t>(c.edge_id);
        if (!brep.edges[eu].alive) continue;
        ++edge_use_count[eu];
        add_unique(edge_faces[eu], fid);
      }
    }
  }

  void merge_edge_local(EditableBrep& brep, int32_t keep_e, int32_t drop_e, bool reversed) {
    const std::vector<int32_t> touched = edge_faces[static_cast<std::size_t>(drop_e)];
    for (int32_t fid : touched) {
      WorkFace& f = brep.faces[static_cast<std::size_t>(fid)];
      if (!f.alive) continue;
      bool moved = false;
      for (WorkLoop& l : f.loops) {
        for (WorkCoedge& c : l.coedges) {
          if (c.edge_id == drop_e) {
            c.edge_id = keep_e;
            if (reversed) c.sense = static_cast<int8_t>(-c.sense);
            --edge_use_count[static_cast<std::size_t>(drop_e)];
            ++edge_use_count[static_cast<std::size_t>(keep_e)];
            moved = true;
          }
        }
      }
      if (moved) add_unique(edge_faces[static_cast<std::size_t>(keep_e)], fid);
    }
    edge_faces[static_cast<std::size_t>(drop_e)].clear();
    edge_use_count[static_cast<std::size_t>(drop_e)] = 0;
    WorkEdge& wd = brep.edges[static_cast<std::size_t>(drop_e)];
    if (wd.v0 >= 0) erase_val(vert_edges[static_cast<std::size_t>(wd.v0)], drop_e);
    if (wd.v1 >= 0) erase_val(vert_edges[static_cast<std::size_t>(wd.v1)], drop_e);
    wd.alive = false;
  }
};

// Lightweight delta log recording only the few entities mutated by one edge collapse,
// enabling O(1) rollback without copying EditableBrep.
struct CollapseUndoLog {
  std::vector<std::pair<int32_t, WorkVertex>> saved_verts;
  std::vector<std::pair<int32_t, WorkEdge>> saved_edges;
  std::vector<std::pair<int32_t, WorkFace>> saved_faces;
  HealingReport saved_report;

  void save_vert(const EditableBrep& brep, int32_t vid) {
    for (const auto& [id, _] : saved_verts) {
      if (id == vid) return;
    }
    saved_verts.emplace_back(vid, brep.verts[static_cast<std::size_t>(vid)]);
  }
  void save_edge(const EditableBrep& brep, int32_t eid) {
    for (const auto& [id, _] : saved_edges) {
      if (id == eid) return;
    }
    saved_edges.emplace_back(eid, brep.edges[static_cast<std::size_t>(eid)]);
  }
  void save_face(const EditableBrep& brep, int32_t fid) {
    for (const auto& [id, _] : saved_faces) {
      if (id == fid) return;
    }
    saved_faces.emplace_back(fid, brep.faces[static_cast<std::size_t>(fid)]);
  }

  void rollback(EditableBrep& brep, EditableBrepIncidence& inc, HealingReport& report) {
    // Unlink currently alive versions of touched faces and edges before restoring snapshots.
    for (const auto& [fid, _] : saved_faces) {
      if (brep.faces[static_cast<std::size_t>(fid)].alive) inc.unlink_face(brep, fid);
    }
    for (const auto& [eid, _] : saved_edges) {
      const WorkEdge& cur = brep.edges[static_cast<std::size_t>(eid)];
      if (cur.v0 >= 0) EditableBrepIncidence::erase_val(inc.vert_edges[cur.v0], eid);
      if (cur.v1 >= 0) EditableBrepIncidence::erase_val(inc.vert_edges[cur.v1], eid);
    }
    for (auto& [vid, wv] : saved_verts)
      brep.verts[static_cast<std::size_t>(vid)] = std::move(wv);
    for (auto& [eid, we] : saved_edges) {
      brep.edges[static_cast<std::size_t>(eid)] = we;
      const WorkEdge& rest = brep.edges[static_cast<std::size_t>(eid)];
      if (rest.alive) {
        if (rest.v0 >= 0) EditableBrepIncidence::add_unique(inc.vert_edges[rest.v0], eid);
        if (rest.v1 >= 0) EditableBrepIncidence::add_unique(inc.vert_edges[rest.v1], eid);
      }
    }
    for (auto& [fid, wf] : saved_faces) {
      brep.faces[static_cast<std::size_t>(fid)] = std::move(wf);
      inc.link_face(brep, fid);
    }
    report = std::move(saved_report);
  }
};

// Collapses edge `e_id` (merging v0 and v1 to midpoint M) if topological link condition and
// displacement budget hold cleanly without creating non-manifold edges.
bool try_collapse_edge(EditableBrep& brep, EditableBrepIncidence& inc, int32_t e_id, double max_tol,
                       HealingReport& report, CollapseUndoLog* undo = nullptr,
                       std::vector<int32_t>* affected_faces = nullptr) {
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
  const double max_d =
      brep.propose_merge_position(brep.verts[static_cast<std::size_t>(u)].sources,
                                  brep.verts[static_cast<std::size_t>(v)].sources, merged_pos);
  if (max_d > max_tol) return false;

  struct TriCollapse {
    int32_t face_id = -1;
    int32_t e_keep = -1;
    int32_t e_drop = -1;
    bool reversed = false;
  };
  std::vector<TriCollapse> tri_collapses;

  // Inspect only alive faces incident to e_id via incidence index.
  const std::vector<int32_t> inc_faces = inc.edge_faces[static_cast<std::size_t>(e_id)];
  for (int32_t fi : inc_faces) {
    const WorkFace& f = brep.faces[static_cast<std::size_t>(fi)];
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
        const int32_t ext_uses = (inc.edge_use_count[static_cast<std::size_t>(ek)] - 1) +
                                 (inc.edge_use_count[static_cast<std::size_t>(ed)] - 1);
        if (ext_uses > 2) return false;
        // Compute relative alignment of ek and ed directly from post-merge endpoints.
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
        tri_collapses.push_back({fi, ek, ed, rev});
      }
    }
  }

  // Guard against conflicting non-manifold triangle collapses sharing an edge.
  if (tri_collapses.size() > 1) {
    std::vector<int32_t> touched_edges;
    touched_edges.reserve(tri_collapses.size() * 2);
    for (const TriCollapse& tc : tri_collapses) {
      touched_edges.push_back(tc.e_keep);
      touched_edges.push_back(tc.e_drop);
    }
    std::sort(touched_edges.begin(), touched_edges.end());
    if (std::adjacent_find(touched_edges.begin(), touched_edges.end()) != touched_edges.end()) {
      return false;
    }
  }

  // Link condition check via local vertex->edge incidence only.
  std::vector<int32_t> u_nbrs, v_nbrs;
  for (int32_t ei : inc.vert_edges[static_cast<std::size_t>(u)]) {
    if (ei == e_id || !brep.edges[static_cast<std::size_t>(ei)].alive) continue;
    const WorkEdge& we = brep.edges[static_cast<std::size_t>(ei)];
    if ((we.v0 == u && we.v1 == v) || (we.v0 == v && we.v1 == u)) return false;
    if (we.v0 == u) u_nbrs.push_back(we.v1);
    if (we.v1 == u) u_nbrs.push_back(we.v0);
  }
  for (int32_t ei : inc.vert_edges[static_cast<std::size_t>(v)]) {
    if (ei == e_id || !brep.edges[static_cast<std::size_t>(ei)].alive) continue;
    const WorkEdge& we = brep.edges[static_cast<std::size_t>(ei)];
    if ((we.v0 == u && we.v1 == v) || (we.v0 == v && we.v1 == u)) return false;
    if (we.v0 == v) v_nbrs.push_back(we.v1);
    if (we.v1 == v) v_nbrs.push_back(we.v0);
  }
  std::sort(u_nbrs.begin(), u_nbrs.end());
  u_nbrs.erase(std::unique(u_nbrs.begin(), u_nbrs.end()), u_nbrs.end());
  std::sort(v_nbrs.begin(), v_nbrs.end());
  v_nbrs.erase(std::unique(v_nbrs.begin(), v_nbrs.end()), v_nbrs.end());
  for (int32_t w : u_nbrs) {
    if (!std::binary_search(v_nbrs.begin(), v_nbrs.end(), w)) continue;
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

  // Record lightweight undo snapshots before mutating if requested.
  const std::vector<int32_t> v_edges_snap = inc.vert_edges[static_cast<std::size_t>(v)];
  if (undo != nullptr) {
    undo->saved_report = report;
    undo->save_vert(brep, u);
    undo->save_vert(brep, v);
    undo->save_edge(brep, e_id);
    for (int32_t ei : v_edges_snap)
      undo->save_edge(brep, ei);
    for (const TriCollapse& tc : tri_collapses) {
      undo->save_edge(brep, tc.e_keep);
      undo->save_edge(brep, tc.e_drop);
      undo->save_face(brep, tc.face_id);
      for (int32_t fid : inc.edge_faces[static_cast<std::size_t>(tc.e_drop)]) {
        undo->save_face(brep, fid);
      }
    }
    for (int32_t fid : inc_faces)
      undo->save_face(brep, fid);
  }

  // Execute collapse cleanly.
  WorkVertex& wu = brep.verts[static_cast<std::size_t>(u)];
  WorkVertex& wv = brep.verts[static_cast<std::size_t>(v)];
  for (int a = 0; a < 3; ++a)
    wu.pt[a] = merged_pos[a];
  wu.sources.insert(wu.sources.end(), wv.sources.begin(), wv.sources.end());
  wu.tol = std::max(wu.tol, max_tol);
  wv.sources.clear();
  wv.alive = false;

  // Kill collapsed 3-edge faces and stitch their twin edges via local incidence.
  for (const TriCollapse& tc : tri_collapses) {
    inc.unlink_face(brep, tc.face_id);
    brep.faces[static_cast<std::size_t>(tc.face_id)].alive = false;
  }
  for (const TriCollapse& tc : tri_collapses) {
    if (affected_faces != nullptr) {
      for (int32_t fid : inc.edge_faces[static_cast<std::size_t>(tc.e_drop)]) {
        affected_faces->push_back(fid);
      }
      for (int32_t fid : inc.edge_faces[static_cast<std::size_t>(tc.e_keep)]) {
        affected_faces->push_back(fid);
      }
    }
    inc.merge_edge_local(brep, tc.e_keep, tc.e_drop, tc.reversed);
  }

  // Remove e_id from surviving incident loops.
  for (int32_t fid : inc_faces) {
    WorkFace& f = brep.faces[static_cast<std::size_t>(fid)];
    if (!f.alive) continue;
    for (WorkLoop& l : f.loops) {
      l.coedges.erase(std::remove_if(l.coedges.begin(), l.coedges.end(),
                                     [e_id](const WorkCoedge& c) { return c.edge_id == e_id; }),
                      l.coedges.end());
    }
    if (affected_faces != nullptr) affected_faces->push_back(fid);
  }
  inc.edge_faces[static_cast<std::size_t>(e_id)].clear();
  inc.edge_use_count[static_cast<std::size_t>(e_id)] = 0;

  // Remap vertex v -> u on incident edges and retire e_id.
  for (int32_t ei : v_edges_snap) {
    if (ei == e_id) continue;
    WorkEdge& we = brep.edges[static_cast<std::size_t>(ei)];
    if (!we.alive) continue;
    if (we.v0 == v) we.v0 = u;
    if (we.v1 == v) we.v1 = u;
    EditableBrepIncidence::add_unique(inc.vert_edges[static_cast<std::size_t>(u)], ei);
  }
  EditableBrepIncidence::erase_val(inc.vert_edges[static_cast<std::size_t>(u)], e_id);
  inc.vert_edges[static_cast<std::size_t>(v)].clear();
  brep.edges[static_cast<std::size_t>(e_id)].alive = false;

  if (affected_faces != nullptr) {
    for (int32_t ei : inc.vert_edges[static_cast<std::size_t>(u)]) {
      for (int32_t fid : inc.edge_faces[static_cast<std::size_t>(ei)]) {
        affected_faces->push_back(fid);
      }
    }
  }
  ++report.vertices_merged;
  ++report.micro_edges_collapsed;
  return true;
}

void run_collapse_micro_edges(EditableBrep& brep, const HealingOptions& opts,
                              HealingReport& report) {
  if (!(opts.min_edge_length > 0.0)) return;
  const double max_tol = opts.max_healing_tolerance;
  bool any_mutated = false;

  EditableBrepIncidence inc;
  inc.build(brep);

  struct MicroItem {
    double len;
    int32_t eid;
    uint32_t gen;
    bool operator>(const MicroItem& o) const noexcept {
      if (len != o.len) return len > o.len;
      return eid > o.eid;
    }
  };
  std::vector<uint32_t> edge_gen(brep.edges.size(), 0u);
  std::priority_queue<MicroItem, std::vector<MicroItem>, std::greater<MicroItem>> pq;

  auto push_edge_if_eligible = [&](int32_t eid) {
    const WorkEdge& we = brep.edges[static_cast<std::size_t>(eid)];
    if (!we.alive || we.degenerate || we.v0 == we.v1) return;
    const double len = dist3_upper(brep.verts[static_cast<std::size_t>(we.v0)].pt,
                                   brep.verts[static_cast<std::size_t>(we.v1)].pt);
    if (len < opts.min_edge_length && 0.5 * len <= max_tol) {
      const uint32_t g = ++edge_gen[static_cast<std::size_t>(eid)];
      pq.push({len, eid, g});
    }
  };

  for (std::size_t e = 0; e < brep.edges.size(); ++e) {
    push_edge_if_eligible(static_cast<int32_t>(e));
  }

  std::vector<int32_t> affected_faces;
  while (!pq.empty()) {
    const MicroItem cur = pq.top();
    pq.pop();
    if (cur.gen != edge_gen[static_cast<std::size_t>(cur.eid)]) continue;
    const WorkEdge& we = brep.edges[static_cast<std::size_t>(cur.eid)];
    if (!we.alive || we.degenerate || we.v0 == we.v1) continue;
    const int32_t u = std::min(we.v0, we.v1);
    affected_faces.clear();
    if (try_collapse_edge(brep, inc, cur.eid, max_tol, report, nullptr, &affected_faces)) {
      any_mutated = true;
      // Re-evaluate incident edges of merged vertex u and edges of affected faces so
      // previously refused neighbors that are now topologically valid are retried in exact order.
      std::vector<int32_t> dirty_edges = inc.vert_edges[static_cast<std::size_t>(u)];
      for (int32_t fid : affected_faces) {
        const WorkFace& f = brep.faces[static_cast<std::size_t>(fid)];
        if (!f.alive) continue;
        for (const WorkLoop& l : f.loops) {
          for (const WorkCoedge& c : l.coedges)
            dirty_edges.push_back(c.edge_id);
        }
      }
      std::sort(dirty_edges.begin(), dirty_edges.end());
      dirty_edges.erase(std::unique(dirty_edges.begin(), dirty_edges.end()), dirty_edges.end());
      for (int32_t de : dirty_edges)
        push_edge_if_eligible(de);
    }
  }
  if (any_mutated) brep.refresh_planar_face_uvs();
}

// --------------------------------------------------- Pass 3: Sliver-Face Removal

bool split_uv_polyline_at_fraction(const std::vector<std::array<double, 2>>& uv_pts, double frac,
                                   std::vector<std::array<double, 2>>& out_first,
                                   std::vector<std::array<double, 2>>& out_second,
                                   std::array<double, 2>& out_mid) {
  out_first.clear();
  out_second.clear();
  if (uv_pts.size() < 2) return false;
  const double t = std::clamp(frac, 0.0, 1.0);
  const std::size_t n = uv_pts.size();
  std::vector<double> cum(n, 0.0);
  for (std::size_t i = 1; i < n; ++i) {
    cum[i] =
        cum[i - 1] + std::hypot(uv_pts[i][0] - uv_pts[i - 1][0], uv_pts[i][1] - uv_pts[i - 1][1]);
  }
  const double total = cum.back();
  if (!(total > 0.0)) {
    out_mid = uv_pts.front();
    out_first = {uv_pts.front(), out_mid};
    out_second = {out_mid, uv_pts.back()};
    return true;
  }
  const double target = t * total;
  std::size_t seg = 0;
  while (seg + 1 < n - 1 && cum[seg + 1] < target)
    ++seg;
  const double seg_len = cum[seg + 1] - cum[seg];
  const double alpha = (seg_len > 0.0) ? std::clamp((target - cum[seg]) / seg_len, 0.0, 1.0) : 0.0;
  out_mid = {
      clean_zero(uv_pts[seg][0] + alpha * (uv_pts[seg + 1][0] - uv_pts[seg][0])),
      clean_zero(uv_pts[seg][1] + alpha * (uv_pts[seg + 1][1] - uv_pts[seg][1])),
  };
  for (std::size_t i = 0; i <= seg; ++i)
    out_first.push_back(uv_pts[i]);
  if (std::hypot(out_first.back()[0] - out_mid[0], out_first.back()[1] - out_mid[1]) > 1e-13) {
    out_first.push_back(out_mid);
  }
  if (out_first.size() < 2) out_first.push_back(out_mid);

  out_second.push_back(out_mid);
  for (std::size_t i = seg + 1; i < n; ++i) {
    if (std::hypot(out_second.back()[0] - uv_pts[i][0], out_second.back()[1] - uv_pts[i][1]) >
            1e-13 ||
        i + 1 == n) {
      out_second.push_back(uv_pts[i]);
    }
  }
  if (out_second.size() < 2) out_second.push_back(uv_pts.back());
  return true;
}

double compute_face_max_width(const EditableBrep& brep, int32_t f_id, const CadGeometry* cad_ptr,
                              EvaluationWorkspace& ws) {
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
  if (m < 2) return std::numeric_limits<double>::infinity();

  brep::PlaneFrame frame{};
  const bool has_frame =
      f.is_planar && brep::make_plane_frame(f.plane_normal, f.plane_offset, frame);

  // Collect boundary 3D sample points across all coedges, including intermediate UV points
  // and CAD curve samples so curved 2-edge lenses measure their true transverse width.
  std::vector<std::array<double, 3>> pts;
  pts.reserve(m * 4);
  for (std::size_t i = 0; i < m; ++i) {
    const WorkCoedge& c = l.coedges[i];
    const WorkEdge& e = brep.edges[static_cast<std::size_t>(c.edge_id)];
    const int32_t v_start = (c.sense > 0) ? e.v0 : e.v1;
    const int32_t v_end = (c.sense > 0) ? e.v1 : e.v0;
    const double* ps = brep.verts[static_cast<std::size_t>(v_start)].pt;
    const double* pe = brep.verts[static_cast<std::size_t>(v_end)].pt;
    pts.push_back({ps[0], ps[1], ps[2]});

    bool sampled_interior = false;
    if (c.uv_points.size() > 2) {
      if (has_frame) {
        const auto proj_s = brep::project_to_plane(frame, ps);
        const auto proj_e = brep::project_to_plane(frame, pe);
        const double sc = std::max(1.0, std::max(norm3(ps), norm3(pe)));
        const double ftol = 1e-5 * sc + 1e-6;
        if (std::hypot(c.uv_points.front()[0] - proj_s[0], c.uv_points.front()[1] - proj_s[1]) <=
                ftol &&
            std::hypot(c.uv_points.back()[0] - proj_e[0], c.uv_points.back()[1] - proj_e[1]) <=
                ftol) {
          for (std::size_t k = 1; k + 1 < c.uv_points.size(); ++k) {
            pts.push_back(brep::unproject_from_plane(frame, c.uv_points[k][0], c.uv_points[k][1]));
          }
          sampled_interior = true;
        }
      }
      if (!sampled_interior && cad_ptr != nullptr && f.surface_node >= 0 &&
          f.surface_node < cad_ptr->model().node_count &&
          cad_ptr->node(f.surface_node).inputs == 2 && cad_ptr->node(f.surface_node).outputs == 3) {
        bool ok = true;
        for (std::size_t k = 1; k + 1 < c.uv_points.size(); ++k) {
          double p3[3];
          if (!cad_ptr->jets(f.surface_node, c.uv_points[k].data(), 0, p3, ws)) {
            ok = false;
            break;
          }
          pts.push_back({p3[0], p3[1], p3[2]});
        }
        if (ok) sampled_interior = true;
      }
      if (!sampled_interior) {
        return std::numeric_limits<double>::infinity();
      }
    }

    if (e.curve_node >= 0) {
      if (cad_ptr != nullptr && e.curve_node < cad_ptr->model().node_count &&
          cad_ptr->node(e.curve_node).inputs == 1 && cad_ptr->node(e.curve_node).outputs == 3) {
        for (int k = 1; k <= 7; ++k) {
          const double t = e.t0 + (static_cast<double>(k) / 8.0) * (e.t1 - e.t0);
          double p3[3];
          if (!cad_ptr->jets(e.curve_node, &t, 0, p3, ws)) {
            return std::numeric_limits<double>::infinity();
          }
          pts.push_back({p3[0], p3[1], p3[2]});
        }
      } else if (!sampled_interior) {
        return std::numeric_limits<double>::infinity();
      }
    }
  }

  const std::size_t np = pts.size();
  double best_edge_len = -1.0;
  double edge_dir[3] = {1.0, 0.0, 0.0};
  double edge_origin[3] = {pts[0][0], pts[0][1], pts[0][2]};
  for (std::size_t i = 0; i < np; ++i) {
    for (std::size_t j = i + 1; j < np; ++j) {
      const double len = dist3(pts[i].data(), pts[j].data());
      if (len > best_edge_len) {
        best_edge_len = len;
        if (len > 0.0) {
          for (int c = 0; c < 3; ++c) {
            edge_dir[c] =
                (pts[j][static_cast<std::size_t>(c)] - pts[i][static_cast<std::size_t>(c)]) / len;
            edge_origin[c] = pts[i][static_cast<std::size_t>(c)];
          }
        }
      }
    }
  }
  if (!(best_edge_len > 0.0)) return 0.0;

  std::vector<std::array<double, 3>> perp(np);
  for (std::size_t i = 0; i < np; ++i) {
    const double rel[3] = {pts[i][0] - edge_origin[0], pts[i][1] - edge_origin[1],
                           pts[i][2] - edge_origin[2]};
    const double proj = dot3(rel, edge_dir);
    for (int c = 0; c < 3; ++c) {
      perp[i][static_cast<std::size_t>(c)] = rel[c] - proj * edge_dir[c];
    }
  }
  double width = 0.0;
  for (std::size_t i = 0; i < np; ++i) {
    for (std::size_t j = i + 1; j < np; ++j) {
      width = std::max(width, dist3_upper(perp[i].data(), perp[j].data()));
    }
  }
  return width;
}

bool try_remove_sliver_face(EditableBrep& brep, EditableBrepIncidence& inc, int32_t f_id,
                            double max_tol, const CadGeometry* cad_ptr, EvaluationWorkspace& pt_ws,
                            IntervalEvaluationWorkspace& iv_ws, HealingReport& report,
                            std::vector<int32_t>& affected_faces) {
  const WorkFace& f = brep.faces[static_cast<std::size_t>(f_id)];
  if (!f.alive || f.loops.size() != 1 || !f.loops[0].is_outer) return false;
  const WorkLoop& l = f.loops[0];
  const std::size_t m = l.coedges.size();

  // Case A: 2-edge degenerate lens sliver.
  if (m == 2) {
    const int32_t e0 = l.coedges[0].edge_id;
    const int32_t e1 = l.coedges[1].edge_id;
    if (e0 == e1) {
      if (compute_face_max_width(brep, f_id, cad_ptr, pt_ws) > max_tol) return false;
      inc.unlink_face(brep, f_id);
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
    const int32_t ext = (inc.edge_use_count[static_cast<std::size_t>(ek)] - 1) +
                        (inc.edge_use_count[static_cast<std::size_t>(ed)] - 1);
    if (ext > 2) return false;

    const double h_gap = certified_edge_hausdorff_gap(brep, cad_ptr, iv_ws, ek, ed, rev, max_tol);
    if (h_gap > max_tol) return false;
    const double face_w = compute_face_max_width(brep, f_id, cad_ptr, pt_ws);
    if (face_w > max_tol) return false;

    for (int32_t fid : inc.edge_faces[static_cast<std::size_t>(ek)])
      affected_faces.push_back(fid);
    for (int32_t fid : inc.edge_faces[static_cast<std::size_t>(ed)])
      affected_faces.push_back(fid);
    inc.unlink_face(brep, f_id);
    brep.faces[static_cast<std::size_t>(f_id)].alive = false;
    inc.merge_edge_local(brep, ek, ed, rev);
    ++report.sliver_faces_removed;
    ++report.edges_stitched;
    report.max_edge_displacement = std::max(report.max_edge_displacement, std::max(h_gap, face_w));
    return true;
  }

  // Case B: 3-edge sliver (needle triangle with 1 short edge <= tol, or flat cap triangle).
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
      const int64_t prev_micro = report.micro_edges_collapsed;
      if (try_collapse_edge(brep, inc, eids[short_idx], max_tol, report, nullptr,
                            &affected_faces)) {
        report.micro_edges_collapsed = prev_micro;
        ++report.sliver_faces_removed;
        ++report.edges_stitched;
        report.max_edge_displacement =
            std::max(report.max_edge_displacement, 0.5 * lens[short_idx]);
        return true;
      }
    }

    int long_idx = 0;
    for (int i = 1; i < 3; ++i) {
      if (lens[i] > lens[long_idx]) long_idx = i;
    }
    const int32_t e_long = eids[long_idx];
    const int32_t e_next = eids[(long_idx + 1) % 3];
    const int32_t e_prev = eids[(long_idx + 2) % 3];
    if (e_long == e_next || e_long == e_prev || e_next == e_prev) return false;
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
      max_vc_disp = std::max(
          max_vc_disp, dist3_upper(brep.orig_pts[static_cast<std::size_t>(orig_id)].data(), proj));
    }
    if (max_vc_disp > max_tol) return false;
    if (inc.edge_use_count[static_cast<std::size_t>(e_long)] != 2) return false;

    int32_t uses_in_self = 0;
    int32_t uses_in_other = 0;
    std::size_t other_fi = brep.faces.size();
    std::size_t other_li = 0;
    std::size_t other_ci = 0;
    for (int32_t fi : inc.edge_faces[static_cast<std::size_t>(e_long)]) {
      const WorkFace& of = brep.faces[static_cast<std::size_t>(fi)];
      if (!of.alive) continue;
      for (std::size_t li = 0; li < of.loops.size(); ++li) {
        const WorkLoop& ol = of.loops[li];
        for (std::size_t ci = 0; ci < ol.coedges.size(); ++ci) {
          if (ol.coedges[ci].edge_id != e_long) continue;
          if (fi == f_id) {
            ++uses_in_self;
          } else {
            ++uses_in_other;
            other_fi = static_cast<std::size_t>(fi);
            other_li = li;
            other_ci = ci;
          }
        }
      }
    }
    if (uses_in_self != 1 || uses_in_other != 1 || other_fi >= brep.faces.size()) return false;

    const int8_t s_long_in_f = l.coedges[static_cast<std::size_t>(long_idx)].sense;
    const int8_t s_next_in_f = l.coedges[static_cast<std::size_t>((long_idx + 1) % 3)].sense;
    const int8_t s_prev_in_f = l.coedges[static_cast<std::size_t>((long_idx + 2) % 3)].sense;
    const WorkFace& of_const = brep.faces[other_fi];
    const WorkCoedge& orig_c = of_const.loops[other_li].coedges[other_ci];
    const bool opp_dir = (orig_c.sense != s_long_in_f);

    WorkCoedge c1{}, c2{};
    if (opp_dir) {
      c1.edge_id = e_next;
      c1.sense = s_next_in_f;
      c2.edge_id = e_prev;
      c2.sense = s_prev_in_f;
    } else {
      c1.edge_id = e_prev;
      c1.sense = static_cast<int8_t>(-s_prev_in_f);
      c2.edge_id = e_next;
      c2.sense = static_cast<int8_t>(-s_next_in_f);
    }

    const double t_split = opp_dir ? (1.0 - s) : s;
    const double t_mid = orig_c.t0 + t_split * (orig_c.t1 - orig_c.t0);
    c1.t0 = orig_c.t0;
    c1.t1 = t_mid;
    c2.t0 = t_mid;
    c2.t1 = orig_c.t1;
    c1.periodic_shift[0] = orig_c.periodic_shift[0];
    c1.periodic_shift[1] = orig_c.periodic_shift[1];
    c2.periodic_shift[0] = orig_c.periodic_shift[0];
    c2.periodic_shift[1] = orig_c.periodic_shift[1];
    c1.pcurve_node = -1;
    c2.pcurve_node = -1;

    if (orig_c.uv_points.size() >= 2) {
      std::array<double, 2> uv_mid{};
      if (!split_uv_polyline_at_fraction(orig_c.uv_points, t_split, c1.uv_points, c2.uv_points,
                                         uv_mid)) {
        return false;
      }
      if (!of_const.is_planar && cad_ptr != nullptr && of_const.surface_node >= 0 &&
          of_const.surface_node < cad_ptr->model().node_count &&
          cad_ptr->node(of_const.surface_node).inputs == 2 &&
          cad_ptr->node(of_const.surface_node).outputs == 3) {
        double p3_mid[3];
        if (!cad_ptr->jets(of_const.surface_node, uv_mid.data(), 0, p3_mid, pt_ws) ||
            dist3_upper(p3_mid, proj) > max_tol) {
          return false;
        }
      }
    } else if (!of_const.is_planar) {
      return false;
    }

    // Commit edit and update local incidence incrementally.
    for (int a = 0; a < 3; ++a)
      brep.verts[static_cast<std::size_t>(vc)].pt[a] = clean_zero(proj[a]);
    inc.unlink_face(brep, f_id);
    brep.faces[static_cast<std::size_t>(f_id)].alive = false;
    inc.unlink_face(brep, static_cast<int32_t>(other_fi));
    WorkLoop& ol = brep.faces[other_fi].loops[other_li];
    ol.coedges[other_ci] = std::move(c1);
    ol.coedges.insert(ol.coedges.begin() + static_cast<std::ptrdiff_t>(other_ci + 1),
                      std::move(c2));
    WorkEdge& wel = brep.edges[static_cast<std::size_t>(e_long)];
    if (wel.v0 >= 0) EditableBrepIncidence::erase_val(inc.vert_edges[wel.v0], e_long);
    if (wel.v1 >= 0) EditableBrepIncidence::erase_val(inc.vert_edges[wel.v1], e_long);
    wel.alive = false;
    inc.edge_faces[static_cast<std::size_t>(e_long)].clear();
    inc.edge_use_count[static_cast<std::size_t>(e_long)] = 0;
    inc.link_face(brep, static_cast<int32_t>(other_fi));
    affected_faces.push_back(static_cast<int32_t>(other_fi));
    for (int32_t ei : inc.vert_edges[static_cast<std::size_t>(vc)]) {
      for (int32_t fid : inc.edge_faces[static_cast<std::size_t>(ei)]) {
        affected_faces.push_back(fid);
      }
    }
    ++report.sliver_faces_removed;
    ++report.edges_stitched;
    report.max_edge_displacement = std::max(report.max_edge_displacement, max_vc_disp);
    return true;
  }

  // Case C: 4-edge thin rectangular/trapezoidal sliver strip.
  if (m == 4) {
    double lens[4];
    int32_t eids[4];
    for (int i = 0; i < 4; ++i) {
      eids[i] = l.coedges[static_cast<std::size_t>(i)].edge_id;
      const WorkEdge& we = brep.edges[static_cast<std::size_t>(eids[i])];
      lens[i] = dist3_upper(brep.verts[static_cast<std::size_t>(we.v0)].pt,
                            brep.verts[static_cast<std::size_t>(we.v1)].pt);
    }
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
      const int32_t ext_long = (inc.edge_use_count[static_cast<std::size_t>(el0)] - 1) +
                               (inc.edge_use_count[static_cast<std::size_t>(el1)] - 1);
      if (ext_long > 2) return false;

      const WorkEdge& wes0 = brep.edges[static_cast<std::size_t>(es0)];
      const WorkEdge& wes1 = brep.edges[static_cast<std::size_t>(es1)];
      if (wes0.v0 == wes1.v0 || wes0.v0 == wes1.v1 || wes0.v1 == wes1.v0 || wes0.v1 == wes1.v1) {
        return false;
      }
      double m0[3], m1[3];
      const double d0 =
          brep.propose_merge_position(brep.verts[static_cast<std::size_t>(wes0.v0)].sources,
                                      brep.verts[static_cast<std::size_t>(wes0.v1)].sources, m0);
      const double d1 =
          brep.propose_merge_position(brep.verts[static_cast<std::size_t>(wes1.v0)].sources,
                                      brep.verts[static_cast<std::size_t>(wes1.v1)].sources, m1);
      if (d0 > max_tol || d1 > max_tol) return false;

      // Execute both end-cap collapses atomically using a lightweight local undo log.
      CollapseUndoLog undo;
      const int64_t prev_micro = report.micro_edges_collapsed;
      if (try_collapse_edge(brep, inc, es0, max_tol, report, &undo, &affected_faces)) {
        if (try_collapse_edge(brep, inc, es1, max_tol, report, nullptr, &affected_faces)) {
          report.micro_edges_collapsed = prev_micro;
          ++report.sliver_faces_removed;
          ++report.edges_stitched;
          report.max_edge_displacement =
              std::max({report.max_edge_displacement, 0.5 * lens[s0], 0.5 * lens[s1]});
          return true;
        }
        undo.rollback(brep, inc, report);
        affected_faces.clear();
      }
    }
  }
  return false;
}

void run_remove_sliver_faces(EditableBrep& brep, const HealingOptions& opts,
                             HealingReport& report) {
  const double tol = opts.max_healing_tolerance;
  bool any_mutated = false;

  CadGeometry cad_geom;
  const CadGeometry* cad_ptr = bind_cad_geometry(brep.cad_nodes, cad_geom) ? &cad_geom : nullptr;

  EditableBrepIncidence inc;
  inc.build(brep);

  EvaluationWorkspace pt_ws;
  IntervalEvaluationWorkspace iv_ws;
  const double* clo =
      brep.cad_nodes.node_reals.empty() ? nullptr : brep.cad_nodes.node_reals.data();
  const int64_t ccnt = static_cast<int64_t>(brep.cad_nodes.node_reals.size());
  bind_interval_workspace(iv_ws, clo, clo, ccnt);

  struct SliverItem {
    double width;
    int32_t fid;
    uint32_t gen;
    bool operator>(const SliverItem& o) const noexcept {
      if (width != o.width) return width > o.width;
      return fid > o.fid;
    }
  };
  std::vector<uint32_t> face_gen(brep.faces.size(), 0u);
  std::priority_queue<SliverItem, std::vector<SliverItem>, std::greater<SliverItem>> pq;

  auto push_face_if_sliver = [&](int32_t fid) {
    if (!brep.faces[static_cast<std::size_t>(fid)].alive) return;
    const double w = compute_face_max_width(brep, fid, cad_ptr, pt_ws);
    if (w <= tol) {
      const uint32_t g = ++face_gen[static_cast<std::size_t>(fid)];
      pq.push({w, fid, g});
    }
  };

  for (std::size_t f = 0; f < brep.faces.size(); ++f) {
    push_face_if_sliver(static_cast<int32_t>(f));
  }

  std::vector<int32_t> affected_faces;
  while (!pq.empty()) {
    const SliverItem cur = pq.top();
    pq.pop();
    if (cur.gen != face_gen[static_cast<std::size_t>(cur.fid)]) continue;
    if (!brep.faces[static_cast<std::size_t>(cur.fid)].alive) continue;
    affected_faces.clear();
    if (try_remove_sliver_face(brep, inc, cur.fid, tol, cad_ptr, pt_ws, iv_ws, report,
                               affected_faces)) {
      any_mutated = true;
      std::sort(affected_faces.begin(), affected_faces.end());
      affected_faces.erase(std::unique(affected_faces.begin(), affected_faces.end()),
                           affected_faces.end());
      for (int32_t af : affected_faces)
        push_face_if_sliver(af);
    }
  }
  if (any_mutated) brep.refresh_planar_face_uvs();
}

// --------------------------------------------------- Pass 4: Periodic Seam Normalization

int32_t run_normalize_periodic_seams(EditableBrep& brep, const HealingOptions& opts,
                                     HealingReport& report) {
  const std::size_t fc = brep.faces.size();
  if (fc == 0) return PHX_MC_OK;

  std::vector<int64_t> face_repairs(fc, 0);
  const uint32_t workers = static_cast<uint32_t>(std::max<int32_t>(1, opts.parallelism));
  const std::size_t chunk_size = std::max<std::size_t>(1, fc / (workers * 4u + 1u));

  const int32_t pf_rc = parallel_for(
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
              std::numeric_limits<double>::infinity(),
              -std::numeric_limits<double>::infinity(),
              std::numeric_limits<double>::infinity(),
              -std::numeric_limits<double>::infinity(),
          };
          bool any_uv = false;

          for (WorkLoop& l : f.loops) {
            if (l.coedges.empty()) continue;

            // Step 4a: Unwrap internal polyline jumps within each coedge while preserving
            // authored full-period windings (e.g. a 2-point [0, P] rim must NOT collapse to 0).
            for (WorkCoedge& c : l.coedges) {
              if (c.uv_points.size() < 2) continue;
              bool coedge_unwrapped = false;
              for (int a = 0; a < 2; ++a) {
                if (!per[a]) continue;
                const double P = f.periods[a];
                double accum_shift = 0.0;
                for (std::size_t k = 1; k < c.uv_points.size(); ++k) {
                  const double prev = c.uv_points[k - 1][static_cast<std::size_t>(a)];
                  const double cur =
                      clean_zero(c.uv_points[k][static_cast<std::size_t>(a)] + accum_shift);
                  const double diff = cur - prev;
                  const double turns = std::round(diff / P);
                  if (turns != 0.0 && std::fabs(diff - turns * P) > 1e-6 * P) {
                    const double delta = -turns * P;
                    accum_shift += delta;
                    c.uv_points[k][static_cast<std::size_t>(a)] = clean_zero(cur + delta);
                    coedge_unwrapped = true;
                    ++repairs;
                  } else if (accum_shift != 0.0) {
                    c.uv_points[k][static_cast<std::size_t>(a)] = cur;
                  }
                }
              }
              if (coedge_unwrapped) c.pcurve_node = -1;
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
              const double base = std::isfinite(f.uv_domain[a * 2]) ? f.uv_domain[a * 2] : 0.0;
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

            // Step 4d: Merge consecutive split collinear seam coedges (including 3+ runs and
            // wrap-around back->front) only when UV and parameter continuity hold.
            const double uv_scale =
                std::max({1.0, per[0] ? f.periods[0] : 0.0, per[1] ? f.periods[1] : 0.0});
            const double uv_cont_tol = 1e-6 * uv_scale;
            auto can_merge_seam = [&](const WorkCoedge& ca, const WorkCoedge& cb) -> bool {
              if (ca.edge_id != cb.edge_id || ca.sense != cb.sense) return false;
              if (ca.uv_points.size() < 2 || cb.uv_points.size() < 2) return false;
              const double uv_gap = std::hypot(ca.uv_points.back()[0] - cb.uv_points.front()[0],
                                               ca.uv_points.back()[1] - cb.uv_points.front()[1]);
              if (uv_gap > uv_cont_tol) return false;
              const double t_scale = std::max(1.0, std::fabs(ca.t1 - ca.t0));
              if (std::fabs(ca.t1 - cb.t0) > 1e-9 * t_scale) return false;
              return true;
            };
            auto append_seam_uv = [](WorkCoedge& ca, const WorkCoedge& cb) {
              const std::size_t n = cb.uv_points.size();
              if (n > 1) {
                ca.uv_points.reserve(ca.uv_points.size() + (n - 1));
                for (std::size_t pi = 1; pi < n; ++pi) {
                  ca.uv_points.push_back(cb.uv_points[pi]);
                }
              }
            };
            if (l.coedges.size() >= 2) {
              std::size_t write_idx = 0;
              for (std::size_t read_idx = 1; read_idx < l.coedges.size(); ++read_idx) {
                if (can_merge_seam(l.coedges[write_idx], l.coedges[read_idx])) {
                  WorkCoedge& ca = l.coedges[write_idx];
                  const WorkCoedge& cb = l.coedges[read_idx];
                  append_seam_uv(ca, cb);
                  ca.t1 = cb.t1;
                  ca.pcurve_node = -1;
                  ++repairs;
                } else {
                  ++write_idx;
                  if (write_idx != read_idx) l.coedges[write_idx] = std::move(l.coedges[read_idx]);
                }
              }
              l.coedges.resize(write_idx + 1);
              // Check wrap-around merge between back and front coedges in O(L).
              std::size_t head = 0;
              while (l.coedges.size() - head >= 2 &&
                     can_merge_seam(l.coedges.back(), l.coedges[head])) {
                WorkCoedge& ca = l.coedges.back();
                const WorkCoedge& cb = l.coedges[head];
                append_seam_uv(ca, cb);
                ca.t1 = cb.t1;
                ca.pcurve_node = -1;
                ++head;
                ++repairs;
              }
              if (head > 0) {
                l.coedges.erase(l.coedges.begin(),
                                l.coedges.begin() + static_cast<std::ptrdiff_t>(head));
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
            for (int k = 0; k < 4; ++k)
              f.uv_domain[k] = clean_zero(new_dom[k]);
          }
          face_repairs[fi] = repairs;
        }
        return PHX_MC_OK;
      });
  if (pf_rc != PHX_MC_OK) return pf_rc;

  for (int64_t r : face_repairs)
    report.seams_normalized += r;
  return PHX_MC_OK;
}

// --------------------------------------------------- Pass 5: General Shell Orientation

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

bool sync_planar_face_orientations(EditableBrep& brep) {
  bool mutated = false;
  for (WorkFace& f : brep.faces) {
    if (!f.alive || !f.is_planar || f.loops.empty()) continue;
    brep::PlaneFrame frame{};
    if (!brep::make_plane_frame(f.plane_normal, f.plane_offset, frame)) continue;
    for (const WorkLoop& l : f.loops) {
      if (!l.is_outer || l.coedges.size() < 3) continue;
      double area2 = 0.0;
      for (const WorkCoedge& c : l.coedges) {
        const WorkEdge& e = brep.edges[static_cast<std::size_t>(c.edge_id)];
        const int32_t va = (c.sense > 0) ? e.v0 : e.v1;
        const int32_t vb = (c.sense > 0) ? e.v1 : e.v0;
        const auto pa = brep::project_to_plane(frame, brep.verts[static_cast<std::size_t>(va)].pt);
        const auto pb = brep::project_to_plane(frame, brep.verts[static_cast<std::size_t>(vb)].pt);
        area2 += pa[0] * pb[1] - pb[0] * pa[1];
      }
      if (area2 > 0.0 && f.orientation < 0) {
        f.orientation = 1;
        mutated = true;
      }
      if (area2 < 0.0 && f.orientation > 0) {
        f.orientation = -1;
        mutated = true;
      }
      break;
    }
  }
  return mutated;
}

bool coorient_shell_components(EditableBrep& brep, std::vector<ShellComp>& comps) {
  const std::size_t fc = brep.faces.size();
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
        if (!brep.edges[eu].alive || brep.edges[eu].degenerate) continue;
        edge_faces[eu].push_back({static_cast<int32_t>(fi), c.sense});
      }
    }
  }

  struct AdjLink {
    int32_t nb_face = -1;
    int32_t edge_id = -1;
    int8_t rel_parity = 1;
  };
  std::vector<std::vector<AdjLink>> adj(fc);
  std::vector<uint8_t> face_has_open_edge(fc, 0);

  for (std::size_t ei = 0; ei < brep.edges.size(); ++ei) {
    const auto& inc = edge_faces[ei];
    if (inc.empty()) continue;
    if (inc.size() == 2) {
      if (inc[0].face_id != inc[1].face_id) {
        const int8_t rel =
            (inc[0].sense != inc[1].sense) ? static_cast<int8_t>(1) : static_cast<int8_t>(-1);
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

  bool mutated = false;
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
          comp.is_closed = false;
        }
      }
    }

    const int8_t majority = (pos_cnt >= neg_cnt) ? static_cast<int8_t>(1) : static_cast<int8_t>(-1);
    std::sort(comp.faces.begin(), comp.faces.end());
    for (int32_t fid : comp.faces) {
      if (flip_mark[static_cast<std::size_t>(fid)] != majority) {
        brep.flip_face(fid);
        mutated = true;
      }
    }
    comps.push_back(std::move(comp));
  }
  return mutated;
}

int32_t compute_shell_signed_volumes_parallel(const EditableBrep& brep,
                                              const brep::BrepSession& probe_base,
                                              const std::vector<int32_t>& fmap,
                                              const CadGeometry* cad_ptr, uint32_t workers,
                                              std::vector<ShellComp>& comps) {
  const std::size_t n_comps = comps.size();
  const std::size_t comp_chunk = std::max<std::size_t>(1, n_comps / (workers * 4u + 1u));
  return parallel_for(
      n_comps, ParallelRequest{comp_chunk, workers},
      [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
        const GradualNearestScope mode;
        if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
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
          if (!std::isfinite(ref[0]) || !std::isfinite(ref[1]) || !std::isfinite(ref[2])) {
            ref[0] = ref[1] = ref[2] = 0.0;
          }

          bool has_curved_cad = false;
          for (int32_t wf_id : comp.faces) {
            const WorkFace& wf = brep.faces[static_cast<std::size_t>(wf_id)];
            if (!wf.is_planar && wf.surface_node >= 0 && cad_ptr != nullptr) {
              has_curved_cad = true;
              break;
            }
          }

          if (has_curved_cad) {
            double vol = 0.0;
            double abs_vol_sum = 0.0;
            bool all_resolved = true;
            for (int32_t wf_id : comp.faces) {
              const WorkFace& wf = brep.faces[static_cast<std::size_t>(wf_id)];
              const int32_t pf = fmap[static_cast<std::size_t>(wf_id)];
              if (pf < 0) continue;
              if (!wf.is_planar && wf.surface_node >= 0 && cad_ptr != nullptr) {
                double fvol = 0.0;
                if (!brep::curved_face_trimmed_signed_volume(probe_base, pf, 1, ref, *cad_ptr,
                                                             fvol)) {
                  all_resolved = false;
                  break;
                }
                vol += fvol;
                abs_vol_sum += std::fabs(fvol);
              } else {
                const std::size_t pfu = static_cast<std::size_t>(pf);
                const int64_t tb = probe_base.face_tri_coord_offsets()[pfu];
                const int64_t te = probe_base.face_tri_coord_offsets()[pfu + 1];
                double vol6 = 0.0;
                for (int64_t t = tb; t < te; ++t) {
                  const auto& tri = probe_base.face_tri_coords()[static_cast<std::size_t>(t)];
                  double a[3], b[3], c[3], cr[3];
                  geometry::difference(&tri[0], ref, a);
                  geometry::difference(&tri[3], ref, b);
                  geometry::difference(&tri[6], ref, c);
                  geometry::cross(b, c, cr);
                  vol6 += geometry::dot(a, cr);
                }
                const double fvol = vol6 / 6.0;
                vol += fvol;
                abs_vol_sum += std::fabs(fvol);
              }
            }
            if (all_resolved && std::isfinite(vol)) {
              comp.signed_vol = clean_zero(vol);
              const double vtol = 1e-12 * std::max(abs_vol_sum, 0.0);
              comp.vol_sign = (comp.signed_vol > vtol) ? 1 : (comp.signed_vol < -vtol ? -1 : 0);
            } else {
              comp.signed_vol = 0.0;
              comp.vol_sign = 0;
            }
          } else {
            double vol6 = 0.0;
            double abs_det_sum = 0.0;
            int64_t tri_count = 0;
            bool all_in_domain = coordinate_in_domain(ref[0]) && coordinate_in_domain(ref[1]) &&
                                 coordinate_in_domain(ref[2]);
            for (int32_t wf_id : comp.faces) {
              const int32_t pf = fmap[static_cast<std::size_t>(wf_id)];
              if (pf < 0) continue;
              const std::size_t pfu = static_cast<std::size_t>(pf);
              const int64_t tb = probe_base.face_tri_coord_offsets()[pfu];
              const int64_t te = probe_base.face_tri_coord_offsets()[pfu + 1];
              for (int64_t t = tb; t < te; ++t) {
                const auto& tri = probe_base.face_tri_coords()[static_cast<std::size_t>(t)];
                if (all_in_domain &&
                    (!geometry::point_in_domain(&tri[0]) || !geometry::point_in_domain(&tri[3]) ||
                     !geometry::point_in_domain(&tri[6]))) {
                  all_in_domain = false;
                }
                double a[3], b[3], c[3], cr[3];
                geometry::difference(&tri[0], ref, a);
                geometry::difference(&tri[3], ref, b);
                geometry::difference(&tri[6], ref, c);
                geometry::cross(b, c, cr);
                vol6 += geometry::dot(a, cr);
                abs_det_sum += std::fabs(a[0]) * (std::fabs(b[1] * c[2]) + std::fabs(b[2] * c[1])) +
                               std::fabs(a[1]) * (std::fabs(b[2] * c[0]) + std::fabs(b[0] * c[2])) +
                               std::fabs(a[2]) * (std::fabs(b[0] * c[1]) + std::fabs(b[1] * c[0]));
                ++tri_count;
              }
            }
            comp.signed_vol = clean_zero(vol6 / 6.0);
            constexpr double kEps = std::numeric_limits<double>::epsilon();
            const double err_bound =
                32.0 * kEps * abs_det_sum * (1.0 + 4.0 * static_cast<double>(tri_count) * kEps);
            if (tri_count == 0) {
              comp.vol_sign = 0;
            } else if (vol6 > err_bound) {
              comp.vol_sign = 1;
            } else if (vol6 < -err_bound) {
              comp.vol_sign = -1;
            } else if (all_in_domain) {
              Expansion exact_vol6;
              for (int32_t wf_id : comp.faces) {
                const int32_t pf = fmap[static_cast<std::size_t>(wf_id)];
                if (pf < 0) continue;
                const std::size_t pfu = static_cast<std::size_t>(pf);
                const int64_t tb = probe_base.face_tri_coord_offsets()[pfu];
                const int64_t te = probe_base.face_tri_coord_offsets()[pfu + 1];
                for (int64_t t = tb; t < te; ++t) {
                  const auto& tri = probe_base.face_tri_coords()[static_cast<std::size_t>(t)];
                  const Expansion ax = Expansion::difference(tri[0], ref[0]);
                  const Expansion ay = Expansion::difference(tri[1], ref[1]);
                  const Expansion az = Expansion::difference(tri[2], ref[2]);
                  const Expansion bx = Expansion::difference(tri[3], ref[0]);
                  const Expansion by = Expansion::difference(tri[4], ref[1]);
                  const Expansion bz = Expansion::difference(tri[5], ref[2]);
                  const Expansion cx = Expansion::difference(tri[6], ref[0]);
                  const Expansion cy = Expansion::difference(tri[7], ref[1]);
                  const Expansion cz = Expansion::difference(tri[8], ref[2]);
                  exact_vol6 = exact_vol6 + (ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) +
                                             az * (bx * cy - by * cx));
                }
              }
              comp.vol_sign = static_cast<int8_t>(exact_vol6.sign());
              comp.signed_vol = clean_zero(exact_vol6.estimate() / 6.0);
            } else {
              comp.vol_sign = 0;
            }
          }
        }
        return PHX_MC_OK;
      });
}

// Single-BVH exact SoS +X ray parity nesting over probe_base without cloning sessions.
int32_t compute_shell_nesting_depths_bvh(const brep::BrepSession& probe_base,
                                         const std::vector<int32_t>& fmap,
                                         const std::vector<ShellComp>& comps, uint32_t workers,
                                         std::vector<int32_t>& nesting_depth) {
  const std::size_t n_comps = comps.size();
  nesting_depth.assign(n_comps, 0);

  std::vector<int32_t> closed_idx;
  for (std::size_t ci = 0; ci < n_comps; ++ci) {
    if (comps[ci].is_closed && comps[ci].vol_sign != 0 && comps[ci].has_sample) {
      closed_idx.push_back(static_cast<int32_t>(ci));
    }
  }
  const std::size_t n_closed = closed_idx.size();
  if (n_closed < 2) return PHX_MC_OK;

  // Map probe_base face_id -> (closed_shell_slot, orientation_sign_for_outward_shell).
  std::vector<std::pair<int32_t, int8_t>> face_owner(
      static_cast<std::size_t>(probe_base.face_count()), {-1, 0});
  for (std::size_t j = 0; j < n_closed; ++j) {
    const ShellComp& cj = comps[static_cast<std::size_t>(closed_idx[j])];
    for (int32_t wf_id : cj.faces) {
      const int32_t pf = fmap[static_cast<std::size_t>(wf_id)];
      if (pf >= 0)
        face_owner[static_cast<std::size_t>(pf)] = {static_cast<int32_t>(j), cj.vol_sign};
    }
  }

  const std::size_t pchunk = std::max<std::size_t>(1, n_closed / (workers * 4u + 1u));
  return parallel_for(
      n_closed, ParallelRequest{pchunk, workers},
      [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
        const GradualNearestScope mode;
        if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
        std::vector<int32_t> hit_faces;
        std::vector<int32_t> windings(n_closed, 0);
        for (std::size_t i = begin; i < end; ++i) {
          const std::size_t ci_idx = static_cast<std::size_t>(closed_idx[i]);
          const ShellComp& ci = comps[ci_idx];
          std::fill(windings.begin(), windings.end(), 0);
          probe_base.face_bvh().query_ray_plus_x(ci.sample_pt, 0.0, hit_faces);
          for (int32_t pf : hit_faces) {
            const auto [j_slot, vsign] = face_owner[static_cast<std::size_t>(pf)];
            if (j_slot < 0 || static_cast<std::size_t>(j_slot) == i) continue;
            const std::size_t pfu = static_cast<std::size_t>(pf);
            const int64_t tb = probe_base.face_tri_coord_offsets()[pfu];
            const int64_t te = probe_base.face_tri_coord_offsets()[pfu + 1];
            int32_t fw = 0;
            for (int64_t t = tb; t < te; ++t) {
              const auto& tri = probe_base.face_tri_coords()[static_cast<std::size_t>(t)];
              fw += brep::ray_plus_x_triangle_winding(ci.sample_pt, &tri[0], &tri[3], &tri[6]);
            }
            if (fw != 0)
              windings[static_cast<std::size_t>(j_slot)] += fw * static_cast<int32_t>(vsign);
          }

          int32_t depth = 0;
          for (std::size_t j = 0; j < n_closed; ++j) {
            if (i == j || windings[j] <= 0) continue;
            const ShellComp& cj = comps[static_cast<std::size_t>(closed_idx[j])];
            if (!(std::fabs(cj.signed_vol) > std::fabs(ci.signed_vol))) continue;
            if (ci.sample_pt[0] < cj.bbox_min[0] || ci.sample_pt[0] > cj.bbox_max[0] ||
                ci.sample_pt[1] < cj.bbox_min[1] || ci.sample_pt[1] > cj.bbox_max[1] ||
                ci.sample_pt[2] < cj.bbox_min[2] || ci.sample_pt[2] > cj.bbox_max[2]) {
              continue;
            }
            ++depth;
          }
          nesting_depth[ci_idx] = depth;
        }
        return PHX_MC_OK;
      });
}

int32_t run_orient_general_shells(EditableBrep& brep, const HealingOptions& opts,
                                  HealingReport& report) {
  const std::size_t fc = brep.faces.size();
  if (fc == 0) return PHX_MC_OK;

  bool any_mutated = sync_planar_face_orientations(brep);
  std::vector<ShellComp> comps;
  if (coorient_shell_components(brep, comps)) any_mutated = true;
  if (any_mutated) brep.refresh_planar_face_uvs();

  brep::BrepSession probe_base;
  brep.export_to(probe_base, false, opts.parallelism);

  std::vector<int32_t> fmap(fc, -1);
  int32_t next_fid = 0;
  for (std::size_t f = 0; f < fc; ++f) {
    if (brep.faces[f].alive) fmap[f] = next_fid++;
  }

  CadGeometry cad_geom;
  const CadGeometry* cad_ptr = bind_cad_geometry(brep.cad_nodes, cad_geom) ? &cad_geom : nullptr;
  const uint32_t workers = static_cast<uint32_t>(std::max<int32_t>(1, opts.parallelism));

  const int32_t vol_rc =
      compute_shell_signed_volumes_parallel(brep, probe_base, fmap, cad_ptr, workers, comps);
  if (vol_rc != PHX_MC_OK) return vol_rc;

  std::vector<int32_t> nesting_depth;
  const int32_t nest_rc =
      compute_shell_nesting_depths_bvh(probe_base, fmap, comps, workers, nesting_depth);
  if (nest_rc != PHX_MC_OK) return nest_rc;

  // Flip closed shells whose signed volume sign disagrees with nesting parity:
  // even depth => outer shell (+1); odd depth => internal cavity shell (-1).
  bool any_flipped = false;
  for (std::size_t ci = 0; ci < comps.size(); ++ci) {
    const ShellComp& comp = comps[ci];
    if (!comp.is_closed || comp.vol_sign == 0) continue;
    const int8_t desired =
        ((nesting_depth[ci] % 2) == 0) ? static_cast<int8_t>(1) : static_cast<int8_t>(-1);
    if (comp.vol_sign != desired) {
      for (int32_t fid : comp.faces)
        brep.flip_face(fid);
      ++report.shells_flipped;
      any_flipped = true;
    }
  }
  if (any_flipped) brep.refresh_planar_face_uvs();
  return PHX_MC_OK;
}

}  // namespace

// =================================================== Public API: P-Curve Recovery

WholeDomainCert certify_pcurve_whole_domain(
    const CadGeometry& geom, int32_t curve_node, int32_t surface_node, int degree,
    const std::vector<double>& knots, const std::vector<double>& ctrl_uv,
    const std::vector<double>& curve_breaks, const double* coeff_lo, const double* coeff_hi,
    int64_t coeff_count, double target_tol, int32_t max_depth, uint32_t parallelism) {
  WholeDomainCert result{};
  const int ctrl_count = static_cast<int>(ctrl_uv.size() / 2);
  if (ctrl_count <= degree) return result;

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
              geom, curve_node, surface_node, spans[static_cast<std::size_t>(task_span_idx[i])],
              result.sub_a[i], result.sub_b[i], target_tol, max_depth, iv_ws);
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

WholeDomainCert certify_pcurve_node_whole_domain(const CadGeometry& geom, int32_t curve_node,
                                                 int32_t pcurve_node, int32_t surface_node,
                                                 double t_lo, double t_hi, const double* coeff_lo,
                                                 const double* coeff_hi, int64_t coeff_count,
                                                 double target_tol, int32_t max_depth,
                                                 uint32_t parallelism) {
  WholeDomainCert result{};
  if (!std::isfinite(t_lo) || !std::isfinite(t_hi) || !(t_lo <= t_hi)) return result;

  // Fast Bernstein hull path when pcurve_node is an exact polynomial B-spline of degree 1..3
  // spanning [t_lo, t_hi] identically.
  const Node& pnode = geom.node(pcurve_node);
  if (t_lo < t_hi && pnode.kind == PHX_MC_CAD_NODE_BSPLINE_CURVE && pnode.integer_count == 3) {
    const int64_t p = pnode.integers[0];
    const int64_t n = pnode.integers[1];
    const int64_t dim = pnode.integers[2];
    if (p >= 1 && p <= 3 && n > p && dim == 2) {
      const int64_t real_off = geom.model().node_real_offsets[pcurve_node];
      const int64_t n_knots = n + p + 1;
      const double* kv = pnode.reals;
      const double* cv = kv + n_knots;
      const double* wv = cv + n * 2;
      bool exact_poly = (kv[p] == t_lo && kv[n] == t_hi && coeff_lo != nullptr &&
                         coeff_hi != nullptr && real_off + pnode.real_count <= coeff_count);
      if (exact_poly) {
        for (int64_t k = 0; k < n; ++k) {
          if (wv[k] != 1.0) {
            exact_poly = false;
            break;
          }
        }
      }
      if (exact_poly) {
        for (int64_t r = 0; r < pnode.real_count; ++r) {
          if (coeff_lo[real_off + r] != coeff_hi[real_off + r]) {
            exact_poly = false;
            break;
          }
        }
      }
      if (exact_poly) {
        std::vector<double> knots(kv, kv + n_knots);
        std::vector<double> ctrl_uv(cv, cv + n * 2);
        std::vector<double> cbreaks;
        collect_curve_breakpoints_exact(geom, curve_node, t_lo, t_hi, cbreaks);
        std::sort(cbreaks.begin(), cbreaks.end());
        cbreaks.erase(std::unique(cbreaks.begin(), cbreaks.end()), cbreaks.end());
        return certify_pcurve_whole_domain(geom, curve_node, surface_node, static_cast<int>(p),
                                           knots, ctrl_uv, cbreaks, coeff_lo, coeff_hi, coeff_count,
                                           target_tol, max_depth, parallelism);
      }
    }
  }

  // General CadGeometry node path: partition [t_lo, t_hi] at exact breakpoints of both curves.
  if (t_lo == t_hi) {
    IntervalEvaluationWorkspace iv_ws;
    bind_interval_workspace(iv_ws, coeff_lo, coeff_hi, coeff_count);
    const GapBound gb =
        bound_node_subinterval(geom, curve_node, pcurve_node, surface_node, t_lo, t_hi, iv_ws);
    if (!gb.valid) return result;
    result.valid = true;
    result.max_lower = gb.lower;
    result.max_upper = gb.upper;
    result.sub_a = {t_lo};
    result.sub_b = {t_hi};
    result.sub_res = {{gb.upper, gb.lower, true}};
    return result;
  }

  std::vector<double> pts{t_lo, t_hi};
  collect_curve_breakpoints_exact(geom, curve_node, t_lo, t_hi, pts);
  collect_curve_breakpoints_exact(geom, pcurve_node, t_lo, t_hi, pts);
  std::sort(pts.begin(), pts.end());
  pts.erase(std::unique(pts.begin(), pts.end()), pts.end());
  for (std::size_t k = 0; k + 1 < pts.size(); ++k) {
    if (pts[k] < pts[k + 1]) {
      result.sub_a.push_back(pts[k]);
      result.sub_b.push_back(pts[k + 1]);
    }
  }
  const std::size_t task_count = result.sub_a.size();
  if (task_count == 0) return result;
  result.sub_res.resize(task_count);

  const uint32_t workers = std::max<uint32_t>(1u, parallelism);
  if (workers <= 1u || task_count <= 1u) {
    IntervalEvaluationWorkspace iv_ws;
    bind_interval_workspace(iv_ws, coeff_lo, coeff_hi, coeff_count);
    for (std::size_t i = 0; i < task_count; ++i) {
      result.sub_res[i] =
          certify_single_node_span(geom, curve_node, pcurve_node, surface_node, result.sub_a[i],
                                   result.sub_b[i], target_tol, max_depth, iv_ws);
    }
  } else {
    const std::size_t chunk_size = std::max<std::size_t>(1, task_count / (workers * 4u + 1u));
    const int32_t status =
        parallel_for(task_count, ParallelRequest{chunk_size, workers},
                     [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
                       const GradualNearestScope mode;
                       if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
                       IntervalEvaluationWorkspace iv_ws;
                       bind_interval_workspace(iv_ws, coeff_lo, coeff_hi, coeff_count);
                       for (std::size_t i = begin; i < end; ++i) {
                         result.sub_res[i] = certify_single_node_span(
                             geom, curve_node, pcurve_node, surface_node, result.sub_a[i],
                             result.sub_b[i], target_tol, max_depth, iv_ws);
                       }
                       return PHX_MC_OK;
                     });
    if (status != PHX_MC_OK) return result;
  }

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

bool eval_bspline_2d(int32_t degree, const std::vector<double>& knots,
                     const std::vector<double>& ctrl_uv, double t, double uv_out[2]) noexcept {
  if (degree < 1 || degree > 3 || uv_out == nullptr) return false;
  const int ctrl_count = static_cast<int>(ctrl_uv.size() / 2);
  if (ctrl_count <= degree || static_cast<int>(knots.size()) != ctrl_count + degree + 1 ||
      !std::isfinite(t)) {
    return false;
  }
  const double t_lo = knots[static_cast<std::size_t>(degree)];
  const double t_hi = knots[static_cast<std::size_t>(ctrl_count)];
  if (t < t_lo || t > t_hi) return false;
  const int span = find_knot_span(knots.data(), degree, ctrl_count, t);
  double basis[8]{};
  bspline_basis(knots.data(), span, degree, t, basis);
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

PCurveRecoverResult recover_certified_pcurve(const CadGeometry& geom, int32_t curve_node, double t0,
                                             double t1, int32_t surface_node, const double uv_lo[2],
                                             const double uv_hi[2], const double periods[2],
                                             const double* coeff_lo, const double* coeff_hi,
                                             int64_t coeff_count,
                                             const PCurveRecoverOptions& opts) {
  PCurveRecoverResult out{};
  const GradualNearestScope fp_scope;
  if (!fp_scope.established()) {
    out.status = PCurveRecoverStatus::kUnresolved;
    return out;
  }

  // Input contract validation.
  const phx_mc_cad_model& m = geom.model();
  if (curve_node < 0 || curve_node >= m.node_count || surface_node < 0 ||
      surface_node >= m.node_count || uv_lo == nullptr || uv_hi == nullptr || !std::isfinite(t0) ||
      !std::isfinite(t1) || !(t0 < t1) || !std::isfinite(opts.max_healing_tolerance) ||
      opts.max_healing_tolerance < 0.0 || opts.min_samples < 2 ||
      opts.max_samples < opts.min_samples || opts.degree < 1 || opts.degree > 3 ||
      opts.cert_max_depth < 0 || opts.cert_max_depth > 24 ||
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

  // Collect exact curve representation breakpoints in [t0, t1] without relative-ratio ULP drift,
  // including ISOPARAMETRIC host surface knots and SURFACE_MAPPED p-curve knots.
  std::vector<double> curve_breaks;
  collect_curve_breakpoints_exact(geom, curve_node, t0, t1, curve_breaks);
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

    // Only allow early exit after at least one refinement round so a single coarse sample
    // landing in a local projection minimum does not prematurely abort refinement.
    if (round >= 1 && max_pt_res > opts.max_healing_tolerance * 1.01 &&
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
      !std::isfinite(opts.min_edge_length) || opts.min_edge_length < 0.0 || opts.parallelism < 1) {
    report.succeeded = false;
    report.reason = "invalid healing options";
    return PHX_MC_INVALID_ARGUMENT;
  }

  EditableBrep brep;
  brep.load(input);

  if (opts.stitch_gaps) {
    const int32_t rc = run_stitch_gapped_topology(brep, opts, report);
    if (rc != PHX_MC_OK) {
      report.succeeded = false;
      report.reason = "parallel worker failure during gap stitching";
      return rc;
    }
  }
  if (opts.collapse_micro_edges) {
    run_collapse_micro_edges(brep, opts, report);
  }
  if (opts.remove_sliver_faces) {
    run_remove_sliver_faces(brep, opts, report);
  }
  if (opts.normalize_periodic_seams) {
    const int32_t rc = run_normalize_periodic_seams(brep, opts, report);
    if (rc != PHX_MC_OK) {
      report.succeeded = false;
      report.reason = "parallel worker failure during periodic seam normalization";
      return rc;
    }
  }
  if (opts.orient_shells) {
    const int32_t rc = run_orient_general_shells(brep, opts, report);
    if (rc != PHX_MC_OK) {
      report.succeeded = false;
      report.reason = "parallel worker failure during shell orientation";
      return rc;
    }
  }

  compute_vertex_displacements(brep, report);

  const bool topology_changed = opts.stitch_gaps || opts.collapse_micro_edges ||
                                opts.remove_sliver_faces || opts.orient_shells;
  const std::vector<int32_t> emap =
      brep.export_to(output, topology_changed, opts.parallelism, &report.output_vertex_source_ids,
                     &report.input_to_output_vertex);

  // Report any remaining unhealed open edges (in compacted output edge ID order),
  // including non-degenerate closed curves (v0 == v1, e.g. circular cylinder rims).
  const auto final_uses = compute_edge_uses(brep);
  for (std::size_t e = 0; e < brep.edges.size(); ++e) {
    if (!brep.edges[e].alive || brep.edges[e].degenerate) continue;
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
