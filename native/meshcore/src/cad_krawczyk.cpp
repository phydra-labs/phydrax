// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#include "cad_krawczyk.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

#include "dyadic.hpp"
#include "floating_point_mode.hpp"

namespace phx::mc::cad {

namespace {

using remesh::add;
using remesh::cross;
using remesh::dot;
using remesh::finite;
using remesh::IntervalVector;
using remesh::magnitude;
using remesh::multiply;
using remesh::point;
using remesh::subtract;

double dot3(const double a[3], const double b[3]) noexcept {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

void cross3(const double a[3], const double b[3], double out[3]) noexcept {
  out[0] = a[1] * b[2] - a[2] * b[1];
  out[1] = a[2] * b[0] - a[0] * b[2];
  out[2] = a[0] * b[1] - a[1] * b[0];
}

bool normalize3(const double v[3], double out[3]) noexcept {
  const double len = std::sqrt(dot3(v, v));
  if (!(len > 0.0) || !std::isfinite(len)) return false;
  out[0] = v[0] / len;
  out[1] = v[1] / len;
  out[2] = v[2] / len;
  return std::isfinite(out[0]) && std::isfinite(out[1]) && std::isfinite(out[2]);
}

void build_tangent_frame(const double normal[3], double ea[3], double eb[3]) noexcept {
  const double ax = std::fabs(normal[0]);
  const double ay = std::fabs(normal[1]);
  const double az = std::fabs(normal[2]);
  double ref[3] = {0.0, 0.0, 0.0};
  if (ax <= ay && ax <= az) {
    ref[0] = 1.0;
  } else if (ay <= az) {
    ref[1] = 1.0;
  } else {
    ref[2] = 1.0;
  }
  double proj[3];
  const double d = dot3(ref, normal);
  for (int c = 0; c < 3; ++c) proj[c] = ref[c] - d * normal[c];
  normalize3(proj, ea);
  cross3(normal, ea, eb);
  normalize3(eb, eb);
}

IntervalVector jet_vec(const double* lo, const double* hi, int term) noexcept {
  return {Interval{lo[3 * term + 0], hi[3 * term + 0]},
          Interval{lo[3 * term + 1], hi[3 * term + 1]},
          Interval{lo[3 * term + 2], hi[3 * term + 2]}};
}

bool unit_normal_and_partials(const double* lo, const double* hi, IntervalVector& unit_n,
                              IntervalVector& dn_du, IntervalVector& dn_dv) noexcept {
  const IntervalVector su = jet_vec(lo, hi, 1);
  const IntervalVector sv = jet_vec(lo, hi, 2);
  const IntervalVector suu = jet_vec(lo, hi, 3);
  const IntervalVector suv = jet_vec(lo, hi, 4);
  const IntervalVector svv = jet_vec(lo, hi, 5);
  const IntervalVector m = cross(su, sv);
  const Interval m2 = add(add(interval_sq(m[0]), interval_sq(m[1])), interval_sq(m[2]));
  if (!(m2.lower > 0.0)) return false;
  Interval len;
  if (!interval_sqrt(m2, len) || !(len.lower > 0.0)) return false;
  for (int c = 0; c < 3; ++c) {
    if (!interval_div(m[c], len, unit_n[c])) return false;
  }
  const IntervalVector a1 = cross(suu, sv);
  const IntervalVector a2 = cross(su, suv);
  const IntervalVector b1 = cross(suv, sv);
  const IntervalVector b2 = cross(su, svv);
  IntervalVector mu, mv;
  for (int c = 0; c < 3; ++c) {
    mu[c] = add(a1[c], a2[c]);
    mv[c] = add(b1[c], b2[c]);
  }
  const Interval n_dot_mu = dot(unit_n, mu);
  const Interval n_dot_mv = dot(unit_n, mv);
  for (int c = 0; c < 3; ++c) {
    const Interval pu = subtract(mu[c], multiply(unit_n[c], n_dot_mu));
    const Interval pv = subtract(mv[c], multiply(unit_n[c], n_dot_mv));
    if (!interval_div(pu, len, dn_du[c]) || !interval_div(pv, len, dn_dv[c])) return false;
  }
  return true;
}

bool solve_2x2(double a00, double a01, double a10, double a11, double b0, double b1, double& x0,
               double& x1) noexcept {
  const double det = a00 * a11 - a01 * a10;
  if (!(std::fabs(det) > 0.0) || !std::isfinite(det)) return false;
  x0 = (a11 * b0 - a01 * b1) / det;
  x1 = (a00 * b1 - a10 * b0) / det;
  return std::isfinite(x0) && std::isfinite(x1);
}

bool map_tangent_to_uv(const double* jet, const double w[3], double uv[2]) noexcept {
  const double* su = jet + 3;
  const double* sv = jet + 6;
  const double e = dot3(su, su);
  const double f = dot3(su, sv);
  const double g = dot3(sv, sv);
  return solve_2x2(e, f, f, g, dot3(w, su), dot3(w, sv), uv[0], uv[1]);
}

void canonicalize_4d(double v[4]) noexcept {
  const double norm = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
  if (!(norm > 0.0) || !std::isfinite(norm)) return;
  for (int k = 0; k < 4; ++k) v[k] /= norm;
  for (int k = 0; k < 4; ++k) {
    if (std::fabs(v[k]) > 1e-12) {
      if (v[k] < 0.0) {
        for (int j = 0; j < 4; ++j) v[j] = -v[j];
      }
      break;
    }
  }
}

bool relative_second_form_point(const double* jet1, const double* jet2, const double n[3],
                                const double ea[3], const double eb[3], double dmat[3]) noexcept {
  double p1a[2], p1b[2], p2a[2], p2b[2];
  if (!map_tangent_to_uv(jet1, ea, p1a) || !map_tangent_to_uv(jet1, eb, p1b) ||
      !map_tangent_to_uv(jet2, ea, p2a) || !map_tangent_to_uv(jet2, eb, p2b)) {
    return false;
  }
  const auto eval_form = [&](const double* jet, const double u[2], const double v[2]) {
    const double l = dot3(jet + 9, n);
    const double m = dot3(jet + 12, n);
    const double k = dot3(jet + 15, n);
    return l * u[0] * v[0] + m * (u[0] * v[1] + u[1] * v[0]) + k * u[1] * v[1];
  };
  dmat[0] = eval_form(jet1, p1a, p1a) - eval_form(jet2, p2a, p2a);
  dmat[1] = eval_form(jet1, p1a, p1b) - eval_form(jet2, p2a, p2b);
  dmat[2] = eval_form(jet1, p1b, p1b) - eval_form(jet2, p2b, p2b);
  return std::isfinite(dmat[0]) && std::isfinite(dmat[1]) && std::isfinite(dmat[2]);
}

bool interval_solve_2x2(const Interval& e, const Interval& f, const Interval& g,
                        const Interval& b0, const Interval& b1, Interval& x0,
                        Interval& x1) noexcept {
  const Interval det = subtract(multiply(e, g), interval_sq(f));
  if (!(det.lower > 0.0)) return false;
  const Interval num0 = subtract(multiply(g, b0), multiply(f, b1));
  const Interval num1 = subtract(multiply(e, b1), multiply(f, b0));
  return interval_div(num0, det, x0) && interval_div(num1, det, x1);
}

bool relative_second_form_det_interval(const double* lo1, const double* hi1, const double* lo2,
                                       const double* hi2, const double n_ref[3], const double ea[3],
                                       const double eb[3], Interval& det_out) noexcept {
  const IntervalVector su1 = jet_vec(lo1, hi1, 1), sv1 = jet_vec(lo1, hi1, 2);
  const IntervalVector m1 = cross(su1, sv1);
  const Interval m1_sq = add(add(interval_sq(m1[0]), interval_sq(m1[1])), interval_sq(m1[2]));
  Interval m1_len;
  if (!interval_sqrt(m1_sq, m1_len) || !(m1_len.lower > 0.0)) return false;
  IntervalVector n_iv;
  for (int c = 0; c < 3; ++c) {
    if (!interval_div(m1[c], m1_len, n_iv[c])) return false;
  }
  const IntervalVector ea_iv = {point(ea[0]), point(ea[1]), point(ea[2])};
  const IntervalVector eb_iv = {point(eb[0]), point(eb[1]), point(eb[2])};
  const IntervalVector nref_iv = {point(n_ref[0]), point(n_ref[1]), point(n_ref[2])};
  if (!(dot(n_iv, nref_iv).lower > 0.0)) return false;

  const auto form_entries = [&](const double* lo, const double* hi, Interval b[3]) -> bool {
    const IntervalVector su = jet_vec(lo, hi, 1), sv = jet_vec(lo, hi, 2);
    const Interval e = add(add(interval_sq(su[0]), interval_sq(su[1])), interval_sq(su[2]));
    const Interval f = dot(su, sv);
    const Interval g = add(add(interval_sq(sv[0]), interval_sq(sv[1])), interval_sq(sv[2]));
    Interval pa[2], pb[2];
    if (!interval_solve_2x2(e, f, g, dot(ea_iv, su), dot(ea_iv, sv), pa[0], pa[1]) ||
        !interval_solve_2x2(e, f, g, dot(eb_iv, su), dot(eb_iv, sv), pb[0], pb[1])) {
      return false;
    }
    const Interval l = dot(jet_vec(lo, hi, 3), n_iv);
    const Interval m = dot(jet_vec(lo, hi, 4), n_iv);
    const Interval k = dot(jet_vec(lo, hi, 5), n_iv);
    const auto qform = [&](const Interval u[2], const Interval v[2]) {
      const Interval t1 = multiply(l, multiply(u[0], v[0]));
      const Interval t2 = multiply(m, add(multiply(u[0], v[1]), multiply(u[1], v[0])));
      const Interval t3 = multiply(k, multiply(u[1], v[1]));
      return add(add(t1, t2), t3);
    };
    b[0] = qform(pa, pa);
    b[1] = qform(pa, pb);
    b[2] = qform(pb, pb);
    return finite(b[0]) && finite(b[1]) && finite(b[2]);
  };
  Interval b1[3], b2[3];
  if (!form_entries(lo1, hi1, b1) || !form_entries(lo2, hi2, b2)) return false;
  const Interval d00 = subtract(b1[0], b2[0]);
  const Interval d01 = subtract(b1[1], b2[1]);
  const Interval d11 = subtract(b1[2], b2[2]);
  det_out = subtract(multiply(d00, d11), interval_sq(d01));
  return finite(det_out);
}

void eigensystem_2x2_sym(const double dmat[3], double evals[2], double evec0[2],
                         double evec1[2]) noexcept {
  const double a = dmat[0], b = dmat[1], c = dmat[2];
  const double mean = 0.5 * (a + c);
  const double half = 0.5 * (a - c);
  const double scale = std::max(std::fabs(half), std::fabs(b));
  double radius = 0.0;
  if (scale > 0.0) {
    const double rh = half / scale, rb = b / scale;
    radius = scale * std::sqrt(rh * rh + rb * rb);
  }
  evals[0] = mean - radius;
  evals[1] = mean + radius;
  if (radius == 0.0) {
    evec0[0] = 1.0, evec0[1] = 0.0;
    evec1[0] = 0.0, evec1[1] = 1.0;
    return;
  }
  // Eigenvector for evals[0]: (a - evals[0]) x + b y = 0, i.e. (half + radius) x + b y = 0.
  double vx = 0.0, vy = 0.0;
  if (half >= 0.0) {
    vx = -b;
    vy = half + radius;
  } else {
    vx = -(half - radius);
    vy = b;
  }
  const double len = std::sqrt(vx * vx + vy * vy);
  evec0[0] = vx / len;
  evec0[1] = vy / len;
  evec1[0] = -evec0[1];
  evec1[1] = evec0[0];
}

void eval_tangency_system_point(const double* j1, const double* j2, const double ea[3],
                                const double eb[3], double r5[5], double jac5[20]) noexcept {
  const double *s1 = j1, *s1u = j1 + 3, *s1v = j1 + 6, *s1uu = j1 + 9, *s1uv = j1 + 12,
               *s1vv = j1 + 15;
  const double *s2 = j2, *s2u = j2 + 3, *s2v = j2 + 6, *s2uu = j2 + 9, *s2uv = j2 + 12,
               *s2vv = j2 + 15;
  double m1[3], m2[3], mc[3];
  cross3(s1u, s1v, m1);
  cross3(s2u, s2v, m2);
  cross3(m1, m2, mc);
  for (int c = 0; c < 3; ++c) r5[c] = s1[c] - s2[c];
  r5[3] = dot3(mc, ea);
  r5[4] = dot3(mc, eb);
  for (int c = 0; c < 3; ++c) {
    jac5[4 * c + 0] = s1u[c];
    jac5[4 * c + 1] = s1v[c];
    jac5[4 * c + 2] = -s2u[c];
    jac5[4 * c + 3] = -s2v[c];
  }
  double a[3], b[3], dm1u[3], dm1v[3], dm2u[3], dm2v[3], col[4][3];
  cross3(s1uu, s1v, a);
  cross3(s1u, s1uv, b);
  for (int c = 0; c < 3; ++c) dm1u[c] = a[c] + b[c];
  cross3(s1uv, s1v, a);
  cross3(s1u, s1vv, b);
  for (int c = 0; c < 3; ++c) dm1v[c] = a[c] + b[c];
  cross3(s2uu, s2v, a);
  cross3(s2u, s2uv, b);
  for (int c = 0; c < 3; ++c) dm2u[c] = a[c] + b[c];
  cross3(s2uv, s2v, a);
  cross3(s2u, s2vv, b);
  for (int c = 0; c < 3; ++c) dm2v[c] = a[c] + b[c];
  cross3(dm1u, m2, col[0]);
  cross3(dm1v, m2, col[1]);
  cross3(m1, dm2u, col[2]);
  cross3(m1, dm2v, col[3]);
  for (int k = 0; k < 4; ++k) {
    jac5[12 + k] = dot3(col[k], ea);
    jac5[16 + k] = dot3(col[k], eb);
  }
}

bool eval_tangency_4d_interval(const CadGeometry& geom, int32_t s1, int32_t s2, const double ea[3],
                               const double eb[3], int32_t pin_axis, double pin_value,
                               int32_t drop_tangent_row, const double* lo, const double* hi,
                               bool need_jacobian, Interval* f_out, Interval* j_out,
                               IntervalEvaluationWorkspace& ws) {
  const int order = need_jacobian ? 2 : 1;
  double lo1[18], hi1[18], lo2[18], hi2[18];
  if (!eval_interval_jets_tight(geom, s1, lo, hi, order, lo1, hi1, ws) ||
      !eval_interval_jets_tight(geom, s2, lo + 2, hi + 2, order, lo2, hi2, ws)) {
    return false;
  }
  const IntervalVector s1p = jet_vec(lo1, hi1, 0), s2p = jet_vec(lo2, hi2, 0);
  const IntervalVector s1u = jet_vec(lo1, hi1, 1), s1v = jet_vec(lo1, hi1, 2);
  const IntervalVector s2u = jet_vec(lo2, hi2, 1), s2v = jet_vec(lo2, hi2, 2);
  const IntervalVector m1 = cross(s1u, s1v), m2 = cross(s2u, s2v), mc = cross(m1, m2);
  const IntervalVector ea_iv = {point(ea[0]), point(ea[1]), point(ea[2])};
  const IntervalVector eb_iv = {point(eb[0]), point(eb[1]), point(eb[2])};
  IntervalVector diff;
  for (int c = 0; c < 3; ++c) diff[c] = subtract(s1p[c], s2p[c]);
  if (f_out != nullptr) {
    f_out[0] = dot(diff, ea_iv);
    f_out[1] = dot(diff, eb_iv);
    const Interval t0 = dot(mc, ea_iv);
    const Interval t1 = dot(mc, eb_iv);
    if (pin_axis < 0) {
      f_out[2] = t0;
      f_out[3] = t1;
    } else {
      f_out[2] = drop_tangent_row == 0 ? t1 : t0;
      f_out[3] = subtract(Interval{lo[pin_axis], hi[pin_axis]}, point(pin_value));
    }
  }
  if (!need_jacobian || j_out == nullptr) return true;
  const IntervalVector cols_s[4] = {s1u, s1v,
                                    {interval_neg(s2u[0]), interval_neg(s2u[1]), interval_neg(s2u[2])},
                                    {interval_neg(s2v[0]), interval_neg(s2v[1]), interval_neg(s2v[2])}};
  for (int k = 0; k < 4; ++k) {
    j_out[0 + k] = dot(cols_s[k], ea_iv);
    j_out[4 + k] = dot(cols_s[k], eb_iv);
  }
  const auto add_vec = [](const IntervalVector& u, const IntervalVector& v) -> IntervalVector {
    return {add(u[0], v[0]), add(u[1], v[1]), add(u[2], v[2])};
  };
  const IntervalVector dm1u = add_vec(cross(jet_vec(lo1, hi1, 3), s1v), cross(s1u, jet_vec(lo1, hi1, 4)));
  const IntervalVector dm1v = add_vec(cross(jet_vec(lo1, hi1, 4), s1v), cross(s1u, jet_vec(lo1, hi1, 5)));
  const IntervalVector dm2u = add_vec(cross(jet_vec(lo2, hi2, 3), s2v), cross(s2u, jet_vec(lo2, hi2, 4)));
  const IntervalVector dm2v = add_vec(cross(jet_vec(lo2, hi2, 4), s2v), cross(s2u, jet_vec(lo2, hi2, 5)));
  const IntervalVector dmc[4] = {cross(dm1u, m2), cross(dm1v, m2), cross(m1, dm2u), cross(m1, dm2v)};
  if (pin_axis < 0) {
    for (int k = 0; k < 4; ++k) {
      j_out[8 + k] = dot(dmc[k], ea_iv);
      j_out[12 + k] = dot(dmc[k], eb_iv);
    }
  } else {
    const IntervalVector& keep_e = drop_tangent_row == 0 ? eb_iv : ea_iv;
    for (int k = 0; k < 4; ++k) {
      j_out[8 + k] = dot(dmc[k], keep_e);
      j_out[12 + k] = point(k == pin_axis ? 1.0 : 0.0);
    }
  }
  return true;
}

bool node_coeffs_exact(const CadGeometry& geom, int32_t node, const double* coeff_lo,
                       const double* coeff_hi, int64_t coeff_count, int depth = 0) noexcept {
  if (depth > 32 || coeff_lo == nullptr || coeff_hi == nullptr || coeff_count < 0) return false;
  const phx_mc_cad_model& m = geom.model();
  if (node < 0 || node >= m.node_count) return false;
  const int64_t rb = m.node_real_offsets[node];
  const int64_t re = m.node_real_offsets[node + 1];
  if (rb < 0 || re < rb || re > coeff_count) return false;
  for (int64_t r = rb; r < re; ++r) {
    if (!std::isfinite(coeff_lo[r]) || !std::isfinite(coeff_hi[r]) || coeff_lo[r] != coeff_hi[r]) {
      return false;
    }
  }
  const Node& nd = geom.node(node);
  const int32_t kind = nd.kind;
  const bool has_child0 =
      (kind == PHX_MC_CAD_NODE_AFFINE || kind == PHX_MC_CAD_NODE_REPARAMETERIZED ||
       kind == PHX_MC_CAD_NODE_OFFSET_SURFACE || kind == PHX_MC_CAD_NODE_OFFSET_CURVE ||
       kind == PHX_MC_CAD_NODE_RULED || kind == PHX_MC_CAD_NODE_EXTRUSION ||
       kind == PHX_MC_CAD_NODE_REVOLUTION || kind == PHX_MC_CAD_NODE_SURFACE_MAPPED ||
       kind == PHX_MC_CAD_NODE_ISOPARAMETRIC || kind == PHX_MC_CAD_NODE_INTERSECTION);
  const bool has_child1 =
      (kind == PHX_MC_CAD_NODE_RULED || kind == PHX_MC_CAD_NODE_SURFACE_MAPPED ||
       kind == PHX_MC_CAD_NODE_INTERSECTION);
  if (has_child0 && nd.integer_count >= 1) {
    if (!node_coeffs_exact(geom, static_cast<int32_t>(nd.integers[0]), coeff_lo, coeff_hi,
                           coeff_count, depth + 1)) {
      return false;
    }
  }
  if (has_child1 && nd.integer_count >= 2) {
    if (!node_coeffs_exact(geom, static_cast<int32_t>(nd.integers[1]), coeff_lo, coeff_hi,
                           coeff_count, depth + 1)) {
      return false;
    }
  }
  return true;
}

enum class ExactQuadricTangency : int32_t {
  kUnknown = 0,
  kDisjointRefuted = 1,
  kParabolicProved = 2,
};

struct DyadicVec3 {
  Dyadic x;
  Dyadic y;
  Dyadic z;
};

DyadicVec3 dyadic_vec3(const double* p) { return {Dyadic(p[0]), Dyadic(p[1]), Dyadic(p[2])}; }
DyadicVec3 dyadic_sub(const DyadicVec3& a, const DyadicVec3& b) {
  return {a.x - b.x, a.y - b.y, a.z - b.z};
}
DyadicVec3 dyadic_scale(const Dyadic& s, const DyadicVec3& v) { return {s * v.x, s * v.y, s * v.z}; }
Dyadic dyadic_dot(const DyadicVec3& a, const DyadicVec3& b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
DyadicVec3 dyadic_cross(const DyadicVec3& a, const DyadicVec3& b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
Dyadic dyadic_sq(const Dyadic& v) { return v * v; }
Dyadic dyadic_abs(const Dyadic& v) { return v.sign() < 0 ? -v : v; }
bool dyadic_eq(const Dyadic& a, const Dyadic& b) { return (a - b).is_zero(); }

bool dyadic_frame_orthonormal(const DyadicVec3& u, const DyadicVec3& v, const DyadicVec3& w) {
  return dyadic_dot(u, u).is_positive_one() && dyadic_dot(v, v).is_positive_one() &&
         dyadic_dot(w, w).is_positive_one() && dyadic_dot(u, v).is_zero() &&
         dyadic_dot(u, w).is_zero() && dyadic_dot(v, w).is_zero();
}

ExactQuadricTangency exact_quadric_tangency_check(const CadGeometry& geom, int32_t s1, int32_t s2,
                                                  bool exact_coeffs) {
  if (!exact_coeffs) return ExactQuadricTangency::kUnknown;
  const Node& n1 = geom.node(s1);
  const Node& n2 = geom.node(s2);
  auto is_quadric = [](const Node& nd) {
    if (nd.kind != PHX_MC_CAD_NODE_TEMPLATE) return false;
    return nd.closed == ClosedForm::kPlane || nd.closed == ClosedForm::kSphere ||
           nd.closed == ClosedForm::kCylinder || nd.closed == ClosedForm::kCone;
  };
  if (!is_quadric(n1) || !is_quadric(n2)) return ExactQuadricTangency::kUnknown;

  auto extract = [](const Node& nd, DyadicVec3& orig, DyadicVec3& axis, Dyadic& s0,
                    Dyadic& s1_out) -> bool {
    const double* d = nd.closed_data;
    if (nd.closed == ClosedForm::kPlane) {
      if (nd.real_count < 9) return false;
      orig = dyadic_vec3(d);
      const DyadicVec3 u = dyadic_vec3(d + 3);
      const DyadicVec3 v = dyadic_vec3(d + 6);
      axis = dyadic_cross(u, v);
      if (!dyadic_dot(axis, axis).is_positive_one()) return false;
      s0 = Dyadic();
      s1_out = Dyadic();
      return true;
    }
    if (nd.closed == ClosedForm::kSphere || nd.closed == ClosedForm::kCylinder) {
      if (nd.real_count < 13) return false;
      orig = dyadic_vec3(d);
      const DyadicVec3 u = dyadic_vec3(d + 3);
      const DyadicVec3 v = dyadic_vec3(d + 6);
      axis = dyadic_vec3(d + 9);
      if (!dyadic_frame_orthonormal(u, v, axis)) return false;
      s0 = Dyadic(d[12]);
      s1_out = Dyadic();
      return !s0.is_zero();
    }
    if (nd.closed == ClosedForm::kCone) {
      if (nd.real_count < 14) return false;
      orig = dyadic_vec3(d);
      const DyadicVec3 u = dyadic_vec3(d + 3);
      const DyadicVec3 v = dyadic_vec3(d + 6);
      axis = dyadic_vec3(d + 9);
      if (!dyadic_frame_orthonormal(u, v, axis)) return false;
      s0 = Dyadic(d[12]);
      s1_out = Dyadic(d[13]);
      return !s1_out.is_zero();
    }
    return false;
  };

  DyadicVec3 o1, w1, o2, w2;
  Dyadic a0, a1, b0, b1;
  if (!extract(n1, o1, w1, a0, a1) || !extract(n2, o2, w2, b0, b1)) {
    return ExactQuadricTangency::kUnknown;
  }

  const ClosedForm k1 = n1.closed, k2 = n2.closed;
  if (k1 == ClosedForm::kSphere && k2 == ClosedForm::kSphere) {
    const DyadicVec3 d = dyadic_sub(o2, o1);
    const Dyadic d2 = dyadic_dot(d, d);
    const Dyadic r1 = dyadic_abs(a0), r2 = dyadic_abs(b0);
    if (d2.is_zero() && dyadic_eq(r1, r2)) return ExactQuadricTangency::kUnknown;
    const Dyadic sum2 = dyadic_sq(r1 + r2);
    const Dyadic diff2 = dyadic_sq(r1 - r2);
    if (!dyadic_eq(d2, sum2) && !dyadic_eq(d2, diff2)) {
      return ExactQuadricTangency::kDisjointRefuted;
    }
    return ExactQuadricTangency::kUnknown;
  }

  auto check_sphere_plane = [](const DyadicVec3& sc, const Dyadic& sr, const DyadicVec3& po,
                               const DyadicVec3& pn) -> ExactQuadricTangency {
    const Dyadic d = dyadic_dot(dyadic_sub(sc, po), pn);
    if (!dyadic_eq(dyadic_sq(d), dyadic_sq(sr))) return ExactQuadricTangency::kDisjointRefuted;
    return ExactQuadricTangency::kUnknown;
  };
  if (k1 == ClosedForm::kSphere && k2 == ClosedForm::kPlane) {
    return check_sphere_plane(o1, a0, o2, w2);
  }
  if (k1 == ClosedForm::kPlane && k2 == ClosedForm::kSphere) {
    return check_sphere_plane(o2, b0, o1, w1);
  }

  auto check_cyl_plane = [](const DyadicVec3& co, const DyadicVec3& cw, const Dyadic& cr,
                            const DyadicVec3& po, const DyadicVec3& pn) -> ExactQuadricTangency {
    if (!dyadic_dot(cw, pn).is_zero()) return ExactQuadricTangency::kDisjointRefuted;
    const Dyadic d = dyadic_dot(dyadic_sub(co, po), pn);
    if (dyadic_eq(dyadic_sq(d), dyadic_sq(cr))) return ExactQuadricTangency::kParabolicProved;
    return ExactQuadricTangency::kDisjointRefuted;
  };
  if (k1 == ClosedForm::kCylinder && k2 == ClosedForm::kPlane) {
    return check_cyl_plane(o1, w1, a0, o2, w2);
  }
  if (k1 == ClosedForm::kPlane && k2 == ClosedForm::kCylinder) {
    return check_cyl_plane(o2, w2, b0, o1, w1);
  }

  if (k1 == ClosedForm::kCylinder && k2 == ClosedForm::kCylinder) {
    const DyadicVec3 d = dyadic_sub(o2, o1);
    const DyadicVec3 c = dyadic_cross(w1, w2);
    const Dyadic c2 = dyadic_dot(c, c);
    const Dyadic r1 = dyadic_abs(a0), r2 = dyadic_abs(b0);
    const Dyadic sum2 = dyadic_sq(r1 + r2);
    const Dyadic diff2 = dyadic_sq(r1 - r2);
    if (c2.is_zero()) {
      const Dyadic dw = dyadic_dot(d, w1);
      const DyadicVec3 perp = dyadic_sub(d, dyadic_scale(dw, w1));
      const Dyadic p2 = dyadic_dot(perp, perp);
      if (p2.is_zero() && dyadic_eq(r1, r2)) return ExactQuadricTangency::kUnknown;
      if (dyadic_eq(p2, sum2) || dyadic_eq(p2, diff2)) {
        return ExactQuadricTangency::kParabolicProved;
      }
      return ExactQuadricTangency::kDisjointRefuted;
    }
    const Dyadic dc2 = dyadic_sq(dyadic_dot(d, c));
    if (!dyadic_eq(dc2, c2 * sum2) && !dyadic_eq(dc2, c2 * diff2)) {
      return ExactQuadricTangency::kDisjointRefuted;
    }
    return ExactQuadricTangency::kUnknown;
  }

  auto check_sphere_cyl = [](const DyadicVec3& sc, const Dyadic& sr, const DyadicVec3& co,
                             const DyadicVec3& cw, const Dyadic& cr) -> ExactQuadricTangency {
    const DyadicVec3 d = dyadic_sub(sc, co);
    const Dyadic dw = dyadic_dot(d, cw);
    const DyadicVec3 perp = dyadic_sub(d, dyadic_scale(dw, cw));
    const Dyadic p2 = dyadic_dot(perp, perp);
    const Dyadic rs = dyadic_abs(sr), rc = dyadic_abs(cr);
    if (p2.is_zero()) {
      return dyadic_eq(rs, rc) ? ExactQuadricTangency::kParabolicProved
                               : ExactQuadricTangency::kDisjointRefuted;
    }
    if (!dyadic_eq(p2, dyadic_sq(rs + rc)) && !dyadic_eq(p2, dyadic_sq(rs - rc))) {
      return ExactQuadricTangency::kDisjointRefuted;
    }
    return ExactQuadricTangency::kUnknown;
  };
  if (k1 == ClosedForm::kSphere && k2 == ClosedForm::kCylinder) {
    return check_sphere_cyl(o1, a0, o2, w2, b0);
  }
  if (k1 == ClosedForm::kCylinder && k2 == ClosedForm::kSphere) {
    return check_sphere_cyl(o2, b0, o1, w1, a0);
  }

  auto check_cone_plane = [](const DyadicVec3& co, const DyadicVec3& cw, const Dyadic& r0,
                             const Dyadic& slope, const DyadicVec3& po,
                             const DyadicVec3& pn) -> ExactQuadricTangency {
    const Dyadic wn = dyadic_dot(cw, pn);
    const Dyadic s2 = dyadic_sq(slope);
    const Dyadic lhs = dyadic_sq(wn) * (Dyadic(1.0) + s2);
    const Dyadic apex_num = dyadic_dot(dyadic_sub(dyadic_scale(slope, dyadic_sub(co, po)),
                                                  dyadic_scale(r0, cw)),
                                       pn);
    if (dyadic_eq(lhs, s2) && apex_num.is_zero()) return ExactQuadricTangency::kParabolicProved;
    return ExactQuadricTangency::kDisjointRefuted;
  };
  if (k1 == ClosedForm::kCone && k2 == ClosedForm::kPlane) {
    return check_cone_plane(o1, w1, a0, a1, o2, w2);
  }
  if (k1 == ClosedForm::kPlane && k2 == ClosedForm::kCone) {
    return check_cone_plane(o2, w2, b0, b1, o1, w1);
  }
  return ExactQuadricTangency::kUnknown;
}

}  // namespace

void interval_mat_vec(int32_t dim, const double* mat, const Interval* vec, Interval* out) noexcept {
  for (int32_t i = 0; i < dim; ++i) {
    Interval acc = point(0.0);
    for (int32_t j = 0; j < dim; ++j) {
      acc = add(acc, multiply(point(mat[i * dim + j]), vec[j]));
    }
    out[i] = acc;
  }
}

void interval_mat_mat(int32_t dim, const double* mat, const Interval* rhs, Interval* out) noexcept {
  for (int32_t i = 0; i < dim; ++i) {
    for (int32_t j = 0; j < dim; ++j) {
      Interval acc = point(0.0);
      for (int32_t k = 0; k < dim; ++k) {
        acc = add(acc, multiply(point(mat[i * dim + k]), rhs[k * dim + j]));
      }
      out[i * dim + j] = acc;
    }
  }
}

void interval_residual_identity(int32_t dim, const double* preconditioner, const Interval* jacobian,
                                Interval* residual) noexcept {
  for (int32_t i = 0; i < dim; ++i) {
    for (int32_t j = 0; j < dim; ++j) {
      Interval entry = point(i == j ? 1.0 : 0.0);
      for (int32_t k = 0; k < dim; ++k) {
        entry = subtract(entry, multiply(point(preconditioner[i * dim + k]), jacobian[k * dim + j]));
      }
      residual[i * dim + j] = entry;
    }
  }
}

double interval_inf_norm(int32_t dim, const Interval* matrix) noexcept {
  double norm = 0.0;
  for (int32_t i = 0; i < dim; ++i) {
    double row = 0.0;
    for (int32_t j = 0; j < dim; ++j) {
      const Interval& entry = matrix[i * dim + j];
      if (!finite(entry)) return std::numeric_limits<double>::infinity();
      row = geometry::next_up(row + magnitude(entry));
    }
    norm = std::max(norm, row);
  }
  return norm;
}

bool solve_dense_linear(int32_t dim, const double* matrix, const double* rhs,
                        double* solution) noexcept {
  if (dim < 1 || dim > kMaxDenseSolveDim || matrix == nullptr || rhs == nullptr ||
      solution == nullptr) {
    return false;
  }
  double aug[kMaxDenseSolveDim][kMaxDenseSolveDim + 1];
  for (int32_t i = 0; i < dim; ++i) {
    for (int32_t j = 0; j < dim; ++j) {
      const double v = matrix[i * dim + j];
      if (!std::isfinite(v)) return false;
      aug[i][j] = v;
    }
    if (!std::isfinite(rhs[i])) return false;
    aug[i][dim] = rhs[i];
  }
  for (int32_t col = 0; col < dim; ++col) {
    int32_t pivot_row = col;
    double best = std::fabs(aug[col][col]);
    for (int32_t row = col + 1; row < dim; ++row) {
      const double cand = std::fabs(aug[row][col]);
      if (cand > best) {
        best = cand;
        pivot_row = row;
      }
    }
    if (!(best > 0.0) || !std::isfinite(best)) return false;
    if (pivot_row != col) {
      for (int32_t j = col; j <= dim; ++j) std::swap(aug[col][j], aug[pivot_row][j]);
    }
    const double pivot = aug[col][col];
    for (int32_t row = col + 1; row < dim; ++row) {
      const double factor = aug[row][col] / pivot;
      aug[row][col] = 0.0;
      for (int32_t j = col + 1; j <= dim; ++j) aug[row][j] -= factor * aug[col][j];
    }
  }
  for (int32_t i = dim - 1; i >= 0; --i) {
    double sum = aug[i][dim];
    for (int32_t j = i + 1; j < dim; ++j) sum -= aug[i][j] * solution[j];
    solution[i] = sum / aug[i][i];
    if (!std::isfinite(solution[i])) return false;
  }
  return true;
}

bool invert_dense_matrix(int32_t dim, const double* matrix, double* inverse) noexcept {
  if (dim < 1 || dim > kMaxKrawczykDim || matrix == nullptr || inverse == nullptr) return false;
  double aug[kMaxKrawczykDim][2 * kMaxKrawczykDim];
  for (int32_t i = 0; i < dim; ++i) {
    for (int32_t j = 0; j < dim; ++j) {
      const double v = matrix[i * dim + j];
      if (!std::isfinite(v)) return false;
      aug[i][j] = v;
      aug[i][dim + j] = (i == j) ? 1.0 : 0.0;
    }
  }
  for (int32_t col = 0; col < dim; ++col) {
    int32_t pivot_row = col;
    double best = std::fabs(aug[col][col]);
    for (int32_t row = col + 1; row < dim; ++row) {
      const double cand = std::fabs(aug[row][col]);
      if (cand > best) {
        best = cand;
        pivot_row = row;
      }
    }
    if (!(best > 0.0) || !std::isfinite(best)) return false;
    if (pivot_row != col) {
      for (int32_t j = 0; j < 2 * dim; ++j) std::swap(aug[col][j], aug[pivot_row][j]);
    }
    const double inv_pivot = 1.0 / aug[col][col];
    if (!std::isfinite(inv_pivot)) return false;
    for (int32_t j = 0; j < 2 * dim; ++j) aug[col][j] *= inv_pivot;
    aug[col][col] = 1.0;
    for (int32_t row = 0; row < dim; ++row) {
      if (row == col) continue;
      const double factor = aug[row][col];
      if (factor == 0.0) continue;
      for (int32_t j = 0; j < 2 * dim; ++j) aug[row][j] -= factor * aug[col][j];
    }
  }
  for (int32_t i = 0; i < dim; ++i) {
    for (int32_t j = 0; j < dim; ++j) {
      const double val = aug[i][dim + j];
      if (!std::isfinite(val)) return false;
      inverse[i * dim + j] = val;
    }
  }
  return true;
}

void bind_interval_workspace(IntervalEvaluationWorkspace& ws, const double* coeff_lo,
                             const double* coeff_hi, int64_t coeff_count) noexcept {
  ws.coefficient_lower = coeff_lo;
  ws.coefficient_upper = coeff_hi;
  ws.coefficient_count = coeff_count;
}

bool eval_interval_jets_tight(const CadGeometry& geom, int32_t node, const double* input_lo,
                              const double* input_hi, int order, double* out_lo, double* out_hi,
                              IntervalEvaluationWorkspace& ws) {
  const bool previous = ws.direct_template;
  bool ok = false;
  for (const bool direct : {true, false}) {
    ws.direct_template = direct;
    if (geom.interval_jets(node, input_lo, input_hi, order, out_lo, out_hi, ws) == PHX_MC_OK) {
      ok = true;
      break;
    }
  }
  ws.direct_template = previous;
  return ok;
}

namespace krawczyk_detail {

KrawczykStatus krawczyk_step_erased(int32_t dim, const double* box_lo, const double* box_hi,
                                    const void* context, EvalCallback callback, KrawczykBox& out) {
  double lo_in[kMaxKrawczykDim]{}, hi_in[kMaxKrawczykDim]{};
  const bool valid_dim = (dim >= 1 && dim <= kMaxKrawczykDim);
  if (valid_dim && box_lo != nullptr && box_hi != nullptr) {
    for (int32_t i = 0; i < dim; ++i) {
      lo_in[i] = box_lo[i];
      hi_in[i] = box_hi[i];
    }
  }
  out = KrawczykBox{};
  out.dim = dim;
  const GradualNearestScope mode;
  if (!mode.established() || !valid_dim || box_lo == nullptr || box_hi == nullptr ||
      callback == nullptr) {
    return KrawczykStatus::kUnresolved;
  }
  for (int32_t i = 0; i < dim; ++i) {
    if (!std::isfinite(lo_in[i]) || !std::isfinite(hi_in[i]) || !(lo_in[i] <= hi_in[i])) {
      return KrawczykStatus::kUnresolved;
    }
    out.lower[i] = lo_in[i];
    out.upper[i] = hi_in[i];
    out.midpoint[i] = interval_midpoint({lo_in[i], hi_in[i]});
  }
  Interval f_box[kMaxKrawczykDim], jac_box[kMaxKrawczykDim * kMaxKrawczykDim];
  if (!callback(context, lo_in, hi_in, true, f_box, jac_box)) {
    return KrawczykStatus::kUnresolved;
  }
  for (int32_t i = 0; i < dim; ++i) {
    if (!finite(f_box[i])) return KrawczykStatus::kUnresolved;
    if (f_box[i].lower > 0.0 || f_box[i].upper < 0.0) {
      out.status = KrawczykStatus::kEmpty;
      return KrawczykStatus::kEmpty;
    }
  }
  for (int32_t k = 0; k < dim * dim; ++k) {
    if (!finite(jac_box[k])) return KrawczykStatus::kUnresolved;
  }
  Interval f_mid[kMaxKrawczykDim], jac_mid[kMaxKrawczykDim * kMaxKrawczykDim];
  if (!callback(context, out.midpoint, out.midpoint, true, f_mid, jac_mid)) {
    return KrawczykStatus::kUnresolved;
  }
  for (int32_t i = 0; i < dim; ++i) {
    if (!finite(f_mid[i])) return KrawczykStatus::kUnresolved;
  }
  double j_point[kMaxKrawczykDim * kMaxKrawczykDim];
  bool mid_jac_ok = true;
  for (int32_t k = 0; k < dim * dim; ++k) {
    if (!finite(jac_mid[k])) {
      mid_jac_ok = false;
      break;
    }
    j_point[k] = interval_midpoint(jac_mid[k]);
  }
  bool inverted = mid_jac_ok && invert_dense_matrix(dim, j_point, out.preconditioner);
  if (!inverted) {
    for (int32_t k = 0; k < dim * dim; ++k) j_point[k] = interval_midpoint(jac_box[k]);
    inverted = invert_dense_matrix(dim, j_point, out.preconditioner);
  }
  if (!inverted) return KrawczykStatus::kUnresolved;

  Interval residual_e[kMaxKrawczykDim * kMaxKrawczykDim];
  interval_residual_identity(dim, out.preconditioner, jac_box, residual_e);
  const double rho = interval_inf_norm(dim, residual_e);
  out.contraction = rho;
  if (!std::isfinite(rho)) return KrawczykStatus::kUnresolved;

  Interval y_fmid[kMaxKrawczykDim], dx[kMaxKrawczykDim], k_box[kMaxKrawczykDim];
  interval_mat_vec(dim, out.preconditioner, f_mid, y_fmid);
  for (int32_t i = 0; i < dim; ++i) {
    dx[i] = subtract(Interval{lo_in[i], hi_in[i]}, point(out.midpoint[i]));
  }
  for (int32_t i = 0; i < dim; ++i) {
    Interval value = subtract(point(out.midpoint[i]), y_fmid[i]);
    for (int32_t j = 0; j < dim; ++j) {
      value = add(value, multiply(residual_e[i * dim + j], dx[j]));
    }
    if (!finite(value)) return KrawczykStatus::kUnresolved;
    k_box[i] = value;
  }
  bool strict_inside = true;
  bool shrunk = false;
  for (int32_t i = 0; i < dim; ++i) {
    const double next_lo = std::max(lo_in[i], k_box[i].lower);
    const double next_hi = std::min(hi_in[i], k_box[i].upper);
    if (!(next_lo <= next_hi)) {
      out.status = KrawczykStatus::kEmpty;
      return KrawczykStatus::kEmpty;
    }
    if (!(k_box[i].lower > lo_in[i] && k_box[i].upper < hi_in[i])) strict_inside = false;
    if (next_lo > lo_in[i] || next_hi < hi_in[i]) shrunk = true;
    out.lower[i] = next_lo;
    out.upper[i] = next_hi;
  }
  if (strict_inside && rho < 1.0) {
    out.status = KrawczykStatus::kUnique;
  } else if (shrunk) {
    out.status = KrawczykStatus::kContracted;
  } else {
    out.status = KrawczykStatus::kUnresolved;
  }
  return out.status;
}

KrawczykStatus krawczyk_polish_erased(int32_t dim, const double* box_lo, const double* box_hi,
                                      int32_t max_iterations, const void* context,
                                      EvalCallback callback, KrawczykBox& out) {
  KrawczykStatus status = krawczyk_step_erased(dim, box_lo, box_hi, context, callback, out);
  if (status == KrawczykStatus::kEmpty || status == KrawczykStatus::kUnresolved) return status;
  bool ever_unique = (status == KrawczykStatus::kUnique);
  double best_rho = out.contraction;
  for (int32_t iter = 1; iter < max_iterations; ++iter) {
    KrawczykBox next;
    const KrawczykStatus next_status =
        krawczyk_step_erased(dim, out.lower, out.upper, context, callback, next);
    if (next_status == KrawczykStatus::kEmpty) {
      if (ever_unique) break;
      out = next;
      return KrawczykStatus::kEmpty;
    }
    if (next_status == KrawczykStatus::kUnresolved) break;
    bool improved = false;
    for (int32_t i = 0; i < dim; ++i) {
      if (next.lower[i] > out.lower[i] || next.upper[i] < out.upper[i]) improved = true;
    }
    out = next;
    if (next_status == KrawczykStatus::kUnique) {
      ever_unique = true;
      best_rho = std::min(best_rho, next.contraction);
    }
    if (!improved) break;
  }
  if (ever_unique) {
    out.status = KrawczykStatus::kUnique;
    out.contraction = std::min(out.contraction, best_rho);
  }
  return out.status;
}

}  // namespace krawczyk_detail

KrawczykStatus krawczyk_trim_curves_2d(const CadGeometry& geom, int32_t pcurve1, int32_t pcurve2,
                                       const double box_lo[2], const double box_hi[2],
                                       const double* periodic_shift,
                                       IntervalEvaluationWorkspace& ws, KrawczykBox& out) {
  const double shift[2] = {periodic_shift != nullptr ? periodic_shift[0] : 0.0,
                           periodic_shift != nullptr ? periodic_shift[1] : 0.0};
  auto eval = [&](const double* lo, const double* hi, bool need_jac, Interval* f_out,
                  Interval* j_out) -> bool {
    const int order = need_jac ? 1 : 0;
    double lo1[4], hi1[4], lo2[4], hi2[4];
    if (!eval_interval_jets_tight(geom, pcurve1, lo, hi, order, lo1, hi1, ws) ||
        !eval_interval_jets_tight(geom, pcurve2, lo + 1, hi + 1, order, lo2, hi2, ws)) {
      return false;
    }
    if (f_out != nullptr) {
      for (int c = 0; c < 2; ++c) {
        f_out[c] = subtract(subtract(Interval{lo1[c], hi1[c]}, Interval{lo2[c], hi2[c]}),
                            point(shift[c]));
      }
    }
    if (need_jac && j_out != nullptr) {
      for (int c = 0; c < 2; ++c) {
        j_out[2 * c + 0] = Interval{lo1[2 + c], hi1[2 + c]};
        j_out[2 * c + 1] = interval_neg(Interval{lo2[2 + c], hi2[2 + c]});
      }
    }
    return true;
  };
  return krawczyk_step(2, box_lo, box_hi, eval, out);
}

KrawczykStatus krawczyk_point_projection_2d(const CadGeometry& geom, int32_t surf_node,
                                            const double target[3], const double box_lo[2],
                                            const double box_hi[2],
                                            IntervalEvaluationWorkspace& ws, KrawczykBox& out) {
  auto eval = [&](const double* lo, const double* hi, bool need_jac, Interval* f_out,
                  Interval* j_out) -> bool {
    const int order = need_jac ? 2 : 1;
    double slo[18], shi[18];
    if (!eval_interval_jets_tight(geom, surf_node, lo, hi, order, slo, shi, ws)) return false;
    const IntervalVector sp = jet_vec(slo, shi, 0);
    const IntervalVector su = jet_vec(slo, shi, 1);
    const IntervalVector sv = jet_vec(slo, shi, 2);
    IntervalVector d;
    for (int c = 0; c < 3; ++c) d[c] = subtract(sp[c], point(target[c]));
    if (f_out != nullptr) {
      f_out[0] = dot(d, su);
      f_out[1] = dot(d, sv);
    }
    if (need_jac && j_out != nullptr) {
      const IntervalVector suu = jet_vec(slo, shi, 3);
      const IntervalVector suv = jet_vec(slo, shi, 4);
      const IntervalVector svv = jet_vec(slo, shi, 5);
      const Interval uu = add(add(interval_sq(su[0]), interval_sq(su[1])), interval_sq(su[2]));
      const Interval vv = add(add(interval_sq(sv[0]), interval_sq(sv[1])), interval_sq(sv[2]));
      const Interval uv = dot(su, sv);
      const Interval mixed = add(uv, dot(d, suv));
      j_out[0] = add(uu, dot(d, suu));
      j_out[1] = mixed;
      j_out[2] = mixed;
      j_out[3] = add(vv, dot(d, svv));
    }
    return true;
  };
  return krawczyk_step(2, box_lo, box_hi, eval, out);
}

KrawczykStatus krawczyk_curve_surface_3d(const CadGeometry& geom, int32_t curve_node,
                                         int32_t surf_node, const double box_lo[3],
                                         const double box_hi[3], IntervalEvaluationWorkspace& ws,
                                         KrawczykBox& out) {
  auto eval = [&](const double* lo, const double* hi, bool need_jac, Interval* f_out,
                  Interval* j_out) -> bool {
    const int order = need_jac ? 1 : 0;
    double clo[6], chi[6], slo[9], shi[9];
    if (!eval_interval_jets_tight(geom, curve_node, lo, hi, order, clo, chi, ws) ||
        !eval_interval_jets_tight(geom, surf_node, lo + 1, hi + 1, order, slo, shi, ws)) {
      return false;
    }
    if (f_out != nullptr) {
      for (int c = 0; c < 3; ++c) {
        f_out[c] = subtract(Interval{clo[c], chi[c]}, Interval{slo[c], shi[c]});
      }
    }
    if (need_jac && j_out != nullptr) {
      for (int c = 0; c < 3; ++c) {
        j_out[3 * c + 0] = Interval{clo[3 + c], chi[3 + c]};
        j_out[3 * c + 1] = interval_neg(Interval{slo[3 + c], shi[3 + c]});
        j_out[3 * c + 2] = interval_neg(Interval{slo[6 + c], shi[6 + c]});
      }
    }
    return true;
  };
  return krawczyk_step(3, box_lo, box_hi, eval, out);
}

KrawczykStatus krawczyk_ssi_slice_3d(const CadGeometry& geom, int32_t surf1, int32_t surf2,
                                     int32_t fixed_axis, double fixed_lo, double fixed_hi,
                                     const double box_lo[3], const double box_hi[3],
                                     IntervalEvaluationWorkspace& ws, KrawczykBox& out) {
  if (fixed_axis < 0 || fixed_axis > 3 || !std::isfinite(fixed_lo) || !std::isfinite(fixed_hi) ||
      !(fixed_lo <= fixed_hi)) {
    out = KrawczykBox{};
    return KrawczykStatus::kUnresolved;
  }
  int32_t free_axes[3];
  for (int32_t k = 0, f = 0; k < 4; ++k) {
    if (k != fixed_axis) free_axes[f++] = k;
  }
  auto eval = [&](const double* lo, const double* hi, bool need_jac, Interval* f_out,
                  Interval* j_out) -> bool {
    double qlo[4], qhi[4];
    qlo[fixed_axis] = fixed_lo;
    qhi[fixed_axis] = fixed_hi;
    for (int f = 0; f < 3; ++f) {
      qlo[free_axes[f]] = lo[f];
      qhi[free_axes[f]] = hi[f];
    }
    const int order = need_jac ? 1 : 0;
    double lo1[9], hi1[9], lo2[9], hi2[9];
    if (!eval_interval_jets_tight(geom, surf1, qlo, qhi, order, lo1, hi1, ws) ||
        !eval_interval_jets_tight(geom, surf2, qlo + 2, qhi + 2, order, lo2, hi2, ws)) {
      return false;
    }
    if (f_out != nullptr) {
      for (int c = 0; c < 3; ++c) {
        f_out[c] = subtract(Interval{lo1[c], hi1[c]}, Interval{lo2[c], hi2[c]});
      }
    }
    if (need_jac && j_out != nullptr) {
      for (int c = 0; c < 3; ++c) {
        for (int f = 0; f < 3; ++f) {
          const int32_t k = free_axes[f];
          if (k < 2) {
            j_out[3 * c + f] = Interval{lo1[3 * (1 + k) + c], hi1[3 * (1 + k) + c]};
          } else {
            j_out[3 * c + f] =
                interval_neg(Interval{lo2[3 * (1 + k - 2) + c], hi2[3 * (1 + k - 2) + c]});
          }
        }
      }
    }
    return true;
  };
  return krawczyk_step(3, box_lo, box_hi, eval, out);
}

KrawczykStatus krawczyk_rolling_ball_5d(const CadGeometry& geom, const RollingBallConfig& config,
                                        const double box_lo[5], const double box_hi[5],
                                        IntervalEvaluationWorkspace& ws, KrawczykBox& out) {
  auto eval = [&](const double* lo, const double* hi, bool need_jac, Interval* f_out,
                  Interval* j_out) -> bool {
    double lo1[18], hi1[18], lo2[18], hi2[18];
    if (!eval_interval_jets_tight(geom, config.surf1, lo, hi, 2, lo1, hi1, ws) ||
        !eval_interval_jets_tight(geom, config.surf2, lo + 2, hi + 2, 2, lo2, hi2, ws)) {
      return false;
    }
    IntervalVector n1, n1u, n1v, n2, n2u, n2v;
    if (!unit_normal_and_partials(lo1, hi1, n1, n1u, n1v) ||
        !unit_normal_and_partials(lo2, hi2, n2, n2u, n2v)) {
      return false;
    }
    const Interval r1 = point(config.radius1), r2 = point(config.radius2);
    const IntervalVector s1p = jet_vec(lo1, hi1, 0), s2p = jet_vec(lo2, hi2, 0);
    const IntervalVector s1u = jet_vec(lo1, hi1, 1), s1v = jet_vec(lo1, hi1, 2);
    const IntervalVector s2u = jet_vec(lo2, hi2, 1), s2v = jet_vec(lo2, hi2, 2);
    IntervalVector c1, c2, c1u, c1v, c2u, c2v;
    for (int c = 0; c < 3; ++c) {
      c1[c] = add(s1p[c], multiply(r1, n1[c]));
      c2[c] = add(s2p[c], multiply(r2, n2[c]));
      c1u[c] = add(s1u[c], multiply(r1, n1u[c]));
      c1v[c] = add(s1v[c], multiply(r1, n1v[c]));
      c2u[c] = add(s2u[c], multiply(r2, n2u[c]));
      c2v[c] = add(s2v[c], multiply(r2, n2v[c]));
    }
    const Interval s_iv{lo[4], hi[4]};
    IntervalVector gamma, gamma_d1, gamma_d2;
    if (config.spine_curve >= 0) {
      double glo[9], ghi[9];
      if (!eval_interval_jets_tight(geom, config.spine_curve, lo + 4, hi + 4, need_jac ? 2 : 1, glo,
                                    ghi, ws)) {
        return false;
      }
      gamma = jet_vec(glo, ghi, 0);
      gamma_d1 = jet_vec(glo, ghi, 1);
      if (need_jac) gamma_d2 = jet_vec(glo, ghi, 2);
    } else {
      for (int c = 0; c < 3; ++c) {
        gamma[c] = add(point(config.p_ref[c]), multiply(s_iv, point(config.t_ref[c])));
        gamma_d1[c] = point(config.t_ref[c]);
        gamma_d2[c] = point(0.0);
      }
    }
    IntervalVector c1_minus_g, c1_minus_pref;
    const IntervalVector tref_iv = {point(config.t_ref[0]), point(config.t_ref[1]),
                                    point(config.t_ref[2])};
    for (int c = 0; c < 3; ++c) {
      c1_minus_g[c] = subtract(c1[c], gamma[c]);
      c1_minus_pref[c] = subtract(c1[c], point(config.p_ref[c]));
    }
    if (f_out != nullptr) {
      for (int c = 0; c < 3; ++c) f_out[c] = subtract(c1[c], c2[c]);
      f_out[3] = dot(c1_minus_g, gamma_d1);
      f_out[4] = config.fix_spine_param ? subtract(s_iv, point(config.fixed_s))
                                        : dot(c1_minus_pref, tref_iv);
    }
    if (need_jac && j_out != nullptr) {
      for (int k = 0; k < 25; ++k) j_out[k] = point(0.0);
      for (int c = 0; c < 3; ++c) {
        j_out[5 * c + 0] = c1u[c];
        j_out[5 * c + 1] = c1v[c];
        j_out[5 * c + 2] = interval_neg(c2u[c]);
        j_out[5 * c + 3] = interval_neg(c2v[c]);
      }
      j_out[15 + 0] = dot(c1u, gamma_d1);
      j_out[15 + 1] = dot(c1v, gamma_d1);
      const Interval g1_sq =
          add(add(interval_sq(gamma_d1[0]), interval_sq(gamma_d1[1])), interval_sq(gamma_d1[2]));
      j_out[15 + 4] = subtract(dot(c1_minus_g, gamma_d2), g1_sq);
      if (config.fix_spine_param) {
        j_out[20 + 4] = point(1.0);
      } else {
        j_out[20 + 0] = dot(c1u, tref_iv);
        j_out[20 + 1] = dot(c1v, tref_iv);
      }
    }
    return true;
  };
  return krawczyk_step(5, box_lo, box_hi, eval, out);
}

KrawczykStatus krawczyk_triple_surface_6d(const CadGeometry& geom, int32_t surf1, int32_t surf2,
                                          int32_t surf3, const double box_lo[6],
                                          const double box_hi[6], IntervalEvaluationWorkspace& ws,
                                          KrawczykBox& out) {
  auto eval = [&](const double* lo, const double* hi, bool need_jac, Interval* f_out,
                  Interval* j_out) -> bool {
    const int order = need_jac ? 1 : 0;
    double lo1[9], hi1[9], lo2[9], hi2[9], lo3[9], hi3[9];
    if (!eval_interval_jets_tight(geom, surf1, lo, hi, order, lo1, hi1, ws) ||
        !eval_interval_jets_tight(geom, surf2, lo + 2, hi + 2, order, lo2, hi2, ws) ||
        !eval_interval_jets_tight(geom, surf3, lo + 4, hi + 4, order, lo3, hi3, ws)) {
      return false;
    }
    if (f_out != nullptr) {
      for (int c = 0; c < 3; ++c) {
        const Interval s1c{lo1[c], hi1[c]};
        f_out[c] = subtract(s1c, Interval{lo2[c], hi2[c]});
        f_out[3 + c] = subtract(s1c, Interval{lo3[c], hi3[c]});
      }
    }
    if (need_jac && j_out != nullptr) {
      for (int k = 0; k < 36; ++k) j_out[k] = point(0.0);
      for (int c = 0; c < 3; ++c) {
        const Interval s1u{lo1[3 + c], hi1[3 + c]}, s1v{lo1[6 + c], hi1[6 + c]};
        j_out[6 * c + 0] = s1u;
        j_out[6 * c + 1] = s1v;
        j_out[6 * c + 2] = interval_neg(Interval{lo2[3 + c], hi2[3 + c]});
        j_out[6 * c + 3] = interval_neg(Interval{lo2[6 + c], hi2[6 + c]});
        j_out[6 * (3 + c) + 0] = s1u;
        j_out[6 * (3 + c) + 1] = s1v;
        j_out[6 * (3 + c) + 4] = interval_neg(Interval{lo3[3 + c], hi3[3 + c]});
        j_out[6 * (3 + c) + 5] = interval_neg(Interval{lo3[6 + c], hi3[6 + c]});
      }
    }
    return true;
  };
  return krawczyk_step(6, box_lo, box_hi, eval, out);
}

int32_t deflate_ssi_singularity(const CadGeometry& geom, int32_t s1, int32_t s2,
                                const double q_init[4], const double box_lo[4],
                                const double box_hi[4], const double* coeff_lo,
                                const double* coeff_hi, int64_t coeff_count, SsiSingularity& out) {
  out = SsiSingularity{};
  const GradualNearestScope mode;
  if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
  if (q_init == nullptr || box_lo == nullptr || box_hi == nullptr) return PHX_MC_INVALID_ARGUMENT;
  double q[4];
  for (int k = 0; k < 4; ++k) {
    if (!std::isfinite(q_init[k]) || !std::isfinite(box_lo[k]) || !std::isfinite(box_hi[k]) ||
        !(box_lo[k] <= box_hi[k])) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    q[k] = std::clamp(q_init[k], box_lo[k], box_hi[k]);
  }
  EvaluationWorkspace pt_ws;
  double j1[18], j2[18];
  double n_ref[3]{}, ea[3]{}, eb[3]{};

  // Augmented Newton / Levenberg-Marquardt on [S1-S2=0, (M1xM2).ea=0, (M1xM2).eb=0].
  double lm_lambda = 1e-10;
  for (int iter = 0; iter < 32; ++iter) {
    if (!geom.jets(s1, q, 2, j1, pt_ws) || !geom.jets(s2, q + 2, 2, j2, pt_ws)) {
      return PHX_MC_UNRESOLVED;
    }
    double m1[3];
    cross3(j1 + 3, j1 + 6, m1);
    if (!normalize3(m1, n_ref)) return PHX_MC_UNRESOLVED;
    build_tangent_frame(n_ref, ea, eb);

    double r5[5], jac5[20];
    eval_tangency_system_point(j1, j2, ea, eb, r5, jac5);
    const double err2 = r5[0] * r5[0] + r5[1] * r5[1] + r5[2] * r5[2] +
                        r5[3] * r5[3] + r5[4] * r5[4];
    if (err2 <= 1e-28) break;

    // Try direct 4x4 tangent-plane Newton first (quadratic convergence for non-parabolic roots).
    double r4[4], jac4[16], dq[4];
    r4[0] = dot3(r5, ea);
    r4[1] = dot3(r5, eb);
    r4[2] = r5[3];
    r4[3] = r5[4];
    for (int k = 0; k < 4; ++k) {
      const double col_s[3] = {jac5[k], jac5[4 + k], jac5[8 + k]};
      jac4[0 + k] = dot3(col_s, ea);
      jac4[4 + k] = dot3(col_s, eb);
      jac4[8 + k] = jac5[12 + k];
      jac4[12 + k] = jac5[16 + k];
    }
    bool accepted = false;
    if (solve_dense_linear(4, jac4, r4, dq)) {
      double q_try[4];
      for (int k = 0; k < 4; ++k) q_try[k] = std::clamp(q[k] - dq[k], box_lo[k], box_hi[k]);
      double j1_try[18], j2_try[18], r5_try[5], jac5_try[20];
      if (geom.jets(s1, q_try, 2, j1_try, pt_ws) && geom.jets(s2, q_try + 2, 2, j2_try, pt_ws)) {
        eval_tangency_system_point(j1_try, j2_try, ea, eb, r5_try, jac5_try);
        const double err2_try = r5_try[0] * r5_try[0] + r5_try[1] * r5_try[1] +
                                r5_try[2] * r5_try[2] + r5_try[3] * r5_try[3] +
                                r5_try[4] * r5_try[4];
        if (err2_try < err2 || err2_try <= 1e-26) {
          for (int k = 0; k < 4; ++k) q[k] = q_try[k];
          accepted = true;
        }
      }
    }
    if (!accepted) {
      // Levenberg-Marquardt step on the full 5x4 system (handles rank-3 parabolic tangencies).
      double ata[16]{}, atr[4]{};
      for (int i = 0; i < 4; ++i) {
        for (int row = 0; row < 5; ++row) {
          atr[i] += jac5[4 * row + i] * r5[row];
          for (int j = 0; j < 4; ++j) ata[4 * i + j] += jac5[4 * row + i] * jac5[4 * row + j];
        }
      }
      const double trace = std::max(1.0, ata[0] + ata[5] + ata[10] + ata[15]);
      for (int attempt = 0; attempt < 8; ++attempt) {
        double damped[16];
        for (int k = 0; k < 16; ++k) damped[k] = ata[k];
        for (int i = 0; i < 4; ++i) damped[4 * i + i] += lm_lambda * trace;
        if (!solve_dense_linear(4, damped, atr, dq)) {
          lm_lambda *= 10.0;
          continue;
        }
        double q_try[4];
        for (int k = 0; k < 4; ++k) q_try[k] = std::clamp(q[k] - dq[k], box_lo[k], box_hi[k]);
        double j1_try[18], j2_try[18], r5_try[5], jac5_try[20];
        if (geom.jets(s1, q_try, 2, j1_try, pt_ws) && geom.jets(s2, q_try + 2, 2, j2_try, pt_ws)) {
          eval_tangency_system_point(j1_try, j2_try, ea, eb, r5_try, jac5_try);
          const double err2_try = r5_try[0] * r5_try[0] + r5_try[1] * r5_try[1] +
                                  r5_try[2] * r5_try[2] + r5_try[3] * r5_try[3] +
                                  r5_try[4] * r5_try[4];
          if (err2_try < err2) {
            for (int k = 0; k < 4; ++k) q[k] = q_try[k];
            lm_lambda = std::max(1e-14, lm_lambda * 0.25);
            accepted = true;
            break;
          }
        }
        lm_lambda = std::min(1e6, lm_lambda * 10.0);
      }
    }
    if (!accepted) break;
  }

  if (!geom.jets(s1, q, 2, j1, pt_ws) || !geom.jets(s2, q + 2, 2, j2, pt_ws)) {
    return PHX_MC_UNRESOLVED;
  }
  double m1[3], m2[3], n1[3], n2[3], ncross[3];
  cross3(j1 + 3, j1 + 6, m1);
  cross3(j2 + 3, j2 + 6, m2);
  if (!normalize3(m1, n1) || !normalize3(m2, n2)) return PHX_MC_UNRESOLVED;
  cross3(n1, n2, ncross);
  const double gap[3] = {j1[0] - j2[0], j1[1] - j2[1], j1[2] - j2[2]};
  const double gap_norm = std::sqrt(dot3(gap, gap));
  const double sin_angle = std::sqrt(dot3(ncross, ncross));
  const double pt_scale = std::max({1.0, std::sqrt(dot3(j1, j1)), std::sqrt(dot3(j2, j2))});
  for (int k = 0; k < 4; ++k) out.q[k] = q[k];
  for (int c = 0; c < 3; ++c) {
    out.point[c] = 0.5 * (j1[c] + j2[c]);
    out.normal[c] = n1[c];
  }
  if (gap_norm > 1e-6 * pt_scale || sin_angle > 1e-6) {
    out.kind = SingularityKind::kNone;
    out.certified = false;
    return PHX_MC_OK;
  }

  build_tangent_frame(n1, ea, eb);
  double dmat[3];
  if (!relative_second_form_point(j1, j2, n1, ea, eb, dmat)) return PHX_MC_UNRESOLVED;
  double evals[2], evec0[2], evec1[2];
  eigensystem_2x2_sym(dmat, evals, evec0, evec1);
  const double det = evals[0] * evals[1];
  const double curv_scale = std::max({1.0, std::fabs(evals[0]), std::fabs(evals[1])});
  const double det_tol = 1e-11 * curv_scale * curv_scale;

  int32_t pin_axis = -1;
  int32_t drop_tangent_row = -1;
  if (std::fabs(det) <= det_tol) {
    out.kind = SingularityKind::kParabolic;
    const double* null_ev = (std::fabs(evals[0]) <= std::fabs(evals[1])) ? evec0 : evec1;
    double w_null[3];
    for (int c = 0; c < 3; ++c) w_null[c] = null_ev[0] * ea[c] + null_ev[1] * eb[c];
    double uv1[2], uv2[2];
    if (map_tangent_to_uv(j1, w_null, uv1) && map_tangent_to_uv(j2, w_null, uv2)) {
      out.branch_tangents[0][0] = uv1[0];
      out.branch_tangents[0][1] = uv1[1];
      out.branch_tangents[0][2] = uv2[0];
      out.branch_tangents[0][3] = uv2[1];
      canonicalize_4d(out.branch_tangents[0]);
      double best_comp = -1.0;
      for (int k = 0; k < 4; ++k) {
        if (std::fabs(out.branch_tangents[0][k]) > best_comp) {
          best_comp = std::fabs(out.branch_tangents[0][k]);
          pin_axis = k;
        }
      }
    }
    double r5[5], jac5[20];
    eval_tangency_system_point(j1, j2, ea, eb, r5, jac5);
    const double n_row0 = jac5[12] * jac5[12] + jac5[13] * jac5[13] + jac5[14] * jac5[14] +
                          jac5[15] * jac5[15];
    const double n_row1 = jac5[16] * jac5[16] + jac5[17] * jac5[17] + jac5[18] * jac5[18] +
                          jac5[19] * jac5[19];
    drop_tangent_row = (n_row0 < n_row1) ? 0 : 1;
  } else if (det > 0.0) {
    out.kind = SingularityKind::kElliptic;
  } else {
    out.kind = SingularityKind::kHyperbolic;
    // evals[0] < 0 < evals[1]: w^T D w = evals[0] c0^2 + evals[1] c1^2 = 0.
    const double c0 = std::sqrt(evals[1]);
    const double c1 = std::sqrt(-evals[0]);
    for (int branch = 0; branch < 2; ++branch) {
      const double sgn = (branch == 0) ? 1.0 : -1.0;
      const double a_comp = c0 * evec0[0] + sgn * c1 * evec1[0];
      const double b_comp = c0 * evec0[1] + sgn * c1 * evec1[1];
      double w[3];
      for (int c = 0; c < 3; ++c) w[c] = a_comp * ea[c] + b_comp * eb[c];
      double uv1[2], uv2[2];
      if (!map_tangent_to_uv(j1, w, uv1) || !map_tangent_to_uv(j2, w, uv2)) {
        return PHX_MC_UNRESOLVED;
      }
      out.branch_tangents[branch][0] = uv1[0];
      out.branch_tangents[branch][1] = uv1[1];
      out.branch_tangents[branch][2] = uv2[0];
      out.branch_tangents[branch][3] = uv2[1];
      canonicalize_4d(out.branch_tangents[branch]);
    }
  }

  // Interval Krawczyk certification of the tangency point & second fundamental form sign.
  if (coeff_lo == nullptr || coeff_hi == nullptr) return PHX_MC_OK;
  const bool exact_coeffs =
      node_coeffs_exact(geom, s1, coeff_lo, coeff_hi, coeff_count) &&
      node_coeffs_exact(geom, s2, coeff_lo, coeff_hi, coeff_count);
  const ExactQuadricTangency qcheck = exact_quadric_tangency_check(geom, s1, s2, exact_coeffs);
  if (qcheck == ExactQuadricTangency::kDisjointRefuted) {
    out.kind = SingularityKind::kNone;
    out.certified = true;
    return PHX_MC_OK;
  }

  IntervalEvaluationWorkspace iv_ws;
  bind_interval_workspace(iv_ws, coeff_lo, coeff_hi, coeff_count);

  const IntervalVector n1_iv = {point(n1[0]), point(n1[1]), point(n1[2])};
  const IntervalVector ea_iv = {point(ea[0]), point(ea[1]), point(ea[2])};
  const IntervalVector eb_iv = {point(eb[0]), point(eb[1]), point(eb[2])};
  const auto add_vec_iv = [](const IntervalVector& u, const IntervalVector& v) -> IntervalVector {
    return {add(u[0], v[0]), add(u[1], v[1]), add(u[2], v[2])};
  };

  // Attempts to certify either an isolated (unpinned, pin_ax < 0) or pinned (pin_ax >= 0)
  // tangency root, polishing the Krawczyk box before evaluating the omitted normal gap (and,
  // when pinned, the omitted tangency row) via centered-form enclosures.
  auto try_certify = [&](int32_t use_pin_axis, int32_t use_drop_row, bool& refuted_none) -> bool {
    refuted_none = false;
    auto eval_4d = [&](const double* lo, const double* hi, bool need_jac, Interval* f_out,
                       Interval* j_out) -> bool {
      return eval_tangency_4d_interval(geom, s1, s2, ea, eb, use_pin_axis,
                                       use_pin_axis >= 0 ? q[use_pin_axis] : 0.0, use_drop_row, lo,
                                       hi, need_jac, f_out, j_out, iv_ws);
    };
    const double radii[4] = {1e-7, 1e-5, 1e-4, 1e-9};
    for (const double rad : radii) {
      double tlo[4], thi[4];
      for (int k = 0; k < 4; ++k) {
        const double span = rad * std::max(1.0, std::fabs(q[k]));
        tlo[k] = q[k] - span;
        thi[k] = q[k] + span;
      }
      KrawczykBox kbox;
      if (krawczyk_polish(4, tlo, thi, 10, eval_4d, kbox) != KrawczykStatus::kUnique ||
          !(kbox.contraction < 1.0)) {
        continue;
      }
      bool intersects_domain = true;
      for (int k = 0; k < 4; ++k) {
        if (kbox.upper[k] < box_lo[k] || kbox.lower[k] > box_hi[k]) {
          intersects_domain = false;
          break;
        }
      }
      if (!intersects_domain) continue;

      double kmid[4];
      for (int k = 0; k < 4; ++k) kmid[k] = interval_midpoint({kbox.lower[k], kbox.upper[k]});
      double lo1[18], hi1[18], lo2[18], hi2[18];
      double mlo1[18], mhi1[18], mlo2[18], mhi2[18];
      if (!eval_interval_jets_tight(geom, s1, kbox.lower, kbox.upper, 2, lo1, hi1, iv_ws) ||
          !eval_interval_jets_tight(geom, s2, kbox.lower + 2, kbox.upper + 2, 2, lo2, hi2, iv_ws) ||
          !eval_interval_jets_tight(geom, s1, kmid, kmid, 1, mlo1, mhi1, iv_ws) ||
          !eval_interval_jets_tight(geom, s2, kmid + 2, kmid + 2, 1, mlo2, mhi2, iv_ws)) {
        continue;
      }
      const IntervalVector s1u = jet_vec(lo1, hi1, 1), s1v = jet_vec(lo1, hi1, 2);
      const IntervalVector s2u = jet_vec(lo2, hi2, 1), s2v = jet_vec(lo2, hi2, 2);
      const IntervalVector m1_iv = cross(s1u, s1v), m2_iv = cross(s2u, s2v);
      const double m1_lo = remesh::norm_lower(m1_iv);
      const double m2_lo = remesh::norm_lower(m2_iv);
      const double m12_mig = remesh::mignitude(dot(m1_iv, m2_iv));
      if (!(m1_lo > 0.0) || !(m2_lo > 0.0) || !(m12_mig > 0.0)) continue;

      Interval dx[4];
      for (int k = 0; k < 4; ++k) {
        dx[k] = subtract(Interval{kbox.lower[k], kbox.upper[k]}, point(kmid[k]));
      }
      IntervalVector gap_direct, gap_mid;
      for (int c = 0; c < 3; ++c) {
        gap_direct[c] = subtract(Interval{lo1[c], hi1[c]}, Interval{lo2[c], hi2[c]});
        gap_mid[c] = subtract(Interval{mlo1[c], mhi1[c]}, Interval{mlo2[c], mhi2[c]});
      }
      const Interval ng_direct = dot(gap_direct, n1_iv);
      Interval ng_cf = dot(gap_mid, n1_iv);
      ng_cf = add(ng_cf, multiply(dot(s1u, n1_iv), dx[0]));
      ng_cf = add(ng_cf, multiply(dot(s1v, n1_iv), dx[1]));
      ng_cf = subtract(ng_cf, multiply(dot(s2u, n1_iv), dx[2]));
      ng_cf = subtract(ng_cf, multiply(dot(s2v, n1_iv), dx[3]));
      Interval normal_gap;
      if (!interval_intersect(ng_direct, ng_cf, normal_gap) ||
          !interval_contains_zero(normal_gap)) {
        out.kind = SingularityKind::kNone;
        out.certified = true;
        refuted_none = true;
        return true;
      }

      const double gap_tol = 1e-12 * pt_scale;
      if (!(interval_width_upper(normal_gap) <= gap_tol)) continue;

      if (use_pin_axis >= 0) {
        const IntervalVector& drop_e = (use_drop_row == 0) ? ea_iv : eb_iv;
        const IntervalVector m1_m = cross(jet_vec(mlo1, mhi1, 1), jet_vec(mlo1, mhi1, 2));
        const IntervalVector m2_m = cross(jet_vec(mlo2, mhi2, 1), jet_vec(mlo2, mhi2, 2));
        const Interval dt_direct = dot(cross(m1_iv, m2_iv), drop_e);
        const IntervalVector dm1u =
            add_vec_iv(cross(jet_vec(lo1, hi1, 3), s1v), cross(s1u, jet_vec(lo1, hi1, 4)));
        const IntervalVector dm1v =
            add_vec_iv(cross(jet_vec(lo1, hi1, 4), s1v), cross(s1u, jet_vec(lo1, hi1, 5)));
        const IntervalVector dm2u =
            add_vec_iv(cross(jet_vec(lo2, hi2, 3), s2v), cross(s2u, jet_vec(lo2, hi2, 4)));
        const IntervalVector dm2v =
            add_vec_iv(cross(jet_vec(lo2, hi2, 4), s2v), cross(s2u, jet_vec(lo2, hi2, 5)));
        const IntervalVector dmc[4] = {cross(dm1u, m2_iv), cross(dm1v, m2_iv), cross(m1_iv, dm2u),
                                       cross(m1_iv, dm2v)};
        Interval dt_cf = dot(cross(m1_m, m2_m), drop_e);
        for (int k = 0; k < 4; ++k) dt_cf = add(dt_cf, multiply(dot(dmc[k], drop_e), dx[k]));
        Interval dropped_tang;
        if (!interval_intersect(dt_direct, dt_cf, dropped_tang) ||
            !interval_contains_zero(dropped_tang)) {
          out.kind = SingularityKind::kNone;
          out.certified = true;
          refuted_none = true;
          return true;
        }
        const double m_scale =
            std::max(1.0, geometry::next_up(remesh::norm_upper(m1_iv) * remesh::norm_upper(m2_iv)));
        if (!(interval_width_upper(dropped_tang) <= 1e-12 * m_scale)) continue;
      }

      if (!exact_coeffs) continue;

      Interval det_iv;
      if (!relative_second_form_det_interval(lo1, hi1, lo2, hi2, n1, ea, eb, det_iv)) continue;
      if (use_pin_axis < 0) {
        if (det_iv.lower > 0.0) {
          out.kind = SingularityKind::kElliptic;
          out.certified = true;
          return true;
        }
        if (det_iv.upper < 0.0) {
          // Populate hyperbolic branch tangents if this was initially near-parabolic.
          if (out.kind != SingularityKind::kHyperbolic && evals[0] < 0.0 && evals[1] > 0.0) {
            const double c0 = std::sqrt(evals[1]);
            const double c1 = std::sqrt(-evals[0]);
            for (int branch = 0; branch < 2; ++branch) {
              const double sgn = (branch == 0) ? 1.0 : -1.0;
              const double a_comp = c0 * evec0[0] + sgn * c1 * evec1[0];
              const double b_comp = c0 * evec0[1] + sgn * c1 * evec1[1];
              double w[3];
              for (int c = 0; c < 3; ++c) w[c] = a_comp * ea[c] + b_comp * eb[c];
              double uv1[2], uv2[2];
              if (!map_tangent_to_uv(j1, w, uv1) || !map_tangent_to_uv(j2, w, uv2)) continue;
              out.branch_tangents[branch][0] = uv1[0];
              out.branch_tangents[branch][1] = uv1[1];
              out.branch_tangents[branch][2] = uv2[0];
              out.branch_tangents[branch][3] = uv2[1];
              canonicalize_4d(out.branch_tangents[branch]);
            }
          }
          out.kind = SingularityKind::kHyperbolic;
          out.certified = true;
          return true;
        }
      } else {
        // Parabolic tangency certification requires exact algebraic proof of parabolic contact
        // in addition to Krawczyk transversality of the deflated slice and 0 in det(II_1 - II_2).
        if (qcheck == ExactQuadricTangency::kParabolicProved && interval_contains_zero(det_iv)) {
          out.kind = SingularityKind::kParabolic;
          out.certified = true;
          return true;
        }
      }
    }
    return false;
  };

  bool refuted = false;
  if (std::fabs(det) > 0.0) {
    if (try_certify(-1, -1, refuted)) return PHX_MC_OK;
  }
  if (pin_axis >= 0 && std::fabs(det) <= det_tol) {
    (void)try_certify(pin_axis, drop_tangent_row, refuted);
  }
  return PHX_MC_OK;
}

}  // namespace phx::mc::cad
