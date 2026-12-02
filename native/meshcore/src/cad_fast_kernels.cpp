// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// C++20 fast-path CAD C-API kernels:
// - Batch whole-domain interval coedge gap certification
// - Batch polynomial/rational B-spline curve & surface evaluation (orders 0..2)
// - Batch B-spline curve closest-point parameter inversion with interval certification
// - Outward-rounded 2D Bernstein interval multiplication & B-spline Jacobian lower-bound certifier

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>
#include <vector>

#include "cad_bspline_eval.hpp"
#include "cad_geometry.hpp"
#include "cad_krawczyk.hpp"
#include "cad_math.hpp"
#include "cad_pcurve_recover.hpp"
#include "capi_guard.hpp"
#include "directed_interval.hpp"
#include "floating_point_mode.hpp"
#include "parallel.hpp"
#include "phx_cadcore.h"
#include "rounding.hpp"

namespace {

using phx::mc::ChunkContext;
using phx::mc::GradualNearestScope;
using phx::mc::parallel_for;
using phx::mc::ParallelRequest;
using phx::mc::cad::bspline_basis_ders;
using phx::mc::cad::CadGeometry;
using phx::mc::cad::certify_pcurve_node_whole_domain;
using phx::mc::cad::find_knot_span;
using phx::mc::cad::Interval;
using phx::mc::cad::kMaxSplineDegree;
using phx::mc::cad::WholeDomainCert;
using phx::mc::geometry::next_down;
using phx::mc::geometry::next_up;
using phx::mc::remesh::add;
using phx::mc::remesh::cross;
using phx::mc::remesh::finite;
using phx::mc::remesh::IntervalVector;
using phx::mc::remesh::magnitude;
using phx::mc::remesh::multiply;
using phx::mc::remesh::norm_lower;
using phx::mc::remesh::point;
using phx::mc::remesh::subtract;

constexpr double kZeroCoeffSentinel = 0.0;
constexpr int32_t kMaxBernsteinProductDeg = 64;

bool resolve_capi_coeffs(const phx_mc_cad_model& model, const double* req_lo, const double* req_hi,
                         int64_t req_count, const double*& out_lo, const double*& out_hi,
                         int64_t& out_count) noexcept {
  if (req_count < 0) return false;
  if ((req_lo != nullptr) != (req_hi != nullptr)) return false;
  if (req_count > 0 && (req_lo == nullptr || req_hi == nullptr)) return false;
  if (req_lo != nullptr) {
    for (int64_t i = 0; i < req_count; ++i) {
      if (!std::isfinite(req_lo[i]) || !std::isfinite(req_hi[i]) || !(req_lo[i] <= req_hi[i])) {
        return false;
      }
    }
    out_lo = req_lo;
    out_hi = req_hi;
    out_count = req_count;
    return true;
  }
  const int64_t total_reals = (model.node_count > 0 && model.node_real_offsets != nullptr)
                                  ? model.node_real_offsets[model.node_count]
                                  : 0;
  if (total_reals < 0) return false;
  out_count = total_reals;
  if (total_reals == 0) {
    out_lo = &kZeroCoeffSentinel;
    out_hi = &kZeroCoeffSentinel;
  } else {
    out_lo = model.node_reals;
    out_hi = model.node_reals;
  }
  return out_lo != nullptr && out_hi != nullptr;
}

bool validate_knots(const double* knots, int32_t degree, int64_t num_ctrl) noexcept {
  if (knots == nullptr || degree < 0 || degree > kMaxSplineDegree || num_ctrl <= degree) {
    return false;
  }
  const int64_t n_knots = num_ctrl + degree + 1;
  for (int64_t i = 0; i < n_knots; ++i) {
    if (!std::isfinite(knots[i])) return false;
    if (i > 0 && !(knots[i - 1] <= knots[i])) return false;
  }
  return knots[num_ctrl] >= knots[degree];
}

bool validate_finite_array(const double* data, int64_t count) noexcept {
  if (count < 0 || (count > 0 && data == nullptr)) return false;
  for (int64_t i = 0; i < count; ++i) {
    if (!std::isfinite(data[i])) return false;
  }
  return true;
}

bool validate_positive_weights(const double* weights, int64_t count) noexcept {
  if (weights == nullptr) return true;
  for (int64_t i = 0; i < count; ++i) {
    if (!std::isfinite(weights[i]) || !(weights[i] > 0.0)) return false;
  }
  return true;
}

bool pos_interval_div(const Interval& num, const Interval& den, Interval& out) noexcept {
  if (!(den.lower > 0.0) || !finite(den) || !finite(num)) return false;
  if (den.lower == 1.0 && den.upper == 1.0) {
    out = num;
    return true;
  }
  const Interval inv{next_down(1.0 / den.upper), next_up(1.0 / den.lower)};
  out = multiply(num, inv);
  return finite(out);
}

Interval interval_convex_blend(const Interval& x, const Interval& y, double a_lo,
                               double a_hi) noexcept {
  if (a_lo == 0.0 && a_hi == 0.0) return x;
  if (a_lo == 1.0 && a_hi == 1.0) return y;
  double lo = x.lower;
  if (x.lower != y.lower) {
    const Interval d_lo = subtract(point(y.lower), point(x.lower));
    const double v0 = add(point(x.lower), multiply(point(a_lo), d_lo)).lower;
    const double v1 = add(point(x.lower), multiply(point(a_hi), d_lo)).lower;
    lo = std::min(v0, v1);
  }
  double hi = x.upper;
  if (x.upper != y.upper) {
    const Interval d_hi = subtract(point(y.upper), point(x.upper));
    const double v0 = add(point(x.upper), multiply(point(a_lo), d_hi)).upper;
    const double v1 = add(point(x.upper), multiply(point(a_hi), d_hi)).upper;
    hi = std::max(v0, v1);
  }
  if (a_lo >= 0.0 && a_hi <= 1.0) {
    lo = std::max(lo, std::min(x.lower, y.lower));
    hi = std::min(hi, std::max(x.upper, y.upper));
  }
  return {lo, hi};
}

// -------------------------------------------------- B-Spline Evaluation Helpers

void eval_bspline_curve_single(int32_t dim, int32_t deg, int64_t num_u, const double* knots,
                               const double* ctrl, const double* weights, double t, int32_t order,
                               double* out_pos, double* out_d1, double* out_d2) noexcept {
  const double t_clamped = std::clamp(t, knots[deg], knots[num_u]);
  const int span = find_knot_span(knots, deg, static_cast<int>(num_u), t_clamped);
  double ders[3][kMaxSplineDegree + 1];
  bspline_basis_ders(knots, span, deg, t_clamped, order, ders);

  if (weights == nullptr) {
    for (int32_t d = 0; d < dim; ++d) {
      double s0 = 0.0, s1 = 0.0, s2 = 0.0;
      for (int j = 0; j <= deg; ++j) {
        const double val = ctrl[static_cast<std::size_t>(span - deg + j) * dim + d];
        s0 += ders[0][j] * val;
        if (order >= 1) s1 += ders[1][j] * val;
        if (order >= 2) s2 += ders[2][j] * val;
      }
      out_pos[d] = s0;
      if (order >= 1) out_d1[d] = s1;
      if (order >= 2) out_d2[d] = s2;
    }
    return;
  }

  double w0 = 0.0, w1 = 0.0, w2 = 0.0;
  for (int j = 0; j <= deg; ++j) {
    const double w = weights[span - deg + j];
    w0 += ders[0][j] * w;
    if (order >= 1) w1 += ders[1][j] * w;
    if (order >= 2) w2 += ders[2][j] * w;
  }
  const double inv_w = 1.0 / w0;
  for (int32_t d = 0; d < dim; ++d) {
    double a0 = 0.0, a1 = 0.0, a2 = 0.0;
    for (int j = 0; j <= deg; ++j) {
      const int idx = span - deg + j;
      const double wp = weights[idx] * ctrl[static_cast<std::size_t>(idx) * dim + d];
      a0 += ders[0][j] * wp;
      if (order >= 1) a1 += ders[1][j] * wp;
      if (order >= 2) a2 += ders[2][j] * wp;
    }
    const double c0 = a0 * inv_w;
    out_pos[d] = c0;
    if (order >= 1) {
      const double c1 = (a1 - w1 * c0) * inv_w;
      out_d1[d] = c1;
      if (order >= 2) {
        out_d2[d] = (a2 - 2.0 * w1 * c1 - w2 * c0) * inv_w;
      }
    }
  }
}

void eval_bspline_surface_single(int32_t dim, int32_t p, int32_t q, int64_t nu, int64_t nv,
                                 const double* u_knots, const double* v_knots, const double* ctrl,
                                 const double* weights, double u, double v, int32_t order,
                                 double* out_pos, double* out_du, double* out_dv, double* out_duu,
                                 double* out_duv, double* out_dvv) noexcept {
  const double uc = std::clamp(u, u_knots[p], u_knots[nu]);
  const double vc = std::clamp(v, v_knots[q], v_knots[nv]);
  const int us = find_knot_span(u_knots, p, static_cast<int>(nu), uc);
  const int vs = find_knot_span(v_knots, q, static_cast<int>(nv), vc);
  double ub[3][kMaxSplineDegree + 1];
  double vb[3][kMaxSplineDegree + 1];
  bspline_basis_ders(u_knots, us, p, uc, order, ub);
  bspline_basis_ders(v_knots, vs, q, vc, order, vb);

  if (weights == nullptr) {
    for (int32_t d = 0; d < dim; ++d) {
      double s00 = 0.0, s10 = 0.0, s01 = 0.0, s20 = 0.0, s11 = 0.0, s02 = 0.0;
      for (int i = 0; i <= p; ++i) {
        const int ci = us - p + i;
        double tv0 = 0.0, tv1 = 0.0, tv2 = 0.0;
        for (int j = 0; j <= q; ++j) {
          const int cj = vs - q + j;
          const double val = ctrl[(static_cast<std::size_t>(ci) * static_cast<std::size_t>(nv) +
                                   static_cast<std::size_t>(cj)) *
                                      static_cast<std::size_t>(dim) +
                                  static_cast<std::size_t>(d)];
          tv0 += vb[0][j] * val;
          if (order >= 1) tv1 += vb[1][j] * val;
          if (order >= 2) tv2 += vb[2][j] * val;
        }
        s00 += ub[0][i] * tv0;
        if (order >= 1) {
          s10 += ub[1][i] * tv0;
          s01 += ub[0][i] * tv1;
        }
        if (order >= 2) {
          s20 += ub[2][i] * tv0;
          s11 += ub[1][i] * tv1;
          s02 += ub[0][i] * tv2;
        }
      }
      out_pos[d] = s00;
      if (order >= 1) {
        out_du[d] = s10;
        out_dv[d] = s01;
      }
      if (order >= 2) {
        out_duu[d] = s20;
        out_duv[d] = s11;
        out_dvv[d] = s02;
      }
    }
    return;
  }

  double w00 = 0.0, w10 = 0.0, w01 = 0.0, w20 = 0.0, w11 = 0.0, w02 = 0.0;
  for (int i = 0; i <= p; ++i) {
    const int ci = us - p + i;
    double wv0 = 0.0, wv1 = 0.0, wv2 = 0.0;
    for (int j = 0; j <= q; ++j) {
      const int cj = vs - q + j;
      const double w = weights[static_cast<std::size_t>(ci) * static_cast<std::size_t>(nv) + cj];
      wv0 += vb[0][j] * w;
      if (order >= 1) wv1 += vb[1][j] * w;
      if (order >= 2) wv2 += vb[2][j] * w;
    }
    w00 += ub[0][i] * wv0;
    if (order >= 1) {
      w10 += ub[1][i] * wv0;
      w01 += ub[0][i] * wv1;
    }
    if (order >= 2) {
      w20 += ub[2][i] * wv0;
      w11 += ub[1][i] * wv1;
      w02 += ub[0][i] * wv2;
    }
  }
  const double inv_w = 1.0 / w00;

  for (int32_t d = 0; d < dim; ++d) {
    double a00 = 0.0, a10 = 0.0, a01 = 0.0, a20 = 0.0, a11 = 0.0, a02 = 0.0;
    for (int i = 0; i <= p; ++i) {
      const int ci = us - p + i;
      double tv0 = 0.0, tv1 = 0.0, tv2 = 0.0;
      for (int j = 0; j <= q; ++j) {
        const int cj = vs - q + j;
        const std::size_t idx = static_cast<std::size_t>(ci) * static_cast<std::size_t>(nv) + cj;
        const double wp = weights[idx] * ctrl[idx * static_cast<std::size_t>(dim) + d];
        tv0 += vb[0][j] * wp;
        if (order >= 1) tv1 += vb[1][j] * wp;
        if (order >= 2) tv2 += vb[2][j] * wp;
      }
      a00 += ub[0][i] * tv0;
      if (order >= 1) {
        a10 += ub[1][i] * tv0;
        a01 += ub[0][i] * tv1;
      }
      if (order >= 2) {
        a20 += ub[2][i] * tv0;
        a11 += ub[1][i] * tv1;
        a02 += ub[0][i] * tv2;
      }
    }
    const double s00 = a00 * inv_w;
    out_pos[d] = s00;
    if (order >= 1) {
      const double su = (a10 - w10 * s00) * inv_w;
      const double sv = (a01 - w01 * s00) * inv_w;
      out_du[d] = su;
      out_dv[d] = sv;
      if (order >= 2) {
        out_duu[d] = (a20 - 2.0 * w10 * su - w20 * s00) * inv_w;
        out_duv[d] = (a11 - w10 * sv - w01 * su - w11 * s00) * inv_w;
        out_dvv[d] = (a02 - 2.0 * w01 * sv - w02 * s00) * inv_w;
      }
    }
  }
}

// ---------------------------------------------- Outward-Rounded de Boor 1D Helpers

bool de_boor_eval_iv_1d(const double* knots, int span, int orig_deg, int deriv_order,
                        const Interval* ctrl, double t_lo, double t_hi, Interval& out) noexcept {
  const int deg = orig_deg - deriv_order;
  if (deg < 0) {
    out = point(0.0);
    return true;
  }
  Interval d[kMaxSplineDegree + 1];
  for (int j = 0; j <= deg; ++j)
    d[j] = ctrl[j];
  for (int r = 1; r <= deg; ++r) {
    for (int j = deg; j >= r; --j) {
      const double k_left = knots[span - orig_deg + deriv_order + j];
      const double k_right = knots[span + 1 + j - r];
      const Interval denom = subtract(point(k_right), point(k_left));
      Interval alo, ahi;
      if (!pos_interval_div(subtract(point(t_lo), point(k_left)), denom, alo) ||
          !pos_interval_div(subtract(point(t_hi), point(k_left)), denom, ahi)) {
        return false;
      }
      const double a_lo = std::clamp(alo.lower, 0.0, 1.0);
      const double a_hi = std::clamp(ahi.upper, 0.0, 1.0);
      d[j] = interval_convex_blend(d[j - 1], d[j], a_lo, a_hi);
      if (!finite(d[j])) return false;
    }
  }
  out = d[deg];
  return finite(out);
}

bool bspline_diff_local_iv(const double* knots, int span, int orig_deg, int deriv_order,
                           const Interval* in, Interval* out) noexcept {
  const int cur_deg = orig_deg - deriv_order;
  if (cur_deg <= 0) return true;
  const Interval scale = point(static_cast<double>(cur_deg));
  for (int j = 0; j < cur_deg; ++j) {
    const int i = span - orig_deg + j;
    const Interval denom =
        subtract(point(knots[i + orig_deg + 1]), point(knots[i + deriv_order + 1]));
    if (in[j + 1].lower == in[j].lower && in[j + 1].upper == in[j].upper &&
        in[j].lower == in[j].upper) {
      out[j] = point(0.0);
      continue;
    }
    if (!pos_interval_div(multiply(scale, subtract(in[j + 1], in[j])), denom, out[j])) {
      return false;
    }
  }
  return true;
}

// Evaluates outward-rounded interval jet (order 0..2) of a single-span B-spline curve
// over [t_lo, t_hi] subset [knots[span], knots[span + 1]].
bool eval_bspline_curve_iv_span(int32_t dim, int32_t deg, const double* knots, const double* ctrl,
                                const double* weights, int span, double t_lo, double t_hi,
                                int32_t order, Interval* out_c0, Interval* out_c1,
                                Interval* out_c2) noexcept {
  Interval w_loc[kMaxSplineDegree + 1];
  Interval w_d1[kMaxSplineDegree + 1];
  Interval w_d2[kMaxSplineDegree + 1];
  Interval w0 = point(1.0), w1 = point(0.0), w2 = point(0.0);

  if (weights != nullptr) {
    for (int j = 0; j <= deg; ++j)
      w_loc[j] = point(weights[span - deg + j]);
    if (!de_boor_eval_iv_1d(knots, span, deg, 0, w_loc, t_lo, t_hi, w0) || !(w0.lower > 0.0)) {
      return false;
    }
    if (order >= 1) {
      if (!bspline_diff_local_iv(knots, span, deg, 0, w_loc, w_d1) ||
          !de_boor_eval_iv_1d(knots, span, deg, 1, w_d1, t_lo, t_hi, w1)) {
        return false;
      }
    }
    if (order >= 2) {
      if (!bspline_diff_local_iv(knots, span, deg, 1, w_d1, w_d2) ||
          !de_boor_eval_iv_1d(knots, span, deg, 2, w_d2, t_lo, t_hi, w2)) {
        return false;
      }
    }
  }

  for (int32_t d = 0; d < dim; ++d) {
    Interval a_loc[kMaxSplineDegree + 1];
    Interval a_d1[kMaxSplineDegree + 1];
    Interval a_d2[kMaxSplineDegree + 1];
    for (int j = 0; j <= deg; ++j) {
      const int idx = span - deg + j;
      const double coord = ctrl[static_cast<std::size_t>(idx) * dim + d];
      a_loc[j] = (weights != nullptr) ? multiply(point(weights[idx]), point(coord)) : point(coord);
    }
    Interval a0{}, a1{}, a2{};
    if (!de_boor_eval_iv_1d(knots, span, deg, 0, a_loc, t_lo, t_hi, a0)) return false;
    Interval c0{};
    if (weights != nullptr) {
      if (!pos_interval_div(a0, w0, c0)) return false;
    } else {
      c0 = a0;
    }
    out_c0[d] = c0;
    if (order >= 1) {
      if (!bspline_diff_local_iv(knots, span, deg, 0, a_loc, a_d1) ||
          !de_boor_eval_iv_1d(knots, span, deg, 1, a_d1, t_lo, t_hi, a1)) {
        return false;
      }
      Interval c1{};
      if (weights != nullptr) {
        if (!pos_interval_div(subtract(a1, multiply(w1, c0)), w0, c1)) return false;
      } else {
        c1 = a1;
      }
      out_c1[d] = c1;
      if (order >= 2) {
        if (!bspline_diff_local_iv(knots, span, deg, 1, a_d1, a_d2) ||
            !de_boor_eval_iv_1d(knots, span, deg, 2, a_d2, t_lo, t_hi, a2)) {
          return false;
        }
        Interval c2{};
        if (weights != nullptr) {
          const Interval num =
              subtract(subtract(a2, multiply(point(2.0), multiply(w1, c1))), multiply(w2, c0));
          if (!pos_interval_div(num, w0, c2)) return false;
        } else {
          c2 = a2;
        }
        out_c2[d] = c2;
      }
    }
  }
  return true;
}

double euclidean_norm_upper_nd(const Interval* v, int32_t dim) noexcept {
  Interval sum = point(0.0);
  for (int32_t d = 0; d < dim; ++d) {
    if (!finite(v[d])) return std::numeric_limits<double>::infinity();
    const double m = magnitude(v[d]);
    sum = add(sum, Interval{0.0, next_up(m * m)});
  }
  if (!finite(sum)) return std::numeric_limits<double>::infinity();
  return sum.upper > 0.0 ? next_up(std::sqrt(sum.upper)) : 0.0;
}

// -------------------------------------------------- 2D Bernstein Interval Ops

void fill_binomial_table(int32_t max_n, std::vector<std::vector<Interval>>& table) {
  table.assign(static_cast<std::size_t>(max_n + 1), {});
  for (int32_t n = 0; n <= max_n; ++n) {
    auto& row = table[static_cast<std::size_t>(n)];
    row.assign(static_cast<std::size_t>(n + 1), point(1.0));
    for (int32_t k = 1; k < n; ++k) {
      const auto& prev = table[static_cast<std::size_t>(n - 1)];
      if (n <= 52) {
        row[static_cast<std::size_t>(k)] = point(prev[static_cast<std::size_t>(k - 1)].lower +
                                                 prev[static_cast<std::size_t>(k)].lower);
      } else {
        row[static_cast<std::size_t>(k)] =
            add(prev[static_cast<std::size_t>(k - 1)], prev[static_cast<std::size_t>(k)]);
      }
    }
  }
}

int32_t iv_bernstein_mul_2d_impl(int32_t pu1, int32_t pv1, int32_t a_ch, const double* a_lo,
                                 const double* a_hi, int32_t pu2, int32_t pv2, int32_t b_ch,
                                 const double* b_lo, const double* b_hi, double* out_lo,
                                 double* out_hi) {
  if (pu1 < 0 || pv1 < 0 || pu2 < 0 || pv2 < 0 || a_ch < 1 || b_ch < 1 ||
      pu1 + pu2 > kMaxBernsteinProductDeg || pv1 + pv2 > kMaxBernsteinProductDeg) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (a_ch != b_ch && a_ch != 1 && b_ch != 1) return PHX_MC_INVALID_ARGUMENT;
  if (a_lo == nullptr || a_hi == nullptr || b_lo == nullptr || b_hi == nullptr ||
      out_lo == nullptr || out_hi == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }

  const int32_t nu1 = pu1 + 1, nv1 = pv1 + 1;
  const int32_t nu2 = pu2 + 1, nv2 = pv2 + 1;
  const int32_t pu = pu1 + pu2, pv = pv1 + pv2;
  const int32_t nu = pu + 1, nv = pv + 1;
  const int32_t ch = std::max(a_ch, b_ch);

  const std::size_t a_total = static_cast<std::size_t>(nu1) * static_cast<std::size_t>(nv1) *
                              static_cast<std::size_t>(a_ch);
  const std::size_t b_total = static_cast<std::size_t>(nu2) * static_cast<std::size_t>(nv2) *
                              static_cast<std::size_t>(b_ch);
  for (std::size_t i = 0; i < a_total; ++i) {
    if (!finite(Interval{a_lo[i], a_hi[i]})) return PHX_MC_INVALID_ARGUMENT;
  }
  for (std::size_t i = 0; i < b_total; ++i) {
    if (!finite(Interval{b_lo[i], b_hi[i]})) return PHX_MC_INVALID_ARGUMENT;
  }

  const int32_t max_deg = std::max(pu, pv);
  std::vector<std::vector<Interval>> binom;
  fill_binomial_table(max_deg, binom);

  std::vector<Interval> a_scaled(a_total);
  for (int32_t i = 0; i < nu1; ++i) {
    for (int32_t j = 0; j < nv1; ++j) {
      const Interval sc =
          multiply(binom[static_cast<std::size_t>(pu1)][static_cast<std::size_t>(i)],
                   binom[static_cast<std::size_t>(pv1)][static_cast<std::size_t>(j)]);
      const std::size_t base = (static_cast<std::size_t>(i) * static_cast<std::size_t>(nv1) +
                                static_cast<std::size_t>(j)) *
                               static_cast<std::size_t>(a_ch);
      for (int32_t c = 0; c < a_ch; ++c) {
        a_scaled[base + static_cast<std::size_t>(c)] =
            multiply(sc, Interval{a_lo[base + c], a_hi[base + c]});
      }
    }
  }

  std::vector<Interval> b_scaled(b_total);
  for (int32_t i = 0; i < nu2; ++i) {
    for (int32_t j = 0; j < nv2; ++j) {
      const Interval sc =
          multiply(binom[static_cast<std::size_t>(pu2)][static_cast<std::size_t>(i)],
                   binom[static_cast<std::size_t>(pv2)][static_cast<std::size_t>(j)]);
      const std::size_t base = (static_cast<std::size_t>(i) * static_cast<std::size_t>(nv2) +
                                static_cast<std::size_t>(j)) *
                               static_cast<std::size_t>(b_ch);
      for (int32_t c = 0; c < b_ch; ++c) {
        b_scaled[base + static_cast<std::size_t>(c)] =
            multiply(sc, Interval{b_lo[base + c], b_hi[base + c]});
      }
    }
  }

  const std::size_t out_total =
      static_cast<std::size_t>(nu) * static_cast<std::size_t>(nv) * static_cast<std::size_t>(ch);
  std::vector<Interval> acc(out_total, point(0.0));

  for (int32_t i1 = 0; i1 < nu1; ++i1) {
    for (int32_t j1 = 0; j1 < nv1; ++j1) {
      const std::size_t a_base = (static_cast<std::size_t>(i1) * static_cast<std::size_t>(nv1) +
                                  static_cast<std::size_t>(j1)) *
                                 static_cast<std::size_t>(a_ch);
      for (int32_t i2 = 0; i2 < nu2; ++i2) {
        const int32_t ku = i1 + i2;
        for (int32_t j2 = 0; j2 < nv2; ++j2) {
          const int32_t kv = j1 + j2;
          const std::size_t b_base = (static_cast<std::size_t>(i2) * static_cast<std::size_t>(nv2) +
                                      static_cast<std::size_t>(j2)) *
                                     static_cast<std::size_t>(b_ch);
          const std::size_t o_base = (static_cast<std::size_t>(ku) * static_cast<std::size_t>(nv) +
                                      static_cast<std::size_t>(kv)) *
                                     static_cast<std::size_t>(ch);
          for (int32_t c = 0; c < ch; ++c) {
            const Interval av = a_scaled[a_base + static_cast<std::size_t>(a_ch == 1 ? 0 : c)];
            const Interval bv = b_scaled[b_base + static_cast<std::size_t>(b_ch == 1 ? 0 : c)];
            acc[o_base + static_cast<std::size_t>(c)] =
                add(acc[o_base + static_cast<std::size_t>(c)], multiply(av, bv));
          }
        }
      }
    }
  }

  for (int32_t ku = 0; ku < nu; ++ku) {
    for (int32_t kv = 0; kv < nv; ++kv) {
      const Interval denom =
          multiply(binom[static_cast<std::size_t>(pu)][static_cast<std::size_t>(ku)],
                   binom[static_cast<std::size_t>(pv)][static_cast<std::size_t>(kv)]);
      const std::size_t o_base = (static_cast<std::size_t>(ku) * static_cast<std::size_t>(nv) +
                                  static_cast<std::size_t>(kv)) *
                                 static_cast<std::size_t>(ch);
      for (int32_t c = 0; c < ch; ++c) {
        Interval q{};
        if (!pos_interval_div(acc[o_base + static_cast<std::size_t>(c)], denom, q)) {
          return PHX_MC_UNRESOLVED;
        }
        out_lo[o_base + static_cast<std::size_t>(c)] = q.lower;
        out_hi[o_base + static_cast<std::size_t>(c)] = q.upper;
      }
    }
  }
  return PHX_MC_OK;
}

// ---------------------------------------------- Bernstein Surface Jacobian LB

struct IvGrid2D {
  int32_t nu = 0;
  int32_t nv = 0;
  int32_t ch = 0;
  std::vector<double> lo;
  std::vector<double> hi;

  std::size_t idx(int32_t i, int32_t j, int32_t c) const noexcept {
    return (static_cast<std::size_t>(i) * static_cast<std::size_t>(nv) +
            static_cast<std::size_t>(j)) *
               static_cast<std::size_t>(ch) +
           static_cast<std::size_t>(c);
  }
  Interval get(int32_t i, int32_t j, int32_t c) const noexcept {
    const std::size_t k = idx(i, j, c);
    return {lo[k], hi[k]};
  }
  void set(int32_t i, int32_t j, int32_t c, const Interval& v) noexcept {
    const std::size_t k = idx(i, j, c);
    lo[k] = v.lower;
    hi[k] = v.upper;
  }
};

// Outward-rounded Boehm single-knot insertion along a 1D interval control-point array
// with `stride` channels per control point.
bool boehm_insert_1d_iv(std::vector<double>& knots, std::vector<Interval>& ctrl, int32_t deg,
                        int32_t stride, double t_bar) {
  const int32_t n = static_cast<int32_t>(knots.size()) - deg - 1;
  if (n <= deg) return false;
  int32_t k = find_knot_span(knots.data(), deg, n, t_bar);
  if (t_bar == knots[static_cast<std::size_t>(n)]) {
    k = n - 1;
    while (k > deg && knots[static_cast<std::size_t>(k)] == t_bar)
      --k;
  }
  std::vector<Interval> next_ctrl(static_cast<std::size_t>(n + 1) *
                                  static_cast<std::size_t>(stride));
  for (int32_t i = 0; i <= k - deg; ++i) {
    for (int32_t c = 0; c < stride; ++c) {
      next_ctrl[static_cast<std::size_t>(i) * stride + c] =
          ctrl[static_cast<std::size_t>(i) * stride + c];
    }
  }
  for (int32_t i = k - deg + 1; i <= k; ++i) {
    const double kl = knots[static_cast<std::size_t>(i)];
    const double kr = knots[static_cast<std::size_t>(i + deg)];
    const Interval denom = subtract(point(kr), point(kl));
    Interval alpha{};
    if (!pos_interval_div(subtract(point(t_bar), point(kl)), denom, alpha)) return false;
    const double a_lo = std::clamp(alpha.lower, 0.0, 1.0);
    const double a_hi = std::clamp(alpha.upper, 0.0, 1.0);
    for (int32_t c = 0; c < stride; ++c) {
      next_ctrl[static_cast<std::size_t>(i) * stride + c] =
          interval_convex_blend(ctrl[static_cast<std::size_t>(i - 1) * stride + c],
                                ctrl[static_cast<std::size_t>(i) * stride + c], a_lo, a_hi);
    }
  }
  for (int32_t i = k + 1; i <= n; ++i) {
    for (int32_t c = 0; c < stride; ++c) {
      next_ctrl[static_cast<std::size_t>(i) * stride + c] =
          ctrl[static_cast<std::size_t>(i - 1) * stride + c];
    }
  }
  knots.insert(knots.begin() + (k + 1), t_bar);
  ctrl.swap(next_ctrl);
  return true;
}

// Refines a 1D knot vector so every distinct knot in [dom_lo, dom_hi] (plus dom_lo, dom_hi)
// has multiplicity >= deg, returning all non-empty Bezier span intervals and their starting
// control-point index in the refined grid.
bool refine_axis_to_bezier_iv(std::vector<double>& knots, std::vector<Interval>& ctrl, int32_t deg,
                              int32_t stride, double dom_lo, double dom_hi,
                              std::vector<std::pair<double, double>>& out_spans,
                              std::vector<int32_t>& out_starts) {
  std::vector<double> targets;
  targets.push_back(dom_lo);
  targets.push_back(dom_hi);
  const int32_t n0 = static_cast<int32_t>(knots.size()) - deg - 1;
  for (int32_t i = deg; i <= n0; ++i) {
    const double kv = knots[static_cast<std::size_t>(i)];
    if (kv > dom_lo && kv < dom_hi) targets.push_back(kv);
  }
  std::sort(targets.begin(), targets.end());
  targets.erase(std::unique(targets.begin(), targets.end()), targets.end());

  for (double t : targets) {
    int32_t mult = 0;
    for (double kv : knots) {
      if (kv == t) ++mult;
    }
    const int32_t need = (t == dom_lo || t == dom_hi) ? (deg + 1 - mult) : (deg - mult);
    for (int32_t r = 0; r < need; ++r) {
      if (!boehm_insert_1d_iv(knots, ctrl, deg, stride, t)) return false;
    }
  }

  out_spans.clear();
  out_starts.clear();
  const int32_t n = static_cast<int32_t>(knots.size()) - deg - 1;
  for (int32_t i = deg; i < n; ++i) {
    const double a = knots[static_cast<std::size_t>(i)];
    const double b = knots[static_cast<std::size_t>(i + 1)];
    if (!(a < b)) continue;
    if (b <= dom_lo || a >= dom_hi) continue;
    out_spans.emplace_back(a, b);
    out_starts.push_back(i - deg);
  }
  return !out_spans.empty();
}

void split_bezier_2d_iv(const IvGrid2D& src, int axis, IvGrid2D& left, IvGrid2D& right) {
  left.nu = right.nu = src.nu;
  left.nv = right.nv = src.nv;
  left.ch = right.ch = src.ch;
  const std::size_t total = static_cast<std::size_t>(src.nu) * static_cast<std::size_t>(src.nv) *
                            static_cast<std::size_t>(src.ch);
  left.lo.resize(total);
  left.hi.resize(total);
  right.lo.resize(total);
  right.hi.resize(total);

  if (axis == 0) {
    const int32_t p = src.nu - 1;
    std::vector<Interval> work(static_cast<std::size_t>(src.nu));
    for (int32_t j = 0; j < src.nv; ++j) {
      for (int32_t c = 0; c < src.ch; ++c) {
        for (int32_t i = 0; i <= p; ++i)
          work[static_cast<std::size_t>(i)] = src.get(i, j, c);
        left.set(0, j, c, work[0]);
        right.set(p, j, c, work[static_cast<std::size_t>(p)]);
        for (int32_t r = 1; r <= p; ++r) {
          for (int32_t i = 0; i <= p - r; ++i) {
            work[static_cast<std::size_t>(i)] = multiply(
                point(0.5),
                add(work[static_cast<std::size_t>(i)], work[static_cast<std::size_t>(i + 1)]));
          }
          left.set(r, j, c, work[0]);
          right.set(p - r, j, c, work[static_cast<std::size_t>(p - r)]);
        }
      }
    }
  } else {
    const int32_t q = src.nv - 1;
    std::vector<Interval> work(static_cast<std::size_t>(src.nv));
    for (int32_t i = 0; i < src.nu; ++i) {
      for (int32_t c = 0; c < src.ch; ++c) {
        for (int32_t j = 0; j <= q; ++j)
          work[static_cast<std::size_t>(j)] = src.get(i, j, c);
        left.set(i, 0, c, work[0]);
        right.set(i, q, c, work[static_cast<std::size_t>(q)]);
        for (int32_t r = 1; r <= q; ++r) {
          for (int32_t j = 0; j <= q - r; ++j) {
            work[static_cast<std::size_t>(j)] = multiply(
                point(0.5),
                add(work[static_cast<std::size_t>(j)], work[static_cast<std::size_t>(j + 1)]));
          }
          left.set(i, r, c, work[0]);
          right.set(i, q - r, c, work[static_cast<std::size_t>(q - r)]);
        }
      }
    }
  }
}

double iv_grid_norm_lower_3(const IvGrid2D& g) noexcept {
  IntervalVector box;
  for (int32_t c = 0; c < 3; ++c) {
    double lo = std::numeric_limits<double>::infinity();
    double hi = -std::numeric_limits<double>::infinity();
    for (int32_t i = 0; i < g.nu; ++i) {
      for (int32_t j = 0; j < g.nv; ++j) {
        const Interval v = g.get(i, j, c);
        if (!finite(v)) return 0.0;
        lo = std::min(lo, v.lower);
        hi = std::max(hi, v.upper);
      }
    }
    box[static_cast<std::size_t>(c)] = {lo, hi};
  }
  const double lb = norm_lower(box);
  return std::isfinite(lb) ? std::max(0.0, lb) : 0.0;
}

double iv_grid_corner_norm_min_3(const IvGrid2D& g) noexcept {
  const int32_t ci[4] = {0, 0, g.nu - 1, g.nu - 1};
  const int32_t cj[4] = {0, g.nv - 1, 0, g.nv - 1};
  double best = std::numeric_limits<double>::infinity();
  for (int k = 0; k < 4; ++k) {
    double v[3];
    for (int c = 0; c < 3; ++c) {
      const Interval iv = g.get(ci[k], cj[k], c);
      v[c] = 0.5 * (iv.lower + iv.upper);
    }
    best = std::min(best, phx::mc::cad::norm3(v));
  }
  return best;
}

bool iv_grid_diff_u(const IvGrid2D& src, const Interval& scale, IvGrid2D& out) {
  if (src.nu < 2) return false;
  out.nu = src.nu - 1;
  out.nv = src.nv;
  out.ch = src.ch;
  const std::size_t total = static_cast<std::size_t>(out.nu) * static_cast<std::size_t>(out.nv) *
                            static_cast<std::size_t>(out.ch);
  out.lo.resize(total);
  out.hi.resize(total);
  for (int32_t i = 0; i < out.nu; ++i) {
    for (int32_t j = 0; j < out.nv; ++j) {
      for (int32_t c = 0; c < out.ch; ++c) {
        const Interval v = multiply(scale, subtract(src.get(i + 1, j, c), src.get(i, j, c)));
        if (!finite(v)) return false;
        out.set(i, j, c, v);
      }
    }
  }
  return true;
}

bool iv_grid_diff_v(const IvGrid2D& src, const Interval& scale, IvGrid2D& out) {
  if (src.nv < 2) return false;
  out.nu = src.nu;
  out.nv = src.nv - 1;
  out.ch = src.ch;
  const std::size_t total = static_cast<std::size_t>(out.nu) * static_cast<std::size_t>(out.nv) *
                            static_cast<std::size_t>(out.ch);
  out.lo.resize(total);
  out.hi.resize(total);
  for (int32_t i = 0; i < out.nu; ++i) {
    for (int32_t j = 0; j < out.nv; ++j) {
      for (int32_t c = 0; c < out.ch; ++c) {
        const Interval v = multiply(scale, subtract(src.get(i, j + 1, c), src.get(i, j, c)));
        if (!finite(v)) return false;
        out.set(i, j, c, v);
      }
    }
  }
  return true;
}

bool iv_grid_mul(const IvGrid2D& a, const IvGrid2D& b, IvGrid2D& out) {
  out.nu = a.nu + b.nu - 1;
  out.nv = a.nv + b.nv - 1;
  out.ch = std::max(a.ch, b.ch);
  const std::size_t total = static_cast<std::size_t>(out.nu) * static_cast<std::size_t>(out.nv) *
                            static_cast<std::size_t>(out.ch);
  out.lo.resize(total);
  out.hi.resize(total);
  return iv_bernstein_mul_2d_impl(a.nu - 1, a.nv - 1, a.ch, a.lo.data(), a.hi.data(), b.nu - 1,
                                  b.nv - 1, b.ch, b.lo.data(), b.hi.data(), out.lo.data(),
                                  out.hi.data()) == PHX_MC_OK;
}

bool iv_grid_cross_3(const IvGrid2D& a, const IvGrid2D& b, IvGrid2D& out) {
  out.nu = a.nu + b.nu - 1;
  out.nv = a.nv + b.nv - 1;
  out.ch = 3;
  const std::size_t total =
      static_cast<std::size_t>(out.nu) * static_cast<std::size_t>(out.nv) * 3u;
  out.lo.resize(total);
  out.hi.resize(total);

  auto extract_ch = [](const IvGrid2D& g, int32_t c) {
    IvGrid2D s;
    s.nu = g.nu;
    s.nv = g.nv;
    s.ch = 1;
    const std::size_t n = static_cast<std::size_t>(g.nu) * static_cast<std::size_t>(g.nv);
    s.lo.resize(n);
    s.hi.resize(n);
    for (int32_t i = 0; i < g.nu; ++i) {
      for (int32_t j = 0; j < g.nv; ++j) {
        const Interval v = g.get(i, j, c);
        s.set(i, j, 0, v);
      }
    }
    return s;
  };

  const int32_t c1s[3] = {1, 2, 0};
  const int32_t c2s[3] = {2, 0, 1};
  for (int32_t comp = 0; comp < 3; ++comp) {
    IvGrid2D p1, p2;
    if (!iv_grid_mul(extract_ch(a, c1s[comp]), extract_ch(b, c2s[comp]), p1) ||
        !iv_grid_mul(extract_ch(a, c2s[comp]), extract_ch(b, c1s[comp]), p2)) {
      return false;
    }
    for (int32_t i = 0; i < out.nu; ++i) {
      for (int32_t j = 0; j < out.nv; ++j) {
        const Interval diff = subtract(p1.get(i, j, 0), p2.get(i, j, 0));
        if (!finite(diff)) return false;
        out.set(i, j, comp, diff);
      }
    }
  }
  return true;
}

double iv_grid_axis_spread(const IvGrid2D& g, int axis) noexcept {
  double best = 0.0;
  if (axis == 0) {
    for (int32_t i = 0; i + 1 < g.nu; ++i) {
      for (int32_t j = 0; j < g.nv; ++j) {
        for (int32_t c = 0; c < g.ch; ++c) {
          const Interval a = g.get(i, j, c);
          const Interval b = g.get(i + 1, j, c);
          const double ma = 0.5 * (a.lower + a.upper);
          const double mb = 0.5 * (b.lower + b.upper);
          best = std::max(best, std::fabs(mb - ma));
        }
      }
    }
  } else {
    for (int32_t i = 0; i < g.nu; ++i) {
      for (int32_t j = 0; j + 1 < g.nv; ++j) {
        for (int32_t c = 0; c < g.ch; ++c) {
          const Interval a = g.get(i, j, c);
          const Interval b = g.get(i, j + 1, c);
          const double ma = 0.5 * (a.lower + a.upper);
          const double mb = 0.5 * (b.lower + b.upper);
          best = std::max(best, std::fabs(mb - ma));
        }
      }
    }
  }
  return best;
}

double rational_subpatch_corner_jacobian_min(const IvGrid2D& h, const IvGrid2D& w,
                                             const Interval& du_scale,
                                             const Interval& dv_scale) noexcept {
  const int32_t pu = h.nu - 1;
  const int32_t pv = h.nv - 1;
  const double du = 0.5 * (du_scale.lower + du_scale.upper);
  const double dv = 0.5 * (dv_scale.lower + dv_scale.upper);
  const int32_t ci[4] = {0, 0, pu, pu};
  const int32_t cj[4] = {0, pv, 0, pv};
  auto mid_h = [&](int32_t i, int32_t j, int32_t c) noexcept {
    const Interval v = h.get(i, j, c);
    return 0.5 * (v.lower + v.upper);
  };
  auto mid_w = [&](int32_t i, int32_t j) noexcept {
    const Interval v = w.get(i, j, 0);
    return 0.5 * (v.lower + v.upper);
  };
  double best = std::numeric_limits<double>::infinity();
  for (int k = 0; k < 4; ++k) {
    const int32_t i = ci[k];
    const int32_t j = cj[k];
    const double w0 = mid_w(i, j);
    if (!(w0 > 0.0) || !std::isfinite(w0)) continue;
    const double inv_w2 = 1.0 / (w0 * w0);
    const double wu = (i == 0) ? static_cast<double>(pu) * du * (mid_w(1, j) - w0)
                               : static_cast<double>(pu) * du * (w0 - mid_w(pu - 1, j));
    const double wv = (j == 0) ? static_cast<double>(pv) * dv * (mid_w(i, 1) - w0)
                               : static_cast<double>(pv) * dv * (w0 - mid_w(i, pv - 1));
    double su[3]{}, sv[3]{};
    for (int32_t c = 0; c < 3; ++c) {
      const double h0 = mid_h(i, j, c);
      const double hu = (i == 0) ? static_cast<double>(pu) * du * (mid_h(1, j, c) - h0)
                                 : static_cast<double>(pu) * du * (h0 - mid_h(pu - 1, j, c));
      const double hv = (j == 0) ? static_cast<double>(pv) * dv * (mid_h(i, 1, c) - h0)
                                 : static_cast<double>(pv) * dv * (h0 - mid_h(i, pv - 1, c));
      su[c] = (hu * w0 - h0 * wu) * inv_w2;
      sv[c] = (hv * w0 - h0 * wv) * inv_w2;
    }
    double cr[3]{};
    phx::mc::cad::cross3(su, sv, cr);
    best = std::min(best, phx::mc::cad::norm3(cr));
  }
  return best;
}

double rational_subpatch_jacobian_lb(const IvGrid2D& h, const IvGrid2D& w, const Interval& du_scale,
                                     const Interval& dv_scale, int& out_split_axis) {
  out_split_axis = 0;
  const int32_t pu = h.nu - 1;
  const int32_t pv = h.nv - 1;
  IvGrid2D hu, hv, wu, wv;
  if (!iv_grid_diff_u(h, multiply(point(static_cast<double>(pu)), du_scale), hu) ||
      !iv_grid_diff_v(h, multiply(point(static_cast<double>(pv)), dv_scale), hv) ||
      !iv_grid_diff_u(w, multiply(point(static_cast<double>(pu)), du_scale), wu) ||
      !iv_grid_diff_v(w, multiply(point(static_cast<double>(pv)), dv_scale), wv)) {
    return 0.0;
  }
  IvGrid2D nua, nub, nva, nvb, w2;
  if (!iv_grid_mul(hu, w, nua) || !iv_grid_mul(wu, h, nub) || !iv_grid_mul(hv, w, nva) ||
      !iv_grid_mul(wv, h, nvb) || !iv_grid_mul(w, w, w2)) {
    return 0.0;
  }
  double w2_min = std::numeric_limits<double>::infinity();
  double w2_max = -std::numeric_limits<double>::infinity();
  for (std::size_t k = 0; k < w2.lo.size(); ++k) {
    w2_min = std::min(w2_min, w2.lo[k]);
    w2_max = std::max(w2_max, w2.hi[k]);
  }
  if (!std::isfinite(w2_min) || !std::isfinite(w2_max) || !(w2_min > 0.0)) return 0.0;
  const Interval w2_iv{w2_min, w2_max};

  IvGrid2D nu_diff{nua.nu, nua.nv, 3, std::vector<double>(nua.lo.size()),
                   std::vector<double>(nua.hi.size())};
  IvGrid2D nv_diff{nva.nu, nva.nv, 3, std::vector<double>(nva.lo.size()),
                   std::vector<double>(nva.hi.size())};
  IntervalVector su_box, sv_box;
  for (int32_t c = 0; c < 3; ++c) {
    double ulo = std::numeric_limits<double>::infinity();
    double uhi = -std::numeric_limits<double>::infinity();
    for (int32_t i = 0; i < nua.nu; ++i) {
      for (int32_t j = 0; j < nua.nv; ++j) {
        const Interval d = subtract(nua.get(i, j, c), nub.get(i, j, c));
        if (!finite(d)) return 0.0;
        nu_diff.set(i, j, c, d);
        ulo = std::min(ulo, d.lower);
        uhi = std::max(uhi, d.upper);
      }
    }
    double vlo = std::numeric_limits<double>::infinity();
    double vhi = -std::numeric_limits<double>::infinity();
    for (int32_t i = 0; i < nva.nu; ++i) {
      for (int32_t j = 0; j < nva.nv; ++j) {
        const Interval d = subtract(nva.get(i, j, c), nvb.get(i, j, c));
        if (!finite(d)) return 0.0;
        nv_diff.set(i, j, c, d);
        vlo = std::min(vlo, d.lower);
        vhi = std::max(vhi, d.upper);
      }
    }
    if (!pos_interval_div(Interval{ulo, uhi}, w2_iv, su_box[static_cast<std::size_t>(c)]) ||
        !pos_interval_div(Interval{vlo, vhi}, w2_iv, sv_box[static_cast<std::size_t>(c)])) {
      return 0.0;
    }
  }
  const double spread_u = std::max({iv_grid_axis_spread(nu_diff, 0),
                                    iv_grid_axis_spread(nv_diff, 0), iv_grid_axis_spread(w, 0)});
  const double spread_v = std::max({iv_grid_axis_spread(nu_diff, 1),
                                    iv_grid_axis_spread(nv_diff, 1), iv_grid_axis_spread(w, 1)});
  out_split_axis = (spread_v > spread_u) ? 1 : 0;

  const IntervalVector n_box = cross(su_box, sv_box);
  const double lb = norm_lower(n_box);
  return std::isfinite(lb) ? std::max(0.0, lb) : 0.0;
}

}  // namespace

extern "C" {

int32_t phx_mc_cad_certify_coedge_gaps_batch(const phx_mc_cad_coedge_gap_batch_request* request,
                                             int32_t* status_flags, double* gap_lo,
                                             double* gap_hi) {
  return phx::mc::guarded([&]() -> int32_t {
    if (request == nullptr || request->model == nullptr || request->count < 0 ||
        request->max_depth < 0 || request->parallelism < 0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;

    CadGeometry geom;
    const int32_t bind_rc = geom.bind(*request->model);
    if (bind_rc != PHX_MC_OK) return bind_rc;

    const double* clo = nullptr;
    const double* chi = nullptr;
    int64_t ccount = 0;
    if (!resolve_capi_coeffs(*request->model, request->coeff_lo, request->coeff_hi,
                             request->coeff_count, clo, chi, ccount)) {
      return PHX_MC_INVALID_ARGUMENT;
    }

    const int64_t count = request->count;
    if (count == 0) return PHX_MC_OK;
    if (request->curve3d_nodes == nullptr || request->pcurve_nodes == nullptr ||
        request->surface_nodes == nullptr || request->t_lo == nullptr || request->t_hi == nullptr ||
        request->tolerances == nullptr || status_flags == nullptr || gap_lo == nullptr ||
        gap_hi == nullptr) {
      return PHX_MC_INVALID_ARGUMENT;
    }

    const int64_t n_nodes = request->model->node_count;
    for (int64_t i = 0; i < count; ++i) {
      const int32_t cn = request->curve3d_nodes[i];
      const int32_t pn = request->pcurve_nodes[i];
      const int32_t sn = request->surface_nodes[i];
      if (cn < 0 || cn >= n_nodes || pn < 0 || pn >= n_nodes || sn < 0 || sn >= n_nodes) {
        return PHX_MC_INVALID_ARGUMENT;
      }
      if (geom.node(cn).inputs != 1 || geom.node(cn).outputs != 3 || geom.node(pn).inputs != 1 ||
          geom.node(pn).outputs != 2 || geom.node(sn).inputs != 2 || geom.node(sn).outputs != 3) {
        return PHX_MC_INVALID_ARGUMENT;
      }
      if (!std::isfinite(request->t_lo[i]) || !std::isfinite(request->t_hi[i]) ||
          !(request->t_lo[i] <= request->t_hi[i]) || !std::isfinite(request->tolerances[i]) ||
          request->tolerances[i] < 0.0) {
        return PHX_MC_INVALID_ARGUMENT;
      }
    }

    const int32_t max_depth = (request->max_depth > 0) ? request->max_depth : 10;
    const uint32_t workers = static_cast<uint32_t>(std::max<int32_t>(1, request->parallelism));

    auto run_one = [&](int64_t i, uint32_t inner_workers) {
      const WholeDomainCert cert = certify_pcurve_node_whole_domain(
          geom, request->curve3d_nodes[i], request->pcurve_nodes[i], request->surface_nodes[i],
          request->t_lo[i], request->t_hi[i], clo, chi, ccount, request->tolerances[i], max_depth,
          inner_workers);
      if (!cert.valid || !std::isfinite(cert.max_lower) || !std::isfinite(cert.max_upper)) {
        status_flags[i] = PHX_MC_CAD_COEDGE_GAP_UNRESOLVED;
        gap_lo[i] = 0.0;
        gap_hi[i] = std::numeric_limits<double>::infinity();
        return;
      }
      gap_lo[i] = cert.max_lower;
      gap_hi[i] = cert.max_upper;
      if (cert.max_upper <= request->tolerances[i]) {
        status_flags[i] = PHX_MC_CAD_COEDGE_GAP_CERTIFIED;
      } else if (cert.max_lower > request->tolerances[i]) {
        status_flags[i] = PHX_MC_CAD_COEDGE_GAP_EXCEEDED;
      } else {
        status_flags[i] = PHX_MC_CAD_COEDGE_GAP_UNRESOLVED;
      }
    };

    if (count == 1 || workers == 1u) {
      for (int64_t i = 0; i < count; ++i) {
        run_one(i, (count == 1) ? workers : 1u);
      }
      return PHX_MC_OK;
    }

    const std::size_t chunk_size =
        std::max<std::size_t>(1, static_cast<std::size_t>(count) / (workers * 4u + 1u));
    return parallel_for(static_cast<std::size_t>(count), ParallelRequest{chunk_size, workers},
                        [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
                          const GradualNearestScope local_mode;
                          if (!local_mode.established()) return PHX_MC_INTERNAL_ERROR;
                          for (std::size_t i = begin; i < end; ++i) {
                            run_one(static_cast<int64_t>(i), 1u);
                          }
                          return PHX_MC_OK;
                        });
  });
}

int32_t phx_mc_cad_eval_bspline_batch(const phx_mc_cad_bspline_eval_request* request,
                                      double* positions, double* d1_u, double* d1_v, double* d2_uu,
                                      double* d2_uv, double* d2_vv) {
  return phx::mc::guarded([&]() -> int32_t {
    if (request == nullptr || (request->parametric_dim != 1 && request->parametric_dim != 2) ||
        request->ambient_dim < 1 || request->max_order < 0 || request->max_order > 2 ||
        request->point_count < 0 || request->parallelism < 0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (!validate_knots(request->u_knots, request->u_degree, request->num_u)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const int64_t ctrl_count =
        (request->parametric_dim == 1) ? request->num_u : (request->num_u * request->num_v);
    if (request->parametric_dim == 2) {
      if (!validate_knots(request->v_knots, request->v_degree, request->num_v)) {
        return PHX_MC_INVALID_ARGUMENT;
      }
    }
    if (!validate_finite_array(request->control_points, ctrl_count * request->ambient_dim) ||
        !validate_positive_weights(request->weights, ctrl_count)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (request->point_count == 0) return PHX_MC_OK;
    if (!validate_finite_array(request->params, request->point_count * request->parametric_dim)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (positions == nullptr) return PHX_MC_INVALID_ARGUMENT;
    if (request->max_order >= 1) {
      if (d1_u == nullptr) return PHX_MC_INVALID_ARGUMENT;
      if (request->parametric_dim == 2 && d1_v == nullptr) return PHX_MC_INVALID_ARGUMENT;
    }
    if (request->max_order >= 2) {
      if (d2_uu == nullptr) return PHX_MC_INVALID_ARGUMENT;
      if (request->parametric_dim == 2 && (d2_uv == nullptr || d2_vv == nullptr)) {
        return PHX_MC_INVALID_ARGUMENT;
      }
    }

    const int32_t dim = request->ambient_dim;
    const int32_t order = request->max_order;
    const std::size_t n_pts = static_cast<std::size_t>(request->point_count);
    const uint32_t workers = static_cast<uint32_t>(std::max<int32_t>(1, request->parallelism));

    auto eval_range = [&](std::size_t begin, std::size_t end) {
      if (request->parametric_dim == 1) {
        for (std::size_t i = begin; i < end; ++i) {
          const std::size_t off = i * static_cast<std::size_t>(dim);
          eval_bspline_curve_single(dim, request->u_degree, request->num_u, request->u_knots,
                                    request->control_points, request->weights, request->params[i],
                                    order, positions + off, order >= 1 ? d1_u + off : nullptr,
                                    order >= 2 ? d2_uu + off : nullptr);
        }
      } else {
        for (std::size_t i = begin; i < end; ++i) {
          const std::size_t off = i * static_cast<std::size_t>(dim);
          eval_bspline_surface_single(
              dim, request->u_degree, request->v_degree, request->num_u, request->num_v,
              request->u_knots, request->v_knots, request->control_points, request->weights,
              request->params[i * 2], request->params[i * 2 + 1], order, positions + off,
              order >= 1 ? d1_u + off : nullptr, order >= 1 ? d1_v + off : nullptr,
              order >= 2 ? d2_uu + off : nullptr, order >= 2 ? d2_uv + off : nullptr,
              order >= 2 ? d2_vv + off : nullptr);
        }
      }
    };

    if (workers <= 1u || n_pts < 256u) {
      eval_range(0, n_pts);
      return PHX_MC_OK;
    }
    const std::size_t chunk_size = std::max<std::size_t>(64, n_pts / (workers * 4u + 1u));
    return parallel_for(n_pts, ParallelRequest{chunk_size, workers},
                        [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
                          eval_range(begin, end);
                          return PHX_MC_OK;
                        });
  });
}

int32_t phx_mc_cad_invert_bspline_curve_batch(const phx_mc_cad_bspline_invert_request* request,
                                              double* out_params, double* out_distances,
                                              double* out_gap_upper, int32_t* out_certified) {
  return phx::mc::guarded([&]() -> int32_t {
    if (request == nullptr || request->ambient_dim < 1 || request->sample_count < 0 ||
        request->max_newton_iters < 0 || request->target_count < 0 || request->parallelism < 0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (!validate_knots(request->knots, request->degree, request->num_ctrl) ||
        !validate_finite_array(request->control_points, request->num_ctrl * request->ambient_dim) ||
        !validate_positive_weights(request->weights, request->num_ctrl)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (!std::isfinite(request->t_lo) || !std::isfinite(request->t_hi) ||
        !(request->t_lo <= request->t_hi)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const double k_lo = request->knots[request->degree];
    const double k_hi = request->knots[request->num_ctrl];
    if (request->t_lo < k_lo || request->t_hi > k_hi) return PHX_MC_INVALID_ARGUMENT;
    if (request->target_count == 0) return PHX_MC_OK;
    if (!validate_finite_array(request->targets, request->target_count * request->ambient_dim) ||
        out_params == nullptr) {
      return PHX_MC_INVALID_ARGUMENT;
    }

    const GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;

    const int32_t dim = request->ambient_dim;
    const int32_t deg = request->degree;
    const int64_t nctrl = request->num_ctrl;
    const double t_lo = request->t_lo;
    const double t_hi = request->t_hi;
    const int32_t max_iters = (request->max_newton_iters > 0) ? request->max_newton_iters : 64;
    const int32_t base_samples = (request->sample_count > 0)
                                     ? request->sample_count
                                     : std::max<int32_t>(65, static_cast<int32_t>(8 * nctrl + 1));

    // Precompute sorted unique sample parameters (uniform grid + interior knot breaks) once.
    std::vector<double> grid_t;
    grid_t.reserve(static_cast<std::size_t>(base_samples + nctrl + 2));
    if (t_lo == t_hi || base_samples <= 1) {
      grid_t.push_back(t_lo);
      if (t_hi > t_lo) grid_t.push_back(t_hi);
    } else {
      for (int32_t s = 0; s < base_samples; ++s) {
        const double alpha = static_cast<double>(s) / static_cast<double>(base_samples - 1);
        grid_t.push_back(t_lo + alpha * (t_hi - t_lo));
      }
      grid_t.front() = t_lo;
      grid_t.back() = t_hi;
    }
    for (int64_t i = deg + 1; i < nctrl; ++i) {
      const double kv = request->knots[i];
      if (kv > t_lo && kv < t_hi) grid_t.push_back(kv);
    }
    std::sort(grid_t.begin(), grid_t.end());
    grid_t.erase(std::unique(grid_t.begin(), grid_t.end()), grid_t.end());

    const std::size_t n_grid = grid_t.size();
    std::vector<double> grid_pts(n_grid * static_cast<std::size_t>(dim));
    for (std::size_t s = 0; s < n_grid; ++s) {
      eval_bspline_curve_single(
          dim, deg, nctrl, request->knots, request->control_points, request->weights, grid_t[s], 0,
          grid_pts.data() + s * static_cast<std::size_t>(dim), nullptr, nullptr);
    }

    auto invert_range = [&](std::size_t begin, std::size_t end) -> int32_t {
      const GradualNearestScope local_mode;
      if (!local_mode.established()) return PHX_MC_INTERNAL_ERROR;
      std::vector<double> c0(static_cast<std::size_t>(dim));
      std::vector<double> c1(static_cast<std::size_t>(dim));
      std::vector<double> c2(static_cast<std::size_t>(dim));
      std::vector<double> cand_pos(static_cast<std::size_t>(dim));
      std::vector<double> sample_d2(n_grid);
      std::vector<Interval> iv_c0(static_cast<std::size_t>(dim));
      std::vector<Interval> iv_c1(static_cast<std::size_t>(dim));
      std::vector<Interval> iv_c2(static_cast<std::size_t>(dim));
      std::vector<Interval> iv_res(static_cast<std::size_t>(dim));
      std::vector<Interval> iv_ep0(static_cast<std::size_t>(dim));
      std::vector<Interval> iv_ep1(static_cast<std::size_t>(dim));

      auto dist2_to = [&](const double* pt, const double* q) noexcept {
        double s = 0.0;
        for (int32_t d = 0; d < dim; ++d) {
          const double diff = pt[d] - q[d];
          s += diff * diff;
        }
        return s;
      };

      for (std::size_t qi = begin; qi < end; ++qi) {
        const double* q = request->targets + qi * static_cast<std::size_t>(dim);
        std::size_t best_idx = 0;
        double best_d2 = std::numeric_limits<double>::infinity();
        for (std::size_t s = 0; s < n_grid; ++s) {
          const double d2 = dist2_to(grid_pts.data() + s * static_cast<std::size_t>(dim), q);
          sample_d2[s] = d2;
          if (d2 < best_d2) {
            best_d2 = d2;
            best_idx = s;
          }
        }

        // Collect global best plus up to 3 distinct local grid minima for multi-start polish.
        std::array<std::size_t, 4> starts{};
        int n_starts = 0;
        starts[n_starts++] = best_idx;
        if (n_grid >= 3) {
          std::vector<std::pair<double, std::size_t>> locals;
          for (std::size_t s = 0; s < n_grid; ++s) {
            if (s == best_idx) continue;
            const bool le_left = (s == 0) || (sample_d2[s] <= sample_d2[s - 1]);
            const bool le_right = (s + 1 == n_grid) || (sample_d2[s] <= sample_d2[s + 1]);
            if (le_left && le_right) locals.emplace_back(sample_d2[s], s);
          }
          std::sort(locals.begin(), locals.end());
          for (const auto& [d2_val, idx] : locals) {
            (void)d2_val;
            if (n_starts >= 4) break;
            starts[n_starts++] = idx;
          }
        }

        double global_t = grid_t[best_idx];
        double global_d2 = best_d2;

        if (t_hi > t_lo && deg >= 1) {
          for (int si = 0; si < n_starts; ++si) {
            double param = grid_t[starts[si]];
            double cur_d2 = sample_d2[starts[si]];
            for (int iter = 0; iter < max_iters; ++iter) {
              eval_bspline_curve_single(dim, deg, nctrl, request->knots, request->control_points,
                                        request->weights, param, 2, c0.data(), c1.data(),
                                        c2.data());
              double grad = 0.0, c1_norm2 = 0.0, r_dot_c2 = 0.0;
              cur_d2 = 0.0;
              for (int32_t d = 0; d < dim; ++d) {
                const double r = c0[d] - q[d];
                cur_d2 += r * r;
                grad += r * c1[d];
                c1_norm2 += c1[d] * c1[d];
                r_dot_c2 += r * c2[d];
              }
              if (cur_d2 == 0.0 || grad == 0.0) break;
              double curv = c1_norm2 + r_dot_c2;
              if (!std::isfinite(curv) || curv <= 0.0) curv = c1_norm2;
              if (!std::isfinite(curv) || curv <= 0.0) break;
              const double raw_step = grad / curv;
              if (!std::isfinite(raw_step)) break;

              bool accepted = false;
              double alpha = 1.0;
              for (int ls = 0; ls < 5; ++ls) {
                const double cand = std::clamp(param - alpha * raw_step, t_lo, t_hi);
                if (!std::isfinite(cand) || cand == param) break;
                eval_bspline_curve_single(dim, deg, nctrl, request->knots, request->control_points,
                                          request->weights, cand, 0, cand_pos.data(), nullptr,
                                          nullptr);
                const double cand_d2 = dist2_to(cand_pos.data(), q);
                if (std::isfinite(cand_d2) && cand_d2 < cur_d2) {
                  param = cand;
                  cur_d2 = cand_d2;
                  accepted = true;
                  break;
                }
                alpha *= 0.5;
              }
              if (!accepted) break;
            }
            if (cur_d2 < global_d2 || (cur_d2 == global_d2 && param < global_t)) {
              global_d2 = cur_d2;
              global_t = param;
            }
          }
        }

        out_params[qi] = global_t;
        if (out_distances != nullptr) out_distances[qi] = std::sqrt(global_d2);

        if (out_gap_upper != nullptr || out_certified != nullptr) {
          const int span = find_knot_span(request->knots, deg, static_cast<int>(nctrl), global_t);
          double gap_ub = std::numeric_limits<double>::infinity();
          if (eval_bspline_curve_iv_span(dim, deg, request->knots, request->control_points,
                                         request->weights, span, global_t, global_t, 0,
                                         iv_c0.data(), nullptr, nullptr)) {
            for (int32_t d = 0; d < dim; ++d)
              iv_res[d] = subtract(iv_c0[d], point(q[d]));
            gap_ub = euclidean_norm_upper_nd(iv_res.data(), dim);
          }
          if (out_gap_upper != nullptr) out_gap_upper[qi] = gap_ub;

          if (out_certified != nullptr) {
            int32_t cert = 0;
            if (t_lo == t_hi || gap_ub == 0.0) {
              cert = 1;
            } else if (deg >= 1) {
              const double sp_lo = std::max(t_lo, request->knots[span]);
              const double sp_hi = std::min(t_hi, request->knots[span + 1]);
              if (sp_hi > sp_lo) {
                const double base_h = std::max(1.0, std::max(std::fabs(global_t), t_hi - t_lo));
                const double radii[2] = {1e-9 * base_h, 1e-7 * base_h};
                for (double rad : radii) {
                  const double a = std::max(sp_lo, global_t - rad);
                  const double b = std::min(sp_hi, global_t + rad);
                  if (!(a < b)) continue;
                  if (!eval_bspline_curve_iv_span(dim, deg, request->knots, request->control_points,
                                                  request->weights, span, a, b, 2, iv_c0.data(),
                                                  iv_c1.data(), iv_c2.data())) {
                    continue;
                  }
                  Interval gp_box = point(0.0);
                  Interval gpp = point(0.0);
                  for (int32_t d = 0; d < dim; ++d) {
                    const Interval r = subtract(iv_c0[d], point(q[d]));
                    gp_box = add(gp_box, multiply(r, iv_c1[d]));
                    gpp = add(gpp, add(multiply(iv_c1[d], iv_c1[d]), multiply(r, iv_c2[d])));
                  }

                  auto eval_gp = [&](double tv, Interval& out_gp) -> bool {
                    if (!eval_bspline_curve_iv_span(
                            dim, deg, request->knots, request->control_points, request->weights,
                            span, tv, tv, 1, iv_ep0.data(), iv_ep1.data(), nullptr)) {
                      return false;
                    }
                    Interval acc = point(0.0);
                    for (int32_t d = 0; d < dim; ++d) {
                      acc = add(acc, multiply(subtract(iv_ep0[d], point(q[d])), iv_ep1[d]));
                    }
                    out_gp = acc;
                    return finite(acc);
                  };

                  Interval gpa{}, gpb{};
                  if (global_t == t_lo) {
                    if ((finite(gp_box) && gp_box.lower >= 0.0) ||
                        (gpp.lower > 0.0 && eval_gp(b, gpb) && gpb.lower >= 0.0)) {
                      cert = 1;
                      break;
                    }
                  } else if (global_t == t_hi) {
                    if ((finite(gp_box) && gp_box.upper <= 0.0) ||
                        (gpp.lower > 0.0 && eval_gp(a, gpa) && gpa.upper <= 0.0)) {
                      cert = 1;
                      break;
                    }
                  } else if (a < global_t && global_t < b) {
                    if (gpp.lower > 0.0 && eval_gp(a, gpa) && eval_gp(b, gpb) && gpa.upper <= 0.0 &&
                        gpb.lower >= 0.0) {
                      cert = 1;
                      break;
                    }
                  }
                }
              }
            }
            out_certified[qi] = cert;
          }
        }
      }
      return PHX_MC_OK;
    };

    const std::size_t n_targets = static_cast<std::size_t>(request->target_count);
    const uint32_t workers = static_cast<uint32_t>(std::max<int32_t>(1, request->parallelism));
    if (workers <= 1u || n_targets < 16u) {
      return invert_range(0, n_targets);
    }
    const std::size_t chunk_size = std::max<std::size_t>(4, n_targets / (workers * 4u + 1u));
    return parallel_for(n_targets, ParallelRequest{chunk_size, workers},
                        [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
                          return invert_range(begin, end);
                        });
  });
}

int32_t phx_mc_cad_iv_bernstein_mul_2d(int32_t pu1, int32_t pv1, int32_t a_channels,
                                       const double* a_lo, const double* a_hi, int32_t pu2,
                                       int32_t pv2, int32_t b_channels, const double* b_lo,
                                       const double* b_hi, double* out_lo, double* out_hi) {
  return phx::mc::guarded([&]() -> int32_t {
    const GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    return iv_bernstein_mul_2d_impl(pu1, pv1, a_channels, a_lo, a_hi, pu2, pv2, b_channels, b_lo,
                                    b_hi, out_lo, out_hi);
  });
}

int32_t phx_mc_cad_certify_bernstein_jacobian_lb(
    const phx_mc_cad_bernstein_jacobian_request* request, double* out_jacobian_lb,
    double* out_aabb_lo, double* out_aabb_hi) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_jacobian_lb != nullptr) *out_jacobian_lb = 0.0;
    if (request == nullptr || out_jacobian_lb == nullptr || request->u_degree < 1 ||
        request->v_degree < 1 || request->max_splits_per_span < 0 || request->parallelism < 0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if ((out_aabb_lo != nullptr) != (out_aabb_hi != nullptr)) return PHX_MC_INVALID_ARGUMENT;
    if (!validate_knots(request->u_knots, request->u_degree, request->num_u) ||
        !validate_knots(request->v_knots, request->v_degree, request->num_v)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const int64_t total_ctrl = request->num_u * request->num_v;
    if (!validate_finite_array(request->control_points, total_ctrl * 3) ||
        !validate_positive_weights(request->weights, total_ctrl)) {
      return PHX_MC_INVALID_ARGUMENT;
    }

    const GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;

    const int32_t p = request->u_degree;
    const int32_t q = request->v_degree;
    const double u_min = request->u_knots[p];
    const double u_max = request->u_knots[request->num_u];
    const double v_min = request->v_knots[q];
    const double v_max = request->v_knots[request->num_v];
    double dom_u0 = u_min, dom_u1 = u_max, dom_v0 = v_min, dom_v1 = v_max;
    if (request->restrict_domain != 0) {
      if (!std::isfinite(request->u_lo) || !std::isfinite(request->u_hi) ||
          !std::isfinite(request->v_lo) || !std::isfinite(request->v_hi) ||
          !(request->u_lo < request->u_hi) || !(request->v_lo < request->v_hi)) {
        return PHX_MC_INVALID_ARGUMENT;
      }
      if (request->u_lo < u_min || request->u_hi > u_max || request->v_lo < v_min ||
          request->v_hi > v_max) {
        return PHX_MC_INVALID_ARGUMENT;
      }
      dom_u0 = request->u_lo;
      dom_u1 = request->u_hi;
      dom_v0 = request->v_lo;
      dom_v1 = request->v_hi;
    }
    if (!(dom_u0 < dom_u1) || !(dom_v0 < dom_v1)) return PHX_MC_INVALID_ARGUMENT;

    bool is_poly = (request->weights == nullptr);
    if (!is_poly) {
      is_poly = true;
      for (int64_t i = 0; i < total_ctrl; ++i) {
        if (std::fabs(request->weights[i] - 1.0) > 1e-14) {
          is_poly = false;
          break;
        }
      }
    }

    // Build homogeneous interval control grid (x*w, y*w, z*w, w) for rational or (x, y, z) for
    // poly.
    const int32_t ch = is_poly ? 3 : 4;
    const int32_t nu0 = static_cast<int32_t>(request->num_u);
    const int32_t nv0 = static_cast<int32_t>(request->num_v);
    std::vector<double> u_kn(request->u_knots, request->u_knots + nu0 + p + 1);
    std::vector<double> v_kn(request->v_knots, request->v_knots + nv0 + q + 1);

    // Step 1: Refine along u treating each u-row as a vector of size nv0 * ch.
    std::vector<Interval> ctrl_u(static_cast<std::size_t>(nu0) * static_cast<std::size_t>(nv0) *
                                 static_cast<std::size_t>(ch));
    for (int32_t i = 0; i < nu0; ++i) {
      for (int32_t j = 0; j < nv0; ++j) {
        const std::size_t flat = static_cast<std::size_t>(i) * static_cast<std::size_t>(nv0) + j;
        const std::size_t dst = flat * static_cast<std::size_t>(ch);
        if (is_poly) {
          for (int32_t c = 0; c < 3; ++c) {
            ctrl_u[dst + c] = point(request->control_points[flat * 3 + c]);
          }
        } else {
          const Interval wi = point(request->weights[flat]);
          for (int32_t c = 0; c < 3; ++c) {
            ctrl_u[dst + c] = multiply(point(request->control_points[flat * 3 + c]), wi);
          }
          ctrl_u[dst + 3] = wi;
        }
      }
    }

    std::vector<std::pair<double, double>> u_spans, v_spans;
    std::vector<int32_t> u_starts, v_starts;
    if (!refine_axis_to_bezier_iv(u_kn, ctrl_u, p, nv0 * ch, dom_u0, dom_u1, u_spans, u_starts)) {
      return PHX_MC_UNRESOLVED;
    }
    const int32_t nu_ref = static_cast<int32_t>(u_kn.size()) - p - 1;

    // Step 2: Transpose to (v, u, ch) and refine along v.
    std::vector<Interval> ctrl_v(static_cast<std::size_t>(nv0) * static_cast<std::size_t>(nu_ref) *
                                 static_cast<std::size_t>(ch));
    for (int32_t i = 0; i < nu_ref; ++i) {
      for (int32_t j = 0; j < nv0; ++j) {
        const std::size_t src = (static_cast<std::size_t>(i) * static_cast<std::size_t>(nv0) + j) *
                                static_cast<std::size_t>(ch);
        const std::size_t dst =
            (static_cast<std::size_t>(j) * static_cast<std::size_t>(nu_ref) + i) *
            static_cast<std::size_t>(ch);
        for (int32_t c = 0; c < ch; ++c)
          ctrl_v[dst + c] = ctrl_u[src + c];
      }
    }
    if (!refine_axis_to_bezier_iv(v_kn, ctrl_v, q, nu_ref * ch, dom_v0, dom_v1, v_spans,
                                  v_starts)) {
      return PHX_MC_UNRESOLVED;
    }

    struct SpanTask {
      std::size_t su;
      std::size_t sv;
    };
    std::vector<SpanTask> tasks;
    tasks.reserve(u_spans.size() * v_spans.size());
    for (std::size_t su = 0; su < u_spans.size(); ++su) {
      for (std::size_t sv = 0; sv < v_spans.size(); ++sv) {
        tasks.push_back({su, sv});
      }
    }

    const int32_t max_splits =
        (request->max_splits_per_span > 0) ? request->max_splits_per_span : 16;
    const std::size_t n_tasks = tasks.size();
    std::vector<double> span_lbs(n_tasks, 0.0);
    std::vector<std::array<double, 3>> span_lo(
        n_tasks, {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
                  std::numeric_limits<double>::infinity()});
    std::vector<std::array<double, 3>> span_hi(n_tasks, {-std::numeric_limits<double>::infinity(),
                                                         -std::numeric_limits<double>::infinity(),
                                                         -std::numeric_limits<double>::infinity()});

    auto process_span = [&](std::size_t tid) {
      const std::size_t su = tasks[tid].su;
      const std::size_t sv = tasks[tid].sv;
      const double u0 = u_spans[su].first, u1 = u_spans[su].second;
      const double v0 = v_spans[sv].first, v1 = v_spans[sv].second;
      const int32_t i0 = u_starts[su];
      const int32_t j0 = v_starts[sv];

      Interval du_inv{}, dv_inv{};
      if (!pos_interval_div(point(1.0), subtract(point(u1), point(u0)), du_inv) ||
          !pos_interval_div(point(1.0), subtract(point(v1), point(v0)), dv_inv)) {
        span_lbs[tid] = 0.0;
        return;
      }

      IvGrid2D h_grid;
      h_grid.nu = p + 1;
      h_grid.nv = q + 1;
      h_grid.ch = 3;
      h_grid.lo.resize(static_cast<std::size_t>(h_grid.nu) * static_cast<std::size_t>(h_grid.nv) *
                       3u);
      h_grid.hi.resize(h_grid.lo.size());

      IvGrid2D w_grid;
      if (!is_poly) {
        w_grid.nu = p + 1;
        w_grid.nv = q + 1;
        w_grid.ch = 1;
        w_grid.lo.resize(static_cast<std::size_t>(w_grid.nu) * static_cast<std::size_t>(w_grid.nv));
        w_grid.hi.resize(w_grid.lo.size());
      }

      for (int32_t i = 0; i <= p; ++i) {
        for (int32_t j = 0; j <= q; ++j) {
          const std::size_t src =
              (static_cast<std::size_t>(j0 + j) * static_cast<std::size_t>(nu_ref) +
               static_cast<std::size_t>(i0 + i)) *
              static_cast<std::size_t>(ch);
          for (int32_t c = 0; c < 3; ++c)
            h_grid.set(i, j, c, ctrl_v[src + c]);
          if (!is_poly) {
            const Interval wv = ctrl_v[src + 3];
            w_grid.set(i, j, 0, wv);
            if (out_aabb_lo != nullptr && wv.lower > 0.0) {
              for (int32_t c = 0; c < 3; ++c) {
                Interval pc{};
                if (pos_interval_div(ctrl_v[src + c], wv, pc)) {
                  span_lo[tid][c] = std::min(span_lo[tid][c], pc.lower);
                  span_hi[tid][c] = std::max(span_hi[tid][c], pc.upper);
                }
              }
            }
          } else if (out_aabb_lo != nullptr) {
            for (int32_t c = 0; c < 3; ++c) {
              span_lo[tid][c] = std::min(span_lo[tid][c], ctrl_v[src + c].lower);
              span_hi[tid][c] = std::max(span_hi[tid][c], ctrl_v[src + c].upper);
            }
          }
        }
      }

      if (is_poly) {
        IvGrid2D su_g, sv_g, cross_g;
        if (!iv_grid_diff_u(h_grid, multiply(point(static_cast<double>(p)), du_inv), su_g) ||
            !iv_grid_diff_v(h_grid, multiply(point(static_cast<double>(q)), dv_inv), sv_g) ||
            !iv_grid_cross_3(su_g, sv_g, cross_g)) {
          span_lbs[tid] = 0.0;
          return;
        }
        struct PolyItem {
          double lb;
          int32_t id;
          IvGrid2D grid;
          bool operator>(const PolyItem& o) const noexcept {
            if (lb != o.lb) return lb > o.lb;
            return id > o.id;
          }
        };
        std::priority_queue<PolyItem, std::vector<PolyItem>, std::greater<PolyItem>> pq;
        double lb0 = iv_grid_norm_lower_3(cross_g);
        double best_ub = iv_grid_corner_norm_min_3(cross_g);
        pq.push({lb0, 0, std::move(cross_g)});
        int32_t next_id = 1;
        for (int32_t sp = 0; sp < max_splits; ++sp) {
          const double cur_lb = pq.top().lb;
          if (best_ub > 0.0 && cur_lb >= 0.90 * best_ub) break;
          IvGrid2D cur = std::move(const_cast<PolyItem&>(pq.top()).grid);
          pq.pop();
          const double su = iv_grid_axis_spread(cur, 0);
          const double sv = iv_grid_axis_spread(cur, 1);
          const int axis = (sv > su) ? 1 : 0;
          if ((axis == 0 && cur.nu <= 1) || (axis == 1 && cur.nv <= 1)) {
            pq.push({cur_lb, next_id++, std::move(cur)});
            break;
          }
          IvGrid2D left, right;
          split_bezier_2d_iv(cur, axis, left, right);
          IvGrid2D halves[2] = {std::move(left), std::move(right)};
          for (int hi_idx = 0; hi_idx < 2; ++hi_idx) {
            const double qlb = iv_grid_norm_lower_3(halves[hi_idx]);
            const double qub = iv_grid_corner_norm_min_3(halves[hi_idx]);
            best_ub = std::min(best_ub, qub);
            pq.push({qlb, next_id++, std::move(halves[hi_idx])});
          }
        }
        span_lbs[tid] = std::max(0.0, pq.top().lb);
      } else {
        struct RatItem {
          double lb;
          int32_t id;
          int split_axis;
          IvGrid2D h;
          IvGrid2D w;
          Interval du_sc;
          Interval dv_sc;
          bool operator>(const RatItem& o) const noexcept {
            if (lb != o.lb) return lb > o.lb;
            return id > o.id;
          }
        };
        std::priority_queue<RatItem, std::vector<RatItem>, std::greater<RatItem>> pq;
        int axis0 = 0;
        const double lb0 = rational_subpatch_jacobian_lb(h_grid, w_grid, du_inv, dv_inv, axis0);
        double best_ub = rational_subpatch_corner_jacobian_min(h_grid, w_grid, du_inv, dv_inv);
        pq.push({lb0, 0, axis0, std::move(h_grid), std::move(w_grid), du_inv, dv_inv});
        int32_t next_id = 1;
        for (int32_t sp = 0; sp < max_splits; ++sp) {
          const double cur_lb = pq.top().lb;
          if (best_ub > 0.0 && cur_lb >= 0.90 * best_ub) break;
          RatItem cur = std::move(const_cast<RatItem&>(pq.top()));
          pq.pop();
          const int axis = cur.split_axis;
          IvGrid2D hl, hr, wl, wr;
          split_bezier_2d_iv(cur.h, axis, hl, hr);
          split_bezier_2d_iv(cur.w, axis, wl, wr);
          IvGrid2D h_halves[2] = {std::move(hl), std::move(hr)};
          IvGrid2D w_halves[2] = {std::move(wl), std::move(wr)};
          const Interval du_next = (axis == 0) ? multiply(point(2.0), cur.du_sc) : cur.du_sc;
          const Interval dv_next = (axis == 1) ? multiply(point(2.0), cur.dv_sc) : cur.dv_sc;
          for (int hi_idx = 0; hi_idx < 2; ++hi_idx) {
            int child_axis = 0;
            const double qlb = rational_subpatch_jacobian_lb(h_halves[hi_idx], w_halves[hi_idx],
                                                             du_next, dv_next, child_axis);
            const double qub = rational_subpatch_corner_jacobian_min(
                h_halves[hi_idx], w_halves[hi_idx], du_next, dv_next);
            best_ub = std::min(best_ub, qub);
            pq.push({qlb, next_id++, child_axis, std::move(h_halves[hi_idx]),
                     std::move(w_halves[hi_idx]), du_next, dv_next});
          }
        }
        span_lbs[tid] = std::max(0.0, pq.top().lb);
      }
    };

    const uint32_t workers = static_cast<uint32_t>(std::max<int32_t>(1, request->parallelism));
    if (workers <= 1u || n_tasks <= 1u) {
      for (std::size_t tid = 0; tid < n_tasks; ++tid)
        process_span(tid);
    } else {
      const std::size_t chunk_size = std::max<std::size_t>(1, n_tasks / (workers * 4u + 1u));
      const int32_t rc =
          parallel_for(n_tasks, ParallelRequest{chunk_size, workers},
                       [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
                         const GradualNearestScope local_mode;
                         if (!local_mode.established()) return PHX_MC_INTERNAL_ERROR;
                         for (std::size_t tid = begin; tid < end; ++tid)
                           process_span(tid);
                         return PHX_MC_OK;
                       });
      if (rc != PHX_MC_OK) return rc;
    }

    double min_lb = std::numeric_limits<double>::infinity();
    double glob_lo[3] = {std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::infinity()};
    double glob_hi[3] = {-std::numeric_limits<double>::infinity(),
                         -std::numeric_limits<double>::infinity(),
                         -std::numeric_limits<double>::infinity()};
    for (std::size_t tid = 0; tid < n_tasks; ++tid) {
      min_lb = std::min(min_lb, span_lbs[tid]);
      if (out_aabb_lo != nullptr) {
        for (int c = 0; c < 3; ++c) {
          glob_lo[c] = std::min(glob_lo[c], span_lo[tid][c]);
          glob_hi[c] = std::max(glob_hi[c], span_hi[tid][c]);
        }
      }
    }
    *out_jacobian_lb = std::isfinite(min_lb) ? std::max(0.0, min_lb) : 0.0;
    if (out_aabb_lo != nullptr) {
      for (int c = 0; c < 3; ++c) {
        out_aabb_lo[c] = glob_lo[c];
        out_aabb_hi[c] = glob_hi[c];
      }
    }
    return PHX_MC_OK;
  });
}

}  // extern "C"
