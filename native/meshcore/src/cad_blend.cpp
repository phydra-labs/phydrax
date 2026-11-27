// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#include "cad_blend.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "directed_interval.hpp"
#include "elementary.hpp"
#include "floating_point_mode.hpp"
#include "parallel.hpp"
#include "rounding.hpp"

namespace phx::mc::cad {

namespace {

using remesh::add;
using remesh::asin_upper;
using remesh::cross;
using remesh::dot;
using remesh::finite;
using remesh::IntervalVector;
using remesh::magnitude;
using remesh::multiply;
using remesh::norm_lower;
using remesh::norm_upper;
using remesh::point;
using remesh::subtract;

constexpr int kMaxSplineDegree = 31;
constexpr double kHalfPi = elementary::constants::kHalfPi.high;
constexpr double kPi = 2.0 * kHalfPi;

// ------------------------------------------------------------ vector helpers

double dot3(const double a[3], const double b[3]) noexcept {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

void cross3(const double a[3], const double b[3], double out[3]) noexcept {
  out[0] = a[1] * b[2] - a[2] * b[1];
  out[1] = a[2] * b[0] - a[0] * b[2];
  out[2] = a[0] * b[1] - a[1] * b[0];
}

double norm3(const double v[3]) noexcept { return std::sqrt(dot3(v, v)); }

bool normalize3(const double v[3], double out[3]) noexcept {
  const double len = norm3(v);
  if (!(len > 0.0) || !std::isfinite(len)) return false;
  out[0] = v[0] / len;
  out[1] = v[1] / len;
  out[2] = v[2] / len;
  return std::isfinite(out[0]) && std::isfinite(out[1]) && std::isfinite(out[2]);
}

bool solve_2x2(double a00, double a01, double a10, double a11, double b0, double b1, double& x0,
               double& x1) noexcept {
  const double det = a00 * a11 - a01 * a10;
  if (!(std::fabs(det) > 0.0) || !std::isfinite(det)) return false;
  x0 = (a11 * b0 - a01 * b1) / det;
  x1 = (a00 * b1 - a10 * b0) / det;
  return std::isfinite(x0) && std::isfinite(x1);
}

bool interval_solve_2x2(const Interval& a00, const Interval& a01, const Interval& a10,
                        const Interval& a11, const Interval& b0, const Interval& b1, Interval& x0,
                        Interval& x1) noexcept {
  const Interval det = subtract(multiply(a00, a11), multiply(a01, a10));
  if (interval_contains_zero(det) || !finite(det)) return false;
  const Interval n0 = subtract(multiply(a11, b0), multiply(a01, b1));
  const Interval n1 = subtract(multiply(a00, b1), multiply(a10, b0));
  return interval_div(n0, det, x0) && interval_div(n1, det, x1);
}

IntervalVector iv_add(const IntervalVector& a, const IntervalVector& b) noexcept {
  return {add(a[0], b[0]), add(a[1], b[1]), add(a[2], b[2])};
}

IntervalVector iv_sub(const IntervalVector& a, const IntervalVector& b) noexcept {
  return {subtract(a[0], b[0]), subtract(a[1], b[1]), subtract(a[2], b[2])};
}

IntervalVector iv_scale(const Interval& s, const IntervalVector& v) noexcept {
  return {multiply(s, v[0]), multiply(s, v[1]), multiply(s, v[2])};
}

IntervalVector jet_iv(const double* lo, const double* hi, int term) noexcept {
  return {Interval{lo[3 * term + 0], hi[3 * term + 0]},
          Interval{lo[3 * term + 1], hi[3 * term + 1]},
          Interval{lo[3 * term + 2], hi[3 * term + 2]}};
}

bool nondecreasing(const std::vector<double>& values) noexcept {
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (!std::isfinite(values[i])) return false;
    if (i > 0 && !(values[i - 1] <= values[i])) return false;
  }
  return true;
}

// -------------------------------------------------- B-spline point & interval

int find_knot_span(const double* knots, int degree, int count, double u) noexcept {
  const double* end = knots + count + degree + 1;
  const int span = static_cast<int>(std::upper_bound(knots, end, u) - knots) - 1;
  return std::clamp(span, degree, count - 1);
}

// The NURBS Book, Algorithm A2.3: basis derivatives through order (0..2).
void bspline_basis_ders(const double* knots, int span, int degree, double u, int order,
                        double ders[3][kMaxSplineDegree + 1]) noexcept {
  double ndu[kMaxSplineDegree + 1][kMaxSplineDegree + 1];
  double left[kMaxSplineDegree + 1], right[kMaxSplineDegree + 1];
  ndu[0][0] = 1.0;
  for (int j = 1; j <= degree; ++j) {
    left[j] = u - knots[span + 1 - j];
    right[j] = knots[span + j] - u;
    double saved = 0.0;
    for (int r = 0; r < j; ++r) {
      ndu[j][r] = right[r + 1] + left[j - r];
      const double temp = ndu[r][j - 1] / ndu[j][r];
      ndu[r][j] = saved + right[r + 1] * temp;
      saved = left[j - r] * temp;
    }
    ndu[j][j] = saved;
  }
  for (int j = 0; j <= degree; ++j) ders[0][j] = ndu[j][degree];
  const int top = std::min(order, degree);
  double a[2][kMaxSplineDegree + 1];
  for (int r = 0; r <= degree; ++r) {
    int s1 = 0, s2 = 1;
    a[0][0] = 1.0;
    for (int k = 1; k <= top; ++k) {
      double d = 0.0;
      const int rk = r - k;
      const int pk = degree - k;
      if (r >= k) {
        a[s2][0] = a[s1][0] / ndu[pk + 1][rk];
        d = a[s2][0] * ndu[rk][pk];
      }
      const int j1 = rk >= -1 ? 1 : -rk;
      const int j2 = r - 1 <= pk ? k - 1 : degree - r;
      for (int j = j1; j <= j2; ++j) {
        a[s2][j] = (a[s1][j] - a[s1][j - 1]) / ndu[pk + 1][rk + j];
        d += a[s2][j] * ndu[rk + j][pk];
      }
      if (r <= pk) {
        a[s2][k] = -a[s1][k - 1] / ndu[pk + 1][r];
        d += a[s2][k] * ndu[r][pk];
      }
      ders[k][r] = d;
      std::swap(s1, s2);
    }
  }
  double factor = static_cast<double>(degree);
  for (int k = 1; k <= top; ++k) {
    for (int j = 0; j <= degree; ++j) ders[k][j] *= factor;
    factor *= static_cast<double>(degree - k);
  }
  for (int k = top + 1; k <= order; ++k) {
    for (int j = 0; j <= degree; ++j) ders[k][j] = 0.0;
  }
}

bool pos_interval_div(const Interval& num, const Interval& den, Interval& out) noexcept {
  if (!(den.lower > 0.0) || !finite(den) || !finite(num)) return false;
  const Interval inv{geometry::next_down(1.0 / den.upper), geometry::next_up(1.0 / den.lower)};
  out = multiply(num, inv);
  return finite(out);
}

// Exact outward-rounded convex combination of intervals x and y over alpha in [a_lo, a_hi] c [0, 1].
Interval interval_convex_blend(const Interval& x, const Interval& y, double a_lo,
                               double a_hi) noexcept {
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
  return {lo, hi};
}

// Evaluates a 1D interval B-spline of effective degree `deg = orig_deg - deriv_order` over a single
// active span `span` with parameter interval [t_lo, t_hi] c [knots[span], knots[span + 1]], using
// exact de Boor recursion on the `deg + 1` local derivative control points `ctrl[0..deg]`.
bool de_boor_eval_interval(const double* knots, int span, int orig_deg, int deriv_order,
                           const Interval* ctrl, double t_lo, double t_hi,
                           Interval& out, bool allow_ext = false) noexcept {
  const int deg = orig_deg - deriv_order;
  if (deg < 0) {
    out = point(0.0);
    return true;
  }
  Interval d[kMaxSplineDegree + 1];
  for (int j = 0; j <= deg; ++j) d[j] = ctrl[j];
  for (int r = 1; r <= deg; ++r) {
    for (int j = deg; j >= r; --j) {
      const double k_left = knots[span - orig_deg + deriv_order + j];
      const double k_right = knots[span + 1 + j - r];
      const Interval denom = subtract(point(k_right), point(k_left));
      Interval alpha_lo_iv, alpha_hi_iv;
      if (!pos_interval_div(subtract(point(t_lo), point(k_left)), denom, alpha_lo_iv) ||
          !pos_interval_div(subtract(point(t_hi), point(k_left)), denom, alpha_hi_iv)) {
        return false;
      }
      if (allow_ext) {
        const Interval alpha{alpha_lo_iv.lower, alpha_hi_iv.upper};
        d[j] = add(d[j - 1], multiply(alpha, subtract(d[j], d[j - 1])));
      } else {
        const double a_lo = std::clamp(alpha_lo_iv.lower, 0.0, 1.0);
        const double a_hi = std::clamp(alpha_hi_iv.upper, 0.0, 1.0);
        d[j] = interval_convex_blend(d[j - 1], d[j], a_lo, a_hi);
      }
      if (!finite(d[j])) return false;
    }
  }
  out = d[deg];
  return finite(out);
}

// Computes one exact B-spline differentiation step on local active span control points `in[0..deg]`
// (producing `out[0..deg-1]`), with knot offset `deriv_order` (0 for 0->1, 1 for 1->2).
bool bspline_diff_local_interval(const double* knots, int span, int orig_deg, int deriv_order,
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
    const Interval diff = subtract(in[j + 1], in[j]);
    if (!pos_interval_div(multiply(scale, diff), denom, out[j])) return false;
  }
  return true;
}

bool eval_bspline_curve_point(const std::vector<double>& knots, int32_t degree, int32_t count,
                              int32_t dim, const std::vector<double>& ctrl, double t, int order,
                              double* out) noexcept {
  if (degree < 0 || degree > kMaxSplineDegree || count <= degree || (dim != 2 && dim != 3) ||
      order < 0 || order > 2 || out == nullptr) {
    return false;
  }
  if (knots.size() != static_cast<std::size_t>(count + degree + 1) ||
      ctrl.size() != static_cast<std::size_t>(count * dim)) {
    return false;
  }
  if (!std::isfinite(t)) return false;
  const double t_lo = knots[static_cast<std::size_t>(degree)];
  const double t_hi = knots[static_cast<std::size_t>(count)];
  if (!(t >= t_lo && t <= t_hi)) return false;
  const int span = find_knot_span(knots.data(), degree, count, t);
  double ders[3][kMaxSplineDegree + 1];
  bspline_basis_ders(knots.data(), span, degree, t, order, ders);
  for (int k = 0; k <= order; ++k) {
    for (int c = 0; c < dim; ++c) {
      double acc = 0.0;
      for (int j = 0; j <= degree; ++j) {
        const std::size_t idx = static_cast<std::size_t>((span - degree + j) * dim + c);
        acc += ders[k][j] * ctrl[idx];
      }
      out[k * dim + c] = acc;
    }
  }
  return true;
}

bool eval_bspline_curve_interval(const std::vector<double>& knots, int32_t degree, int32_t count,
                                 int32_t dim, const std::vector<double>& ctrl, double t_lo,
                                 double t_hi, int order, double* out_lo, double* out_hi) noexcept {
  if (degree < 0 || degree > kMaxSplineDegree || count <= degree || (dim != 2 && dim != 3) ||
      order < 0 || order > 2 || out_lo == nullptr || out_hi == nullptr) {
    return false;
  }
  if (knots.size() != static_cast<std::size_t>(count + degree + 1) ||
      ctrl.size() != static_cast<std::size_t>(count * dim)) {
    return false;
  }
  if (!std::isfinite(t_lo) || !std::isfinite(t_hi) || !(t_lo <= t_hi)) return false;
  const double dom_lo = knots[static_cast<std::size_t>(degree)];
  const double dom_hi = knots[static_cast<std::size_t>(count)];
  if (t_lo < dom_lo || t_hi > dom_hi) return false;

  bool found = false;
  for (int span = degree; span < count; ++span) {
    const double s_lo = knots[static_cast<std::size_t>(span)];
    const double s_hi = knots[static_cast<std::size_t>(span + 1)];
    if (!(s_lo < s_hi) || t_hi < s_lo || t_lo > s_hi) continue;
    const double sub_lo = std::max(t_lo, s_lo);
    const double sub_hi = std::min(t_hi, s_hi);
    for (int c = 0; c < dim; ++c) {
      Interval d0[kMaxSplineDegree + 1], d1[kMaxSplineDegree + 1], d2[kMaxSplineDegree + 1];
      double c_min = std::numeric_limits<double>::infinity();
      double c_max = -std::numeric_limits<double>::infinity();
      for (int j = 0; j <= degree; ++j) {
        const std::size_t idx = static_cast<std::size_t>((span - degree + j) * dim + c);
        d0[j] = point(ctrl[idx]);
        c_min = std::min(c_min, ctrl[idx]);
        c_max = std::max(c_max, ctrl[idx]);
      }
      Interval val[3] = {point(0.0), point(0.0), point(0.0)};
      if (!de_boor_eval_interval(knots.data(), span, degree, 0, d0, sub_lo, sub_hi, val[0])) {
        return false;
      }
      // Exact B-spline convex-hull property on [knots[span], knots[span+1]]:
      // sum_j N_j(t) = 1, N_j(t) >= 0 => C(t) in [min_j ctrl[j], max_j ctrl[j]].
      // Intersecting val[0] with [c_min, c_max] removes only outward-rounding ULP artifacts past
      // exact control-point bounds without shrinking any true curve excursion.
      val[0].lower = std::max(val[0].lower, c_min);
      val[0].upper = std::min(val[0].upper, c_max);
      if (val[0].lower > val[0].upper) {
        val[0].lower = c_min;
        val[0].upper = c_max;
      }
      if (order >= 1 && degree >= 1) {
        if (!bspline_diff_local_interval(knots.data(), span, degree, 0, d0, d1) ||
            !de_boor_eval_interval(knots.data(), span, degree, 1, d1, sub_lo, sub_hi, val[1])) {
          return false;
        }
      }
      if (order >= 2 && degree >= 2) {
        if (!bspline_diff_local_interval(knots.data(), span, degree, 1, d1, d2) ||
            !de_boor_eval_interval(knots.data(), span, degree, 2, d2, sub_lo, sub_hi, val[2])) {
          return false;
        }
      }
      for (int k = 0; k <= order; ++k) {
        if (!finite(val[k])) return false;
        const int slot = k * dim + c;
        if (!found) {
          out_lo[slot] = val[k].lower;
          out_hi[slot] = val[k].upper;
        } else {
          out_lo[slot] = std::min(out_lo[slot], val[k].lower);
          out_hi[slot] = std::max(out_hi[slot], val[k].upper);
        }
      }
    }
    found = true;
  }
  return found;
}

bool eval_nurbs_raw_point0(int p, int q, int nu, int nv, const double* u_knots,
                           const double* v_knots, const double* control_points,
                           const double* weights, double u, double v, double out[3]) noexcept {
  const int us = find_knot_span(u_knots, p, nu, u);
  const int vs = find_knot_span(v_knots, q, nv, v);
  double ub[3][kMaxSplineDegree + 1], vb[3][kMaxSplineDegree + 1];
  bspline_basis_ders(u_knots, us, p, u, 0, ub);
  bspline_basis_ders(v_knots, vs, q, v, 0, vb);
  double numer[3] = {0.0, 0.0, 0.0};
  double denom = 0.0;
  for (int a = 0; a <= p; ++a) {
    for (int b = 0; b <= q; ++b) {
      const std::size_t row =
          static_cast<std::size_t>(us - p + a) * static_cast<std::size_t>(nv) +
          static_cast<std::size_t>(vs - q + b);
      const double wt = ub[0][a] * vb[0][b] * weights[row];
      denom += wt;
      for (int c = 0; c < 3; ++c) numer[c] += wt * control_points[3 * row + c];
    }
  }
  if (!(denom > 0.0) || !std::isfinite(denom)) return false;
  for (int c = 0; c < 3; ++c) out[c] = numer[c] / denom;
  return std::isfinite(out[0]) && std::isfinite(out[1]) && std::isfinite(out[2]);
}

bool eval_nurbs_raw_interval(int p, int q, int nu, int nv, const double* u_knots,
                             const double* v_knots, const double* control_points,
                             const double* weights, double u_lo, double u_hi, double v_lo,
                             double v_hi, int order, double* out_lo, double* out_hi) noexcept {
  if (p < 0 || q < 0 || p > kMaxSplineDegree || q > kMaxSplineDegree || nu <= p || nv <= q ||
      order < 0 || order > 2 || u_knots == nullptr || v_knots == nullptr ||
      control_points == nullptr || weights == nullptr || out_lo == nullptr || out_hi == nullptr) {
    return false;
  }
  if (!std::isfinite(u_lo) || !std::isfinite(u_hi) || !std::isfinite(v_lo) ||
      !std::isfinite(v_hi) || !(u_lo <= u_hi) || !(v_lo <= v_hi)) {
    return false;
  }
  if (u_lo < u_knots[p] || u_hi > u_knots[nu] || v_lo < v_knots[q] || v_hi > v_knots[nv]) {
    return false;
  }

  const int terms = (order + 1) * (order + 2) / 2;
  const int du_arr[6] = {0, 1, 0, 2, 1, 0};
  const int dv_arr[6] = {0, 0, 1, 0, 1, 2};
  bool found = false;

  for (int us = p; us < nu; ++us) {
    const double uk0 = u_knots[us];
    const double uk1 = u_knots[us + 1];
    if (!(uk0 < uk1) || u_hi < uk0 || u_lo > uk1) continue;
    const double u_sub_lo = std::max(u_lo, uk0);
    const double u_sub_hi = std::min(u_hi, uk1);

    for (int vs = q; vs < nv; ++vs) {
      const double vk0 = v_knots[vs];
      const double vk1 = v_knots[vs + 1];
      if (!(vk0 < vk1) || v_hi < vk0 || v_lo > vk1) continue;
      const double v_sub_lo = std::max(v_lo, vk0);
      const double v_sub_hi = std::min(v_hi, vk1);

      // Shift control points by the exact span midpoint P_ref = R(u_mid, v_mid) before forming
      // homogeneous coordinates: preserves all derivatives identically while eliminating
      // O(W_u * ||P_world||) rational quotient-rule cancellation!
      double p_ref[3] = {0.0, 0.0, 0.0};
      const double u_mid = interval_midpoint({u_sub_lo, u_sub_hi});
      const double v_mid = interval_midpoint({v_sub_lo, v_sub_hi});
      if (!eval_nurbs_raw_point0(p, q, nu, nv, u_knots, v_knots, control_points, weights, u_mid,
                                 v_mid, p_ref)) {
        return false;
      }

      Interval h_net[4][kMaxSplineDegree + 1][kMaxSplineDegree + 1];
      double min_w = std::numeric_limits<double>::infinity();
      double max_w = 0.0;
      for (int a = 0; a <= p; ++a) {
        for (int b = 0; b <= q; ++b) {
          const std::size_t row =
              static_cast<std::size_t>(us - p + a) * static_cast<std::size_t>(nv) +
              static_cast<std::size_t>(vs - q + b);
          const double w_val = weights[row];
          if (!(w_val > 0.0) || !std::isfinite(w_val)) return false;
          min_w = std::min(min_w, w_val);
          max_w = std::max(max_w, w_val);
          h_net[3][a][b] = point(w_val);
          for (int c = 0; c < 3; ++c) {
            const Interval rel = subtract(point(control_points[3 * row + c]), point(p_ref[c]));
            h_net[c][a][b] = multiply(point(w_val), rel);
          }
        }
      }

      // Differentiate the exact point control net along u and v BEFORE any interval de Boor
      // evaluation, so cross-row and cross-column cancellations are exact (zero O(dv) amplification).
      Interval numer[6][3]{};
      Interval denom[6]{};
      for (int comp = 0; comp < 4; ++comp) {
        Interval hu[3][kMaxSplineDegree + 1][kMaxSplineDegree + 1];
        for (int a = 0; a <= p; ++a) {
          for (int b = 0; b <= q; ++b) hu[0][a][b] = h_net[comp][a][b];
        }
        if (order >= 1 && p >= 1) {
          for (int b = 0; b <= q; ++b) {
            Interval col_in[kMaxSplineDegree + 1], col_out[kMaxSplineDegree + 1];
            for (int a = 0; a <= p; ++a) col_in[a] = hu[0][a][b];
            if (!bspline_diff_local_interval(u_knots, us, p, 0, col_in, col_out)) return false;
            for (int a = 0; a < p; ++a) hu[1][a][b] = col_out[a];
          }
        }
        if (order >= 2 && p >= 2) {
          for (int b = 0; b <= q; ++b) {
            Interval col_in[kMaxSplineDegree + 1], col_out[kMaxSplineDegree + 1];
            for (int a = 0; a < p; ++a) col_in[a] = hu[1][a][b];
            if (!bspline_diff_local_interval(u_knots, us, p, 1, col_in, col_out)) return false;
            for (int a = 0; a < p - 1; ++a) hu[2][a][b] = col_out[a];
          }
        }

        for (int t = 0; t < terms; ++t) {
          const int du = du_arr[t];
          const int dv = dv_arr[t];
          Interval val = point(0.0);
          if (du <= p && dv <= q) {
            Interval col_v[kMaxSplineDegree + 1];
            for (int a = 0; a <= p - du; ++a) {
              Interval row0[kMaxSplineDegree + 1], row1[kMaxSplineDegree + 1],
                  row2[kMaxSplineDegree + 1];
              for (int b = 0; b <= q; ++b) row0[b] = hu[du][a][b];
              if (dv == 0) {
                if (!de_boor_eval_interval(v_knots, vs, q, 0, row0, v_sub_lo, v_sub_hi, col_v[a])) {
                  return false;
                }
              } else if (dv == 1) {
                if (!bspline_diff_local_interval(v_knots, vs, q, 0, row0, row1) ||
                    !de_boor_eval_interval(v_knots, vs, q, 1, row1, v_sub_lo, v_sub_hi, col_v[a])) {
                  return false;
                }
              } else {
                if (!bspline_diff_local_interval(v_knots, vs, q, 0, row0, row1) ||
                    !bspline_diff_local_interval(v_knots, vs, q, 1, row1, row2) ||
                    !de_boor_eval_interval(v_knots, vs, q, 2, row2, v_sub_lo, v_sub_hi, col_v[a])) {
                  return false;
                }
              }
            }
            if (!de_boor_eval_interval(u_knots, us, p, du, col_v, u_sub_lo, u_sub_hi, val)) {
              return false;
            }
          }
          if (comp == 3) {
            denom[t] = val;
          } else {
            numer[t][comp] = val;
          }
        }
      }

      denom[0].lower = std::max(denom[0].lower, min_w);
      denom[0].upper = std::min(denom[0].upper, max_w);
      const bool uniform = (min_w == max_w);
      Interval result[6][3]{};
      for (int c = 0; c < 3; ++c) {
        if (uniform) {
          for (int t = 0; t < terms; ++t) {
            if (!pos_interval_div(numer[t][c], point(min_w), result[t][c])) return false;
          }
          continue;
        }
        if (!pos_interval_div(numer[0][c], denom[0], result[0][c])) return false;
        for (int t = 1; t < terms; ++t) {
          Interval rhs = subtract(numer[t][c], multiply(denom[t], result[0][c]));
          if (du_arr[t] == 2) {
            rhs = subtract(rhs, multiply(point(2.0), multiply(denom[1], result[1][c])));
          }
          if (dv_arr[t] == 2) {
            rhs = subtract(rhs, multiply(point(2.0), multiply(denom[2], result[2][c])));
          }
          if (du_arr[t] == 1 && dv_arr[t] == 1) {
            rhs = subtract(rhs, multiply(denom[1], result[2][c]));
            rhs = subtract(rhs, multiply(denom[2], result[1][c]));
          }
          if (!pos_interval_div(rhs, denom[0], result[t][c])) return false;
        }
      }
      for (int c = 0; c < 3; ++c) {
        result[0][c] = add(result[0][c], point(p_ref[c]));
      }
      for (int t = 0; t < terms; ++t) {
        for (int c = 0; c < 3; ++c) {
          if (!finite(result[t][c])) return false;
          const int slot = 3 * t + c;
          if (!found) {
            out_lo[slot] = result[t][c].lower;
            out_hi[slot] = result[t][c].upper;
          } else {
            out_lo[slot] = std::min(out_lo[slot], result[t][c].lower);
            out_hi[slot] = std::max(out_hi[slot], result[t][c].upper);
          }
        }
      }
      found = true;
    }
  }
  return found;
}

bool eval_nurbs_surface_interval(const BlendSurfacePatchData& patch, double u_lo, double u_hi,
                                 double v_lo, double v_hi, int order, double* out_lo,
                                 double* out_hi) noexcept {
  const int p = patch.u_degree;
  const int q = patch.v_degree;
  const int nu = patch.num_u;
  const int nv = patch.num_v;
  if (p < 0 || q < 0 || nu <= p || nv <= q) return false;
  const std::size_t total = static_cast<std::size_t>(nu) * static_cast<std::size_t>(nv);
  if (patch.u_knots.size() != static_cast<std::size_t>(nu + p + 1) ||
      patch.v_knots.size() != static_cast<std::size_t>(nv + q + 1) ||
      patch.control_points.size() != 3 * total || patch.weights.size() != total) {
    return false;
  }
  return eval_nurbs_raw_interval(p, q, nu, nv, patch.u_knots.data(), patch.v_knots.data(),
                                 patch.control_points.data(), patch.weights.data(), u_lo, u_hi,
                                 v_lo, v_hi, order, out_lo, out_hi);
}

bool eval_surface_interval_jets_tight(const CadGeometry& geom, int32_t surf_node,
                                      const double uv_lo[2], const double uv_hi[2], int order,
                                      double* out_lo, double* out_hi,
                                      IntervalEvaluationWorkspace& iv_ws, int depth = 0) {
  if (depth > 16 || surf_node < 0 || surf_node >= geom.model().node_count) return false;
  const Node& nd = geom.node(surf_node);
  if (nd.kind == PHX_MC_CAD_NODE_AFFINE && nd.integer_count >= 2 && nd.integers[1] == 3 &&
      nd.real_count == 12 && iv_ws.coefficient_lower != nullptr &&
      iv_ws.coefficient_upper != nullptr) {
    const int64_t offset = geom.model().node_real_offsets[surf_node];
    if (offset >= 0 && offset + 12 <= iv_ws.coefficient_count) {
      double child_lo[18], child_hi[18];
      if (!eval_surface_interval_jets_tight(geom, static_cast<int32_t>(nd.integers[0]), uv_lo,
                                            uv_hi, order, child_lo, child_hi, iv_ws, depth + 1)) {
        return false;
      }
      const double* a_lo = iv_ws.coefficient_lower + offset;
      const double* a_hi = iv_ws.coefficient_upper + offset;
      const double* b_lo = a_lo + 9;
      const double* b_hi = a_hi + 9;
      const int terms = (order + 1) * (order + 2) / 2;
      for (int t = 0; t < terms; ++t) {
        for (int r = 0; r < 3; ++r) {
          Interval acc = (t == 0) ? Interval{b_lo[r], b_hi[r]} : point(0.0);
          for (int c = 0; c < 3; ++c) {
            const Interval mat{a_lo[3 * r + c], a_hi[3 * r + c]};
            const Interval val{child_lo[3 * t + c], child_hi[3 * t + c]};
            acc = add(acc, multiply(mat, val));
          }
          if (!finite(acc)) return false;
          out_lo[3 * t + r] = acc.lower;
          out_hi[3 * t + r] = acc.upper;
        }
      }
      return true;
    }
  }
  if (nd.kind == PHX_MC_CAD_NODE_BSPLINE_SURFACE && iv_ws.coefficient_lower != nullptr &&
      iv_ws.coefficient_upper != nullptr) {
    const int64_t offset = geom.model().node_real_offsets[surf_node];
    if (offset >= 0 && offset + nd.real_count <= iv_ws.coefficient_count) {
      bool exact_coeffs = (iv_ws.coefficient_lower == iv_ws.coefficient_upper);
      if (!exact_coeffs) {
        exact_coeffs = true;
        for (int64_t i = 0; i < nd.real_count; ++i) {
          if (iv_ws.coefficient_lower[offset + i] != iv_ws.coefficient_upper[offset + i]) {
            exact_coeffs = false;
            break;
          }
        }
      }
      if (exact_coeffs) {
        const int p = static_cast<int>(nd.integers[0]);
        const int q = static_cast<int>(nd.integers[1]);
        const int nu = static_cast<int>(nd.integers[2]);
        const int nv = static_cast<int>(nd.integers[3]);
        const double* uk = iv_ws.coefficient_lower + offset;
        const double* vk = uk + nu + p + 1;
        const double* pts = vk + nv + q + 1;
        const double* wts = pts + 3 * static_cast<int64_t>(nu) * nv;
        if (uv_lo[0] >= uk[p] && uv_hi[0] <= uk[nu] && uv_lo[1] >= vk[q] && uv_hi[1] <= vk[nv]) {
          if (eval_nurbs_raw_interval(p, q, nu, nv, uk, vk, pts, wts, uv_lo[0], uv_hi[0], uv_lo[1],
                                      uv_hi[1], order, out_lo, out_hi)) {
            return true;
          }
        }
      }
    }
  }
  return eval_interval_jets_tight(geom, surf_node, uv_lo, uv_hi, order, out_lo, out_hi, iv_ws);
}

// Evaluates the exact analytic rational-polynomial continuation of a B-spline boundary knot span
// when a tiny symmetric Krawczyk box straddles an end knot wall (never used for whole-domain
// certification; solely enables strict Brouwer K(X) subset int(X) proofs at boundary contacts).
bool eval_nurbs_boundary_span_ext(int p, int q, int nu, int nv, const double* u_knots,
                                  const double* v_knots, const double* ctrl_lo,
                                  const double* ctrl_hi, const double* w_lo, const double* w_hi,
                                  double u_lo, double u_hi, double v_lo, double v_hi, int order,
                                  double* out_lo, double* out_hi) noexcept {
  if (p < 0 || q < 0 || p > kMaxSplineDegree || q > kMaxSplineDegree || nu <= p || nv <= q ||
      order < 0 || order > 2) {
    return false;
  }
  if (!std::isfinite(u_lo) || !std::isfinite(u_hi) || !std::isfinite(v_lo) ||
      !std::isfinite(v_hi) || !(u_lo <= u_hi) || !(v_lo <= v_hi)) {
    return false;
  }
  const double uk_min = u_knots[p], uk_max = u_knots[nu];
  const double vk_min = v_knots[q], vk_max = v_knots[nv];
  const double u_clamp = std::clamp(interval_midpoint({u_lo, u_hi}), uk_min, uk_max);
  const double v_clamp = std::clamp(interval_midpoint({v_lo, v_hi}), vk_min, vk_max);
  const int us = (u_lo < uk_min) ? p : ((u_hi > uk_max) ? (nu - 1) : find_knot_span(u_knots, p, nu, u_clamp));
  const int vs = (v_lo < vk_min) ? q : ((v_hi > vk_max) ? (nv - 1) : find_knot_span(v_knots, q, nv, v_clamp));
  const double uk0 = u_knots[us], uk1 = u_knots[us + 1];
  const double vk0 = v_knots[vs], vk1 = v_knots[vs + 1];
  if (!(uk0 < uk1) || !(vk0 < vk1)) return false;
  const double u_margin = 1e-2 * (uk1 - uk0);
  const double v_margin = 1e-2 * (vk1 - vk0);
  // Box must stay within this single boundary polynomial span plus at most a tiny outer overhang.
  if (u_lo < uk0 - u_margin || u_hi > uk1 + u_margin || v_lo < vk0 - v_margin ||
      v_hi > vk1 + v_margin) {
    return false;
  }
  if ((u_lo < uk_min && u_hi > uk1) || (u_hi > uk_max && u_lo < uk0) ||
      (v_lo < vk_min && v_hi > vk1) || (v_hi > vk_max && v_lo < vk0)) {
    return false;
  }

  double p_ref[3] = {0.0, 0.0, 0.0};
  if (!eval_nurbs_raw_point0(p, q, nu, nv, u_knots, v_knots, ctrl_lo, w_lo, u_clamp, v_clamp,
                             p_ref)) {
    return false;
  }

  const int terms = (order + 1) * (order + 2) / 2;
  const int du_arr[6] = {0, 1, 0, 2, 1, 0};
  const int dv_arr[6] = {0, 0, 1, 0, 1, 2};
  Interval h_net[4][kMaxSplineDegree + 1][kMaxSplineDegree + 1];
  for (int a = 0; a <= p; ++a) {
    for (int b = 0; b <= q; ++b) {
      const std::size_t row =
          static_cast<std::size_t>(us - p + a) * static_cast<std::size_t>(nv) +
          static_cast<std::size_t>(vs - q + b);
      const Interval w_iv{w_lo[row], w_hi[row]};
      if (!finite(w_iv) || !(w_iv.lower > 0.0)) return false;
      h_net[3][a][b] = w_iv;
      for (int c = 0; c < 3; ++c) {
        const Interval p_iv{ctrl_lo[3 * row + c], ctrl_hi[3 * row + c]};
        if (!finite(p_iv)) return false;
        h_net[c][a][b] = multiply(w_iv, subtract(p_iv, point(p_ref[c])));
      }
    }
  }

  Interval numer[6][3]{};
  Interval denom[6]{};
  for (int comp = 0; comp < 4; ++comp) {
    Interval hu[3][kMaxSplineDegree + 1][kMaxSplineDegree + 1];
    for (int a = 0; a <= p; ++a) {
      for (int b = 0; b <= q; ++b) hu[0][a][b] = h_net[comp][a][b];
    }
    if (order >= 1 && p >= 1) {
      for (int b = 0; b <= q; ++b) {
        Interval col_in[kMaxSplineDegree + 1], col_out[kMaxSplineDegree + 1];
        for (int a = 0; a <= p; ++a) col_in[a] = hu[0][a][b];
        if (!bspline_diff_local_interval(u_knots, us, p, 0, col_in, col_out)) return false;
        for (int a = 0; a < p; ++a) hu[1][a][b] = col_out[a];
      }
    }
    if (order >= 2 && p >= 2) {
      for (int b = 0; b <= q; ++b) {
        Interval col_in[kMaxSplineDegree + 1], col_out[kMaxSplineDegree + 1];
        for (int a = 0; a < p; ++a) col_in[a] = hu[1][a][b];
        if (!bspline_diff_local_interval(u_knots, us, p, 1, col_in, col_out)) return false;
        for (int a = 0; a < p - 1; ++a) hu[2][a][b] = col_out[a];
      }
    }
    for (int t = 0; t < terms; ++t) {
      const int du = du_arr[t];
      const int dv = dv_arr[t];
      Interval val = point(0.0);
      if (du <= p && dv <= q) {
        Interval col_v[kMaxSplineDegree + 1];
        for (int a = 0; a <= p - du; ++a) {
          Interval row0[kMaxSplineDegree + 1], row1[kMaxSplineDegree + 1],
              row2[kMaxSplineDegree + 1];
          for (int b = 0; b <= q; ++b) row0[b] = hu[du][a][b];
          if (dv == 0) {
            if (!de_boor_eval_interval(v_knots, vs, q, 0, row0, v_lo, v_hi, col_v[a], true)) {
              return false;
            }
          } else if (dv == 1) {
            if (!bspline_diff_local_interval(v_knots, vs, q, 0, row0, row1) ||
                !de_boor_eval_interval(v_knots, vs, q, 1, row1, v_lo, v_hi, col_v[a], true)) {
              return false;
            }
          } else {
            if (!bspline_diff_local_interval(v_knots, vs, q, 0, row0, row1) ||
                !bspline_diff_local_interval(v_knots, vs, q, 1, row1, row2) ||
                !de_boor_eval_interval(v_knots, vs, q, 2, row2, v_lo, v_hi, col_v[a], true)) {
              return false;
            }
          }
        }
        if (!de_boor_eval_interval(u_knots, us, p, du, col_v, u_lo, u_hi, val, true)) {
          return false;
        }
      }
      if (comp == 3) {
        denom[t] = val;
      } else {
        numer[t][comp] = val;
      }
    }
  }
  if (!finite(denom[0]) || !(denom[0].lower > 0.0)) return false;

  Interval result[6][3]{};
  for (int c = 0; c < 3; ++c) {
    if (!pos_interval_div(numer[0][c], denom[0], result[0][c])) return false;
    for (int t = 1; t < terms; ++t) {
      Interval rhs = subtract(numer[t][c], multiply(denom[t], result[0][c]));
      if (du_arr[t] == 2) {
        rhs = subtract(rhs, multiply(point(2.0), multiply(denom[1], result[1][c])));
      }
      if (dv_arr[t] == 2) {
        rhs = subtract(rhs, multiply(point(2.0), multiply(denom[2], result[2][c])));
      }
      if (du_arr[t] == 1 && dv_arr[t] == 1) {
        rhs = subtract(rhs, multiply(denom[1], result[2][c]));
        rhs = subtract(rhs, multiply(denom[2], result[1][c]));
      }
      if (!pos_interval_div(rhs, denom[0], result[t][c])) return false;
    }
  }
  for (int c = 0; c < 3; ++c) result[0][c] = add(result[0][c], point(p_ref[c]));
  for (int t = 0; t < terms; ++t) {
    for (int c = 0; c < 3; ++c) {
      if (!finite(result[t][c])) return false;
      const int slot = 3 * t + c;
      out_lo[slot] = result[t][c].lower;
      out_hi[slot] = result[t][c].upper;
    }
  }
  return true;
}

bool eval_surface_interval_jets_krawczyk_ext(const CadGeometry& geom, int32_t surf_node,
                                             const double uv_lo[2], const double uv_hi[2],
                                             int order, double* out_lo, double* out_hi,
                                             IntervalEvaluationWorkspace& iv_ws, int depth = 0) {
  if (depth > 16 || surf_node < 0 || surf_node >= geom.model().node_count) return false;
  const Node& nd = geom.node(surf_node);
  if (nd.kind == PHX_MC_CAD_NODE_AFFINE && nd.integer_count >= 2 && nd.integers[1] == 3 &&
      nd.real_count == 12 && iv_ws.coefficient_lower != nullptr &&
      iv_ws.coefficient_upper != nullptr) {
    const int64_t offset = geom.model().node_real_offsets[surf_node];
    if (offset >= 0 && offset + 12 <= iv_ws.coefficient_count) {
      double child_lo[18], child_hi[18];
      if (!eval_surface_interval_jets_krawczyk_ext(geom, static_cast<int32_t>(nd.integers[0]),
                                                   uv_lo, uv_hi, order, child_lo, child_hi, iv_ws,
                                                   depth + 1)) {
        return false;
      }
      const double* a_lo = iv_ws.coefficient_lower + offset;
      const double* a_hi = iv_ws.coefficient_upper + offset;
      const double* b_lo = a_lo + 9;
      const double* b_hi = a_hi + 9;
      const int terms = (order + 1) * (order + 2) / 2;
      for (int t = 0; t < terms; ++t) {
        for (int r = 0; r < 3; ++r) {
          Interval acc = (t == 0) ? Interval{b_lo[r], b_hi[r]} : point(0.0);
          for (int c = 0; c < 3; ++c) {
            const Interval mat{a_lo[3 * r + c], a_hi[3 * r + c]};
            const Interval val{child_lo[3 * t + c], child_hi[3 * t + c]};
            acc = add(acc, multiply(mat, val));
          }
          if (!finite(acc)) return false;
          out_lo[3 * t + r] = acc.lower;
          out_hi[3 * t + r] = acc.upper;
        }
      }
      return true;
    }
  }
  if (nd.kind == PHX_MC_CAD_NODE_BSPLINE_SURFACE && iv_ws.coefficient_lower != nullptr &&
      iv_ws.coefficient_upper != nullptr && nd.integer_count >= 4) {
    const int64_t offset = geom.model().node_real_offsets[surf_node];
    if (offset >= 0 && offset + nd.real_count <= iv_ws.coefficient_count) {
      const int p = static_cast<int>(nd.integers[0]);
      const int q = static_cast<int>(nd.integers[1]);
      const int nu = static_cast<int>(nd.integers[2]);
      const int nv = static_cast<int>(nd.integers[3]);
      const int64_t nu_k = static_cast<int64_t>(nu) + p + 1;
      const int64_t nv_k = static_cast<int64_t>(nv) + q + 1;
      const double* uk_lo = iv_ws.coefficient_lower + offset;
      const double* uk_hi = iv_ws.coefficient_upper + offset;
      const double* vk_lo = uk_lo + nu_k;
      const double* vk_hi = uk_hi + nu_k;
      bool knots_exact = true;
      for (int64_t i = 0; i < nu_k + nv_k; ++i) {
        if (uk_lo[i] != uk_hi[i]) {
          knots_exact = false;
          break;
        }
      }
      if (knots_exact) {
        const bool outside_wall =
            (uv_lo[0] < uk_lo[p] || uv_hi[0] > uk_lo[nu] || uv_lo[1] < vk_lo[q] ||
             uv_hi[1] > vk_lo[nv]);
        if (outside_wall) {
          const double* pts_lo = vk_lo + nv_k;
          const double* pts_hi = vk_hi + nv_k;
          const double* wts_lo = pts_lo + 3 * static_cast<int64_t>(nu) * nv;
          const double* wts_hi = pts_hi + 3 * static_cast<int64_t>(nu) * nv;
          return eval_nurbs_boundary_span_ext(p, q, nu, nv, uk_lo, vk_lo, pts_lo, pts_hi, wts_lo,
                                              wts_hi, uv_lo[0], uv_hi[0], uv_lo[1], uv_hi[1], order,
                                              out_lo, out_hi);
        }
      }
    }
  }
  return eval_surface_interval_jets_tight(geom, surf_node, uv_lo, uv_hi, order, out_lo, out_hi,
                                          iv_ws);
}

// -------------------------------------------------- RadiusLaw interval eval

bool eval_radius_law_interval(const RadiusLaw& law, double s_lo, double s_hi, Interval& r,
                              Interval& dr, Interval& d2r) noexcept {
  if (!std::isfinite(s_lo) || !std::isfinite(s_hi) || !(s_lo <= s_hi)) return false;
  const Interval s_iv{s_lo, s_hi};
  switch (law.kind) {
    case RadiusLawKind::kConstant: {
      if (!std::isfinite(law.r0)) return false;
      r = point(law.r0);
      dr = point(0.0);
      d2r = point(0.0);
      return true;
    }
    case RadiusLawKind::kLinear: {
      if (!std::isfinite(law.r0) || !std::isfinite(law.r1)) return false;
      const Interval slope = subtract(point(law.r1), point(law.r0));
      r = add(point(law.r0), multiply(slope, s_iv));
      dr = slope;
      d2r = point(0.0);
      return finite(r) && finite(dr);
    }
    case RadiusLawKind::kCubicHermite: {
      if (!std::isfinite(law.r0) || !std::isfinite(law.r1) || !std::isfinite(law.dr0) ||
          !std::isfinite(law.dr1)) {
        return false;
      }
      const Interval p0 = point(law.r0);
      const Interval p1 = point(law.r1);
      const Interval m0 = point(law.dr0);
      const Interval m1 = point(law.dr1);
      const Interval a0 = p0;
      const Interval a1 = m0;
      const Interval a2 = subtract(subtract(multiply(point(3.0), subtract(p1, p0)),
                                            multiply(point(2.0), m0)),
                                   m1);
      const Interval a3 = add(multiply(point(2.0), subtract(p0, p1)), add(m0, m1));
      const Interval r_horner = add(a0, multiply(s_iv, add(a1, multiply(s_iv, add(a2, multiply(s_iv, a3))))));
      dr = add(a1, multiply(s_iv, add(multiply(point(2.0), a2), multiply(point(3.0), multiply(a3, s_iv)))));
      d2r = add(multiply(point(2.0), a2), multiply(point(6.0), multiply(a3, s_iv)));
      // Tighten r via centered form around midpoint.
      const double mid = interval_midpoint(s_iv);
      const Interval m_iv = point(mid);
      const Interval rm = add(a0, multiply(m_iv, add(a1, multiply(m_iv, add(a2, multiply(m_iv, a3))))));
      const Interval delta = subtract(s_iv, m_iv);
      const Interval r_centered = add(rm, multiply(dr, delta));
      if (!interval_intersect(r_horner, r_centered, r)) r = r_horner;
      return finite(r) && finite(dr) && finite(d2r);
    }
    case RadiusLawKind::kBSpline: {
      const int p = law.degree;
      const int n = static_cast<int>(law.control_values.size());
      if (p < 0 || p > kMaxSplineDegree || n <= p ||
          law.knots.size() != static_cast<std::size_t>(n + p + 1) || !nondecreasing(law.knots)) {
        return false;
      }
      for (double v : law.control_values) {
        if (!std::isfinite(v)) return false;
      }
      const double k_lo = law.knots[static_cast<std::size_t>(p)];
      const double k_hi = law.knots[static_cast<std::size_t>(n)];
      if (!(k_hi > k_lo) || s_lo < 0.0 || s_hi > 1.0) return false;
      const Interval scale = subtract(point(k_hi), point(k_lo));
      const Interval t_iv = add(point(k_lo), multiply(scale, s_iv));
      const double t_lo = std::clamp(t_iv.lower, k_lo, k_hi);
      const double t_hi = std::clamp(t_iv.upper, k_lo, k_hi);
      bool found = false;
      Interval r_acc{}, dr_acc{}, d2r_acc{};
      for (int span = p; span < n; ++span) {
        const double sk0 = law.knots[static_cast<std::size_t>(span)];
        const double sk1 = law.knots[static_cast<std::size_t>(span + 1)];
        if (!(sk0 < sk1) || t_hi < sk0 || t_lo > sk1) continue;
        const double sub_lo = std::max(t_lo, sk0);
        const double sub_hi = std::min(t_hi, sk1);
        Interval d0[kMaxSplineDegree + 1], d1[kMaxSplineDegree + 1], d2[kMaxSplineDegree + 1];
        for (int j = 0; j <= p; ++j) {
          d0[j] = point(law.control_values[static_cast<std::size_t>(span - p + j)]);
        }
        Interval val[3] = {point(0.0), point(0.0), point(0.0)};
        if (!de_boor_eval_interval(law.knots.data(), span, p, 0, d0, sub_lo, sub_hi, val[0])) {
          return false;
        }
        if (p >= 1) {
          if (!bspline_diff_local_interval(law.knots.data(), span, p, 0, d0, d1) ||
              !de_boor_eval_interval(law.knots.data(), span, p, 1, d1, sub_lo, sub_hi, val[1])) {
            return false;
          }
        }
        if (p >= 2) {
          if (!bspline_diff_local_interval(law.knots.data(), span, p, 1, d1, d2) ||
              !de_boor_eval_interval(law.knots.data(), span, p, 2, d2, sub_lo, sub_hi, val[2])) {
            return false;
          }
        }
        if (!found) {
          r_acc = val[0];
          dr_acc = val[1];
          d2r_acc = val[2];
          found = true;
        } else {
          r_acc = interval_hull(r_acc, val[0]);
          dr_acc = interval_hull(dr_acc, val[1]);
          d2r_acc = interval_hull(d2r_acc, val[2]);
        }
      }
      if (!found) return false;
      r = r_acc;
      dr = multiply(dr_acc, scale);
      d2r = multiply(d2r_acc, interval_sq(scale));
      return finite(r) && finite(dr) && finite(d2r);
    }
  }
  return false;
}

// ----------------------------------------- surface differential & curvature

bool unit_normal_and_partials_point(const double* jet, double n[3], double dn_du[3],
                                    double dn_dv[3]) noexcept {
  const double* su = jet + 3;
  const double* sv = jet + 6;
  const double* suu = jet + 9;
  const double* suv = jet + 12;
  const double* svv = jet + 15;
  double m[3];
  cross3(su, sv, m);
  const double len = norm3(m);
  if (!(len > 0.0) || !std::isfinite(len)) return false;
  for (int c = 0; c < 3; ++c) n[c] = m[c] / len;
  double a1[3], a2[3], b1[3], b2[3], mu[3], mv[3];
  cross3(suu, sv, a1);
  cross3(su, suv, a2);
  cross3(suv, sv, b1);
  cross3(su, svv, b2);
  for (int c = 0; c < 3; ++c) {
    mu[c] = a1[c] + a2[c];
    mv[c] = b1[c] + b2[c];
  }
  const double n_mu = dot3(n, mu);
  const double n_mv = dot3(n, mv);
  for (int c = 0; c < 3; ++c) {
    dn_du[c] = (mu[c] - n[c] * n_mu) / len;
    dn_dv[c] = (mv[c] - n[c] * n_mv) / len;
  }
  return std::isfinite(dn_du[0]) && std::isfinite(dn_dv[0]);
}

bool unit_normal_and_partials_interval(const double* lo, const double* hi, IntervalVector& unit_n,
                                       IntervalVector& dn_du, IntervalVector& dn_dv) noexcept {
  const IntervalVector su = jet_iv(lo, hi, 1);
  const IntervalVector sv = jet_iv(lo, hi, 2);
  const IntervalVector suu = jet_iv(lo, hi, 3);
  const IntervalVector suv = jet_iv(lo, hi, 4);
  const IntervalVector svv = jet_iv(lo, hi, 5);
  const IntervalVector m = cross(su, sv);
  const Interval m2 = add(add(interval_sq(m[0]), interval_sq(m[1])), interval_sq(m[2]));
  if (!(m2.lower > 0.0)) return false;
  Interval len;
  if (!interval_sqrt(m2, len) || !(len.lower > 0.0)) return false;
  for (int c = 0; c < 3; ++c) {
    if (!interval_div(m[c], len, unit_n[c])) return false;
  }
  const IntervalVector mu = iv_add(cross(suu, sv), cross(su, suv));
  const IntervalVector mv = iv_add(cross(suv, sv), cross(su, svv));
  const Interval n_mu = dot(unit_n, mu);
  const Interval n_mv = dot(unit_n, mv);
  for (int c = 0; c < 3; ++c) {
    const Interval pu = subtract(mu[c], multiply(unit_n[c], n_mu));
    const Interval pv = subtract(mv[c], multiply(unit_n[c], n_mv));
    if (!interval_div(pu, len, dn_du[c]) || !interval_div(pv, len, dn_dv[c])) return false;
  }
  return true;
}

bool concave_curvature_point(const double* jet, int8_t sign, double& kappa_concave) noexcept {
  SurfaceDifferential diff{};
  if (!surface_differential(jet, diff)) return false;
  const double s = static_cast<double>(sign);
  kappa_concave = std::max({0.0, s * diff.curvatures[0], s * diff.curvatures[1]});
  return std::isfinite(kappa_concave);
}

bool concave_curvature_interval_upper(const double* lo, const double* hi, int8_t sign,
                                      double& kappa_upper) noexcept {
  const IntervalVector su = jet_iv(lo, hi, 1);
  const IntervalVector sv = jet_iv(lo, hi, 2);
  const IntervalVector suu = jet_iv(lo, hi, 3);
  const IntervalVector suv = jet_iv(lo, hi, 4);
  const IntervalVector svv = jet_iv(lo, hi, 5);
  const IntervalVector m = cross(su, sv);
  const Interval m2 = add(add(interval_sq(m[0]), interval_sq(m[1])), interval_sq(m[2]));
  if (!(m2.lower > 0.0)) return false;
  Interval len;
  if (!interval_sqrt(m2, len) || !(len.lower > 0.0)) return false;
  IntervalVector n;
  for (int c = 0; c < 3; ++c) {
    if (!interval_div(m[c], len, n[c])) return false;
  }
  const Interval e = add(add(interval_sq(su[0]), interval_sq(su[1])), interval_sq(su[2]));
  const Interval f = dot(su, sv);
  const Interval g = add(add(interval_sq(sv[0]), interval_sq(sv[1])), interval_sq(sv[2]));
  const Interval det = subtract(multiply(e, g), interval_sq(f));
  if (!(det.lower > 0.0)) return false;
  const Interval l = dot(suu, n);
  const Interval mm = dot(suv, n);
  const Interval k = dot(svv, n);
  Interval a, b, c, d;
  if (!interval_div(subtract(multiply(g, l), multiply(f, mm)), det, a) ||
      !interval_div(subtract(multiply(g, mm), multiply(f, k)), det, b) ||
      !interval_div(subtract(multiply(e, mm), multiply(f, l)), det, c) ||
      !interval_div(subtract(multiply(e, k), multiply(f, mm)), det, d)) {
    return false;
  }
  const Interval s_iv = point(static_cast<double>(sign));
  a = multiply(s_iv, a);
  b = multiply(s_iv, b);
  c = multiply(s_iv, c);
  d = multiply(s_iv, d);
  const Interval mean = multiply(point(0.5), add(a, d));
  const Interval half = multiply(point(0.5), subtract(a, d));
  const Interval disc = add(interval_sq(half), multiply(b, c));
  if (!finite(mean) || !finite(disc)) return false;
  const double spread_hi = disc.upper > 0.0 ? geometry::next_up(std::sqrt(disc.upper)) : 0.0;
  kappa_upper = std::max(0.0, geometry::next_up(mean.upper + spread_hi));
  return std::isfinite(kappa_upper);
}

bool normal_curvature_in_dir_point(const double* jet, int8_t sign, const double dir[3],
                                   double& kappa_n) noexcept {
  SurfaceDifferential diff{};
  if (!surface_differential(jet, diff)) return false;
  const double* su = jet + 3;
  const double* sv = jet + 6;
  double du = 0.0, dv = 0.0;
  if (!solve_2x2(diff.first_form[0], diff.first_form[1], diff.first_form[1], diff.first_form[2],
                 dot3(dir, su), dot3(dir, sv), du, dv)) {
    return false;
  }
  const double denom = diff.first_form[0] * du * du + 2.0 * diff.first_form[1] * du * dv +
                       diff.first_form[2] * dv * dv;
  if (!(denom > 0.0) || !std::isfinite(denom)) return false;
  const double numer = diff.second_form[0] * du * du + 2.0 * diff.second_form[1] * du * dv +
                       diff.second_form[2] * dv * dv;
  kappa_n = static_cast<double>(sign) * numer / denom;
  return std::isfinite(kappa_n);
}

bool normal_curvature_in_dir_interval(const double* lo, const double* hi, int8_t sign,
                                      const IntervalVector& dir, Interval& kappa_out) noexcept {
  const IntervalVector su = jet_iv(lo, hi, 1);
  const IntervalVector sv = jet_iv(lo, hi, 2);
  const IntervalVector suu = jet_iv(lo, hi, 3);
  const IntervalVector suv = jet_iv(lo, hi, 4);
  const IntervalVector svv = jet_iv(lo, hi, 5);
  const IntervalVector m = cross(su, sv);
  const Interval m2 = add(add(interval_sq(m[0]), interval_sq(m[1])), interval_sq(m[2]));
  if (!(m2.lower > 0.0)) return false;
  Interval len;
  if (!interval_sqrt(m2, len) || !(len.lower > 0.0)) return false;
  IntervalVector n;
  for (int c = 0; c < 3; ++c) {
    if (!interval_div(m[c], len, n[c])) return false;
  }
  const Interval e = add(add(interval_sq(su[0]), interval_sq(su[1])), interval_sq(su[2]));
  const Interval f = dot(su, sv);
  const Interval g = add(add(interval_sq(sv[0]), interval_sq(sv[1])), interval_sq(sv[2]));
  Interval du, dv;
  if (!interval_solve_2x2(e, f, f, g, dot(dir, su), dot(dir, sv), du, dv)) return false;
  const Interval denom =
      add(add(multiply(e, interval_sq(du)), multiply(point(2.0), multiply(f, multiply(du, dv)))),
          multiply(g, interval_sq(dv)));
  if (!(denom.lower > 0.0)) return false;
  const Interval l = dot(suu, n);
  const Interval mm = dot(suv, n);
  const Interval k = dot(svv, n);
  const Interval numer =
      add(add(multiply(l, interval_sq(du)), multiply(point(2.0), multiply(mm, multiply(du, dv)))),
          multiply(k, interval_sq(dv)));
  Interval raw;
  if (!interval_div(numer, denom, raw)) return false;
  kappa_out = multiply(point(static_cast<double>(sign)), raw);
  return finite(kappa_out);
}

// -------------------------------------------------- domain & guide helpers

struct CoeffSpan {
  const double* lo = nullptr;
  const double* hi = nullptr;
  int64_t count = 0;
};

CoeffSpan resolve_coeffs(const CadGeometry& geom, const double* coeff_lo, const double* coeff_hi,
                         int64_t coeff_count) noexcept {
  static constexpr double kZeroCoeff = 0.0;
  if (coeff_count < 0) return {nullptr, nullptr, 0};
  if ((coeff_lo != nullptr) != (coeff_hi != nullptr)) return {nullptr, nullptr, 0};
  if (coeff_count > 0 && (coeff_lo == nullptr || coeff_hi == nullptr)) return {nullptr, nullptr, 0};
  if (coeff_lo != nullptr && coeff_hi != nullptr) {
    for (int64_t i = 0; i < coeff_count; ++i) {
      if (!std::isfinite(coeff_lo[i]) || !std::isfinite(coeff_hi[i]) ||
          !(coeff_lo[i] <= coeff_hi[i])) {
        return {nullptr, nullptr, 0};
      }
    }
    return {coeff_lo, coeff_hi, coeff_count};
  }
  const phx_mc_cad_model& m = geom.model();
  if (m.node_count > 0 && m.node_real_offsets != nullptr) {
    const int64_t total = m.node_real_offsets[m.node_count];
    if (total == 0) return {&kZeroCoeff, &kZeroCoeff, 0};
    if (total > 0 && m.node_reals != nullptr) return {m.node_reals, m.node_reals, total};
  }
  return {nullptr, nullptr, 0};
}

struct SurfaceDomain {
  double lo[2]{};
  double hi[2]{};
  bool spline_clamped[2] = {false, false};
};

SurfaceDomain effective_surface_domain(const CadGeometry& geom, int32_t surf_node,
                                       const double guide_lo[2],
                                       const double guide_hi[2]) noexcept {
  SurfaceDomain dom;
  dom.lo[0] = guide_lo[0];
  dom.lo[1] = guide_lo[1];
  dom.hi[0] = guide_hi[0];
  dom.hi[1] = guide_hi[1];
  int32_t cur = surf_node;
  for (int depth = 0; depth < 16 && cur >= 0 && cur < geom.model().node_count; ++depth) {
    const Node& nd = geom.node(cur);
    if ((nd.kind == PHX_MC_CAD_NODE_AFFINE || nd.kind == PHX_MC_CAD_NODE_OFFSET_SURFACE) &&
        nd.integer_count >= 1) {
      cur = static_cast<int32_t>(nd.integers[0]);
      continue;
    }
    if (nd.kind == PHX_MC_CAD_NODE_BSPLINE_SURFACE) {
      const int64_t p = nd.integers[0], q = nd.integers[1];
      const int64_t nu = nd.integers[2], nv = nd.integers[3];
      const double* uk = nd.reals;
      const double* vk = uk + nu + p + 1;
      dom.lo[0] = std::max(dom.lo[0], uk[p]);
      dom.hi[0] = std::min(dom.hi[0], uk[nu]);
      dom.lo[1] = std::max(dom.lo[1], vk[q]);
      dom.hi[1] = std::min(dom.hi[1], vk[nv]);
      dom.spline_clamped[0] = true;
      dom.spline_clamped[1] = true;
    } else if (nd.kind == PHX_MC_CAD_NODE_TSPLINE_SURFACE && !nd.u_breaks.empty() &&
               !nd.v_breaks.empty()) {
      dom.lo[0] = std::max(dom.lo[0], nd.u_breaks.front());
      dom.hi[0] = std::min(dom.hi[0], nd.u_breaks.back());
      dom.lo[1] = std::max(dom.lo[1], nd.v_breaks.front());
      dom.hi[1] = std::min(dom.hi[1], nd.v_breaks.back());
      dom.spline_clamped[0] = true;
      dom.spline_clamped[1] = true;
    }
    break;
  }
  return dom;
}

bool valid_surface_node(const CadGeometry& geom, int32_t idx) noexcept {
  if (idx < 0 || idx >= geom.model().node_count) return false;
  const Node& nd = geom.node(idx);
  return nd.inputs == 2 && nd.outputs == 3;
}

bool valid_curve3_node(const CadGeometry& geom, int32_t idx) noexcept {
  if (idx < 0 || idx >= geom.model().node_count) return false;
  const Node& nd = geom.node(idx);
  return nd.inputs == 1 && nd.outputs == 3;
}

bool is_chamfer_profile(BlendProfileKind kind) noexcept {
  return kind == BlendProfileKind::kChamferTwoDistance ||
         kind == BlendProfileKind::kChamferDistanceAngle;
}

bool verify_radius_law_positive_interval(const RadiusLaw& law) {
  struct Span {
    double a;
    double b;
    int depth;
  };
  std::vector<Span> stack;
  stack.push_back({0.0, 1.0, 0});
  int visited = 0;
  constexpr int kMaxSpans = 256;
  constexpr int kMaxDepth = 10;
  while (!stack.empty()) {
    if (++visited > kMaxSpans) return false;
    const Span cur = stack.back();
    stack.pop_back();
    Interval r_iv, dr_iv, d2r_iv;
    if (!eval_radius_law_interval(law, cur.a, cur.b, r_iv, dr_iv, d2r_iv)) return false;
    if (r_iv.lower > 0.0) continue;
    if (r_iv.upper <= 0.0) return false;
    const double mid = interval_midpoint({cur.a, cur.b});
    double r_m = 0.0, dr_m = 0.0, d2r_m = 0.0;
    if (!law.evaluate(mid, r_m, dr_m, d2r_m) || !(r_m > 0.0)) return false;
    if (cur.depth >= kMaxDepth || !(mid > cur.a && mid < cur.b)) return false;
    stack.push_back({mid, cur.b, cur.depth + 1});
    stack.push_back({cur.a, mid, cur.depth + 1});
  }
  return true;
}

bool validate_inputs(const CadGeometry& geom, int32_t s1, int32_t s2, const BlendGuide& guide,
                     const BlendOptions& options, std::string& reason) {
  if (!valid_surface_node(geom, s1) || !valid_surface_node(geom, s2)) {
    reason = "invalid surface node index";
    return false;
  }
  if ((options.sign1 != 1 && options.sign1 != -1) ||
      (options.sign2 != 1 && options.sign2 != -1)) {
    reason = "sign1 and sign2 must be +1 or -1";
    return false;
  }
  if (options.min_samples < 4 || options.max_samples < options.min_samples ||
      options.max_samples > 1025) {
    reason = "invalid sample count bounds (require 4 <= min_samples <= max_samples <= 1025)";
    return false;
  }
  if (!std::isfinite(options.position_tolerance) || !(options.position_tolerance > 0.0) ||
      !std::isfinite(options.angular_tolerance) || !(options.angular_tolerance > 0.0) ||
      !std::isfinite(options.curvature_safety_factor) || !(options.curvature_safety_factor > 0.0) ||
      !(options.curvature_safety_factor <= 1.0)) {
    reason = "invalid tolerance or curvature_safety_factor";
    return false;
  }
  for (int k = 0; k < 2; ++k) {
    if (!std::isfinite(guide.domain1_lo[k]) || !std::isfinite(guide.domain1_hi[k]) ||
        !(guide.domain1_lo[k] < guide.domain1_hi[k]) || !std::isfinite(guide.domain2_lo[k]) ||
        !std::isfinite(guide.domain2_hi[k]) || !(guide.domain2_lo[k] < guide.domain2_hi[k])) {
      reason = "invalid surface parameter domain";
      return false;
    }
  }
  const SurfaceDomain eff1 =
      effective_surface_domain(geom, s1, guide.domain1_lo, guide.domain1_hi);
  const SurfaceDomain eff2 =
      effective_surface_domain(geom, s2, guide.domain2_lo, guide.domain2_hi);
  for (int k = 0; k < 2; ++k) {
    if (!std::isfinite(eff1.lo[k]) || !std::isfinite(eff1.hi[k]) || !(eff1.lo[k] < eff1.hi[k]) ||
        !std::isfinite(eff2.lo[k]) || !std::isfinite(eff2.hi[k]) || !(eff2.lo[k] < eff2.hi[k])) {
      reason = "guide surface domain is disjoint from intrinsic spline knot domain";
      return false;
    }
  }
  if (guide.edge_node >= 0) {
    if (!valid_curve3_node(geom, guide.edge_node) || !std::isfinite(guide.edge_t0) ||
        !std::isfinite(guide.edge_t1) || guide.edge_t0 == guide.edge_t1) {
      reason = "invalid guide edge curve or parameter range";
      return false;
    }
  } else {
    if (!guide.has_seed_start || !guide.has_seed_end) {
      reason = "guide requires either edge_node >= 0 or start/end contact seeds";
      return false;
    }
  }
  switch (options.profile) {
    case BlendProfileKind::kCircularG1:
    case BlendProfileKind::kQuinticG2: {
      double r0 = 0.0, dr0 = 0.0, d2r0 = 0.0;
      double r1 = 0.0, dr1 = 0.0, d2r1 = 0.0;
      if (!options.radius_law.evaluate(0.0, r0, dr0, d2r0) ||
          !options.radius_law.evaluate(1.0, r1, dr1, d2r1) || !(r0 > 0.0) || !(r1 > 0.0) ||
          !verify_radius_law_positive_interval(options.radius_law)) {
        reason = "invalid or non-positive radius_law";
        return false;
      }
      break;
    }
    case BlendProfileKind::kChamferTwoDistance: {
      if (!std::isfinite(options.chamfer_d1) || !(options.chamfer_d1 > 0.0) ||
          !std::isfinite(options.chamfer_d2) || !(options.chamfer_d2 > 0.0)) {
        reason = "chamfer_d1 and chamfer_d2 must be strictly positive";
        return false;
      }
      break;
    }
    case BlendProfileKind::kChamferDistanceAngle: {
      if (!std::isfinite(options.chamfer_d1) || !(options.chamfer_d1 > 0.0) ||
          !std::isfinite(options.chamfer_angle) || !(options.chamfer_angle > 0.0) ||
          !(options.chamfer_angle < kHalfPi - 1e-9)) {
        reason = "chamfer_d1 must be positive and chamfer_angle must lie in (0, pi/2)";
        return false;
      }
      break;
    }
    default:
      reason = "unknown BlendProfileKind";
      return false;
  }
  return true;
}

struct GuideState {
  double p[3]{};
  double dp[3]{};
  double d2p[3]{};
  double t_hat[3]{};
};

bool eval_guide(const CadGeometry& geom, int32_t s1, int32_t s2, const BlendGuide& guide, double s,
                GuideState& out, EvaluationWorkspace& ws) noexcept {
  if (!std::isfinite(s) || s < 0.0 || s > 1.0) return false;
  if (guide.edge_node >= 0) {
    const double dt = guide.edge_t1 - guide.edge_t0;
    const double t = guide.edge_t0 + s * dt;
    double cjet[9];
    if (!geom.jets(guide.edge_node, &t, 2, cjet, ws)) return false;
    for (int c = 0; c < 3; ++c) {
      out.p[c] = cjet[c];
      out.dp[c] = dt * cjet[3 + c];
      out.d2p[c] = dt * dt * cjet[6 + c];
    }
    return normalize3(out.dp, out.t_hat);
  }
  if (!guide.has_seed_start || !guide.has_seed_end) return false;
  double j10[3], j20[3], j11[3], j21[3];
  if (!geom.jets(s1, guide.seed_uv1_start, 0, j10, ws) ||
      !geom.jets(s2, guide.seed_uv2_start, 0, j20, ws) ||
      !geom.jets(s1, guide.seed_uv1_end, 0, j11, ws) ||
      !geom.jets(s2, guide.seed_uv2_end, 0, j21, ws)) {
    return false;
  }
  for (int c = 0; c < 3; ++c) {
    const double g0 = 0.5 * (j10[c] + j20[c]);
    const double g1 = 0.5 * (j11[c] + j21[c]);
    out.p[c] = g0 + s * (g1 - g0);
    out.dp[c] = g1 - g0;
    out.d2p[c] = 0.0;
  }
  return normalize3(out.dp, out.t_hat);
}

// -------------------------------------------------- surface point projection

bool polish_point_projection(const CadGeometry& geom, int32_t surf_node, const SurfaceDomain& dom,
                             const double target[3], double uv[2],
                             EvaluationWorkspace& ws) noexcept {
  uv[0] = std::clamp(uv[0], dom.lo[0], dom.hi[0]);
  uv[1] = std::clamp(uv[1], dom.lo[1], dom.hi[1]);
  for (int iter = 0; iter < 30; ++iter) {
    double jet[18];
    if (!geom.jets(surf_node, uv, 2, jet, ws)) return false;
    const double d[3] = {jet[0] - target[0], jet[1] - target[1], jet[2] - target[2]};
    const double* su = jet + 3;
    const double* sv = jet + 6;
    const double* suu = jet + 9;
    const double* suv = jet + 12;
    const double* svv = jet + 15;
    const double g0 = dot3(d, su);
    const double g1 = dot3(d, sv);
    const double scale = std::max(1.0, norm3(su) + norm3(sv));
    if (std::hypot(g0, g1) <= 1e-13 * scale) return true;
    const double h00 = dot3(su, su) + dot3(d, suu);
    const double h01 = dot3(su, sv) + dot3(d, suv);
    const double h11 = dot3(sv, sv) + dot3(d, svv);
    double du = 0.0, dv = 0.0;
    // Prefer full Newton; fall back to Gauss-Newton when Hessian is non-PSD.
    const bool newton_ok =
        (h00 > 0.0 && h00 * h11 - h01 * h01 > 0.0) && solve_2x2(h00, h01, h01, h11, g0, g1, du, dv);
    if (!newton_ok) {
      if (!solve_2x2(dot3(su, su), dot3(su, sv), dot3(su, sv), dot3(sv, sv), g0, g1, du, dv)) {
        return false;
      }
    }
    const double cur_d2 = dot3(d, d);
    double step = 1.0;
    bool moved = false;
    for (int ls = 0; ls < 12; ++ls) {
      const double cand[2] = {std::clamp(uv[0] - step * du, dom.lo[0], dom.hi[0]),
                              std::clamp(uv[1] - step * dv, dom.lo[1], dom.hi[1])};
      double p_try[3];
      if (geom.jets(surf_node, cand, 0, p_try, ws)) {
        const double diff[3] = {p_try[0] - target[0], p_try[1] - target[1], p_try[2] - target[2]};
        const double d2_try = dot3(diff, diff);
        if (d2_try <= cur_d2 + 1e-24 * std::max(1.0, cur_d2)) {
          const double delta = std::hypot(cand[0] - uv[0], cand[1] - uv[1]);
          uv[0] = cand[0];
          uv[1] = cand[1];
          moved = true;
          if (delta <= 1e-14 * std::max(1.0, std::hypot(uv[0], uv[1]))) return true;
          break;
        }
      }
      step *= 0.5;
    }
    if (!moved) break;
  }
  return true;
}

bool project_point_to_surface(const CadGeometry& geom, int32_t surf_node, const SurfaceDomain& dom,
                              const double target[3], const double* hint, double uv_out[2],
                              EvaluationWorkspace& ws) noexcept {
  double best_uv[2] = {0.0, 0.0};
  double best_d2 = std::numeric_limits<double>::infinity();
  auto try_seed = [&](double u0, double v0) {
    double uv[2] = {std::clamp(u0, dom.lo[0], dom.hi[0]), std::clamp(v0, dom.lo[1], dom.hi[1])};
    if (!polish_point_projection(geom, surf_node, dom, target, uv, ws)) return;
    double p[3];
    if (!geom.jets(surf_node, uv, 0, p, ws)) return;
    const double dx = p[0] - target[0], dy = p[1] - target[1], dz = p[2] - target[2];
    const double d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < best_d2) {
      best_d2 = d2;
      best_uv[0] = uv[0];
      best_uv[1] = uv[1];
    }
  };
  if (hint != nullptr && std::isfinite(hint[0]) && std::isfinite(hint[1])) {
    try_seed(hint[0], hint[1]);
    if (best_d2 <= 1e-22) {
      uv_out[0] = best_uv[0];
      uv_out[1] = best_uv[1];
      return true;
    }
  }
  const double span_u = dom.hi[0] - dom.lo[0];
  const double span_v = dom.hi[1] - dom.lo[1];
  const bool wide_u = span_u > 100.0;
  const bool wide_v = span_v > 100.0;
  double u_lo_s = wide_u ? std::max(dom.lo[0], -kPi) : dom.lo[0];
  double u_hi_s = wide_u ? std::min(dom.hi[0], kPi) : dom.hi[0];
  if (!(u_lo_s < u_hi_s)) {
    u_lo_s = dom.lo[0];
    u_hi_s = dom.hi[0];
  }
  double v_lo_s = wide_v ? std::max(dom.lo[1], -2.0) : dom.lo[1];
  double v_hi_s = wide_v ? std::min(dom.hi[1], 2.0) : dom.hi[1];
  if (!(v_lo_s < v_hi_s)) {
    v_lo_s = dom.lo[1];
    v_hi_s = dom.hi[1];
  }
  constexpr int kGrid = 5;
  for (int iu = 0; iu < kGrid; ++iu) {
    const double fu = static_cast<double>(iu) / static_cast<double>(kGrid - 1);
    const double u = u_lo_s + fu * (u_hi_s - u_lo_s);
    for (int iv = 0; iv < kGrid; ++iv) {
      const double fv = static_cast<double>(iv) / static_cast<double>(kGrid - 1);
      const double v = v_lo_s + fv * (v_hi_s - v_lo_s);
      try_seed(u, v);
    }
  }
  if (!std::isfinite(best_d2)) return false;
  uv_out[0] = best_uv[0];
  uv_out[1] = best_uv[1];
  return true;
}

// ------------------------------------------------ station solver & Krawczyk

struct SolvedStation {
  BlendRibbonSample sample{};
  double d_uv1[2]{};
  double d_uv2[2]{};
  double dp1[3]{};
  double dp2[3]{};
  double dspine[3]{};
  double dr = 0.0;
  double d2r = 0.0;
  double kappa_n1 = 0.0;
  double kappa_n2 = 0.0;
  double cross_pts[6][3]{};
  double cross_w[6]{};
  int32_t num_u = 0;
};

void eval_rb_4d_point(const double* j1, const double* j2, double r1, double r2,
                      const double p_ref[3], const double t_ref[3], double f[4], double jac[16],
                      bool& ok) noexcept {
  double n1[3], n1u[3], n1v[3], n2[3], n2u[3], n2v[3];
  if (!unit_normal_and_partials_point(j1, n1, n1u, n1v) ||
      !unit_normal_and_partials_point(j2, n2, n2u, n2v)) {
    ok = false;
    return;
  }
  double c1[3], c2[3], c1u[3], c1v[3], c2u[3], c2v[3];
  for (int c = 0; c < 3; ++c) {
    c1[c] = j1[c] + r1 * n1[c];
    c2[c] = j2[c] + r2 * n2[c];
    c1u[c] = j1[3 + c] + r1 * n1u[c];
    c1v[c] = j1[6 + c] + r1 * n1v[c];
    c2u[c] = j2[3 + c] + r2 * n2u[c];
    c2v[c] = j2[6 + c] + r2 * n2v[c];
    f[c] = c1[c] - c2[c];
  }
  const double diff[3] = {c1[0] - p_ref[0], c1[1] - p_ref[1], c1[2] - p_ref[2]};
  f[3] = dot3(diff, t_ref);
  for (int c = 0; c < 3; ++c) {
    jac[4 * c + 0] = c1u[c];
    jac[4 * c + 1] = c1v[c];
    jac[4 * c + 2] = -c2u[c];
    jac[4 * c + 3] = -c2v[c];
  }
  jac[12] = dot3(c1u, t_ref);
  jac[13] = dot3(c1v, t_ref);
  jac[14] = 0.0;
  jac[15] = 0.0;
  ok = true;
}

bool polish_rb_4d_newton(const CadGeometry& geom, int32_t s1, int32_t s2, const SurfaceDomain& d1,
                         const SurfaceDomain& d2, double r1, double r2, const double p_ref[3],
                         const double t_ref[3], double q[4], EvaluationWorkspace& ws) {
  q[0] = std::clamp(q[0], d1.lo[0], d1.hi[0]);
  q[1] = std::clamp(q[1], d1.lo[1], d1.hi[1]);
  q[2] = std::clamp(q[2], d2.lo[0], d2.hi[0]);
  q[3] = std::clamp(q[3], d2.lo[1], d2.hi[1]);
  const double tol = 1e-13 * std::max(1.0, std::max(std::fabs(r1), std::fabs(r2)));
  for (int iter = 0; iter < 40; ++iter) {
    double j1[18], j2[18];
    if (!geom.jets(s1, q, 2, j1, ws) || !geom.jets(s2, q + 2, 2, j2, ws)) return false;
    double f[4], jac[16];
    bool ok = false;
    eval_rb_4d_point(j1, j2, r1, r2, p_ref, t_ref, f, jac, ok);
    if (!ok) return false;
    const double err = std::max({std::fabs(f[0]), std::fabs(f[1]), std::fabs(f[2]), std::fabs(f[3])});
    if (err <= tol) return true;
    double dq[4];
    if (!solve_dense_linear(4, jac, f, dq)) return false;
    const double err2 = f[0] * f[0] + f[1] * f[1] + f[2] * f[2] + f[3] * f[3];
    double alpha = 1.0;
    bool accepted = false;
    for (int ls = 0; ls < 12; ++ls) {
      double q_try[4] = {
          std::clamp(q[0] - alpha * dq[0], d1.lo[0], d1.hi[0]),
          std::clamp(q[1] - alpha * dq[1], d1.lo[1], d1.hi[1]),
          std::clamp(q[2] - alpha * dq[2], d2.lo[0], d2.hi[0]),
          std::clamp(q[3] - alpha * dq[3], d2.lo[1], d2.hi[1]),
      };
      double j1t[18], j2t[18], ft[4], jact[16];
      bool okt = false;
      if (geom.jets(s1, q_try, 2, j1t, ws) && geom.jets(s2, q_try + 2, 2, j2t, ws)) {
        eval_rb_4d_point(j1t, j2t, r1, r2, p_ref, t_ref, ft, jact, okt);
        if (okt) {
          const double err2_try = ft[0] * ft[0] + ft[1] * ft[1] + ft[2] * ft[2] + ft[3] * ft[3];
          if (err2_try < err2 || err2_try <= tol * tol) {
            for (int k = 0; k < 4; ++k) q[k] = q_try[k];
            accepted = true;
            break;
          }
        }
      }
      alpha *= 0.5;
    }
    if (!accepted) return false;
  }
  double j1[18], j2[18], f[4], jac[16];
  bool ok = false;
  if (!geom.jets(s1, q, 2, j1, ws) || !geom.jets(s2, q + 2, 2, j2, ws)) return false;
  eval_rb_4d_point(j1, j2, r1, r2, p_ref, t_ref, f, jac, ok);
  if (!ok) return false;
  const double err = std::max({std::fabs(f[0]), std::fabs(f[1]), std::fabs(f[2]), std::fabs(f[3])});
  return err <= 1e-10 * std::max(1.0, std::max(std::fabs(r1), std::fabs(r2)));
}

bool certify_rb_5d_krawczyk(const CadGeometry& geom, int32_t s1, int32_t s2,
                            const SurfaceDomain& d1, const SurfaceDomain& d2, double r1, double r2,
                            const double p_ref[3], const double t_ref[3], double q[4],
                            IntervalEvaluationWorkspace& iv_ws) {
  RollingBallConfig cfg;
  cfg.surf1 = s1;
  cfg.surf2 = s2;
  cfg.radius1 = r1;
  cfg.radius2 = r2;
  cfg.spine_curve = -1;
  for (int c = 0; c < 3; ++c) {
    cfg.p_ref[c] = p_ref[c];
    cfg.t_ref[c] = t_ref[c];
  }
  cfg.fix_spine_param = true;
  cfg.fixed_s = 0.0;

  const double dom_lo[4] = {d1.lo[0], d1.lo[1], d2.lo[0], d2.lo[1]};
  const double dom_hi[4] = {d1.hi[0], d1.hi[1], d2.hi[0], d2.hi[1]};
  const bool clamped_dom[4] = {d1.spline_clamped[0], d1.spline_clamped[1], d2.spline_clamped[0],
                               d2.spline_clamped[1]};
  bool any_boundary_pin = false;
  for (int k = 0; k < 4; ++k) {
    if (clamped_dom[k] && std::min(q[k] - dom_lo[k], dom_hi[k] - q[k]) <= 1e-11) {
      any_boundary_pin = true;
    }
  }
  const double radii[5] = {1e-7, 1e-6, 1e-5, 1e-8, 1e-4};

  if (!any_boundary_pin) {
    for (const double rad : radii) {
      double blo[5], bhi[5];
      for (int k = 0; k < 4; ++k) {
        double span = rad * std::max(1.0, std::fabs(q[k]));
        if (clamped_dom[k]) {
          const double dist_wall = std::min(q[k] - dom_lo[k], dom_hi[k] - q[k]);
          span = std::min(span, 0.5 * dist_wall);
        }
        blo[k] = q[k] - span;
        bhi[k] = q[k] + span;
      }
      blo[4] = -rad;
      bhi[4] = rad;

      KrawczykBox kbox;
      const KrawczykStatus ks = krawczyk_rolling_ball_5d(geom, cfg, blo, bhi, iv_ws, kbox);
      // Brouwer existence+uniqueness requires strict interior inclusion K(X) subset int(X) (kUnique).
      if (ks == KrawczykStatus::kUnique && kbox.contraction < 1.0) {
        KrawczykBox polished = kbox;
        for (int it = 0; it < 4; ++it) {
          KrawczykBox next;
          const KrawczykStatus ns =
              krawczyk_rolling_ball_5d(geom, cfg, polished.lower, polished.upper, iv_ws, next);
          if (ns == KrawczykStatus::kUnique || ns == KrawczykStatus::kContracted) {
            polished = next;
          } else {
            break;
          }
        }
        for (int k = 0; k < 4; ++k) {
          q[k] = interval_midpoint({polished.lower[k], polished.upper[k]});
        }
        return true;
      }
    }
    return false;
  }

  // At a spline boundary contact (q[k] == dom_lo[k] or dom_hi[k]), run strict K(X) subset int(X)
  // 4D Krawczyk on the exact analytic boundary-span polynomial continuation over a symmetric box,
  // then verify the polished unique root enclosure intersects [dom_lo, dom_hi].
  const Interval r1_iv = point(r1);
  const Interval r2_iv = point(r2);
  const IntervalVector pref_iv = {point(p_ref[0]), point(p_ref[1]), point(p_ref[2])};
  const IntervalVector tref_iv = {point(t_ref[0]), point(t_ref[1]), point(t_ref[2])};
  auto eval_rb_4d_ext = [&](const double* lo, const double* hi, bool need_jac, Interval* f_out,
                            Interval* j_out) -> bool {
    double lo1[18], hi1[18], lo2[18], hi2[18];
    if (!eval_surface_interval_jets_krawczyk_ext(geom, s1, lo, hi, 2, lo1, hi1, iv_ws) ||
        !eval_surface_interval_jets_krawczyk_ext(geom, s2, lo + 2, hi + 2, 2, lo2, hi2, iv_ws)) {
      return false;
    }
    IntervalVector n1, n1u, n1v, n2, n2u, n2v;
    if (!unit_normal_and_partials_interval(lo1, hi1, n1, n1u, n1v) ||
        !unit_normal_and_partials_interval(lo2, hi2, n2, n2u, n2v)) {
      return false;
    }
    const IntervalVector s1p = jet_iv(lo1, hi1, 0), s2p = jet_iv(lo2, hi2, 0);
    const IntervalVector s1u = jet_iv(lo1, hi1, 1), s1v = jet_iv(lo1, hi1, 2);
    const IntervalVector s2u = jet_iv(lo2, hi2, 1), s2v = jet_iv(lo2, hi2, 2);
    IntervalVector c1, c2, c1u, c1v, c2u, c2v;
    for (int c = 0; c < 3; ++c) {
      c1[c] = add(s1p[c], multiply(r1_iv, n1[c]));
      c2[c] = add(s2p[c], multiply(r2_iv, n2[c]));
      c1u[c] = add(s1u[c], multiply(r1_iv, n1u[c]));
      c1v[c] = add(s1v[c], multiply(r1_iv, n1v[c]));
      c2u[c] = add(s2u[c], multiply(r2_iv, n2u[c]));
      c2v[c] = add(s2v[c], multiply(r2_iv, n2v[c]));
    }
    if (f_out != nullptr) {
      IntervalVector c1_minus_p;
      for (int c = 0; c < 3; ++c) {
        f_out[c] = subtract(c1[c], c2[c]);
        c1_minus_p[c] = subtract(c1[c], pref_iv[c]);
      }
      f_out[3] = dot(c1_minus_p, tref_iv);
    }
    if (need_jac && j_out != nullptr) {
      for (int c = 0; c < 3; ++c) {
        j_out[4 * c + 0] = c1u[c];
        j_out[4 * c + 1] = c1v[c];
        j_out[4 * c + 2] = interval_neg(c2u[c]);
        j_out[4 * c + 3] = interval_neg(c2v[c]);
      }
      j_out[12] = dot(c1u, tref_iv);
      j_out[13] = dot(c1v, tref_iv);
      j_out[14] = point(0.0);
      j_out[15] = point(0.0);
    }
    return true;
  };

  for (const double rad : radii) {
    double blo[4], bhi[4];
    for (int k = 0; k < 4; ++k) {
      double span = rad * std::max(1.0, std::fabs(q[k]));
      if (clamped_dom[k]) {
        const double dist_wall = std::min(q[k] - dom_lo[k], dom_hi[k] - q[k]);
        if (dist_wall > 1e-11) span = std::min(span, 0.5 * dist_wall);
      }
      blo[k] = q[k] - span;
      bhi[k] = q[k] + span;
    }
    KrawczykBox kbox;
    const KrawczykStatus ks = krawczyk_step(4, blo, bhi, eval_rb_4d_ext, kbox);
    if (ks == KrawczykStatus::kUnique && kbox.contraction < 1.0) {
      KrawczykBox polished = kbox;
      for (int it = 0; it < 6; ++it) {
        KrawczykBox next;
        const KrawczykStatus ns =
            krawczyk_step(4, polished.lower, polished.upper, eval_rb_4d_ext, next);
        if (ns == KrawczykStatus::kUnique || ns == KrawczykStatus::kContracted) {
          polished = next;
        } else {
          break;
        }
      }
      bool in_dom = true;
      for (int k = 0; k < 4; ++k) {
        if (clamped_dom[k] && (polished.upper[k] < dom_lo[k] || polished.lower[k] > dom_hi[k])) {
          in_dom = false;
          break;
        }
      }
      if (!in_dom) continue;
      for (int k = 0; k < 4; ++k) {
        const double mid = interval_midpoint({polished.lower[k], polished.upper[k]});
        q[k] = clamped_dom[k] ? std::clamp(mid, dom_lo[k], dom_hi[k]) : mid;
      }
      return true;
    }
  }
  return false;
}

bool solve_chamfer_contact_2d(const CadGeometry& geom, int32_t surf_node, const SurfaceDomain& dom,
                              const double e_pt[3], const double t_hat[3], const double dir_hint[3],
                              double dist_target, const double* seed_uv, double uv_out[2],
                              bool& krawczyk_ok, EvaluationWorkspace& ws,
                              IntervalEvaluationWorkspace& iv_ws) {
  double uv[2];
  if (seed_uv != nullptr && std::isfinite(seed_uv[0]) && std::isfinite(seed_uv[1])) {
    uv[0] = std::clamp(seed_uv[0], dom.lo[0], dom.hi[0]);
    uv[1] = std::clamp(seed_uv[1], dom.lo[1], dom.hi[1]);
  } else {
    const double target_est[3] = {e_pt[0] + dist_target * dir_hint[0],
                                  e_pt[1] + dist_target * dir_hint[1],
                                  e_pt[2] + dist_target * dir_hint[2]};
    if (!project_point_to_surface(geom, surf_node, dom, target_est, nullptr, uv, ws)) return false;
  }

  const double d2_target = dist_target * dist_target;
  const double tol = 1e-13 * std::max(1.0, d2_target);
  bool converged = false;
  for (int attempt = 0; attempt < 2 && !converged; ++attempt) {
    if (attempt == 1) {
      const double target_est[3] = {e_pt[0] + dist_target * dir_hint[0],
                                    e_pt[1] + dist_target * dir_hint[1],
                                    e_pt[2] + dist_target * dir_hint[2]};
      if (!project_point_to_surface(geom, surf_node, dom, target_est, nullptr, uv, ws)) break;
    }
    for (int iter = 0; iter < 35; ++iter) {
      double jet[9];
      if (!geom.jets(surf_node, uv, 1, jet, ws)) break;
      const double diff[3] = {jet[0] - e_pt[0], jet[1] - e_pt[1], jet[2] - e_pt[2]};
      const double* su = jet + 3;
      const double* sv = jet + 6;
      const double f0 = dot3(diff, diff) - d2_target;
      const double f1 = dot3(diff, t_hat);
      if (std::max(std::fabs(f0), std::fabs(f1)) <= tol && dot3(diff, dir_hint) > 0.0) {
        converged = true;
        break;
      }
      const double j00 = 2.0 * dot3(diff, su);
      const double j01 = 2.0 * dot3(diff, sv);
      const double j10 = dot3(su, t_hat);
      const double j11 = dot3(sv, t_hat);
      double du = 0.0, dv = 0.0;
      if (!solve_2x2(j00, j01, j10, j11, f0, f1, du, dv)) break;
      const double err2 = f0 * f0 + f1 * f1;
      double alpha = 1.0;
      bool moved = false;
      for (int ls = 0; ls < 12; ++ls) {
        const double cand[2] = {std::clamp(uv[0] - alpha * du, dom.lo[0], dom.hi[0]),
                                std::clamp(uv[1] - alpha * dv, dom.lo[1], dom.hi[1])};
        double p_try[3];
        if (geom.jets(surf_node, cand, 0, p_try, ws)) {
          const double dt[3] = {p_try[0] - e_pt[0], p_try[1] - e_pt[1], p_try[2] - e_pt[2]};
          const double ft0 = dot3(dt, dt) - d2_target;
          const double ft1 = dot3(dt, t_hat);
          const double e2_try = ft0 * ft0 + ft1 * ft1;
          if (e2_try < err2 || e2_try <= tol * tol) {
            uv[0] = cand[0];
            uv[1] = cand[1];
            moved = true;
            break;
          }
        }
        alpha *= 0.5;
      }
      if (!moved) break;
    }
  }
  if (!converged) return false;

  // Verify Krawczyk 2D uniqueness on { ||S(u,v) - E||^2 - d^2 = 0, (S(u,v) - E) . t_hat = 0 }.
  const Interval d2_iv = interval_sq(point(dist_target));
  const IntervalVector e_iv = {point(e_pt[0]), point(e_pt[1]), point(e_pt[2])};
  const IntervalVector t_iv = {point(t_hat[0]), point(t_hat[1]), point(t_hat[2])};
  auto eval_2d = [&](const double* lo, const double* hi, bool need_jac, Interval* f_out,
                     Interval* j_out) -> bool {
    double slo[9], shi[9];
    if (!eval_surface_interval_jets_krawczyk_ext(geom, surf_node, lo, hi, need_jac ? 1 : 0, slo,
                                                 shi, iv_ws)) {
      return false;
    }
    const IntervalVector sp = jet_iv(slo, shi, 0);
    const IntervalVector diff = iv_sub(sp, e_iv);
    if (f_out != nullptr) {
      const Interval n2 = add(add(interval_sq(diff[0]), interval_sq(diff[1])), interval_sq(diff[2]));
      f_out[0] = subtract(n2, d2_iv);
      f_out[1] = dot(diff, t_iv);
    }
    if (need_jac && j_out != nullptr) {
      const IntervalVector su = jet_iv(slo, shi, 1);
      const IntervalVector sv = jet_iv(slo, shi, 2);
      j_out[0] = multiply(point(2.0), dot(diff, su));
      j_out[1] = multiply(point(2.0), dot(diff, sv));
      j_out[2] = dot(su, t_iv);
      j_out[3] = dot(sv, t_iv);
    }
    return true;
  };

  krawczyk_ok = false;
  const double radii[4] = {1e-7, 1e-6, 1e-5, 1e-8};
  for (const double rad : radii) {
    double blo[2], bhi[2];
    for (int k = 0; k < 2; ++k) {
      double span = rad * std::max(1.0, std::fabs(uv[k]));
      if (dom.spline_clamped[k]) {
        const double dist_wall = std::min(uv[k] - dom.lo[k], dom.hi[k] - uv[k]);
        if (dist_wall > 1e-11) span = std::min(span, 0.5 * dist_wall);
      }
      blo[k] = uv[k] - span;
      bhi[k] = uv[k] + span;
    }
    KrawczykBox kbox;
    const KrawczykStatus ks = krawczyk_step(2, blo, bhi, eval_2d, kbox);
    if (ks == KrawczykStatus::kUnique && kbox.contraction < 1.0) {
      KrawczykBox pol = kbox;
      for (int it = 0; it < 6; ++it) {
        KrawczykBox next;
        const KrawczykStatus ns = krawczyk_step(2, pol.lower, pol.upper, eval_2d, next);
        if (ns == KrawczykStatus::kUnique || ns == KrawczykStatus::kContracted) {
          pol = next;
        } else {
          break;
        }
      }
      bool in_dom = true;
      for (int k = 0; k < 2; ++k) {
        if (dom.spline_clamped[k] && (pol.upper[k] < dom.lo[k] || pol.lower[k] > dom.hi[k])) {
          in_dom = false;
          break;
        }
      }
      if (!in_dom) continue;
      for (int k = 0; k < 2; ++k) {
        const double mid = interval_midpoint({pol.lower[k], pol.upper[k]});
        uv[k] = dom.spline_clamped[k] ? std::clamp(mid, dom.lo[k], dom.hi[k]) : mid;
      }
      krawczyk_ok = true;
      break;
    }
  }
  uv_out[0] = uv[0];
  uv_out[1] = uv[1];
  return true;
}

BlendStatus solve_station_internal(const CadGeometry& geom, int32_t s1, int32_t s2,
                                   const BlendGuide& guide, const BlendOptions& options,
                                   const SurfaceDomain& dom1, const SurfaceDomain& dom2, double s,
                                   const double* uv1_seed, const double* uv2_seed,
                                   EvaluationWorkspace& ws, IntervalEvaluationWorkspace& iv_ws,
                                   SolvedStation& out, std::string& reason) {
  out = SolvedStation{};
  out.sample.s = s;

  GuideState gs{};
  if (!eval_guide(geom, s1, s2, guide, s, gs, ws)) {
    reason = "failed to evaluate guide curve at station";
    return BlendStatus::kUnresolved;
  }

  if (is_chamfer_profile(options.profile)) {
    const double d1 = options.chamfer_d1;
    const double d2 = (options.profile == BlendProfileKind::kChamferTwoDistance)
                          ? options.chamfer_d2
                          : d1 * std::tan(options.chamfer_angle);
    double e_uv1[2], e_uv2[2];
    if (!project_point_to_surface(geom, s1, dom1, gs.p, uv1_seed, e_uv1, ws) ||
        !project_point_to_surface(geom, s2, dom2, gs.p, uv2_seed, e_uv2, ws)) {
      reason = "failed to project guide point onto surfaces for chamfer";
      return BlendStatus::kUnresolved;
    }
    double ej1[18], ej2[18];
    if (!geom.jets(s1, e_uv1, 2, ej1, ws) || !geom.jets(s2, e_uv2, 2, ej2, ws)) {
      reason = "failed to evaluate surface jets at chamfer edge";
      return BlendStatus::kUnresolved;
    }
    SurfaceDifferential ed1{}, ed2{};
    if (!surface_differential(ej1, ed1) || !surface_differential(ej2, ed2)) {
      reason = "degenerate surface normal at chamfer edge";
      return BlendStatus::kUnresolved;
    }
    double n1_eff[3], n2_eff[3], w1_raw[3], w2_raw[3], w1[3], w2[3];
    for (int c = 0; c < 3; ++c) {
      n1_eff[c] = static_cast<double>(options.sign1) * ed1.normal[c];
      n2_eff[c] = static_cast<double>(options.sign2) * ed2.normal[c];
    }
    const double n2_dot_n1 = dot3(n2_eff, ed1.normal);
    const double n1_dot_n2 = dot3(n1_eff, ed2.normal);
    for (int c = 0; c < 3; ++c) {
      w1_raw[c] = n2_eff[c] - n2_dot_n1 * ed1.normal[c];
      w2_raw[c] = n1_eff[c] - n1_dot_n2 * ed2.normal[c];
    }
    if (!normalize3(w1_raw, w1) || !normalize3(w2_raw, w2)) {
      reason = "parallel surfaces cannot form a chamfer";
      return BlendStatus::kUnresolved;
    }
    double uv1[2], uv2[2];
    bool ok1 = false, ok2 = false;
    if (!solve_chamfer_contact_2d(geom, s1, dom1, gs.p, gs.t_hat, w1, d1, uv1_seed, uv1, ok1, ws,
                                  iv_ws) ||
        !solve_chamfer_contact_2d(geom, s2, dom2, gs.p, gs.t_hat, w2, d2, uv2_seed, uv2, ok2, ws,
                                  iv_ws)) {
      reason = "failed to solve chamfer contact rails";
      return BlendStatus::kUnresolved;
    }
    double j1[18], j2[18];
    if (!geom.jets(s1, uv1, 2, j1, ws) || !geom.jets(s2, uv2, 2, j2, ws)) {
      reason = "failed to evaluate chamfer contact jets";
      return BlendStatus::kUnresolved;
    }
    SurfaceDifferential sd1{}, sd2{};
    if (!surface_differential(j1, sd1) || !surface_differential(j2, sd2)) {
      reason = "degenerate normal at chamfer contact";
      return BlendStatus::kUnresolved;
    }
    out.sample.uv1[0] = uv1[0];
    out.sample.uv1[1] = uv1[1];
    out.sample.uv2[0] = uv2[0];
    out.sample.uv2[1] = uv2[1];
    for (int c = 0; c < 3; ++c) {
      out.sample.spine[c] = gs.p[c];
      out.sample.p1[c] = j1[c];
      out.sample.p2[c] = j2[c];
      out.sample.n1[c] = sd1.normal[c];
      out.sample.n2[c] = sd2.normal[c];
      out.dspine[c] = gs.dp[c];
      out.cross_pts[0][c] = j1[c];
      out.cross_pts[1][c] = j2[c];
    }
    out.cross_w[0] = 1.0;
    out.cross_w[1] = 1.0;
    out.num_u = 2;
    out.sample.radius = 0.0;
    concave_curvature_point(j1, options.sign1, out.sample.kappa1_max);
    concave_curvature_point(j2, options.sign2, out.sample.kappa2_max);
    out.sample.krawczyk_certified = ok1 && ok2;

    // Implicit differentiation of { ||S - E||^2 = d^2, (S - E).E' = 0 } for predictor tangent.
    const auto compute_chamfer_tangent = [&](const double* j, double d_uv[2], double dp[3]) {
      const double diff[3] = {j[0] - gs.p[0], j[1] - gs.p[1], j[2] - gs.p[2]};
      const double* su = j + 3;
      const double* sv = j + 6;
      const double a00 = 2.0 * dot3(diff, su);
      const double a01 = 2.0 * dot3(diff, sv);
      const double a10 = dot3(su, gs.dp);
      const double a11 = dot3(sv, gs.dp);
      const double rhs0 = 2.0 * dot3(diff, gs.dp);
      const double rhs1 = dot3(gs.dp, gs.dp) - dot3(diff, gs.d2p);
      if (!solve_2x2(a00, a01, a10, a11, rhs0, rhs1, d_uv[0], d_uv[1])) {
        d_uv[0] = 0.0;
        d_uv[1] = 0.0;
      }
      for (int c = 0; c < 3; ++c) dp[c] = su[c] * d_uv[0] + sv[c] * d_uv[1];
    };
    compute_chamfer_tangent(j1, out.d_uv1, out.dp1);
    compute_chamfer_tangent(j2, out.d_uv2, out.dp2);
    return BlendStatus::kCertified;
  }

  // Rolling-ball (constant or variable radius).
  double R = 0.0, dR = 0.0, d2R = 0.0;
  if (!options.radius_law.evaluate(s, R, dR, d2R) || !(R > 0.0) || !std::isfinite(R) ||
      !std::isfinite(dR) || !std::isfinite(d2R)) {
    reason = "invalid or non-positive radius at station";
    return BlendStatus::kInvalidInput;
  }
  out.sample.radius = R;
  out.dr = dR;
  out.d2r = d2R;

  const double r1 = static_cast<double>(options.sign1) * R;
  const double r2 = static_cast<double>(options.sign2) * R;

  // Build geometric-offset seed from guide projection and pre-check curvature limit.
  auto make_geometric_seed = [&](double q_geo[4], double& k1_edge, double& k2_edge) -> bool {
    double e_uv1[2], e_uv2[2];
    if (!project_point_to_surface(geom, s1, dom1, gs.p, uv1_seed, e_uv1, ws) ||
        !project_point_to_surface(geom, s2, dom2, gs.p, uv2_seed, e_uv2, ws)) {
      return false;
    }
    double ej1[18], ej2[18];
    if (!geom.jets(s1, e_uv1, 2, ej1, ws) || !geom.jets(s2, e_uv2, 2, ej2, ws)) return false;
    concave_curvature_point(ej1, options.sign1, k1_edge);
    concave_curvature_point(ej2, options.sign2, k2_edge);
    SurfaceDifferential ed1{}, ed2{};
    if (!surface_differential(ej1, ed1) || !surface_differential(ej2, ed2)) return false;
    double n1e[3], n2e[3];
    for (int c = 0; c < 3; ++c) {
      n1e[c] = static_cast<double>(options.sign1) * ed1.normal[c];
      n2e[c] = static_cast<double>(options.sign2) * ed2.normal[c];
    }
    const double cdot = dot3(n1e, n2e);
    if (1.0 + cdot <= 1e-8) return false;
    const double scale = R / (1.0 + cdot);
    double p1_est[3], p2_est[3];
    for (int c = 0; c < 3; ++c) {
      const double dc = scale * (n1e[c] + n2e[c]);
      p1_est[c] = gs.p[c] + dc - R * n1e[c];
      p2_est[c] = gs.p[c] + dc - R * n2e[c];
    }
    double u1_try[2] = {e_uv1[0], e_uv1[1]};
    double u2_try[2] = {e_uv2[0], e_uv2[1]};
    if (!project_point_to_surface(geom, s1, dom1, p1_est, u1_try, u1_try, ws) ||
        !project_point_to_surface(geom, s2, dom2, p2_est, u2_try, u2_try, ws)) {
      return false;
    }
    q_geo[0] = u1_try[0];
    q_geo[1] = u1_try[1];
    q_geo[2] = u2_try[0];
    q_geo[3] = u2_try[1];
    return true;
  };

  double q[4]{};
  bool solved = false;
  if (uv1_seed != nullptr && uv2_seed != nullptr && std::isfinite(uv1_seed[0]) &&
      std::isfinite(uv1_seed[1]) && std::isfinite(uv2_seed[0]) && std::isfinite(uv2_seed[1])) {
    q[0] = uv1_seed[0];
    q[1] = uv1_seed[1];
    q[2] = uv2_seed[0];
    q[3] = uv2_seed[1];
    // Pre-check seed curvature so concave R > R_curv fails cleanly as kCurvatureViolation.
    double sj1[18], sj2[18];
    if (geom.jets(s1, q, 2, sj1, ws) && geom.jets(s2, q + 2, 2, sj2, ws)) {
      double ks1 = 0.0, ks2 = 0.0;
      if (concave_curvature_point(sj1, options.sign1, ks1) &&
          concave_curvature_point(sj2, options.sign2, ks2)) {
        out.sample.kappa1_max = ks1;
        out.sample.kappa2_max = ks2;
        if (R * std::max(ks1, ks2) >= options.curvature_safety_factor) {
          reason = "rolling-ball radius exceeds surface curvature limit";
          return BlendStatus::kCurvatureViolation;
        }
      }
    }
    solved = polish_rb_4d_newton(geom, s1, s2, dom1, dom2, r1, r2, gs.p, gs.t_hat, q, ws);
  }
  if (!solved) {
    double q_geo[4]{};
    double k1_edge = 0.0, k2_edge = 0.0;
    const bool got_geo = make_geometric_seed(q_geo, k1_edge, k2_edge);
    if (got_geo) {
      out.sample.kappa1_max = k1_edge;
      out.sample.kappa2_max = k2_edge;
      if (R * std::max(k1_edge, k2_edge) >= options.curvature_safety_factor) {
        reason = "rolling-ball radius exceeds surface curvature limit";
        return BlendStatus::kCurvatureViolation;
      }
      for (int k = 0; k < 4; ++k) q[k] = q_geo[k];
      solved = polish_rb_4d_newton(geom, s1, s2, dom1, dom2, r1, r2, gs.p, gs.t_hat, q, ws);
    } else if (R * std::max(k1_edge, k2_edge) >= options.curvature_safety_factor) {
      out.sample.kappa1_max = k1_edge;
      out.sample.kappa2_max = k2_edge;
      reason = "rolling-ball radius exceeds surface curvature limit";
      return BlendStatus::kCurvatureViolation;
    }
  }
  if (!solved) {
    reason = "rolling-ball 5D contact solver failed to converge";
    return BlendStatus::kUnresolved;
  }

  // Krawczyk 5D certification!
  const bool kcert =
      certify_rb_5d_krawczyk(geom, s1, s2, dom1, dom2, r1, r2, gs.p, gs.t_hat, q, iv_ws);
  out.sample.krawczyk_certified = kcert;

  double j1[18], j2[18];
  if (!geom.jets(s1, q, 2, j1, ws) || !geom.jets(s2, q + 2, 2, j2, ws)) {
    reason = "failed to evaluate surface jets at solved rolling-ball contact";
    return BlendStatus::kUnresolved;
  }
  double n1[3], n1u[3], n1v[3], n2[3], n2u[3], n2v[3];
  if (!unit_normal_and_partials_point(j1, n1, n1u, n1v) ||
      !unit_normal_and_partials_point(j2, n2, n2u, n2v)) {
    reason = "degenerate surface normal at rolling-ball contact";
    return BlendStatus::kUnresolved;
  }
  double k1_max = 0.0, k2_max = 0.0;
  if (!concave_curvature_point(j1, options.sign1, k1_max) ||
      !concave_curvature_point(j2, options.sign2, k2_max)) {
    reason = "failed to compute principal curvatures at contact";
    return BlendStatus::kUnresolved;
  }
  out.sample.kappa1_max = k1_max;
  out.sample.kappa2_max = k2_max;
  if (R * std::max(k1_max, k2_max) >= options.curvature_safety_factor) {
    reason = "rolling-ball radius exceeds surface curvature limit";
    return BlendStatus::kCurvatureViolation;
  }

  out.sample.uv1[0] = q[0];
  out.sample.uv1[1] = q[1];
  out.sample.uv2[0] = q[2];
  out.sample.uv2[1] = q[3];
  for (int c = 0; c < 3; ++c) {
    out.sample.p1[c] = j1[c];
    out.sample.p2[c] = j2[c];
    out.sample.n1[c] = n1[c];
    out.sample.n2[c] = n2[c];
    out.sample.spine[c] = 0.5 * ((j1[c] + r1 * n1[c]) + (j2[c] + r2 * n2[c]));
  }

  // Exact implicit differentiation with respect to s:
  //   G[0..2] = (S1 + sign1*R(s)*N1) - (S2 + sign2*R(s)*N2) = 0
  //   G[3]    = (C(s) - E(s)) . E'(s) = 0
  // Solves J * dq/ds = -dG/ds to obtain exact C'(s) obeying C'(s).(sign_i*N_i) = R'(s).
  double f_un[4], jac_un[16];
  bool ok_un = false;
  eval_rb_4d_point(j1, j2, r1, r2, gs.p, gs.dp, f_un, jac_un, ok_un);
  if (!ok_un) {
    reason = "failed to build implicit differentiation Jacobian";
    return BlendStatus::kUnresolved;
  }
  const double s1_d = static_cast<double>(options.sign1);
  const double s2_d = static_cast<double>(options.sign2);
  double neg_dg_ds[4];
  double term3[3];
  const double c_minus_e[3] = {out.sample.spine[0] - gs.p[0], out.sample.spine[1] - gs.p[1],
                               out.sample.spine[2] - gs.p[2]};
  for (int c = 0; c < 3; ++c) {
    neg_dg_ds[c] = -dR * (s1_d * n1[c] - s2_d * n2[c]);
    term3[c] = s1_d * dR * n1[c] - gs.dp[c];
  }
  neg_dg_ds[3] = -(dot3(term3, gs.dp) + dot3(c_minus_e, gs.d2p));

  double dq_ds[4]{};
  if (!solve_dense_linear(4, jac_un, neg_dg_ds, dq_ds)) {
    reason = "singular rolling-ball Jacobian along spine";
    return BlendStatus::kSelfIntersecting;
  }
  out.d_uv1[0] = dq_ds[0];
  out.d_uv1[1] = dq_ds[1];
  out.d_uv2[0] = dq_ds[2];
  out.d_uv2[1] = dq_ds[3];
  for (int c = 0; c < 3; ++c) {
    out.dp1[c] = j1[3 + c] * dq_ds[0] + j1[6 + c] * dq_ds[1];
    out.dp2[c] = j2[3 + c] * dq_ds[2] + j2[6 + c] * dq_ds[3];
    out.dspine[c] = out.dp1[c] + s1_d * dR * n1[c] + r1 * (n1u[c] * dq_ds[0] + n1v[c] * dq_ds[1]);
  }

  // Exact moving-sphere envelope (canal surface) characteristic circle:
  //   (X - C(s)) . C'(s) + R(s) * R'(s) = 0,  ||X - C(s)|| = R(s).
  // Regularity requires |R'(s)| < ||C'(s)||.
  const double speed_c = norm3(out.dspine);
  if (!(speed_c > 1e-12) || !std::isfinite(speed_c)) {
    reason = "degenerate zero-speed spine curve";
    return BlendStatus::kSelfIntersecting;
  }
  if (std::fabs(dR) >= options.curvature_safety_factor * speed_c) {
    reason = "variable-radius rate |R'(s)| exceeds spine speed ||C'(s)|| (nested spheres)";
    return BlendStatus::kSelfIntersecting;
  }
  double t_c[3];
  for (int c = 0; c < 3; ++c) t_c[c] = out.dspine[c] / speed_c;
  const double d_shift = -(R * dR) / speed_c;
  const double rho_sq = R * R - d_shift * d_shift;
  if (!(rho_sq > 0.0)) {
    reason = "characteristic circle collapsed";
    return BlendStatus::kSelfIntersecting;
  }
  const double rho = std::sqrt(rho_sq);
  double center_m[3], r1_vec[3], r2_vec[3], e1[3], e2[3];
  for (int c = 0; c < 3; ++c) {
    center_m[c] = out.sample.spine[c] + d_shift * t_c[c];
    r1_vec[c] = out.sample.p1[c] - center_m[c];
    r2_vec[c] = out.sample.p2[c] - center_m[c];
    e1[c] = r1_vec[c] / rho;
    e2[c] = r2_vec[c] / rho;
  }
  const double cos_theta = std::clamp(dot3(e1, e2), -1.0, 1.0);
  if (1.0 + cos_theta <= 1e-10) {
    reason = "antiparallel contact normals (degenerate 180-degree cross-section)";
    return BlendStatus::kUnresolved;
  }
  const double w1 = std::sqrt(0.5 * (1.0 + cos_theta));
  double q_int[3];
  for (int c = 0; c < 3; ++c) {
    q_int[c] = center_m[c] + (r1_vec[c] + r2_vec[c]) / (1.0 + cos_theta);
  }

  if (options.profile == BlendProfileKind::kCircularG1) {
    out.num_u = 3;
    for (int c = 0; c < 3; ++c) {
      out.cross_pts[0][c] = out.sample.p1[c];
      out.cross_pts[1][c] = q_int[c];
      out.cross_pts[2][c] = out.sample.p2[c];
    }
    out.cross_w[0] = 1.0;
    out.cross_w[1] = w1;
    out.cross_w[2] = 1.0;
  } else {
    // Exact G2 quintic Hermite cross-section (degree 5, 6 control points, unit weights):
    //   Q0 = P1, Q1 = P1 + a*t1, Q2 = P1 + 2a*t1 + (alpha^2 * kappa_n1 / 20) * (sign1*N1),
    //   Q3 = P2 - 2a*t2 + (alpha^2 * kappa_n2 / 20) * (sign2*N2), Q4 = P2 - a*t2, Q5 = P2,
    //   with alpha = 5*a so B''(0) = alpha^2 * kappa_n1 * (sign1*N1) exactly!
    double t1_raw[3], t2_raw[3], t1_hat[3], t2_hat[3];
    for (int c = 0; c < 3; ++c) {
      t1_raw[c] = q_int[c] - out.sample.p1[c];
      t2_raw[c] = out.sample.p2[c] - q_int[c];
    }
    const double leg = norm3(t1_raw);
    if (!(leg > 1e-12) || !normalize3(t1_raw, t1_hat) || !normalize3(t2_raw, t2_hat)) {
      reason = "degenerate cross-section tangent leg";
      return BlendStatus::kUnresolved;
    }
    const double theta = std::acos(cos_theta);
    const double leg_eff = std::min(leg, 0.75 * rho * theta);
    const double a_step = leg_eff / 3.0;
    const double b_step = 2.0 * a_step;
    const double alpha = 5.0 * a_step;

    double kn1 = 0.0, kn2 = 0.0;
    if (!normal_curvature_in_dir_point(j1, options.sign1, t1_hat, kn1) ||
        !normal_curvature_in_dir_point(j2, options.sign2, t2_hat, kn2)) {
      reason = "failed to compute normal curvature for G2 quintic cross-section";
      return BlendStatus::kUnresolved;
    }
    out.kappa_n1 = kn1;
    out.kappa_n2 = kn2;
    const double n_off1 = (alpha * alpha * kn1) / 20.0;
    const double n_off2 = (alpha * alpha * kn2) / 20.0;

    out.num_u = 6;
    for (int c = 0; c < 3; ++c) {
      out.cross_pts[0][c] = out.sample.p1[c];
      out.cross_pts[1][c] = out.sample.p1[c] + a_step * t1_hat[c];
      out.cross_pts[2][c] = out.sample.p1[c] + b_step * t1_hat[c] + n_off1 * (s1_d * n1[c]);
      out.cross_pts[3][c] = out.sample.p2[c] - b_step * t2_hat[c] + n_off2 * (s2_d * n2[c]);
      out.cross_pts[4][c] = out.sample.p2[c] - a_step * t2_hat[c];
      out.cross_pts[5][c] = out.sample.p2[c];
    }
    for (int i = 0; i < 6; ++i) out.cross_w[i] = 1.0;
  }

  return BlendStatus::kCertified;
}

// -------------------------------------------- global cubic B-spline lofting

bool factor_lu_partial_pivot(int32_t n, std::vector<double>& a, std::vector<int32_t>& perm) {
  perm.resize(static_cast<std::size_t>(n));
  for (int32_t i = 0; i < n; ++i) perm[static_cast<std::size_t>(i)] = i;
  const std::size_t un = static_cast<std::size_t>(n);
  for (int32_t col = 0; col < n; ++col) {
    int32_t pivot = col;
    double best = std::fabs(a[static_cast<std::size_t>(col) * un + static_cast<std::size_t>(col)]);
    for (int32_t row = col + 1; row < n; ++row) {
      const double v =
          std::fabs(a[static_cast<std::size_t>(row) * un + static_cast<std::size_t>(col)]);
      if (v > best) {
        best = v;
        pivot = row;
      }
    }
    if (!(best > 0.0) || !std::isfinite(best)) return false;
    if (pivot != col) {
      std::swap(perm[static_cast<std::size_t>(col)], perm[static_cast<std::size_t>(pivot)]);
      for (int32_t j = 0; j < n; ++j) {
        std::swap(a[static_cast<std::size_t>(col) * un + static_cast<std::size_t>(j)],
                  a[static_cast<std::size_t>(pivot) * un + static_cast<std::size_t>(j)]);
      }
    }
    const double diag = a[static_cast<std::size_t>(col) * un + static_cast<std::size_t>(col)];
    for (int32_t row = col + 1; row < n; ++row) {
      const double f =
          a[static_cast<std::size_t>(row) * un + static_cast<std::size_t>(col)] / diag;
      a[static_cast<std::size_t>(row) * un + static_cast<std::size_t>(col)] = f;
      for (int32_t j = col + 1; j < n; ++j) {
        a[static_cast<std::size_t>(row) * un + static_cast<std::size_t>(j)] -=
            f * a[static_cast<std::size_t>(col) * un + static_cast<std::size_t>(j)];
      }
    }
  }
  return true;
}

bool solve_lu(int32_t n, const std::vector<double>& lu, const std::vector<int32_t>& perm,
              const std::vector<double>& rhs, std::vector<double>& x) {
  const std::size_t un = static_cast<std::size_t>(n);
  x.resize(un);
  for (int32_t i = 0; i < n; ++i) {
    double sum = rhs[static_cast<std::size_t>(perm[static_cast<std::size_t>(i)])];
    for (int32_t j = 0; j < i; ++j) {
      sum -= lu[static_cast<std::size_t>(i) * un + static_cast<std::size_t>(j)] *
             x[static_cast<std::size_t>(j)];
    }
    x[static_cast<std::size_t>(i)] = sum;
  }
  for (int32_t i = n - 1; i >= 0; --i) {
    double sum = x[static_cast<std::size_t>(i)];
    for (int32_t j = i + 1; j < n; ++j) {
      sum -= lu[static_cast<std::size_t>(i) * un + static_cast<std::size_t>(j)] *
             x[static_cast<std::size_t>(j)];
    }
    const double diag = lu[static_cast<std::size_t>(i) * un + static_cast<std::size_t>(i)];
    x[static_cast<std::size_t>(i)] = sum / diag;
    if (!std::isfinite(x[static_cast<std::size_t>(i)])) return false;
  }
  return true;
}

bool fit_bspline_ribbon_and_rails(const std::vector<SolvedStation>& stations,
                                  BlendProfileKind profile, BlendSurfacePatchData& ribbon,
                                  BlendRailCurveData& rail1, BlendRailCurveData& rail2,
                                  BlendRailCurveData& spine) {
  const int32_t m = static_cast<int32_t>(stations.size());
  if (m < 4) return false;
  const int32_t v_deg = 3;
  const int32_t num_u = stations[0].num_u;
  int32_t u_deg = 2;
  if (profile == BlendProfileKind::kQuinticG2) {
    u_deg = 5;
  } else if (is_chamfer_profile(profile)) {
    u_deg = 1;
  }
  if (num_u != u_deg + 1) return false;

  // Build clamped averaged cubic knot vector V (The NURBS Book, eq. 9.8).
  std::vector<double> v_knots(static_cast<std::size_t>(m + v_deg + 1), 0.0);
  for (int32_t i = 0; i <= v_deg; ++i) v_knots[static_cast<std::size_t>(i)] = 0.0;
  for (int32_t j = 1; j <= m - v_deg - 1; ++j) {
    double avg = 0.0;
    for (int32_t i = j; i < j + v_deg; ++i) avg += stations[static_cast<std::size_t>(i)].sample.s;
    v_knots[static_cast<std::size_t>(j + v_deg)] = avg / static_cast<double>(v_deg);
  }
  for (int32_t i = m; i <= m + v_deg; ++i) v_knots[static_cast<std::size_t>(i)] = 1.0;

  // Build collocation matrix A[k][j] = N_{j,3}(s_k) and factor once.
  const std::size_t um = static_cast<std::size_t>(m);
  std::vector<double> mat(um * um, 0.0);
  for (int32_t k = 0; k < m; ++k) {
    const double s_k = stations[static_cast<std::size_t>(k)].sample.s;
    const int span = find_knot_span(v_knots.data(), v_deg, m, s_k);
    double ders[3][kMaxSplineDegree + 1];
    bspline_basis_ders(v_knots.data(), span, v_deg, s_k, 0, ders);
    for (int j = 0; j <= v_deg; ++j) {
      const int col = span - v_deg + j;
      mat[static_cast<std::size_t>(k) * um + static_cast<std::size_t>(col)] = ders[0][j];
    }
  }
  std::vector<int32_t> perm;
  if (!factor_lu_partial_pivot(m, mat, perm)) return false;

  // Build into temporaries and commit atomically so mid-fit failure never corrupts caller state.
  BlendSurfacePatchData tmp_ribbon{};
  tmp_ribbon.u_degree = u_deg;
  tmp_ribbon.v_degree = v_deg;
  tmp_ribbon.num_u = num_u;
  tmp_ribbon.num_v = m;
  tmp_ribbon.u_knots.assign(static_cast<std::size_t>(num_u + u_deg + 1), 0.0);
  for (int32_t i = num_u; i < num_u + u_deg + 1; ++i) {
    tmp_ribbon.u_knots[static_cast<std::size_t>(i)] = 1.0;
  }
  tmp_ribbon.v_knots = v_knots;
  tmp_ribbon.control_points.assign(static_cast<std::size_t>(num_u * m * 3), 0.0);
  tmp_ribbon.weights.assign(static_cast<std::size_t>(num_u * m), 1.0);

  std::vector<double> rhs(um), sol(um);
  for (int32_t ui = 0; ui < num_u; ++ui) {
    bool unit_weights = true;
    for (int32_t k = 0; k < m; ++k) {
      if (stations[static_cast<std::size_t>(k)].cross_w[ui] != 1.0) {
        unit_weights = false;
        break;
      }
    }
    std::vector<double> w_ctrl(um, 1.0);
    if (!unit_weights) {
      for (int32_t k = 0; k < m; ++k) {
        rhs[static_cast<std::size_t>(k)] = stations[static_cast<std::size_t>(k)].cross_w[ui];
      }
      if (!solve_lu(m, mat, perm, rhs, w_ctrl)) return false;
      for (int32_t j = 0; j < m; ++j) {
        if (!(w_ctrl[static_cast<std::size_t>(j)] > 0.0)) return false;
      }
    }
    for (int32_t j = 0; j < m; ++j) {
      tmp_ribbon.weights[static_cast<std::size_t>(ui * m + j)] =
          w_ctrl[static_cast<std::size_t>(j)];
    }
    for (int c = 0; c < 3; ++c) {
      for (int32_t k = 0; k < m; ++k) {
        const auto& st = stations[static_cast<std::size_t>(k)];
        rhs[static_cast<std::size_t>(k)] = st.cross_w[ui] * st.cross_pts[ui][c];
      }
      if (!solve_lu(m, mat, perm, rhs, sol)) return false;
      for (int32_t j = 0; j < m; ++j) {
        const double w = w_ctrl[static_cast<std::size_t>(j)];
        tmp_ribbon.control_points[static_cast<std::size_t>((ui * m + j) * 3 + c)] =
            sol[static_cast<std::size_t>(j)] / w;
      }
    }
  }

  // Fit paired rails & spine curve using the exact same knot vector and LU factor.
  auto setup_rail = [&](BlendRailCurveData& curve, bool with_uv) {
    curve = BlendRailCurveData{};
    curve.degree = v_deg;
    curve.count = m;
    curve.knots = v_knots;
    curve.ctrl_3d.assign(static_cast<std::size_t>(m * 3), 0.0);
    if (with_uv) curve.ctrl_uv.assign(static_cast<std::size_t>(m * 2), 0.0);
  };
  BlendRailCurveData tmp_rail1{}, tmp_rail2{}, tmp_spine{};
  setup_rail(tmp_rail1, true);
  setup_rail(tmp_rail2, true);
  setup_rail(tmp_spine, false);

  // Copy exact boundary control points from ribbon rows 0 and num_u-1 (guaranteed bit-identical).
  for (int32_t j = 0; j < m; ++j) {
    for (int c = 0; c < 3; ++c) {
      tmp_rail1.ctrl_3d[static_cast<std::size_t>(j * 3 + c)] =
          tmp_ribbon.control_points[static_cast<std::size_t>(j * 3 + c)];
      tmp_rail2.ctrl_3d[static_cast<std::size_t>(j * 3 + c)] =
          tmp_ribbon.control_points[static_cast<std::size_t>(((num_u - 1) * m + j) * 3 + c)];
    }
  }
  for (int c = 0; c < 2; ++c) {
    for (int32_t k = 0; k < m; ++k) {
      rhs[static_cast<std::size_t>(k)] = stations[static_cast<std::size_t>(k)].sample.uv1[c];
    }
    if (!solve_lu(m, mat, perm, rhs, sol)) return false;
    for (int32_t j = 0; j < m; ++j) {
      tmp_rail1.ctrl_uv[static_cast<std::size_t>(j * 2 + c)] = sol[static_cast<std::size_t>(j)];
    }
    for (int32_t k = 0; k < m; ++k) {
      rhs[static_cast<std::size_t>(k)] = stations[static_cast<std::size_t>(k)].sample.uv2[c];
    }
    if (!solve_lu(m, mat, perm, rhs, sol)) return false;
    for (int32_t j = 0; j < m; ++j) {
      tmp_rail2.ctrl_uv[static_cast<std::size_t>(j * 2 + c)] = sol[static_cast<std::size_t>(j)];
    }
  }
  for (int c = 0; c < 3; ++c) {
    for (int32_t k = 0; k < m; ++k) {
      rhs[static_cast<std::size_t>(k)] = stations[static_cast<std::size_t>(k)].sample.spine[c];
    }
    if (!solve_lu(m, mat, perm, rhs, sol)) return false;
    for (int32_t j = 0; j < m; ++j) {
      tmp_spine.ctrl_3d[static_cast<std::size_t>(j * 3 + c)] = sol[static_cast<std::size_t>(j)];
    }
  }
  ribbon = std::move(tmp_ribbon);
  rail1 = std::move(tmp_rail1);
  rail2 = std::move(tmp_rail2);
  spine = std::move(tmp_spine);
  return true;
}

// ----------------------------------------- whole-domain interval certification

// Sound domain containment check: never shrinks an interval enclosure inward.
bool uv_box_within_domain(const SurfaceDomain& dom, const double uv_lo[2],
                          const double uv_hi[2]) noexcept {
  for (int k = 0; k < 2; ++k) {
    if (!std::isfinite(uv_lo[k]) || !std::isfinite(uv_hi[k]) || !(uv_lo[k] <= uv_hi[k])) {
      return false;
    }
    if (dom.spline_clamped[k]) {
      if (uv_lo[k] < dom.lo[k] || uv_hi[k] > dom.hi[k]) return false;
    }
  }
  return true;
}

int bspline_axis_smoothness_over_interval(const double* knots, int64_t deg, int64_t nctrl,
                                          double lo, double hi) noexcept {
  int order = 2;
  const double strict_lo = geometry::next_down(lo);
  const double strict_hi = geometry::next_up(hi);
  int64_t i = deg + 1;
  while (i < nctrl) {
    const double kv = knots[i];
    int64_t mult = 1;
    while (i + mult < nctrl && knots[i + mult] == kv) ++mult;
    if (kv > strict_lo && kv < strict_hi) {
      const int cont = static_cast<int>(std::max<int64_t>(0, deg - mult));
      order = std::min(order, cont);
    }
    i += mult;
  }
  return order;
}

int surface_smoothness_order(const CadGeometry& geom, int32_t surf_node, const double uv_lo[2],
                             const double uv_hi[2], int depth = 0) noexcept {
  if (depth > 16 || surf_node < 0 || surf_node >= geom.model().node_count) return 0;
  const Node& nd = geom.node(surf_node);
  switch (nd.kind) {
    case PHX_MC_CAD_NODE_TEMPLATE:
      return 2;
    case PHX_MC_CAD_NODE_BSPLINE_SURFACE: {
      if (nd.integer_count < 4) return 0;
      const int64_t p = nd.integers[0], q = nd.integers[1];
      const int64_t nu = nd.integers[2], nv = nd.integers[3];
      const double* uk = nd.reals;
      const double* vk = uk + nu + p + 1;
      const int su = bspline_axis_smoothness_over_interval(uk, p, nu, uv_lo[0], uv_hi[0]);
      const int sv = bspline_axis_smoothness_over_interval(vk, q, nv, uv_lo[1], uv_hi[1]);
      return std::min(su, sv);
    }
    case PHX_MC_CAD_NODE_TSPLINE_SURFACE: {
      const double u_lo = geometry::next_down(uv_lo[0]), u_hi = geometry::next_up(uv_hi[0]);
      const double v_lo = geometry::next_down(uv_lo[1]), v_hi = geometry::next_up(uv_hi[1]);
      for (double b : nd.u_breaks) {
        if (b > u_lo && b < u_hi) return 1;
      }
      for (double b : nd.v_breaks) {
        if (b > v_lo && b < v_hi) return 1;
      }
      return 2;
    }
    case PHX_MC_CAD_NODE_OFFSET_SURFACE: {
      if (nd.integer_count < 1) return 0;
      const int base = surface_smoothness_order(geom, static_cast<int32_t>(nd.integers[0]), uv_lo,
                                                uv_hi, depth + 1);
      return std::max(0, base - 1);
    }
    case PHX_MC_CAD_NODE_AFFINE: {
      if (nd.integer_count < 1) return 0;
      return surface_smoothness_order(geom, static_cast<int32_t>(nd.integers[0]), uv_lo, uv_hi,
                                      depth + 1);
    }
    default:
      // Conservative for compound/reparameterized/swept/ruled surfaces that may contain interior
      // spline knots: avoid unverified 2nd-order Taylor across unknown breakpoints.
      return 0;
  }
}

bool unit_normal_interval_only(const double* lo, const double* hi,
                               IntervalVector& unit_n) noexcept {
  const IntervalVector su = jet_iv(lo, hi, 1);
  const IntervalVector sv = jet_iv(lo, hi, 2);
  const IntervalVector m = cross(su, sv);
  const Interval m2 = add(add(interval_sq(m[0]), interval_sq(m[1])), interval_sq(m[2]));
  if (!(m2.lower > 0.0)) return false;
  Interval len;
  if (!interval_sqrt(m2, len) || !(len.lower > 0.0)) return false;
  for (int c = 0; c < 3; ++c) {
    if (!interval_div(m[c], len, unit_n[c])) return false;
  }
  return true;
}

struct RailCertMetrics {
  double pos_bound = std::numeric_limits<double>::infinity();
  double pos_mid_lo = 0.0;
  double g1_bound = std::numeric_limits<double>::infinity();
  double g1_mid_lo = 0.0;
  double g2_bound = 0.0;
  double rk_bound = 0.0;
  bool curvature_violated = false;
  bool curvature_confirmed_at_mid = false;
  double curvature_fail_s = 0.0;
  bool ok = false;
};

// Computes certified outward-rounded bounds on position gap, G1 angle, G2 curvature, and
// R(v)*kappa_concave over [va, vb] for one rail (u_rail = 0 or 1).
bool eval_rail_span_bounds_once(const CadGeometry& geom, int32_t surf_node,
                                const SurfaceDomain& dom, int8_t surf_sign, double u_rail,
                                double ribbon_orient, const BlendOptions& options,
                                const BlendSurfacePatchData& ribbon, const BlendRailCurveData& rail,
                                double va, double vb, IntervalEvaluationWorkspace& iv_ws,
                                RailCertMetrics& out) {
  out = RailCertMetrics{};
  const double mid = interval_midpoint({va, vb});
  const double h = std::max(geometry::next_up(mid - va), geometry::next_up(vb - mid));
  const Interval delta{geometry::next_down(va - mid), geometry::next_up(vb - mid)};
  const Interval half_delta2{0.0, geometry::next_up(0.5 * geometry::next_up(h * h))};

  // 1. Evaluate rail UV curve over [va, vb] and at point-interval [mid, mid].
  double uv_lo[6], uv_hi[6], uvm_lo[6], uvm_hi[6];
  if (!eval_bspline_curve_interval(rail.knots, rail.degree, rail.count, 2, rail.ctrl_uv, va, vb, 2,
                                   uv_lo, uv_hi) ||
      !eval_bspline_curve_interval(rail.knots, rail.degree, rail.count, 2, rail.ctrl_uv, mid, mid,
                                   1, uvm_lo, uvm_hi)) {
    return false;
  }
  const double suv_lo[2] = {uv_lo[0], uv_lo[1]};
  const double suv_hi[2] = {uv_hi[0], uv_hi[1]};
  const double suvm_lo[2] = {uvm_lo[0], uvm_lo[1]};
  const double suvm_hi[2] = {uvm_hi[0], uvm_hi[1]};
  if (!uv_box_within_domain(dom, suv_lo, suv_hi) ||
      !uv_box_within_domain(dom, suvm_lo, suvm_hi)) {
    return false;
  }
  const int smooth = surface_smoothness_order(geom, surf_node, suv_lo, suv_hi);
  const int mid_smooth = surface_smoothness_order(geom, surf_node, suvm_lo, suvm_hi);

  // 2. Evaluate surface interval jets over [suv_lo, suv_hi] and [suvm_lo, suvm_hi].
  double s_lo[18], s_hi[18], sm_lo[18], sm_hi[18];
  if (!eval_surface_interval_jets_tight(geom, surf_node, suv_lo, suv_hi, 2, s_lo, s_hi, iv_ws) ||
      !eval_surface_interval_jets_tight(geom, surf_node, suvm_lo, suvm_hi, 2, sm_lo, sm_hi,
                                        iv_ws)) {
    return false;
  }

  // 3. Evaluate ribbon interval jets over [u_rail, u_rail] x [va, vb] and [mid, mid].
  double r_lo[18], r_hi[18], rm_lo[18], rm_hi[18];
  if (!eval_nurbs_surface_interval(ribbon, u_rail, u_rail, va, vb, 2, r_lo, r_hi) ||
      !eval_nurbs_surface_interval(ribbon, u_rail, u_rail, mid, mid, 2, rm_lo, rm_hi)) {
    return false;
  }

  // 4. Curvature limit R(v) * kappa_concave(S_i) and strict positivity of R(v) for rolling-ball.
  if (!is_chamfer_profile(options.profile)) {
    Interval r_iv, dr_iv, d2r_iv;
    if (!eval_radius_law_interval(options.radius_law, va, vb, r_iv, dr_iv, d2r_iv) ||
        !(r_iv.lower > 0.0)) {
      return false;
    }
    if (smooth < 1) {
      // Across a C0 surface crease, curvature is undefined / unbounded: refuse certification.
      return false;
    }
    double kappa_hi = 0.0;
    if (!concave_curvature_interval_upper(s_lo, s_hi, surf_sign, kappa_hi)) return false;
    out.rk_bound = geometry::next_up(r_iv.upper * kappa_hi);
    if (out.rk_bound >= options.curvature_safety_factor) {
      out.curvature_violated = true;
      out.curvature_fail_s = mid;
      double r_m = 0.0, dr_m = 0.0, d2r_m = 0.0;
      double sm_mid[18];
      for (int k = 0; k < 18; ++k) sm_mid[k] = 0.5 * (sm_lo[k] + sm_hi[k]);
      double k_mid = 0.0;
      if (options.radius_law.evaluate(mid, r_m, dr_m, d2r_m) && r_m > 0.0 &&
          concave_curvature_point(sm_mid, surf_sign, k_mid) &&
          r_m * k_mid >= options.curvature_safety_factor) {
        out.curvature_confirmed_at_mid = true;
      }
    }
  } else {
    out.rk_bound = 0.0;
  }

  // 5. Certified position gap bound on g(v) = R(u_rail, v) - S(uv(v)), gated by surface smoothness.
  const IntervalVector gm = iv_sub(jet_iv(rm_lo, rm_hi, 0), jet_iv(sm_lo, sm_hi, 0));
  const Interval u1{uv_lo[2], uv_hi[2]};
  const Interval v1{uv_lo[3], uv_hi[3]};
  IntervalVector g_box;
  if (smooth >= 2) {
    const Interval u1m{uvm_lo[2], uvm_hi[2]};
    const Interval v1m{uvm_lo[3], uvm_hi[3]};
    const IntervalVector dsm =
        iv_add(iv_scale(u1m, jet_iv(sm_lo, sm_hi, 1)), iv_scale(v1m, jet_iv(sm_lo, sm_hi, 2)));
    const IntervalVector dgm = iv_sub(jet_iv(rm_lo, rm_hi, 2), dsm);
    const Interval u2{uv_lo[4], uv_hi[4]};
    const Interval v2{uv_lo[5], uv_hi[5]};
    const IntervalVector d2s = iv_add(
        iv_add(iv_add(iv_scale(interval_sq(u1), jet_iv(s_lo, s_hi, 3)),
                      iv_scale(multiply(point(2.0), multiply(u1, v1)), jet_iv(s_lo, s_hi, 4))),
               iv_scale(interval_sq(v1), jet_iv(s_lo, s_hi, 5))),
        iv_add(iv_scale(u2, jet_iv(s_lo, s_hi, 1)), iv_scale(v2, jet_iv(s_lo, s_hi, 2))));
    const IntervalVector d2g = iv_sub(jet_iv(r_lo, r_hi, 5), d2s);
    for (int c = 0; c < 3; ++c) {
      g_box[c] = add(add(gm[c], multiply(dgm[c], delta)), multiply(d2g[c], half_delta2));
      if (!finite(g_box[c])) return false;
    }
  } else if (smooth == 1) {
    const IntervalVector ds_box =
        iv_add(iv_scale(u1, jet_iv(s_lo, s_hi, 1)), iv_scale(v1, jet_iv(s_lo, s_hi, 2)));
    const IntervalVector dg_box = iv_sub(jet_iv(r_lo, r_hi, 2), ds_box);
    for (int c = 0; c < 3; ++c) {
      g_box[c] = add(gm[c], multiply(dg_box[c], delta));
      if (!finite(g_box[c])) return false;
    }
  } else {
    g_box = iv_sub(jet_iv(r_lo, r_hi, 0), jet_iv(s_lo, s_hi, 0));
    for (int c = 0; c < 3; ++c) {
      if (!finite(g_box[c])) return false;
    }
  }
  out.pos_bound = norm_upper(g_box);
  out.pos_mid_lo = norm_lower(gm);

  // 6. Certified G1 normal-angle bound (non-chamfer profiles), gated by surface smoothness.
  if (!is_chamfer_profile(options.profile)) {
    const Interval ro_iv = point(ribbon_orient);
    const Interval ss_iv = point(static_cast<double>(surf_sign));
    IntervalVector diff_n;
    IntervalVector n_r;
    if (smooth >= 2) {
      IntervalVector nm_r, dnr_u_m, dnr_v_m, nm_s, dns_u_m, dns_v_m;
      IntervalVector dnr_u, dnr_v, n_s, dns_u, dns_v;
      if (!unit_normal_and_partials_interval(rm_lo, rm_hi, nm_r, dnr_u_m, dnr_v_m) ||
          !unit_normal_and_partials_interval(sm_lo, sm_hi, nm_s, dns_u_m, dns_v_m) ||
          !unit_normal_and_partials_interval(r_lo, r_hi, n_r, dnr_u, dnr_v) ||
          !unit_normal_and_partials_interval(s_lo, s_hi, n_s, dns_u, dns_v)) {
        return false;
      }
      const IntervalVector nr_m = iv_scale(ro_iv, nm_r);
      const IntervalVector ns_m = iv_scale(ss_iv, nm_s);
      const IntervalVector dnr_dv = iv_scale(ro_iv, dnr_v);
      const IntervalVector dns_dv =
          iv_scale(ss_iv, iv_add(iv_scale(u1, dns_u), iv_scale(v1, dns_v)));
      const IntervalVector dm = iv_sub(nr_m, ns_m);
      const IntervalVector dd = iv_sub(dnr_dv, dns_dv);
      for (int c = 0; c < 3; ++c) {
        diff_n[c] = add(dm[c], multiply(dd[c], delta));
        if (!finite(diff_n[c])) return false;
      }
      out.g1_mid_lo = norm_lower(dm);
    } else {
      // C1 (non-C2) or C0 surface: normal derivatives are discontinuous; use 0th-order direct
      // normal-vector enclosure over the span (no MVT across non-C2 knots).
      IntervalVector n_s, nm_r, nm_s;
      if (!unit_normal_interval_only(r_lo, r_hi, n_r) ||
          !unit_normal_interval_only(s_lo, s_hi, n_s)) {
        return false;
      }
      diff_n = iv_sub(iv_scale(ro_iv, n_r), iv_scale(ss_iv, n_s));
      for (int c = 0; c < 3; ++c) {
        if (!finite(diff_n[c])) return false;
      }
      if (mid_smooth >= 1 && unit_normal_interval_only(rm_lo, rm_hi, nm_r) &&
          unit_normal_interval_only(sm_lo, sm_hi, nm_s)) {
        out.g1_mid_lo = norm_lower(iv_sub(iv_scale(ro_iv, nm_r), iv_scale(ss_iv, nm_s)));
      }
    }
    const double chord_hi = norm_upper(diff_n);
    if (chord_hi >= 2.0) {
      out.g1_bound = remesh::kPiUpper;
    } else {
      const double half_chord = std::min(1.0, geometry::next_up(0.5 * chord_hi));
      out.g1_bound = geometry::next_up(2.0 * asin_upper(half_chord));
    }

    // 7. Certified G2 normal-curvature bound along cross-section tangent direction R_u.
    if (options.profile == BlendProfileKind::kQuinticG2) {
      if (smooth < 2) return false;
      const IntervalVector ru = jet_iv(r_lo, r_hi, 1);
      const IntervalVector ruu = jet_iv(r_lo, r_hi, 3);
      const Interval ru2 = add(add(interval_sq(ru[0]), interval_sq(ru[1])), interval_sq(ru[2]));
      if (!(ru2.lower > 0.0)) return false;
      const IntervalVector nr_oriented = iv_scale(ro_iv, n_r);
      Interval k_rib;
      if (!interval_div(dot(ruu, nr_oriented), ru2, k_rib)) return false;
      Interval k_surf;
      if (!normal_curvature_in_dir_interval(s_lo, s_hi, surf_sign, ru, k_surf)) return false;
      out.g2_bound = magnitude(subtract(k_rib, k_surf));
    } else {
      out.g2_bound = 0.0;
    }
  } else {
    out.g1_bound = 0.0;
    out.g2_bound = 0.0;
  }

  out.ok = true;
  return true;
}

RailCertMetrics certify_rail_span_recursive(const CadGeometry& geom, int32_t surf_node,
                                            const SurfaceDomain& dom, int8_t surf_sign,
                                            double u_rail, double ribbon_orient,
                                            const BlendOptions& options,
                                            const BlendSurfacePatchData& ribbon,
                                            const BlendRailCurveData& rail, double va, double vb,
                                            int depth, IntervalEvaluationWorkspace& iv_ws) {
  RailCertMetrics cur{};
  const bool ok = eval_rail_span_bounds_once(geom, surf_node, dom, surf_sign, u_rail, ribbon_orient,
                                             options, ribbon, rail, va, vb, iv_ws, cur);
  // Certified midpoint lower-bound early exit: if the true error at `mid` already exceeds
  // tolerance (or curvature violation is confirmed at `mid`), no sub-span bisection can pass.
  if (ok) {
    if (cur.curvature_confirmed_at_mid) return cur;
    if (cur.pos_mid_lo > options.position_tolerance) return cur;
    if (!is_chamfer_profile(options.profile) && cur.g1_mid_lo > options.angular_tolerance) {
      return cur;
    }
  }
  const bool g2_needs_refine =
      (options.profile == BlendProfileKind::kQuinticG2 && cur.g2_bound > 2e-4);
  const bool needs_refine =
      !ok || cur.curvature_violated || cur.pos_bound > options.position_tolerance ||
      (!is_chamfer_profile(options.profile) && cur.g1_bound > options.angular_tolerance) ||
      g2_needs_refine;
  if (!needs_refine || depth >= 7 || (vb - va) <= 1e-9) {
    return cur;
  }
  const double mid = interval_midpoint({va, vb});
  const RailCertMetrics left = certify_rail_span_recursive(
      geom, surf_node, dom, surf_sign, u_rail, ribbon_orient, options, ribbon, rail, va, mid,
      depth + 1, iv_ws);
  const RailCertMetrics right = certify_rail_span_recursive(
      geom, surf_node, dom, surf_sign, u_rail, ribbon_orient, options, ribbon, rail, mid, vb,
      depth + 1, iv_ws);
  RailCertMetrics merged{};
  merged.ok = left.ok && right.ok;
  merged.pos_bound = std::max(left.pos_bound, right.pos_bound);
  merged.g1_bound = std::max(left.g1_bound, right.g1_bound);
  merged.g2_bound = std::max(left.g2_bound, right.g2_bound);
  merged.rk_bound = std::max(left.rk_bound, right.rk_bound);
  if (left.curvature_violated) {
    merged.curvature_violated = true;
    merged.curvature_fail_s = left.curvature_fail_s;
  } else if (right.curvature_violated) {
    merged.curvature_violated = true;
    merged.curvature_fail_s = right.curvature_fail_s;
  }
  return merged;
}

// Local injectivity proof on a convex parameter box [u_lo, u_hi] x [v_lo, v_hi]:
// Projects onto the midpoint tangent plane (ea, eb); if 0 is excluded from the
// 2x2 interval determinant det([ea.Ru, ea.Rv; eb.Ru, eb.Rv]), then by the Mean Value
// Theorem the map is strictly injective on the entire box.
bool box_is_certified_injective(const BlendSurfacePatchData& ribbon, double u_lo, double u_hi,
                                double v_lo, double v_hi, double& jac_lo_out) noexcept {
  const double um = interval_midpoint({u_lo, u_hi});
  const double vm = interval_midpoint({v_lo, v_hi});
  double mjet[9];
  if (!evaluate_blend_surface(ribbon, um, vm, 1, mjet)) return false;
  double n_mid[3], ea[3], eb[3];
  cross3(mjet + 3, mjet + 6, n_mid);
  if (!normalize3(n_mid, n_mid) || !normalize3(mjet + 3, ea)) return false;
  cross3(n_mid, ea, eb);
  if (!normalize3(eb, eb)) return false;

  double r_lo[9], r_hi[9];
  if (!eval_nurbs_surface_interval(ribbon, u_lo, u_hi, v_lo, v_hi, 1, r_lo, r_hi)) return false;
  const IntervalVector ru = jet_iv(r_lo, r_hi, 1);
  const IntervalVector rv = jet_iv(r_lo, r_hi, 2);
  const IntervalVector jac_v = cross(ru, rv);
  jac_lo_out = norm_lower(jac_v);
  if (!(jac_lo_out > 0.0)) return false;

  const IntervalVector ea_iv = {point(ea[0]), point(ea[1]), point(ea[2])};
  const IntervalVector eb_iv = {point(eb[0]), point(eb[1]), point(eb[2])};
  const Interval a00 = dot(ea_iv, ru);
  const Interval a01 = dot(ea_iv, rv);
  const Interval a10 = dot(eb_iv, ru);
  const Interval a11 = dot(eb_iv, rv);
  const Interval det = subtract(multiply(a00, a11), multiply(a01, a10));
  return finite(det) && !interval_contains_zero(det);
}

bool certify_tile_regular_and_injective(const BlendSurfacePatchData& ribbon, double u_lo,
                                        double u_hi, double v_lo, double v_hi, int depth,
                                        double& min_jac_lo) noexcept {
  double jac_lo = 0.0;
  if (box_is_certified_injective(ribbon, u_lo, u_hi, v_lo, v_hi, jac_lo)) {
    min_jac_lo = jac_lo;
    return true;
  }
  if (depth >= 5) {
    min_jac_lo = jac_lo;
    return false;
  }
  const bool split_u = (u_hi - u_lo) >= (v_hi - v_lo);
  double jl = 0.0, jr = 0.0;
  bool ok_l = false, ok_r = false;
  if (split_u) {
    const double um = interval_midpoint({u_lo, u_hi});
    ok_l = certify_tile_regular_and_injective(ribbon, u_lo, um, v_lo, v_hi, depth + 1, jl);
    ok_r = certify_tile_regular_and_injective(ribbon, um, u_hi, v_lo, v_hi, depth + 1, jr);
  } else {
    const double vm = interval_midpoint({v_lo, v_hi});
    ok_l = certify_tile_regular_and_injective(ribbon, u_lo, u_hi, v_lo, vm, depth + 1, jl);
    ok_r = certify_tile_regular_and_injective(ribbon, u_lo, u_hi, vm, v_hi, depth + 1, jr);
  }
  min_jac_lo = std::min(jl, jr);
  return ok_l && ok_r;
}

bool aabb_disjoint_3d(const double a_lo[3], const double a_hi[3], const double b_lo[3],
                      const double b_hi[3]) noexcept {
  for (int c = 0; c < 3; ++c) {
    if (a_hi[c] < b_lo[c] || b_hi[c] < a_lo[c]) return true;
  }
  return false;
}

bool tiles_disjoint_recursive(const BlendSurfacePatchData& ribbon, double ua0, double ua1,
                              double va0, double va1, double ub0, double ub1, double vb0,
                              double vb1, int depth) noexcept {
  double alo[3], ahi[3], blo[3], bhi[3];
  if (!eval_nurbs_surface_interval(ribbon, ua0, ua1, va0, va1, 0, alo, ahi) ||
      !eval_nurbs_surface_interval(ribbon, ub0, ub1, vb0, vb1, 0, blo, bhi)) {
    return false;
  }
  if (aabb_disjoint_3d(alo, ahi, blo, bhi)) return true;
  // Univalence over the convex parameter hull proves R(A) and R(B) cannot meet at distinct
  // parameter points (holds whether or not A and B touch in parameter space).
  {
    double dummy_jac = 0.0;
    if (box_is_certified_injective(ribbon, std::min(ua0, ub0), std::max(ua1, ub1),
                                   std::min(va0, vb0), std::max(va1, vb1), dummy_jac)) {
      return true;
    }
  }
  // Centered-form oriented separating-plane check along the midpoint displacement vector:
  // eliminates diagonal AABB false overlaps on oblique cylinders and curved ribbons.
  const bool param_touch = !(ua1 < ub0 || ub1 < ua0 || va1 < vb0 || vb1 < va0);
  if (!param_touch) {
    const double uma = interval_midpoint({ua0, ua1});
    const double vma = interval_midpoint({va0, va1});
    const double umb = interval_midpoint({ub0, ub1});
    const double vmb = interval_midpoint({vb0, vb1});
    double pa[3], pb[3], ja_lo[9], ja_hi[9], jb_lo[9], jb_hi[9];
    if (evaluate_blend_surface(ribbon, uma, vma, 0, pa) &&
        evaluate_blend_surface(ribbon, umb, vmb, 0, pb) &&
        eval_nurbs_surface_interval(ribbon, ua0, ua1, va0, va1, 1, ja_lo, ja_hi) &&
        eval_nurbs_surface_interval(ribbon, ub0, ub1, vb0, vb1, 1, jb_lo, jb_hi)) {
      double dir[3] = {pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]};
      if (normalize3(dir, dir)) {
        const IntervalVector d_iv = {point(dir[0]), point(dir[1]), point(dir[2])};
        double pa_lo[3], pa_hi[3], pb_lo[3], pb_hi[3];
        if (eval_nurbs_surface_interval(ribbon, uma, uma, vma, vma, 0, pa_lo, pa_hi) &&
            eval_nurbs_surface_interval(ribbon, umb, umb, vmb, vmb, 0, pb_lo, pb_hi)) {
          const IntervalVector ma = jet_iv(pa_lo, pa_hi, 0);
          const IntervalVector mb = jet_iv(pb_lo, pb_hi, 0);
          const Interval dua = subtract(Interval{ua0, ua1}, point(uma));
          const Interval dva = subtract(Interval{va0, va1}, point(vma));
          const Interval dub = subtract(Interval{ub0, ub1}, point(umb));
          const Interval dvb = subtract(Interval{vb0, vb1}, point(vmb));
          const Interval proj_a =
              add(dot(d_iv, ma), add(multiply(dot(d_iv, jet_iv(ja_lo, ja_hi, 1)), dua),
                                     multiply(dot(d_iv, jet_iv(ja_lo, ja_hi, 2)), dva)));
          const Interval proj_b =
              add(dot(d_iv, mb), add(multiply(dot(d_iv, jet_iv(jb_lo, jb_hi, 1)), dub),
                                     multiply(dot(d_iv, jet_iv(jb_lo, jb_hi, 2)), dvb)));
          if (finite(proj_a) && finite(proj_b) &&
              (proj_a.upper < proj_b.lower || proj_b.upper < proj_a.lower)) {
            return true;
          }
        }
      }
    }
  }
  if (depth >= 6) return false;
  // Split the wider box along its longer parameter axis.
  const double da = std::max(ua1 - ua0, va1 - va0);
  const double db = std::max(ub1 - ub0, vb1 - vb0);
  if (da >= db) {
    if (ua1 - ua0 >= va1 - va0) {
      const double um = interval_midpoint({ua0, ua1});
      return tiles_disjoint_recursive(ribbon, ua0, um, va0, va1, ub0, ub1, vb0, vb1, depth + 1) &&
             tiles_disjoint_recursive(ribbon, um, ua1, va0, va1, ub0, ub1, vb0, vb1, depth + 1);
    }
    const double vm = interval_midpoint({va0, va1});
    return tiles_disjoint_recursive(ribbon, ua0, ua1, va0, vm, ub0, ub1, vb0, vb1, depth + 1) &&
           tiles_disjoint_recursive(ribbon, ua0, ua1, vm, va1, ub0, ub1, vb0, vb1, depth + 1);
  }
  if (ub1 - ub0 >= vb1 - vb0) {
    const double um = interval_midpoint({ub0, ub1});
    return tiles_disjoint_recursive(ribbon, ua0, ua1, va0, va1, ub0, um, vb0, vb1, depth + 1) &&
           tiles_disjoint_recursive(ribbon, ua0, ua1, va0, va1, um, ub1, vb0, vb1, depth + 1);
  }
  const double vm = interval_midpoint({vb0, vb1});
  return tiles_disjoint_recursive(ribbon, ua0, ua1, va0, va1, ub0, ub1, vb0, vm, depth + 1) &&
         tiles_disjoint_recursive(ribbon, ua0, ua1, va0, va1, ub0, ub1, vm, vb1, depth + 1);
}

struct FullCertSummary {
  double pos_bound = std::numeric_limits<double>::infinity();
  double g1_bound = std::numeric_limits<double>::infinity();
  double g2_bound = 0.0;
  double max_rk = 0.0;
  double min_jac_lo = 0.0;
  bool regularity_ok = false;
  bool non_self_intersecting = false;
  bool curvature_violated = false;
  double curvature_fail_s = 0.0;
  bool rail_eval_ok = false;
  std::vector<double> bad_span_midpoints;
};

FullCertSummary certify_whole_ribbon_parallel(const CadGeometry& geom, int32_t s1, int32_t s2,
                                              const SurfaceDomain& dom1, const SurfaceDomain& dom2,
                                              const BlendOptions& options, const CoeffSpan& coeffs,
                                              const BlendSurfacePatchData& ribbon,
                                              const BlendRailCurveData& rail1,
                                              const BlendRailCurveData& rail2) {
  FullCertSummary summary{};
  const uint32_t workers = std::max<uint32_t>(1u, options.parallelism);

  // Determine consistent ribbon orientation sign relative to sign1 * N1 at (u = 0, v = 0.5).
  double ribbon_orient = 1.0;
  {
    EvaluationWorkspace ws;
    double rjet[9], uv1m[2], s1jet[18];
    if (evaluate_blend_surface(ribbon, 0.0, 0.5, 1, rjet) &&
        evaluate_blend_rail_uv(rail1, 0.5, 0, uv1m) && geom.jets(s1, uv1m, 2, s1jet, ws)) {
      double rn[3];
      cross3(rjet + 3, rjet + 6, rn);
      SurfaceDifferential sd{};
      if (surface_differential(s1jet, sd)) {
        const double align =
            static_cast<double>(options.sign1) * dot3(rn, sd.normal);
        ribbon_orient = (align >= 0.0) ? 1.0 : -1.0;
      }
    }
  }

  // Collect distinct v-knot breakpoints plus crossings of non-C2 surface knots, and split each
  // span into 2 base certification spans.
  std::vector<double> v_breaks;
  v_breaks.reserve(ribbon.v_knots.size() + 16);
  for (double kv : ribbon.v_knots) {
    if (v_breaks.empty() || kv > v_breaks.back()) v_breaks.push_back(kv);
  }
  auto add_surface_non_c2_crossings = [&](int32_t surf_node, const BlendRailCurveData& rail) {
    std::vector<double> bad_u, bad_v;
    auto collect_bad = [&](auto&& self, int32_t node_idx, int depth) -> void {
      if (depth > 16 || node_idx < 0 || node_idx >= geom.model().node_count) return;
      const Node& nd = geom.node(node_idx);
      if (nd.kind == PHX_MC_CAD_NODE_BSPLINE_SURFACE && nd.integer_count >= 4) {
        const int64_t p = nd.integers[0], q = nd.integers[1];
        const int64_t nu = nd.integers[2], nv = nd.integers[3];
        const double* uk = nd.reals;
        const double* vk = uk + nu + p + 1;
        auto scan = [](const double* kn, int64_t deg, int64_t nctrl, std::vector<double>& dst) {
          int64_t i = deg + 1;
          while (i < nctrl) {
            const double val = kn[i];
            int64_t mult = 1;
            while (i + mult < nctrl && kn[i + mult] == val) ++mult;
            if (deg - mult < 2) dst.push_back(val);
            i += mult;
          }
        };
        scan(uk, p, nu, bad_u);
        scan(vk, q, nv, bad_v);
      } else if (nd.kind == PHX_MC_CAD_NODE_TSPLINE_SURFACE) {
        for (std::size_t i = 1; i + 1 < nd.u_breaks.size(); ++i) bad_u.push_back(nd.u_breaks[i]);
        for (std::size_t i = 1; i + 1 < nd.v_breaks.size(); ++i) bad_v.push_back(nd.v_breaks[i]);
      } else if ((nd.kind == PHX_MC_CAD_NODE_OFFSET_SURFACE ||
                  nd.kind == PHX_MC_CAD_NODE_AFFINE) &&
                 nd.integer_count >= 1) {
        self(self, static_cast<int32_t>(nd.integers[0]), depth + 1);
      }
    };
    collect_bad(collect_bad, surf_node, 0);
    if (bad_u.empty() && bad_v.empty()) return;
    const std::size_t n_base = v_breaks.size();
    auto find_crossings = [&](int axis, const std::vector<double>& targets) {
      for (double target : targets) {
        for (std::size_t i = 0; i + 1 < n_base; ++i) {
          double a = v_breaks[i], b = v_breaks[i + 1];
          double uva[2], uvb[2];
          if (!evaluate_blend_rail_uv(rail, a, 0, uva) || !evaluate_blend_rail_uv(rail, b, 0, uvb)) {
            continue;
          }
          double fa = uva[axis] - target, fb = uvb[axis] - target;
          if ((fa < 0.0 && fb > 0.0) || (fa > 0.0 && fb < 0.0)) {
            for (int it = 0; it < 48; ++it) {
              const double m = interval_midpoint({a, b});
              if (!(m > a && m < b)) break;
              double uvm[2];
              if (!evaluate_blend_rail_uv(rail, m, 0, uvm)) break;
              const double fm = uvm[axis] - target;
              if ((fa < 0.0 && fm <= 0.0) || (fa > 0.0 && fm >= 0.0)) {
                a = m;
                fa = fm;
              } else {
                b = m;
                fb = fm;
              }
            }
            const double vc = interval_midpoint({a, b});
            if (vc > v_breaks[0] && vc < v_breaks[n_base - 1]) v_breaks.push_back(vc);
          }
        }
      }
    };
    find_crossings(0, bad_u);
    find_crossings(1, bad_v);
  };
  add_surface_non_c2_crossings(s1, rail1);
  add_surface_non_c2_crossings(s2, rail2);
  std::sort(v_breaks.begin(), v_breaks.end());
  {
    std::vector<double> dedup;
    dedup.reserve(v_breaks.size());
    for (double kv : v_breaks) {
      if (dedup.empty() || kv > dedup.back() + 1e-12) dedup.push_back(kv);
    }
    if (!v_breaks.empty() && !dedup.empty()) dedup.back() = v_breaks.back();
    v_breaks.swap(dedup);
  }
  struct VSpan {
    double a = 0.0;
    double b = 0.0;
  };
  std::vector<VSpan> v_spans;
  for (std::size_t i = 0; i + 1 < v_breaks.size(); ++i) {
    const double mid = interval_midpoint({v_breaks[i], v_breaks[i + 1]});
    v_spans.push_back({v_breaks[i], mid});
    v_spans.push_back({mid, v_breaks[i + 1]});
  }

  // Stage A: Parallel continuous rail certification (both u = 0 and u = 1).
  struct RailPairResult {
    RailCertMetrics r1;
    RailCertMetrics r2;
  };
  std::vector<RailPairResult> rail_results(v_spans.size());
  const std::size_t rail_chunk =
      std::max<std::size_t>(1, v_spans.size() / (workers * 4u + 1u));
  const int32_t rail_status = parallel_for(
      v_spans.size(), ParallelRequest{rail_chunk, workers},
      [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
        const GradualNearestScope mode;
        if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
        IntervalEvaluationWorkspace iv_ws;
        bind_interval_workspace(iv_ws, coeffs.lo, coeffs.hi, coeffs.count);
        for (std::size_t idx = begin; idx < end; ++idx) {
          const double va = v_spans[idx].a;
          const double vb = v_spans[idx].b;
          rail_results[idx].r1 = certify_rail_span_recursive(
              geom, s1, dom1, options.sign1, 0.0, ribbon_orient, options, ribbon, rail1, va, vb, 0,
              iv_ws);
          rail_results[idx].r2 = certify_rail_span_recursive(
              geom, s2, dom2, options.sign2, 1.0, ribbon_orient, options, ribbon, rail2, va, vb, 0,
              iv_ws);
        }
        return PHX_MC_OK;
      });
  if (rail_status != PHX_MC_OK) return summary;

  // Deterministic index-ordered reduction for rail certification.
  summary.rail_eval_ok = true;
  summary.pos_bound = 0.0;
  summary.g1_bound = 0.0;
  summary.g2_bound = 0.0;
  summary.max_rk = 0.0;
  for (std::size_t idx = 0; idx < rail_results.size(); ++idx) {
    const auto& rr = rail_results[idx];
    if (!rr.r1.ok || !rr.r2.ok) {
      summary.rail_eval_ok = false;
      summary.bad_span_midpoints.push_back(interval_midpoint({v_spans[idx].a, v_spans[idx].b}));
      continue;
    }
    const double span_pos = std::max(rr.r1.pos_bound, rr.r2.pos_bound);
    const double span_g1 = std::max(rr.r1.g1_bound, rr.r2.g1_bound);
    const double span_g2 = std::max(rr.r1.g2_bound, rr.r2.g2_bound);
    const double span_rk = std::max(rr.r1.rk_bound, rr.r2.rk_bound);
    summary.pos_bound = std::max(summary.pos_bound, span_pos);
    summary.g1_bound = std::max(summary.g1_bound, span_g1);
    summary.g2_bound = std::max(summary.g2_bound, span_g2);
    summary.max_rk = std::max(summary.max_rk, span_rk);
    if (!summary.curvature_violated) {
      if (rr.r1.curvature_violated) {
        summary.curvature_violated = true;
        summary.curvature_fail_s = rr.r1.curvature_fail_s;
      } else if (rr.r2.curvature_violated) {
        summary.curvature_violated = true;
        summary.curvature_fail_s = rr.r2.curvature_fail_s;
      }
    }
    const bool bad_pos = span_pos > options.position_tolerance;
    const bool bad_g1 =
        !is_chamfer_profile(options.profile) && span_g1 > options.angular_tolerance;
    if (bad_pos || bad_g1) {
      summary.bad_span_midpoints.push_back(interval_midpoint({v_spans[idx].a, v_spans[idx].b}));
    }
  }
  if (!summary.rail_eval_ok) {
    summary.pos_bound = std::numeric_limits<double>::infinity();
    summary.g1_bound = std::numeric_limits<double>::infinity();
  }

  // Stage B: Parallel 2D ribbon regularity & global non-self-intersection certification.
  std::size_t nu_tiles = 8;
  if (options.profile == BlendProfileKind::kQuinticG2) {
    nu_tiles = 6;
  } else if (is_chamfer_profile(options.profile)) {
    nu_tiles = 2;
  }
  const std::size_t nv_tiles = v_spans.size();
  const std::size_t total_tiles = nu_tiles * nv_tiles;
  struct TileCert {
    double u0 = 0.0, u1 = 0.0, v0 = 0.0, v1 = 0.0;
    double aabb_lo[3]{};
    double aabb_hi[3]{};
    double min_jac_lo = 0.0;
    bool regular_injective = false;
  };
  std::vector<TileCert> tiles(total_tiles);
  for (std::size_t iu = 0; iu < nu_tiles; ++iu) {
    const double u0 = static_cast<double>(iu) / static_cast<double>(nu_tiles);
    const double u1 = static_cast<double>(iu + 1) / static_cast<double>(nu_tiles);
    for (std::size_t iv = 0; iv < nv_tiles; ++iv) {
      auto& t = tiles[iu * nv_tiles + iv];
      t.u0 = u0;
      t.u1 = u1;
      t.v0 = v_spans[iv].a;
      t.v1 = v_spans[iv].b;
    }
  }

  const std::size_t tile_chunk =
      std::max<std::size_t>(1, total_tiles / (workers * 4u + 1u));
  const int32_t tile_status = parallel_for(
      total_tiles, ParallelRequest{tile_chunk, workers},
      [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
        const GradualNearestScope mode;
        if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
        for (std::size_t idx = begin; idx < end; ++idx) {
          auto& t = tiles[idx];
          if (!eval_nurbs_surface_interval(ribbon, t.u0, t.u1, t.v0, t.v1, 0, t.aabb_lo,
                                           t.aabb_hi)) {
            t.regular_injective = false;
            t.min_jac_lo = 0.0;
            continue;
          }
          t.regular_injective =
              certify_tile_regular_and_injective(ribbon, t.u0, t.u1, t.v0, t.v1, 0, t.min_jac_lo);
        }
        return PHX_MC_OK;
      });
  if (tile_status != PHX_MC_OK) return summary;

  bool all_regular = true;
  double global_min_jac = std::numeric_limits<double>::infinity();
  for (std::size_t idx = 0; idx < total_tiles; ++idx) {
    if (!tiles[idx].regular_injective) all_regular = false;
    global_min_jac = std::min(global_min_jac, tiles[idx].min_jac_lo);
  }
  summary.regularity_ok = all_regular && (global_min_jac > 0.0);
  summary.min_jac_lo = std::isfinite(global_min_jac) ? global_min_jac : 0.0;

  // Fast global univalence proof: if the entire convex domain [0, 1]^2 projects injectively onto
  // its midpoint tangent plane, global non-self-intersection is certified in O(1).
  if (summary.regularity_ok) {
    double whole_jac = 0.0;
    if (box_is_certified_injective(ribbon, 0.0, 1.0, 0.0, 1.0, whole_jac)) {
      summary.non_self_intersecting = true;
      return summary;
    }
  }

  // Pairwise non-self-intersection check (parallel over first tile index i, deterministic fold).
  std::vector<uint8_t> pair_ok(total_tiles, 1u);
  const int32_t pair_status = parallel_for(
      total_tiles, ParallelRequest{tile_chunk, workers},
      [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
        const GradualNearestScope mode;
        if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
        for (std::size_t i = begin; i < end; ++i) {
          const auto& ti = tiles[i];
          if (!ti.regular_injective) {
            pair_ok[i] = 0u;
            continue;
          }
          const std::size_t iu_i = i / nv_tiles;
          const std::size_t iv_i = i % nv_tiles;
          for (std::size_t j = i + 1; j < total_tiles; ++j) {
            const auto& tj = tiles[j];
            if (aabb_disjoint_3d(ti.aabb_lo, ti.aabb_hi, tj.aabb_lo, tj.aabb_hi)) continue;
            const std::size_t iu_j = j / nv_tiles;
            const std::size_t iv_j = j % nv_tiles;
            const bool adjacent =
                (iu_i <= iu_j + 1 && iu_j <= iu_i + 1) && (iv_i <= iv_j + 1 && iv_j <= iv_i + 1);
            if (adjacent) {
              double dummy_jac = 0.0;
              if (box_is_certified_injective(ribbon, std::min(ti.u0, tj.u0), std::max(ti.u1, tj.u1),
                                             std::min(ti.v0, tj.v0), std::max(ti.v1, tj.v1),
                                             dummy_jac)) {
                continue;
              }
            }
            if (!tiles_disjoint_recursive(ribbon, ti.u0, ti.u1, ti.v0, ti.v1, tj.u0, tj.u1, tj.v0,
                                          tj.v1, 0)) {
              pair_ok[i] = 0u;
              break;
            }
          }
        }
        return PHX_MC_OK;
      });
  if (pair_status != PHX_MC_OK) return summary;

  bool all_non_self = summary.regularity_ok;
  for (std::size_t i = 0; i < total_tiles; ++i) {
    if (pair_ok[i] == 0u) all_non_self = false;
  }
  summary.non_self_intersecting = all_non_self;
  return summary;
}

}  // namespace

// --------------------------------------------------------------- RadiusLaw

bool RadiusLaw::evaluate(double s, double& r, double& dr, double& d2r) const noexcept {
  if (!std::isfinite(s)) return false;
  switch (kind) {
    case RadiusLawKind::kConstant: {
      if (!std::isfinite(r0)) return false;
      r = r0;
      dr = 0.0;
      d2r = 0.0;
      return true;
    }
    case RadiusLawKind::kLinear: {
      if (!std::isfinite(r0) || !std::isfinite(r1)) return false;
      r = r0 + (r1 - r0) * s;
      dr = r1 - r0;
      d2r = 0.0;
      return std::isfinite(r) && std::isfinite(dr);
    }
    case RadiusLawKind::kCubicHermite: {
      if (!std::isfinite(r0) || !std::isfinite(r1) || !std::isfinite(dr0) || !std::isfinite(dr1)) {
        return false;
      }
      const double a0 = r0;
      const double a1 = dr0;
      const double a2 = 3.0 * (r1 - r0) - 2.0 * dr0 - dr1;
      const double a3 = 2.0 * (r0 - r1) + dr0 + dr1;
      r = ((a3 * s + a2) * s + a1) * s + a0;
      dr = (3.0 * a3 * s + 2.0 * a2) * s + a1;
      d2r = 6.0 * a3 * s + 2.0 * a2;
      return std::isfinite(r) && std::isfinite(dr) && std::isfinite(d2r);
    }
    case RadiusLawKind::kBSpline: {
      const int p = degree;
      const int n = static_cast<int>(control_values.size());
      if (p < 0 || p > kMaxSplineDegree || n <= p ||
          knots.size() != static_cast<std::size_t>(n + p + 1) || !nondecreasing(knots)) {
        return false;
      }
      for (double cv : control_values) {
        if (!std::isfinite(cv)) return false;
      }
      const double k_lo = knots[static_cast<std::size_t>(p)];
      const double k_hi = knots[static_cast<std::size_t>(n)];
      if (!(k_hi > k_lo) || s < 0.0 || s > 1.0) return false;
      const double scale = k_hi - k_lo;
      const double t = std::clamp(k_lo + s * scale, k_lo, k_hi);
      const int span = find_knot_span(knots.data(), p, n, t);
      double ders[3][kMaxSplineDegree + 1];
      bspline_basis_ders(knots.data(), span, p, t, 2, ders);
      double val[3] = {0.0, 0.0, 0.0};
      for (int k = 0; k < 3; ++k) {
        for (int j = 0; j <= p; ++j) {
          val[k] += ders[k][j] * control_values[static_cast<std::size_t>(span - p + j)];
        }
      }
      r = val[0];
      dr = val[1] * scale;
      d2r = val[2] * scale * scale;
      return std::isfinite(r) && std::isfinite(dr) && std::isfinite(d2r);
    }
  }
  return false;
}

// ------------------------------------------------------ public evaluators

bool evaluate_blend_surface(const BlendSurfacePatchData& patch, double u, double v, int order,
                            double* jet_out) noexcept {
  const int p = patch.u_degree;
  const int q = patch.v_degree;
  const int nu = patch.num_u;
  const int nv = patch.num_v;
  if (p < 0 || q < 0 || p > kMaxSplineDegree || q > kMaxSplineDegree || nu <= p || nv <= q ||
      order < 0 || order > 2 || jet_out == nullptr || !std::isfinite(u) || !std::isfinite(v)) {
    return false;
  }
  const std::size_t total = static_cast<std::size_t>(nu) * static_cast<std::size_t>(nv);
  if (patch.u_knots.size() != static_cast<std::size_t>(nu + p + 1) ||
      patch.v_knots.size() != static_cast<std::size_t>(nv + q + 1) ||
      patch.control_points.size() != 3 * total || patch.weights.size() != total) {
    return false;
  }
  const double u_lo = patch.u_knots[static_cast<std::size_t>(p)];
  const double u_hi = patch.u_knots[static_cast<std::size_t>(nu)];
  const double v_lo = patch.v_knots[static_cast<std::size_t>(q)];
  const double v_hi = patch.v_knots[static_cast<std::size_t>(nv)];
  if (u < u_lo || u > u_hi || v < v_lo || v > v_hi) return false;

  const int us = find_knot_span(patch.u_knots.data(), p, nu, u);
  const int vs = find_knot_span(patch.v_knots.data(), q, nv, v);
  double ub[3][kMaxSplineDegree + 1], vb[3][kMaxSplineDegree + 1];
  bspline_basis_ders(patch.u_knots.data(), us, p, u, order, ub);
  bspline_basis_ders(patch.v_knots.data(), vs, q, v, order, vb);

  const int terms = (order + 1) * (order + 2) / 2;
  const int du[6] = {0, 1, 0, 2, 1, 0};
  const int dv[6] = {0, 0, 1, 0, 1, 2};
  double numer[6][3]{};
  double denom[6]{};
  for (int a = 0; a <= p; ++a) {
    for (int b = 0; b <= q; ++b) {
      const std::size_t row =
          static_cast<std::size_t>(us - p + a) * static_cast<std::size_t>(nv) +
          static_cast<std::size_t>(vs - q + b);
      const double w = patch.weights[row];
      if (!(w > 0.0)) return false;
      for (int t = 0; t < terms; ++t) {
        const double wt = ub[du[t]][a] * vb[dv[t]][b] * w;
        denom[t] += wt;
        for (int c = 0; c < 3; ++c) numer[t][c] += wt * patch.control_points[3 * row + c];
      }
    }
  }
  if (!(denom[0] > 0.0)) return false;
  for (int c = 0; c < 3; ++c) {
    jet_out[c] = numer[0][c] / denom[0];
    if (order >= 1) {
      jet_out[3 + c] = (numer[1][c] - denom[1] * jet_out[c]) / denom[0];
      jet_out[6 + c] = (numer[2][c] - denom[2] * jet_out[c]) / denom[0];
    }
    if (order >= 2) {
      jet_out[9 + c] =
          (numer[3][c] - 2.0 * denom[1] * jet_out[3 + c] - denom[3] * jet_out[c]) / denom[0];
      jet_out[12 + c] = (numer[4][c] - denom[1] * jet_out[6 + c] - denom[2] * jet_out[3 + c] -
                         denom[4] * jet_out[c]) /
                        denom[0];
      jet_out[15 + c] =
          (numer[5][c] - 2.0 * denom[2] * jet_out[6 + c] - denom[5] * jet_out[c]) / denom[0];
    }
  }
  return true;
}

bool evaluate_blend_rail_3d(const BlendRailCurveData& rail, double v, int order,
                            double* jet_out) noexcept {
  return eval_bspline_curve_point(rail.knots, rail.degree, rail.count, 3, rail.ctrl_3d, v, order,
                                  jet_out);
}

bool evaluate_blend_rail_uv(const BlendRailCurveData& rail, double v, int order,
                            double* jet_out) noexcept {
  return eval_bspline_curve_point(rail.knots, rail.degree, rail.count, 2, rail.ctrl_uv, v, order,
                                  jet_out);
}

// ---------------------------------------------------------- public solvers

BlendStatus solve_rolling_ball_station(const CadGeometry& geom, int32_t s1, int32_t s2,
                                       const BlendGuide& guide, const BlendOptions& options,
                                       double s, const double* uv1_seed, const double* uv2_seed,
                                       const double* coeff_lo, const double* coeff_hi,
                                       int64_t coeff_count, BlendRibbonSample& out) {
  out = BlendRibbonSample{};
  const GradualNearestScope mode;
  if (!mode.established()) return BlendStatus::kUnresolved;
  std::string reason;
  if (!validate_inputs(geom, s1, s2, guide, options, reason) || !std::isfinite(s) || s < 0.0 ||
      s > 1.0) {
    return BlendStatus::kInvalidInput;
  }
  const CoeffSpan coeffs = resolve_coeffs(geom, coeff_lo, coeff_hi, coeff_count);
  if (coeffs.lo == nullptr || coeffs.hi == nullptr) return BlendStatus::kInvalidInput;
  const SurfaceDomain dom1 =
      effective_surface_domain(geom, s1, guide.domain1_lo, guide.domain1_hi);
  const SurfaceDomain dom2 =
      effective_surface_domain(geom, s2, guide.domain2_lo, guide.domain2_hi);
  EvaluationWorkspace ws;
  IntervalEvaluationWorkspace iv_ws;
  bind_interval_workspace(iv_ws, coeffs.lo, coeffs.hi, coeffs.count);
  SolvedStation solved{};
  const BlendStatus st = solve_station_internal(geom, s1, s2, guide, options, dom1, dom2, s,
                                                uv1_seed, uv2_seed, ws, iv_ws, solved, reason);
  out = solved.sample;
  return st;
}

BlendRibbonResult trace_rolling_ball_ribbon(const CadGeometry& geom, int32_t s1, int32_t s2,
                                            const BlendGuide& guide, const BlendOptions& options,
                                            const double* coeff_lo, const double* coeff_hi,
                                            int64_t coeff_count) {
  BlendRibbonResult result{};
  const GradualNearestScope mode;
  if (!mode.established()) {
    result.status = BlendStatus::kUnresolved;
    result.reason = "failed to establish binary64 round-to-nearest mode";
    return result;
  }
  if (!validate_inputs(geom, s1, s2, guide, options, result.reason)) {
    result.status = BlendStatus::kInvalidInput;
    return result;
  }
  const CoeffSpan coeffs = resolve_coeffs(geom, coeff_lo, coeff_hi, coeff_count);
  if (coeffs.lo == nullptr || coeffs.hi == nullptr) {
    result.status = BlendStatus::kInvalidInput;
    result.reason = "missing model real coefficients for interval certification";
    return result;
  }
  const SurfaceDomain dom1 =
      effective_surface_domain(geom, s1, guide.domain1_lo, guide.domain1_hi);
  const SurfaceDomain dom2 =
      effective_surface_domain(geom, s2, guide.domain2_lo, guide.domain2_hi);
  const uint32_t workers = std::max<uint32_t>(1u, options.parallelism);

  // Step 1: Sequential continuation trace on initial min_samples grid to obtain accurate seeds.
  const int32_t m_init = options.min_samples;
  std::vector<SolvedStation> stations(static_cast<std::size_t>(m_init));
  {
    EvaluationWorkspace ws;
    IntervalEvaluationWorkspace iv_ws;
    bind_interval_workspace(iv_ws, coeffs.lo, coeffs.hi, coeffs.count);
    for (int32_t k = 0; k < m_init; ++k) {
      const double s_k = static_cast<double>(k) / static_cast<double>(m_init - 1);
      double pred_uv1[2]{}, pred_uv2[2]{};
      const double* seed1 = nullptr;
      const double* seed2 = nullptr;
      if (k == 0 && guide.has_seed_start) {
        seed1 = guide.seed_uv1_start;
        seed2 = guide.seed_uv2_start;
      } else if (k > 0) {
        const auto& prev = stations[static_cast<std::size_t>(k - 1)];
        const double ds = s_k - prev.sample.s;
        pred_uv1[0] = prev.sample.uv1[0] + ds * prev.d_uv1[0];
        pred_uv1[1] = prev.sample.uv1[1] + ds * prev.d_uv1[1];
        pred_uv2[0] = prev.sample.uv2[0] + ds * prev.d_uv2[0];
        pred_uv2[1] = prev.sample.uv2[1] + ds * prev.d_uv2[1];
        seed1 = pred_uv1;
        seed2 = pred_uv2;
      }
      std::string st_reason;
      const BlendStatus st = solve_station_internal(
          geom, s1, s2, guide, options, dom1, dom2, s_k, seed1, seed2, ws, iv_ws,
          stations[static_cast<std::size_t>(k)], st_reason);
      if (st != BlendStatus::kCertified) {
        result.status = st;
        result.failure_s = s_k;
        result.reason = st_reason;
        const auto& smp = stations[static_cast<std::size_t>(k)].sample;
        result.max_radius_curvature_product =
            smp.radius * std::max(smp.kappa1_max, smp.kappa2_max);
        return result;
      }
    }
  }

  // Step 2: Parallel deterministic station verification + adaptive refinement loop.
  FullCertSummary cert{};
  for (int refine_round = 0; refine_round < 6; ++refine_round) {
    // Re-verify all stations in parallel from their own seeds (deterministic bit-identity across
    // 1/2/4/8 workers, and verifies Krawczyk certification on every station).
    const std::size_t nst = stations.size();
    std::vector<SolvedStation> verified(nst);
    std::vector<BlendStatus> statuses(nst, BlendStatus::kUnresolved);
    std::vector<std::string> reasons(nst);
    const std::size_t st_chunk = std::max<std::size_t>(1, nst / (workers * 4u + 1u));
    const int32_t pf_status = parallel_for(
        nst, ParallelRequest{st_chunk, workers},
        [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
          const GradualNearestScope local_mode;
          if (!local_mode.established()) return PHX_MC_INTERNAL_ERROR;
          EvaluationWorkspace ws;
          IntervalEvaluationWorkspace iv_ws;
          bind_interval_workspace(iv_ws, coeffs.lo, coeffs.hi, coeffs.count);
          for (std::size_t idx = begin; idx < end; ++idx) {
            const auto& cur = stations[idx];
            statuses[idx] = solve_station_internal(
                geom, s1, s2, guide, options, dom1, dom2, cur.sample.s, cur.sample.uv1,
                cur.sample.uv2, ws, iv_ws, verified[idx], reasons[idx]);
          }
          return PHX_MC_OK;
        });
    if (pf_status != PHX_MC_OK) {
      result.status = BlendStatus::kUnresolved;
      result.reason = "parallel station verification failed";
      return result;
    }
    for (std::size_t idx = 0; idx < nst; ++idx) {
      if (statuses[idx] != BlendStatus::kCertified) {
        result.status = statuses[idx];
        result.failure_s = stations[idx].sample.s;
        result.reason = reasons[idx];
        const auto& smp = verified[idx].sample;
        result.max_radius_curvature_product =
            smp.radius * std::max(smp.kappa1_max, smp.kappa2_max);
        return result;
      }
      if (!verified[idx].sample.krawczyk_certified) {
        result.status = BlendStatus::kUnresolved;
        result.failure_s = verified[idx].sample.s;
        result.reason = "Krawczyk station certification failed";
        return result;
      }
    }
    stations = std::move(verified);

    if (!fit_bspline_ribbon_and_rails(stations, options.profile, result.ribbon, result.rail1,
                                      result.rail2, result.spine_curve)) {
      result.status = BlendStatus::kUnresolved;
      result.reason = "failed to fit cubic B-spline blend ribbon";
      return result;
    }

    cert = certify_whole_ribbon_parallel(geom, s1, s2, dom1, dom2, options, coeffs, result.ribbon,
                                         result.rail1, result.rail2);

    if (cert.curvature_violated) {
      result.status = BlendStatus::kCurvatureViolation;
      result.failure_s = cert.curvature_fail_s;
      result.max_radius_curvature_product = cert.max_rk;
      result.reason = "whole-domain interval curvature limit R(s) * kappa_max >= safety_factor";
      result.samples.reserve(stations.size());
      for (const auto& st : stations) result.samples.push_back(st.sample);
      return result;
    }

    const bool pos_ok = cert.rail_eval_ok && cert.pos_bound <= options.position_tolerance;
    const bool g1_ok =
        is_chamfer_profile(options.profile) ||
        (cert.rail_eval_ok && cert.g1_bound <= options.angular_tolerance);
    if (pos_ok && g1_ok && cert.regularity_ok && cert.non_self_intersecting) {
      break;
    }
    if (static_cast<int32_t>(stations.size()) >= options.max_samples) break;

    // Deterministically insert midpoints on spans that exceeded tolerance (or uniform doubling if
    // regularity/self-intersection needs finer lofting), capped at max_samples.
    std::vector<double> new_s;
    if (!cert.bad_span_midpoints.empty()) {
      for (double ms : cert.bad_span_midpoints) {
        bool dup = false;
        for (const auto& st : stations) {
          if (std::fabs(st.sample.s - ms) < 1e-9) {
            dup = true;
            break;
          }
        }
        if (!dup) new_s.push_back(ms);
      }
    }
    if (new_s.empty()) {
      for (std::size_t i = 0; i + 1 < stations.size(); ++i) {
        new_s.push_back(0.5 * (stations[i].sample.s + stations[i + 1].sample.s));
      }
    }
    std::sort(new_s.begin(), new_s.end());
    new_s.erase(std::unique(new_s.begin(), new_s.end(),
                            [](double a, double b) { return std::fabs(a - b) < 1e-11; }),
                new_s.end());
    const int32_t room = options.max_samples - static_cast<int32_t>(stations.size());
    if (room <= 0 || new_s.empty()) break;
    if (static_cast<int32_t>(new_s.size()) > room) {
      // Uniformly stride-select deterministic subset of new_s up to room.
      std::vector<double> selected;
      selected.reserve(static_cast<std::size_t>(room));
      const std::size_t total_cand = new_s.size();
      for (int32_t i = 0; i < room; ++i) {
        const std::size_t pick = (static_cast<std::size_t>(i) * total_cand) /
                                 static_cast<std::size_t>(room);
        selected.push_back(new_s[pick]);
      }
      new_s = std::move(selected);
    }

    // Solve new stations in parallel seeded from the current fitted p-curves!
    std::vector<SolvedStation> added(new_s.size());
    std::vector<BlendStatus> add_st(new_s.size(), BlendStatus::kUnresolved);
    std::vector<std::string> add_rsn(new_s.size());
    const std::size_t add_chunk = std::max<std::size_t>(1, new_s.size() / (workers * 4u + 1u));
    const int32_t add_pf = parallel_for(
        new_s.size(), ParallelRequest{add_chunk, workers},
        [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
          const GradualNearestScope local_mode;
          if (!local_mode.established()) return PHX_MC_INTERNAL_ERROR;
          EvaluationWorkspace ws;
          IntervalEvaluationWorkspace iv_ws;
          bind_interval_workspace(iv_ws, coeffs.lo, coeffs.hi, coeffs.count);
          for (std::size_t idx = begin; idx < end; ++idx) {
            const double sv = new_s[idx];
            double uv1_s[2], uv2_s[2];
            const bool has1 = evaluate_blend_rail_uv(result.rail1, sv, 0, uv1_s);
            const bool has2 = evaluate_blend_rail_uv(result.rail2, sv, 0, uv2_s);
            add_st[idx] = solve_station_internal(
                geom, s1, s2, guide, options, dom1, dom2, sv, has1 ? uv1_s : nullptr,
                has2 ? uv2_s : nullptr, ws, iv_ws, added[idx], add_rsn[idx]);
          }
          return PHX_MC_OK;
        });
    if (add_pf != PHX_MC_OK) break;
    for (std::size_t idx = 0; idx < new_s.size(); ++idx) {
      if (add_st[idx] != BlendStatus::kCertified) {
        result.status = add_st[idx];
        result.failure_s = new_s[idx];
        result.reason = add_rsn[idx];
        const auto& smp = added[idx].sample;
        result.max_radius_curvature_product =
            smp.radius * std::max(smp.kappa1_max, smp.kappa2_max);
        return result;
      }
      stations.push_back(added[idx]);
    }
    std::sort(stations.begin(), stations.end(),
              [](const SolvedStation& a, const SolvedStation& b) { return a.sample.s < b.sample.s; });
  }

  result.samples.clear();
  result.samples.reserve(stations.size());
  for (const auto& st : stations) result.samples.push_back(st.sample);

  result.certified_position_bound = cert.pos_bound;
  result.certified_g1_angle_bound = cert.g1_bound;
  result.certified_g2_curvature_bound = cert.g2_bound;
  result.max_radius_curvature_product = cert.max_rk;
  result.minimum_jacobian_lower_bound = cert.min_jac_lo;
  result.regularity_certified = cert.regularity_ok;
  result.non_self_intersection_certified = cert.non_self_intersecting;

  if (cert.curvature_violated) {
    result.status = BlendStatus::kCurvatureViolation;
    result.failure_s = cert.curvature_fail_s;
    result.reason = "whole-domain curvature limit violated";
  } else if (!cert.regularity_ok || !cert.non_self_intersecting) {
    result.status = BlendStatus::kSelfIntersecting;
    result.reason = !cert.regularity_ok ? "ribbon Jacobian lower bound failed regularity"
                                        : "ribbon failed non-self-intersection certificate";
  } else if (!cert.rail_eval_ok || cert.pos_bound > options.position_tolerance ||
             (!is_chamfer_profile(options.profile) && cert.g1_bound > options.angular_tolerance)) {
    result.status = BlendStatus::kUnresolved;
    result.reason = "certified position or G1 angular bound exceeded requested tolerance";
  } else {
    result.status = BlendStatus::kCertified;
    result.reason.clear();
  }
  return result;
}

}  // namespace phx::mc::cad
