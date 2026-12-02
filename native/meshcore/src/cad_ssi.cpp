// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#include "cad_ssi.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include "cad_math.hpp"
#include "cad_ssi_common.hpp"
#include "elementary.hpp"
#include "floating_point_mode.hpp"
#include "parallel.hpp"

namespace phx::mc::cad {

namespace {

using remesh::add;
using remesh::cross;
using remesh::dot;
using remesh::finite;
using remesh::IntervalVector;
using remesh::multiply;
using remesh::norm_lower;
using remesh::norm_upper;
using remesh::point;
using remesh::subtract;

constexpr double kPi = 2.0 * elementary::constants::kHalfPi.high;
constexpr double kTwoPi = 4.0 * elementary::constants::kHalfPi.high;
constexpr double kHalfPi = elementary::constants::kHalfPi.high;

inline double periodic_diff(double a, double b, double period) noexcept {
  double d = a - b;
  if (period > 0.0) d -= std::round(d / period) * period;
  return d;
}

inline double wrap_near(double val, double target, double period) noexcept {
  if (!(period > 0.0)) return val;
  return val - std::round((val - target) / period) * period;
}

inline double periodic_dist4(const double a[4], const double b[4], const double p[4]) noexcept {
  double s = 0.0;
  for (int k = 0; k < 4; ++k) {
    const double d = periodic_diff(a[k], b[k], p[k]);
    s += d * d;
  }
  return std::sqrt(s);
}

inline bool is_full_period_axis(double lo, double hi, double period) noexcept {
  return period > 0.0 && (hi - lo) >= period - 1e-7 * std::max(1.0, period);
}

inline void enumerate_periodic_in_range(double base_val, double period, double lo, double hi,
                                        double tol, std::vector<double>& out) {
  out.clear();
  if (!(period > 0.0)) {
    if (base_val >= lo - tol && base_val <= hi + tol) {
      out.push_back(std::clamp(base_val, lo, hi));
    }
    return;
  }
  const double k_min_d = std::ceil((lo - tol - base_val) / period);
  const double k_max_d = std::floor((hi + tol - base_val) / period);
  if (!std::isfinite(k_min_d) || !std::isfinite(k_max_d) || k_max_d < k_min_d) return;
  const auto k_min = static_cast<int64_t>(k_min_d);
  const auto k_max = static_cast<int64_t>(k_max_d);
  if (k_max - k_min > 16) return;
  for (int64_t k = k_min; k <= k_max; ++k) {
    const double v = base_val + static_cast<double>(k) * period;
    if (v >= lo - tol && v <= hi + tol) {
      const double clamped = std::clamp(v, lo, hi);
      bool dup = false;
      for (double existing : out) {
        if (std::fabs(existing - clamped) <= 1e-11 * std::max(1.0, period)) {
          dup = true;
          break;
        }
      }
      if (!dup) out.push_back(clamped);
    }
  }
}

inline bool inside_box4(const double q[4], const double lo[4], const double hi[4],
                        double tol) noexcept {
  for (int k = 0; k < 4; ++k) {
    if (q[k] < lo[k] - tol || q[k] > hi[k] + tol) return false;
  }
  return true;
}

inline bool point_in_chart_periodic(const double q[4], const SsiChart& ch, const double p[4],
                                    double pad) noexcept {
  for (int k = 0; k < 4; ++k) {
    const double mid = 0.5 * (ch.lower[k] + ch.upper[k]);
    const double qw = wrap_near(q[k], mid, p[k]);
    if (qw < ch.lower[k] - pad || qw > ch.upper[k] + pad) return false;
  }
  return true;
}

inline bool box_less4(const double lo_a[4], const double hi_a[4], const double lo_b[4],
                      const double hi_b[4]) noexcept {
  for (int k = 0; k < 4; ++k) {
    if (lo_a[k] != lo_b[k]) return lo_a[k] < lo_b[k];
  }
  for (int k = 0; k < 4; ++k) {
    if (hi_a[k] != hi_b[k]) return hi_a[k] < hi_b[k];
  }
  return false;
}

// ============================================================================
// Section 1: Symmetric 4x4 Jacobi eigensolver & point-level CAD helpers
// ============================================================================

void jacobi_eigen_4x4(const double mat[16], double evals[4], double evecs[16]) noexcept {
  double a[4][4];
  double v[4][4];
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      a[i][j] = 0.5 * (mat[4 * i + j] + mat[4 * j + i]);
      v[i][j] = (i == j) ? 1.0 : 0.0;
    }
  }
  for (int sweep = 0; sweep < 50; ++sweep) {
    double max_off = 0.0;
    int p = 0, q = 1;
    for (int i = 0; i < 4; ++i) {
      for (int j = i + 1; j < 4; ++j) {
        const double val = std::fabs(a[i][j]);
        if (val > max_off) {
          max_off = val;
          p = i;
          q = j;
        }
      }
    }
    if (max_off <= 1e-15) break;
    const double app = a[p][p], aqq = a[q][q], apq = a[p][q];
    const double tau = (aqq - app) / (2.0 * apq);
    const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                  : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
    const double c = 1.0 / std::sqrt(1.0 + t * t);
    const double s = t * c;
    a[p][p] = app - t * apq;
    a[q][q] = aqq + t * apq;
    a[p][q] = a[q][p] = 0.0;
    for (int r = 0; r < 4; ++r) {
      if (r == p || r == q) continue;
      const double arp = a[r][p], arq = a[r][q];
      a[r][p] = a[p][r] = c * arp - s * arq;
      a[r][q] = a[q][r] = s * arp + c * arq;
    }
    for (int r = 0; r < 4; ++r) {
      const double vrp = v[r][p], vrq = v[r][q];
      v[r][p] = c * vrp - s * vrq;
      v[r][q] = s * vrp + c * vrq;
    }
  }
  int order[4] = {0, 1, 2, 3};
  std::sort(order, order + 4, [&](int i, int j) { return a[i][i] < a[j][j]; });
  for (int col = 0; col < 4; ++col) {
    const int src = order[col];
    evals[col] = a[src][src];
    for (int row = 0; row < 4; ++row) {
      evecs[4 * row + col] = v[row][src];
    }
  }
}

// ============================================================================
// Section 2: Univariate Polynomial Arithmetic & Exact Sturm Root Isolation
// ============================================================================

using Poly = std::vector<double>;

double poly_max_abs(const Poly& p) noexcept {
  double m = 0.0;
  for (double c : p)
    m = std::max(m, std::fabs(c));
  return m;
}

void poly_trim(Poly& p, double tol) {
  while (!p.empty() && std::fabs(p.back()) <= tol)
    p.pop_back();
}

Poly poly_normalized(Poly p, double rel_tol = 1e-14) {
  const double m = poly_max_abs(p);
  if (!(m > 0.0) || !std::isfinite(m)) return {};
  for (double& c : p)
    c /= m;
  poly_trim(p, rel_tol);
  return p;
}

Poly poly_add(const Poly& a, const Poly& b) {
  Poly r(std::max(a.size(), b.size()), 0.0);
  for (std::size_t i = 0; i < a.size(); ++i)
    r[i] += a[i];
  for (std::size_t i = 0; i < b.size(); ++i)
    r[i] += b[i];
  return r;
}

Poly poly_sub(const Poly& a, const Poly& b) {
  Poly r(std::max(a.size(), b.size()), 0.0);
  for (std::size_t i = 0; i < a.size(); ++i)
    r[i] += a[i];
  for (std::size_t i = 0; i < b.size(); ++i)
    r[i] -= b[i];
  return r;
}

Poly poly_mul(const Poly& a, const Poly& b) {
  if (a.empty() || b.empty()) return {};
  Poly r(a.size() + b.size() - 1, 0.0);
  for (std::size_t i = 0; i < a.size(); ++i) {
    for (std::size_t j = 0; j < b.size(); ++j) {
      r[i + j] += a[i] * b[j];
    }
  }
  return r;
}

Poly poly_deriv(const Poly& p) {
  if (p.size() <= 1) return {};
  Poly d(p.size() - 1, 0.0);
  for (std::size_t i = 1; i < p.size(); ++i) {
    d[i - 1] = static_cast<double>(i) * p[i];
  }
  return d;
}

double poly_eval(const Poly& p, double x, double* abs_bound = nullptr) noexcept {
  if (p.empty()) {
    if (abs_bound != nullptr) *abs_bound = 0.0;
    return 0.0;
  }
  double val = p.back();
  double bnd = std::fabs(val);
  const double ax = std::fabs(x);
  for (std::size_t k = p.size() - 1; k > 0; --k) {
    val = val * x + p[k - 1];
    bnd = bnd * ax + std::fabs(p[k - 1]);
  }
  if (abs_bound != nullptr) *abs_bound = bnd;
  return val;
}

bool poly_divmod(const Poly& a, const Poly& b, Poly& q, Poly& r) {
  r = a;
  poly_trim(r, 0.0);
  Poly div = b;
  poly_trim(div, 0.0);
  if (div.empty()) return false;
  const std::size_t db = div.size() - 1;
  if (r.size() < div.size()) {
    q.clear();
    return true;
  }
  const std::size_t dq = r.size() - div.size();
  q.assign(dq + 1, 0.0);
  const double lead = div.back();
  for (std::size_t step = 0; step <= dq; ++step) {
    const std::size_t idx = dq - step;
    const double coeff = r[idx + db] / lead;
    q[idx] = coeff;
    r[idx + db] = 0.0;
    for (std::size_t j = 0; j < db; ++j) {
      r[idx + j] -= coeff * div[j];
    }
  }
  poly_trim(r, 0.0);
  poly_trim(q, 0.0);
  return true;
}

Poly poly_gcd(Poly a, Poly b, double zero_tol) {
  a = poly_normalized(std::move(a), 1e-13);
  b = poly_normalized(std::move(b), 1e-13);
  if (a.empty()) return b;
  if (b.empty()) return a;
  for (int iter = 0; iter < 64 && b.size() > 1; ++iter) {
    Poly q, r;
    if (!poly_divmod(a, b, q, r)) break;
    const double rmax = poly_max_abs(r);
    if (rmax <= zero_tol) return b;
    poly_trim(r, zero_tol * 0.1);
    if (r.empty()) return b;
    a = std::move(b);
    b = poly_normalized(std::move(r), 1e-12);
  }
  if (b.size() == 1) return {1.0};
  return b.empty() ? a : b;
}

std::vector<Poly> build_sturm_chain(const Poly& sqfree) {
  std::vector<Poly> chain;
  Poly f0 = poly_normalized(sqfree, 1e-13);
  if (f0.size() <= 1) return chain;
  chain.push_back(f0);
  Poly f1 = poly_normalized(poly_deriv(f0), 1e-13);
  if (f1.empty()) return chain;
  chain.push_back(f1);
  while (chain.back().size() > 1 && chain.size() < 32) {
    Poly q, r;
    if (!poly_divmod(chain[chain.size() - 2], chain.back(), q, r)) break;
    const double rmax = poly_max_abs(r);
    if (rmax <= 1e-11) break;
    for (double& c : r)
      c = -c / rmax;
    poly_trim(r, 1e-12);
    if (r.empty()) break;
    chain.push_back(std::move(r));
  }
  return chain;
}

int32_t sturm_sign_variations(const std::vector<Poly>& chain, double x) noexcept {
  int32_t prev_sign = 0;
  int32_t changes = 0;
  for (const Poly& p : chain) {
    double bnd = 0.0;
    const double v = poly_eval(p, x, &bnd);
    if (std::fabs(v) <= 1e-14 * std::max(1.0, bnd)) continue;
    const int32_t s = (v > 0.0) ? 1 : -1;
    if (prev_sign != 0 && s != prev_sign) ++changes;
    prev_sign = s;
  }
  return changes;
}

double polish_simple_root(const Poly& f, const Poly& df, double a, double b) noexcept {
  double fa = poly_eval(f, a);
  double fb = poly_eval(f, b);
  if (fa == 0.0) return a;
  if (fb == 0.0) return b;
  double lo = a, hi = b;
  double x = 0.5 * (lo + hi);
  for (int iter = 0; iter < 64; ++iter) {
    double bnd = 0.0;
    const double fx = poly_eval(f, x, &bnd);
    if (std::fabs(fx) <= 1e-15 * std::max(1.0, bnd)) return x;
    if ((fa < 0.0 && fx < 0.0) || (fa > 0.0 && fx > 0.0)) {
      lo = x;
      fa = fx;
    } else {
      hi = x;
      fb = fx;
    }
    if (hi - lo <= 1e-14 * std::max(1.0, std::fabs(x))) return 0.5 * (lo + hi);
    const double dfx = poly_eval(df, x);
    double next = 0.5 * (lo + hi);
    if (std::fabs(dfx) > 1e-15) {
      const double cand = x - fx / dfx;
      if (cand > lo && cand < hi) next = cand;
    }
    x = next;
  }
  return 0.5 * (lo + hi);
}

void sturm_isolate_sqfree(const Poly& sqfree, double lo, double hi, std::vector<double>& roots) {
  if (sqfree.size() <= 1 || !(lo <= hi)) return;
  if (sqfree.size() == 2) {
    const double r = -sqfree[0] / sqfree[1];
    if (std::isfinite(r) && r >= lo && r <= hi) roots.push_back(r);
    return;
  }
  const std::vector<Poly> chain = build_sturm_chain(sqfree);
  if (chain.empty()) return;
  const Poly df = poly_deriv(sqfree);

  struct Span {
    double a;
    double b;
    int32_t va;
    int32_t vb;
    int32_t depth;
  };
  std::vector<Span> stack;
  // Slightly nudge endpoints if exact root lies on lo or hi.
  double bnd_lo = 0.0, bnd_hi = 0.0;
  if (std::fabs(poly_eval(sqfree, lo, &bnd_lo)) <= 1e-13 * std::max(1.0, bnd_lo)) {
    roots.push_back(lo);
  }
  if (std::fabs(poly_eval(sqfree, hi, &bnd_hi)) <= 1e-13 * std::max(1.0, bnd_hi)) {
    roots.push_back(hi);
  }
  const int32_t v_lo = sturm_sign_variations(chain, lo);
  const int32_t v_hi = sturm_sign_variations(chain, hi);
  if (v_lo > v_hi) stack.push_back({lo, hi, v_lo, v_hi, 0});

  while (!stack.empty()) {
    const Span sp = stack.back();
    stack.pop_back();
    const int32_t count = sp.va - sp.vb;
    if (count <= 0) continue;
    const double fa = poly_eval(sqfree, sp.a);
    const double fb = poly_eval(sqfree, sp.b);
    if (count == 1 && ((fa <= 0.0 && fb >= 0.0) || (fa >= 0.0 && fb <= 0.0))) {
      roots.push_back(polish_simple_root(sqfree, df, sp.a, sp.b));
      continue;
    }
    const double mid = 0.5 * (sp.a + sp.b);
    if (sp.depth >= 60 || !(mid > sp.a && mid < sp.b)) {
      roots.push_back(mid);
      continue;
    }
    double bnd_m = 0.0;
    const double fm = poly_eval(sqfree, mid, &bnd_m);
    if (std::fabs(fm) <= 1e-14 * std::max(1.0, bnd_m)) {
      roots.push_back(mid);
      const double eps = std::max(1e-11 * std::max(1.0, std::fabs(mid)), 1e-13 * (sp.b - sp.a));
      const double left_end = std::max(sp.a, mid - eps);
      const double right_beg = std::min(sp.b, mid + eps);
      if (right_beg < sp.b) {
        const int32_t vr = sturm_sign_variations(chain, right_beg);
        if (vr > sp.vb) stack.push_back({right_beg, sp.b, vr, sp.vb, sp.depth + 1});
      }
      if (sp.a < left_end) {
        const int32_t vl = sturm_sign_variations(chain, left_end);
        if (sp.va > vl) stack.push_back({sp.a, left_end, sp.va, vl, sp.depth + 1});
      }
      continue;
    }
    const int32_t vm = sturm_sign_variations(chain, mid);
    if (vm > sp.vb) stack.push_back({mid, sp.b, vm, sp.vb, sp.depth + 1});
    if (sp.va > vm) stack.push_back({sp.a, mid, sp.va, vm, sp.depth + 1});
  }
}

void isolate_polynomial_roots_recursive(const Poly& raw, double lo, double hi, int32_t depth,
                                        std::vector<double>& roots,
                                        std::vector<bool>& is_multiple) {
  Poly p = poly_normalized(raw, 1e-13);
  if (p.size() <= 1) return;
  if (lo > hi) {
    double max_ratio = 0.0;
    const double lead = std::fabs(p.back());
    for (std::size_t i = 0; i + 1 < p.size(); ++i) {
      max_ratio = std::max(max_ratio, std::fabs(p[i]) / lead);
    }
    const double bound = std::min(1.0 + max_ratio, 1e7);
    lo = -bound;
    hi = bound;
  }
  const Poly dp = poly_deriv(p);
  const Poly g = poly_gcd(p, dp, 1e-8);
  Poly sqfree = p;
  if (g.size() > 1) {
    Poly q, r;
    if (poly_divmod(p, g, q, r) && !q.empty()) sqfree = poly_normalized(std::move(q), 1e-12);
  }
  std::vector<double> simple_roots;
  sturm_isolate_sqfree(sqfree, lo, hi, simple_roots);

  // Also isolate critical points (roots of P') to guarantee catching all even-multiplicity
  // and near-double roots even when floating-point rounding perturbs P slightly above zero.
  std::vector<double> crit_roots;
  std::vector<bool> crit_mult;
  if (depth < 4 && dp.size() > 1) {
    isolate_polynomial_roots_recursive(dp, lo, hi, depth + 1, crit_roots, crit_mult);
  }

  // Combine simple roots + critical points that nearly vanish in P + sign-change brackets
  // between consecutive critical points (Rolle's theorem guarantee).
  struct Cand {
    double r;
    bool mult;
  };
  std::vector<Cand> cands;
  for (double r : simple_roots) {
    double dbnd = 0.0;
    const double dv = poly_eval(dp, r, &dbnd);
    const bool mult = std::fabs(dv) <= 1e-6 * std::max(1.0, dbnd);
    cands.push_back({r, mult});
  }
  for (double r : crit_roots) {
    double pbnd = 0.0;
    const double pv = poly_eval(p, r, &pbnd);
    if (std::fabs(pv) <= 1e-7 * std::max(1.0, pbnd)) {
      cands.push_back({r, true});
    }
  }
  // Rolle brackets on monotone intervals between critical points.
  std::vector<double> breaks;
  breaks.push_back(lo);
  for (double c : crit_roots) {
    if (c > lo && c < hi) breaks.push_back(c);
  }
  breaks.push_back(hi);
  std::sort(breaks.begin(), breaks.end());
  for (std::size_t i = 0; i + 1 < breaks.size(); ++i) {
    const double a = breaks[i], b = breaks[i + 1];
    if (!(b > a)) continue;
    const double fa = poly_eval(p, a);
    const double fb = poly_eval(p, b);
    if ((fa < 0.0 && fb > 0.0) || (fa > 0.0 && fb < 0.0)) {
      const double r = polish_simple_root(p, dp, a, b);
      double dbnd = 0.0;
      const double dv = poly_eval(dp, r, &dbnd);
      cands.push_back({r, std::fabs(dv) <= 1e-6 * std::max(1.0, dbnd)});
    }
  }

  std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.r < b.r; });
  for (const Cand& c : cands) {
    if (c.r < lo - 1e-11 || c.r > hi + 1e-11) continue;
    const double clamped = std::clamp(c.r, lo, hi);
    if (!roots.empty() &&
        std::fabs(clamped - roots.back()) <= 1e-7 * std::max(1.0, std::fabs(clamped))) {
      is_multiple.back() = is_multiple.back() || c.mult;
      continue;
    }
    roots.push_back(clamped);
    is_multiple.push_back(c.mult);
  }
}

// ============================================================================
// Section 3: Closed-form geometry helpers, point inversion, and quadric pencils
// ============================================================================

struct ClosedFrame {
  ClosedForm kind = ClosedForm::kNone;
  double origin[3]{};
  double e1[3]{};
  double e2[3]{};
  double axis[3]{};
  double s0 = 0.0;  // radius / r0 / major_r
  double s1 = 0.0;  // slope / minor_r
  double inv_mat[9]{};
  bool valid_frame = false;
  bool orthonormal = false;
};

bool extract_closed_frame(const CadGeometry& geom, int32_t node_id, ClosedFrame& out) noexcept {
  out = ClosedFrame{};
  const Node& n = geom.node(node_id);
  if (n.closed == ClosedForm::kNone || n.closed == ClosedForm::kLineRevolution) return false;
  out.kind = n.closed;
  const double* d = n.closed_data;
  for (int i = 0; i < 3; ++i) {
    out.origin[i] = d[i];
    out.e1[i] = d[3 + i];
    out.e2[i] = d[6 + i];
    out.axis[i] = d[9 + i];
  }
  if (out.kind == ClosedForm::kPlane) {
    double cr[3];
    cross3(out.e1, out.e2, cr);
    if (!normalize3(cr, out.axis)) return false;
  } else {
    out.s0 = d[12];
    if (out.kind == ClosedForm::kCone || out.kind == ClosedForm::kTorus) out.s1 = d[13];
  }
  double mat[9];
  for (int r = 0; r < 3; ++r) {
    mat[3 * r + 0] = out.e1[r];
    mat[3 * r + 1] = out.e2[r];
    mat[3 * r + 2] = out.axis[r];
  }
  out.valid_frame = invert_dense_matrix(3, mat, out.inv_mat);
  if (!out.valid_frame) return false;
  out.orthonormal = std::fabs(dot3(out.e1, out.e1) - 1.0) <= 1e-10 &&
                    std::fabs(dot3(out.e2, out.e2) - 1.0) <= 1e-10 &&
                    std::fabs(dot3(out.axis, out.axis) - 1.0) <= 1e-10 &&
                    std::fabs(dot3(out.e1, out.e2)) <= 1e-10 &&
                    std::fabs(dot3(out.e1, out.axis)) <= 1e-10 &&
                    std::fabs(dot3(out.e2, out.axis)) <= 1e-10;
  return true;
}

void world_to_local(const ClosedFrame& f, const double p[3], double x[3]) noexcept {
  const double rel[3] = {p[0] - f.origin[0], p[1] - f.origin[1], p[2] - f.origin[2]};
  for (int r = 0; r < 3; ++r) {
    x[r] = f.inv_mat[3 * r + 0] * rel[0] + f.inv_mat[3 * r + 1] * rel[1] +
           f.inv_mat[3 * r + 2] * rel[2];
  }
}

void world_vec_to_local(const ClosedFrame& f, const double v[3], double x[3]) noexcept {
  for (int r = 0; r < 3; ++r) {
    x[r] = f.inv_mat[3 * r + 0] * v[0] + f.inv_mat[3 * r + 1] * v[1] + f.inv_mat[3 * r + 2] * v[2];
  }
}

void invert_closed_point(const ClosedFrame& f, const double p[3], const double b_lo[2],
                         const double b_hi[2], const double period[2], double tol,
                         std::vector<std::array<double, 2>>& uv_list) {
  uv_list.clear();
  if (!f.valid_frame) return;
  double x[3];
  world_to_local(f, p, x);
  const double scale = std::max(1.0, norm3(p));
  const double p_u = period[0] > 0.0 ? period[0] : kTwoPi;
  const double p_v = period[1] > 0.0 ? period[1] : kTwoPi;
  std::vector<double> us, vs;

  switch (f.kind) {
    case ClosedForm::kPlane: {
      if (std::fabs(x[2]) > tol * scale) return;
      if (x[0] >= b_lo[0] - tol && x[0] <= b_hi[0] + tol && x[1] >= b_lo[1] - tol &&
          x[1] <= b_hi[1] + tol) {
        uv_list.push_back({std::clamp(x[0], b_lo[0], b_hi[0]), std::clamp(x[1], b_lo[1], b_hi[1])});
      }
      return;
    }
    case ClosedForm::kCylinder: {
      const double rho = std::hypot(x[0], x[1]);
      if (std::fabs(rho - std::fabs(f.s0)) > tol * std::max(scale, std::fabs(f.s0))) return;
      if (x[2] < b_lo[1] - tol || x[2] > b_hi[1] + tol) return;
      const double sgn = f.s0 >= 0.0 ? 1.0 : -1.0;
      const double u0 = std::atan2(sgn * x[1], sgn * x[0]);
      enumerate_periodic_in_range(u0, p_u, b_lo[0], b_hi[0], tol, us);
      const double v = std::clamp(x[2], b_lo[1], b_hi[1]);
      for (double u : us)
        uv_list.push_back({u, v});
      return;
    }
    case ClosedForm::kCone: {
      const double v = x[2];
      if (v < b_lo[1] - tol || v > b_hi[1] + tol) return;
      const double r_v = f.s0 + v * f.s1;
      const double rho = std::hypot(x[0], x[1]);
      if (std::fabs(rho - std::fabs(r_v)) > tol * std::max(scale, std::fabs(r_v))) return;
      const double vc = std::clamp(v, b_lo[1], b_hi[1]);
      if (std::fabs(r_v) <= 1e-11) {
        uv_list.push_back({0.5 * (b_lo[0] + b_hi[0]), vc});
        return;
      }
      const double sgn = r_v >= 0.0 ? 1.0 : -1.0;
      const double u0 = std::atan2(sgn * x[1], sgn * x[0]);
      enumerate_periodic_in_range(u0, p_u, b_lo[0], b_hi[0], tol, us);
      for (double u : us)
        uv_list.push_back({u, vc});
      return;
    }
    case ClosedForm::kSphere: {
      const double rad = std::fabs(f.s0);
      const double len = norm3(x);
      if (std::fabs(len - rad) > tol * std::max(scale, rad) || !(rad > 0.0)) return;
      const double sgn = f.s0 >= 0.0 ? 1.0 : -1.0;
      const double sv = std::clamp((sgn * x[2]) / rad, -1.0, 1.0);
      const double v0 = std::asin(sv);
      const double u0 = (std::hypot(x[0], x[1]) > 1e-12 * rad) ? std::atan2(sgn * x[1], sgn * x[0])
                                                               : 0.5 * (b_lo[0] + b_hi[0]);
      const double pairs[2][2] = {{u0, v0}, {u0 + kPi, kPi - v0}};
      for (int branch = 0; branch < 2; ++branch) {
        enumerate_periodic_in_range(pairs[branch][0], p_u, b_lo[0], b_hi[0], tol, us);
        enumerate_periodic_in_range(pairs[branch][1], p_v, b_lo[1], b_hi[1], tol, vs);
        for (double u : us) {
          for (double v : vs) {
            uv_list.push_back({u, v});
          }
        }
      }
      return;
    }
    case ClosedForm::kTorus: {
      const double R = f.s0, r = f.s1;
      const double rho = std::hypot(x[0], x[1]);
      for (int sign = 0; sign < 2; ++sign) {
        if (sign == 1 && R > std::fabs(r) + 1e-12) continue;
        const double signed_rho = (sign == 0) ? rho : -rho;
        const double tube = std::hypot(signed_rho - R, x[2]);
        if (std::fabs(tube - std::fabs(r)) > tol * std::max({scale, std::fabs(R), std::fabs(r)})) {
          continue;
        }
        const double u0 = (rho > 1e-12)
                              ? std::atan2(sign == 0 ? x[1] : -x[1], sign == 0 ? x[0] : -x[0])
                              : 0.5 * (b_lo[0] + b_hi[0]);
        const double rsgn = r >= 0.0 ? 1.0 : -1.0;
        const double v0 = std::atan2(rsgn * x[2], rsgn * (signed_rho - R));
        enumerate_periodic_in_range(u0, p_u, b_lo[0], b_hi[0], tol, us);
        enumerate_periodic_in_range(v0, p_v, b_lo[1], b_hi[1], tol, vs);
        for (double u : us) {
          for (double v : vs) {
            uv_list.push_back({u, v});
          }
        }
      }
      return;
    }
    case ClosedForm::kLineRevolution:
    case ClosedForm::kNone:
      return;
  }
}

// Builds homogeneous 4x4 symmetric matrix Q in world coordinates for Cylinder, Cone, or Sphere.
bool build_quadric_matrix(const ClosedFrame& f, double q_world[16]) noexcept {
  if (!f.valid_frame) return false;
  double ql[16]{};
  switch (f.kind) {
    case ClosedForm::kCylinder:
      ql[0] = 1.0;
      ql[5] = 1.0;
      ql[15] = -(f.s0 * f.s0);
      break;
    case ClosedForm::kSphere:
      ql[0] = 1.0;
      ql[5] = 1.0;
      ql[10] = 1.0;
      ql[15] = -(f.s0 * f.s0);
      break;
    case ClosedForm::kCone:
      ql[0] = 1.0;
      ql[5] = 1.0;
      ql[10] = -(f.s1 * f.s1);
      ql[11] = -(f.s0 * f.s1);
      ql[14] = -(f.s0 * f.s1);
      ql[15] = -(f.s0 * f.s0);
      break;
    default:
      return false;
  }
  // T maps world homogeneous [P; 1] -> local [M^-1 (P - O); 1].
  double t[16]{};
  for (int r = 0; r < 3; ++r) {
    double shift = 0.0;
    for (int c = 0; c < 3; ++c) {
      t[4 * r + c] = f.inv_mat[3 * r + c];
      shift -= f.inv_mat[3 * r + c] * f.origin[c];
    }
    t[4 * r + 3] = shift;
  }
  t[15] = 1.0;
  // Q_world = T^T * Q_local * T.
  double tmp[16]{};
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      double s = 0.0;
      for (int k = 0; k < 4; ++k)
        s += ql[4 * i + k] * t[4 * k + j];
      tmp[4 * i + j] = s;
    }
  }
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      double s = 0.0;
      for (int k = 0; k < 4; ++k)
        s += t[4 * k + i] * tmp[4 * k + j];
      q_world[4 * i + j] = s;
    }
  }
  return true;
}

double eval_quadric_point(const double q[16], const double p[3]) noexcept {
  const double v[4] = {p[0], p[1], p[2], 1.0};
  double sum = 0.0;
  for (int i = 0; i < 4; ++i) {
    double row = 0.0;
    for (int j = 0; j < 4; ++j)
      row += q[4 * i + j] * v[j];
    sum += v[i] * row;
  }
  return sum;
}

// Exact degree-4 polynomial det(lambda * Q1 - Q2) via 4x4 cofactor expansion in Poly.
Poly quadric_pencil_determinant(const double q1[16], const double q2[16]) {
  auto entry = [&](int r, int c) -> Poly { return {-q2[4 * r + c], q1[4 * r + c]}; };
  auto det3 = [&](int r0, int r1, int r2, int c0, int c1, int c2) -> Poly {
    Poly t0 = poly_mul(entry(r0, c0), poly_sub(poly_mul(entry(r1, c1), entry(r2, c2)),
                                               poly_mul(entry(r1, c2), entry(r2, c1))));
    Poly t1 = poly_mul(entry(r0, c1), poly_sub(poly_mul(entry(r1, c0), entry(r2, c2)),
                                               poly_mul(entry(r1, c2), entry(r2, c0))));
    Poly t2 = poly_mul(entry(r0, c2), poly_sub(poly_mul(entry(r1, c0), entry(r2, c1)),
                                               poly_mul(entry(r1, c1), entry(r2, c0))));
    return poly_add(poly_sub(t0, t1), t2);
  };
  Poly acc;
  for (int c = 0; c < 4; ++c) {
    int cols[3];
    for (int k = 0, idx = 0; k < 4; ++k) {
      if (k != c) cols[idx++] = k;
    }
    Poly term = poly_mul(entry(0, c), det3(1, 2, 3, cols[0], cols[1], cols[2]));
    acc = (c % 2 == 0) ? poly_add(acc, term) : poly_sub(acc, term);
  }
  return acc;
}

// Intersects line L(t) = p0 + t * dir with quadric Q (returns 0, 1, or 2 roots + double flag).
void intersect_line_quadric(const double p0[3], const double dir[3], const double q[16],
                            std::vector<double>& ts, bool& is_tangent) {
  ts.clear();
  is_tangent = false;
  const double v0[4] = {p0[0], p0[1], p0[2], 1.0};
  const double vd[4] = {dir[0], dir[1], dir[2], 0.0};
  double a = 0.0, b = 0.0, c = 0.0;
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      const double qij = q[4 * i + j];
      a += vd[i] * qij * vd[j];
      b += vd[i] * qij * v0[j];
      c += v0[i] * qij * v0[j];
    }
  }
  const double scale = std::max({1.0, std::fabs(a), std::fabs(b), std::fabs(c)});
  if (std::fabs(a) <= 1e-13 * scale) {
    if (std::fabs(b) > 1e-13 * scale) ts.push_back(-c / (2.0 * b));
    return;
  }
  const double disc = b * b - a * c;
  if (disc < -1e-11 * scale * scale) return;
  if (std::fabs(disc) <= 1e-11 * scale * scale) {
    is_tangent = true;
    ts.push_back(-b / a);
    return;
  }
  const double sd = std::sqrt(disc);
  ts.push_back((-b - sd) / a);
  ts.push_back((-b + sd) / a);
}

// Converts trigonometric polynomial sum_{a+b<=2} c_ab cos^a(theta) sin^b(theta) into degree-4
// polynomial in t = tan(theta/2) multiplied by (1 + t^2)^2.
Poly trig_deg2_to_half_angle_poly(double c0, double cc, double cs, double ccc, double ccs,
                                  double css) {
  const Poly one_p_t2 = {1.0, 0.0, 1.0};
  const Poly one_m_t2 = {1.0, 0.0, -1.0};
  const Poly two_t = {0.0, 2.0};
  const Poly p_sq = poly_mul(one_p_t2, one_p_t2);
  const Poly c_sq = poly_mul(one_m_t2, one_m_t2);
  const Poly s_sq = poly_mul(two_t, two_t);
  const Poly c_s = poly_mul(one_m_t2, two_t);
  const Poly c_p = poly_mul(one_m_t2, one_p_t2);
  const Poly s_p = poly_mul(two_t, one_p_t2);
  Poly out(5, 0.0);
  auto accum = [&](const Poly& basis, double w) {
    for (std::size_t i = 0; i < basis.size(); ++i)
      out[i] += w * basis[i];
  };
  accum(p_sq, c0);
  accum(c_p, cc);
  accum(s_p, cs);
  accum(c_sq, ccc);
  accum(c_s, ccs);
  accum(s_sq, css);
  return out;
}

// Intersects a 3D circle C(theta) = center + radius*(cos(theta)*ea + sin(theta)*eb)
// with a torus (ClosedFrame) via exact degree-4 Sturm reduction in t = tan(theta/2).
void intersect_circle_torus_sturm(const double center[3], double radius, const double ea[3],
                                  const double eb[3], const ClosedFrame& torus,
                                  std::vector<double>& angles, std::vector<bool>& multiple) {
  angles.clear();
  multiple.clear();
  if (!torus.orthonormal) return;
  const double rel[3] = {center[0] - torus.origin[0], center[1] - torus.origin[1],
                         center[2] - torus.origin[2]};
  const double a0 = dot3(rel, rel) + radius * radius;
  const double ac = 2.0 * radius * dot3(rel, ea);
  const double as = 2.0 * radius * dot3(rel, eb);
  const double z0 = dot3(rel, torus.axis);
  const double zc = radius * dot3(ea, torus.axis);
  const double zs = radius * dot3(eb, torus.axis);
  const double R = torus.s0, r = torus.s1;
  const double dR2 = R * R - r * r;

  // W(t) = (1+t^2)*a0 + (1-t^2)*ac + 2t*as; Z(t) = (1+t^2)*z0 + (1-t^2)*zc + 2t*zs.
  const Poly W = {a0 + ac, 2.0 * as, a0 - ac};
  const Poly Z = {z0 + zc, 2.0 * zs, z0 - zc};
  const Poly one_p_t2 = {1.0, 0.0, 1.0};
  Poly term1 = poly_add(W, poly_mul({dR2}, one_p_t2));
  Poly lhs = poly_mul(term1, term1);
  Poly rhs = poly_mul({4.0 * R * R}, poly_sub(poly_mul(W, one_p_t2), poly_mul(Z, Z)));
  Poly P4 = poly_sub(lhs, rhs);

  std::vector<double> t_roots;
  std::vector<bool> t_mult;
  isolate_polynomial_roots_sturm(P4, 1.0, -1.0, t_roots, &t_mult);
  for (std::size_t i = 0; i < t_roots.size(); ++i) {
    angles.push_back(2.0 * std::atan(t_roots[i]));
    multiple.push_back(t_mult[i]);
  }
  // Explicitly check theta = pi (t -> infinity).
  const double p_pi[3] = {center[0] - radius * ea[0], center[1] - radius * ea[1],
                          center[2] - radius * ea[2]};
  double xl[3];
  world_to_local(torus, p_pi, xl);
  const double rho = std::hypot(xl[0], xl[1]);
  const double f_pi = std::min(std::fabs(std::hypot(rho - R, xl[2]) - std::fabs(r)),
                               std::fabs(std::hypot(-rho - R, xl[2]) - std::fabs(r)));
  if (f_pi <= 1e-7 * std::max({1.0, std::fabs(R), std::fabs(r)})) {
    angles.push_back(kPi);
    multiple.push_back(false);
  }
}

// Intersects a 3D line L(v) = p0 + v * dir with a torus via exact degree-4 Sturm reduction.
void intersect_line_torus_sturm(const double p0[3], const double dir[3], const ClosedFrame& torus,
                                double v_lo, double v_hi, std::vector<double>& vs,
                                std::vector<bool>& multiple) {
  vs.clear();
  multiple.clear();
  double o[3], d[3];
  world_to_local(torus, p0, o);
  world_vec_to_local(torus, dir, d);
  const double R = torus.s0, r = torus.s1;
  // |o + v d|^2 = c0 + c1 v + c2 v^2; z(v) = o[2] + v d[2].
  const Poly sq = {dot3(o, o), 2.0 * dot3(o, d), dot3(d, d)};
  const Poly z = {o[2], d[2]};
  const Poly xy_sq = poly_sub(sq, poly_mul(z, z));
  const Poly shifted = poly_add(sq, {R * R - r * r});
  const Poly P4 = poly_sub(poly_mul(shifted, shifted), poly_mul({4.0 * R * R}, xy_sq));
  isolate_polynomial_roots_sturm(P4, v_lo, v_hi, vs, &multiple);
}

// Intersects a 3D circle C(theta) = center + radius*(cos*ea + sin*eb) with quadric Q via degree-4
// Sturm.
void intersect_circle_quadric_sturm(const double center[3], double radius, const double ea[3],
                                    const double eb[3], const double q[16],
                                    std::vector<double>& angles, std::vector<bool>& multiple) {
  angles.clear();
  multiple.clear();
  const double vc[4] = {center[0], center[1], center[2], 1.0};
  const double va[4] = {radius * ea[0], radius * ea[1], radius * ea[2], 0.0};
  const double vb[4] = {radius * eb[0], radius * eb[1], radius * eb[2], 0.0};
  auto qform = [&](const double u[4], const double w[4]) {
    double s = 0.0;
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j)
        s += u[i] * q[4 * i + j] * w[j];
    return s;
  };
  const double c0 = qform(vc, vc);
  const double cc = 2.0 * qform(vc, va);
  const double cs = 2.0 * qform(vc, vb);
  const double ccc = qform(va, va);
  const double ccs = 2.0 * qform(va, vb);
  const double css = qform(vb, vb);
  const Poly P4 = trig_deg2_to_half_angle_poly(c0, cc, cs, ccc, ccs, css);
  std::vector<double> t_roots;
  std::vector<bool> t_mult;
  isolate_polynomial_roots_sturm(P4, 1.0, -1.0, t_roots, &t_mult);
  for (std::size_t i = 0; i < t_roots.size(); ++i) {
    angles.push_back(2.0 * std::atan(t_roots[i]));
    multiple.push_back(t_mult[i]);
  }
  const double p_pi[3] = {center[0] - radius * ea[0], center[1] - radius * ea[1],
                          center[2] - radius * ea[2]};
  const double f_pi = std::fabs(eval_quadric_point(q, p_pi));
  const double qscale = std::max({1.0, std::fabs(c0), std::fabs(ccc), std::fabs(css)});
  if (f_pi <= 1e-7 * qscale) {
    angles.push_back(kPi);
    multiple.push_back(false);
  }
}

void add_seed_if_valid(const CadGeometry& geom, int32_t s1, int32_t s2, const double b1_lo[2],
                       const double b1_hi[2], const double b2_lo[2], const double b2_hi[2],
                       const double q_cand[4], bool singular_hint, EvaluationWorkspace& ws,
                       std::vector<SsiSeed>& seeds) {
  const double blo[4] = {b1_lo[0], b1_lo[1], b2_lo[0], b2_lo[1]};
  const double bhi[4] = {b1_hi[0], b1_hi[1], b2_hi[0], b2_hi[1]};
  if (!inside_box4(q_cand, blo, bhi, 1e-6)) return;
  double q[4];
  for (int k = 0; k < 4; ++k)
    q[k] = std::clamp(q_cand[k], blo[k], bhi[k]);
  double j1[9], j2[9];
  if (!geom.jets(s1, q, 1, j1, ws) || !geom.jets(s2, q + 2, 1, j2, ws)) return;
  const double scale = std::max({1.0, norm3(j1), norm3(j2)});
  if (dist3(j1, j2) > 1e-4 * scale) return;

  double m1[3], m2[3], n1[3], n2[3], nc[3];
  cross3(j1 + 3, j1 + 6, m1);
  cross3(j2 + 3, j2 + 6, m2);
  bool near_sing = singular_hint;
  if (normalize3(m1, n1) && normalize3(m2, n2)) {
    cross3(n1, n2, nc);
    if (norm3(nc) < 1e-4) near_sing = true;
  } else {
    near_sing = true;
  }

  if (!near_sing) {
    double p_pt[3], t3[3], dq[4];
    if (compute_ssi_tangent(geom, s1, s2, q, +1, ws, p_pt, t3, dq)) {
      int32_t axis = 0;
      for (int32_t k = 1; k < 4; ++k) {
        if (std::fabs(dq[k]) > std::fabs(dq[axis])) axis = k;
      }
      double q_pol[4] = {q[0], q[1], q[2], q[3]};
      if (newton_polish_ssi_slice(geom, s1, s2, axis, q_pol[axis], q_pol, ws) &&
          inside_box4(q_pol, blo, bhi, 1e-8)) {
        for (int k = 0; k < 4; ++k)
          q[k] = std::clamp(q_pol[k], blo[k], bhi[k]);
      }
    }
  }
  SsiSeed s;
  for (int k = 0; k < 4; ++k)
    s.q[k] = clean_zero(q[k]);
  s.is_singular_hint = near_sing;
  seeds.push_back(s);
}

void emit_seeds_for_3d_point(const CadGeometry& geom, int32_t s1, const ClosedFrame& f1,
                             const double b1_lo[2], const double b1_hi[2], const double p1[2],
                             int32_t s2, const ClosedFrame& f2, const double b2_lo[2],
                             const double b2_hi[2], const double p2[2], const double pt[3],
                             bool singular_hint, EvaluationWorkspace& ws,
                             std::vector<SsiSeed>& seeds) {
  std::vector<std::array<double, 2>> uvs1, uvs2;
  invert_closed_point(f1, pt, b1_lo, b1_hi, p1, 1e-5, uvs1);
  if (uvs1.empty()) return;
  invert_closed_point(f2, pt, b2_lo, b2_hi, p2, 1e-5, uvs2);
  if (uvs2.empty()) return;
  for (const auto& uv1 : uvs1) {
    for (const auto& uv2 : uvs2) {
      const double q[4] = {uv1[0], uv1[1], uv2[0], uv2[1]};
      add_seed_if_valid(geom, s1, s2, b1_lo, b1_hi, b2_lo, b2_hi, q, singular_hint, ws, seeds);
    }
  }
}

void emit_seeds_from_s1_uv(const CadGeometry& geom, int32_t s1, const double b1_lo[2],
                           const double b1_hi[2], int32_t s2, const ClosedFrame& f2,
                           const double b2_lo[2], const double b2_hi[2], const double p2[2],
                           double u1, double v1, bool singular_hint, EvaluationWorkspace& ws,
                           std::vector<SsiSeed>& seeds) {
  if (u1 < b1_lo[0] - 1e-6 || u1 > b1_hi[0] + 1e-6 || v1 < b1_lo[1] - 1e-6 ||
      v1 > b1_hi[1] + 1e-6) {
    return;
  }
  const double uv1[2] = {std::clamp(u1, b1_lo[0], b1_hi[0]), std::clamp(v1, b1_lo[1], b1_hi[1])};
  double pt[3];
  if (!geom.jets(s1, uv1, 0, pt, ws)) return;
  std::vector<std::array<double, 2>> uvs2;
  invert_closed_point(f2, pt, b2_lo, b2_hi, p2, 1e-5, uvs2);
  for (const auto& uv2 : uvs2) {
    const double q[4] = {uv1[0], uv1[1], uv2[0], uv2[1]};
    add_seed_if_valid(geom, s1, s2, b1_lo, b1_hi, b2_lo, b2_hi, q, singular_hint, ws, seeds);
  }
}

// ============================================================================
// Section 4: Coincident / Overlapping Curved Surface Certification
// ============================================================================

// Evaluates centered-form interval enclosure of R(q1) = S1(q1) - S2(m2 + J_phi*(q1 - m1))
// over box [lo1, hi1]. Verifies 0 in R(m1) and 0 in R(box) and outputs upper bound on |R|.
bool verify_overlap_cell_interval(const CadGeometry& geom, int32_t s1, int32_t s2,
                                  const double lo1[2], const double hi1[2], const double m2[2],
                                  const double jphi[4], IntervalEvaluationWorkspace& ws,
                                  double& residual_upper_out) {
  const double m1[2] = {interval_midpoint({lo1[0], hi1[0]}), interval_midpoint({lo1[1], hi1[1]})};
  double s1m_lo[9], s1m_hi[9], s2m_lo[9], s2m_hi[9];
  if (!eval_interval_jets_tight(geom, s1, m1, m1, 1, s1m_lo, s1m_hi, ws) ||
      !eval_interval_jets_tight(geom, s2, m2, m2, 1, s2m_lo, s2m_hi, ws)) {
    return false;
  }
  for (int c = 0; c < 3; ++c) {
    const Interval r0 = subtract(Interval{s1m_lo[c], s1m_hi[c]}, Interval{s2m_lo[c], s2m_hi[c]});
    if (!finite(r0) || !interval_contains_zero(r0)) return false;
  }
  const Interval du = subtract(Interval{lo1[0], hi1[0]}, point(m1[0]));
  const Interval dv = subtract(Interval{lo1[1], hi1[1]}, point(m1[1]));
  const Interval u2_iv =
      add(point(m2[0]), add(multiply(point(jphi[0]), du), multiply(point(jphi[1]), dv)));
  const Interval v2_iv =
      add(point(m2[1]), add(multiply(point(jphi[2]), du), multiply(point(jphi[3]), dv)));
  if (!finite(u2_iv) || !finite(v2_iv)) return false;
  const double lo2[2] = {u2_iv.lower, v2_iv.lower};
  const double hi2[2] = {u2_iv.upper, v2_iv.upper};

  double b1_lo[9], b1_hi[9], b2_lo[9], b2_hi[9];
  if (!eval_interval_jets_tight(geom, s1, lo1, hi1, 1, b1_lo, b1_hi, ws) ||
      !eval_interval_jets_tight(geom, s2, lo2, hi2, 1, b2_lo, b2_hi, ws)) {
    return false;
  }
  IntervalVector res;
  for (int c = 0; c < 3; ++c) {
    const Interval r0 = subtract(Interval{s1m_lo[c], s1m_hi[c]}, Interval{s2m_lo[c], s2m_hi[c]});
    const Interval s1u{b1_lo[3 + c], b1_hi[3 + c]};
    const Interval s1v{b1_lo[6 + c], b1_hi[6 + c]};
    const Interval s2u{b2_lo[3 + c], b2_hi[3 + c]};
    const Interval s2v{b2_lo[6 + c], b2_hi[6 + c]};
    const Interval dr_du =
        subtract(s1u, add(multiply(s2u, point(jphi[0])), multiply(s2v, point(jphi[2]))));
    const Interval dr_dv =
        subtract(s1v, add(multiply(s2u, point(jphi[1])), multiply(s2v, point(jphi[3]))));
    res[c] = add(r0, add(multiply(dr_du, du), multiply(dr_dv, dv)));
    if (!finite(res[c]) || !interval_contains_zero(res[c])) return false;
  }
  residual_upper_out = norm_upper(res);
  return std::isfinite(residual_upper_out);
}

bool ssi_node_coeffs_exact(const CadGeometry& geom, int32_t node, const double* coeff_lo,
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
    if (!ssi_node_coeffs_exact(geom, static_cast<int32_t>(nd.integers[0]), coeff_lo, coeff_hi,
                               coeff_count, depth + 1)) {
      return false;
    }
  }
  if (has_child1 && nd.integer_count >= 2) {
    if (!ssi_node_coeffs_exact(geom, static_cast<int32_t>(nd.integers[1]), coeff_lo, coeff_hi,
                               coeff_count, depth + 1)) {
      return false;
    }
  }
  return true;
}

bool compute_reparam_jacobian(const CadGeometry& geom, int32_t s1, const double uv1[2], int32_t s2,
                              const double uv2[2], EvaluationWorkspace& ws, double jphi[4],
                              int8_t& normal_sign) {
  double j1[9], j2[9];
  if (!geom.jets(s1, uv1, 1, j1, ws) || !geom.jets(s2, uv2, 1, j2, ws)) return false;
  double m1[3], m2[3], n1[3], n2[3];
  cross3(j1 + 3, j1 + 6, m1);
  cross3(j2 + 3, j2 + 6, m2);
  if (!normalize3(m1, n1) || !normalize3(m2, n2)) return false;
  const double nd = dot3(n1, n2);
  if (std::fabs(nd) < 0.999999) return false;
  normal_sign = nd >= 0.0 ? static_cast<int8_t>(1) : static_cast<int8_t>(-1);

  const double *s1u = j1 + 3, *s1v = j1 + 6, *s2u = j2 + 3, *s2v = j2 + 6;
  const double g2[4] = {dot3(s2u, s2u), dot3(s2u, s2v), dot3(s2u, s2v), dot3(s2v, s2v)};
  const double b_u[2] = {dot3(s2u, s1u), dot3(s2v, s1u)};
  const double b_v[2] = {dot3(s2u, s1v), dot3(s2v, s1v)};
  double col0[2], col1[2];
  if (!solve_dense_linear(2, g2, b_u, col0) || !solve_dense_linear(2, g2, b_v, col1)) return false;
  jphi[0] = col0[0];
  jphi[1] = col1[0];
  jphi[2] = col0[1];
  jphi[3] = col1[1];
  const double det = jphi[0] * jphi[3] - jphi[1] * jphi[2];
  return std::isfinite(det) && std::fabs(det) > 1e-12;
}

bool check_closed_carrier_coincidence(const CadGeometry& geom, int32_t s1, const ClosedFrame& f1,
                                      const double b1_lo[2], const double b1_hi[2],
                                      const double p1[2], int32_t s2, const ClosedFrame& f2,
                                      const double b2_lo[2], const double b2_hi[2],
                                      const double p2[2], IntervalEvaluationWorkspace& iv_ws,
                                      SsiOverlapCertificate& out) {
  if (f1.kind != f2.kind || !f1.orthonormal || !f2.orthonormal) return false;
  const double dom_ext = std::max({1.0, std::fabs(b1_lo[0]), std::fabs(b1_hi[0]),
                                   std::fabs(b1_lo[1]), std::fabs(b1_hi[1]), std::fabs(b2_lo[0]),
                                   std::fabs(b2_hi[0]), std::fabs(b2_lo[1]), std::fabs(b2_hi[1])});
  const double scale = std::max({1.0, norm3(f1.origin), norm3(f2.origin), std::fabs(f1.s0),
                                 std::fabs(f2.s0), std::fabs(f1.s1), std::fabs(f2.s1)});
  const double tol = 1e-13 * scale;
  const double ang_tol = 1e-13;
  const double d_orig[3] = {f2.origin[0] - f1.origin[0], f2.origin[1] - f1.origin[1],
                            f2.origin[2] - f1.origin[2]};
  double cr[3];
  cross3(f1.axis, f2.axis, cr);
  const double axis_sin = norm3(cr);

  double domain_err = 0.0;
  switch (f1.kind) {
    case ClosedForm::kPlane: {
      if (axis_sin > ang_tol) return false;
      const double gap = std::fabs(dot3(d_orig, f1.axis));
      if (gap > tol) return false;
      const double r_max = std::hypot(std::max(std::fabs(b1_lo[0]), std::fabs(b1_hi[0])),
                                      std::max(std::fabs(b1_lo[1]), std::fabs(b1_hi[1])));
      domain_err = geometry::next_up(gap + geometry::next_up(axis_sin * r_max));
      break;
    }
    case ClosedForm::kCylinder: {
      if (axis_sin > ang_tol) return false;
      const double axial = dot3(d_orig, f1.axis);
      const double perp[3] = {d_orig[0] - axial * f1.axis[0], d_orig[1] - axial * f1.axis[1],
                              d_orig[2] - axial * f1.axis[2]};
      const double off = norm3(perp);
      const double dr = std::fabs(std::fabs(f1.s0) - std::fabs(f2.s0));
      if (off > tol || dr > tol) return false;
      const double v_max = std::max(std::fabs(b1_lo[1]), std::fabs(b1_hi[1]));
      domain_err = geometry::next_up(off + dr + geometry::next_up(axis_sin * v_max));
      break;
    }
    case ClosedForm::kSphere: {
      // Identical spheres are coincident regardless of pole axis orientation.
      const double off = norm3(d_orig);
      const double dr = std::fabs(std::fabs(f1.s0) - std::fabs(f2.s0));
      if (off > tol || dr > tol) return false;
      domain_err = geometry::next_up(off + dr);
      break;
    }
    case ClosedForm::kTorus: {
      if (axis_sin > ang_tol) return false;
      const double off = norm3(d_orig);
      const double dR = std::fabs(f1.s0 - f2.s0);
      const double dr = std::fabs(std::fabs(f1.s1) - std::fabs(f2.s1));
      if (off > tol || dR > tol || dr > tol) return false;
      const double rad_sum = std::fabs(f1.s0) + std::fabs(f1.s1);
      domain_err = geometry::next_up(off + dR + dr + geometry::next_up(axis_sin * rad_sum));
      break;
    }
    case ClosedForm::kCone: {
      if (axis_sin > ang_tol) return false;
      if (std::fabs(f1.s1) <= 1e-12 || std::fabs(f2.s1) <= 1e-12) return false;
      const double a1[3] = {f1.origin[0] - (f1.s0 / f1.s1) * f1.axis[0],
                            f1.origin[1] - (f1.s0 / f1.s1) * f1.axis[1],
                            f1.origin[2] - (f1.s0 / f1.s1) * f1.axis[2]};
      const double a2[3] = {f2.origin[0] - (f2.s0 / f2.s1) * f2.axis[0],
                            f2.origin[1] - (f2.s0 / f2.s1) * f2.axis[1],
                            f2.origin[2] - (f2.s0 / f2.s1) * f2.axis[2]};
      const double apex_gap = dist3(a1, a2);
      const double dslope = std::fabs(std::fabs(f1.s1) - std::fabs(f2.s1));
      if (apex_gap > tol || dslope > ang_tol) return false;
      const double v_max = std::max(std::fabs(b1_lo[1]), std::fabs(b1_hi[1]));
      domain_err = geometry::next_up(apex_gap + geometry::next_up((dslope + axis_sin) * v_max));
      break;
    }
    default:
      return false;
  }
  domain_err = geometry::next_up(domain_err + 16.0 * std::numeric_limits<double>::epsilon() *
                                                  std::max(scale, dom_ext));
  if (!std::isfinite(domain_err) || domain_err > 1e-8 * std::max(scale, dom_ext)) return false;

  // Determine exact clipped parameter overlap extents and full-vs-partial coverage across both
  // boxes.
  EvaluationWorkspace pt_ws;
  double shared_uv1[2]{}, shared_uv2[2]{};
  bool found_interior = false;
  int32_t interior_hits = 0;
  double ov1_lo[2] = {std::numeric_limits<double>::infinity(),
                      std::numeric_limits<double>::infinity()};
  double ov1_hi[2] = {-std::numeric_limits<double>::infinity(),
                      -std::numeric_limits<double>::infinity()};
  double ov2_lo[2] = {std::numeric_limits<double>::infinity(),
                      std::numeric_limits<double>::infinity()};
  double ov2_hi[2] = {-std::numeric_limits<double>::infinity(),
                      -std::numeric_limits<double>::infinity()};
  bool all_b1_in_b2 = true;
  bool all_b2_in_b1 = true;

  constexpr int kGrid = 16;
  auto probe_direction = [&](int32_t src_s, const ClosedFrame& dst_f, const double src_lo[2],
                             const double src_hi[2], const double dst_lo[2], const double dst_hi[2],
                             const double dst_p[2], bool swapped, bool& all_in_dst) {
    const double margin_u = 1e-7 * std::max(1.0, dst_hi[0] - dst_lo[0]);
    const double margin_v = 1e-7 * std::max(1.0, dst_hi[1] - dst_lo[1]);
    for (int iu = 0; iu <= kGrid; ++iu) {
      const double u = src_lo[0] + (static_cast<double>(iu) / kGrid) * (src_hi[0] - src_lo[0]);
      for (int iv = 0; iv <= kGrid; ++iv) {
        const double v = src_lo[1] + (static_cast<double>(iv) / kGrid) * (src_hi[1] - src_lo[1]);
        const double uv[2] = {u, v};
        double p[3];
        if (!geom.jets(src_s, uv, 0, p, pt_ws)) {
          all_in_dst = false;
          continue;
        }
        std::vector<std::array<double, 2>> inv;
        invert_closed_point(dst_f, p, dst_lo, dst_hi, dst_p, 1e-7, inv);
        if (inv.empty()) {
          all_in_dst = false;
          continue;
        }
        const bool src_interior = (iu > 0 && iu < kGrid && iv > 0 && iv < kGrid);
        for (const auto& q2 : inv) {
          const double u1 = swapped ? q2[0] : uv[0];
          const double v1 = swapped ? q2[1] : uv[1];
          const double u2 = swapped ? uv[0] : q2[0];
          const double v2 = swapped ? uv[1] : q2[1];
          ov1_lo[0] = std::min(ov1_lo[0], std::clamp(u1, b1_lo[0], b1_hi[0]));
          ov1_hi[0] = std::max(ov1_hi[0], std::clamp(u1, b1_lo[0], b1_hi[0]));
          ov1_lo[1] = std::min(ov1_lo[1], std::clamp(v1, b1_lo[1], b1_hi[1]));
          ov1_hi[1] = std::max(ov1_hi[1], std::clamp(v1, b1_lo[1], b1_hi[1]));
          ov2_lo[0] = std::min(ov2_lo[0], std::clamp(u2, b2_lo[0], b2_hi[0]));
          ov2_hi[0] = std::max(ov2_hi[0], std::clamp(u2, b2_lo[0], b2_hi[0]));
          ov2_lo[1] = std::min(ov2_lo[1], std::clamp(v2, b2_lo[1], b2_hi[1]));
          ov2_hi[1] = std::max(ov2_hi[1], std::clamp(v2, b2_lo[1], b2_hi[1]));
          if (src_interior && q2[0] > dst_lo[0] + margin_u && q2[0] < dst_hi[0] - margin_u &&
              q2[1] > dst_lo[1] + margin_v && q2[1] < dst_hi[1] - margin_v) {
            ++interior_hits;
            if (!found_interior) {
              found_interior = true;
              shared_uv1[0] = u1;
              shared_uv1[1] = v1;
              shared_uv2[0] = u2;
              shared_uv2[1] = v2;
            }
          }
        }
      }
    }
  };
  probe_direction(s1, f2, b1_lo, b1_hi, b2_lo, b2_hi, p2, false, all_b1_in_b2);
  probe_direction(s2, f1, b2_lo, b2_hi, b1_lo, b1_hi, p1, true, all_b2_in_b1);
  if (!found_interior || interior_hits < 1) return false;

  // Refine exact axial overlap bounds for coaxial cylinders/cones where v2 = s_ax * v1 + shift.
  if (f1.kind == ClosedForm::kCylinder || f1.kind == ClosedForm::kCone) {
    const double s_ax = (dot3(f1.axis, f2.axis) >= 0.0) ? 1.0 : -1.0;
    const double shift_1_to_2 = dot3(f1.origin, f2.axis) - dot3(f2.origin, f2.axis);
    const double v2_from_b1_a = s_ax * b1_lo[1] + shift_1_to_2;
    const double v2_from_b1_b = s_ax * b1_hi[1] + shift_1_to_2;
    const double v2_lo_c = std::max(b2_lo[1], std::min(v2_from_b1_a, v2_from_b1_b));
    const double v2_hi_c = std::min(b2_hi[1], std::max(v2_from_b1_a, v2_from_b1_b));
    if (!(v2_hi_c > v2_lo_c)) return false;
    const double v1_from_v2_a = s_ax * (v2_lo_c - shift_1_to_2);
    const double v1_from_v2_b = s_ax * (v2_hi_c - shift_1_to_2);
    ov1_lo[1] = std::clamp(std::min(v1_from_v2_a, v1_from_v2_b), b1_lo[1], b1_hi[1]);
    ov1_hi[1] = std::clamp(std::max(v1_from_v2_a, v1_from_v2_b), b1_lo[1], b1_hi[1]);
    ov2_lo[1] = v2_lo_c;
    ov2_hi[1] = v2_hi_c;
    const double eps_v1 = 1e-10 * std::max(1.0, b1_hi[1] - b1_lo[1]);
    const double eps_v2 = 1e-10 * std::max(1.0, b2_hi[1] - b2_lo[1]);
    if (ov1_lo[1] > b1_lo[1] + eps_v1 || ov1_hi[1] < b1_hi[1] - eps_v1) all_b1_in_b2 = false;
    if (ov2_lo[1] > b2_lo[1] + eps_v2 || ov2_hi[1] < b2_hi[1] - eps_v2) all_b2_in_b1 = false;
  }

  if (!(ov1_hi[0] > ov1_lo[0]) || !(ov1_hi[1] > ov1_lo[1]) || !(ov2_hi[0] > ov2_lo[0]) ||
      !(ov2_hi[1] > ov2_lo[1])) {
    return false;
  }

  double jphi[4];
  int8_t nsign = 0;
  if (!compute_reparam_jacobian(geom, s1, shared_uv1, s2, shared_uv2, pt_ws, jphi, nsign)) {
    return false;
  }

  // Verify interval enclosure 0 in S1(uv1) - S2([uv2_lo, uv2_hi]) where [uv2_lo, uv2_hi]
  // soundly encloses binary64 inversion rounding of invert_closed_point (~few ULPs).
  const double pt_tol = 1e-8 * std::max(scale, dom_ext);
  auto verify_witness_pair = [&](const double uv1[2], const double uv2[2], double& ub_out) -> bool {
    double uv2_lo[2], uv2_hi[2];
    for (int k = 0; k < 2; ++k) {
      const double rad =
          64.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::fabs(uv2[k]));
      const bool full_per = is_full_period_axis(b2_lo[k], b2_hi[k], p2[k]);
      uv2_lo[k] = full_per ? geometry::next_down(uv2[k] - rad)
                           : std::max(b2_lo[k], geometry::next_down(uv2[k] - rad));
      uv2_hi[k] = full_per ? geometry::next_up(uv2[k] + rad)
                           : std::min(b2_hi[k], geometry::next_up(uv2[k] + rad));
    }
    double p1_lo[3], p1_hi[3], p2_lo[3], p2_hi[3];
    if (!eval_interval_jets_tight(geom, s1, uv1, uv1, 0, p1_lo, p1_hi, iv_ws) ||
        !eval_interval_jets_tight(geom, s2, uv2_lo, uv2_hi, 0, p2_lo, p2_hi, iv_ws)) {
      return false;
    }
    IntervalVector diff;
    for (int c = 0; c < 3; ++c) {
      diff[c] = subtract(Interval{p1_lo[c], p1_hi[c]}, Interval{p2_lo[c], p2_hi[c]});
      if (!finite(diff[c]) || !interval_contains_zero(diff[c])) return false;
    }
    ub_out = norm_upper(diff);
    return std::isfinite(ub_out) && ub_out <= pt_tol;
  };

  double max_pt_ub = 0.0;
  int32_t certified_witnesses = 0;
  for (int iu = 1; iu <= 3; ++iu) {
    const double u1 = ov1_lo[0] + (static_cast<double>(iu) / 4.0) * (ov1_hi[0] - ov1_lo[0]);
    for (int iv = 1; iv <= 3; ++iv) {
      const double v1 = ov1_lo[1] + (static_cast<double>(iv) / 4.0) * (ov1_hi[1] - ov1_lo[1]);
      const double uv1[2] = {u1, v1};
      double p1_pt[3];
      if (!geom.jets(s1, uv1, 0, p1_pt, pt_ws)) continue;
      std::vector<std::array<double, 2>> inv;
      invert_closed_point(f2, p1_pt, b2_lo, b2_hi, p2, 1e-7, inv);
      if (inv.empty()) continue;
      const double uv2[2] = {inv[0][0], inv[0][1]};
      double ub = 0.0;
      if (!verify_witness_pair(uv1, uv2, ub)) return false;
      max_pt_ub = std::max(max_pt_ub, ub);
      ++certified_witnesses;
    }
  }
  if (certified_witnesses < 1) {
    double ub = 0.0;
    if (!verify_witness_pair(shared_uv1, shared_uv2, ub)) return false;
    max_pt_ub = std::max(max_pt_ub, ub);
  }

  const bool is_partial = !(all_b1_in_b2 && all_b2_in_b1);
  out.coincident = true;
  out.partial = is_partial;
  out.normal_sign = nsign;
  out.max_residual_upper = std::max(domain_err, max_pt_ub);
  for (int k = 0; k < 2; ++k) {
    out.overlap_b1_lo[k] = is_partial ? ov1_lo[k] : b1_lo[k];
    out.overlap_b1_hi[k] = is_partial ? ov1_hi[k] : b1_hi[k];
    out.overlap_b2_lo[k] = is_partial ? ov2_lo[k] : b2_lo[k];
    out.overlap_b2_hi[k] = is_partial ? ov2_hi[k] : b2_hi[k];
  }
  return true;
}

bool find_nearest_uv_general(const CadGeometry& geom, int32_t s2, const double b2_lo[2],
                             const double b2_hi[2], const double target[3], double uv_out[2],
                             EvaluationWorkspace& ws) {
  constexpr int kCoarse = 5;
  double best_d2 = std::numeric_limits<double>::infinity();
  double best_uv[2] = {0.5 * (b2_lo[0] + b2_hi[0]), 0.5 * (b2_lo[1] + b2_hi[1])};
  for (int i = 0; i < kCoarse; ++i) {
    const double u = b2_lo[0] + (static_cast<double>(i) + 0.5) / kCoarse * (b2_hi[0] - b2_lo[0]);
    for (int j = 0; j < kCoarse; ++j) {
      const double v = b2_lo[1] + (static_cast<double>(j) + 0.5) / kCoarse * (b2_hi[1] - b2_lo[1]);
      const double uv[2] = {u, v};
      double p[3];
      if (!geom.jets(s2, uv, 0, p, ws)) continue;
      const double dx = p[0] - target[0], dy = p[1] - target[1], dz = p[2] - target[2];
      const double d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < best_d2) {
        best_d2 = d2;
        best_uv[0] = u;
        best_uv[1] = v;
      }
    }
  }
  if (!solve_surface_point_uv(geom, s2, target, best_uv, uv_out, ws)) return false;
  return uv_out[0] >= b2_lo[0] - 1e-7 && uv_out[0] <= b2_hi[0] + 1e-7 &&
         uv_out[1] >= b2_lo[1] - 1e-7 && uv_out[1] <= b2_hi[1] + 1e-7;
}

// ============================================================================
// Section 5: Boundary Seeding & 4x4 Critical-Point Loop Detection
// ============================================================================

struct EphemeralIsoModel {
  std::vector<int32_t> kinds;
  std::vector<int64_t> int_offsets;
  std::vector<int64_t> ints;
  std::vector<int64_t> real_offsets;
  std::vector<double> reals;
  std::vector<double> coeff_lo;
  std::vector<double> coeff_hi;
  std::vector<int64_t> loop_use_offsets{0};
  std::vector<int64_t> region_surface_offsets{0};
  int32_t mapped_s1 = -1;
  int32_t mapped_s2 = -1;
  int32_t iso_nodes[8]{-1, -1, -1, -1, -1, -1, -1, -1};
  CadGeometry geom;
  bool valid = false;

  bool build(const CadGeometry& src, int32_t s1, const double b1_lo[2], const double b1_hi[2],
             int32_t s2, const double b2_lo[2], const double b2_hi[2], const double* clo,
             const double* chi, int64_t ccount) {
    const phx_mc_cad_model& m = src.model();
    const int64_t n = m.node_count;
    const int64_t n_reals = m.node_real_offsets[n];
    if (ccount < n_reals || s1 < 0 || s1 >= n || s2 < 0 || s2 >= n) return false;

    auto node_child_count = [](int32_t kind) noexcept -> int {
      switch (kind) {
        case PHX_MC_CAD_NODE_AFFINE:
        case PHX_MC_CAD_NODE_REPARAMETERIZED:
        case PHX_MC_CAD_NODE_OFFSET_SURFACE:
        case PHX_MC_CAD_NODE_OFFSET_CURVE:
        case PHX_MC_CAD_NODE_EXTRUSION:
        case PHX_MC_CAD_NODE_REVOLUTION:
        case PHX_MC_CAD_NODE_ISOPARAMETRIC:
          return 1;
        case PHX_MC_CAD_NODE_RULED:
        case PHX_MC_CAD_NODE_SURFACE_MAPPED:
        case PHX_MC_CAD_NODE_INTERSECTION:
          return 2;
        default:
          return 0;
      }
    };

    // Extract only the ancestor subgraph reachable from (s1, s2), keeping ascending node IDs so
    // topological ordering (child < parent) is preserved without copying unrelated solid nodes.
    std::vector<int32_t> kept;
    std::vector<int32_t> work;
    kept.reserve(8);
    work.reserve(8);
    auto mark = [&](int32_t id) -> bool {
      if (id < 0 || id >= n) return false;
      const auto it = std::lower_bound(kept.begin(), kept.end(), id);
      if (it == kept.end() || *it != id) {
        kept.insert(it, id);
        work.push_back(id);
      }
      return true;
    };
    if (!mark(s1) || !mark(s2)) return false;
    while (!work.empty()) {
      const int32_t cur = work.back();
      work.pop_back();
      const int cc = node_child_count(m.node_kinds[cur]);
      const int64_t ib = m.node_integer_offsets[cur];
      const int64_t ie = m.node_integer_offsets[cur + 1];
      if (ie - ib < cc) return false;
      for (int j = 0; j < cc; ++j) {
        if (!mark(static_cast<int32_t>(m.node_integers[ib + j]))) return false;
      }
    }

    auto remap_node = [&](int32_t old_id) -> int32_t {
      const auto it = std::lower_bound(kept.begin(), kept.end(), old_id);
      return static_cast<int32_t>(it - kept.begin());
    };

    kinds.clear();
    int_offsets.clear();
    ints.clear();
    real_offsets.clear();
    reals.clear();
    coeff_lo.clear();
    coeff_hi.clear();
    kinds.reserve(kept.size() + 8);
    int_offsets.reserve(kept.size() + 9);
    real_offsets.reserve(kept.size() + 9);
    int_offsets.push_back(0);
    real_offsets.push_back(0);

    for (const int32_t old_id : kept) {
      const int32_t kind = m.node_kinds[old_id];
      const int cc = node_child_count(kind);
      const int64_t ib = m.node_integer_offsets[old_id];
      const int64_t ie = m.node_integer_offsets[old_id + 1];
      const int64_t rb = m.node_real_offsets[old_id];
      const int64_t re = m.node_real_offsets[old_id + 1];
      kinds.push_back(kind);
      for (int64_t k = ib; k < ie; ++k) {
        const int64_t val = m.node_integers[k];
        ints.push_back((k - ib) < cc ? static_cast<int64_t>(remap_node(static_cast<int32_t>(val)))
                                     : val);
      }
      int_offsets.push_back(static_cast<int64_t>(ints.size()));
      reals.insert(reals.end(), m.node_reals + rb, m.node_reals + re);
      coeff_lo.insert(coeff_lo.end(), clo + rb, clo + re);
      coeff_hi.insert(coeff_hi.end(), chi + rb, chi + re);
      real_offsets.push_back(static_cast<int64_t>(reals.size()));
    }

    mapped_s1 = remap_node(s1);
    mapped_s2 = remap_node(s2);

    auto add_iso = [&](int32_t surf, int64_t fixed_axis, double fixed_val) -> int32_t {
      const auto id = static_cast<int32_t>(kinds.size());
      kinds.push_back(PHX_MC_CAD_NODE_ISOPARAMETRIC);
      ints.push_back(surf);
      ints.push_back(fixed_axis);
      int_offsets.push_back(static_cast<int64_t>(ints.size()));
      reals.push_back(fixed_val);
      coeff_lo.push_back(fixed_val);
      coeff_hi.push_back(fixed_val);
      real_offsets.push_back(static_cast<int64_t>(reals.size()));
      return id;
    };

    iso_nodes[0] = add_iso(mapped_s1, 0, b1_lo[0]);
    iso_nodes[1] = add_iso(mapped_s1, 0, b1_hi[0]);
    iso_nodes[2] = add_iso(mapped_s1, 1, b1_lo[1]);
    iso_nodes[3] = add_iso(mapped_s1, 1, b1_hi[1]);
    iso_nodes[4] = add_iso(mapped_s2, 0, b2_lo[0]);
    iso_nodes[5] = add_iso(mapped_s2, 0, b2_hi[0]);
    iso_nodes[6] = add_iso(mapped_s2, 1, b2_lo[1]);
    iso_nodes[7] = add_iso(mapped_s2, 1, b2_hi[1]);

    phx_mc_cad_model view{};
    view.node_count = static_cast<int64_t>(kinds.size());
    view.node_kinds = kinds.data();
    view.node_integer_offsets = int_offsets.data();
    view.node_integers = ints.data();
    view.node_real_offsets = real_offsets.data();
    view.node_reals = reals.data();
    view.loop_use_offsets = loop_use_offsets.data();
    view.region_surface_offsets = region_surface_offsets.data();
    valid = (geom.bind(view) == PHX_MC_OK);
    return valid;
  }
};

struct BoundarySeed {
  double q[4]{};
  int32_t boundary_axis = -1;  // 0..3
  bool is_upper = false;
  bool is_periodic_seam = false;
  bool is_singular_hint = false;
};

void seed_boundary_intersections(const CadGeometry& geom, int32_t s1, const double b1_lo[2],
                                 const double b1_hi[2], const double p1[2], int32_t s2,
                                 const double b2_lo[2], const double b2_hi[2], const double p2[2],
                                 const double* coeff_lo, const double* coeff_hi,
                                 int64_t coeff_count, const SsiOptions& opts,
                                 std::vector<BoundarySeed>& out_seeds,
                                 std::vector<SsiBoxPair>& boundary_sing_boxes,
                                 bool pad_fixed_axis = true) {
  EphemeralIsoModel iso;
  if (!iso.build(geom, s1, b1_lo, b1_hi, s2, b2_lo, b2_hi, coeff_lo, coeff_hi, coeff_count)) {
    return;
  }
  const double blo[4] = {b1_lo[0], b1_lo[1], b2_lo[0], b2_lo[1]};
  const double bhi[4] = {b1_hi[0], b1_hi[1], b2_hi[0], b2_hi[1]};
  const double per[4] = {p1[0], p1[1], p2[0], p2[1]};

  SubdivideOptions sub_opts;
  sub_opts.max_depth = std::min(opts.max_depth + 4, 20);
  sub_opts.max_boxes = opts.max_boxes;
  sub_opts.min_width = 1e-11;
  sub_opts.parallelism = opts.parallelism;

  struct EdgeSpec {
    int32_t iso_idx;
    int32_t fixed_axis;  // 0..3
    bool is_upper;
    double fixed_val;
    double t_lo;
    double t_hi;
    int32_t target_surf;
    double uv_lo[2];
    double uv_hi[2];
  };
  const EdgeSpec specs[8] = {
      {0,
       0,
       false,
       b1_lo[0],
       b1_lo[1],
       b1_hi[1],
       iso.mapped_s2,
       {b2_lo[0], b2_lo[1]},
       {b2_hi[0], b2_hi[1]}},
      {1,
       0,
       true,
       b1_hi[0],
       b1_lo[1],
       b1_hi[1],
       iso.mapped_s2,
       {b2_lo[0], b2_lo[1]},
       {b2_hi[0], b2_hi[1]}},
      {2,
       1,
       false,
       b1_lo[1],
       b1_lo[0],
       b1_hi[0],
       iso.mapped_s2,
       {b2_lo[0], b2_lo[1]},
       {b2_hi[0], b2_hi[1]}},
      {3,
       1,
       true,
       b1_hi[1],
       b1_lo[0],
       b1_hi[0],
       iso.mapped_s2,
       {b2_lo[0], b2_lo[1]},
       {b2_hi[0], b2_hi[1]}},
      {4,
       2,
       false,
       b2_lo[0],
       b2_lo[1],
       b2_hi[1],
       iso.mapped_s1,
       {b1_lo[0], b1_lo[1]},
       {b1_hi[0], b1_hi[1]}},
      {5,
       2,
       true,
       b2_hi[0],
       b2_lo[1],
       b2_hi[1],
       iso.mapped_s1,
       {b1_lo[0], b1_lo[1]},
       {b1_hi[0], b1_hi[1]}},
      {6,
       3,
       false,
       b2_lo[1],
       b2_lo[0],
       b2_hi[0],
       iso.mapped_s1,
       {b1_lo[0], b1_lo[1]},
       {b1_hi[0], b1_hi[1]}},
      {7,
       3,
       true,
       b2_hi[1],
       b2_lo[0],
       b2_hi[0],
       iso.mapped_s1,
       {b1_lo[0], b1_lo[1]},
       {b1_hi[0], b1_hi[1]}},
  };

  for (const EdgeSpec& sp : specs) {
    const bool full_per =
        is_full_period_axis(blo[sp.fixed_axis], bhi[sp.fixed_axis], per[sp.fixed_axis]);
    if (full_per && sp.is_upper) continue;  // Identical to lower seam modulo period.
    if (!(sp.t_hi > sp.t_lo)) continue;

    std::vector<KrawczykBox> roots, unres;
    isolate_curve_surface_roots(iso.geom, iso.iso_nodes[sp.iso_idx], sp.t_lo, sp.t_hi,
                                sp.target_surf, sp.uv_lo, sp.uv_hi, iso.coeff_lo.data(),
                                iso.coeff_hi.data(), static_cast<int64_t>(iso.coeff_lo.size()),
                                sub_opts, roots, &unres);

    auto map_3d_to_4d = [&](const double r3[3], double q4[4]) {
      if (sp.fixed_axis == 0) {
        q4[0] = sp.fixed_val;
        q4[1] = r3[0];
        q4[2] = r3[1];
        q4[3] = r3[2];
      } else if (sp.fixed_axis == 1) {
        q4[0] = r3[0];
        q4[1] = sp.fixed_val;
        q4[2] = r3[1];
        q4[3] = r3[2];
      } else if (sp.fixed_axis == 2) {
        q4[0] = r3[1];
        q4[1] = r3[2];
        q4[2] = sp.fixed_val;
        q4[3] = r3[0];
      } else {
        q4[0] = r3[1];
        q4[1] = r3[2];
        q4[2] = r3[0];
        q4[3] = sp.fixed_val;
      }
    };

    for (const KrawczykBox& kb : roots) {
      BoundarySeed bs;
      map_3d_to_4d(kb.midpoint, bs.q);
      for (int k = 0; k < 4; ++k)
        bs.q[k] = std::clamp(bs.q[k], blo[k], bhi[k]);
      bs.boundary_axis = sp.fixed_axis;
      bs.is_upper = sp.is_upper;
      bs.is_periodic_seam = full_per;
      bs.is_singular_hint = false;
      out_seeds.push_back(bs);
    }
    for (const KrawczykBox& ub : unres) {
      SsiBoxPair bp;
      map_3d_to_4d(ub.lower, bp.lo);
      map_3d_to_4d(ub.upper, bp.hi);
      if (pad_fixed_axis) {
        const double pad = 1e-4 * std::max(1.0, bhi[sp.fixed_axis] - blo[sp.fixed_axis]);
        bp.lo[sp.fixed_axis] = std::max(blo[sp.fixed_axis], sp.fixed_val - pad);
        bp.hi[sp.fixed_axis] = std::min(bhi[sp.fixed_axis], sp.fixed_val + pad);
      } else {
        bp.lo[sp.fixed_axis] = sp.fixed_val;
        bp.hi[sp.fixed_axis] = sp.fixed_val;
      }
      for (int k = 0; k < 4; ++k) {
        if (bp.lo[k] > bp.hi[k]) std::swap(bp.lo[k], bp.hi[k]);
      }
      boundary_sing_boxes.push_back(bp);
    }
  }
}

// 4x4 Critical-point system: F(q) = [S1(u1,v1) - S2(u2,v2), (M1 x M2) . dir] = 0.
bool eval_critical_4d_interval(const CadGeometry& geom, int32_t s1, int32_t s2, const double dir[3],
                               const double* lo, const double* hi, bool need_jacobian,
                               Interval* f_out, Interval* j_out, IntervalEvaluationWorkspace& ws) {
  const int order = need_jacobian ? 2 : 1;
  double lo1[18], hi1[18], lo2[18], hi2[18];
  if (!eval_interval_jets_tight(geom, s1, lo, hi, order, lo1, hi1, ws) ||
      !eval_interval_jets_tight(geom, s2, lo + 2, hi + 2, order, lo2, hi2, ws)) {
    return false;
  }
  const IntervalVector s1p = jet_iv(lo1, hi1, 0), s2p = jet_iv(lo2, hi2, 0);
  const IntervalVector s1u = jet_iv(lo1, hi1, 1), s1v = jet_iv(lo1, hi1, 2);
  const IntervalVector s2u = jet_iv(lo2, hi2, 1), s2v = jet_iv(lo2, hi2, 2);
  const IntervalVector m1 = cross(s1u, s1v), m2 = cross(s2u, s2v);
  const IntervalVector mc = cross(m1, m2);
  const IntervalVector dir_iv = {point(dir[0]), point(dir[1]), point(dir[2])};

  if (f_out != nullptr) {
    for (int c = 0; c < 3; ++c)
      f_out[c] = subtract(s1p[c], s2p[c]);
    f_out[3] = dot(mc, dir_iv);
  }
  if (!need_jacobian || j_out == nullptr) return true;
  for (int c = 0; c < 3; ++c) {
    j_out[4 * c + 0] = s1u[c];
    j_out[4 * c + 1] = s1v[c];
    j_out[4 * c + 2] = interval_neg(s2u[c]);
    j_out[4 * c + 3] = interval_neg(s2v[c]);
  }
  const auto add_vec = [](const IntervalVector& u, const IntervalVector& v) -> IntervalVector {
    return {add(u[0], v[0]), add(u[1], v[1]), add(u[2], v[2])};
  };
  const IntervalVector dm1u =
      add_vec(cross(jet_iv(lo1, hi1, 3), s1v), cross(s1u, jet_iv(lo1, hi1, 4)));
  const IntervalVector dm1v =
      add_vec(cross(jet_iv(lo1, hi1, 4), s1v), cross(s1u, jet_iv(lo1, hi1, 5)));
  const IntervalVector dm2u =
      add_vec(cross(jet_iv(lo2, hi2, 3), s2v), cross(s2u, jet_iv(lo2, hi2, 4)));
  const IntervalVector dm2v =
      add_vec(cross(jet_iv(lo2, hi2, 4), s2v), cross(s2u, jet_iv(lo2, hi2, 5)));
  const IntervalVector dmc[4] = {cross(dm1u, m2), cross(dm1v, m2), cross(m1, dm2u),
                                 cross(m1, dm2v)};
  for (int k = 0; k < 4; ++k)
    j_out[12 + k] = dot(dmc[k], dir_iv);
  return true;
}

bool newton_critical_4d_point(const CadGeometry& geom, int32_t s1, int32_t s2, const double dir[3],
                              const double blo[4], const double bhi[4], double q[4],
                              EvaluationWorkspace& ws) {
  for (int iter = 0; iter < 16; ++iter) {
    double j1[18], j2[18];
    if (!geom.jets(s1, q, 2, j1, ws) || !geom.jets(s2, q + 2, 2, j2, ws)) return false;
    const double *s1u = j1 + 3, *s1v = j1 + 6, *s1uu = j1 + 9, *s1uv = j1 + 12, *s1vv = j1 + 15;
    const double *s2u = j2 + 3, *s2v = j2 + 6, *s2uu = j2 + 9, *s2uv = j2 + 12, *s2vv = j2 + 15;
    double m1[3], m2[3], mc[3];
    cross3(s1u, s1v, m1);
    cross3(s2u, s2v, m2);
    cross3(m1, m2, mc);
    double r[4] = {j1[0] - j2[0], j1[1] - j2[1], j1[2] - j2[2], dot3(mc, dir)};
    const double scale = std::max({1.0, norm3(j1), norm3(j2)});
    if (norm3(r) <= 1e-12 * scale && std::fabs(r[3]) <= 1e-12 * scale) return true;

    double jac[16];
    for (int c = 0; c < 3; ++c) {
      jac[4 * c + 0] = s1u[c];
      jac[4 * c + 1] = s1v[c];
      jac[4 * c + 2] = -s2u[c];
      jac[4 * c + 3] = -s2v[c];
    }
    double a[3], b[3], dm1u[3], dm1v[3], dm2u[3], dm2v[3], col[4][3];
    cross3(s1uu, s1v, a);
    cross3(s1u, s1uv, b);
    for (int c = 0; c < 3; ++c)
      dm1u[c] = a[c] + b[c];
    cross3(s1uv, s1v, a);
    cross3(s1u, s1vv, b);
    for (int c = 0; c < 3; ++c)
      dm1v[c] = a[c] + b[c];
    cross3(s2uu, s2v, a);
    cross3(s2u, s2uv, b);
    for (int c = 0; c < 3; ++c)
      dm2u[c] = a[c] + b[c];
    cross3(s2uv, s2v, a);
    cross3(s2u, s2vv, b);
    for (int c = 0; c < 3; ++c)
      dm2v[c] = a[c] + b[c];
    cross3(dm1u, m2, col[0]);
    cross3(dm1v, m2, col[1]);
    cross3(m1, dm2u, col[2]);
    cross3(m1, dm2v, col[3]);
    for (int k = 0; k < 4; ++k)
      jac[12 + k] = dot3(col[k], dir);

    double dq[4];
    if (!solve_dense_linear(4, jac, r, dq)) return false;
    bool settled = true;
    for (int k = 0; k < 4; ++k) {
      q[k] = std::clamp(q[k] - dq[k], blo[k], bhi[k]);
      if (!std::isfinite(q[k])) return false;
      if (std::fabs(dq[k]) > 1e-12 * std::max(1.0, std::fabs(q[k]))) settled = false;
    }
    if (settled) break;
  }
  double p1[3], p2[3];
  if (!geom.jets(s1, q, 0, p1, ws) || !geom.jets(s2, q + 2, 0, p2, ws)) return false;
  return dist3(p1, p2) <= 1e-10 * std::max({1.0, norm3(p1), norm3(p2)});
}

// Runs bounded 4x4 Krawczyk isolation for F_dir(q) = [S1 - S2, (M1 x M2) . dir] = 0 inside box.
void isolate_critical_points_in_box(const CadGeometry& geom, int32_t s1, int32_t s2,
                                    const double dir[3], const SsiBoxPair& box,
                                    IntervalEvaluationWorkspace& iv_ws, EvaluationWorkspace& pt_ws,
                                    std::vector<SsiSeed>& seeds,
                                    std::vector<SsiBoxPair>* unresolved_out = nullptr) {
  // Fast order-1 exclusion filter: if 0 is not in S1-S2 or (M1 x M2).dir, prune.
  Interval f_init[4];
  if (!eval_critical_4d_interval(geom, s1, s2, dir, box.lo, box.hi, false, f_init, nullptr,
                                 iv_ws)) {
    return;
  }
  for (int i = 0; i < 4; ++i) {
    if (!finite(f_init[i]) || !interval_contains_zero(f_init[i])) return;
  }

  // Test if order-2 interval jets are supported (e.g. templates, B-splines, T-splines,
  // offset-of-template). If not (e.g. offset-of-B-spline), fall back to point Newton + 3D Krawczyk.
  Interval f_test[4], j_test[16];
  const bool order2_iv_ok =
      eval_critical_4d_interval(geom, s1, s2, dir, box.lo, box.hi, true, f_test, j_test, iv_ws);
  if (!order2_iv_ok) {
    double q[4];
    for (int k = 0; k < 4; ++k)
      q[k] = interval_midpoint({box.lo[k], box.hi[k]});
    if (newton_critical_4d_point(geom, s1, s2, dir, box.lo, box.hi, q, pt_ws)) {
      SsiSeed s;
      for (int k = 0; k < 4; ++k)
        s.q[k] = clean_zero(q[k]);
      s.is_singular_hint = false;
      seeds.push_back(s);
    }
    return;
  }

  auto eval_4d = [&](const double* lo, const double* hi, bool need_jac, Interval* f_out,
                     Interval* j_out) -> bool {
    return eval_critical_4d_interval(geom, s1, s2, dir, lo, hi, need_jac, f_out, j_out, iv_ws);
  };

  struct SubBox {
    double lo[4];
    double hi[4];
    int32_t depth;
  };
  std::vector<SubBox> stack;
  SubBox root;
  for (int k = 0; k < 4; ++k)
    root.lo[k] = box.lo[k], root.hi[k] = box.hi[k];
  root.depth = 0;
  stack.push_back(root);

  int32_t visited = 0;
  constexpr int32_t kMaxLocalBoxes = 256;
  constexpr int32_t kMaxLocalDepth = 8;

  auto record_unres = [&](const SubBox& sb) {
    if (unresolved_out == nullptr) return;
    SsiBoxPair bp{};
    for (int k = 0; k < 4; ++k)
      bp.lo[k] = sb.lo[k], bp.hi[k] = sb.hi[k];
    bp.depth = box.depth + sb.depth;
    bp.loop_free = false;
    unresolved_out->push_back(bp);
  };

  while (!stack.empty() && visited < kMaxLocalBoxes) {
    const SubBox cur = stack.back();
    stack.pop_back();
    ++visited;

    KrawczykBox kb;
    const KrawczykStatus ks = krawczyk_polish(4, cur.lo, cur.hi, 6, eval_4d, kb);
    if (ks == KrawczykStatus::kEmpty) continue;
    if (ks == KrawczykStatus::kUnique) {
      SsiSeed s;
      for (int k = 0; k < 4; ++k)
        s.q[k] = clean_zero(kb.midpoint[k]);
      s.is_singular_hint = false;
      seeds.push_back(s);
      continue;
    }
    // Try midpoint Newton + epsilon-inflated 4D Krawczyk certification (handles roots sitting
    // cleanly on shared bisection faces like v1 = 0 where strict interior containment cannot hold).
    // Only stop subdividing `cur` if the certified Krawczyk uniqueness box `pk` covers all of
    // `cur`.
    bool cur_fully_covered_by_unique = false;
    {
      double q[4];
      for (int k = 0; k < 4; ++k)
        q[k] = interval_midpoint({kb.lower[k], kb.upper[k]});
      if (newton_critical_4d_point(geom, s1, s2, dir, cur.lo, cur.hi, q, pt_ws)) {
        for (const double infl : {1e-6, 1e-5, 1e-4}) {
          double plo[4], phi[4];
          for (int k = 0; k < 4; ++k) {
            const double pad = infl * std::max(1.0, std::fabs(q[k]));
            plo[k] = q[k] - pad;
            phi[k] = q[k] + pad;
          }
          KrawczykBox pk;
          if (krawczyk_step(4, plo, phi, eval_4d, pk) == KrawczykStatus::kUnique) {
            if (inside_box4(pk.midpoint, box.lo, box.hi, 1e-7)) {
              SsiSeed s;
              for (int k = 0; k < 4; ++k) {
                s.q[k] = clean_zero(std::clamp(pk.midpoint[k], box.lo[k], box.hi[k]));
              }
              s.is_singular_hint = false;
              seeds.push_back(s);
            }
            bool covers_cur = true;
            for (int k = 0; k < 4; ++k) {
              if (!(plo[k] <= cur.lo[k] && cur.hi[k] <= phi[k])) {
                covers_cur = false;
                break;
              }
            }
            if (covers_cur) cur_fully_covered_by_unique = true;
            break;
          }
        }
      }
    }
    if (cur_fully_covered_by_unique) continue;
    if (cur.depth >= kMaxLocalDepth) {
      // Fallback point Newton check on unresolved leaf (handles planar loops where F_dir is flat).
      double q[4];
      for (int k = 0; k < 4; ++k)
        q[k] = interval_midpoint({kb.lower[k], kb.upper[k]});
      if (newton_critical_4d_point(geom, s1, s2, dir, box.lo, box.hi, q, pt_ws)) {
        SsiSeed s;
        for (int k = 0; k < 4; ++k)
          s.q[k] = clean_zero(q[k]);
        s.is_singular_hint = false;
        seeds.push_back(s);
      }
      record_unres(cur);
      continue;
    }
    int32_t split_axis = 0;
    double widest = -1.0;
    for (int k = 0; k < 4; ++k) {
      const double w = kb.upper[k] - kb.lower[k];
      if (w > widest) widest = w, split_axis = k;
    }
    const double mid = interval_midpoint({kb.lower[split_axis], kb.upper[split_axis]});
    if (!(mid > kb.lower[split_axis] && mid < kb.upper[split_axis])) {
      record_unres(cur);
      continue;
    }
    SubBox c0, c1;
    for (int k = 0; k < 4; ++k) {
      c0.lo[k] = c1.lo[k] = kb.lower[k];
      c0.hi[k] = c1.hi[k] = kb.upper[k];
    }
    c0.hi[split_axis] = mid;
    c1.lo[split_axis] = mid;
    c0.depth = c1.depth = cur.depth + 1;
    stack.push_back(c1);
    stack.push_back(c0);
  }
  while (!stack.empty()) {
    record_unres(stack.back());
    stack.pop_back();
  }
}

// ============================================================================
// Section 6: Parabolic Tangency Curve Tracer & Singularity-Aware Marching
// ============================================================================

struct ParabolicDeflationFrame {
  double n_ref[3]{};
  double ea[3]{};
  double eb[3]{};
  int32_t keep_row = 0;  // 0 -> dot(mc, ea), 1 -> dot(mc, eb)
};

bool setup_parabolic_frame(const CadGeometry& geom, int32_t s1, int32_t s2, const double q[4],
                           EvaluationWorkspace& ws, ParabolicDeflationFrame& frame,
                           double dq_tan[4]) {
  double j1[18], j2[18];
  if (!geom.jets(s1, q, 2, j1, ws) || !geom.jets(s2, q + 2, 2, j2, ws)) return false;
  double m1[3], m2[3];
  cross3(j1 + 3, j1 + 6, m1);
  cross3(j2 + 3, j2 + 6, m2);
  if (!normalize3(m1, frame.n_ref)) return false;
  build_tangent_frame(frame.n_ref, frame.ea, frame.eb);

  // Build 4x4 tangency Jacobian rows [S1-S2 . ea, S1-S2 . eb, (M1xM2).ea, (M1xM2).eb].
  const double *s1u = j1 + 3, *s1v = j1 + 6, *s1uu = j1 + 9, *s1uv = j1 + 12, *s1vv = j1 + 15;
  const double *s2u = j2 + 3, *s2v = j2 + 6, *s2uu = j2 + 9, *s2uv = j2 + 12, *s2vv = j2 + 15;
  double a[3], b[3], dm1u[3], dm1v[3], dm2u[3], dm2v[3], col[4][3];
  cross3(s1uu, s1v, a);
  cross3(s1u, s1uv, b);
  for (int c = 0; c < 3; ++c)
    dm1u[c] = a[c] + b[c];
  cross3(s1uv, s1v, a);
  cross3(s1u, s1vv, b);
  for (int c = 0; c < 3; ++c)
    dm1v[c] = a[c] + b[c];
  cross3(s2uu, s2v, a);
  cross3(s2u, s2uv, b);
  for (int c = 0; c < 3; ++c)
    dm2u[c] = a[c] + b[c];
  cross3(s2uv, s2v, a);
  cross3(s2u, s2vv, b);
  for (int c = 0; c < 3; ++c)
    dm2v[c] = a[c] + b[c];
  cross3(dm1u, m2, col[0]);
  cross3(dm1v, m2, col[1]);
  cross3(m1, dm2u, col[2]);
  cross3(m1, dm2v, col[3]);

  double r_ea[4], r_eb[4];
  double norm_ea = 0.0, norm_eb = 0.0;
  for (int k = 0; k < 4; ++k) {
    r_ea[k] = dot3(col[k], frame.ea);
    r_eb[k] = dot3(col[k], frame.eb);
    norm_ea += r_ea[k] * r_ea[k];
    norm_eb += r_eb[k] * r_eb[k];
  }
  frame.keep_row = (norm_ea >= norm_eb) ? 0 : 1;

  // Compute null vector of 3x4 deflated Jacobian [S_ea; S_eb; mc_keep] via 4x4 G^T G smallest evec.
  double rows[3][4];
  const double cols_s[4][3] = {{s1u[0], s1u[1], s1u[2]},
                               {s1v[0], s1v[1], s1v[2]},
                               {-s2u[0], -s2u[1], -s2u[2]},
                               {-s2v[0], -s2v[1], -s2v[2]}};
  for (int k = 0; k < 4; ++k) {
    rows[0][k] = dot3(cols_s[k], frame.ea);
    rows[1][k] = dot3(cols_s[k], frame.eb);
    rows[2][k] = (frame.keep_row == 0) ? r_ea[k] : r_eb[k];
  }
  double gtg[16]{};
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      double s = 0.0;
      for (int r = 0; r < 3; ++r)
        s += rows[r][i] * rows[r][j];
      gtg[4 * i + j] = s;
    }
  }
  double evals[4], evecs[16];
  jacobi_eigen_4x4(gtg, evals, evecs);
  for (int k = 0; k < 4; ++k)
    dq_tan[k] = evecs[4 * k + 0];
  // Scale dq_tan to unit 3D speed.
  double t3[3];
  for (int c = 0; c < 3; ++c)
    t3[c] = s1u[c] * dq_tan[0] + s1v[c] * dq_tan[1];
  const double sp = norm3(t3);
  if (!(sp > 1e-13) || !std::isfinite(sp)) return false;
  for (int k = 0; k < 4; ++k)
    dq_tan[k] /= sp;
  return true;
}

bool newton_polish_parabolic_slice(const CadGeometry& geom, int32_t s1, int32_t s2,
                                   const ParabolicDeflationFrame& frame, int32_t fixed_axis,
                                   double fixed_val, double q[4], EvaluationWorkspace& ws) {
  int32_t free_axes[3];
  for (int32_t k = 0, f = 0; k < 4; ++k) {
    if (k != fixed_axis) free_axes[f++] = k;
  }
  q[fixed_axis] = fixed_val;
  const double* e_keep = (frame.keep_row == 0) ? frame.ea : frame.eb;
  for (int iter = 0; iter < 20; ++iter) {
    double j1[18], j2[18];
    if (!geom.jets(s1, q, 2, j1, ws) || !geom.jets(s2, q + 2, 2, j2, ws)) return false;
    const double *s1u = j1 + 3, *s1v = j1 + 6, *s1uu = j1 + 9, *s1uv = j1 + 12, *s1vv = j1 + 15;
    const double *s2u = j2 + 3, *s2v = j2 + 6, *s2uu = j2 + 9, *s2uv = j2 + 12, *s2vv = j2 + 15;
    double m1[3], m2[3], mc[3];
    cross3(s1u, s1v, m1);
    cross3(s2u, s2v, m2);
    cross3(m1, m2, mc);
    const double diff[3] = {j1[0] - j2[0], j1[1] - j2[1], j1[2] - j2[2]};
    double res[3] = {dot3(diff, frame.ea), dot3(diff, frame.eb), dot3(mc, e_keep)};

    double a[3], b[3], dm1u[3], dm1v[3], dm2u[3], dm2v[3], dmc[4][3];
    cross3(s1uu, s1v, a);
    cross3(s1u, s1uv, b);
    for (int c = 0; c < 3; ++c)
      dm1u[c] = a[c] + b[c];
    cross3(s1uv, s1v, a);
    cross3(s1u, s1vv, b);
    for (int c = 0; c < 3; ++c)
      dm1v[c] = a[c] + b[c];
    cross3(s2uu, s2v, a);
    cross3(s2u, s2uv, b);
    for (int c = 0; c < 3; ++c)
      dm2u[c] = a[c] + b[c];
    cross3(s2uv, s2v, a);
    cross3(s2u, s2vv, b);
    for (int c = 0; c < 3; ++c)
      dm2v[c] = a[c] + b[c];
    cross3(dm1u, m2, dmc[0]);
    cross3(dm1v, m2, dmc[1]);
    cross3(m1, dm2u, dmc[2]);
    cross3(m1, dm2v, dmc[3]);

    const double cols_s[4][3] = {{s1u[0], s1u[1], s1u[2]},
                                 {s1v[0], s1v[1], s1v[2]},
                                 {-s2u[0], -s2u[1], -s2u[2]},
                                 {-s2v[0], -s2v[1], -s2v[2]}};
    double jac[9], dx[3];
    for (int f = 0; f < 3; ++f) {
      const int32_t k = free_axes[f];
      jac[0 + f] = dot3(cols_s[k], frame.ea);
      jac[3 + f] = dot3(cols_s[k], frame.eb);
      jac[6 + f] = dot3(dmc[k], e_keep);
    }
    if (!solve_dense_linear(3, jac, res, dx)) return false;
    bool settled = true;
    for (int f = 0; f < 3; ++f) {
      const int32_t k = free_axes[f];
      q[k] -= dx[f];
      if (!std::isfinite(q[k])) return false;
      if (std::fabs(dx[f]) > 1e-13 * std::max(1.0, std::fabs(q[k]))) settled = false;
    }
    if (settled) break;
  }
  double p1[3], p2[3];
  if (!geom.jets(s1, q, 0, p1, ws) || !geom.jets(s2, q + 2, 0, p2, ws)) return false;
  return dist3(p1, p2) <= 1e-10 * std::max({1.0, norm3(p1), norm3(p2)});
}

bool certify_parabolic_chart_tube(const CadGeometry& geom, int32_t s1, int32_t s2,
                                  const ParabolicDeflationFrame& frame, int32_t axis,
                                  const double q_a[4], const double q_b[4],
                                  IntervalEvaluationWorkspace& iv_ws, SsiChart& chart) {
  const double ax_lo = std::min(q_a[axis], q_b[axis]);
  const double ax_hi = std::max(q_a[axis], q_b[axis]);
  if (!(ax_hi > ax_lo)) return false;
  int32_t free_axes[3];
  for (int32_t k = 0, f = 0; k < 4; ++k) {
    if (k != axis) free_axes[f++] = k;
  }
  const IntervalVector ea_iv = {point(frame.ea[0]), point(frame.ea[1]), point(frame.ea[2])};
  const IntervalVector eb_iv = {point(frame.eb[0]), point(frame.eb[1]), point(frame.eb[2])};
  const IntervalVector& keep_iv = (frame.keep_row == 0) ? ea_iv : eb_iv;

  auto eval_3d = [&](const double* lo, const double* hi, bool need_jac, Interval* f_out,
                     Interval* j_out) -> bool {
    double qlo[4], qhi[4];
    qlo[axis] = ax_lo;
    qhi[axis] = ax_hi;
    for (int f = 0; f < 3; ++f) {
      qlo[free_axes[f]] = lo[f];
      qhi[free_axes[f]] = hi[f];
    }
    const int order = need_jac ? 2 : 1;
    double lo1[18], hi1[18], lo2[18], hi2[18];
    if (!eval_interval_jets_tight(geom, s1, qlo, qhi, order, lo1, hi1, iv_ws) ||
        !eval_interval_jets_tight(geom, s2, qlo + 2, qhi + 2, order, lo2, hi2, iv_ws)) {
      return false;
    }
    const IntervalVector s1p = jet_iv(lo1, hi1, 0), s2p = jet_iv(lo2, hi2, 0);
    const IntervalVector s1u = jet_iv(lo1, hi1, 1), s1v = jet_iv(lo1, hi1, 2);
    const IntervalVector s2u = jet_iv(lo2, hi2, 1), s2v = jet_iv(lo2, hi2, 2);
    const IntervalVector m1 = cross(s1u, s1v), m2 = cross(s2u, s2v), mc = cross(m1, m2);
    IntervalVector diff;
    for (int c = 0; c < 3; ++c)
      diff[c] = subtract(s1p[c], s2p[c]);
    if (f_out != nullptr) {
      f_out[0] = dot(diff, ea_iv);
      f_out[1] = dot(diff, eb_iv);
      f_out[2] = dot(mc, keep_iv);
    }
    if (!need_jac || j_out == nullptr) return true;
    const IntervalVector cols_s[4] = {
        s1u,
        s1v,
        {interval_neg(s2u[0]), interval_neg(s2u[1]), interval_neg(s2u[2])},
        {interval_neg(s2v[0]), interval_neg(s2v[1]), interval_neg(s2v[2])}};
    const auto add_vec = [](const IntervalVector& u, const IntervalVector& v) -> IntervalVector {
      return {add(u[0], v[0]), add(u[1], v[1]), add(u[2], v[2])};
    };
    const IntervalVector dm1u =
        add_vec(cross(jet_iv(lo1, hi1, 3), s1v), cross(s1u, jet_iv(lo1, hi1, 4)));
    const IntervalVector dm1v =
        add_vec(cross(jet_iv(lo1, hi1, 4), s1v), cross(s1u, jet_iv(lo1, hi1, 5)));
    const IntervalVector dm2u =
        add_vec(cross(jet_iv(lo2, hi2, 3), s2v), cross(s2u, jet_iv(lo2, hi2, 4)));
    const IntervalVector dm2v =
        add_vec(cross(jet_iv(lo2, hi2, 4), s2v), cross(s2u, jet_iv(lo2, hi2, 5)));
    const IntervalVector dmc[4] = {cross(dm1u, m2), cross(dm1v, m2), cross(m1, dm2u),
                                   cross(m1, dm2v)};
    for (int f = 0; f < 3; ++f) {
      const int32_t k = free_axes[f];
      j_out[0 + f] = dot(cols_s[k], ea_iv);
      j_out[3 + f] = dot(cols_s[k], eb_iv);
      j_out[6 + f] = dot(dmc[k], keep_iv);
    }
    return true;
  };

  double lo_f[3], hi_f[3], base_pad[3];
  for (int f = 0; f < 3; ++f) {
    const int32_t k = free_axes[f];
    lo_f[f] = std::min(q_a[k], q_b[k]);
    hi_f[f] = std::max(q_a[k], q_b[k]);
    const double mag = std::max(std::fabs(lo_f[f]), std::fabs(hi_f[f]));
    base_pad[f] = std::max({hi_f[f] - lo_f[f], 0.25 * (ax_hi - ax_lo), 1e-8 * (1.0 + mag)});
  }
  for (const double scale : {0.0625, 0.125, 0.25, 0.5, 1.0, 2.0}) {
    double tlo[3], thi[3];
    for (int f = 0; f < 3; ++f) {
      const double pad = scale * base_pad[f];
      tlo[f] = geometry::next_down(lo_f[f] - pad);
      thi[f] = geometry::next_up(hi_f[f] + pad);
    }
    KrawczykBox kb;
    if (krawczyk_step(3, tlo, thi, eval_3d, kb) == KrawczykStatus::kUnique &&
        kb.contraction < 1.0) {
      // Also verify the omitted normal gap and dropped tangency row plus non-degenerate parallel
      // normals over the full tube box before accepting the parabolic chart.
      double tube_lo[4], tube_hi[4];
      tube_lo[axis] = ax_lo;
      tube_hi[axis] = ax_hi;
      for (int f = 0; f < 3; ++f) {
        tube_lo[free_axes[f]] = tlo[f];
        tube_hi[free_axes[f]] = thi[f];
      }
      double lo1[9], hi1[9], lo2[9], hi2[9];
      if (!eval_interval_jets_tight(geom, s1, tube_lo, tube_hi, 1, lo1, hi1, iv_ws) ||
          !eval_interval_jets_tight(geom, s2, tube_lo + 2, tube_hi + 2, 1, lo2, hi2, iv_ws)) {
        continue;
      }
      const IntervalVector m1 = cross(jet_iv(lo1, hi1, 1), jet_iv(lo1, hi1, 2));
      const IntervalVector m2 = cross(jet_iv(lo2, hi2, 1), jet_iv(lo2, hi2, 2));
      if (!(remesh::norm_lower(m1) > 0.0) || !(remesh::norm_lower(m2) > 0.0) ||
          !(remesh::mignitude(dot(m1, m2)) > 0.0)) {
        continue;
      }
      IntervalVector diff;
      for (int c = 0; c < 3; ++c) {
        diff[c] = subtract(Interval{lo1[c], hi1[c]}, Interval{lo2[c], hi2[c]});
      }
      const IntervalVector n_ref_iv = {point(frame.n_ref[0]), point(frame.n_ref[1]),
                                       point(frame.n_ref[2])};
      const IntervalVector& drop_iv = (frame.keep_row == 0) ? eb_iv : ea_iv;
      if (!interval_contains_zero(dot(diff, n_ref_iv)) ||
          !interval_contains_zero(dot(cross(m1, m2), drop_iv))) {
        continue;
      }
      chart = SsiChart{};
      chart.axis = axis;
      for (int k = 0; k < 4; ++k)
        chart.start[k] = q_a[k], chart.end[k] = q_b[k];
      chart.lower[axis] = ax_lo;
      chart.upper[axis] = ax_hi;
      for (int f = 0; f < 3; ++f) {
        chart.lower[free_axes[f]] = tlo[f];
        chart.upper[free_axes[f]] = thi[f];
      }
      for (int i = 0; i < 9; ++i)
        chart.preconditioner[i] = kb.preconditioner[i];
      chart.contraction = kb.contraction;
      return true;
    }
  }
  return false;
}

void reverse_branch_in_place(SsiBranch& br) {
  std::reverse(br.charts.begin(), br.charts.end());
  for (SsiChart& ch : br.charts) {
    for (int k = 0; k < 4; ++k)
      std::swap(ch.start[k], ch.end[k]);
  }
}

bool trace_parabolic_half(const CadGeometry& geom, int32_t s1, int32_t s2, const double blo[4],
                          const double bhi[4], const double per[4], const double q_start[4],
                          const double init_dir[4], double step_size, int32_t max_steps,
                          EvaluationWorkspace& pt_ws, IntervalEvaluationWorkspace& iv_ws,
                          SsiBranch& out) {
  out = SsiBranch{};
  double q_curr[4];
  for (int k = 0; k < 4; ++k)
    q_curr[k] = std::clamp(q_start[k], blo[k], bhi[k]);
  double prev_dir[4] = {init_dir[0], init_dir[1], init_dir[2], init_dir[3]};
  double p_start[3];
  if (!geom.jets(s1, q_curr, 0, p_start, pt_ws)) return false;
  const double start_scale = std::max(1.0, norm3(p_start));
  double arc = 0.0;
  double h = step_size;

  for (int32_t step = 0; step < max_steps; ++step) {
    ParabolicDeflationFrame frame;
    double dq[4];
    if (!setup_parabolic_frame(geom, s1, s2, q_curr, pt_ws, frame, dq)) return false;
    double d_align = 0.0;
    for (int k = 0; k < 4; ++k)
      d_align += dq[k] * prev_dir[k];
    if (d_align < 0.0) {
      for (int k = 0; k < 4; ++k)
        dq[k] = -dq[k];
    }
    int32_t axis = 0;
    for (int32_t k = 1; k < 4; ++k) {
      if (std::fabs(dq[k]) > std::fabs(dq[axis])) axis = k;
    }

    double p_curr[3];
    if (!geom.jets(s1, q_curr, 0, p_curr, pt_ws)) return false;

    bool stepped = false;
    double trial_h = h;
    for (int sub = 0; sub < 14; ++sub) {
      double q_pred[4];
      for (int k = 0; k < 4; ++k)
        q_pred[k] = q_curr[k] + trial_h * dq[k];

      double hit_alpha = 2.0, hit_bound = 0.0;
      int32_t hit_axis = -1;
      bool immediate_exit = false;
      for (int32_t k = 0; k < 4; ++k) {
        const double delta = q_pred[k] - q_curr[k];
        if (delta < 0.0 && q_pred[k] < blo[k]) {
          const double alpha = (blo[k] - q_curr[k]) / delta;
          if (alpha <= 1e-12) {
            immediate_exit = true;
            break;
          }
          if (alpha < hit_alpha - 1e-12 ||
              (hit_axis >= 0 && std::fabs(alpha - hit_alpha) <= 1e-12 &&
               std::fabs(dq[k]) > std::fabs(dq[hit_axis]))) {
            hit_alpha = alpha;
            hit_axis = k;
            hit_bound = blo[k];
          }
        } else if (delta > 0.0 && q_pred[k] > bhi[k]) {
          const double alpha = (bhi[k] - q_curr[k]) / delta;
          if (alpha <= 1e-12) {
            immediate_exit = true;
            break;
          }
          if (alpha < hit_alpha - 1e-12 ||
              (hit_axis >= 0 && std::fabs(alpha - hit_alpha) <= 1e-12 &&
               std::fabs(dq[k]) > std::fabs(dq[hit_axis]))) {
            hit_alpha = alpha;
            hit_axis = k;
            hit_bound = bhi[k];
          }
        }
      }
      if (immediate_exit) {
        out.complete = true;
        return true;
      }
      if (hit_axis >= 0 && hit_alpha <= 1.0) {
        double q_bdry[4];
        for (int k = 0; k < 4; ++k)
          q_bdry[k] = q_curr[k] + hit_alpha * (q_pred[k] - q_curr[k]);
        q_bdry[hit_axis] = hit_bound;
        SsiChart ch;
        if (newton_polish_parabolic_slice(geom, s1, s2, frame, hit_axis, hit_bound, q_bdry,
                                          pt_ws) &&
            inside_box4(q_bdry, blo, bhi, 1e-8)) {
          double q_clamped[4];
          for (int k = 0; k < 4; ++k)
            q_clamped[k] = std::clamp(q_bdry[k], blo[k], bhi[k]);
          double pb1[3], pb2[3];
          const bool bdry_on_surf =
              geom.jets(s1, q_clamped, 0, pb1, pt_ws) &&
              geom.jets(s2, q_clamped + 2, 0, pb2, pt_ws) &&
              dist3(pb1, pb2) <= 1e-10 * std::max({1.0, norm3(pb1), norm3(pb2)});
          if (bdry_on_surf && certify_parabolic_chart_tube(geom, s1, s2, frame, hit_axis, q_curr,
                                                           q_clamped, iv_ws, ch)) {
            out.charts.push_back(ch);
            out.complete = true;
            return true;
          }
        }
        trial_h *= 0.5;
        continue;
      }

      double q_next[4] = {q_pred[0], q_pred[1], q_pred[2], q_pred[3]};
      if (!newton_polish_parabolic_slice(geom, s1, s2, frame, axis, q_pred[axis], q_next, pt_ws) ||
          !inside_box4(q_next, blo, bhi, 0.0)) {
        trial_h *= 0.5;
        continue;
      }
      double p_next[3];
      if (!geom.jets(s1, q_next, 0, p_next, pt_ws)) {
        trial_h *= 0.5;
        continue;
      }
      SsiChart ch;
      if (certify_parabolic_chart_tube(geom, s1, s2, frame, axis, q_curr, q_next, iv_ws, ch)) {
        out.charts.push_back(ch);
        arc += dist3(p_curr, p_next);
        for (int k = 0; k < 4; ++k) {
          q_curr[k] = q_next[k];
          prev_dir[k] = dq[k];
        }
        h = std::min(step_size, trial_h * 1.5);
        stepped = true;
        if (out.charts.size() >= 4 && arc > 2.0 * step_size &&
            dist3(p_next, p_start) <= 0.75 * step_size) {
          // Attempt loop closure for closed parabolic tangency circles.
          double q_close[4] = {q_start[0], q_start[1], q_start[2], q_start[3]};
          for (int k = 0; k < 4; ++k)
            q_close[k] = wrap_near(q_start[k], q_curr[k], per[k]);
          SsiChart close_ch;
          if (certify_parabolic_chart_tube(geom, s1, s2, frame, axis, q_curr, q_close, iv_ws,
                                           close_ch)) {
            out.charts.push_back(close_ch);
            out.closed = out.complete = true;
            return true;
          }
        }
        break;
      }
      trial_h *= 0.5;
    }
    if (!stepped) break;
  }
  // If we hit a boundary within tolerance on start itself.
  if (out.charts.empty()) {
    for (int k = 0; k < 4; ++k) {
      if ((std::fabs(q_start[k] - blo[k]) <= 1e-8 && init_dir[k] < -1e-9) ||
          (std::fabs(q_start[k] - bhi[k]) <= 1e-8 && init_dir[k] > 1e-9)) {
        out.complete = true;
        return true;
      }
    }
  }
  return out.complete && (dist3(p_start, p_start) <= start_scale);
}

// Finds nearest singularity index if q_pt is within 3D & periodic 4D threshold of it.
int32_t find_matching_singularity(const CadGeometry& geom, int32_t s1, const double q_pt[4],
                                  const double p[4], const std::vector<SsiSingularity>& sings,
                                  double dist3_tol, EvaluationWorkspace& ws) {
  double pt[3];
  if (!geom.jets(s1, q_pt, 0, pt, ws)) return -1;
  int32_t best = -1;
  double best_d = dist3_tol;
  for (std::size_t i = 0; i < sings.size(); ++i) {
    const double d3 = dist3(pt, sings[i].point);
    if (d3 < best_d) {
      const double d4 = periodic_dist4(q_pt, sings[i].q, p);
      if (d4 < 10.0 * dist3_tol + 0.2) {
        best_d = d3;
        best = static_cast<int32_t>(i);
      }
    }
  }
  return best;
}

// Certified Krawczyk chart tube with extended trial scales (needed for B-spline/NURBS/T-spline
// surfaces where raw Cox-de Boor interval evaluation has >4x linear box overestimation).
bool certify_ssi_chart_tube_wide(const CadGeometry& geom, int32_t s1, int32_t s2, int32_t axis,
                                 const double q_a[4], const double q_b[4],
                                 EvaluationWorkspace& pt_ws, IntervalEvaluationWorkspace& iv_ws,
                                 SsiChart& chart) {
  const double ax_lo = std::min(q_a[axis], q_b[axis]);
  const double ax_hi = std::max(q_a[axis], q_b[axis]);
  if (!(ax_hi > ax_lo)) return false;
  int32_t free_axes[3];
  for (int32_t k = 0, f = 0; k < 4; ++k) {
    if (k != axis) free_axes[f++] = k;
  }
  double q_mid[4];
  for (int k = 0; k < 4; ++k)
    q_mid[k] = 0.5 * (q_a[k] + q_b[k]);
  if (!newton_polish_ssi_slice(geom, s1, s2, axis, 0.5 * (ax_lo + ax_hi), q_mid, pt_ws)) {
    for (int k = 0; k < 4; ++k)
      q_mid[k] = 0.5 * (q_a[k] + q_b[k]);
  }
  double lo_f[3], hi_f[3], base_pad[3];
  for (int f = 0; f < 3; ++f) {
    const int32_t k = free_axes[f];
    lo_f[f] = std::min({q_a[k], q_b[k], q_mid[k]});
    hi_f[f] = std::max({q_a[k], q_b[k], q_mid[k]});
    const double mag = std::max(std::fabs(lo_f[f]), std::fabs(hi_f[f]));
    base_pad[f] = std::max({hi_f[f] - lo_f[f], 0.5 * (ax_hi - ax_lo), 1e-8 * (1.0 + mag)});
  }
  for (const double scale : {0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0}) {
    double trial_lo[3], trial_hi[3];
    for (int f = 0; f < 3; ++f) {
      const double pad = scale * base_pad[f];
      trial_lo[f] = geometry::next_down(lo_f[f] - pad);
      trial_hi[f] = geometry::next_up(hi_f[f] + pad);
    }
    KrawczykBox kbox;
    if (krawczyk_ssi_slice_3d(geom, s1, s2, axis, ax_lo, ax_hi, trial_lo, trial_hi, iv_ws, kbox) ==
            KrawczykStatus::kUnique &&
        kbox.contraction < 1.0) {
      chart = SsiChart{};
      chart.axis = axis;
      for (int k = 0; k < 4; ++k)
        chart.start[k] = q_a[k], chart.end[k] = q_b[k];
      chart.lower[axis] = ax_lo;
      chart.upper[axis] = ax_hi;
      for (int f = 0; f < 3; ++f) {
        chart.lower[free_axes[f]] = trial_lo[f];
        chart.upper[free_axes[f]] = trial_hi[f];
      }
      for (int i = 0; i < 9; ++i)
        chart.preconditioner[i] = kbox.preconditioner[i];
      chart.contraction = kbox.contraction;
      return true;
    }
  }
  return false;
}

// Certified regular SSI marcher using extended Krawczyk trial scales (for freeform splines where
// cad_subdivide::march_ssi_branch's capped 4x trial pad cannot absorb Cox-de Boor overestimation).
int32_t march_ssi_branch_wide(const CadGeometry& geom, int32_t s1, const double b1_lo[2],
                              const double b1_hi[2], int32_t s2, const double b2_lo[2],
                              const double b2_hi[2], const double* coeff_lo, const double* coeff_hi,
                              int64_t coeff_count, const double q_start[4], int32_t tangent_sign,
                              double step_size, int32_t max_steps, SsiBranch& out) {
  out = SsiBranch{};
  const GradualNearestScope mode;
  if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
  const double blo[4] = {b1_lo[0], b1_lo[1], b2_lo[0], b2_lo[1]};
  const double bhi[4] = {b1_hi[0], b1_hi[1], b2_hi[0], b2_hi[1]};
  if (!inside_box4(q_start, blo, bhi, 1e-8)) return PHX_MC_INVALID_ARGUMENT;

  EvaluationWorkspace pt_ws;
  IntervalEvaluationWorkspace iv_ws;
  bind_interval_workspace(iv_ws, coeff_lo, coeff_hi, coeff_count);

  double q_curr[4];
  for (int k = 0; k < 4; ++k)
    q_curr[k] = std::clamp(q_start[k], blo[k], bhi[k]);
  double p_start[3], t3_start[3], dq_init[4];
  if (!compute_ssi_tangent(geom, s1, s2, q_curr, tangent_sign, pt_ws, p_start, t3_start, dq_init)) {
    return PHX_MC_UNRESOLVED;
  }
  double p1_0[3], p2_0[3];
  if (!geom.jets(s1, q_curr, 0, p1_0, pt_ws) || !geom.jets(s2, q_curr + 2, 0, p2_0, pt_ws)) {
    return PHX_MC_UNRESOLVED;
  }
  if (dist3(p1_0, p2_0) > 1e-13 * std::max(1.0, norm3(p1_0))) {
    int32_t init_axis = 0;
    for (int32_t k = 1; k < 4; ++k) {
      if (std::fabs(dq_init[k]) > std::fabs(dq_init[init_axis])) init_axis = k;
    }
    if (!newton_polish_ssi_slice(geom, s1, s2, init_axis, q_curr[init_axis], q_curr, pt_ws) ||
        !inside_box4(q_curr, blo, bhi, 1e-8)) {
      return PHX_MC_UNRESOLVED;
    }
    for (int k = 0; k < 4; ++k)
      q_curr[k] = std::clamp(q_curr[k], blo[k], bhi[k]);
    if (!geom.jets(s1, q_curr, 0, p1_0, pt_ws) || !geom.jets(s2, q_curr + 2, 0, p2_0, pt_ws) ||
        dist3(p1_0, p2_0) > 1e-10 * std::max({1.0, norm3(p1_0), norm3(p2_0)}) ||
        !compute_ssi_tangent(geom, s1, s2, q_curr, tangent_sign, pt_ws, p_start, t3_start,
                             dq_init)) {
      return PHX_MC_UNRESOLVED;
    }
  }
  const double start_scale = std::max(1.0, norm3(p_start));
  double arc_traveled = 0.0;
  double h = step_size;

  auto try_close_loop = [&](const double from_q[4], const double hint_q[4],
                            const double t3_curr[3]) -> bool {
    double q_close[4];
    if (!solve_surface_point_uv(geom, s1, p_start, hint_q, q_close, pt_ws) ||
        !solve_surface_point_uv(geom, s2, p_start, hint_q + 2, q_close + 2, pt_ws) ||
        !inside_box4(q_close, blo, bhi, 1e-7)) {
      return false;
    }
    for (int k = 0; k < 4; ++k)
      q_close[k] = std::clamp(q_close[k], blo[k], bhi[k]);
    bool snapped_to_start = false;
    if (!out.charts.empty()) {
      double max_start_diff = 0.0;
      for (int k = 0; k < 4; ++k) {
        max_start_diff =
            std::max(max_start_diff, std::fabs(q_close[k] - out.charts.front().start[k]));
      }
      if (max_start_diff <= 1e-8) {
        for (int k = 0; k < 4; ++k)
          q_close[k] = out.charts.front().start[k];
        snapped_to_start = true;
      }
    }
    int32_t close_axis = 0;
    double max_delta = -1.0;
    for (int32_t k = 0; k < 4; ++k) {
      if (std::fabs(q_close[k] - from_q[k]) > max_delta) {
        max_delta = std::fabs(q_close[k] - from_q[k]);
        close_axis = k;
      }
    }
    if (!(max_delta > 0.0) ||
        (!snapped_to_start &&
         !newton_polish_ssi_slice(geom, s1, s2, close_axis, q_close[close_axis], q_close, pt_ws))) {
      return false;
    }
    double p_c[3], t3_c[3], dq_c[4];
    if (!compute_ssi_tangent(geom, s1, s2, q_close, tangent_sign, pt_ws, p_c, t3_c, dq_c) ||
        dist3(p_c, p_start) > 1e-8 * start_scale || dot3(t3_c, t3_curr) <= 0.0) {
      return false;
    }
    SsiChart close_chart;
    if (!certify_ssi_chart_tube_wide(geom, s1, s2, close_axis, from_q, q_close, pt_ws, iv_ws,
                                     close_chart)) {
      return false;
    }
    out.charts.push_back(close_chart);
    out.closed = out.complete = true;
    return true;
  };

  for (int32_t step = 0; step < max_steps; ++step) {
    double p_curr[3], t3[3], dq[4];
    if (!compute_ssi_tangent(geom, s1, s2, q_curr, tangent_sign, pt_ws, p_curr, t3, dq)) {
      return PHX_MC_UNRESOLVED;
    }
    int32_t axis = 0;
    for (int32_t k = 1; k < 4; ++k) {
      if (std::fabs(dq[k]) > std::fabs(dq[axis])) axis = k;
    }
    const bool eligible_to_close = out.charts.size() >= 3 && arc_traveled > 2.0 * h;
    if (eligible_to_close) {
      const double diff[3] = {p_curr[0] - p_start[0], p_curr[1] - p_start[1],
                              p_curr[2] - p_start[2]};
      const double proj = dot3(diff, t3_start);
      if (dist3(p_curr, p_start) <= 1.5 * h && proj < 0.0 && dot3(t3, t3_start) > 0.5) {
        double hint[4];
        for (int k = 0; k < 4; ++k)
          hint[k] = q_curr[k] + (-proj) * dq[k];
        if (try_close_loop(q_curr, hint, t3)) return PHX_MC_OK;
      }
    }

    bool stepped = false;
    double trial_h = h;
    for (int sub = 0; sub < 16; ++sub) {
      double q_pred[4];
      for (int k = 0; k < 4; ++k)
        q_pred[k] = q_curr[k] + trial_h * dq[k];

      double hit_alpha = 2.0, hit_bound = 0.0;
      int32_t hit_axis = -1;
      bool immediate_exit = false;
      for (int32_t k = 0; k < 4; ++k) {
        const double delta = q_pred[k] - q_curr[k];
        if (delta < 0.0 && q_pred[k] < blo[k]) {
          const double alpha = (blo[k] - q_curr[k]) / delta;
          if (alpha <= 1e-12) {
            immediate_exit = true;
            break;
          }
          if (alpha < hit_alpha - 1e-12 ||
              (hit_axis >= 0 && std::fabs(alpha - hit_alpha) <= 1e-12 &&
               std::fabs(dq[k]) > std::fabs(dq[hit_axis]))) {
            hit_alpha = alpha;
            hit_axis = k;
            hit_bound = blo[k];
          }
        } else if (delta > 0.0 && q_pred[k] > bhi[k]) {
          const double alpha = (bhi[k] - q_curr[k]) / delta;
          if (alpha <= 1e-12) {
            immediate_exit = true;
            break;
          }
          if (alpha < hit_alpha - 1e-12 ||
              (hit_axis >= 0 && std::fabs(alpha - hit_alpha) <= 1e-12 &&
               std::fabs(dq[k]) > std::fabs(dq[hit_axis]))) {
            hit_alpha = alpha;
            hit_axis = k;
            hit_bound = bhi[k];
          }
        }
      }
      if (immediate_exit) {
        out.complete = true;
        return PHX_MC_OK;
      }
      if (hit_axis >= 0 && hit_alpha <= 1.0) {
        double q_bdry[4];
        for (int k = 0; k < 4; ++k)
          q_bdry[k] = q_curr[k] + hit_alpha * (q_pred[k] - q_curr[k]);
        q_bdry[hit_axis] = hit_bound;
        if (newton_polish_ssi_slice(geom, s1, s2, hit_axis, hit_bound, q_bdry, pt_ws) &&
            inside_box4(q_bdry, blo, bhi, 1e-8)) {
          bool clamped_other = false;
          for (int k = 0; k < 4; ++k) {
            const double qc = std::clamp(q_bdry[k], blo[k], bhi[k]);
            if (std::fabs(qc - q_bdry[k]) > 1e-14) clamped_other = true;
            q_bdry[k] = qc;
          }
          if (clamped_other) {
            (void)newton_polish_ssi_slice(geom, s1, s2, hit_axis, hit_bound, q_bdry, pt_ws);
            for (int k = 0; k < 4; ++k)
              q_bdry[k] = std::clamp(q_bdry[k], blo[k], bhi[k]);
          }
          double pb1[3], pb2[3];
          const bool bdry_on_surf =
              geom.jets(s1, q_bdry, 0, pb1, pt_ws) && geom.jets(s2, q_bdry + 2, 0, pb2, pt_ws) &&
              dist3(pb1, pb2) <= 1e-10 * std::max({1.0, norm3(pb1), norm3(pb2)});
          double p_b[3], t3_b[3], dq_b[4];
          SsiChart term_chart;
          if (bdry_on_surf &&
              compute_ssi_tangent(geom, s1, s2, q_bdry, tangent_sign, pt_ws, p_b, t3_b, dq_b) &&
              dot3(t3_b, t3) > 0.5) {
            bool certified_term = certify_ssi_chart_tube_wide(geom, s1, s2, hit_axis, q_curr,
                                                              q_bdry, pt_ws, iv_ws, term_chart);
            if (!certified_term) {
              for (int32_t alt_ax = 0; alt_ax < 4; ++alt_ax) {
                if (alt_ax == hit_axis) continue;
                if ((std::fabs(q_bdry[alt_ax] - blo[alt_ax]) <= 1e-9 ||
                     std::fabs(q_bdry[alt_ax] - bhi[alt_ax]) <= 1e-9) &&
                    std::fabs(q_bdry[alt_ax] - q_curr[alt_ax]) > 1e-12 &&
                    certify_ssi_chart_tube_wide(geom, s1, s2, alt_ax, q_curr, q_bdry, pt_ws, iv_ws,
                                                term_chart)) {
                  certified_term = true;
                  break;
                }
              }
            }
            if (certified_term) {
              out.charts.push_back(term_chart);
              if (eligible_to_close && dist3(p_b, p_start) <= 1e-8 * start_scale &&
                  dot3(t3_b, t3_start) > 0.5) {
                out.closed = true;
              }
              out.complete = true;
              return PHX_MC_OK;
            }
          }
        }
        trial_h *= 0.5;
        continue;
      }

      double q_next[4] = {q_pred[0], q_pred[1], q_pred[2], q_pred[3]};
      double p_next[3], t3_next[3], dq_next[4];
      if (!newton_polish_ssi_slice(geom, s1, s2, axis, q_pred[axis], q_next, pt_ws) ||
          !inside_box4(q_next, blo, bhi, 0.0) ||
          !compute_ssi_tangent(geom, s1, s2, q_next, tangent_sign, pt_ws, p_next, t3_next,
                               dq_next) ||
          dot3(t3_next, t3) <= 0.5) {
        trial_h *= 0.5;
        continue;
      }
      if (eligible_to_close) {
        const double d_curr[3] = {p_curr[0] - p_start[0], p_curr[1] - p_start[1],
                                  p_curr[2] - p_start[2]};
        const double d_next[3] = {p_next[0] - p_start[0], p_next[1] - p_start[1],
                                  p_next[2] - p_start[2]};
        if (dot3(d_curr, t3_start) < 0.0 && dot3(d_next, t3_start) >= 0.0 &&
            std::min(dist3(p_curr, p_start), dist3(p_next, p_start)) <= 2.0 * step_size &&
            dot3(t3_next, t3_start) > 0.5) {
          if (try_close_loop(q_curr, q_next, t3)) return PHX_MC_OK;
          trial_h *= 0.5;
          continue;
        }
      }
      SsiChart chart;
      if (certify_ssi_chart_tube_wide(geom, s1, s2, axis, q_curr, q_next, pt_ws, iv_ws, chart)) {
        out.charts.push_back(chart);
        arc_traveled += dist3(p_curr, p_next);
        for (int k = 0; k < 4; ++k)
          q_curr[k] = q_next[k];
        h = std::min(step_size, trial_h * 1.5);
        stepped = true;
        break;
      }
      trial_h *= 0.5;
    }
    if (!stepped) return PHX_MC_UNRESOLVED;
  }
  return PHX_MC_UNRESOLVED;
}

// Singularity-aware and periodic-aware marching wrapper around march_ssi_branch.
struct TracedHalf {
  SsiBranch branch;
  int32_t end_sing = -1;
  bool hit_boundary = false;
  bool ok = false;
};

TracedHalf trace_regular_half(const CadGeometry& geom, int32_t s1, const double march_b1_lo[2],
                              const double march_b1_hi[2], int32_t s2, const double march_b2_lo[2],
                              const double march_b2_hi[2], const double per[4],
                              const double* coeff_lo, const double* coeff_hi, int64_t coeff_count,
                              const double q_start[4], int32_t tangent_sign, double step_size,
                              int32_t max_steps, std::vector<SsiSingularity>& sings,
                              const double orig_blo[4], const double orig_bhi[4],
                              EvaluationWorkspace& pt_ws, int32_t start_sing_idx = -1) {
  TracedHalf res;
  int32_t st = march_ssi_branch(geom, s1, march_b1_lo, march_b1_hi, s2, march_b2_lo, march_b2_hi,
                                coeff_lo, coeff_hi, coeff_count, q_start, tangent_sign, step_size,
                                max_steps, res.branch);
  if (st != PHX_MC_OK && res.branch.charts.empty()) {
    // Fallback for freeform splines (B-spline / T-spline) needing wider Krawczyk trial pads.
    st = march_ssi_branch_wide(geom, s1, march_b1_lo, march_b1_hi, s2, march_b2_lo, march_b2_hi,
                               coeff_lo, coeff_hi, coeff_count, q_start, tangent_sign,
                               std::min(step_size, 0.05), max_steps, res.branch);
  }
  if (st == PHX_MC_OK && res.branch.complete) {
    res.ok = true;
    res.hit_boundary = !res.branch.closed;
    return res;
  }
  if (res.branch.charts.empty()) return res;

  // Compute arc traveled so far to avoid spuriously snapping back to start_sing_idx immediately.
  double arc_len = 0.0;
  for (const SsiChart& ch : res.branch.charts) {
    double pa[3], pb[3];
    if (geom.jets(s1, ch.start, 0, pa, pt_ws) && geom.jets(s1, ch.end, 0, pb, pt_ws)) {
      arc_len += dist3(pa, pb);
    }
  }

  // March stopped early (likely approaching a singularity). Refine approach with smaller steps.
  double q_tail[4];
  for (int k = 0; k < 4; ++k)
    q_tail[k] = res.branch.charts.back().end[k];
  for (double sub_h = step_size * 0.25; sub_h >= 1e-4 * step_size; sub_h *= 0.25) {
    SsiBranch extra;
    const int32_t st2 =
        march_ssi_branch(geom, s1, march_b1_lo, march_b1_hi, s2, march_b2_lo, march_b2_hi, coeff_lo,
                         coeff_hi, coeff_count, q_tail, tangent_sign, sub_h, 64, extra);
    if (!extra.charts.empty()) {
      for (const SsiChart& ch : extra.charts) {
        double pa[3], pb[3];
        if (geom.jets(s1, ch.start, 0, pa, pt_ws) && geom.jets(s1, ch.end, 0, pb, pt_ws)) {
          arc_len += dist3(pa, pb);
        }
      }
      res.branch.charts.insert(res.branch.charts.end(), extra.charts.begin(), extra.charts.end());
      for (int k = 0; k < 4; ++k)
        q_tail[k] = res.branch.charts.back().end[k];
    }
    if (st2 == PHX_MC_OK && extra.complete) {
      res.branch.complete = true;
      res.branch.closed = extra.closed;
      res.hit_boundary = !extra.closed;
      res.ok = true;
      return res;
    }
    const int32_t near_s = find_matching_singularity(geom, s1, q_tail, per, sings,
                                                     std::max(5e-3, 0.25 * step_size), pt_ws);
    if (near_s >= 0 && (near_s != start_sing_idx || arc_len > 4.0 * step_size) && sub_h <= 2e-3) {
      break;
    }
  }

  // Check if tail terminated at a known singularity (or discover and deflate a new singularity).
  int32_t end_s = find_matching_singularity(geom, s1, q_tail, per, sings,
                                            std::max(1e-2, 2.0 * step_size), pt_ws);
  if (end_s == start_sing_idx && arc_len <= 4.0 * step_size) end_s = -1;
  if (end_s < 0) {
    double dlo[4], dhi[4];
    const double rad = std::max(0.05, 2.0 * step_size);
    for (int k = 0; k < 4; ++k) {
      const double lo_k = (k < 2) ? march_b1_lo[k] : march_b2_lo[k - 2];
      const double hi_k = (k < 2) ? march_b1_hi[k] : march_b2_hi[k - 2];
      dlo[k] = std::max(lo_k, q_tail[k] - rad);
      dhi[k] = std::min(hi_k, q_tail[k] + rad);
    }
    SsiSingularity cand;
    if (deflate_ssi_singularity(geom, s1, s2, q_tail, dlo, dhi, coeff_lo, coeff_hi, coeff_count,
                                cand) == PHX_MC_OK &&
        (cand.kind == SingularityKind::kHyperbolic || cand.kind == SingularityKind::kParabolic ||
         cand.kind == SingularityKind::kElliptic)) {
      for (int k = 0; k < 4; ++k) {
        if (per[k] > 0.0) {
          cand.q[k] = wrap_near(cand.q[k], 0.5 * (orig_blo[k] + orig_bhi[k]), per[k]);
        }
      }
      for (std::size_t i = 0; i < sings.size(); ++i) {
        if (dist3(cand.point, sings[i].point) <= 1e-6 * std::max(1.0, norm3(cand.point)) &&
            periodic_dist4(cand.q, sings[i].q, per) <= 1e-4) {
          end_s = static_cast<int32_t>(i);
          break;
        }
      }
      if (end_s < 0) {
        end_s = static_cast<int32_t>(sings.size());
        sings.push_back(cand);
      }
    }
  }
  if (end_s >= 0 && (end_s != start_sing_idx || arc_len > 4.0 * step_size)) {
    res.end_sing = end_s;
    res.branch.complete = true;
    res.branch.closed = false;
    res.ok = true;
  }
  return res;
}

bool is_point_covered_by_branches(const double q[4], const double per[4],
                                  const std::vector<SsiBranchResult>& branches) noexcept {
  for (const SsiBranchResult& br : branches) {
    for (const SsiChart& ch : br.branch.charts) {
      if (point_in_chart_periodic(q, ch, per, 1e-7)) return true;
    }
  }
  return false;
}

// ============================================================================
// Section 7: Certified C2 Cubic B-Spline Fitting & Whole-Domain Verification
// ============================================================================

struct SplineNode7 {
  double p3[3]{};
  double uv1[2]{};
  double uv2[2]{};
  double dp3[3]{};
  double duv1[2]{};
  double duv2[2]{};
  double tau = 0.0;
};

// Evaluates 1D cubic B-spline basis values and derivatives (0..2) on knot span `span` over interval
// t.
bool eval_cubic_bspline_basis_interval(const std::vector<double>& knots, int32_t span,
                                       const Interval& t, Interval basis[3][4]) noexcept {
  const auto K = [&](int32_t i) -> Interval { return point(knots[static_cast<std::size_t>(i)]); };
  Interval prev[3][4]{};
  prev[0][3] = point(1.0);
  for (int d = 1; d <= 3; ++d) {
    Interval next[3][4]{};
    for (int j = 3 - d; j <= 3; ++j) {
      const int32_t i = span - 3 + j;
      for (int side = 0; side < 2; ++side) {
        const int old = j + side;
        if (old < 3 - d + 1 || old > 3) continue;
        const Interval denom =
            (side == 0) ? subtract(K(i + d), K(i)) : subtract(K(i + d + 1), K(i + 1));
        if (!(denom.lower > 0.0)) return false;
        const Interval numer = (side == 0) ? subtract(t, K(i)) : subtract(K(i + d + 1), t);
        Interval factor, slope;
        if (!interval_div(numer, denom, factor) ||
            !interval_div(point(side == 0 ? 1.0 : -1.0), denom, slope)) {
          return false;
        }
        next[0][j] = add(next[0][j], multiply(factor, prev[0][old]));
        next[1][j] =
            add(next[1][j], add(multiply(factor, prev[1][old]), multiply(slope, prev[0][old])));
        next[2][j] = add(next[2][j], add(multiply(factor, prev[2][old]),
                                         multiply(point(2.0), multiply(slope, prev[1][old]))));
      }
    }
    for (int n = 0; n < 3; ++n)
      for (int j = 0; j < 4; ++j)
        prev[n][j] = next[n][j];
  }
  for (int n = 0; n < 3; ++n)
    for (int j = 0; j < 4; ++j)
      basis[n][j] = prev[n][j];
  return true;
}

// Evaluates point-valued cubic B-spline basis at u in span `span` (for fitting tridiagonal matrix).
void eval_cubic_bspline_basis_point(const std::vector<double>& knots, int32_t span, double u,
                                    double b0[4]) noexcept {
  double left[4]{}, right[4]{};
  b0[0] = 1.0;
  for (int j = 1; j <= 3; ++j) {
    left[j] = u - knots[static_cast<std::size_t>(span + 1 - j)];
    right[j] = knots[static_cast<std::size_t>(span + j)] - u;
    double saved = 0.0;
    for (int r = 0; r < j; ++r) {
      const double temp = b0[r] / (right[r + 1] + left[j - r]);
      b0[r] = saved + right[r + 1] * temp;
      saved = left[j - r] * temp;
    }
    b0[j] = saved;
  }
}

// Solves clamped-tangent C2 cubic B-spline interpolation through `nodes` (size >= 4) in 7D.
bool solve_c2_cubic_bspline_7d(const std::vector<SplineNode7>& nodes, SsiFittedSpline& out) {
  const std::size_t m = nodes.size();
  if (m < 4) return false;
  const std::size_t n_pts = m - 1;       // last data index N
  const std::size_t n_ctrl = n_pts + 3;  // control points 0..N+2
  out.degree = 3;
  out.knots.clear();
  out.knots.reserve(n_ctrl + 4);
  for (int i = 0; i < 4; ++i)
    out.knots.push_back(0.0);
  for (std::size_t i = 1; i < n_pts; ++i)
    out.knots.push_back(nodes[i].tau);
  for (int i = 0; i < 4; ++i)
    out.knots.push_back(1.0);

  auto data_comp = [&](std::size_t idx, int comp) -> double {
    if (comp < 3) return nodes[idx].p3[comp];
    if (comp < 5) return nodes[idx].uv1[comp - 3];
    return nodes[idx].uv2[comp - 5];
  };
  auto deriv_comp = [&](std::size_t idx, int comp) -> double {
    if (comp < 3) return nodes[idx].dp3[comp];
    if (comp < 5) return nodes[idx].duv1[comp - 3];
    return nodes[idx].duv2[comp - 5];
  };

  // Tridiagonal system for unknowns C_2 .. C_N (size K = n_pts - 1).
  const std::size_t K = n_pts - 1;
  std::vector<double> sub(K, 0.0), diag(K, 0.0), sup(K, 0.0);
  std::vector<std::array<double, 7>> rhs(K);
  std::array<double, 7> c0{}, c1{}, c_nm1{}, c_n{};
  const double dt0 = nodes[1].tau - nodes[0].tau;
  const double dtn = nodes[n_pts].tau - nodes[n_pts - 1].tau;
  for (int comp = 0; comp < 7; ++comp) {
    c0[static_cast<std::size_t>(comp)] = data_comp(0, comp);
    c1[static_cast<std::size_t>(comp)] = data_comp(0, comp) + (dt0 / 3.0) * deriv_comp(0, comp);
    c_nm1[static_cast<std::size_t>(comp)] =
        data_comp(n_pts, comp) - (dtn / 3.0) * deriv_comp(n_pts, comp);
    c_n[static_cast<std::size_t>(comp)] = data_comp(n_pts, comp);
  }

  for (std::size_t i = 1; i <= K; ++i) {
    const auto span = static_cast<int32_t>(i + 3);
    double b[4]{};
    eval_cubic_bspline_basis_point(out.knots, span, nodes[i].tau, b);
    // Active controls at tau_i = U_{i+3}: C_i (b[0]), C_{i+1} (b[1]), C_{i+2} (b[2]), C_{i+3}
    // (b[3]=0).
    const std::size_t row = i - 1;
    diag[row] = b[1];
    if (row > 0) sub[row] = b[0];
    if (row + 1 < K) sup[row] = b[2];
    for (int comp = 0; comp < 7; ++comp) {
      double r = data_comp(i, comp);
      if (i == 1) r -= b[0] * c1[static_cast<std::size_t>(comp)];
      if (i == K) r -= b[2] * c_nm1[static_cast<std::size_t>(comp)];
      rhs[row][static_cast<std::size_t>(comp)] = r;
    }
  }

  // Thomas algorithm (strictly diagonally dominant positive B-spline collocation matrix).
  for (std::size_t i = 1; i < K; ++i) {
    if (!(std::fabs(diag[i - 1]) > 0.0)) return false;
    const double w = sub[i] / diag[i - 1];
    diag[i] -= w * sup[i - 1];
    for (int comp = 0; comp < 7; ++comp) {
      rhs[i][static_cast<std::size_t>(comp)] -= w * rhs[i - 1][static_cast<std::size_t>(comp)];
    }
  }
  std::vector<std::array<double, 7>> sol(K);
  if (!(std::fabs(diag[K - 1]) > 0.0)) return false;
  for (int comp = 0; comp < 7; ++comp) {
    sol[K - 1][static_cast<std::size_t>(comp)] =
        rhs[K - 1][static_cast<std::size_t>(comp)] / diag[K - 1];
  }
  for (std::size_t step = 1; step < K; ++step) {
    const std::size_t i = K - 1 - step;
    if (!(std::fabs(diag[i]) > 0.0)) return false;
    for (int comp = 0; comp < 7; ++comp) {
      sol[i][static_cast<std::size_t>(comp)] =
          (rhs[i][static_cast<std::size_t>(comp)] -
           sup[i] * sol[i + 1][static_cast<std::size_t>(comp)]) /
          diag[i];
    }
  }

  out.ctrl_3d.resize(3 * n_ctrl);
  out.ctrl_uv1.resize(2 * n_ctrl);
  out.ctrl_uv2.resize(2 * n_ctrl);
  auto store_ctrl = [&](std::size_t idx, const std::array<double, 7>& c) {
    for (int k = 0; k < 3; ++k)
      out.ctrl_3d[3 * idx + static_cast<std::size_t>(k)] =
          clean_zero(c[static_cast<std::size_t>(k)]);
    for (int k = 0; k < 2; ++k) {
      out.ctrl_uv1[2 * idx + static_cast<std::size_t>(k)] =
          clean_zero(c[static_cast<std::size_t>(3 + k)]);
      out.ctrl_uv2[2 * idx + static_cast<std::size_t>(k)] =
          clean_zero(c[static_cast<std::size_t>(5 + k)]);
    }
  };
  store_ctrl(0, c0);
  store_ctrl(1, c1);
  for (std::size_t i = 0; i < K; ++i)
    store_ctrl(i + 2, sol[i]);
  store_ctrl(n_ctrl - 2, c_nm1);
  store_ctrl(n_ctrl - 1, c_n);
  return true;
}

bool verify_fitted_spline_interval(const CadGeometry& geom, int32_t s1, int32_t s2,
                                   const SsiFittedSpline& spline, bool is_parabolic, double pos_tol,
                                   double ang_tol, IntervalEvaluationWorkspace& iv_ws,
                                   double& max_pos_ub, double& max_ang_ub,
                                   std::vector<std::size_t>& bad_spans) {
  max_pos_ub = 0.0;
  max_ang_ub = 0.0;
  bad_spans.clear();
  const std::size_t n_ctrl = spline.ctrl_3d.size() / 3;
  if (n_ctrl < 4 || spline.knots.size() != n_ctrl + 4) return false;
  const std::size_t n_spans = n_ctrl - 3;

  auto eval_spline_point_iv = [&](int32_t span, double t_val, Interval c3[3][3], Interval uv1[3][2],
                                  Interval uv2[3][2]) -> bool {
    Interval basis[3][4];
    if (!eval_cubic_bspline_basis_interval(spline.knots, span, point(t_val), basis)) return false;
    for (int d = 0; d < 3; ++d) {
      for (int c = 0; c < 3; ++c)
        c3[d][c] = point(0.0);
      for (int c = 0; c < 2; ++c)
        uv1[d][c] = uv2[d][c] = point(0.0);
      for (int j = 0; j < 4; ++j) {
        const auto ctrl = static_cast<std::size_t>(span - 3 + j);
        const Interval b = basis[d][j];
        for (int c = 0; c < 3; ++c) {
          c3[d][c] = add(
              c3[d][c], multiply(b, point(spline.ctrl_3d[3 * ctrl + static_cast<std::size_t>(c)])));
        }
        for (int c = 0; c < 2; ++c) {
          uv1[d][c] =
              add(uv1[d][c],
                  multiply(b, point(spline.ctrl_uv1[2 * ctrl + static_cast<std::size_t>(c)])));
          uv2[d][c] =
              add(uv2[d][c],
                  multiply(b, point(spline.ctrl_uv2[2 * ctrl + static_cast<std::size_t>(c)])));
        }
      }
    }
    return true;
  };

  auto surface_error_bound = [&](int32_t surf, const Interval c3_m[3][3], const Interval c3_b[3][3],
                                 const Interval uv_m[3][2], const Interval uv_b[3][2], double h,
                                 IntervalVector& t_surf_b, IntervalVector& n_surf_b, double& err_ub,
                                 double& sin_push_ub) -> bool {
    const double ml[2] = {uv_m[0][0].lower, uv_m[0][1].lower};
    const double mh[2] = {uv_m[0][0].upper, uv_m[0][1].upper};
    const double bl[2] = {uv_b[0][0].lower, uv_b[0][1].lower};
    const double bh[2] = {uv_b[0][0].upper, uv_b[0][1].upper};
    double sm_lo[9], sm_hi[9], sb_lo[18], sb_hi[18];
    if (!eval_interval_jets_tight(geom, surf, ml, mh, 1, sm_lo, sm_hi, iv_ws)) return false;
    const bool has_ord2 = eval_interval_jets_tight(geom, surf, bl, bh, 2, sb_lo, sb_hi, iv_ws);
    if (!has_ord2 && !eval_interval_jets_tight(geom, surf, bl, bh, 1, sb_lo, sb_hi, iv_ws)) {
      return false;
    }
    const IntervalVector su_b = jet_iv(sb_lo, sb_hi, 1);
    const IntervalVector sv_b = jet_iv(sb_lo, sb_hi, 2);
    n_surf_b = cross(su_b, sv_b);
    for (int c = 0; c < 3; ++c) {
      t_surf_b[c] = add(multiply(su_b[c], uv_b[1][0]), multiply(sv_b[c], uv_b[1][1]));
    }
    const Interval dh{-h, h};
    const Interval half_h2{0.0, geometry::next_up(0.5 * h * h)};
    IntervalVector err, dt_vec;
    if (has_ord2) {
      const IntervalVector suu = jet_iv(sb_lo, sb_hi, 3);
      const IntervalVector suv = jet_iv(sb_lo, sb_hi, 4);
      const IntervalVector svv = jet_iv(sb_lo, sb_hi, 5);
      const Interval du_sq = interval_sq(uv_b[1][0]);
      const Interval dv_sq = interval_sq(uv_b[1][1]);
      const Interval du_dv = multiply(point(2.0), multiply(uv_b[1][0], uv_b[1][1]));
      for (int c = 0; c < 3; ++c) {
        const Interval e0 = subtract(c3_m[0][c], Interval{sm_lo[c], sm_hi[c]});
        const Interval s_d1_m = add(multiply(Interval{sm_lo[3 + c], sm_hi[3 + c]}, uv_m[1][0]),
                                    multiply(Interval{sm_lo[6 + c], sm_hi[6 + c]}, uv_m[1][1]));
        const Interval e1 = subtract(c3_m[1][c], s_d1_m);
        const Interval s_d2_b = add(
            add(multiply(su_b[c], uv_b[2][0]), multiply(sv_b[c], uv_b[2][1])),
            add(add(multiply(suu[c], du_sq), multiply(suv[c], du_dv)), multiply(svv[c], dv_sq)));
        const Interval e2 = subtract(c3_b[2][c], s_d2_b);
        err[c] = add(add(e0, multiply(e1, dh)), multiply(e2, half_h2));
        dt_vec[c] = add(e1, multiply(e2, dh));
        if (!finite(err[c]) || !finite(dt_vec[c])) return false;
      }
    } else {
      for (int c = 0; c < 3; ++c) {
        const Interval e0 = subtract(c3_m[0][c], Interval{sm_lo[c], sm_hi[c]});
        const Interval e1 = subtract(c3_b[1][c], t_surf_b[c]);
        err[c] = add(e0, multiply(e1, dh));
        dt_vec[c] = e1;
        if (!finite(err[c]) || !finite(dt_vec[c])) return false;
      }
    }
    err_ub = norm_upper(err);
    const IntervalVector t_sp_b = {c3_b[1][0], c3_b[1][1], c3_b[1][2]};
    const double sp_lo = norm_lower(t_sp_b);
    if (sp_lo > 0.0 && dot(t_sp_b, t_surf_b).lower > 0.0) {
      sin_push_ub = std::min(1.0, geometry::next_up(norm_upper(dt_vec) / sp_lo));
    } else {
      sin_push_ub = 1.0;
    }
    return std::isfinite(err_ub);
  };

  bool all_certified = true;
  for (std::size_t s = 0; s < n_spans; ++s) {
    const auto span = static_cast<int32_t>(s + 3);
    const double t0 = spline.knots[s + 3];
    const double t1 = spline.knots[s + 4];
    if (!(t1 > t0)) continue;

    // On a single cubic span, C'''(t) is constant: compute outward-rounded C''' = (C''(t1) -
    // C''(t0))/(t1 - t0) so Taylor expansion around sub-interval midpoints avoids 1/dt^2 Cox-de
    // Boor blowup.
    Interval e0_c3[3][3], e0_uv1[3][2], e0_uv2[3][2];
    Interval e1_c3[3][3], e1_uv1[3][2], e1_uv2[3][2];
    if (!eval_spline_point_iv(span, t0, e0_c3, e0_uv1, e0_uv2) ||
        !eval_spline_point_iv(span, t1, e1_c3, e1_uv1, e1_uv2)) {
      all_certified = false;
      bad_spans.push_back(s);
      continue;
    }
    const Interval dt_span = subtract(point(t1), point(t0));
    Interval c3_d3[3], uv1_d3[2], uv2_d3[2];
    bool d3_ok = true;
    for (int c = 0; c < 3; ++c) {
      d3_ok = d3_ok && interval_div(subtract(e1_c3[2][c], e0_c3[2][c]), dt_span, c3_d3[c]);
    }
    for (int c = 0; c < 2; ++c) {
      d3_ok = d3_ok && interval_div(subtract(e1_uv1[2][c], e0_uv1[2][c]), dt_span, uv1_d3[c]);
      d3_ok = d3_ok && interval_div(subtract(e1_uv2[2][c], e0_uv2[2][c]), dt_span, uv2_d3[c]);
    }
    if (!d3_ok) {
      all_certified = false;
      bad_spans.push_back(s);
      continue;
    }

    auto eval_taylor_sub = [&](double mid, double h, Interval c3_m[3][3], Interval uv1_m[3][2],
                               Interval uv2_m[3][2], Interval c3_b[3][3], Interval uv1_b[3][2],
                               Interval uv2_b[3][2]) -> bool {
      if (!eval_spline_point_iv(span, mid, c3_m, uv1_m, uv2_m)) return false;
      const Interval dh{-h, h};
      const Interval half_h2{0.0, geometry::next_up(0.5 * h * h)};
      const double h3_u = geometry::next_up(h * geometry::next_up(h * h) / 6.0);
      const Interval sixth_h3{-h3_u, h3_u};
      auto expand_poly = [&](const Interval& f0, const Interval& f1, const Interval& f2,
                             const Interval& f3, Interval& b0, Interval& b1, Interval& b2) {
        b2 = add(f2, multiply(f3, dh));
        b1 = add(add(f1, multiply(f2, dh)), multiply(f3, half_h2));
        b0 = add(add(add(f0, multiply(f1, dh)), multiply(f2, half_h2)), multiply(f3, sixth_h3));
      };
      for (int c = 0; c < 3; ++c) {
        expand_poly(c3_m[0][c], c3_m[1][c], c3_m[2][c], c3_d3[c], c3_b[0][c], c3_b[1][c],
                    c3_b[2][c]);
      }
      for (int c = 0; c < 2; ++c) {
        expand_poly(uv1_m[0][c], uv1_m[1][c], uv1_m[2][c], uv1_d3[c], uv1_b[0][c], uv1_b[1][c],
                    uv1_b[2][c]);
        expand_poly(uv2_m[0][c], uv2_m[1][c], uv2_m[2][c], uv2_d3[c], uv2_b[0][c], uv2_b[1][c],
                    uv2_b[2][c]);
      }
      return true;
    };

    struct Sub {
      double a;
      double b;
      int32_t depth;
    };
    std::vector<Sub> stack{{t0, t1, 0}};
    bool span_ok = true;
    while (!stack.empty()) {
      const Sub sub = stack.back();
      stack.pop_back();
      const double mid = interval_midpoint({sub.a, sub.b});
      const double h = geometry::next_up(std::max(mid - sub.a, sub.b - mid));
      Interval c3_m[3][3], uv1_m[3][2], uv2_m[3][2];
      Interval c3_b[3][3], uv1_b[3][2], uv2_b[3][2];
      if (!eval_taylor_sub(mid, h, c3_m, uv1_m, uv2_m, c3_b, uv1_b, uv2_b)) {
        span_ok = false;
        break;
      }
      IntervalVector t1_b, t2_b, n1_b, n2_b;
      double ub1 = 0.0, ub2 = 0.0, sin1 = 1.0, sin2 = 1.0;
      const bool ok1 = surface_error_bound(s1, c3_m, c3_b, uv1_m, uv1_b, h, t1_b, n1_b, ub1, sin1);
      const bool ok2 = surface_error_bound(s2, c3_m, c3_b, uv2_m, uv2_b, h, t2_b, n2_b, ub2, sin2);
      const double pos_ub =
          (ok1 && ok2) ? std::max(ub1, ub2) : std::numeric_limits<double>::infinity();

      double ang_ub = remesh::kPiUpper;
      if (ok1 && ok2) {
        const double a1 = (sin1 < 1.0) ? remesh::asin_upper(sin1) : remesh::kPiUpper;
        const double a2 = (sin2 < 1.0) ? remesh::asin_upper(sin2) : remesh::kPiUpper;
        const double a_push = std::max(a1, a2);
        if (!is_parabolic) {
          const IntervalVector ncross = cross(n1_b, n2_b);
          const double nc_lo = norm_lower(ncross);
          const double n1_hi = norm_upper(n1_b), n2_hi = norm_upper(n2_b);
          const double denom_hi = geometry::next_up(n1_hi * n2_hi);
          if (nc_lo > 0.0 && denom_hi > 0.0 && std::isfinite(denom_hi)) {
            const double sin12_lo = geometry::next_down(nc_lo / denom_hi);
            const double sin_sum = geometry::next_up(sin1 + sin2);
            const double sin_ssi =
                (sin12_lo > 0.0) ? std::min(1.0, geometry::next_up(sin_sum / sin12_lo)) : 1.0;
            const double a_ssi = (sin_ssi < 1.0) ? remesh::asin_upper(sin_ssi) : remesh::kPiUpper;
            ang_ub = std::max(a_push, a_ssi);
          } else {
            // 0 in N1 x N2: the transverse SSI tangent direction is uncertified; fail closed.
            ang_ub = remesh::kPiUpper;
          }
        } else {
          ang_ub = a_push;
        }
      }

      if (pos_ub <= pos_tol && ang_ub <= ang_tol) {
        max_pos_ub = std::max(max_pos_ub, pos_ub);
        max_ang_ub = std::max(max_ang_ub, ang_ub);
        continue;
      }
      if (span_ok && sub.depth < 10 && mid > sub.a && mid < sub.b) {
        stack.push_back({mid, sub.b, sub.depth + 1});
        stack.push_back({sub.a, mid, sub.depth + 1});
      } else {
        // Keep draining remaining stack intervals without further subdivision so max_pos_ub /
        // max_ang_ub remain mathematically sound whole-domain upper bounds even when uncertified.
        max_pos_ub = std::max(max_pos_ub, pos_ub);
        max_ang_ub = std::max(max_ang_ub, ang_ub);
        span_ok = false;
      }
    }
    if (!span_ok) {
      all_certified = false;
      bad_spans.push_back(s);
    }
  }
  return all_certified;
}

bool make_spline_node(const CadGeometry& geom, int32_t s1, int32_t s2, const double q_in[4],
                      bool is_parabolic, const double* prev_t3, EvaluationWorkspace& ws,
                      SplineNode7& out) {
  double j1[9], j2[9];
  if (!geom.jets(s1, q_in, 1, j1, ws) || !geom.jets(s2, q_in + 2, 1, j2, ws)) return false;
  for (int c = 0; c < 3; ++c)
    out.p3[c] = 0.5 * (j1[c] + j2[c]);
  out.uv1[0] = q_in[0];
  out.uv1[1] = q_in[1];
  out.uv2[0] = q_in[2];
  out.uv2[1] = q_in[3];

  double t3[3], dq[4];
  bool have_tan = false;
  if (!is_parabolic) {
    double pt_tmp[3];
    have_tan = compute_ssi_tangent(geom, s1, s2, q_in, +1, ws, pt_tmp, t3, dq);
  } else {
    ParabolicDeflationFrame pf;
    if (setup_parabolic_frame(geom, s1, s2, q_in, ws, pf, dq)) {
      for (int c = 0; c < 3; ++c)
        t3[c] = j1[3 + c] * dq[0] + j1[6 + c] * dq[1];
      have_tan = normalize3(t3, t3);
    }
  }
  if (!have_tan) return false;
  if (prev_t3 != nullptr && dot3(t3, prev_t3) < 0.0) {
    for (int c = 0; c < 3; ++c)
      t3[c] = -t3[c];
    for (int k = 0; k < 4; ++k)
      dq[k] = -dq[k];
  }
  for (int c = 0; c < 3; ++c)
    out.dp3[c] = t3[c];
  out.duv1[0] = dq[0];
  out.duv1[1] = dq[1];
  out.duv2[0] = dq[2];
  out.duv2[1] = dq[3];
  return true;
}

// ============================================================================
// Section 8: Canonicalization & Sorting Helpers
// ============================================================================

void canonicalize_branch_orientation(const CadGeometry& geom, int32_t s1, const double per[4],
                                     SsiBranchResult& br, EvaluationWorkspace& ws) {
  if (br.branch.charts.empty()) return;
  auto eval_p3 = [&](const double q[4], std::array<double, 3>& p) {
    double v[3]{};
    geom.jets(s1, q, 0, v, ws);
    p = {clean_zero(v[0]), clean_zero(v[1]), clean_zero(v[2])};
  };
  auto lex_less_pt_q = [](const std::array<double, 3>& pa, const double qa[4],
                          const std::array<double, 3>& pb, const double qb[4]) {
    for (int c = 0; c < 3; ++c) {
      if (pa[static_cast<std::size_t>(c)] != pb[static_cast<std::size_t>(c)]) {
        return pa[static_cast<std::size_t>(c)] < pb[static_cast<std::size_t>(c)];
      }
    }
    for (int k = 0; k < 4; ++k) {
      if (qa[k] != qb[k]) return qa[k] < qb[k];
    }
    return false;
  };

  if (br.branch.closed) {
    // Rotate cyclic charts so chart 0 starts at canonical smallest 3D point (preserving
    // continuity).
    const std::size_t n = br.branch.charts.size();
    std::size_t best = 0;
    std::array<double, 3> best_p{};
    eval_p3(br.branch.charts[0].start, best_p);
    for (std::size_t i = 1; i < n; ++i) {
      std::array<double, 3> pi{};
      eval_p3(br.branch.charts[i].start, pi);
      if (lex_less_pt_q(pi, br.branch.charts[i].start, best_p, br.branch.charts[best].start)) {
        best = i;
        best_p = pi;
      }
    }
    if (best > 0) {
      // Check periodic shift between last chart's end and first chart's start.
      double wrap_shift[4]{};
      for (int k = 0; k < 4; ++k) {
        if (per[k] > 0.0) {
          const double delta = br.branch.charts.back().end[k] - br.branch.charts.front().start[k];
          wrap_shift[k] = std::round(delta / per[k]) * per[k];
        }
      }
      std::vector<SsiChart> rotated;
      rotated.reserve(n);
      for (std::size_t i = best; i < n; ++i)
        rotated.push_back(br.branch.charts[i]);
      for (std::size_t i = 0; i < best; ++i) {
        SsiChart shifted = br.branch.charts[i];
        for (int k = 0; k < 4; ++k) {
          shifted.start[k] += wrap_shift[k];
          shifted.end[k] += wrap_shift[k];
          shifted.lower[k] += wrap_shift[k];
          shifted.upper[k] += wrap_shift[k];
        }
        rotated.push_back(shifted);
      }
      br.branch.charts.swap(rotated);
    }
    // Canonicalize closed loop direction using first chart's 3D chord.
    std::array<double, 3> p_next{}, p_prev{};
    eval_p3(br.branch.charts.front().end, p_next);
    eval_p3(br.branch.charts.back().start, p_prev);
    if (lex_less_pt_q(p_prev, br.branch.charts.back().start, p_next,
                      br.branch.charts.front().end)) {
      reverse_branch_in_place(br.branch);
    }
  } else {
    std::array<double, 3> p_start{}, p_end{};
    eval_p3(br.branch.charts.front().start, p_start);
    eval_p3(br.branch.charts.back().end, p_end);
    if (lex_less_pt_q(p_end, br.branch.charts.back().end, p_start,
                      br.branch.charts.front().start)) {
      reverse_branch_in_place(br.branch);
      std::swap(br.start_singularity, br.end_singularity);
    }
  }
}

// ============================================================================
// Section 9: Merged CadGeometry Cache for B-Rep Boolean CurvedSsiCallback
// ============================================================================

struct MergedCadGraph {
  std::vector<int32_t> kinds;
  std::vector<int64_t> int_offsets{0};
  std::vector<int64_t> ints;
  std::vector<int64_t> real_offsets{0};
  std::vector<double> reals;
  std::vector<int64_t> loop_use_offsets{0};
  std::vector<int64_t> region_surface_offsets{0};
  int32_t offset_b = 0;
  CadGeometry geom;
  bool valid = false;

  static void append_model_nodes(const phx_mc_cad_model& m, int32_t node_shift,
                                 std::vector<int32_t>& kinds_out, std::vector<int64_t>& int_off_out,
                                 std::vector<int64_t>& ints_out, std::vector<int64_t>& real_off_out,
                                 std::vector<double>& reals_out) {
    for (int64_t i = 0; i < m.node_count; ++i) {
      const int32_t kind = m.node_kinds[i];
      kinds_out.push_back(kind);
      const int64_t ib = m.node_integer_offsets[i], ie = m.node_integer_offsets[i + 1];
      const int64_t rb = m.node_real_offsets[i], re = m.node_real_offsets[i + 1];
      for (int64_t k = ib; k < ie; ++k) {
        int64_t val = m.node_integers[k];
        const int64_t local_idx = k - ib;
        const bool is_child_0 =
            local_idx == 0 &&
            (kind == PHX_MC_CAD_NODE_AFFINE || kind == PHX_MC_CAD_NODE_REPARAMETERIZED ||
             kind == PHX_MC_CAD_NODE_OFFSET_SURFACE || kind == PHX_MC_CAD_NODE_OFFSET_CURVE ||
             kind == PHX_MC_CAD_NODE_RULED || kind == PHX_MC_CAD_NODE_EXTRUSION ||
             kind == PHX_MC_CAD_NODE_REVOLUTION || kind == PHX_MC_CAD_NODE_SURFACE_MAPPED ||
             kind == PHX_MC_CAD_NODE_ISOPARAMETRIC || kind == PHX_MC_CAD_NODE_INTERSECTION);
        const bool is_child_1 = local_idx == 1 && (kind == PHX_MC_CAD_NODE_RULED ||
                                                   kind == PHX_MC_CAD_NODE_SURFACE_MAPPED ||
                                                   kind == PHX_MC_CAD_NODE_INTERSECTION);
        if (is_child_0 || is_child_1) val += node_shift;
        ints_out.push_back(val);
      }
      int_off_out.push_back(static_cast<int64_t>(ints_out.size()));
      for (int64_t k = rb; k < re; ++k)
        reals_out.push_back(m.node_reals[k]);
      real_off_out.push_back(static_cast<int64_t>(reals_out.size()));
    }
  }

  bool build(const CadGeometry& ga, const CadGeometry& gb) {
    const phx_mc_cad_model& ma = ga.model();
    const phx_mc_cad_model& mb = gb.model();
    append_model_nodes(ma, 0, kinds, int_offsets, ints, real_offsets, reals);
    offset_b = static_cast<int32_t>(ma.node_count);
    append_model_nodes(mb, offset_b, kinds, int_offsets, ints, real_offsets, reals);
    phx_mc_cad_model view{};
    view.node_count = static_cast<int64_t>(kinds.size());
    view.node_kinds = kinds.data();
    view.node_integer_offsets = int_offsets.data();
    view.node_integers = ints.data();
    view.node_real_offsets = real_offsets.data();
    view.node_reals = reals.data();
    view.loop_use_offsets = loop_use_offsets.data();
    view.region_surface_offsets = region_surface_offsets.data();
    valid = (geom.bind(view) == PHX_MC_OK);
    return valid;
  }
};

}  // namespace

// ============================================================================
// Public API Implementations
// ============================================================================

void isolate_polynomial_roots_sturm(const std::vector<double>& coeffs, double lo, double hi,
                                    std::vector<double>& roots, std::vector<bool>* is_multiple) {
  roots.clear();
  std::vector<bool> mult;
  isolate_polynomial_roots_recursive(coeffs, lo, hi, 0, roots, mult);
  if (is_multiple != nullptr) *is_multiple = std::move(mult);
}

bool certify_coincident_surfaces(const CadGeometry& geom, int32_t s1, const double b1_lo[2],
                                 const double b1_hi[2], const double p1[2], int32_t s2,
                                 const double b2_lo[2], const double b2_hi[2], const double p2[2],
                                 const double* coeff_lo, const double* coeff_hi,
                                 int64_t coeff_count, SsiOverlapCertificate& out) {
  out = SsiOverlapCertificate{};
  const GradualNearestScope mode;
  if (!mode.established()) return false;
  if (b1_lo == nullptr || b1_hi == nullptr || b2_lo == nullptr || b2_hi == nullptr) return false;
  const double per1[2] = {p1 != nullptr ? p1[0] : 0.0, p1 != nullptr ? p1[1] : 0.0};
  const double per2[2] = {p2 != nullptr ? p2[0] : 0.0, p2 != nullptr ? p2[1] : 0.0};

  IntervalEvaluationWorkspace iv_ws;
  bind_interval_workspace(iv_ws, coeff_lo, coeff_hi, coeff_count);

  // Coincidence cannot be certified when authored source coefficients carry interval uncertainty.
  if (!ssi_node_coeffs_exact(geom, s1, coeff_lo, coeff_hi, coeff_count) ||
      !ssi_node_coeffs_exact(geom, s2, coeff_lo, coeff_hi, coeff_count)) {
    return false;
  }

  // Fast AABB disjoint check.
  double a1_lo[3], a1_hi[3], a2_lo[3], a2_hi[3];
  if (surface_box_aabb(geom, s1, b1_lo, b1_hi, iv_ws, a1_lo, a1_hi) &&
      surface_box_aabb(geom, s2, b2_lo, b2_hi, iv_ws, a2_lo, a2_hi)) {
    for (int c = 0; c < 3; ++c) {
      if (a1_hi[c] < a2_lo[c] || a2_hi[c] < a1_lo[c]) return false;
    }
  }

  // Part A: Exact closed-form algebraic carrier coincidence.
  ClosedFrame f1, f2;
  const bool cf1 = extract_closed_frame(geom, s1, f1);
  const bool cf2 = extract_closed_frame(geom, s2, f2);
  if (cf1 && cf2) {
    if (f1.kind == f2.kind) {
      return check_closed_carrier_coincidence(geom, s1, f1, b1_lo, b1_hi, per1, s2, f2, b2_lo,
                                              b2_hi, per2, iv_ws, out);
    }
    // Distinct closed-form quadric/torus families (e.g. plane vs sphere) cannot be 2D coincident.
    return false;
  }

  // Exact identical B-spline surface fast path (sound 0.0 residual + exact clipped overlap).
  const Node& nd1 = geom.node(s1);
  const Node& nd2 = geom.node(s2);
  if (nd1.kind == PHX_MC_CAD_NODE_BSPLINE_SURFACE && nd2.kind == PHX_MC_CAD_NODE_BSPLINE_SURFACE &&
      nd1.integer_count == nd2.integer_count && nd1.real_count == nd2.real_count) {
    bool identical = true;
    for (int64_t i = 0; i < nd1.integer_count; ++i) {
      if (nd1.integers[i] != nd2.integers[i]) {
        identical = false;
        break;
      }
    }
    if (identical) {
      for (int64_t r = 0; r < nd1.real_count; ++r) {
        if (nd1.reals[r] != nd2.reals[r]) {
          identical = false;
          break;
        }
      }
    }
    if (identical) {
      const double ov_lo[2] = {std::max(b1_lo[0], b2_lo[0]), std::max(b1_lo[1], b2_lo[1])};
      const double ov_hi[2] = {std::min(b1_hi[0], b2_hi[0]), std::min(b1_hi[1], b2_hi[1])};
      if (ov_hi[0] > ov_lo[0] && ov_hi[1] > ov_lo[1]) {
        const bool is_partial =
            (ov_lo[0] > b1_lo[0] || ov_hi[0] < b1_hi[0] || ov_lo[1] > b1_lo[1] ||
             ov_hi[1] < b1_hi[1] || ov_lo[0] > b2_lo[0] || ov_hi[0] < b2_hi[0] ||
             ov_lo[1] > b2_lo[1] || ov_hi[1] < b2_hi[1]);
        out.coincident = true;
        out.partial = is_partial;
        out.normal_sign = 1;
        out.max_residual_upper = 0.0;
        for (int k = 0; k < 2; ++k) {
          out.overlap_b1_lo[k] = out.overlap_b2_lo[k] = ov_lo[k];
          out.overlap_b1_hi[k] = out.overlap_b2_hi[k] = ov_hi[k];
        }
        return true;
      }
    }
  }

  // Part B: General curved surface overlap (B-spline, T-spline, Offset, Revolution, etc.).
  EvaluationWorkspace pt_ws;
  constexpr int kProbe = 5;
  int32_t matched = 0;
  int8_t consensus_sign = 0;
  double geom_scale = 1.0;
  double ov_lo[2] = {std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::infinity()};
  double ov_hi[2] = {-std::numeric_limits<double>::infinity(),
                     -std::numeric_limits<double>::infinity()};
  double ov2_lo[2] = {std::numeric_limits<double>::infinity(),
                      std::numeric_limits<double>::infinity()};
  double ov2_hi[2] = {-std::numeric_limits<double>::infinity(),
                      -std::numeric_limits<double>::infinity()};
  bool have_witness = false;
  bool all_b1_matched = true;

  for (int iu = 0; iu <= kProbe + 1; ++iu) {
    const double u1 = b1_lo[0] + (static_cast<double>(iu) / (kProbe + 1)) * (b1_hi[0] - b1_lo[0]);
    for (int iv = 0; iv <= kProbe + 1; ++iv) {
      const double v1 = b1_lo[1] + (static_cast<double>(iv) / (kProbe + 1)) * (b1_hi[1] - b1_lo[1]);
      const double uv1[2] = {u1, v1};
      const bool interior_pt = (iu > 0 && iu <= kProbe && iv > 0 && iv <= kProbe);
      double j1[18];
      if (!geom.jets(s1, uv1, 2, j1, pt_ws)) {
        all_b1_matched = false;
        continue;
      }
      double uv2[2];
      bool found = false;
      if (cf2) {
        std::vector<std::array<double, 2>> inv;
        invert_closed_point(f2, j1, b2_lo, b2_hi, per2, 1e-7, inv);
        if (!inv.empty()) {
          uv2[0] = inv[0][0];
          uv2[1] = inv[0][1];
          found = true;
        }
      } else {
        found = find_nearest_uv_general(geom, s2, b2_lo, b2_hi, j1, uv2, pt_ws);
      }
      if (!found) {
        all_b1_matched = false;
        continue;
      }
      double j2[18];
      if (!geom.jets(s2, uv2, 2, j2, pt_ws)) {
        all_b1_matched = false;
        continue;
      }
      const double scale = std::max({1.0, norm3(j1), norm3(j2)});
      geom_scale = std::max(geom_scale, scale);
      if (dist3(j1, j2) > 1e-11 * scale) {
        all_b1_matched = false;
        continue;
      }

      double m1[3], m2[3], n1[3], n2[3];
      cross3(j1 + 3, j1 + 6, m1);
      cross3(j2 + 3, j2 + 6, m2);
      if (!normalize3(m1, n1) || !normalize3(m2, n2)) {
        all_b1_matched = false;
        continue;
      }
      const double nd = dot3(n1, n2);
      if (std::fabs(nd) < 0.999999) {
        all_b1_matched = false;
        continue;
      }
      const int8_t sgn = nd >= 0.0 ? static_cast<int8_t>(1) : static_cast<int8_t>(-1);
      if (consensus_sign == 0) {
        consensus_sign = sgn;
      } else if (consensus_sign != sgn) {
        return false;
      }
      // Verify matching principal curvatures (rejects osculating / parabolic contact).
      SurfaceDifferential d1, d2;
      if (!surface_differential(j1, d1) || !surface_differential(j2, d2)) {
        all_b1_matched = false;
        continue;
      }
      const double k1a = d1.curvatures[0], k1b = d1.curvatures[1];
      const double k2a = (sgn > 0) ? d2.curvatures[0] : -d2.curvatures[1];
      const double k2b = (sgn > 0) ? d2.curvatures[1] : -d2.curvatures[0];
      const double kscale = std::max({1.0, std::fabs(k1a), std::fabs(k1b)});
      if (std::fabs(k1a - k2a) > 1e-5 * kscale || std::fabs(k1b - k2b) > 1e-5 * kscale) {
        all_b1_matched = false;
        continue;
      }

      if (interior_pt) ++matched;
      ov_lo[0] = std::min(ov_lo[0], u1);
      ov_hi[0] = std::max(ov_hi[0], u1);
      ov_lo[1] = std::min(ov_lo[1], v1);
      ov_hi[1] = std::max(ov_hi[1], v1);
      ov2_lo[0] = std::min(ov2_lo[0], std::clamp(uv2[0], b2_lo[0], b2_hi[0]));
      ov2_hi[0] = std::max(ov2_hi[0], std::clamp(uv2[0], b2_lo[0], b2_hi[0]));
      ov2_lo[1] = std::min(ov2_lo[1], std::clamp(uv2[1], b2_lo[1], b2_hi[1]));
      ov2_hi[1] = std::max(ov2_hi[1], std::clamp(uv2[1], b2_lo[1], b2_hi[1]));
      if (!have_witness && interior_pt) {
        have_witness = true;
      }
    }
  }
  if (!have_witness || matched < 4 || !(ov_hi[0] > ov_lo[0]) || !(ov_hi[1] > ov_lo[1])) {
    return false;
  }

  // Check whether s2's full box lies inside s1 for honest partial vs full classification.
  bool all_b2_matched = true;
  for (int iu = 0; iu <= 4 && all_b2_matched; ++iu) {
    const double u2 = b2_lo[0] + (static_cast<double>(iu) / 4.0) * (b2_hi[0] - b2_lo[0]);
    for (int iv = 0; iv <= 4 && all_b2_matched; ++iv) {
      const double v2 = b2_lo[1] + (static_cast<double>(iv) / 4.0) * (b2_hi[1] - b2_lo[1]);
      const double uv2[2] = {u2, v2};
      double p2_pt[3];
      if (!geom.jets(s2, uv2, 0, p2_pt, pt_ws)) {
        all_b2_matched = false;
        break;
      }
      double uv1[2];
      bool found = false;
      if (cf1) {
        std::vector<std::array<double, 2>> inv;
        invert_closed_point(f1, p2_pt, b1_lo, b1_hi, per1, 1e-7, inv);
        if (!inv.empty()) uv1[0] = inv[0][0], uv1[1] = inv[0][1], found = true;
      } else {
        found = find_nearest_uv_general(geom, s1, b1_lo, b1_hi, p2_pt, uv1, pt_ws);
      }
      double p1_pt[3];
      if (!found || !geom.jets(s1, uv1, 0, p1_pt, pt_ws) ||
          dist3(p1_pt, p2_pt) > 1e-11 * std::max({1.0, norm3(p1_pt), norm3(p2_pt)})) {
        all_b2_matched = false;
      }
    }
  }

  // Certify the ENTIRE overlap rectangle [ov_lo, ov_hi] with sound whole-cell centered-form
  // interval enclosures (adaptively subdividing until every cell certifies <= 1e-6 * geom_scale).
  const double cert_tol = 1e-6 * geom_scale;
  struct OvCell {
    double u_a, u_b, v_a, v_b;
    int32_t depth;
  };
  std::vector<OvCell> stack;
  constexpr int kCells = 4;
  for (int iu = 0; iu < kCells; ++iu) {
    const double u_a = ov_lo[0] + (static_cast<double>(iu) / kCells) * (ov_hi[0] - ov_lo[0]);
    const double u_b = ov_lo[0] + (static_cast<double>(iu + 1) / kCells) * (ov_hi[0] - ov_lo[0]);
    for (int iv = 0; iv < kCells; ++iv) {
      const double v_a = ov_lo[1] + (static_cast<double>(iv) / kCells) * (ov_hi[1] - ov_lo[1]);
      const double v_b = ov_lo[1] + (static_cast<double>(iv + 1) / kCells) * (ov_hi[1] - ov_lo[1]);
      stack.push_back({u_a, u_b, v_a, v_b, 0});
    }
  }

  double max_ub = 0.0;
  int32_t visited = 0;
  constexpr int32_t kMaxOvCells = 512;
  constexpr int32_t kMaxOvDepth = 5;
  while (!stack.empty()) {
    if (++visited > kMaxOvCells) return false;
    const OvCell cell = stack.back();
    stack.pop_back();
    const double m1[2] = {interval_midpoint({cell.u_a, cell.u_b}),
                          interval_midpoint({cell.v_a, cell.v_b})};
    double p1_pt[3];
    if (!geom.jets(s1, m1, 0, p1_pt, pt_ws)) return false;
    double m2[2];
    bool found = false;
    if (cf2) {
      std::vector<std::array<double, 2>> inv;
      invert_closed_point(f2, p1_pt, b2_lo, b2_hi, per2, 1e-7, inv);
      if (!inv.empty()) m2[0] = inv[0][0], m2[1] = inv[0][1], found = true;
    } else {
      found = find_nearest_uv_general(geom, s2, b2_lo, b2_hi, p1_pt, m2, pt_ws);
    }
    if (!found) return false;
    double jphi[4];
    int8_t cell_sign = 0;
    if (!compute_reparam_jacobian(geom, s1, m1, s2, m2, pt_ws, jphi, cell_sign) ||
        cell_sign != consensus_sign) {
      return false;
    }
    const double clo[2] = {cell.u_a, cell.v_a}, chi[2] = {cell.u_b, cell.v_b};
    double full_ub = 0.0;
    if (!verify_overlap_cell_interval(geom, s1, s2, clo, chi, m2, jphi, iv_ws, full_ub)) {
      return false;
    }
    if (full_ub <= cert_tol) {
      max_ub = std::max(max_ub, full_ub);
      continue;
    }
    if (cell.depth >= kMaxOvDepth) return false;
    if ((cell.u_b - cell.u_a) >= (cell.v_b - cell.v_a)) {
      const double um = interval_midpoint({cell.u_a, cell.u_b});
      if (!(um > cell.u_a && um < cell.u_b)) return false;
      stack.push_back({um, cell.u_b, cell.v_a, cell.v_b, cell.depth + 1});
      stack.push_back({cell.u_a, um, cell.v_a, cell.v_b, cell.depth + 1});
    } else {
      const double vm = interval_midpoint({cell.v_a, cell.v_b});
      if (!(vm > cell.v_a && vm < cell.v_b)) return false;
      stack.push_back({cell.u_a, cell.u_b, vm, cell.v_b, cell.depth + 1});
      stack.push_back({cell.u_a, cell.u_b, cell.v_a, vm, cell.depth + 1});
    }
  }
  const bool is_partial = !(all_b1_matched && all_b2_matched);
  out.coincident = true;
  out.partial = is_partial;
  out.normal_sign = consensus_sign;
  out.max_residual_upper = max_ub;
  for (int k = 0; k < 2; ++k) {
    out.overlap_b1_lo[k] = is_partial ? ov_lo[k] : b1_lo[k];
    out.overlap_b1_hi[k] = is_partial ? ov_hi[k] : b1_hi[k];
    out.overlap_b2_lo[k] = is_partial ? ov2_lo[k] : b2_lo[k];
    out.overlap_b2_hi[k] = is_partial ? ov2_hi[k] : b2_hi[k];
  }
  return true;
}

void torus_algebraic_seeds(const CadGeometry& geom, int32_t s1, const double b1_lo[2],
                           const double b1_hi[2], const double p1[2], int32_t s2,
                           const double b2_lo[2], const double b2_hi[2], const double p2[2],
                           const double* coeff_lo, const double* coeff_hi, int64_t coeff_count,
                           std::vector<SsiSeed>& seeds) {
  (void)coeff_lo;
  (void)coeff_hi;
  (void)coeff_count;
  ClosedFrame f1, f2;
  if (!extract_closed_frame(geom, s1, f1) || !extract_closed_frame(geom, s2, f2)) return;
  if (f1.kind != ClosedForm::kTorus && f2.kind != ClosedForm::kTorus) return;

  const bool swapped = (f1.kind != ClosedForm::kTorus);
  if (swapped) {
    std::vector<SsiSeed> local;
    torus_algebraic_seeds(geom, s2, b2_lo, b2_hi, p2, s1, b1_lo, b1_hi, p1, coeff_lo, coeff_hi,
                          coeff_count, local);
    for (SsiSeed s : local) {
      std::swap(s.q[0], s.q[2]);
      std::swap(s.q[1], s.q[3]);
      seeds.push_back(s);
    }
    return;
  }

  const double per1[2] = {p1 != nullptr ? p1[0] : 0.0, p1 != nullptr ? p1[1] : 0.0};
  const double per2[2] = {p2 != nullptr ? p2[0] : 0.0, p2 != nullptr ? p2[1] : 0.0};
  const double pu = per1[0] > 0.0 ? per1[0] : kTwoPi;
  const double pv = per1[1] > 0.0 ? per1[1] : kTwoPi;
  const double R = f1.s0, r = f1.s1;
  EvaluationWorkspace pt_ws;

  auto emit_torus_uv = [&](double u_base, double v_base, bool sing_hint) {
    std::vector<double> us, vs;
    enumerate_periodic_in_range(u_base, pu, b1_lo[0], b1_hi[0], 1e-6, us);
    enumerate_periodic_in_range(v_base, pv, b1_lo[1], b1_hi[1], 1e-6, vs);
    for (double u : us) {
      for (double v : vs) {
        emit_seeds_from_s1_uv(geom, s1, b1_lo, b1_hi, s2, f2, b2_lo, b2_hi, per2, u, v, sing_hint,
                              pt_ws, seeds);
      }
    }
  };

  if (f2.kind == ClosedForm::kPlane) {
    // Transform plane n_world . (P - O_plane) = 0 into torus local coordinates: nx X + ny Y + nz Z
    // = d. Since P = O_T + M_T x, n_world . M_T x = n_world . (O_plane - O_T).
    double n_loc[3];
    for (int k = 0; k < 3; ++k) {
      const double* col = (k == 0) ? f1.e1 : (k == 1 ? f1.e2 : f1.axis);
      n_loc[k] = dot3(f2.axis, col);
    }
    const double d_rel[3] = {f2.origin[0] - f1.origin[0], f2.origin[1] - f1.origin[1],
                             f2.origin[2] - f1.origin[2]};
    double d = dot3(f2.axis, d_rel);
    const double nlen = norm3(n_loc);
    if (!(nlen > 0.0)) return;
    for (int c = 0; c < 3; ++c)
      n_loc[c] /= nlen;
    d /= nlen;

    const double nxy = std::hypot(n_loc[0], n_loc[1]);
    if (nxy <= 1e-11) {
      // Horizontal plane Z = d / nz -> sin(v) = d / (nz * r).
      const double sv = d / (n_loc[2] * r);
      if (std::fabs(sv) <= 1.0 + 1e-9) {
        const double svc = std::clamp(sv, -1.0, 1.0);
        const bool tang = std::fabs(std::fabs(sv) - 1.0) <= 1e-7;
        const double v_a = std::asin(svc);
        const double v_b = kPi - v_a;
        const double u_samples[3] = {b1_lo[0], 0.5 * (b1_lo[0] + b1_hi[0]), b1_hi[0]};
        for (double u : u_samples) {
          emit_torus_uv(u, v_a, tang);
          if (!tang) emit_torus_uv(u, v_b, false);
        }
      }
      return;
    }

    const double phi0 = std::atan2(n_loc[1], n_loc[0]);
    // Exact degree-4 polynomial in t = tan(v/2):
    // nxy^2 * (R(1+t^2) + r(1-t^2))^2 - (d(1+t^2) - 2*nz*r*t)^2 = 0.
    const Poly ring_p = {R + r, 0.0, R - r};
    const Poly rhs_p = {d, -2.0 * n_loc[2] * r, d};
    const Poly P4 =
        poly_sub(poly_mul({nxy * nxy}, poly_mul(ring_p, ring_p)), poly_mul(rhs_p, rhs_p));
    std::vector<double> t_roots;
    std::vector<bool> t_mult;
    isolate_polynomial_roots_sturm(P4, 1.0, -1.0, t_roots, &t_mult);

    std::vector<double> v_events;
    for (std::size_t i = 0; i < t_roots.size(); ++i) {
      const double v = 2.0 * std::atan(t_roots[i]);
      v_events.push_back(v);
      const double denom = nxy * (R + r * std::cos(v));
      if (std::fabs(denom) > 1e-12) {
        const double cu = std::clamp((d - n_loc[2] * r * std::sin(v)) / denom, -1.0, 1.0);
        const double du = std::acos(cu);
        emit_torus_uv(phi0 + du, v, t_mult[i]);
        if (du > 1e-9) emit_torus_uv(phi0 - du, v, t_mult[i]);
      }
    }
    // Check v = pi explicitly.
    {
      const double denom = nxy * (R - r);
      if (std::fabs(denom) > 1e-12) {
        const double ratio = d / denom;
        if (std::fabs(ratio) <= 1.0 + 1e-9) {
          const double du = std::acos(std::clamp(ratio, -1.0, 1.0));
          const bool tang = std::fabs(std::fabs(ratio) - 1.0) <= 1e-7;
          emit_torus_uv(phi0 + du, kPi, tang);
          if (du > 1e-9) emit_torus_uv(phi0 - du, kPi, tang);
        }
      }
    }
    // Seed regular interior midpoints between consecutive v_events (and cyclic wrap) where P4 > 0.
    v_events.push_back(-kPi);
    v_events.push_back(kPi);
    std::sort(v_events.begin(), v_events.end());
    for (std::size_t i = 0; i + 1 < v_events.size(); ++i) {
      const double vm = 0.5 * (v_events[i] + v_events[i + 1]);
      if (v_events[i + 1] - v_events[i] <= 1e-9) continue;
      const double denom = nxy * (R + r * std::cos(vm));
      if (std::fabs(denom) <= 1e-12) continue;
      const double ratio = (d - n_loc[2] * r * std::sin(vm)) / denom;
      if (std::fabs(ratio) <= 1.0 - 1e-9) {
        const double du = std::acos(ratio);
        emit_torus_uv(phi0 + du, vm, false);
        emit_torus_uv(phi0 - du, vm, false);
      }
    }
    return;
  }

  if (f2.kind == ClosedForm::kSphere && f1.orthonormal && f2.orthonormal) {
    // Sphere center C in torus local coords, radius rho_s.
    double c_loc[3];
    world_to_local(f1, f2.origin, c_loc);
    const double rho_s = std::fabs(f2.s0);
    const double cxy = std::hypot(c_loc[0], c_loc[1]);
    const double c0 = R * R + r * r + dot3(c_loc, c_loc) - rho_s * rho_s;
    // B(v) = c0 + 2*R*r*cos(v) - 2*cz*r*sin(v).
    if (cxy <= 1e-11) {
      // Axisymmetric sphere on torus axis: B(v) = 0 -> quadratic in t = tan(v/2).
      const Poly B_p = {c0 + 2.0 * R * r, -4.0 * c_loc[2] * r, c0 - 2.0 * R * r};
      std::vector<double> t_roots;
      std::vector<bool> t_mult;
      isolate_polynomial_roots_sturm(B_p, 1.0, -1.0, t_roots, &t_mult);
      const double u_mid = 0.5 * (b1_lo[0] + b1_hi[0]);
      for (std::size_t i = 0; i < t_roots.size(); ++i) {
        emit_torus_uv(u_mid, 2.0 * std::atan(t_roots[i]), t_mult[i]);
      }
      if (std::fabs(c0 - 2.0 * R * r) <= 1e-8 * std::max(1.0, c0)) {
        emit_torus_uv(u_mid, kPi, false);
      }
      return;
    }

    const double phi0 = std::atan2(c_loc[1], c_loc[0]);
    // 4 * cxy^2 * (R(1+t^2) + r(1-t^2))^2 - (c0(1+t^2) + 2Rr(1-t^2) - 4*cz*r*t)^2 = 0.
    const Poly ring_p = {R + r, 0.0, R - r};
    const Poly B_p = {c0 + 2.0 * R * r, -4.0 * c_loc[2] * r, c0 - 2.0 * R * r};
    const Poly P4 =
        poly_sub(poly_mul({4.0 * cxy * cxy}, poly_mul(ring_p, ring_p)), poly_mul(B_p, B_p));
    std::vector<double> t_roots;
    std::vector<bool> t_mult;
    isolate_polynomial_roots_sturm(P4, 1.0, -1.0, t_roots, &t_mult);

    std::vector<double> v_events{-kPi, kPi};
    for (std::size_t i = 0; i < t_roots.size(); ++i) {
      const double v = 2.0 * std::atan(t_roots[i]);
      v_events.push_back(v);
      const double denom = 2.0 * cxy * (R + r * std::cos(v));
      const double bv = c0 + 2.0 * R * r * std::cos(v) - 2.0 * c_loc[2] * r * std::sin(v);
      if (std::fabs(denom) > 1e-12) {
        const double du = std::acos(std::clamp(bv / denom, -1.0, 1.0));
        emit_torus_uv(phi0 + du, v, t_mult[i]);
        if (du > 1e-9) emit_torus_uv(phi0 - du, v, t_mult[i]);
      }
    }
    std::sort(v_events.begin(), v_events.end());
    for (std::size_t i = 0; i + 1 < v_events.size(); ++i) {
      if (v_events[i + 1] - v_events[i] <= 1e-9) continue;
      const double vm = 0.5 * (v_events[i] + v_events[i + 1]);
      const double denom = 2.0 * cxy * (R + r * std::cos(vm));
      const double bv = c0 + 2.0 * R * r * std::cos(vm) - 2.0 * c_loc[2] * r * std::sin(vm);
      if (std::fabs(denom) > 1e-12 && std::fabs(bv / denom) <= 1.0 - 1e-9) {
        const double du = std::acos(bv / denom);
        emit_torus_uv(phi0 + du, vm, false);
        emit_torus_uv(phi0 - du, vm, false);
      }
    }
    return;
  }

  // Torus x {Cylinder, Cone, Torus}: exact degree-4 Sturm reductions on meridian circles,
  // latitude circles, and (for cylinder/cone) straight rulings.
  auto seed_torus_meridian = [&](double u_slice) {
    const double cu = std::cos(u_slice), su = std::sin(u_slice);
    double radial[3], m_center[3];
    for (int c = 0; c < 3; ++c) {
      radial[c] = cu * f1.e1[c] + su * f1.e2[c];
      m_center[c] = f1.origin[c] + R * radial[c];
    }
    std::vector<double> vs;
    std::vector<bool> mult;
    if (f2.kind == ClosedForm::kTorus) {
      intersect_circle_torus_sturm(m_center, r, radial, f1.axis, f2, vs, mult);
    } else {
      double q2[16];
      if (!build_quadric_matrix(f2, q2)) return;
      intersect_circle_quadric_sturm(m_center, r, radial, f1.axis, q2, vs, mult);
    }
    for (std::size_t i = 0; i < vs.size(); ++i)
      emit_torus_uv(u_slice, vs[i], mult[i]);
  };

  auto seed_torus_latitude = [&](double v_slice) {
    const double cv = std::cos(v_slice), sv = std::sin(v_slice);
    const double ring_r = R + r * cv;
    if (std::fabs(ring_r) <= 1e-12) return;
    double l_center[3];
    for (int c = 0; c < 3; ++c)
      l_center[c] = f1.origin[c] + r * sv * f1.axis[c];
    std::vector<double> us;
    std::vector<bool> mult;
    if (f2.kind == ClosedForm::kTorus) {
      intersect_circle_torus_sturm(l_center, ring_r, f1.e1, f1.e2, f2, us, mult);
    } else {
      double q2[16];
      if (!build_quadric_matrix(f2, q2)) return;
      intersect_circle_quadric_sturm(l_center, ring_r, f1.e1, f1.e2, q2, us, mult);
    }
    for (std::size_t i = 0; i < us.size(); ++i)
      emit_torus_uv(us[i], v_slice, mult[i]);
  };

  // Symmetry longitudes (plane containing origins and/or partner axis).
  double d_loc[3], a2_loc[3];
  world_to_local(f1, f2.origin, d_loc);
  world_vec_to_local(f1, f2.axis, a2_loc);
  std::vector<double> u_slices;
  if (std::hypot(d_loc[0], d_loc[1]) > 1e-10) {
    const double phi = std::atan2(d_loc[1], d_loc[0]);
    u_slices.push_back(phi);
    u_slices.push_back(phi + kPi);
    u_slices.push_back(phi + kHalfPi);
    u_slices.push_back(phi - kHalfPi);
  }
  if (std::hypot(a2_loc[0], a2_loc[1]) > 1e-10) {
    const double phi = std::atan2(a2_loc[1], a2_loc[0]);
    u_slices.push_back(phi);
    u_slices.push_back(phi + kPi);
  }
  constexpr int kSlices = 12;
  for (int i = 0; i <= kSlices; ++i) {
    const double frac = static_cast<double>(i) / kSlices;
    u_slices.push_back(b1_lo[0] + frac * (b1_hi[0] - b1_lo[0]));
  }
  for (double us : u_slices)
    seed_torus_meridian(us);
  for (int i = 0; i <= 8; ++i) {
    const double frac = static_cast<double>(i) / 8.0;
    seed_torus_latitude(b1_lo[1] + frac * (b1_hi[1] - b1_lo[1]));
  }

  // For Cylinder or Cone: also intersect straight rulings of s2 with torus via exact degree-4
  // Sturm.
  if (f2.kind == ClosedForm::kCylinder || f2.kind == ClosedForm::kCone) {
    for (int i = 0; i <= 12; ++i) {
      const double u2 = b2_lo[0] + (static_cast<double>(i) / 12.0) * (b2_hi[0] - b2_lo[0]);
      const double cu = std::cos(u2), su = std::sin(u2);
      double p0[3], dir[3];
      for (int c = 0; c < 3; ++c) {
        const double rad_v = cu * f2.e1[c] + su * f2.e2[c];
        p0[c] = f2.origin[c] + f2.s0 * rad_v;
        dir[c] = f2.axis[c] + (f2.kind == ClosedForm::kCone ? f2.s1 * rad_v : 0.0);
      }
      std::vector<double> v2s;
      std::vector<bool> mult;
      intersect_line_torus_sturm(p0, dir, f1, b2_lo[1], b2_hi[1], v2s, mult);
      for (std::size_t r_idx = 0; r_idx < v2s.size(); ++r_idx) {
        double pt[3];
        for (int c = 0; c < 3; ++c)
          pt[c] = p0[c] + v2s[r_idx] * dir[c];
        emit_seeds_for_3d_point(geom, s1, f1, b1_lo, b1_hi, per1, s2, f2, b2_lo, b2_hi, per2, pt,
                                mult[r_idx], pt_ws, seeds);
      }
    }
  }
}

void quadric_algebraic_seeds(const CadGeometry& geom, int32_t s1, const double b1_lo[2],
                             const double b1_hi[2], const double p1[2], int32_t s2,
                             const double b2_lo[2], const double b2_hi[2], const double p2[2],
                             const double* coeff_lo, const double* coeff_hi, int64_t coeff_count,
                             std::vector<SsiSeed>& seeds) {
  (void)coeff_lo;
  (void)coeff_hi;
  (void)coeff_count;
  ClosedFrame f1, f2;
  if (!extract_closed_frame(geom, s1, f1) || !extract_closed_frame(geom, s2, f2)) return;
  if (f1.kind == ClosedForm::kTorus || f2.kind == ClosedForm::kTorus) return;

  const double per1[2] = {p1 != nullptr ? p1[0] : 0.0, p1 != nullptr ? p1[1] : 0.0};
  const double per2[2] = {p2 != nullptr ? p2[0] : 0.0, p2 != nullptr ? p2[1] : 0.0};
  EvaluationWorkspace pt_ws;

  // 1. Plane x Plane
  if (f1.kind == ClosedForm::kPlane && f2.kind == ClosedForm::kPlane) {
    double dir[3];
    cross3(f1.axis, f2.axis, dir);
    const double dlen2 = dot3(dir, dir);
    if (dlen2 <= 1e-18) return;
    const double d1 = dot3(f1.axis, f1.origin);
    const double d2 = dot3(f2.axis, f2.origin);
    const double c12 = dot3(f1.axis, f2.axis);
    const double a1 = (d1 - d2 * c12) / dlen2;
    const double a2 = (d2 - d1 * c12) / dlen2;
    const double p0[3] = {a1 * f1.axis[0] + a2 * f2.axis[0], a1 * f1.axis[1] + a2 * f2.axis[1],
                          a1 * f1.axis[2] + a2 * f2.axis[2]};
    double d_unit[3];
    if (!normalize3(dir, d_unit)) return;
    // Clip line to both plane parameter boxes.
    double t_lo = -1e12, t_hi = 1e12;
    auto clip_plane = [&](const ClosedFrame& f, const double lo[2], const double hi[2]) {
      double o_loc[3], d_loc[3];
      world_to_local(f, p0, o_loc);
      world_vec_to_local(f, d_unit, d_loc);
      for (int a = 0; a < 2; ++a) {
        if (std::fabs(d_loc[a]) <= 1e-14) {
          if (o_loc[a] < lo[a] - 1e-9 || o_loc[a] > hi[a] + 1e-9) t_lo = 1.0, t_hi = -1.0;
        } else {
          double ta = (lo[a] - o_loc[a]) / d_loc[a];
          double tb = (hi[a] - o_loc[a]) / d_loc[a];
          if (ta > tb) std::swap(ta, tb);
          t_lo = std::max(t_lo, ta);
          t_hi = std::min(t_hi, tb);
        }
      }
    };
    clip_plane(f1, b1_lo, b1_hi);
    clip_plane(f2, b2_lo, b2_hi);
    if (t_lo <= t_hi) {
      const double tm = 0.5 * (t_lo + t_hi);
      const double pm[3] = {p0[0] + tm * d_unit[0], p0[1] + tm * d_unit[1], p0[2] + tm * d_unit[2]};
      emit_seeds_for_3d_point(geom, s1, f1, b1_lo, b1_hi, per1, s2, f2, b2_lo, b2_hi, per2, pm,
                              false, pt_ws, seeds);
    }
    return;
  }

  // 2. Plane x Quadric (normalize so Plane is s2).
  if (f1.kind == ClosedForm::kPlane && f2.kind != ClosedForm::kPlane) {
    std::vector<SsiSeed> local;
    quadric_algebraic_seeds(geom, s2, b2_lo, b2_hi, p2, s1, b1_lo, b1_hi, p1, coeff_lo, coeff_hi,
                            coeff_count, local);
    for (SsiSeed s : local) {
      std::swap(s.q[0], s.q[2]);
      std::swap(s.q[1], s.q[3]);
      seeds.push_back(s);
    }
    return;
  }
  if (f2.kind == ClosedForm::kPlane) {
    if (f1.kind == ClosedForm::kSphere && f1.orthonormal) {
      const double rel[3] = {f2.origin[0] - f1.origin[0], f2.origin[1] - f1.origin[1],
                             f2.origin[2] - f1.origin[2]};
      const double h = dot3(rel, f2.axis);
      const double R = std::fabs(f1.s0);
      if (std::fabs(h) > R + 1e-8 * std::max(1.0, R)) return;
      double cc[3];
      for (int c = 0; c < 3; ++c)
        cc[c] = f1.origin[c] + h * f2.axis[c];
      if (std::fabs(std::fabs(h) - R) <= 1e-7 * std::max(1.0, R)) {
        emit_seeds_for_3d_point(geom, s1, f1, b1_lo, b1_hi, per1, s2, f2, b2_lo, b2_hi, per2, cc,
                                true, pt_ws, seeds);
        return;
      }
      const double rho = std::sqrt(std::max(0.0, R * R - h * h));
      double ea[3], eb[3];
      build_tangent_frame(f2.axis, ea, eb);
      for (int i = 0; i < 6; ++i) {
        const double ang = (static_cast<double>(i) / 6.0) * kTwoPi;
        double pt[3];
        for (int c = 0; c < 3; ++c)
          pt[c] = cc[c] + rho * (std::cos(ang) * ea[c] + std::sin(ang) * eb[c]);
        emit_seeds_for_3d_point(geom, s1, f1, b1_lo, b1_hi, per1, s2, f2, b2_lo, b2_hi, per2, pt,
                                false, pt_ws, seeds);
      }
      return;
    }
    if (f1.kind == ClosedForm::kCylinder) {
      // Plane equation in cylinder local coords: nx R cos u + ny R sin u + nz v = d.
      const double nx = dot3(f2.axis, f1.e1);
      const double ny = dot3(f2.axis, f1.e2);
      const double nz = dot3(f2.axis, f1.axis);
      const double d = dot3(
          f2.axis, std::array<double, 3>{f2.origin[0] - f1.origin[0], f2.origin[1] - f1.origin[1],
                                         f2.origin[2] - f1.origin[2]}
                       .data());
      const double R = f1.s0;
      const double nxy = std::hypot(nx, ny);
      if (std::fabs(nz) <= 1e-11 * std::max(1.0, nxy)) {
        // Plane parallel to cylinder axis -> 0, 1 (parabolic tangent line), or 2 generator lines.
        if (!(nxy * std::fabs(R) > 0.0)) return;
        const double ratio = d / (nxy * R);
        if (std::fabs(ratio) > 1.0 + 1e-8) return;
        const bool tang = std::fabs(std::fabs(ratio) - 1.0) <= 1e-7;
        const double phi0 = std::atan2(ny, nx);
        const double du = std::acos(std::clamp(ratio, -1.0, 1.0));
        const double pu = per1[0] > 0.0 ? per1[0] : kTwoPi;
        const double v_mid = 0.5 * (b1_lo[1] + b1_hi[1]);
        const double angs[2] = {phi0 + du, phi0 - du};
        for (int k = 0; k < (tang ? 1 : 2); ++k) {
          std::vector<double> us;
          enumerate_periodic_in_range(angs[k], pu, b1_lo[0], b1_hi[0], 1e-6, us);
          for (double u : us) {
            emit_seeds_from_s1_uv(geom, s1, b1_lo, b1_hi, s2, f2, b2_lo, b2_hi, per2, u, v_mid,
                                  tang, pt_ws, seeds);
          }
        }
        return;
      }
      // Oblique plane: v(u) = (d - R*(nx cos u + ny sin u)) / nz -> exact ellipse.
      for (int i = 0; i < 8; ++i) {
        const double u = b1_lo[0] + (static_cast<double>(i) + 0.5) / 8.0 * (b1_hi[0] - b1_lo[0]);
        const double v = (d - R * (nx * std::cos(u) + ny * std::sin(u))) / nz;
        emit_seeds_from_s1_uv(geom, s1, b1_lo, b1_hi, s2, f2, b2_lo, b2_hi, per2, u, v, false,
                              pt_ws, seeds);
      }
      return;
    }
    if (f1.kind == ClosedForm::kCone) {
      const double nx = dot3(f2.axis, f1.e1);
      const double ny = dot3(f2.axis, f1.e2);
      const double nz = dot3(f2.axis, f1.axis);
      const double d = dot3(
          f2.axis, std::array<double, 3>{f2.origin[0] - f1.origin[0], f2.origin[1] - f1.origin[1],
                                         f2.origin[2] - f1.origin[2]}
                       .data());
      const double r0 = f1.s0, slope = f1.s1;
      // Check rulings at 12 angles + tangent/asymptote angles where nz + slope*(nx cos u + ny sin
      // u) = 0.
      const double nxy = std::hypot(nx, ny);
      if (nxy > 1e-12 && std::fabs(slope) > 1e-12) {
        const double phi0 = std::atan2(ny, nx);
        const double ratio = -nz / (slope * nxy);
        if (std::fabs(ratio) <= 1.0 + 1e-8) {
          const double du = std::acos(std::clamp(ratio, -1.0, 1.0));
          const double pu = per1[0] > 0.0 ? per1[0] : kTwoPi;
          const double v_mid = 0.5 * (b1_lo[1] + b1_hi[1]);
          for (double a : {phi0 + du, phi0 - du}) {
            std::vector<double> us;
            enumerate_periodic_in_range(a, pu, b1_lo[0], b1_hi[0], 1e-6, us);
            for (double u : us) {
              emit_seeds_from_s1_uv(geom, s1, b1_lo, b1_hi, s2, f2, b2_lo, b2_hi, per2, u, v_mid,
                                    true, pt_ws, seeds);
            }
          }
        }
      }
      for (int i = 0; i < 12; ++i) {
        const double u = b1_lo[0] + (static_cast<double>(i) + 0.5) / 12.0 * (b1_hi[0] - b1_lo[0]);
        const double nr = nx * std::cos(u) + ny * std::sin(u);
        const double denom = nz + slope * nr;
        if (std::fabs(denom) > 1e-12) {
          const double v = (d - r0 * nr) / denom;
          emit_seeds_from_s1_uv(geom, s1, b1_lo, b1_hi, s2, f2, b2_lo, b2_hi, per2, u, v, false,
                                pt_ws, seeds);
        }
      }
      return;
    }
    return;
  }

  // 3. Sphere x Sphere: radical plane -> exact circle or elliptic tangent point.
  if (f1.kind == ClosedForm::kSphere && f2.kind == ClosedForm::kSphere && f1.orthonormal &&
      f2.orthonormal) {
    const double diff[3] = {f2.origin[0] - f1.origin[0], f2.origin[1] - f1.origin[1],
                            f2.origin[2] - f1.origin[2]};
    const double d = norm3(diff);
    const double r1 = std::fabs(f1.s0), r2 = std::fabs(f2.s0);
    if (!(d > 1e-12)) return;
    if (d > r1 + r2 + 1e-7 * (r1 + r2) || d < std::fabs(r1 - r2) - 1e-7 * (r1 + r2)) return;
    double dir[3];
    for (int c = 0; c < 3; ++c)
      dir[c] = diff[c] / d;
    const double h = (d * d + r1 * r1 - r2 * r2) / (2.0 * d);
    double cc[3];
    for (int c = 0; c < 3; ++c)
      cc[c] = f1.origin[c] + h * dir[c];
    const double rho2 = r1 * r1 - h * h;
    if (rho2 <= 1e-12 * std::max(1.0, r1 * r1)) {
      emit_seeds_for_3d_point(geom, s1, f1, b1_lo, b1_hi, per1, s2, f2, b2_lo, b2_hi, per2, cc,
                              true, pt_ws, seeds);
      return;
    }
    const double rho = std::sqrt(rho2);
    double ea[3], eb[3];
    build_tangent_frame(dir, ea, eb);
    for (int i = 0; i < 6; ++i) {
      const double ang = (static_cast<double>(i) / 6.0) * kTwoPi;
      double pt[3];
      for (int c = 0; c < 3; ++c)
        pt[c] = cc[c] + rho * (std::cos(ang) * ea[c] + std::sin(ang) * eb[c]);
      emit_seeds_for_3d_point(geom, s1, f1, b1_lo, b1_hi, per1, s2, f2, b2_lo, b2_hi, per2, pt,
                              false, pt_ws, seeds);
    }
    return;
  }

  // 4. General Quadric x Quadric:
  //    (a) Exact pencil discriminant det(lambda Q1 - Q2) via Sturm isolation -> isolates all
  //        singular cone apices and rank-2 pair-of-planes X-crossing lines.
  double q1[16], q2[16];
  if (!build_quadric_matrix(f1, q1) || !build_quadric_matrix(f2, q2)) return;

  const Poly pencil = quadric_pencil_determinant(q1, q2);
  std::vector<double> lam_roots;
  std::vector<bool> lam_mult;
  isolate_polynomial_roots_sturm(pencil, 1.0, -1.0, lam_roots, &lam_mult);
  for (double lam : lam_roots) {
    double m[16];
    double mscale = 0.0;
    for (int i = 0; i < 16; ++i) {
      m[i] = lam * q1[i] - q2[i];
      mscale = std::max(mscale, std::fabs(m[i]));
    }
    if (!(mscale > 0.0)) continue;
    for (int i = 0; i < 16; ++i)
      m[i] /= mscale;
    double evals[4], evecs[16];
    jacobi_eigen_4x4(m, evals, evecs);

    // Collect null vectors (|eval| <= 1e-7).
    std::vector<int> null_cols;
    for (int col = 0; col < 4; ++col) {
      if (std::fabs(evals[col]) <= 1e-7) null_cols.push_back(col);
    }
    if (null_cols.size() == 1) {
      const int col = null_cols[0];
      const double w = evecs[12 + col];
      if (std::fabs(w) > 1e-10) {
        const double apex[3] = {evecs[0 + col] / w, evecs[4 + col] / w, evecs[8 + col] / w};
        if (std::fabs(eval_quadric_point(q1, apex)) <= 1e-6 * std::max(1.0, norm3(apex))) {
          emit_seeds_for_3d_point(geom, s1, f1, b1_lo, b1_hi, per1, s2, f2, b2_lo, b2_hi, per2,
                                  apex, true, pt_ws, seeds);
        }
      }
    } else if (null_cols.size() >= 2) {
      // Rank-2 pair-of-planes member: nullspace spans the intersection line of the two planes.
      const int c0 = null_cols[0], c1 = null_cols[1];
      double v0[4] = {evecs[0 + c0], evecs[4 + c0], evecs[8 + c0], evecs[12 + c0]};
      double v1[4] = {evecs[0 + c1], evecs[4 + c1], evecs[8 + c1], evecs[12 + c1]};
      if (std::fabs(v1[3]) > std::fabs(v0[3])) std::swap(v0, v1);
      if (std::fabs(v0[3]) > 1e-10) {
        const double p0[3] = {v0[0] / v0[3], v0[1] / v0[3], v0[2] / v0[3]};
        // Construct direction vector with w = 0: d = v1 - (v1[3]/v0[3]) * v0.
        const double ratio = v1[3] / v0[3];
        double dir[3] = {v1[0] - ratio * v0[0], v1[1] - ratio * v0[1], v1[2] - ratio * v0[2]};
        if (normalize3(dir, dir)) {
          std::vector<double> ts;
          bool is_tan = false;
          intersect_line_quadric(p0, dir, q1, ts, is_tan);
          for (double t : ts) {
            const double pt[3] = {p0[0] + t * dir[0], p0[1] + t * dir[1], p0[2] + t * dir[2]};
            emit_seeds_for_3d_point(geom, s1, f1, b1_lo, b1_hi, per1, s2, f2, b2_lo, b2_hi, per2,
                                    pt, true, pt_ws, seeds);
          }
        }
      }
    }
  }

  //    (b) Exact ruling discriminant Sturm reduction for ruled quadrics (Cylinder/Cone vs Any):
  //        For Cylinder: delta(u) = B(u)^2 - A * C(u) is exact degree-4 in t = tan(u/2).
  //        For Cone: delta(u) = B(u)^2 - A(u) * C(u) is exact degree-8 in t = tan(u/2).
  auto seed_ruled_against = [&](const ClosedFrame& fr, const double br_lo[2], const double br_hi[2],
                                const double pr[2], const ClosedFrame& fo, const double bo_lo[2],
                                const double bo_hi[2], const double po[2], const double qo[16],
                                bool is_swapped) {
    if (fr.kind != ClosedForm::kCylinder && fr.kind != ClosedForm::kCone) return;
    auto qform = [&](const double u[4], const double w[4]) {
      double s = 0.0;
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
          s += u[i] * qo[4 * i + j] * w[j];
      return s;
    };
    const double vo[4] = {fr.origin[0], fr.origin[1], fr.origin[2], 1.0};
    const double ve1[4] = {fr.e1[0], fr.e1[1], fr.e1[2], 0.0};
    const double ve2[4] = {fr.e2[0], fr.e2[1], fr.e2[2], 0.0};
    const double va[4] = {fr.axis[0], fr.axis[1], fr.axis[2], 0.0};

    // Express P0(u) and D(u) in t = tan(u/2) multiplied by (1+t^2):
    // cos u = (1-t^2)/(1+t^2), sin u = 2t/(1+t^2).
    const Poly p_one = {1.0, 0.0, 1.0};
    const Poly p_cos = {1.0, 0.0, -1.0};
    const Poly p_sin = {0.0, 2.0};
    const double r0 = fr.s0;
    const double sl = (fr.kind == ClosedForm::kCone) ? fr.s1 : 0.0;

    auto poly_quad_form = [&](double w_o_a, double w_e1_a, double w_e2_a, double w_a_a,
                              double w_o_b, double w_e1_b, double w_e2_b, double w_a_b) -> Poly {
      // Computes (w_o_a*P1*vo + w_a_a*P1*va + w_e1_a*Pcos*ve1 + w_e2_a*Psin*ve2)^T Q (...)
      const double* vecs[4] = {vo, va, ve1, ve2};
      const Poly polys_a[4] = {poly_mul({w_o_a}, p_one), poly_mul({w_a_a}, p_one),
                               poly_mul({w_e1_a}, p_cos), poly_mul({w_e2_a}, p_sin)};
      const Poly polys_b[4] = {poly_mul({w_o_b}, p_one), poly_mul({w_a_b}, p_one),
                               poly_mul({w_e1_b}, p_cos), poly_mul({w_e2_b}, p_sin)};
      Poly acc;
      for (int i = 0; i < 4; ++i) {
        if (polys_a[i].empty()) continue;
        for (int j = 0; j < 4; ++j) {
          if (polys_b[j].empty()) continue;
          const double qij = qform(vecs[i], vecs[j]);
          if (qij == 0.0) continue;
          acc = poly_add(acc, poly_mul({qij}, poly_mul(polys_a[i], polys_b[j])));
        }
      }
      return acc;
    };

    Poly disc_poly;
    if (fr.kind == ClosedForm::kCylinder) {
      // A is constant = va^T Q va; B(t) = (1+t^2) B(u) has deg 2; C(t) = (1+t^2)^2 C(u) has deg 4.
      const double A_const = qform(va, va);
      const Poly B_t = poly_add(
          poly_mul({qform(va, vo)}, p_one),
          poly_add(poly_mul({r0 * qform(va, ve1)}, p_cos), poly_mul({r0 * qform(va, ve2)}, p_sin)));
      const Poly C_t = poly_quad_form(1.0, r0, r0, 0.0, 1.0, r0, r0, 0.0);
      disc_poly = poly_sub(poly_mul(B_t, B_t), poly_mul({A_const}, C_t));
    } else {
      // Cone: A(t), B(t), C(t) each multiplied by (1+t^2)^2 -> disc = B^2 - A*C has degree <= 8.
      const Poly A_t = poly_quad_form(0.0, sl, sl, 1.0, 0.0, sl, sl, 1.0);
      const Poly B_t = poly_quad_form(0.0, sl, sl, 1.0, 1.0, r0, r0, 0.0);
      const Poly C_t = poly_quad_form(1.0, r0, r0, 0.0, 1.0, r0, r0, 0.0);
      disc_poly = poly_sub(poly_mul(B_t, B_t), poly_mul(A_t, C_t));
    }

    std::vector<double> t_roots;
    std::vector<bool> t_mult;
    isolate_polynomial_roots_sturm(disc_poly, 1.0, -1.0, t_roots, &t_mult);

    std::vector<double> u_events{-kPi, kPi};
    std::vector<std::pair<double, bool>> u_samples;
    for (std::size_t i = 0; i < t_roots.size(); ++i) {
      const double u = 2.0 * std::atan(t_roots[i]);
      u_events.push_back(u);
      u_samples.push_back({u, t_mult[i]});
    }
    std::sort(u_events.begin(), u_events.end());
    for (std::size_t i = 0; i + 1 < u_events.size(); ++i) {
      if (u_events[i + 1] - u_events[i] <= 1e-9) continue;
      const double um = 0.5 * (u_events[i] + u_events[i + 1]);
      u_samples.push_back({um, false});
    }
    u_samples.push_back({0.0, false});
    u_samples.push_back({kHalfPi, false});

    const double pu = pr[0] > 0.0 ? pr[0] : kTwoPi;
    for (const auto& [u_base, mult] : u_samples) {
      std::vector<double> us;
      enumerate_periodic_in_range(u_base, pu, br_lo[0], br_hi[0], 1e-6, us);
      for (double u : us) {
        const double cu = std::cos(u), su = std::sin(u);
        double p0[3], dir[3];
        for (int c = 0; c < 3; ++c) {
          const double rad_v = cu * fr.e1[c] + su * fr.e2[c];
          p0[c] = fr.origin[c] + r0 * rad_v;
          dir[c] = fr.axis[c] + sl * rad_v;
        }
        std::vector<double> vs;
        bool is_tan = false;
        intersect_line_quadric(p0, dir, qo, vs, is_tan);
        for (double v : vs) {
          if (v < br_lo[1] - 1e-6 || v > br_hi[1] + 1e-6) continue;
          double pt[3];
          for (int c = 0; c < 3; ++c)
            pt[c] = p0[c] + v * dir[c];
          std::vector<std::array<double, 2>> uvs_o;
          invert_closed_point(fo, pt, bo_lo, bo_hi, po, 1e-5, uvs_o);
          for (const auto& uvo : uvs_o) {
            double q4[4];
            if (!is_swapped) {
              q4[0] = u, q4[1] = v, q4[2] = uvo[0], q4[3] = uvo[1];
            } else {
              q4[0] = uvo[0], q4[1] = uvo[1], q4[2] = u, q4[3] = v;
            }
            add_seed_if_valid(geom, s1, s2, b1_lo, b1_hi, b2_lo, b2_hi, q4, mult || is_tan, pt_ws,
                              seeds);
          }
        }
      }
    }
  };

  seed_ruled_against(f1, b1_lo, b1_hi, per1, f2, b2_lo, b2_hi, per2, q2, false);
  seed_ruled_against(f2, b2_lo, b2_hi, per2, f1, b1_lo, b1_hi, per1, q1, true);
}

bool fit_ssi_branch_spline(const CadGeometry& geom, int32_t s1, int32_t s2, const double* coeff_lo,
                           const double* coeff_hi, int64_t coeff_count, const SsiBranch& branch,
                           bool is_parabolic, const SsiSingularity* start_sing,
                           const SsiSingularity* end_sing, const double p1[2], const double p2[2],
                           double position_tolerance, double angular_tolerance,
                           SsiFittedSpline& out) {
  out = SsiFittedSpline{};
  const GradualNearestScope mode;
  if (!mode.established() || branch.charts.empty() || !(position_tolerance > 0.0) ||
      !(angular_tolerance > 0.0)) {
    return false;
  }
  const double per[4] = {p1 != nullptr ? p1[0] : 0.0, p1 != nullptr ? p1[1] : 0.0,
                         p2 != nullptr ? p2[0] : 0.0, p2 != nullptr ? p2[1] : 0.0};
  EvaluationWorkspace pt_ws;
  IntervalEvaluationWorkspace iv_ws;
  bind_interval_workspace(iv_ws, coeff_lo, coeff_hi, coeff_count);

  // Build ordered sample list of 4D points + chart indices along the branch.
  struct RawSample {
    double q[4]{};
    int32_t chart_idx = 0;
  };
  std::vector<RawSample> samples;
  samples.reserve(branch.charts.size() + 4);
  auto push_sample = [&](const double q_raw[4], int32_t cidx) {
    double q[4];
    for (int k = 0; k < 4; ++k) {
      q[k] = samples.empty() ? q_raw[k] : wrap_near(q_raw[k], samples.back().q[k], per[k]);
    }
    if (!samples.empty()) {
      double p_prev[3], p_cur[3];
      if (geom.jets(s1, samples.back().q, 0, p_prev, pt_ws) && geom.jets(s1, q, 0, p_cur, pt_ws) &&
          dist3(p_prev, p_cur) <= 1e-11) {
        return;
      }
    }
    RawSample rs;
    for (int k = 0; k < 4; ++k)
      rs.q[k] = q[k];
    rs.chart_idx = cidx;
    samples.push_back(rs);
  };

  if (start_sing != nullptr) {
    double qs[4];
    for (int k = 0; k < 4; ++k) {
      qs[k] = wrap_near(start_sing->q[k], branch.charts.front().start[k], per[k]);
    }
    push_sample(qs, 0);
  }
  push_sample(branch.charts.front().start, 0);
  for (std::size_t i = 0; i < branch.charts.size(); ++i) {
    push_sample(branch.charts[i].end, static_cast<int32_t>(i));
  }
  if (end_sing != nullptr) {
    double qe[4];
    for (int k = 0; k < 4; ++k) {
      qe[k] = wrap_near(end_sing->q[k], branch.charts.back().end[k], per[k]);
    }
    push_sample(qe, static_cast<int32_t>(branch.charts.size() - 1));
  }

  // Ensure at least 4 distinct nodes by subdividing charts if needed.
  auto midpoint_sample = [&](const RawSample& a, const RawSample& b, RawSample& mid_out) -> bool {
    const int32_t cidx = a.chart_idx;
    const SsiChart& ch = branch.charts[static_cast<std::size_t>(cidx)];
    double qm[4];
    for (int k = 0; k < 4; ++k)
      qm[k] = 0.5 * (a.q[k] + b.q[k]);
    int32_t axis = ch.axis;
    double best_d = std::fabs(b.q[axis] - a.q[axis]);
    for (int32_t k = 0; k < 4; ++k) {
      if (std::fabs(b.q[k] - a.q[k]) > best_d) best_d = std::fabs(b.q[k] - a.q[k]), axis = k;
    }
    if (!is_parabolic) {
      if (!newton_polish_ssi_slice(geom, s1, s2, axis, qm[axis], qm, pt_ws)) return false;
    } else {
      ParabolicDeflationFrame pf;
      double dq_tmp[4];
      if (!setup_parabolic_frame(geom, s1, s2, qm, pt_ws, pf, dq_tmp) ||
          !newton_polish_parabolic_slice(geom, s1, s2, pf, axis, qm[axis], qm, pt_ws)) {
        return false;
      }
    }
    for (int k = 0; k < 4; ++k)
      mid_out.q[k] = qm[k];
    mid_out.chart_idx = cidx;
    return true;
  };

  while (samples.size() < 5) {
    std::vector<RawSample> refined;
    refined.reserve(samples.size() * 2);
    for (std::size_t i = 0; i + 1 < samples.size(); ++i) {
      refined.push_back(samples[i]);
      RawSample mid;
      if (midpoint_sample(samples[i], samples[i + 1], mid)) refined.push_back(mid);
    }
    refined.push_back(samples.back());
    if (refined.size() == samples.size()) break;
    samples.swap(refined);
  }
  if (samples.size() < 4) return false;

  // Adaptive C2 cubic B-spline fitting and whole-domain interval verification loop.
  SsiFittedSpline best_fit;
  for (int round = 0; round < 12; ++round) {
    std::vector<SplineNode7> nodes(samples.size());
    double total_len = 0.0;
    std::vector<double> cum_len(samples.size(), 0.0);
    bool build_ok = true;
    for (std::size_t i = 0; i < samples.size(); ++i) {
      const double* prev_t = (i > 0) ? nodes[i - 1].dp3 : nullptr;
      if (!make_spline_node(geom, s1, s2, samples[i].q, is_parabolic, prev_t, pt_ws, nodes[i])) {
        // Near a hyperbolic singularity endpoint, fallback to finite-difference tangent direction.
        double j1[9];
        if (!geom.jets(s1, samples[i].q, 0, j1, pt_ws)) {
          build_ok = false;
          break;
        }
        for (int c = 0; c < 3; ++c)
          nodes[i].p3[c] = j1[c];
        nodes[i].uv1[0] = samples[i].q[0];
        nodes[i].uv1[1] = samples[i].q[1];
        nodes[i].uv2[0] = samples[i].q[2];
        nodes[i].uv2[1] = samples[i].q[3];
        const std::size_t nb = (i == 0) ? 1 : (i - 1);
        const double sgn = (i == 0) ? 1.0 : -1.0;
        double pnb[3];
        if (!geom.jets(s1, samples[nb].q, 0, pnb, pt_ws)) {
          build_ok = false;
          break;
        }
        const double ds = dist3(pnb, nodes[i].p3);
        if (!(ds > 0.0)) {
          build_ok = false;
          break;
        }
        for (int c = 0; c < 3; ++c)
          nodes[i].dp3[c] = sgn * (pnb[c] - nodes[i].p3[c]) / ds;
        nodes[i].duv1[0] = sgn * (samples[nb].q[0] - samples[i].q[0]) / ds;
        nodes[i].duv1[1] = sgn * (samples[nb].q[1] - samples[i].q[1]) / ds;
        nodes[i].duv2[0] = sgn * (samples[nb].q[2] - samples[i].q[2]) / ds;
        nodes[i].duv2[1] = sgn * (samples[nb].q[3] - samples[i].q[3]) / ds;
      }
      if (i > 0) {
        total_len += dist3(nodes[i - 1].p3, nodes[i].p3);
        cum_len[i] = total_len;
      }
    }
    if (!build_ok || !(total_len > 0.0)) return false;

    // Align initial node tangent with chord from node 0 to node 1 (and similarly at end).
    {
      const double ch0[3] = {nodes[1].p3[0] - nodes[0].p3[0], nodes[1].p3[1] - nodes[0].p3[1],
                             nodes[1].p3[2] - nodes[0].p3[2]};
      if (dot3(nodes[0].dp3, ch0) < 0.0) {
        for (int c = 0; c < 3; ++c)
          nodes[0].dp3[c] = -nodes[0].dp3[c];
        nodes[0].duv1[0] = -nodes[0].duv1[0];
        nodes[0].duv1[1] = -nodes[0].duv1[1];
        nodes[0].duv2[0] = -nodes[0].duv2[0];
        nodes[0].duv2[1] = -nodes[0].duv2[1];
      }
      const std::size_t last = nodes.size() - 1;
      const double chn[3] = {nodes[last].p3[0] - nodes[last - 1].p3[0],
                             nodes[last].p3[1] - nodes[last - 1].p3[1],
                             nodes[last].p3[2] - nodes[last - 1].p3[2]};
      if (dot3(nodes[last].dp3, chn) < 0.0) {
        for (int c = 0; c < 3; ++c)
          nodes[last].dp3[c] = -nodes[last].dp3[c];
        nodes[last].duv1[0] = -nodes[last].duv1[0];
        nodes[last].duv1[1] = -nodes[last].duv1[1];
        nodes[last].duv2[0] = -nodes[last].duv2[0];
        nodes[last].duv2[1] = -nodes[last].duv2[1];
      }
    }

    // Scale derivatives from unit arc-length to normalized parameter tau in [0, 1].
    for (std::size_t i = 0; i < nodes.size(); ++i) {
      nodes[i].tau = (i + 1 == nodes.size()) ? 1.0 : (cum_len[i] / total_len);
      for (int c = 0; c < 3; ++c)
        nodes[i].dp3[c] *= total_len;
      nodes[i].duv1[0] *= total_len;
      nodes[i].duv1[1] *= total_len;
      nodes[i].duv2[0] *= total_len;
      nodes[i].duv2[1] *= total_len;
    }

    SsiFittedSpline cand;
    if (!solve_c2_cubic_bspline_7d(nodes, cand)) return false;

    double pos_ub = 0.0, ang_ub = 0.0;
    std::vector<std::size_t> bad_spans;
    const bool certified =
        verify_fitted_spline_interval(geom, s1, s2, cand, is_parabolic, position_tolerance,
                                      angular_tolerance, iv_ws, pos_ub, ang_ub, bad_spans);
    cand.certified_position_bound = pos_ub;
    cand.certified_angular_bound = ang_ub;
    cand.certified = certified;
    best_fit = cand;
    if (certified) {
      out = std::move(cand);
      return true;
    }
    if (bad_spans.empty() || samples.size() > 2048) break;

    // Refine every uncertified span by inserting its polished midpoint sample, and apply 2:1
    // knot-spacing grading to adjacent spans so C2 cubic B-spline continuity does not ring across
    // abrupt knot-ratio jumps.
    const std::size_t n_sp = samples.size() - 1;
    std::vector<uint8_t> split_flag(n_sp, 0);
    for (std::size_t sp : bad_spans) {
      if (sp < n_sp) split_flag[sp] = 1;
    }
    for (std::size_t sp : bad_spans) {
      if (sp >= n_sp) continue;
      const double half_len = 0.5 * (cum_len[sp + 1] - cum_len[sp]);
      if (sp > 0 && (cum_len[sp] - cum_len[sp - 1]) > 1.75 * half_len) split_flag[sp - 1] = 1;
      if (sp + 1 < n_sp && (cum_len[sp + 2] - cum_len[sp + 1]) > 1.75 * half_len) {
        split_flag[sp + 1] = 1;
      }
    }
    std::vector<RawSample> next_samples;
    next_samples.reserve(samples.size() + bad_spans.size());
    bool inserted_any = false;
    for (std::size_t i = 0; i + 1 < samples.size(); ++i) {
      next_samples.push_back(samples[i]);
      if (split_flag[i] != 0) {
        RawSample mid;
        if (midpoint_sample(samples[i], samples[i + 1], mid)) {
          next_samples.push_back(mid);
          inserted_any = true;
        }
      }
    }
    next_samples.push_back(samples.back());
    if (!inserted_any) break;
    samples.swap(next_samples);
  }
  out = std::move(best_fit);
  return out.certified;
}

namespace {

// Periodic-aware two-level 4D AABB index over traced SSI branch charts (branch + 16-chart blocks).
struct ChartSpatialIndex4D {
  static constexpr std::size_t kBlockSize = 16;

  struct BlockBox {
    double lo[4]{};
    double hi[4]{};
    uint8_t full[4]{};
    std::size_t start = 0;
    std::size_t end = 0;
  };

  struct BranchBox {
    double lo[4]{};
    double hi[4]{};
    uint8_t full[4]{};
    bool is_parabolic = false;
    std::size_t branch_idx = 0;
    std::size_t blk_start = 0;
    std::size_t blk_end = 0;
  };

  double per[4]{};
  std::vector<BranchBox> branch_boxes;
  std::vector<BlockBox> block_boxes;

  explicit ChartSpatialIndex4D(const double p[4]) noexcept {
    for (int k = 0; k < 4; ++k)
      per[k] = p[k];
  }

  void append_branch(std::size_t branch_idx, const SsiBranchResult& br, bool is_parabolic) {
    const auto& charts = br.branch.charts;
    if (charts.empty()) return;
    BranchBox bb{};
    bb.branch_idx = branch_idx;
    bb.is_parabolic = is_parabolic;
    bb.blk_start = block_boxes.size();
    for (int k = 0; k < 4; ++k) {
      bb.lo[k] = std::numeric_limits<double>::infinity();
      bb.hi[k] = -std::numeric_limits<double>::infinity();
    }
    for (std::size_t s = 0; s < charts.size(); s += kBlockSize) {
      const std::size_t e = std::min(charts.size(), s + kBlockSize);
      BlockBox blk{};
      blk.start = s;
      blk.end = e;
      for (int k = 0; k < 4; ++k) {
        blk.lo[k] = std::numeric_limits<double>::infinity();
        blk.hi[k] = -std::numeric_limits<double>::infinity();
      }
      for (std::size_t ci = s; ci < e; ++ci) {
        const SsiChart& ch = charts[ci];
        for (int k = 0; k < 4; ++k) {
          blk.lo[k] = std::min(blk.lo[k], ch.lower[k]);
          blk.hi[k] = std::max(blk.hi[k], ch.upper[k]);
        }
      }
      for (int k = 0; k < 4; ++k) {
        blk.full[k] =
            (per[k] > 0.0 && (blk.hi[k] - blk.lo[k]) >= per[k] - 1e-9 * std::max(1.0, per[k])) ? 1u
                                                                                               : 0u;
        bb.lo[k] = std::min(bb.lo[k], blk.lo[k]);
        bb.hi[k] = std::max(bb.hi[k], blk.hi[k]);
      }
      block_boxes.push_back(blk);
    }
    for (int k = 0; k < 4; ++k) {
      bb.full[k] = (per[k] > 0.0 && (bb.hi[k] - bb.lo[k]) >= per[k] - 1e-9 * std::max(1.0, per[k]))
                       ? 1u
                       : 0u;
    }
    bb.blk_end = block_boxes.size();
    branch_boxes.push_back(bb);
  }

  void rebuild(const std::vector<SsiBranchResult>& branches,
               const std::vector<uint8_t>& is_parabolic) {
    branch_boxes.clear();
    block_boxes.clear();
    branch_boxes.reserve(branches.size());
    for (std::size_t i = 0; i < branches.size(); ++i) {
      append_branch(i, branches[i], i < is_parabolic.size() && is_parabolic[i] != 0);
    }
  }

  bool boxes_overlap(const double q_lo[4], const double q_hi[4], const double q_mid[4],
                     const double q_half[4], const double r_lo[4], const double r_hi[4],
                     const uint8_t r_full[4]) const noexcept {
    for (int k = 0; k < 4; ++k) {
      if (per[k] > 0.0) {
        if (r_full[k] != 0) continue;
        const double r_mid = interval_midpoint({r_lo[k], r_hi[k]});
        const double r_half = 0.5 * (r_hi[k] - r_lo[k]);
        const double d = std::fabs(periodic_diff(q_mid[k], r_mid, per[k]));
        if (d > r_half + q_half[k] + 1e-11 * std::max(1.0, per[k])) return false;
      } else {
        if (q_hi[k] < r_lo[k] || q_lo[k] > r_hi[k]) return false;
      }
    }
    return true;
  }

  bool is_point_covered(const std::vector<SsiBranchResult>& branches, const double q[4],
                        double pad = 1e-7) const noexcept {
    double q_lo[4], q_hi[4], q_half[4];
    for (int k = 0; k < 4; ++k) {
      q_lo[k] = q[k] - pad;
      q_hi[k] = q[k] + pad;
      q_half[k] = pad;
    }
    for (const BranchBox& bb : branch_boxes) {
      if (!boxes_overlap(q_lo, q_hi, q, q_half, bb.lo, bb.hi, bb.full)) continue;
      const auto& charts = branches[bb.branch_idx].branch.charts;
      for (std::size_t bi = bb.blk_start; bi < bb.blk_end; ++bi) {
        const BlockBox& blk = block_boxes[bi];
        if (!boxes_overlap(q_lo, q_hi, q, q_half, blk.lo, blk.hi, blk.full)) continue;
        for (std::size_t ci = blk.start; ci < blk.end; ++ci) {
          if (point_in_chart_periodic(q, charts[ci], per, pad)) return true;
        }
      }
    }
    return false;
  }

  bool contained_in_chart(const std::vector<SsiBranchResult>& branches, const double q_lo[4],
                          const double q_hi[4], bool require_regular = false) const noexcept {
    double mid[4], half[4];
    for (int k = 0; k < 4; ++k) {
      mid[k] = interval_midpoint({q_lo[k], q_hi[k]});
      half[k] = 0.5 * (q_hi[k] - q_lo[k]);
    }
    for (const BranchBox& bb : branch_boxes) {
      if (require_regular && bb.is_parabolic) continue;
      if (!boxes_overlap(q_lo, q_hi, mid, half, bb.lo, bb.hi, bb.full)) continue;
      const auto& charts = branches[bb.branch_idx].branch.charts;
      for (std::size_t bi = bb.blk_start; bi < bb.blk_end; ++bi) {
        const BlockBox& blk = block_boxes[bi];
        if (!boxes_overlap(q_lo, q_hi, mid, half, blk.lo, blk.hi, blk.full)) continue;
        for (std::size_t ci = blk.start; ci < blk.end; ++ci) {
          const SsiChart& ch = charts[ci];
          bool inside = true;
          for (int k = 0; k < 4; ++k) {
            const double cmid = interval_midpoint({ch.lower[k], ch.upper[k]});
            const double shift =
                (per[k] > 0.0) ? std::round((mid[k] - cmid) / per[k]) * per[k] : 0.0;
            if (q_lo[k] < ch.lower[k] + shift || q_hi[k] > ch.upper[k] + shift) {
              inside = false;
              break;
            }
          }
          if (inside) return true;
        }
      }
    }
    return false;
  }

  bool find_chart_seam_split(const std::vector<SsiBranchResult>& branches, const double q_lo[4],
                             const double q_hi[4], int32_t& split_ax_out,
                             double& split_val_out) const noexcept {
    double mid[4], half[4];
    for (int k = 0; k < 4; ++k) {
      mid[k] = interval_midpoint({q_lo[k], q_hi[k]});
      half[k] = 0.5 * (q_hi[k] - q_lo[k]);
    }
    for (const BranchBox& bb : branch_boxes) {
      if (!boxes_overlap(q_lo, q_hi, mid, half, bb.lo, bb.hi, bb.full)) continue;
      const auto& charts = branches[bb.branch_idx].branch.charts;
      for (std::size_t bi = bb.blk_start; bi < bb.blk_end; ++bi) {
        const BlockBox& blk = block_boxes[bi];
        if (!boxes_overlap(q_lo, q_hi, mid, half, blk.lo, blk.hi, blk.full)) continue;
        for (std::size_t ci = blk.start; ci < blk.end; ++ci) {
          const SsiChart& ch = charts[ci];
          const int32_t ax = ch.axis;
          if (ax < 0 || ax >= 4) continue;
          bool free_inside = true;
          for (int k = 0; k < 4; ++k) {
            if (k == ax) continue;
            const double cmid = interval_midpoint({ch.lower[k], ch.upper[k]});
            const double shift =
                (per[k] > 0.0) ? std::round((mid[k] - cmid) / per[k]) * per[k] : 0.0;
            if (q_lo[k] < ch.lower[k] + shift || q_hi[k] > ch.upper[k] + shift) {
              free_inside = false;
              break;
            }
          }
          if (!free_inside) continue;
          const double cmid = interval_midpoint({ch.lower[ax], ch.upper[ax]});
          const double shift =
              (per[ax] > 0.0) ? std::round((mid[ax] - cmid) / per[ax]) * per[ax] : 0.0;
          const double c_lo = ch.lower[ax] + shift;
          const double c_hi = ch.upper[ax] + shift;
          if (c_lo > q_lo[ax] && c_lo < q_hi[ax]) {
            split_ax_out = ax;
            split_val_out = c_lo;
            return true;
          }
          if (c_hi > q_lo[ax] && c_hi < q_hi[ax]) {
            split_ax_out = ax;
            split_val_out = c_hi;
            return true;
          }
        }
      }
    }
    return false;
  }
};

struct SsiWorkingContext {
  const CadGeometry& geom;
  int32_t s1;
  int32_t s2;
  double orig_blo[4];
  double orig_bhi[4];
  double march_b1_lo[2];
  double march_b1_hi[2];
  double march_b2_lo[2];
  double march_b2_hi[2];
  double march_blo[4];
  double march_bhi[4];
  double per1[2];
  double per2[2];
  double per[4];
  const double* coeff_lo;
  const double* coeff_hi;
  int64_t coeff_count;
  const SsiOptions& opts;
  uint32_t workers;
};

struct SsiWorkingState {
  EvaluationWorkspace pt_ws;
  IntervalEvaluationWorkspace iv_ws;
  std::vector<SsiBranchResult> traced_branches;
  std::vector<uint8_t> branch_is_parabolic;
  std::vector<SsiSingularity> kept_sings;
  std::vector<SsiBoxPair> failed_seed_boxes;
};

void record_failed_ssi_seed(const SsiWorkingContext& ctx, const double q0[4],
                            std::vector<SsiBoxPair>& failed_seed_boxes) {
  SsiBoxPair fb{};
  for (int k = 0; k < 4; ++k) {
    const double span = std::max(0.0, ctx.orig_bhi[k] - ctx.orig_blo[k]);
    const double pad = std::min(0.5 * ctx.opts.step_size, std::max(1e-6, 1e-3 * span));
    const double qc = std::clamp(q0[k], ctx.orig_blo[k], ctx.orig_bhi[k]);
    fb.lo[k] = std::max(ctx.orig_blo[k], qc - pad);
    fb.hi[k] = std::min(ctx.orig_bhi[k], qc + pad);
  }
  fb.depth = 0;
  fb.loop_free = false;
  failed_seed_boxes.push_back(fb);
}

bool is_at_certified_ssi_singularity(const SsiWorkingContext& ctx, SsiWorkingState& st,
                                     const double q[4]) {
  const int32_t sidx =
      find_matching_singularity(ctx.geom, ctx.s1, q, ctx.per, st.kept_sings, 1e-5, st.pt_ws);
  return sidx >= 0 && st.kept_sings[static_cast<std::size_t>(sidx)].certified &&
         periodic_dist4(q, st.kept_sings[static_cast<std::size_t>(sidx)].q, ctx.per) <= 1e-4;
}

bool trace_ssi_from_interior_seed(const SsiWorkingContext& ctx, SsiWorkingState& st,
                                  const double q0[4], bool prefer_one_dir, int32_t forced_sign,
                                  bool is_boundary_seed = false,
                                  ChartSpatialIndex4D* live_index = nullptr) {
  const bool covered = live_index != nullptr
                           ? live_index->is_point_covered(st.traced_branches, q0)
                           : is_point_covered_by_branches(q0, ctx.per, st.traced_branches);
  if (covered || is_at_certified_ssi_singularity(ctx, st, q0)) return true;

  double p_pt[3], t3[3], dq[4];
  if (!compute_ssi_tangent(ctx.geom, ctx.s1, ctx.s2, q0, +1, st.pt_ws, p_pt, t3, dq)) {
    record_failed_ssi_seed(ctx, q0, st.failed_seed_boxes);
    return false;
  }
  const int32_t sign0 = prefer_one_dir ? forced_sign : +1;
  TracedHalf fwd = trace_regular_half(
      ctx.geom, ctx.s1, ctx.march_b1_lo, ctx.march_b1_hi, ctx.s2, ctx.march_b2_lo, ctx.march_b2_hi,
      ctx.per, ctx.coeff_lo, ctx.coeff_hi, ctx.coeff_count, q0, sign0, ctx.opts.step_size,
      ctx.opts.max_steps, st.kept_sings, ctx.orig_blo, ctx.orig_bhi, st.pt_ws);
  if (!fwd.ok) {
    record_failed_ssi_seed(ctx, q0, st.failed_seed_boxes);
    return false;
  }
  if (fwd.branch.closed || prefer_one_dir) {
    if (fwd.branch.charts.empty()) {
      if (is_boundary_seed) return true;
      record_failed_ssi_seed(ctx, q0, st.failed_seed_boxes);
      return false;
    }
    SsiBranchResult br;
    br.branch = std::move(fwd.branch);
    br.end_singularity = fwd.end_sing;
    const std::size_t bidx = st.traced_branches.size();
    st.traced_branches.push_back(std::move(br));
    st.branch_is_parabolic.push_back(0u);
    if (live_index != nullptr) live_index->append_branch(bidx, st.traced_branches.back(), false);
    return true;
  }
  TracedHalf bwd = trace_regular_half(
      ctx.geom, ctx.s1, ctx.march_b1_lo, ctx.march_b1_hi, ctx.s2, ctx.march_b2_lo, ctx.march_b2_hi,
      ctx.per, ctx.coeff_lo, ctx.coeff_hi, ctx.coeff_count, q0, -sign0, ctx.opts.step_size,
      ctx.opts.max_steps, st.kept_sings, ctx.orig_blo, ctx.orig_bhi, st.pt_ws);
  if (!bwd.ok) {
    record_failed_ssi_seed(ctx, q0, st.failed_seed_boxes);
    return false;
  }
  if (fwd.branch.charts.empty() && bwd.branch.charts.empty()) {
    record_failed_ssi_seed(ctx, q0, st.failed_seed_boxes);
    return false;
  }
  SsiBranchResult br;
  if (!bwd.branch.charts.empty()) {
    reverse_branch_in_place(bwd.branch);
    br.branch.charts.insert(br.branch.charts.end(), bwd.branch.charts.begin(),
                            bwd.branch.charts.end());
    br.start_singularity = bwd.end_sing;
  }
  br.branch.charts.insert(br.branch.charts.end(), fwd.branch.charts.begin(),
                          fwd.branch.charts.end());
  br.end_singularity = fwd.end_sing;
  br.branch.closed = false;
  br.branch.complete = !br.branch.charts.empty();
  const std::size_t bidx = st.traced_branches.size();
  st.traced_branches.push_back(std::move(br));
  st.branch_is_parabolic.push_back(0u);
  if (live_index != nullptr) live_index->append_branch(bidx, st.traced_branches.back(), false);
  return true;
}

// Stage 4: Parallel certified singularity deflation with worker-hoisted evaluation workspaces.
int32_t run_ssi_singularity_deflation(const SsiWorkingContext& ctx,
                                      const std::vector<SsiBoxPair>& all_sing_boxes,
                                      const std::vector<SsiSeed>& algebraic_seeds,
                                      std::vector<SsiSingularity>& raw_sings,
                                      std::vector<uint8_t>& cand_resolved) {
  struct SingJob {
    double q_init[4]{};
    double lo[4]{};
    double hi[4]{};
    int32_t source_cand_idx = -1;
  };
  std::vector<SingJob> sing_jobs;
  sing_jobs.reserve(all_sing_boxes.size() + algebraic_seeds.size());

  for (std::size_t i = 0; i < all_sing_boxes.size(); ++i) {
    SingJob job;
    for (int k = 0; k < 4; ++k) {
      job.lo[k] = all_sing_boxes[i].lo[k];
      job.hi[k] = all_sing_boxes[i].hi[k];
      job.q_init[k] = interval_midpoint({job.lo[k], job.hi[k]});
    }
    job.source_cand_idx = static_cast<int32_t>(i);
    sing_jobs.push_back(job);
  }
  for (const SsiSeed& s : algebraic_seeds) {
    if (!s.is_singular_hint) continue;
    SingJob job;
    for (int k = 0; k < 4; ++k) {
      job.q_init[k] = s.q[k];
      const double rad = std::min(0.25, 0.25 * std::max(1e-3, ctx.orig_bhi[k] - ctx.orig_blo[k]));
      job.lo[k] = std::max(ctx.orig_blo[k], s.q[k] - rad);
      job.hi[k] = std::min(ctx.orig_bhi[k], s.q[k] + rad);
    }
    sing_jobs.push_back(job);
  }

  struct SingJobResult {
    SsiSingularity sing{};
    int32_t status = PHX_MC_UNRESOLVED;
  };
  std::vector<SingJobResult> sing_results(sing_jobs.size());
  if (!sing_jobs.empty()) {
    const std::size_t chunk_sz =
        std::max<std::size_t>(1, sing_jobs.size() / (ctx.workers * 4u + 1u));
    const int32_t pst =
        parallel_for(sing_jobs.size(), ParallelRequest{chunk_sz, ctx.workers},
                     [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
                       const GradualNearestScope wmode;
                       if (!wmode.established()) return PHX_MC_INTERNAL_ERROR;
                       EvaluationWorkspace w_pt;
                       IntervalEvaluationWorkspace w_iv;
                       for (std::size_t idx = begin; idx < end; ++idx) {
                         const SingJob& j = sing_jobs[idx];
                         sing_results[idx].status = deflate_ssi_singularity(
                             ctx.geom, ctx.s1, ctx.s2, j.q_init, j.lo, j.hi, ctx.coeff_lo,
                             ctx.coeff_hi, ctx.coeff_count, w_pt, w_iv, sing_results[idx].sing);
                       }
                       return PHX_MC_OK;
                     });
    if (pst != PHX_MC_OK) return pst;
  }

  raw_sings.clear();
  cand_resolved.assign(all_sing_boxes.size(), 0);
  auto add_unique_singularity = [&](const SsiSingularity& cand) {
    if (cand.kind != SingularityKind::kElliptic && cand.kind != SingularityKind::kHyperbolic &&
        cand.kind != SingularityKind::kParabolic) {
      return;
    }
    const double scale = std::max(1.0, norm3(cand.point));
    for (SsiSingularity& existing : raw_sings) {
      if (dist3(existing.point, cand.point) <= 1e-5 * scale &&
          periodic_dist4(existing.q, cand.q, ctx.per) <= 1e-3) {
        if (cand.certified && !existing.certified) existing = cand;
        return;
      }
    }
    raw_sings.push_back(cand);
  };

  for (std::size_t i = 0; i < sing_jobs.size(); ++i) {
    if (sing_results[i].status != PHX_MC_OK) continue;
    const SsiSingularity& s = sing_results[i].sing;
    if (s.certified &&
        (s.kind == SingularityKind::kElliptic || s.kind == SingularityKind::kHyperbolic ||
         s.kind == SingularityKind::kParabolic)) {
      add_unique_singularity(s);
      if (sing_jobs[i].source_cand_idx >= 0) {
        cand_resolved[static_cast<std::size_t>(sing_jobs[i].source_cand_idx)] = 1;
      }
    }
  }

  std::sort(raw_sings.begin(), raw_sings.end(),
            [](const SsiSingularity& a, const SsiSingularity& b) {
              for (int c = 0; c < 3; ++c) {
                if (a.point[c] != b.point[c]) return a.point[c] < b.point[c];
              }
              for (int k = 0; k < 4; ++k) {
                if (a.q[k] != b.q[k]) return a.q[k] < b.q[k];
              }
              return static_cast<int32_t>(a.kind) < static_cast<int32_t>(b.kind);
            });
  return PHX_MC_OK;
}

// Stage 5: Parabolic tangency tracing, hyperbolic ray launching, and boundary/algebraic marching.
void run_ssi_branch_tracing(const SsiWorkingContext& ctx,
                            const std::vector<SsiSingularity>& raw_sings,
                            std::vector<BoundarySeed>& boundary_seeds,
                            std::vector<SsiSeed>& algebraic_seeds, SsiWorkingState& st) {
  // 5A. Keep elliptic and hyperbolic singularities; trace and deduplicate 1D parabolic curves.
  for (const SsiSingularity& s : raw_sings) {
    if (s.kind != SingularityKind::kParabolic) {
      st.kept_sings.push_back(s);
      continue;
    }
    // Skip duplicate parabolic points lying along an already-traced parabolic tangency branch.
    if (is_point_covered_by_branches(s.q, ctx.per, st.traced_branches)) continue;
    const auto sing_idx = static_cast<int32_t>(st.kept_sings.size());
    st.kept_sings.push_back(s);

    double q_par[4] = {s.q[0], s.q[1], s.q[2], s.q[3]};
    {
      ParabolicDeflationFrame pf;
      double dq_p[4];
      if (setup_parabolic_frame(ctx.geom, ctx.s1, ctx.s2, q_par, st.pt_ws, pf, dq_p)) {
        int32_t pax = 0;
        for (int32_t k = 1; k < 4; ++k) {
          if (std::fabs(dq_p[k]) > std::fabs(dq_p[pax])) pax = k;
        }
        newton_polish_parabolic_slice(ctx.geom, ctx.s1, ctx.s2, pf, pax, q_par[pax], q_par,
                                      st.pt_ws);
      }
    }
    double dir_pos[4] = {s.branch_tangents[0][0], s.branch_tangents[0][1], s.branch_tangents[0][2],
                         s.branch_tangents[0][3]};
    double dir_neg[4] = {-dir_pos[0], -dir_pos[1], -dir_pos[2], -dir_pos[3]};
    SsiBranch fwd, bwd;
    const bool ok_f = trace_parabolic_half(ctx.geom, ctx.s1, ctx.s2, ctx.march_blo, ctx.march_bhi,
                                           ctx.per, q_par, dir_pos, ctx.opts.step_size,
                                           ctx.opts.max_steps, st.pt_ws, st.iv_ws, fwd);
    if (ok_f && fwd.closed) {
      SsiBranchResult br;
      br.branch = std::move(fwd);
      br.start_singularity = sing_idx;
      br.end_singularity = sing_idx;
      st.traced_branches.push_back(std::move(br));
      st.branch_is_parabolic.push_back(1u);
      continue;
    }
    const bool ok_b = trace_parabolic_half(ctx.geom, ctx.s1, ctx.s2, ctx.march_blo, ctx.march_bhi,
                                           ctx.per, q_par, dir_neg, ctx.opts.step_size,
                                           ctx.opts.max_steps, st.pt_ws, st.iv_ws, bwd);
    if (ok_f || ok_b) {
      SsiBranch full;
      if (!bwd.charts.empty()) {
        reverse_branch_in_place(bwd);
        full.charts.insert(full.charts.end(), bwd.charts.begin(), bwd.charts.end());
      }
      if (!fwd.charts.empty()) {
        full.charts.insert(full.charts.end(), fwd.charts.begin(), fwd.charts.end());
      }
      full.complete = (ok_f && ok_b) && !full.charts.empty();
      full.closed = false;
      if (full.complete) {
        SsiBranchResult br;
        br.branch = std::move(full);
        br.start_singularity = sing_idx;
        br.end_singularity = sing_idx;
        st.traced_branches.push_back(std::move(br));
        st.branch_is_parabolic.push_back(1u);
      }
    }
  }

  for (std::size_t si = 0; si < st.kept_sings.size(); ++si) {
    if (st.kept_sings[si].kind != SingularityKind::kParabolic || !st.kept_sings[si].certified) {
      continue;
    }
    bool has_branch = false;
    for (const auto& br : st.traced_branches) {
      if (br.start_singularity == static_cast<int32_t>(si) ||
          br.end_singularity == static_cast<int32_t>(si)) {
        has_branch = true;
        break;
      }
    }
    if (!has_branch) record_failed_ssi_seed(ctx, st.kept_sings[si].q, st.failed_seed_boxes);
  }

  // 5B. Hyperbolic singularity branch launching: launch all 4 outgoing rays
  // +-branch_tangents[0..1].
  for (std::size_t si = 0; si < st.kept_sings.size(); ++si) {
    if (st.kept_sings[si].kind != SingularityKind::kHyperbolic) continue;
    const SsiSingularity sing = st.kept_sings[si];
    for (int b = 0; b < 2; ++b) {
      for (int sgn : {1, -1}) {
        double ray[4];
        for (int k = 0; k < 4; ++k)
          ray[k] = static_cast<double>(sgn) * sing.branch_tangents[b][k];
        int32_t dom_axis = 0;
        for (int32_t k = 1; k < 4; ++k) {
          if (std::fabs(ray[k]) > std::fabs(ray[dom_axis])) dom_axis = k;
        }
        bool launched = false;
        for (double delta : {2e-3, 5e-3, 1e-2, 5e-4, 2e-2}) {
          double q_off[4];
          for (int k = 0; k < 4; ++k)
            q_off[k] = sing.q[k] + delta * ray[k];
          if (!inside_box4(q_off, ctx.march_blo, ctx.march_bhi, 0.0)) continue;
          if (!newton_polish_ssi_slice(ctx.geom, ctx.s1, ctx.s2, dom_axis, q_off[dom_axis], q_off,
                                       st.pt_ws)) {
            continue;
          }
          if (!inside_box4(q_off, ctx.march_blo, ctx.march_bhi, 0.0)) continue;
          // Ensure this ray has not already been traced from the opposite end.
          if (is_point_covered_by_branches(q_off, ctx.per, st.traced_branches)) {
            launched = true;
            break;
          }
          double q_probe[4];
          for (int k = 0; k < 4; ++k) {
            q_probe[k] = sing.q[k] + std::max(0.03, 5.0 * delta) * ray[k];
          }
          if (inside_box4(q_probe, ctx.march_blo, ctx.march_bhi, 0.0) &&
              newton_polish_ssi_slice(ctx.geom, ctx.s1, ctx.s2, dom_axis, q_probe[dom_axis],
                                      q_probe, st.pt_ws) &&
              is_point_covered_by_branches(q_probe, ctx.per, st.traced_branches)) {
            launched = true;
            break;
          }

          double p_off[3], t3_pos[3], dq_pos[4];
          if (!compute_ssi_tangent(ctx.geom, ctx.s1, ctx.s2, q_off, +1, st.pt_ws, p_off, t3_pos,
                                   dq_pos)) {
            continue;
          }
          double align = 0.0;
          for (int k = 0; k < 4; ++k)
            align += dq_pos[k] * ray[k];
          const int32_t tsign = (align >= 0.0) ? +1 : -1;

          // Warm-up march directly (without premature singularity snapping) to clear x*,
          // then hand off to trace_regular_half at full opts.step_size.
          const double h_init = std::min(ctx.opts.step_size, std::max(0.5 * delta, 1e-3));
          SsiBranch warmup;
          const int32_t wst =
              march_ssi_branch(ctx.geom, ctx.s1, ctx.march_b1_lo, ctx.march_b1_hi, ctx.s2,
                               ctx.march_b2_lo, ctx.march_b2_hi, ctx.coeff_lo, ctx.coeff_hi,
                               ctx.coeff_count, q_off, tsign, h_init, 12, warmup);
          if (warmup.charts.empty()) continue;

          SsiBranchResult br;
          br.start_singularity = static_cast<int32_t>(si);
          br.branch = std::move(warmup);
          if (wst == PHX_MC_OK && br.branch.complete) {
            // Short arc reached boundary or closed cleanly during warm-up.
          } else {
            double q_cont[4];
            for (int k = 0; k < 4; ++k)
              q_cont[k] = br.branch.charts.back().end[k];
            TracedHalf rest = trace_regular_half(
                ctx.geom, ctx.s1, ctx.march_b1_lo, ctx.march_b1_hi, ctx.s2, ctx.march_b2_lo,
                ctx.march_b2_hi, ctx.per, ctx.coeff_lo, ctx.coeff_hi, ctx.coeff_count, q_cont,
                tsign, ctx.opts.step_size, ctx.opts.max_steps, st.kept_sings, ctx.orig_blo,
                ctx.orig_bhi, st.pt_ws, static_cast<int32_t>(si));
            if (!rest.ok) continue;
            br.branch.charts.insert(br.branch.charts.end(), rest.branch.charts.begin(),
                                    rest.branch.charts.end());
            br.branch.closed = rest.branch.closed;
            br.branch.complete = true;
            br.end_singularity = rest.end_sing;
          }
          // Check whether the ray returned to the same hyperbolic singularity (figure-8 / Viviani).
          if (br.end_singularity < 0 && !br.branch.closed && !br.branch.charts.empty()) {
            const int32_t near_end = find_matching_singularity(
                ctx.geom, ctx.s1, br.branch.charts.back().end, ctx.per, st.kept_sings,
                std::max(1e-2, 2.0 * ctx.opts.step_size), st.pt_ws);
            if (near_end >= 0) br.end_singularity = near_end;
          }
          st.traced_branches.push_back(std::move(br));
          st.branch_is_parabolic.push_back(0u);
          launched = true;
          break;
        }
        if (!launched) {
          double q_in[4];
          for (int k = 0; k < 4; ++k)
            q_in[k] = sing.q[k] + 2e-3 * ray[k];
          if (inside_box4(q_in, ctx.orig_blo, ctx.orig_bhi, 0.0)) {
            record_failed_ssi_seed(ctx, q_in, st.failed_seed_boxes);
          }
        }
      }
    }
  }

  // 5C. Trace all regular boundary seeds (choosing inward direction for true boundaries).
  std::sort(boundary_seeds.begin(), boundary_seeds.end(),
            [](const BoundarySeed& a, const BoundarySeed& b) {
              for (int k = 0; k < 4; ++k) {
                if (a.q[k] != b.q[k]) return a.q[k] < b.q[k];
              }
              return a.boundary_axis < b.boundary_axis;
            });
  for (const BoundarySeed& bs : boundary_seeds) {
    if (is_point_covered_by_branches(bs.q, ctx.per, st.traced_branches) ||
        is_at_certified_ssi_singularity(ctx, st, bs.q)) {
      continue;
    }
    if (bs.is_periodic_seam) {
      trace_ssi_from_interior_seed(ctx, st, bs.q, false, +1, true);
      continue;
    }
    double p_pt[3], t3[3], dq[4];
    if (!compute_ssi_tangent(ctx.geom, ctx.s1, ctx.s2, bs.q, +1, st.pt_ws, p_pt, t3, dq)) {
      record_failed_ssi_seed(ctx, bs.q, st.failed_seed_boxes);
      continue;
    }
    const double comp = dq[bs.boundary_axis];
    if (std::fabs(comp) > 1e-10) {
      const int32_t inward = bs.is_upper ? (comp < 0.0 ? +1 : -1) : (comp > 0.0 ? +1 : -1);
      trace_ssi_from_interior_seed(ctx, st, bs.q, true, inward, true);
    } else {
      trace_ssi_from_interior_seed(ctx, st, bs.q, false, +1, true);
    }
  }

  // 5D. Trace all regular algebraic seeds (canonically sorted).
  std::sort(algebraic_seeds.begin(), algebraic_seeds.end(), [](const SsiSeed& a, const SsiSeed& b) {
    for (int k = 0; k < 4; ++k) {
      if (a.q[k] != b.q[k]) return a.q[k] < b.q[k];
    }
    return a.is_singular_hint < b.is_singular_hint;
  });
  for (const SsiSeed& s : algebraic_seeds) {
    if (s.is_singular_hint) continue;
    trace_ssi_from_interior_seed(ctx, st, s.q, false, +1);
  }
}

// Stage 6: Certified 4x4 critical-point Krawczyk interior loop detection.
// Guarantees isolating every interior closed loop with zero boundary crossings.
int32_t run_ssi_critical_point_detection(const SsiWorkingContext& ctx,
                                         const std::vector<SsiBoxPair>& loop_free_boxes,
                                         const std::vector<SsiBoxPair>& all_sing_boxes,
                                         const std::vector<uint8_t>& cand_resolved,
                                         SsiWorkingState& st,
                                         std::vector<SsiBoxPair>& crit_unresolved) {
  ChartSpatialIndex4D stage5_index(ctx.per);
  stage5_index.rebuild(st.traced_branches, st.branch_is_parabolic);

  // Boxes strictly contained inside a Krawczyk-certified regular Stage-5 chart cannot contain
  // any disconnected interior closed loop (uniqueness of the chart graph holds throughout the box).
  std::vector<SsiBoxPair> crit_boxes;
  crit_boxes.reserve(loop_free_boxes.size() + all_sing_boxes.size());
  for (const SsiBoxPair& bp : loop_free_boxes) {
    if (!stage5_index.contained_in_chart(st.traced_branches, bp.lo, bp.hi,
                                         /*require_regular=*/true)) {
      crit_boxes.push_back(bp);
    }
  }
  for (std::size_t i = 0; i < all_sing_boxes.size(); ++i) {
    if (cand_resolved[i] == 0 &&
        !stage5_index.contained_in_chart(st.traced_branches, all_sing_boxes[i].lo,
                                         all_sing_boxes[i].hi, /*require_regular=*/true)) {
      crit_boxes.push_back(all_sing_boxes[i]);
    }
  }

  crit_unresolved.clear();
  if (crit_boxes.empty()) return PHX_MC_OK;

  std::vector<std::vector<SsiSeed>> crit_slots(crit_boxes.size());
  std::vector<std::vector<SsiBoxPair>> crit_unres_slots(crit_boxes.size());
  const std::size_t chunk_sz =
      std::max<std::size_t>(1, crit_boxes.size() / (ctx.workers * 4u + 1u));
  const double dirs[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
  const int32_t pst = parallel_for(
      crit_boxes.size(), ParallelRequest{chunk_sz, ctx.workers},
      [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
        const GradualNearestScope wmode;
        if (!wmode.established()) return PHX_MC_INTERNAL_ERROR;
        IntervalEvaluationWorkspace w_iv;
        bind_interval_workspace(w_iv, ctx.coeff_lo, ctx.coeff_hi, ctx.coeff_count);
        EvaluationWorkspace w_pt;
        for (std::size_t idx = begin; idx < end; ++idx) {
          bool any_dir_complete = false;
          std::vector<SsiBoxPair> best_unres;
          for (int d = 0; d < 3; ++d) {
            std::vector<SsiBoxPair> dir_unres;
            isolate_critical_points_in_box(ctx.geom, ctx.s1, ctx.s2, dirs[d], crit_boxes[idx], w_iv,
                                           w_pt, crit_slots[idx], &dir_unres);
            if (dir_unres.empty()) {
              // Every interior closed loop attains extrema along any axis unless planar-orthogonal
              // (which produces non-empty unresolved boxes), so one complete axis suffices.
              any_dir_complete = true;
              break;
            }
            if (best_unres.empty() || dir_unres.size() < best_unres.size()) {
              best_unres = std::move(dir_unres);
            }
          }
          if (!any_dir_complete && !best_unres.empty()) {
            crit_unres_slots[idx] = std::move(best_unres);
          }
        }
        return PHX_MC_OK;
      });
  if (pst != PHX_MC_OK) return pst;

  std::vector<SsiSeed> critical_seeds;
  for (auto& slot : crit_slots) {
    critical_seeds.insert(critical_seeds.end(), slot.begin(), slot.end());
  }
  for (auto& slot : crit_unres_slots) {
    crit_unresolved.insert(crit_unresolved.end(), slot.begin(), slot.end());
  }
  std::sort(critical_seeds.begin(), critical_seeds.end(), [](const SsiSeed& a, const SsiSeed& b) {
    for (int k = 0; k < 4; ++k) {
      if (a.q[k] != b.q[k]) return a.q[k] < b.q[k];
    }
    return false;
  });
  for (const SsiSeed& s : critical_seeds) {
    trace_ssi_from_interior_seed(ctx, st, s.q, false, +1, false, &stage5_index);
  }
  return PHX_MC_OK;
}

bool is_ssi_box_covered_or_empty(const SsiWorkingContext& ctx,
                                 const std::vector<SsiBranchResult>& traced_branches,
                                 const std::vector<SsiSingularity>& kept_sings,
                                 const ChartSpatialIndex4D& chart_idx, const SsiBoxPair& root_bp,
                                 IntervalEvaluationWorkspace& iv_ws) {
  struct B4 {
    double lo[4];
    double hi[4];
    int32_t depth;
  };
  auto covered_by_certified_sing = [&](const B4& cur) -> bool {
    double mid[4];
    double max_w = 0.0;
    for (int k = 0; k < 4; ++k) {
      mid[k] = interval_midpoint({cur.lo[k], cur.hi[k]});
      max_w = std::max(max_w, cur.hi[k] - cur.lo[k]);
    }
    const double sing_rad = std::max(0.05, 2.0 * ctx.opts.step_size);
    if (max_w > sing_rad) return false;
    for (const SsiSingularity& s : kept_sings) {
      if (!s.certified) continue;
      bool in_box = true;
      for (int k = 0; k < 4; ++k) {
        const double sw = wrap_near(s.q[k], mid[k], ctx.per[k]);
        if (sw < cur.lo[k] - 1e-4 || sw > cur.hi[k] + 1e-4) {
          in_box = false;
          break;
        }
      }
      if (in_box) return true;
    }
    return false;
  };

  std::vector<B4> stack;
  B4 r{};
  for (int k = 0; k < 4; ++k)
    r.lo[k] = root_bp.lo[k], r.hi[k] = root_bp.hi[k];
  stack.push_back(r);
  int32_t visited = 0;
  while (!stack.empty() && visited < 512) {
    const B4 cur = stack.back();
    stack.pop_back();
    ++visited;
    double a1_lo[3], a1_hi[3], a2_lo[3], a2_hi[3];
    if (surface_box_aabb(ctx.geom, ctx.s1, cur.lo, cur.hi, iv_ws, a1_lo, a1_hi) &&
        surface_box_aabb(ctx.geom, ctx.s2, cur.lo + 2, cur.hi + 2, iv_ws, a2_lo, a2_hi)) {
      bool disj = false;
      for (int c = 0; c < 3; ++c) {
        if (a1_hi[c] < a2_lo[c] || a2_hi[c] < a1_lo[c]) disj = true;
      }
      if (disj) continue;
    }
    if (chart_idx.contained_in_chart(traced_branches, cur.lo, cur.hi) ||
        covered_by_certified_sing(cur)) {
      continue;
    }
    if (cur.depth >= 14) return false;
    int32_t split_ax = 0;
    double m = 0.0;
    if (!chart_idx.find_chart_seam_split(traced_branches, cur.lo, cur.hi, split_ax, m)) {
      double widest = -1.0;
      for (int k = 0; k < 4; ++k) {
        const double w = cur.hi[k] - cur.lo[k];
        if (w > widest) widest = w, split_ax = k;
      }
      m = interval_midpoint({cur.lo[split_ax], cur.hi[split_ax]});
    }
    if (!(m > cur.lo[split_ax] && m < cur.hi[split_ax])) return false;
    B4 c0 = cur, c1 = cur;
    c0.hi[split_ax] = m;
    c1.lo[split_ax] = m;
    c0.depth = c1.depth = cur.depth + 1;
    stack.push_back(c1);
    stack.push_back(c0);
  }
  return stack.empty();
}

// Stage 7: Verify remaining candidate boxes via 4D spatial chart index and parallel screening.
int32_t run_ssi_coverage_verification(const SsiWorkingContext& ctx,
                                      const std::vector<SsiBoxPair>& all_sing_boxes,
                                      const std::vector<uint8_t>& cand_resolved,
                                      const std::vector<SsiBoxPair>& crit_unresolved,
                                      SsiWorkingState& st,
                                      std::vector<SsiBoxPair>& unresolved_out) {
  ChartSpatialIndex4D chart_idx(ctx.per);
  chart_idx.rebuild(st.traced_branches, st.branch_is_parabolic);

  // Screen candidate boxes in parallel (read-only over traced_branches, kept_sings, and chart_idx).
  std::vector<std::size_t> active_sing_indices;
  active_sing_indices.reserve(all_sing_boxes.size());
  for (std::size_t i = 0; i < all_sing_boxes.size(); ++i) {
    if (cand_resolved[i] == 0) active_sing_indices.push_back(i);
  }
  std::vector<uint8_t> sing_screened_ok(active_sing_indices.size(), 0);
  if (!active_sing_indices.empty()) {
    const std::size_t n_act = active_sing_indices.size();
    if (n_act < 8 || ctx.workers <= 1u) {
      for (std::size_t idx = 0; idx < n_act; ++idx) {
        if (is_ssi_box_covered_or_empty(ctx, st.traced_branches, st.kept_sings, chart_idx,
                                        all_sing_boxes[active_sing_indices[idx]], st.iv_ws)) {
          sing_screened_ok[idx] = 1u;
        }
      }
    } else {
      const std::size_t chunk_sz = std::max<std::size_t>(1, n_act / (ctx.workers * 4u + 1u));
      const int32_t pst = parallel_for(
          n_act, ParallelRequest{chunk_sz, ctx.workers},
          [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
            const GradualNearestScope wmode;
            if (!wmode.established()) return PHX_MC_INTERNAL_ERROR;
            IntervalEvaluationWorkspace w_iv;
            bind_interval_workspace(w_iv, ctx.coeff_lo, ctx.coeff_hi, ctx.coeff_count);
            for (std::size_t idx = begin; idx < end; ++idx) {
              if (is_ssi_box_covered_or_empty(ctx, st.traced_branches, st.kept_sings, chart_idx,
                                              all_sing_boxes[active_sing_indices[idx]], w_iv)) {
                sing_screened_ok[idx] = 1u;
              }
            }
            return PHX_MC_OK;
          });
      if (pst != PHX_MC_OK) return pst;
    }
  }

  auto try_seed_regular_from_box = [&](const SsiBoxPair& box) -> void {
    double q_mid[4];
    for (int k = 0; k < 4; ++k)
      q_mid[k] = interval_midpoint({box.lo[k], box.hi[k]});
    for (int32_t ax = 0; ax < 4; ++ax) {
      double qt[4] = {q_mid[0], q_mid[1], q_mid[2], q_mid[3]};
      if (!newton_polish_ssi_slice(ctx.geom, ctx.s1, ctx.s2, ax, qt[ax], qt, st.pt_ws)) continue;
      if (!inside_box4(qt, ctx.orig_blo, ctx.orig_bhi, 1e-9)) continue;
      for (int k = 0; k < 4; ++k)
        qt[k] = std::clamp(qt[k], ctx.orig_blo[k], ctx.orig_bhi[k]);
      double p_t0[3], t3_t0[3], dq_t0[4];
      const bool have_dq0 =
          compute_ssi_tangent(ctx.geom, ctx.s1, ctx.s2, qt, +1, st.pt_ws, p_t0, t3_t0, dq_t0);
      int32_t snap_k = -1;
      double snap_bound = 0.0;
      double best_dq = -1.0;
      for (int32_t k = 0; k < 4; ++k) {
        if (is_full_period_axis(ctx.orig_blo[k], ctx.orig_bhi[k], ctx.per[k])) continue;
        double bound = 0.0;
        bool near_face = false;
        if (qt[k] - ctx.orig_blo[k] <= 1e-9) {
          bound = ctx.orig_blo[k];
          near_face = true;
        } else if (ctx.orig_bhi[k] - qt[k] <= 1e-9) {
          bound = ctx.orig_bhi[k];
          near_face = true;
        }
        if (near_face) {
          const double weight = have_dq0 ? std::fabs(dq_t0[k]) : 1.0;
          if (weight > best_dq) {
            best_dq = weight;
            snap_k = k;
            snap_bound = bound;
          }
        }
      }
      if (snap_k >= 0) {
        double qb[4] = {qt[0], qt[1], qt[2], qt[3]};
        qb[snap_k] = snap_bound;
        if (newton_polish_ssi_slice(ctx.geom, ctx.s1, ctx.s2, snap_k, snap_bound, qb, st.pt_ws) &&
            inside_box4(qb, ctx.orig_blo, ctx.orig_bhi, 1e-9)) {
          for (int j = 0; j < 4; ++j)
            qt[j] = std::clamp(qb[j], ctx.orig_blo[j], ctx.orig_bhi[j]);
        }
      }
      double p1_pt[3], p2_pt[3];
      if (!ctx.geom.jets(ctx.s1, qt, 0, p1_pt, st.pt_ws) ||
          !ctx.geom.jets(ctx.s2, qt + 2, 0, p2_pt, st.pt_ws)) {
        continue;
      }
      const double sc = std::max({1.0, norm3(p1_pt), norm3(p2_pt)});
      if (dist3(p1_pt, p2_pt) > 1e-10 * sc) continue;
      if (chart_idx.is_point_covered(st.traced_branches, qt) ||
          is_at_certified_ssi_singularity(ctx, st, qt)) {
        continue;
      }
      double p_t[3], t3_t[3], dq_t[4];
      if (!compute_ssi_tangent(ctx.geom, ctx.s1, ctx.s2, qt, +1, st.pt_ws, p_t, t3_t, dq_t)) {
        continue;
      }
      if (trace_ssi_from_interior_seed(ctx, st, qt, false, +1, /*is_boundary_seed=*/true,
                                       &chart_idx)) {
        return;
      }
    }
  };

  // Deterministic serial refinement only for boxes not cleared by the parallel coverage screen.
  bool added_branches_in_stage7 = false;
  for (std::size_t idx = 0; idx < active_sing_indices.size(); ++idx) {
    if (sing_screened_ok[idx] != 0) continue;
    const SsiBoxPair& bp = all_sing_boxes[active_sing_indices[idx]];
    if (added_branches_in_stage7 &&
        is_ssi_box_covered_or_empty(ctx, st.traced_branches, st.kept_sings, chart_idx, bp,
                                    st.iv_ws)) {
      continue;
    }

    SubdivideOptions loc_opts;
    loc_opts.max_depth = 12;
    loc_opts.max_boxes = 1024;
    loc_opts.min_width = 1e-11;
    loc_opts.parallelism = 1;
    std::vector<SsiBoxPair> loc_cands, loc_lf;
    if (subdivide_ssi_boxes(ctx.geom, ctx.s1, bp.lo, bp.hi, ctx.s2, bp.lo + 2, bp.hi + 2,
                            ctx.coeff_lo, ctx.coeff_hi, ctx.coeff_count, loc_opts, loc_cands,
                            &loc_lf) == PHX_MC_OK) {
      bool all_loc_cands_covered = true;
      for (const SsiBoxPair& lc : loc_cands) {
        if (!is_ssi_box_covered_or_empty(ctx, st.traced_branches, st.kept_sings, chart_idx, lc,
                                         st.iv_ws)) {
          all_loc_cands_covered = false;
          break;
        }
      }
      if (all_loc_cands_covered) {
        SsiOptions loc_ssi_opts = ctx.opts;
        loc_ssi_opts.max_depth = 10;
        loc_ssi_opts.max_boxes = 512;
        loc_ssi_opts.parallelism = 1;
        const double zero_p[2] = {0.0, 0.0};
        std::vector<BoundarySeed> loc_bseeds;
        std::vector<SsiBoxPair> loc_bsing;
        seed_boundary_intersections(ctx.geom, ctx.s1, bp.lo, bp.hi, zero_p, ctx.s2, bp.lo + 2,
                                    bp.hi + 2, zero_p, ctx.coeff_lo, ctx.coeff_hi, ctx.coeff_count,
                                    loc_ssi_opts, loc_bseeds, loc_bsing,
                                    /*pad_fixed_axis=*/false);
        const std::size_t prev_branches = st.traced_branches.size();
        bool all_bdry_resolved = true;
        for (const BoundarySeed& lbs : loc_bseeds) {
          if (chart_idx.is_point_covered(st.traced_branches, lbs.q) ||
              is_at_certified_ssi_singularity(ctx, st, lbs.q)) {
            continue;
          }
          if (!trace_ssi_from_interior_seed(ctx, st, lbs.q, false, +1, false, &chart_idx) ||
              !chart_idx.is_point_covered(st.traced_branches, lbs.q)) {
            all_bdry_resolved = false;
          }
        }
        if (all_bdry_resolved) {
          for (const SsiBoxPair& ub : loc_bsing) {
            if (!is_ssi_box_covered_or_empty(ctx, st.traced_branches, st.kept_sings, chart_idx, ub,
                                             st.iv_ws)) {
              try_seed_regular_from_box(ub);
            }
            if (!is_ssi_box_covered_or_empty(ctx, st.traced_branches, st.kept_sings, chart_idx, ub,
                                             st.iv_ws)) {
              all_bdry_resolved = false;
              break;
            }
          }
        }
        if (st.traced_branches.size() != prev_branches) added_branches_in_stage7 = true;
        if (all_bdry_resolved) continue;
      }
    }
    unresolved_out.push_back(bp);
  }

  // Screen unresolved critical-point subboxes in parallel against the final chart index.
  if (!crit_unresolved.empty()) {
    const std::size_t nc = crit_unresolved.size();
    std::vector<uint8_t> crit_ok(nc, 0);
    if (nc < 8 || ctx.workers <= 1u) {
      for (std::size_t i = 0; i < nc; ++i) {
        if (is_ssi_box_covered_or_empty(ctx, st.traced_branches, st.kept_sings, chart_idx,
                                        crit_unresolved[i], st.iv_ws)) {
          crit_ok[i] = 1u;
        }
      }
    } else {
      const std::size_t chunk_sz = std::max<std::size_t>(1, nc / (ctx.workers * 4u + 1u));
      const int32_t pst =
          parallel_for(nc, ParallelRequest{chunk_sz, ctx.workers},
                       [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
                         const GradualNearestScope wmode;
                         if (!wmode.established()) return PHX_MC_INTERNAL_ERROR;
                         IntervalEvaluationWorkspace w_iv;
                         bind_interval_workspace(w_iv, ctx.coeff_lo, ctx.coeff_hi, ctx.coeff_count);
                         for (std::size_t i = begin; i < end; ++i) {
                           if (is_ssi_box_covered_or_empty(ctx, st.traced_branches, st.kept_sings,
                                                           chart_idx, crit_unresolved[i], w_iv)) {
                             crit_ok[i] = 1u;
                           }
                         }
                         return PHX_MC_OK;
                       });
      if (pst != PHX_MC_OK) return pst;
    }
    for (std::size_t i = 0; i < nc; ++i) {
      if (crit_ok[i] == 0) unresolved_out.push_back(crit_unresolved[i]);
    }
  }

  // Emit any failed regular/parabolic/hyperbolic march seeds not covered by a complete branch.
  for (const SsiBoxPair& fb : st.failed_seed_boxes) {
    double mid[4];
    for (int k = 0; k < 4; ++k)
      mid[k] = interval_midpoint({fb.lo[k], fb.hi[k]});
    if (chart_idx.is_point_covered(st.traced_branches, mid)) continue;
    bool is_certified_elliptic = false;
    for (const SsiSingularity& s : st.kept_sings) {
      if (s.certified && s.kind == SingularityKind::kElliptic) {
        bool near = true;
        for (int k = 0; k < 4; ++k) {
          const double sw = wrap_near(s.q[k], mid[k], ctx.per[k]);
          if (sw < fb.lo[k] - 1e-4 || sw > fb.hi[k] + 1e-4) near = false;
        }
        if (near) {
          is_certified_elliptic = true;
          break;
        }
      }
    }
    if (!is_certified_elliptic) unresolved_out.push_back(fb);
  }
  return PHX_MC_OK;
}

// Stages 8 & 9: Canonical ordering, index remapping, optional parallel spline fitting, and status.
int32_t finalize_ssi_results(const SsiWorkingContext& ctx, SsiWorkingState& st, SsiResult& out) {
  std::vector<std::size_t> sing_order(st.kept_sings.size());
  std::iota(sing_order.begin(), sing_order.end(), 0);
  std::sort(sing_order.begin(), sing_order.end(), [&](std::size_t ia, std::size_t ib) {
    const SsiSingularity& a = st.kept_sings[ia];
    const SsiSingularity& b = st.kept_sings[ib];
    for (int c = 0; c < 3; ++c) {
      if (a.point[c] != b.point[c]) return a.point[c] < b.point[c];
    }
    for (int k = 0; k < 4; ++k) {
      if (a.q[k] != b.q[k]) return a.q[k] < b.q[k];
    }
    return static_cast<int32_t>(a.kind) < static_cast<int32_t>(b.kind);
  });
  std::vector<int32_t> old_to_new(st.kept_sings.size(), -1);
  out.singularities.reserve(st.kept_sings.size());
  for (std::size_t new_i = 0; new_i < sing_order.size(); ++new_i) {
    old_to_new[sing_order[new_i]] = static_cast<int32_t>(new_i);
    SsiSingularity s = st.kept_sings[sing_order[new_i]];
    for (int k = 0; k < 4; ++k)
      s.q[k] = clean_zero(s.q[k]);
    for (int c = 0; c < 3; ++c) {
      s.point[c] = clean_zero(s.point[c]);
      s.normal[c] = clean_zero(s.normal[c]);
    }
    out.singularities.push_back(s);
  }

  struct IndexedBranch {
    SsiBranchResult br;
    bool is_parabolic = false;
    std::array<double, 3> p_start{};
    std::array<double, 3> p_end{};
  };
  std::vector<IndexedBranch> sortable;
  sortable.reserve(st.traced_branches.size());
  for (std::size_t i = 0; i < st.traced_branches.size(); ++i) {
    if (st.traced_branches[i].branch.charts.empty()) continue;
    IndexedBranch ib;
    ib.br = std::move(st.traced_branches[i]);
    ib.is_parabolic = (st.branch_is_parabolic[i] != 0);
    if (ib.br.start_singularity >= 0) {
      ib.br.start_singularity = old_to_new[static_cast<std::size_t>(ib.br.start_singularity)];
    }
    if (ib.br.end_singularity >= 0) {
      ib.br.end_singularity = old_to_new[static_cast<std::size_t>(ib.br.end_singularity)];
    }
    canonicalize_branch_orientation(ctx.geom, ctx.s1, ctx.per, ib.br, st.pt_ws);
    double ps[3]{}, pe[3]{};
    ctx.geom.jets(ctx.s1, ib.br.branch.charts.front().start, 0, ps, st.pt_ws);
    ctx.geom.jets(ctx.s1, ib.br.branch.charts.back().end, 0, pe, st.pt_ws);
    ib.p_start = {clean_zero(ps[0]), clean_zero(ps[1]), clean_zero(ps[2])};
    ib.p_end = {clean_zero(pe[0]), clean_zero(pe[1]), clean_zero(pe[2])};
    sortable.push_back(std::move(ib));
  }

  std::sort(sortable.begin(), sortable.end(), [](const IndexedBranch& a, const IndexedBranch& b) {
    if (a.br.branch.closed != b.br.branch.closed) return a.br.branch.closed < b.br.branch.closed;
    if (a.p_start != b.p_start) return a.p_start < b.p_start;
    if (a.p_end != b.p_end) return a.p_end < b.p_end;
    for (int k = 0; k < 4; ++k) {
      if (a.br.branch.charts.front().start[k] != b.br.branch.charts.front().start[k]) {
        return a.br.branch.charts.front().start[k] < b.br.branch.charts.front().start[k];
      }
    }
    return a.br.branch.charts.size() < b.br.branch.charts.size();
  });

  out.branches.reserve(sortable.size());
  std::vector<uint8_t> final_parabolic;
  final_parabolic.reserve(sortable.size());
  for (auto& ib : sortable) {
    out.branches.push_back(std::move(ib.br));
    final_parabolic.push_back(ib.is_parabolic ? 1u : 0u);
  }

  std::sort(
      out.unresolved.begin(), out.unresolved.end(),
      [](const SsiBoxPair& a, const SsiBoxPair& b) { return box_less4(a.lo, a.hi, b.lo, b.hi); });

  if (ctx.opts.fit_splines && !out.branches.empty()) {
    const std::size_t nb = out.branches.size();
    const int32_t pst = parallel_for(
        nb, ParallelRequest{1, ctx.workers},
        [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
          const GradualNearestScope wmode;
          if (!wmode.established()) return PHX_MC_INTERNAL_ERROR;
          for (std::size_t idx = begin; idx < end; ++idx) {
            SsiBranchResult& br = out.branches[idx];
            const SsiSingularity* s_start =
                (br.start_singularity >= 0 && !final_parabolic[idx])
                    ? &out.singularities[static_cast<std::size_t>(br.start_singularity)]
                    : nullptr;
            const SsiSingularity* s_end =
                (br.end_singularity >= 0 && !final_parabolic[idx])
                    ? &out.singularities[static_cast<std::size_t>(br.end_singularity)]
                    : nullptr;
            fit_ssi_branch_spline(ctx.geom, ctx.s1, ctx.s2, ctx.coeff_lo, ctx.coeff_hi,
                                  ctx.coeff_count, br.branch, final_parabolic[idx] != 0, s_start,
                                  s_end, ctx.per1, ctx.per2, ctx.opts.fit_position_tolerance,
                                  ctx.opts.fit_angular_tolerance, br.fitted);
            br.has_fitted = !br.fitted.knots.empty();
          }
          return PHX_MC_OK;
        });
    if (pst != PHX_MC_OK) return pst;
  }

  bool any_uncertified_sing = false;
  for (const SsiSingularity& s : out.singularities) {
    if (!s.certified) {
      any_uncertified_sing = true;
      break;
    }
  }
  if (!out.unresolved.empty() || any_uncertified_sing) {
    out.status = SsiStatus::kUnresolved;
    return PHX_MC_UNRESOLVED;
  }
  out.status = (out.branches.empty() && out.singularities.empty()) ? SsiStatus::kEmpty
                                                                   : SsiStatus::kComplete;
  return PHX_MC_OK;
}

}  // namespace

int32_t intersect_surfaces(const CadGeometry& geom, int32_t s1, const double b1_lo[2],
                           const double b1_hi[2], const double p1[2], int32_t s2,
                           const double b2_lo[2], const double b2_hi[2], const double p2[2],
                           const double* coeff_lo, const double* coeff_hi, int64_t coeff_count,
                           const SsiOptions& opts, SsiResult& out) {
  out = SsiResult{};
  const GradualNearestScope mode;
  if (!mode.established()) return PHX_MC_INTERNAL_ERROR;

  if (s1 < 0 || s1 >= geom.model().node_count || s2 < 0 || s2 >= geom.model().node_count ||
      geom.node(s1).inputs != 2 || geom.node(s1).outputs != 3 || geom.node(s2).inputs != 2 ||
      geom.node(s2).outputs != 3 || b1_lo == nullptr || b1_hi == nullptr || b2_lo == nullptr ||
      b2_hi == nullptr || coeff_count < 0 ||
      (coeff_count > 0 && (coeff_lo == nullptr || coeff_hi == nullptr)) ||
      !(opts.step_size > 0.0) || !std::isfinite(opts.step_size) || opts.max_steps <= 0 ||
      opts.max_depth < 0 || opts.max_boxes <= 0) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  const double per1[2] = {p1 != nullptr ? p1[0] : 0.0, p1 != nullptr ? p1[1] : 0.0};
  const double per2[2] = {p2 != nullptr ? p2[0] : 0.0, p2 != nullptr ? p2[1] : 0.0};
  const double orig_blo[4] = {b1_lo[0], b1_lo[1], b2_lo[0], b2_lo[1]};
  const double orig_bhi[4] = {b1_hi[0], b1_hi[1], b2_hi[0], b2_hi[1]};
  const double per[4] = {per1[0], per1[1], per2[0], per2[1]};
  for (int k = 0; k < 4; ++k) {
    if (!std::isfinite(orig_blo[k]) || !std::isfinite(orig_bhi[k]) ||
        !(orig_blo[k] <= orig_bhi[k]) || !std::isfinite(per[k]) || per[k] < 0.0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
  }
  const uint32_t workers = std::max<uint32_t>(1u, opts.parallelism);

  // Stage 1: Coincident / overlapping curved surface certification.
  if (certify_coincident_surfaces(geom, s1, b1_lo, b1_hi, per1, s2, b2_lo, b2_hi, per2, coeff_lo,
                                  coeff_hi, coeff_count, out.overlap)) {
    out.status = SsiStatus::kCoincident;
    return PHX_MC_OK;
  }

  // Stage 2: 4D AABB and Gauss-map normal-cone subdivision.
  SubdivideOptions sub_opts;
  sub_opts.max_depth = opts.max_depth;
  sub_opts.max_boxes = opts.max_boxes;
  sub_opts.min_width = 1e-8;
  sub_opts.parallelism = workers;

  std::vector<SsiBoxPair> candidate_boxes, loop_free_boxes;
  const int32_t sub_st =
      subdivide_ssi_boxes(geom, s1, b1_lo, b1_hi, s2, b2_lo, b2_hi, coeff_lo, coeff_hi, coeff_count,
                          sub_opts, candidate_boxes, &loop_free_boxes);
  if (sub_st != PHX_MC_OK) return sub_st;
  if (candidate_boxes.empty() && loop_free_boxes.empty()) {
    out.status = SsiStatus::kEmpty;
    return PHX_MC_OK;
  }

  // Build immutable working context with expanded marching bounds for full-period axes.
  SsiWorkingContext ctx{
      geom,
      s1,
      s2,
      {orig_blo[0], orig_blo[1], orig_blo[2], orig_blo[3]},
      {orig_bhi[0], orig_bhi[1], orig_bhi[2], orig_bhi[3]},
      {b1_lo[0], b1_lo[1]},
      {b1_hi[0], b1_hi[1]},
      {b2_lo[0], b2_lo[1]},
      {b2_hi[0], b2_hi[1]},
      {b1_lo[0], b1_lo[1], b2_lo[0], b2_lo[1]},
      {b1_hi[0], b1_hi[1], b2_hi[0], b2_hi[1]},
      {per1[0], per1[1]},
      {per2[0], per2[1]},
      {per[0], per[1], per[2], per[3]},
      coeff_lo,
      coeff_hi,
      coeff_count,
      opts,
      workers,
  };
  for (int k = 0; k < 2; ++k) {
    if (is_full_period_axis(b1_lo[k], b1_hi[k], per1[k])) {
      ctx.march_b1_lo[k] -= 4.0 * per1[k];
      ctx.march_b1_hi[k] += 4.0 * per1[k];
    }
    if (is_full_period_axis(b2_lo[k], b2_hi[k], per2[k])) {
      ctx.march_b2_lo[k] -= 4.0 * per2[k];
      ctx.march_b2_hi[k] += 4.0 * per2[k];
    }
  }
  ctx.march_blo[0] = ctx.march_b1_lo[0];
  ctx.march_blo[1] = ctx.march_b1_lo[1];
  ctx.march_blo[2] = ctx.march_b2_lo[0];
  ctx.march_blo[3] = ctx.march_b2_lo[1];
  ctx.march_bhi[0] = ctx.march_b1_hi[0];
  ctx.march_bhi[1] = ctx.march_b1_hi[1];
  ctx.march_bhi[2] = ctx.march_b2_hi[0];
  ctx.march_bhi[3] = ctx.march_b2_hi[1];

  // Stage 3: Algebraic seeding (torus and quadric Sturm) plus boundary seeding.
  std::vector<SsiSeed> algebraic_seeds;
  torus_algebraic_seeds(geom, s1, b1_lo, b1_hi, per1, s2, b2_lo, b2_hi, per2, coeff_lo, coeff_hi,
                        coeff_count, algebraic_seeds);
  quadric_algebraic_seeds(geom, s1, b1_lo, b1_hi, per1, s2, b2_lo, b2_hi, per2, coeff_lo, coeff_hi,
                          coeff_count, algebraic_seeds);

  std::vector<BoundarySeed> boundary_seeds;
  std::vector<SsiBoxPair> boundary_sing_boxes;
  seed_boundary_intersections(geom, s1, b1_lo, b1_hi, per1, s2, b2_lo, b2_hi, per2, coeff_lo,
                              coeff_hi, coeff_count, opts, boundary_seeds, boundary_sing_boxes);

  std::vector<SsiBoxPair> all_sing_boxes = candidate_boxes;
  all_sing_boxes.insert(all_sing_boxes.end(), boundary_sing_boxes.begin(),
                        boundary_sing_boxes.end());
  std::sort(
      all_sing_boxes.begin(), all_sing_boxes.end(),
      [](const SsiBoxPair& a, const SsiBoxPair& b) { return box_less4(a.lo, a.hi, b.lo, b.hi); });

  // Stage 4: Parallel certified singularity deflation.
  std::vector<SsiSingularity> raw_sings;
  std::vector<uint8_t> cand_resolved;
  int32_t st_code =
      run_ssi_singularity_deflation(ctx, all_sing_boxes, algebraic_seeds, raw_sings, cand_resolved);
  if (st_code != PHX_MC_OK) return st_code;

  // Stage 5: Branch tracing from singularities, boundaries, and algebraic seeds.
  SsiWorkingState state;
  bind_interval_workspace(state.iv_ws, coeff_lo, coeff_hi, coeff_count);
  run_ssi_branch_tracing(ctx, raw_sings, boundary_seeds, algebraic_seeds, state);

  // Stage 6: Certified 4x4 critical-point Krawczyk interior loop detection.
  std::vector<SsiBoxPair> crit_unresolved;
  st_code = run_ssi_critical_point_detection(ctx, loop_free_boxes, all_sing_boxes, cand_resolved,
                                             state, crit_unresolved);
  if (st_code != PHX_MC_OK) return st_code;

  // Stage 7: Verify remaining candidate boxes against certified charts and singularities.
  st_code = run_ssi_coverage_verification(ctx, all_sing_boxes, cand_resolved, crit_unresolved,
                                          state, out.unresolved);
  if (st_code != PHX_MC_OK) return st_code;

  // Stages 8 & 9: Canonical ordering, index remapping, optional spline fitting, and status.
  return finalize_ssi_results(ctx, state, out);
}

phx::mc::brep::CurvedSsiCallback make_cad_ssi_callback(const CadGeometry& geom_a,
                                                       const CadGeometry& geom_b,
                                                       const SsiOptions& opts) {
  const bool same_graph = (&geom_a == &geom_b);
  std::shared_ptr<MergedCadGraph> merged;
  if (!same_graph) {
    merged = std::make_shared<MergedCadGraph>();
    merged->build(geom_a, geom_b);
  }
  SsiOptions call_opts = opts;
  call_opts.parallelism = 1u;  // Thread-safe under outer brep_boolean parallel_for.

  return [same_graph, &geom_a, merged, call_opts](
             const brep::BrepSession& session_a, int32_t face_a, const brep::BrepSession& session_b,
             int32_t face_b, brep::FacePairSsiResult& out) -> bool {
    out = brep::FacePairSsiResult{};
    if (face_a < 0 || face_a >= session_a.face_count() || face_b < 0 ||
        face_b >= session_b.face_count()) {
      return false;
    }
    const std::size_t fa = static_cast<std::size_t>(face_a);
    const std::size_t fb = static_cast<std::size_t>(face_b);
    const int32_t raw_s1 = session_a.face_surface_node()[fa];
    const int32_t raw_s2 = session_b.face_surface_node()[fb];
    if (raw_s1 < 0 || raw_s2 < 0) return false;

    const CadGeometry* g_ptr = nullptr;
    const double* coeff_ptr = nullptr;
    int64_t coeff_cnt = 0;
    int32_t s1 = raw_s1;
    int32_t s2 = raw_s2;
    if (same_graph) {
      g_ptr = &geom_a;
      const phx_mc_cad_model& m = geom_a.model();
      coeff_ptr = m.node_reals;
      coeff_cnt = m.node_real_offsets[m.node_count];
    } else {
      if (!merged || !merged->valid) return false;
      g_ptr = &merged->geom;
      coeff_ptr = merged->reals.data();
      coeff_cnt = static_cast<int64_t>(merged->reals.size());
      s2 = raw_s2 + merged->offset_b;
    }

    auto extract_uv_bounds = [](const brep::BrepSession& sess, std::size_t fi, double lo[2],
                                double hi[2]) -> bool {
      lo[0] = sess.face_uv_domain()[4 * fi + 0];
      hi[0] = sess.face_uv_domain()[4 * fi + 1];
      lo[1] = sess.face_uv_domain()[4 * fi + 2];
      hi[1] = sess.face_uv_domain()[4 * fi + 3];
      if (std::isfinite(lo[0]) && std::isfinite(hi[0]) && std::isfinite(lo[1]) &&
          std::isfinite(hi[1]) && lo[0] <= hi[0] && lo[1] <= hi[1]) {
        return true;
      }
      // Fallback: derive finite UV domain from face coedge UV polylines.
      lo[0] = lo[1] = std::numeric_limits<double>::infinity();
      hi[0] = hi[1] = -std::numeric_limits<double>::infinity();
      const int64_t lb = sess.face_loop_offset()[fi];
      const int32_t lc = sess.face_loop_count()[fi];
      for (int32_t li = 0; li < lc; ++li) {
        const auto lu = static_cast<std::size_t>(lb + li);
        const int64_t cb = sess.loop_coedge_offset()[lu];
        const int32_t cc = sess.loop_coedge_count()[lu];
        for (int32_t ci = 0; ci < cc; ++ci) {
          const auto cu = static_cast<std::size_t>(cb + ci);
          const int64_t uvb = sess.coedge_uv_offset()[cu];
          const int32_t uvc = sess.coedge_uv_count()[cu];
          for (int32_t k = 0; k < uvc; ++k) {
            const double u = sess.coedge_uv_points()[static_cast<std::size_t>((uvb + k) * 2 + 0)];
            const double v = sess.coedge_uv_points()[static_cast<std::size_t>((uvb + k) * 2 + 1)];
            lo[0] = std::min(lo[0], u);
            hi[0] = std::max(hi[0], u);
            lo[1] = std::min(lo[1], v);
            hi[1] = std::max(hi[1], v);
          }
        }
      }
      return std::isfinite(lo[0]) && std::isfinite(hi[0]) && std::isfinite(lo[1]) &&
             std::isfinite(hi[1]) && lo[0] <= hi[0] && lo[1] <= hi[1];
    };

    double b1_lo[2], b1_hi[2], b2_lo[2], b2_hi[2];
    if (!extract_uv_bounds(session_a, fa, b1_lo, b1_hi) ||
        !extract_uv_bounds(session_b, fb, b2_lo, b2_hi)) {
      return false;
    }
    const double p1[2] = {session_a.face_periods()[2 * fa + 0],
                          session_a.face_periods()[2 * fa + 1]};
    const double p2[2] = {session_b.face_periods()[2 * fb + 0],
                          session_b.face_periods()[2 * fb + 1]};

    SsiResult res;
    const int32_t st = intersect_surfaces(*g_ptr, s1, b1_lo, b1_hi, p1, s2, b2_lo, b2_hi, p2,
                                          coeff_ptr, coeff_ptr, coeff_cnt, call_opts, res);
    if (st != PHX_MC_OK || res.status == SsiStatus::kUnresolved) return false;
    if (res.status == SsiStatus::kEmpty) return true;
    if (res.status == SsiStatus::kCoincident) {
      out.coincident = true;
      const int8_t oa = session_a.face_orientation()[fa];
      const int8_t ob = session_b.face_orientation()[fb];
      out.coincident_normal_sign = static_cast<int8_t>(res.overlap.normal_sign * oa * ob);
      return true;
    }

    EvaluationWorkspace pt_ws;
    for (const SsiBranchResult& br : res.branches) {
      if (br.branch.charts.empty()) continue;
      brep::SsiSegment seg;
      double p0[3]{}, p1_pt[3]{};
      if (!g_ptr->jets(s1, br.branch.charts.front().start, 0, p0, pt_ws) ||
          !g_ptr->jets(s1, br.branch.charts.back().end, 0, p1_pt, pt_ws)) {
        return false;
      }
      seg.p0 = {clean_zero(p0[0]), clean_zero(p0[1]), clean_zero(p0[2])};
      seg.p1 = {clean_zero(p1_pt[0]), clean_zero(p1_pt[1]), clean_zero(p1_pt[2])};
      seg.uv_a.reserve(br.branch.charts.size() + 1);
      seg.uv_b.reserve(br.branch.charts.size() + 1);
      seg.uv_a.push_back({br.branch.charts.front().start[0], br.branch.charts.front().start[1]});
      seg.uv_b.push_back({br.branch.charts.front().start[2], br.branch.charts.front().start[3]});
      for (const SsiChart& ch : br.branch.charts) {
        seg.uv_a.push_back({ch.end[0], ch.end[1]});
        seg.uv_b.push_back({ch.end[2], ch.end[3]});
      }
      seg.curve_node = -1;
      seg.t0 = 0.0;
      seg.t1 = 1.0;
      out.segments.push_back(std::move(seg));
    }
    return true;
  };
}

}  // namespace phx::mc::cad
