// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Unified B-spline knot-span search, basis/derivative evaluation, surface
// smoothness order analysis, periodic surface jet evaluation, and zero-copy
// CadGeometry binding helpers.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "cad_geometry.hpp"
#include "rounding.hpp"

namespace phx::mc::cad {

inline constexpr int kMaxSplineDegree = 31;

inline int find_knot_span(const double* knots, int degree, int count, double u) noexcept {
  if (u >= knots[count]) return count - 1;
  if (u <= knots[degree]) return degree;
  const double* it = std::upper_bound(knots + degree, knots + count + 1, u);
  const int span = static_cast<int>(it - knots) - 1;
  return std::clamp(span, degree, count - 1);
}

// Order-0 B-spline basis values N_{span-degree+j, degree}(u) for j = 0..degree.
inline void bspline_basis(const double* knots, int span, int degree, double u,
                          double* basis) noexcept {
  double left[kMaxSplineDegree + 1]{};
  double right[kMaxSplineDegree + 1]{};
  basis[0] = 1.0;
  for (int j = 1; j <= degree; ++j) {
    left[j] = u - knots[span + 1 - j];
    right[j] = knots[span + j] - u;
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

// The NURBS Book, Algorithm A2.3: basis derivatives through order (0..2).
inline void bspline_basis_ders(const double* knots, int span, int degree, double u, int order,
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
  for (int j = 0; j <= degree; ++j)
    ders[0][j] = ndu[j][degree];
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
    for (int j = 0; j <= degree; ++j)
      ders[k][j] *= factor;
    factor *= static_cast<double>(degree - k);
  }
  for (int k = top + 1; k <= order; ++k) {
    for (int j = 0; j <= degree; ++j)
      ders[k][j] = 0.0;
  }
}

// Guaranteed C^k smoothness order (0, 1, or 2) along a single B-spline axis over [lo, hi].
inline int bspline_axis_smoothness_over_interval(const double* knots, int64_t deg, int64_t nctrl,
                                                 double lo, double hi) noexcept {
  int order = 2;
  if (lo < knots[deg] || hi > knots[nctrl]) order = std::min(order, 1);
  const double strict_lo = geometry::next_down(lo);
  const double strict_hi = geometry::next_up(hi);
  int64_t i = deg + 1;
  while (i < nctrl) {
    const double kv = knots[i];
    int64_t mult = 1;
    while (i + mult < nctrl && knots[i + mult] == kv)
      ++mult;
    if (kv > strict_lo && kv < strict_hi) {
      const int cont = static_cast<int>(std::max<int64_t>(0, deg - mult));
      order = std::min(order, cont);
    }
    i += mult;
  }
  return order;
}

// Guaranteed C^k smoothness order (0, 1, or 2) of a CAD surface node over [uv_lo, uv_hi].
inline int surface_smoothness_order(const CadGeometry& geom, int32_t surf_node,
                                    const double uv_lo[2], const double uv_hi[2],
                                    bool allow_swept_c1 = false, int depth = 0) noexcept {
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
                                                uv_hi, allow_swept_c1, depth + 1);
      return std::max(0, base - 1);
    }
    case PHX_MC_CAD_NODE_AFFINE: {
      if (nd.integer_count < 1) return 0;
      return surface_smoothness_order(geom, static_cast<int32_t>(nd.integers[0]), uv_lo, uv_hi,
                                      allow_swept_c1, depth + 1);
    }
    case PHX_MC_CAD_NODE_EXTRUSION:
    case PHX_MC_CAD_NODE_RULED:
    case PHX_MC_CAD_NODE_REVOLUTION:
      return allow_swept_c1 ? 1 : 0;
    default:
      return 0;
  }
}

// Evaluates a surface jet at uv_in, folding periodic axes back into uv_domain if direct
// evaluation falls outside the underlying node's intrinsic domain.
inline bool eval_surface_jet_periodic(const CadGeometry& geom, int32_t surface_node,
                                      const double periods[2], const double uv_domain[4],
                                      const double uv_in[2], int order, double* jet,
                                      EvaluationWorkspace& ws) {
  if (geom.jets(surface_node, uv_in, order, jet, ws)) return true;
  double folded[2] = {uv_in[0], uv_in[1]};
  bool changed = false;
  for (int a = 0; a < 2; ++a) {
    if (periods[a] > 0.0) {
      const double lo = uv_domain[a * 2];
      const double hi = uv_domain[a * 2 + 1];
      if (std::isfinite(lo) && std::isfinite(hi) && hi > lo) {
        double v = folded[a];
        while (v < lo)
          v += periods[a];
        while (v > hi)
          v -= periods[a];
        if (v != folded[a]) {
          folded[a] = v;
          changed = true;
        }
      }
    }
  }
  if (!changed) return false;
  return geom.jets(surface_node, folded, order, jet, ws);
}

// Zero-copy bind of an OwnedCadNodes-compatible node bank into CadGeometry.
// Caller must keep `bank` alive for the lifetime of `out_geom`.
template <class CadNodeBank>
inline bool bind_cad_geometry(const CadNodeBank& bank, CadGeometry& out_geom) {
  static constexpr int64_t kZeroOffset = 0;
  if (bank.node_count() <= 0) return false;
  phx_mc_cad_model view{};
  view.node_count = bank.node_count();
  view.node_kinds = bank.node_kinds.data();
  view.node_integer_offsets = bank.node_integer_offsets.data();
  view.node_integers = bank.node_integers.empty() ? nullptr : bank.node_integers.data();
  view.node_real_offsets = bank.node_real_offsets.data();
  view.node_reals = bank.node_reals.empty() ? nullptr : bank.node_reals.data();
  view.loop_use_offsets = &kZeroOffset;
  view.region_surface_offsets = &kZeroOffset;
  return out_geom.bind(view) == PHX_MC_OK;
}

}  // namespace phx::mc::cad
