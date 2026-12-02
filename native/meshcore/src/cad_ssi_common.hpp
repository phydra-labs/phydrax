// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Shared point-level SSI Newton polish, tangent projection, and surface UV
// inversion helpers used by cad_ssi.cpp and cad_subdivide.cpp.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "cad_geometry.hpp"
#include "cad_krawczyk.hpp"
#include "cad_math.hpp"

namespace phx::mc::cad {

inline bool solve_surface_point_uv(const CadGeometry& geom, int32_t surf, const double target[3],
                                   const double uv_init[2], double uv_out[2],
                                   EvaluationWorkspace& ws, double tol = 1e-10) {
  uv_out[0] = uv_init[0];
  uv_out[1] = uv_init[1];
  for (int iter = 0; iter < 16; ++iter) {
    double jet[9];
    if (!geom.jets(surf, uv_out, 1, jet, ws)) return false;
    const double diff[3] = {target[0] - jet[0], target[1] - jet[1], target[2] - jet[2]};
    const double *su = jet + 3, *sv = jet + 6;
    const double a[4] = {dot3(su, su), dot3(su, sv), dot3(su, sv), dot3(sv, sv)};
    const double b[2] = {dot3(diff, su), dot3(diff, sv)};
    double duv[2];
    if (!solve_dense_linear(2, a, b, duv)) return false;
    uv_out[0] += duv[0];
    uv_out[1] += duv[1];
    if (!std::isfinite(uv_out[0]) || !std::isfinite(uv_out[1])) return false;
    if (std::fabs(duv[0]) <= 1e-13 * std::max(1.0, std::fabs(uv_out[0])) &&
        std::fabs(duv[1]) <= 1e-13 * std::max(1.0, std::fabs(uv_out[1]))) {
      break;
    }
  }
  double p[3];
  if (!geom.jets(surf, uv_out, 0, p, ws)) return false;
  return dist3(p, target) <= tol * std::max(1.0, norm3(target));
}

inline bool newton_polish_ssi_slice(const CadGeometry& geom, int32_t s1, int32_t s2,
                                    int32_t fixed_axis, double fixed_val, double q[4],
                                    EvaluationWorkspace& ws, int max_iters = 14,
                                    double singular_tol = 1e-10) {
  int32_t free_axes[3];
  for (int32_t k = 0, f = 0; k < 4; ++k) {
    if (k != fixed_axis) free_axes[f++] = k;
  }
  q[fixed_axis] = fixed_val;
  for (int iter = 0; iter < max_iters; ++iter) {
    double j1[9], j2[9];
    if (!geom.jets(s1, q, 1, j1, ws) || !geom.jets(s2, q + 2, 1, j2, ws)) return false;
    double res[3], jac[9], dx[3];
    for (int c = 0; c < 3; ++c) {
      res[c] = j1[c] - j2[c];
      for (int f = 0; f < 3; ++f) {
        const int32_t k = free_axes[f];
        jac[3 * c + f] = (k < 2) ? j1[3 * (1 + k) + c] : -j2[3 * (1 + k - 2) + c];
      }
    }
    const double scale = std::max({1.0, norm3(j1), norm3(j2)});
    const double r_norm = norm3(res);
    if (!solve_dense_linear(3, jac, res, dx)) return r_norm <= singular_tol * scale;
    bool settled = true;
    for (int f = 0; f < 3; ++f) {
      const int32_t k = free_axes[f];
      q[k] -= dx[f];
      if (!std::isfinite(q[k])) return false;
      if (std::fabs(dx[f]) >
          32.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::fabs(q[k]))) {
        settled = false;
      }
    }
    if (settled && r_norm <= 1e-10 * scale) break;
  }
  double p1[3], p2[3];
  if (!geom.jets(s1, q, 0, p1, ws) || !geom.jets(s2, q + 2, 0, p2, ws)) return false;
  return dist3(p1, p2) <= 1e-10 * std::max({1.0, norm3(p1), norm3(p2)});
}

inline bool compute_ssi_tangent(const CadGeometry& geom, int32_t s1, int32_t s2, const double q[4],
                                int32_t tangent_sign, EvaluationWorkspace& ws, double point_out[3],
                                double t3_out[3], double dq_out[4], double tc_eps = 1e-13) {
  double j1[9], j2[9];
  if (!geom.jets(s1, q, 1, j1, ws) || !geom.jets(s2, q + 2, 1, j2, ws)) return false;
  for (int c = 0; c < 3; ++c)
    point_out[c] = 0.5 * (j1[c] + j2[c]);
  double m1[3], m2[3], n1[3], n2[3], tc[3];
  cross3(j1 + 3, j1 + 6, m1);
  cross3(j2 + 3, j2 + 6, m2);
  if (!normalize3(m1, n1) || !normalize3(m2, n2)) return false;
  cross3(n1, n2, tc);
  const double tc_len = norm3(tc);
  if (!(tc_len > tc_eps) || !std::isfinite(tc_len)) return false;
  const double sgn = tangent_sign >= 0 ? 1.0 : -1.0;
  for (int c = 0; c < 3; ++c)
    t3_out[c] = sgn * tc[c] / tc_len;
  const auto project_uv = [&](const double* jet, double uv[2]) -> bool {
    const double *su = jet + 3, *sv = jet + 6;
    const double a[4] = {dot3(su, su), dot3(su, sv), dot3(su, sv), dot3(sv, sv)};
    const double b[2] = {dot3(t3_out, su), dot3(t3_out, sv)};
    return solve_dense_linear(2, a, b, uv);
  };
  double uv1[2], uv2[2];
  if (!project_uv(j1, uv1) || !project_uv(j2, uv2)) return false;
  dq_out[0] = uv1[0];
  dq_out[1] = uv1[1];
  dq_out[2] = uv2[0];
  dq_out[3] = uv2[1];
  return true;
}

}  // namespace phx::mc::cad
