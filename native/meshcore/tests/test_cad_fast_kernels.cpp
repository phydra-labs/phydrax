// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#include "cad_geometry.hpp"
#include "phydrax_meshcore.h"

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
  if (!cond) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    ++g_failures;
  }
}

#define PHX_CHECK(expr) check((expr), #expr, __LINE__)

void test_bspline_eval_curve_and_surface() {
  // Rational quarter-circle NURBS arc: degree 2, 3 control points, weights (1, sqrt(2)/2, 1).
  const double knots[6] = {0.0, 0.0, 0.0, 1.0, 1.0, 1.0};
  const double ctrl[9] = {1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0};
  const double w[3] = {1.0, std::sqrt(0.5), 1.0};
  const double params[5] = {0.0, 0.25, 0.5, 0.75, 1.0};

  phx_mc_cad_bspline_eval_request req{};
  req.parametric_dim = 1;
  req.ambient_dim = 3;
  req.u_degree = 2;
  req.num_u = 3;
  req.u_knots = knots;
  req.control_points = ctrl;
  req.weights = w;
  req.point_count = 5;
  req.params = params;
  req.max_order = 2;
  req.parallelism = 2;

  double pos[15]{}, d1[15]{}, d2[15]{};
  PHX_CHECK(phx_mc_cad_eval_bspline_batch(&req, pos, d1, nullptr, d2, nullptr, nullptr) ==
            PHX_MC_OK);
  for (int i = 0; i < 5; ++i) {
    const double r = std::hypot(pos[3 * i], pos[3 * i + 1]);
    PHX_CHECK(std::fabs(r - 1.0) < 1e-13);
    PHX_CHECK(std::fabs(pos[3 * i + 2]) < 1e-15);
    // Tangent orthogonal to radius on unit circle.
    const double dot_rt = pos[3 * i] * d1[3 * i] + pos[3 * i + 1] * d1[3 * i + 1];
    PHX_CHECK(std::fabs(dot_rt) < 1e-12);
    // Centripetal acceleration: C . C'' + |C'|^2 == 0.
    const double d1_sq = d1[3 * i] * d1[3 * i] + d1[3 * i + 1] * d1[3 * i + 1];
    const double r_dot_d2 = pos[3 * i] * d2[3 * i] + pos[3 * i + 1] * d2[3 * i + 1];
    PHX_CHECK(std::fabs(d1_sq + r_dot_d2) < 1e-11);
  }

  // Bilinear polynomial surface S(u, v) = (2u, 3v, u*v).
  const double uk[4] = {0.0, 0.0, 1.0, 1.0};
  const double vk[4] = {0.0, 0.0, 1.0, 1.0};
  const double sctrl[12] = {
      0.0, 0.0, 0.0, 0.0, 3.0, 0.0,
      2.0, 0.0, 0.0, 2.0, 3.0, 1.0,
  };
  const double uvs[4] = {0.25, 0.5, 0.75, 0.25};
  phx_mc_cad_bspline_eval_request sreq{};
  sreq.parametric_dim = 2;
  sreq.ambient_dim = 3;
  sreq.u_degree = 1;
  sreq.v_degree = 1;
  sreq.num_u = 2;
  sreq.num_v = 2;
  sreq.u_knots = uk;
  sreq.v_knots = vk;
  sreq.control_points = sctrl;
  sreq.weights = nullptr;
  sreq.point_count = 2;
  sreq.params = uvs;
  sreq.max_order = 2;
  sreq.parallelism = 1;

  double sp[6]{}, su[6]{}, sv[6]{}, suu[6]{}, suv[6]{}, svv[6]{};
  PHX_CHECK(phx_mc_cad_eval_bspline_batch(&sreq, sp, su, sv, suu, suv, svv) == PHX_MC_OK);
  PHX_CHECK(std::fabs(sp[0] - 0.5) < 1e-14 && std::fabs(sp[1] - 1.5) < 1e-14 &&
            std::fabs(sp[2] - 0.125) < 1e-14);
  PHX_CHECK(std::fabs(su[0] - 2.0) < 1e-14 && std::fabs(su[2] - 0.5) < 1e-14);
  PHX_CHECK(std::fabs(sv[1] - 3.0) < 1e-14 && std::fabs(sv[2] - 0.25) < 1e-14);
  PHX_CHECK(std::fabs(suv[2] - 1.0) < 1e-14);

  // Invalid inputs fail closed.
  sreq.max_order = 3;
  PHX_CHECK(phx_mc_cad_eval_bspline_batch(&sreq, sp, su, sv, suu, suv, svv) ==
            PHX_MC_INVALID_ARGUMENT);
}

void test_bspline_curve_inversion() {
  const double knots[6] = {0.0, 0.0, 0.0, 1.0, 1.0, 1.0};
  const double ctrl[9] = {1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0};
  const double w[3] = {1.0, std::sqrt(0.5), 1.0};
  // Query points: on-arc midpoint, off-arc radial point, and endpoints.
  const double targets[12] = {
      std::sqrt(0.5), std::sqrt(0.5), 0.0,
      2.0 * std::sqrt(0.5), 2.0 * std::sqrt(0.5), 0.0,
      1.0, 0.0, 0.0,
      0.0, 1.0, 0.0,
  };
  phx_mc_cad_bspline_invert_request req{};
  req.ambient_dim = 3;
  req.degree = 2;
  req.num_ctrl = 3;
  req.knots = knots;
  req.control_points = ctrl;
  req.weights = w;
  req.t_lo = 0.0;
  req.t_hi = 1.0;
  req.target_count = 4;
  req.targets = targets;
  req.parallelism = 2;

  double out_t[4]{}, out_d[4]{}, out_ub[4]{};
  int32_t out_cert[4]{};
  PHX_CHECK(phx_mc_cad_invert_bspline_curve_batch(&req, out_t, out_d, out_ub, out_cert) ==
            PHX_MC_OK);
  PHX_CHECK(std::fabs(out_t[0] - 0.5) < 1e-13);
  PHX_CHECK(out_d[0] < 1e-13 && out_ub[0] >= out_d[0] && out_ub[0] < 1e-12);
  PHX_CHECK(out_cert[0] == 1);

  PHX_CHECK(std::fabs(out_t[1] - 0.5) < 1e-13);
  PHX_CHECK(std::fabs(out_d[1] - 1.0) < 1e-13 && out_ub[1] >= 1.0 - 1e-13);
  PHX_CHECK(out_cert[1] == 1);

  PHX_CHECK(std::fabs(out_t[2] - 0.0) < 1e-14 && out_cert[2] == 1);
  PHX_CHECK(std::fabs(out_t[3] - 1.0) < 1e-14 && out_cert[3] == 1);

  // Determinism across parallelism = 1 vs 4.
  double out_t1[4]{};
  req.parallelism = 1;
  PHX_CHECK(phx_mc_cad_invert_bspline_curve_batch(&req, out_t1, nullptr, nullptr, nullptr) ==
            PHX_MC_OK);
  for (int i = 0; i < 4; ++i) PHX_CHECK(out_t[i] == out_t1[i]);
}

void test_bernstein_mul_and_jacobian_lb() {
  // Multiply f(u,v) = 1 + u + 2v (Bernstein coeffs: [[1, 3], [2, 4]]) by g(u,v) = 2 - v
  // (Bernstein coeffs: [[2, 1]]). Exact product evaluated at grid must lie inside [lo, hi].
  const double a_lo[4] = {1.0, 3.0, 2.0, 4.0};
  const double a_hi[4] = {1.0, 3.0, 2.0, 4.0};
  const double b_lo[2] = {2.0, 1.0};
  const double b_hi[2] = {2.0, 1.0};
  double out_lo[6]{}, out_hi[6]{};
  PHX_CHECK(phx_mc_cad_iv_bernstein_mul_2d(1, 1, 1, a_lo, a_hi, 0, 1, 1, b_lo, b_hi, out_lo,
                                           out_hi) == PHX_MC_OK);
  // Degree (1, 2) exact coefficients:
  // u=0: (1 + 2v)(2 - v) = 2 + 3v - 2v^2 -> Bernstein [2, 3.5, 3]
  // u=1: (2 + 2v)(2 - v) = 4 + 2v - 2v^2 -> Bernstein [4, 5.0, 4]
  const double exact[6] = {2.0, 3.5, 3.0, 4.0, 5.0, 4.0};
  for (int i = 0; i < 6; ++i) {
    PHX_CHECK(out_lo[i] <= exact[i] && exact[i] <= out_hi[i]);
    PHX_CHECK(out_hi[i] - out_lo[i] < 1e-13);
  }

  // Channel broadcast: (1,1,3) * (0,1,1) -> (1,2,3).
  const double a3_lo[12] = {1, 2, 3, 3, 4, 5, 2, 3, 4, 4, 5, 6};
  double out3_lo[18]{}, out3_hi[18]{};
  PHX_CHECK(phx_mc_cad_iv_bernstein_mul_2d(1, 1, 3, a3_lo, a3_lo, 0, 1, 1, b_lo, b_hi, out3_lo,
                                           out3_hi) == PHX_MC_OK);
  PHX_CHECK(out3_lo[0] <= 2.0 && 2.0 <= out3_hi[0]);

  // Polynomial Jacobian LB on rectangle S(u, v) = (2u, 3v, 0) => ||Su x Sv|| == 6.0.
  const double uk[4] = {0.0, 0.0, 1.0, 1.0};
  const double vk[4] = {0.0, 0.0, 1.0, 1.0};
  const double pctrl[12] = {
      0.0, 0.0, 0.0, 0.0, 3.0, 0.0,
      2.0, 0.0, 0.0, 2.0, 3.0, 0.0,
  };
  phx_mc_cad_bernstein_jacobian_request jreq{};
  jreq.u_degree = 1;
  jreq.v_degree = 1;
  jreq.num_u = 2;
  jreq.num_v = 2;
  jreq.u_knots = uk;
  jreq.v_knots = vk;
  jreq.control_points = pctrl;
  jreq.weights = nullptr;
  jreq.max_splits_per_span = 8;
  jreq.parallelism = 2;

  double jac_lb = 0.0;
  double aabb_lo[3]{}, aabb_hi[3]{};
  PHX_CHECK(phx_mc_cad_certify_bernstein_jacobian_lb(&jreq, &jac_lb, aabb_lo, aabb_hi) ==
            PHX_MC_OK);
  PHX_CHECK(jac_lb > 5.999999 && jac_lb <= 6.0);
  PHX_CHECK(aabb_lo[0] <= 0.0 && aabb_hi[0] >= 2.0);
  PHX_CHECK(aabb_lo[1] <= 0.0 && aabb_hi[1] >= 3.0);

  // Rational quarter-cylinder patch: R=2, height=3 along z.
  const double r_uk[6] = {0.0, 0.0, 0.0, 1.0, 1.0, 1.0};
  const double r_vk[4] = {0.0, 0.0, 1.0, 1.0};
  const double r_ctrl[18] = {
      2.0, 0.0, 0.0, 2.0, 0.0, 3.0,
      2.0, 2.0, 0.0, 2.0, 2.0, 3.0,
      0.0, 2.0, 0.0, 0.0, 2.0, 3.0,
  };
  const double sw = std::sqrt(0.5);
  const double r_w[6] = {1.0, 1.0, sw, sw, 1.0, 1.0};
  jreq.u_degree = 2;
  jreq.v_degree = 1;
  jreq.num_u = 3;
  jreq.num_v = 2;
  jreq.u_knots = r_uk;
  jreq.v_knots = r_vk;
  jreq.control_points = r_ctrl;
  jreq.weights = r_w;
  jreq.max_splits_per_span = 16;
  double r_jac_lb = 0.0;
  PHX_CHECK(phx_mc_cad_certify_bernstein_jacobian_lb(&jreq, &r_jac_lb, nullptr, nullptr) ==
            PHX_MC_OK);
  PHX_CHECK(r_jac_lb > 4.0);
}

void test_coedge_gap_batch() {
  // Build a minimal CadGeometry model:
  // Node 0: plane S(u, v) = (u, v, 0) (B-spline surface 1x1 on [0, 2]^2)
  // Node 1: 3D line curve C(t) = (t, t, 0) (B-spline curve deg 1 on [0, 2])
  // Node 2: 2D exact p-curve p(t) = (t, t) (B-spline curve deg 1 on [0, 2])
  // Node 3: 3D offset line C_bad(t) = (t, t, 0.05)
  const int32_t kinds[4] = {
      PHX_MC_CAD_NODE_BSPLINE_SURFACE,
      PHX_MC_CAD_NODE_BSPLINE_CURVE,
      PHX_MC_CAD_NODE_BSPLINE_CURVE,
      PHX_MC_CAD_NODE_BSPLINE_CURVE,
  };
  // Node 0 ints: p=1, q=1, nu=2, nv=2
  // Node 1 ints: p=1, n=2, dim=3
  // Node 2 ints: p=1, n=2, dim=2
  // Node 3 ints: p=1, n=2, dim=3
  const int64_t ints[13] = {
      1, 1, 2, 2,
      1, 2, 3,
      1, 2, 2,
      1, 2, 3,
  };
  const int64_t int_offs[5] = {0, 4, 7, 10, 13};
  std::vector<double> reals;
  std::vector<int64_t> real_offs{0};
  // Node 0 reals: u_knots(4), v_knots(4), ctrl(2*2*3=12), weights(4)
  const double s_reals[24] = {
      0.0, 0.0, 2.0, 2.0,
      0.0, 0.0, 2.0, 2.0,
      0.0, 0.0, 0.0, 0.0, 2.0, 0.0,
      2.0, 0.0, 0.0, 2.0, 2.0, 0.0,
      1.0, 1.0, 1.0, 1.0,
  };
  reals.insert(reals.end(), s_reals, s_reals + 24);
  real_offs.push_back(static_cast<int64_t>(reals.size()));
  // Node 1 reals: knots(4), ctrl(2*3=6), weights(2)
  const double c_ok[12] = {0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 0.0, 2.0, 2.0, 0.0, 1.0, 1.0};
  reals.insert(reals.end(), c_ok, c_ok + 12);
  real_offs.push_back(static_cast<int64_t>(reals.size()));
  // Node 2 reals: knots(4), ctrl(2*2=4), weights(2)
  const double p_ok[10] = {0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 2.0, 2.0, 1.0, 1.0};
  reals.insert(reals.end(), p_ok, p_ok + 10);
  real_offs.push_back(static_cast<int64_t>(reals.size()));
  // Node 3 reals: knots(4), ctrl(2*3=6), weights(2) lifted by z = 0.05
  const double c_bad[12] = {0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 0.05, 2.0, 2.0, 0.05, 1.0, 1.0};
  reals.insert(reals.end(), c_bad, c_bad + 12);
  real_offs.push_back(static_cast<int64_t>(reals.size()));

  const int64_t zero_off = 0;
  phx_mc_cad_model model{};
  model.node_count = 4;
  model.node_kinds = kinds;
  model.node_integer_offsets = int_offs;
  model.node_integers = ints;
  model.node_real_offsets = real_offs.data();
  model.node_reals = reals.data();
  model.loop_use_offsets = &zero_off;
  model.region_surface_offsets = &zero_off;

  const int32_t c_nodes[2] = {1, 3};
  const int32_t p_nodes[2] = {2, 2};
  const int32_t s_nodes[2] = {0, 0};
  const double t_lo[2] = {0.0, 0.0};
  const double t_hi[2] = {2.0, 2.0};
  const double tols[2] = {1e-8, 1e-3};

  phx_mc_cad_coedge_gap_batch_request req{};
  req.model = &model;
  req.count = 2;
  req.curve3d_nodes = c_nodes;
  req.pcurve_nodes = p_nodes;
  req.surface_nodes = s_nodes;
  req.t_lo = t_lo;
  req.t_hi = t_hi;
  req.tolerances = tols;
  req.max_depth = 8;
  req.parallelism = 2;

  int32_t flags[2]{-1, -1};
  double glo[2]{}, ghi[2]{};
  PHX_CHECK(phx_mc_cad_certify_coedge_gaps_batch(&req, flags, glo, ghi) == PHX_MC_OK);
  PHX_CHECK(flags[0] == PHX_MC_CAD_COEDGE_GAP_CERTIFIED);
  PHX_CHECK(ghi[0] <= 1e-8 && glo[0] <= ghi[0]);
  PHX_CHECK(flags[1] == PHX_MC_CAD_COEDGE_GAP_EXCEEDED);
  PHX_CHECK(glo[1] > 0.049 && ghi[1] >= 0.05 && ghi[1] < 0.055);
}

}  // namespace

int main() {
  test_bspline_eval_curve_and_surface();
  test_bspline_curve_inversion();
  test_bernstein_mul_and_jacobian_lb();
  test_coedge_gap_batch();
  if (g_failures > 0) {
    std::fprintf(stderr, "test_cad_fast_kernels: %d failures\n", g_failures);
    return 1;
  }
  std::printf("test_cad_fast_kernels: OK\n");
  return 0;
}
