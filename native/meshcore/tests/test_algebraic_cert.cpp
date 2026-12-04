// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "algebraic_cert.hpp"
#include "check.hpp"
#include "dyadic.hpp"
#include "phx_algebraic_cert.h"

namespace {

void test_alpha0_exact_bracket() {
  using phx::mc::Dyadic;
  using phx::mc::algebraic::kAlpha0Lower;
  using phx::mc::algebraic::kAlpha0Upper;

  // alpha < (13 - 3*sqrt(17))/4  <=>  13 - 4*alpha > 0 and (13 - 4*alpha)^2 > 153.
  const auto below = [](double x) -> bool {
    const Dyadic gap = Dyadic(13.0) - Dyadic(4.0) * Dyadic(x);
    if (gap.sign() <= 0) return false;
    const Dyadic diff = gap * gap - Dyadic(153.0);
    return diff.sign() > 0;
  };
  PHX_CHECK(below(kAlpha0Lower));
  PHX_CHECK(!below(kAlpha0Upper));
  PHX_CHECK(std::nextafter(kAlpha0Lower, 1.0) == kAlpha0Upper);
}

void test_poly_eval_interval_and_hessian() {
  // f0(x, y) = x^2 * y - 3*y^3 + 1
  // df0/dx = 2*x*y, df0/dy = x^2 - 9*y^2
  // d2f0/dx2 = 2*y, d2f0/dxdy = 2*x, d2f0/dy2 = -18*y
  const int32_t eq[3] = {0, 0, 0};
  const int32_t exps[6] = {2, 1, 0, 3, 0, 0};
  const double c[3] = {1.0, -3.0, 1.0};
  const double vlo[2] = {-1.0, 2.0};
  const double vhi[2] = {1.0, 2.0};
  double out_vlo[1] = {}, out_vhi[1] = {};
  double out_jlo[2] = {}, out_jhi[2] = {};
  double out_hlo[4] = {}, out_hhi[4] = {};

  const int32_t st =
      phx_mc_algebraic_poly_eval_interval(1, 2, 3, eq, exps, c, c, vlo, vhi, vlo, vhi, out_vlo,
                                          out_vhi, out_jlo, out_jhi, out_hlo, out_hhi);
  PHX_CHECK(st == PHX_MC_OK);
  // x in [-1, 1] => x^2 in [0, 1], y = 2 => x^2*y - 24 + 1 in [-23, -21].
  PHX_CHECK(out_vlo[0] <= -23.0 && out_vhi[0] >= -21.0);
  // df/dx = 2*x*2 in [-4, 4], df/dy = x^2 - 36 in [-36, -35].
  PHX_CHECK(out_jlo[0] <= -4.0 && out_jhi[0] >= 4.0);
  PHX_CHECK(out_jlo[1] <= -36.0 && out_jhi[1] >= -35.0);
  // d2f/dx2 = 4, d2f/dxdy in [-2, 2], d2f/dy2 = -36.
  PHX_CHECK(out_hlo[0] <= 4.0 && out_hhi[0] >= 4.0);
  PHX_CHECK(out_hlo[1] <= -2.0 && out_hhi[1] >= 2.0);
  PHX_CHECK(out_hlo[2] <= -2.0 && out_hhi[2] >= 2.0);
  PHX_CHECK(out_hlo[3] <= -36.0 && out_hhi[3] >= -36.0);
}

void test_smale_alpha_cert_cases() {
  // 1) x^2 - 2 = 0 at sqrt(2): CERTIFIED_TRUE.
  {
    const int32_t eq[2] = {0, 0};
    const int32_t exps[2] = {0, 2};
    const double coeff[2] = {-2.0, 1.0};
    const double pt[1] = {std::sqrt(2.0)};
    int32_t decision = -1;
    double beta_sq = 0.0;
    int32_t gamma_count = 0;
    int32_t orders[4] = {};
    double gamma_hi[4] = {};
    const int32_t st =
        phx_mc_algebraic_smale_alpha_cert(1, 2, eq, exps, coeff, nullptr, pt, nullptr, 4, &decision,
                                          &beta_sq, &gamma_count, orders, gamma_hi);
    PHX_CHECK(st == PHX_MC_OK);
    PHX_CHECK(decision == PHX_MC_CERT_TRUE);
    PHX_CHECK(beta_sq < 1e-25);
    PHX_CHECK(gamma_count == 1 && orders[0] == 2);
  }
  // 2) WIN-8 I-46b: x^2 - c at x0 with exact alpha > alpha_0: must NEVER return CERTIFIED_TRUE.
  {
    const double x0 = 0x1.422472f0af8bap-1;
    const double c = 0x1.2b6c3e6f16d69p-3;
    const int32_t eq[2] = {0, 0};
    const int32_t exps[2] = {2, 0};
    const double coeff[2] = {1.0, -c};
    int32_t decision = -1;
    double beta_sq = 0.0;
    int32_t gamma_count = 0;
    int32_t orders[4] = {};
    double gamma_hi[4] = {};
    const int32_t st =
        phx_mc_algebraic_smale_alpha_cert(1, 2, eq, exps, coeff, nullptr, &x0, nullptr, 4,
                                          &decision, &beta_sq, &gamma_count, orders, gamma_hi);
    PHX_CHECK(st == PHX_MC_OK);
    PHX_CHECK(decision != PHX_MC_CERT_TRUE);
  }
  // 3) Complex root: x^2 + 1 = 0 at i -> CERTIFIED_TRUE.
  {
    const int32_t eq[2] = {0, 0};
    const int32_t exps[2] = {0, 2};
    const double cr[2] = {1.0, 1.0};
    const double pr[1] = {0.0};
    const double pi[1] = {1.0};
    int32_t decision = -1;
    double beta_sq = 0.0;
    int32_t gamma_count = 0;
    int32_t orders[4] = {};
    double gamma_hi[4] = {};
    const int32_t st =
        phx_mc_algebraic_smale_alpha_cert(1, 2, eq, exps, cr, nullptr, pr, pi, 4, &decision,
                                          &beta_sq, &gamma_count, orders, gamma_hi);
    PHX_CHECK(st == PHX_MC_OK);
    PHX_CHECK(decision == PHX_MC_CERT_TRUE);
  }
  // 4) Singular Jacobian at x = 0 for x^2 = 0 -> UNDECIDED.
  {
    const int32_t eq[1] = {0};
    const int32_t exps[1] = {2};
    const double cr[1] = {1.0};
    const double pr[1] = {0.0};
    int32_t decision = -1;
    double beta_sq = 0.0;
    int32_t gamma_count = 0;
    const int32_t st =
        phx_mc_algebraic_smale_alpha_cert(1, 1, eq, exps, cr, nullptr, pr, nullptr, 0, &decision,
                                          &beta_sq, &gamma_count, nullptr, nullptr);
    PHX_CHECK(st == PHX_MC_OK);
    PHX_CHECK(decision == PHX_MC_CERT_UNDECIDED);
  }
}

void test_krawczyk_cert_cases() {
  // 1) x^2 - 2 = 0 around 1.4142 with radius 0.01 -> CERTIFIED_TRUE.
  {
    const int32_t eq[2] = {0, 0};
    const int32_t exps[2] = {0, 2};
    const double coeff[2] = {-2.0, 1.0};
    const double center[1] = {1.4142};
    const double radius[1] = {0.01};
    int32_t decision = -1;
    double img_lo[1] = {}, img_hi[1] = {};
    const int32_t st = phx_mc_algebraic_krawczyk_cert(1, 2, eq, exps, coeff, center, radius,
                                                      nullptr, &decision, img_lo, img_hi);
    PHX_CHECK(st == PHX_MC_OK);
    PHX_CHECK(decision == PHX_MC_CERT_TRUE);
    PHX_CHECK(img_lo[0] <= std::sqrt(2.0) && std::sqrt(2.0) <= img_hi[0]);
    PHX_CHECK(img_lo[0] > center[0] - radius[0] && img_hi[0] < center[0] + radius[0]);
  }
  // 2) WIN-8 I-46a rotated squares rootless box: must NEVER return CERTIFIED_TRUE.
  {
    const double a = 0x1.ec1cb8bd3c649p+1;
    const double b = 0x1.df82be8e5f4f2p+1;
    const int32_t eq[8] = {0, 0, 0, 0, 1, 1, 1, 1};
    const int32_t exps[16] = {2, 0, 1, 1, 0, 2, 0, 0, 2, 0, 1, 1, 0, 2, 0, 0};
    const double coeff[8] = {1.0, 2.0, 1.0, -a, 1.0, -2.0, 1.0, -b};
    const double center[2] = {-0x1.298deeb1ff55bp-4, -0x1.0d97a286b786ap+1};
    const double radius[2] = {0x1.e5c26f3e6af36p-5, 0x1.b21b9578a55b8p-3};
    int32_t decision = -1;
    double img_lo[2] = {}, img_hi[2] = {};
    const int32_t st = phx_mc_algebraic_krawczyk_cert(2, 8, eq, exps, coeff, center, radius,
                                                      nullptr, &decision, img_lo, img_hi);
    PHX_CHECK(st == PHX_MC_OK);
    PHX_CHECK(decision != PHX_MC_CERT_TRUE);
  }
  // 3) Far rootless box x^2 - 2 on [4.9, 5.1] -> CERTIFIED_FALSE.
  {
    const int32_t eq[2] = {0, 0};
    const int32_t exps[2] = {0, 2};
    const double coeff[2] = {-2.0, 1.0};
    const double center[1] = {5.0};
    const double radius[1] = {0.1};
    int32_t decision = -1;
    double img_lo[1] = {}, img_hi[1] = {};
    const int32_t st = phx_mc_algebraic_krawczyk_cert(1, 2, eq, exps, coeff, center, radius,
                                                      nullptr, &decision, img_lo, img_hi);
    PHX_CHECK(st == PHX_MC_OK);
    PHX_CHECK(decision == PHX_MC_CERT_FALSE);
  }
}

void test_continuation_tube() {
  // System: F(x, t) = x^2 - t^2 = 0 (variables [x, t], unknown_col=[0], param_col=1).
  const int32_t eq[2] = {0, 0};
  const int32_t exps[4] = {2, 0, 0, 2};
  const double coeff[2] = {1.0, -1.0};
  const int32_t ucol[1] = {0};

  // Valid contracting tube around x=1, t in [0.95, 1.0], R = 0.5:
  {
    const double box_lo[1] = {0.9};
    const double box_hi[1] = {1.05};
    const double precond[1] = {0.5};
    int32_t decision = -1;
    double t_lo = 0.0, t_hi = 0.0, img_lo[1] = {}, img_hi[1] = {};
    const int32_t st = phx_mc_algebraic_continuation_tube(
        1, 2, eq, exps, coeff, coeff, ucol, 1, 0.95, 1.0, box_lo, box_hi, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, precond, precond, &decision, &t_lo, &t_hi, img_lo, img_hi);
    PHX_CHECK(st == PHX_MC_OK);
    PHX_CHECK(decision == PHX_MC_CERT_TRUE);
    PHX_CHECK(t_lo <= t_hi && t_hi < 1.0);
    PHX_CHECK(img_lo[0] >= box_lo[0] && img_hi[0] <= box_hi[0]);
  }
  // Bad preconditioner R = 10 at x = 1 -> |1 - 10 * 2| = 19 >= 1 -> CERTIFIED_FALSE.
  {
    const double box_lo[1] = {0.99};
    const double box_hi[1] = {1.01};
    const double precond[1] = {10.0};
    int32_t decision = -1;
    double t_lo = 0.0, t_hi = 0.0, img_lo[1] = {}, img_hi[1] = {};
    const int32_t st = phx_mc_algebraic_continuation_tube(
        1, 2, eq, exps, coeff, coeff, ucol, 1, 1.0, 1.0, box_lo, box_hi, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, precond, precond, &decision, &t_lo, &t_hi, img_lo, img_hi);
    PHX_CHECK(st == PHX_MC_OK);
    PHX_CHECK(decision == PHX_MC_CERT_FALSE);
    PHX_CHECK(t_lo >= 1.0);
  }
  // C1a regression: F(x, t) = t - (0.5 + 2^-53) + x at exact t = 0.5 + 2^-53 - 2^-100,
  // outward-enclosed in [0.5, 0.5 + 2^-53], with box containing exact root x = 2^-100.
  // Evaluating at param_mid = 0.5 previously produced an unsound CERT_FALSE.
  {
    const double p_lo = 0.5;
    const double p_hi = std::nextafter(0.5, 1.0);  // 0.5 + 2^-53
    const int32_t eq1[3] = {0, 0, 0};
    const int32_t exp1[6] = {1, 0, 0, 1, 0, 0};  // x, t, 1
    const double c1[3] = {1.0, 1.0, -p_hi};
    const double root_x = std::ldexp(1.0, -100);
    const double b_lo[1] = {0.0};
    const double b_hi[1] = {std::ldexp(1.0, -99)};
    const double ctr[1] = {root_x};
    const double rad[1] = {root_x};
    const double w[1] = {root_x};
    const double precond[1] = {1.0};
    int32_t decision = -1;
    double t_lo = 0.0, t_hi = 0.0, img_lo[1] = {}, img_hi[1] = {};
    const int32_t st = phx_mc_algebraic_continuation_tube(
        1, 3, eq1, exp1, c1, c1, ucol, 1, p_lo, p_hi, b_lo, b_hi, ctr, ctr, rad, rad, w, w, precond,
        precond, &decision, &t_lo, &t_hi, img_lo, img_hi);
    PHX_CHECK(st == PHX_MC_OK);
    PHX_CHECK(decision != PHX_MC_CERT_FALSE);
  }
  // C1b regression: 2D point box [1/3, 1/3] x [0, 1e-6] with outward-rounded endpoints
  // around 1/3 (b_lo < b_hi) but exact zero radius and unit weight for coordinate 0.
  // System: F_0(x, y, t) = x + 1e-5 * y - 1/3, F_1(x, y, t) = y, R = I.
  // Exact M = [[0, 1e-5], [0, 0]], weights = (1, 5e-7) => exact theta = 5e-12 << 1.
  {
    const double third_lo = std::nextafter(1.0 / 3.0, 0.0);
    const double third_hi = std::nextafter(1.0 / 3.0, 1.0);
    const int32_t eq2[4] = {0, 0, 0, 1};
    const int32_t exp2[12] = {
        1, 0, 0,  // x
        0, 1, 0,  // y
        0, 0, 0,  // -1/3
        0, 1, 0,  // y
    };
    const double c2_lo[4] = {1.0, 1e-5, -third_hi, 1.0};
    const double c2_hi[4] = {1.0, 1e-5, -third_lo, 1.0};
    const int32_t ucol2[2] = {0, 1};
    const double b_lo[2] = {third_lo, 0.0};
    const double b_hi[2] = {third_hi, 1e-6};
    const double ctr_lo[2] = {third_lo, 5e-7};
    const double ctr_hi[2] = {third_hi, 5e-7};
    const double rad_lo[2] = {0.0, 5e-7};
    const double rad_hi[2] = {0.0, 5e-7};
    const double w_lo[2] = {1.0, 5e-7};
    const double w_hi[2] = {1.0, 5e-7};
    const double precond[4] = {1.0, 0.0, 0.0, 1.0};
    int32_t decision = -1;
    double t_lo = 0.0, t_hi = 0.0, img_lo[2] = {}, img_hi[2] = {};
    const int32_t st = phx_mc_algebraic_continuation_tube(
        2, 4, eq2, exp2, c2_lo, c2_hi, ucol2, 2, 0.0, 0.0, b_lo, b_hi, ctr_lo, ctr_hi, rad_lo,
        rad_hi, w_lo, w_hi, precond, precond, &decision, &t_lo, &t_hi, img_lo, img_hi);
    PHX_CHECK(st == PHX_MC_OK);
    PHX_CHECK(decision != PHX_MC_CERT_FALSE);
    PHX_CHECK(t_lo < 1e-9);
    PHX_CHECK(t_hi < 1e-9);
  }
  // H4 validation guards: equation_count overflow / invalid exponents rejected cleanly.
  {
    int32_t decision = -1;
    double t_lo = 0.0, t_hi = 0.0, img_lo[1] = {}, img_hi[1] = {};
    const double b[1] = {0.0};
    const double p[1] = {1.0};
    PHX_CHECK(phx_mc_algebraic_continuation_tube(
                  std::numeric_limits<int32_t>::max(), 0, nullptr, nullptr, nullptr, nullptr, ucol,
                  0, 0.0, 0.0, b, b, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, p, p,
                  &decision, &t_lo, &t_hi, img_lo, img_hi) == PHX_MC_INVALID_ARGUMENT);
    const int32_t huge_exp[2] = {std::numeric_limits<int32_t>::max(), 0};
    const double c_one[1] = {1.0};
    const double v2[2] = {0.0, 0.0};
    double vlo[1] = {}, vhi[1] = {};
    PHX_CHECK(phx_mc_algebraic_poly_eval_interval(1, 2, 1, eq, huge_exp, c_one, c_one, v2, v2,
                                                  nullptr, nullptr, vlo, vhi, nullptr, nullptr,
                                                  nullptr, nullptr) == PHX_MC_INVALID_ARGUMENT);
  }
}

}  // namespace

int main() {
  test_alpha0_exact_bracket();
  test_poly_eval_interval_and_hessian();
  test_smale_alpha_cert_cases();
  test_krawczyk_cert_cases();
  test_continuation_tube();
  return 0;
}
