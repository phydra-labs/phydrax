//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Sub-Slice 6.5 C++ unit tests: finite-state master equation multinomial DP,
// tiled RQA & correlation sum, Wannier90 HR/MMN Fortran D-exponent parsers,
// CIF 1.1 tokenizer & symmetry expansion, ExtendedXYZ coordinate parser, and
// ragged HEP event packing.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "check.hpp"
#include "phx_domain_cpu.h"

namespace {

void test_master_equation() {
  // 2 states, 2 actions, N=2 (3 simplex laws: (0,2), (1,1), (2,0)), H=1.
  const int32_t counts[6] = {0, 2, 1, 1, 2, 0};
  const double term[6] = {0.0, 0.0, 0.0, 1.0, 1.0, 1.0};
  // Running cost: action 0 costs 0.1, action 1 costs 0.5 -> always picks action 0.
  double rcost[1 * 3 * 2 * 2];
  double ptrans[1 * 3 * 2 * 2 * 2];
  for (int l = 0; l < 3; ++l) {
    for (int s = 0; s < 2; ++s) {
      rcost[(l * 2 + s) * 2 + 0] = 0.1;
      rcost[(l * 2 + s) * 2 + 1] = 0.5;
      ptrans[((l * 2 + s) * 2 + 0) * 2 + 0] = 0.7;
      ptrans[((l * 2 + s) * 2 + 0) * 2 + 1] = 0.3;
      ptrans[((l * 2 + s) * 2 + 1) * 2 + 0] = 0.2;
      ptrans[((l * 2 + s) * 2 + 1) * 2 + 1] = 0.8;
    }
  }
  double vals[2 * 2 * 3] = {}, avals[1 * 2 * 3 * 2] = {}, ltrans[1 * 3 * 3] = {}, lres[3] = {};
  int32_t sels[1 * 2 * 3] = {}, status = -1;
  PHX_CHECK(phx_compute_master_eq_solve(1, 2, 2, 3, 2, counts, term, rcost, ptrans, 1e-7, vals,
                                        avals, sels, ltrans, lres, &status) == PHX_COMPUTE_OK);
  PHX_CHECK(status == 0);
  for (int i = 0; i < 6; ++i)
    PHX_CHECK(sels[i] == 0);
  // Under action 0, each agent moves to state 0 w.p. 0.7 -> law (2,0) has prob 0.49.
  PHX_CHECK_NEAR(ltrans[0 * 3 + 0], 0.09, 1e-12);
  PHX_CHECK_NEAR(ltrans[0 * 3 + 1], 0.42, 1e-12);
  PHX_CHECK_NEAR(ltrans[0 * 3 + 2], 0.49, 1e-12);
}

void test_chaos_rqa_and_corr_sum() {
  // Periodic signal [0, 1, 0, 1, 0, 1] in 1D.
  const double states[6] = {0.0, 1.0, 0.0, 1.0, 0.0, 1.0};
  const uint8_t svalid[6] = {1, 1, 1, 1, 1, 1};
  const double rad[1] = {0.1};
  uint8_t rec[36] = {}, elg[36] = {}, valid[1] = {};
  double dst[36] = {}, scalars[10] = {};
  int32_t dhist[7] = {}, vhist[7] = {}, status[1] = {};
  PHX_CHECK(phx_compute_chaos_rqa(1, 6, 1, 0, 0, 2, 2, states, svalid, rad, rec, elg, dst, scalars,
                                  dhist, vhist, valid, status) == PHX_COMPUTE_OK);
  PHX_CHECK(valid[0] == 1 && status[0] == 0);
  PHX_CHECK_NEAR(scalars[0], 0.4, 1e-12);  // 12 / 30 (main diagonal excluded by |i-j| > 0)
  PHX_CHECK(dhist[6] == 0 && dhist[4] == 2 && dhist[2] == 2);

  const double radii[4] = {0.1, 0.5, 1.0, 2.0};
  int64_t pcnt[1] = {};
  double csum[4] = {};
  PHX_CHECK(phx_compute_chaos_corr_sum(1, 6, 1, 0, 0, 4, states, svalid, radii, pcnt, csum) ==
            PHX_COMPUTE_OK);
  PHX_CHECK(pcnt[0] == 15);
  PHX_CHECK_NEAR(csum[0], 6.0 / 15.0, 1e-12);
  PHX_CHECK_NEAR(csum[2], 1.0, 1e-12);
}

void test_wannier_cif_xyz_hep() {
  // Wannier90 HR with Fortran D exponent.
  const std::string hr =
      "Test HR\n"
      "1\n"
      "1\n"
      "1\n"
      "0 0 0 1 1 1.25D-01 -2.5d+00\n";
  int32_t norb = 0, ntr = 0, err = -1;
  int64_t boff = 0;
  PHX_CHECK(phx_compute_parse_wannier90_hr_header(reinterpret_cast<const uint8_t*>(hr.data()),
                                                  static_cast<int64_t>(hr.size()), &norb, &ntr,
                                                  &boff, &err) == PHX_COMPUTE_OK);
  PHX_CHECK(err == 0 && norb == 1 && ntr == 1);
  int32_t deg[1] = {}, trans[3] = {};
  double blk[2] = {};
  PHX_CHECK(phx_compute_parse_wannier90_hr_body(reinterpret_cast<const uint8_t*>(hr.data()),
                                                static_cast<int64_t>(hr.size()), boff, norb, ntr, 3,
                                                deg, trans, blk, &err) == PHX_COMPUTE_OK);
  PHX_CHECK(err == 0 && deg[0] == 1);
  PHX_CHECK_NEAR(blk[0], 0.125, 1e-14);
  PHX_CHECK_NEAR(blk[1], -2.5, 1e-14);

  // CIF 1.1 tokenizer.
  const std::string cif =
      "data_test\n"
      "_tag 'hello world' # comment\n"
      ";multiline\n"
      "text\n"
      ";\n";
  int64_t ntok = 0;
  PHX_CHECK(phx_compute_cif_tokenize(reinterpret_cast<const uint8_t*>(cif.data()),
                                     static_cast<int64_t>(cif.size()), 0, nullptr, nullptr, nullptr,
                                     &ntok, &err) == PHX_COMPUTE_OK);
  PHX_CHECK(err == 0 && ntok == 4);
  std::vector<int64_t> starts(4), ends(4);
  std::vector<uint8_t> quoted(4);
  PHX_CHECK(phx_compute_cif_tokenize(reinterpret_cast<const uint8_t*>(cif.data()),
                                     static_cast<int64_t>(cif.size()), 4, starts.data(),
                                     ends.data(), quoted.data(), &ntok, &err) == PHX_COMPUTE_OK);
  PHX_CHECK(quoted[0] == 0 && quoted[1] == 0 && quoted[2] == 1 && quoted[3] == 2);

  // ExtendedXYZ coordinates.
  const std::string xyz = "X 1.0 2.5 -3.25\nX 0.0 0.0 4.0\n";
  double pos[6] = {};
  PHX_CHECK(phx_compute_parse_extxyz_coords(reinterpret_cast<const uint8_t*>(xyz.data()),
                                            static_cast<int64_t>(xyz.size()), 2, pos,
                                            &err) == PHX_COMPUTE_OK);
  PHX_CHECK(err == 0);
  PHX_CHECK_NEAR(pos[0], 1.0, 1e-14);
  PHX_CHECK_NEAR(pos[2], -3.25, 1e-14);
  PHX_CHECK_NEAR(pos[5], 4.0, 1e-14);

  // HEP packing (1 event, 2 particles unsorted IDs 20, 10; 1 vertex ID 5).
  const int64_t ep_off[2] = {0, 2}, ev_off[2] = {0, 1};
  const int64_t pids[2] = {20, 10};
  const int32_t pdgs[2] = {11, -11}, roles[2] = {1, 0}, pstat[2] = {1, 2};
  const double mom[8] = {5, 0, 0, 5, 5, 0, 0, -5};
  const double rest[2] = {0.0, 0.0};
  const int32_t cflow[4] = {0, 0, 0, 0};
  const int64_t pv[2] = {5, -1}, ev[2] = {-1, 5};
  const int64_t vids[1] = {5};
  const double vpos[4] = {0, 0, 0, 0};
  const int64_t inc_off[2] = {0, 1}, inc_ids[1] = {10};

  phx_hep_pack_inputs hi{1,   1,    4,     2,  ep_off, ev_off, pids, pdgs,    roles,  pstat,
                         mom, rest, cflow, pv, ev,     vids,   vpos, inc_off, inc_ids};
  int64_t o_pids[4] = {}, o_vids[2] = {};
  int32_t o_pdg[4] = {}, o_rol[4] = {}, o_pst[4] = {},
          o_mom_idx[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
  int32_t o_pv[4] = {-1, -1, -1, -1}, o_ev[4] = {-1, -1, -1, -1}, o_cf[8] = {}, o_stat[1] = {};
  double o_mom[16] = {}, o_rest[4] = {}, o_vpos[8] = {};
  uint8_t o_pact[4] = {}, o_vact[2] = {}, o_over[1] = {};
  phx_hep_pack_outputs ho{o_pids, o_pdg, o_rol, o_pst,  o_mom,  o_rest, o_pact, o_mom_idx,
                          o_pv,   o_ev,  o_cf,  o_vpos, o_vids, o_vact, o_over, o_stat};
  PHX_CHECK(phx_compute_hep_pack_events(&hi, &ho) == PHX_COMPUTE_OK);
  PHX_CHECK(o_stat[0] == 0 && o_over[0] == 0);
  PHX_CHECK(o_pids[0] == 10 && o_pids[1] == 20);
  PHX_CHECK(o_ev[0] == 0 && o_pv[1] == 0 && o_mom_idx[1 * 2 + 0] == 0);
}

void test_audit_regressions_secondary() {
  const double nan_v = std::numeric_limits<double>::quiet_NaN();

  // C6: Locale-independent float parsing (>127-char decimal, D/d exponent, leading '+',
  // underflow -> 0.0, and rejection of C99 hex 0x1p0).
  {
    const std::string long_num = "0." + std::string(140, '0') + "125D+00";
    const std::string hr_long = "Long float HR\n1\n1\n1\n0 0 0 1 1 " + long_num + " +1.0D-400\n";
    int32_t norb = 0, ntr = 0, err = -1;
    int64_t boff = 0;
    PHX_CHECK(
        phx_compute_parse_wannier90_hr_header(reinterpret_cast<const uint8_t*>(hr_long.data()),
                                              static_cast<int64_t>(hr_long.size()), &norb, &ntr,
                                              &boff, &err) == PHX_COMPUTE_OK);
    PHX_CHECK(err == 0);
    int32_t deg[1] = {}, trans[3] = {};
    double blk[2] = {nan_v, nan_v};
    PHX_CHECK(phx_compute_parse_wannier90_hr_body(reinterpret_cast<const uint8_t*>(hr_long.data()),
                                                  static_cast<int64_t>(hr_long.size()), boff, 1, 1,
                                                  3, deg, trans, blk, &err) == PHX_COMPUTE_OK);
    PHX_CHECK(err == 0);
    PHX_CHECK_NEAR(blk[0], 1.25e-141, 1e-150);
    PHX_CHECK(blk[1] == 0.0);

    // Reject C99 hex float in Wannier90 HR.
    const std::string hr_hex = "Hex HR\n1\n1\n1\n0 0 0 1 1 0x1p0 0.0\n";
    PHX_CHECK(phx_compute_parse_wannier90_hr_header(reinterpret_cast<const uint8_t*>(hr_hex.data()),
                                                    static_cast<int64_t>(hr_hex.size()), &norb,
                                                    &ntr, &boff, &err) == PHX_COMPUTE_OK);
    PHX_CHECK(phx_compute_parse_wannier90_hr_body(reinterpret_cast<const uint8_t*>(hr_hex.data()),
                                                  static_cast<int64_t>(hr_hex.size()), boff, 1, 1,
                                                  3, deg, trans, blk, &err) == PHX_COMPUTE_OK);
    PHX_CHECK(err == 9);

    // Guard INT32_MIN orbital index before row - 1 subtraction.
    const std::string hr_min = "Min HR\n1\n1\n1\n0 0 0 -2147483648 1 0.0 0.0\n";
    PHX_CHECK(phx_compute_parse_wannier90_hr_header(reinterpret_cast<const uint8_t*>(hr_min.data()),
                                                    static_cast<int64_t>(hr_min.size()), &norb,
                                                    &ntr, &boff, &err) == PHX_COMPUTE_OK);
    PHX_CHECK(phx_compute_parse_wannier90_hr_body(reinterpret_cast<const uint8_t*>(hr_min.data()),
                                                  static_cast<int64_t>(hr_min.size()), boff, 1, 1,
                                                  3, deg, trans, blk, &err) == PHX_COMPUTE_OK);
    PHX_CHECK(err == 8);

    // Wannier90 MMN valid + INT32_MIN guard.
    const std::string mmn = "Test MMN\n1 1 1\n1 1 0 0 0\n1.5D+00 -0.25d+00\n";
    int32_t nband = 0, npt = 0, nnbr = 0;
    PHX_CHECK(phx_compute_parse_wannier90_mmn_header(reinterpret_cast<const uint8_t*>(mmn.data()),
                                                     static_cast<int64_t>(mmn.size()), &nband, &npt,
                                                     &nnbr, &boff, &err) == PHX_COMPUTE_OK);
    PHX_CHECK(err == 0 && nband == 1 && npt == 1 && nnbr == 1);
    const int32_t src[1] = {0}, tgt[1] = {0}, sh[3] = {0, 0, 0};
    double ov[2] = {};
    PHX_CHECK(phx_compute_parse_wannier90_mmn_body(reinterpret_cast<const uint8_t*>(mmn.data()),
                                                   static_cast<int64_t>(mmn.size()), boff, 1, 1, 3,
                                                   src, tgt, sh, ov, &err) == PHX_COMPUTE_OK);
    PHX_CHECK(err == 0);
    PHX_CHECK_NEAR(ov[0], 1.5, 1e-14);
    PHX_CHECK_NEAR(ov[1], -0.25, 1e-14);

    const std::string mmn_min = "Min MMN\n1 1 1\n-2147483648 1 0 0 0\n1.0 0.0\n";
    PHX_CHECK(
        phx_compute_parse_wannier90_mmn_header(reinterpret_cast<const uint8_t*>(mmn_min.data()),
                                               static_cast<int64_t>(mmn_min.size()), &nband, &npt,
                                               &nnbr, &boff, &err) == PHX_COMPUTE_OK);
    PHX_CHECK(phx_compute_parse_wannier90_mmn_body(reinterpret_cast<const uint8_t*>(mmn_min.data()),
                                                   static_cast<int64_t>(mmn_min.size()), boff, 1, 1,
                                                   3, src, tgt, sh, ov, &err) == PHX_COMPUTE_OK);
    PHX_CHECK(err == 5);

    // ExtendedXYZ: >127-char decimal, leading '+', and C99 hex rejection.
    const std::string xyz_long = "X +1." + std::string(140, '0') + "5 1e-400 -2.25\n";
    double pos[3] = {};
    PHX_CHECK(phx_compute_parse_extxyz_coords(reinterpret_cast<const uint8_t*>(xyz_long.data()),
                                              static_cast<int64_t>(xyz_long.size()), 1, pos,
                                              &err) == PHX_COMPUTE_OK);
    PHX_CHECK(err == 0);
    PHX_CHECK_NEAR(pos[0], 1.0, 1e-14);
    PHX_CHECK(pos[1] == 0.0);
    PHX_CHECK_NEAR(pos[2], -2.25, 1e-14);

    const std::string xyz_hex = "X 0x1p0 0.0 0.0\n";
    PHX_CHECK(phx_compute_parse_extxyz_coords(reinterpret_cast<const uint8_t*>(xyz_hex.data()),
                                              static_cast<int64_t>(xyz_hex.size()), 1, pos,
                                              &err) == PHX_COMPUTE_OK);
    PHX_CHECK(err == 2);
  }

  // C8 & H10: common_info_stage_eval bounds and NaN fail-closed checks.
  {
    const int32_t tc[1] = {1}, ac[1] = {2};
    const int32_t jt_bad[1] = {5};
    const int32_t jt_ok[1] = {0};
    const double belief[1] = {1.0}, next_b[1] = {1.0};
    const double sc[2] = {0.0, 1.0}, nv[1] = {0.0};
    const double tt[2] = {1.0, 1.0}, ot[2] = {1.0, 1.0};
    const int32_t fp[1] = {0}, po[2] = {0, 1}, pa[1] = {0};
    double oq[2] = {}, oexp[1] = {}, ocond[1] = {}, oinc[2] = {}, opriv[1] = {}, obc[1] = {};
    uint8_t onash[1] = {}, obcon[1] = {}, oqfin[1] = {};
    // Out-of-bounds joint_types refused cleanly.
    PHX_CHECK(phx_compute_common_info_stage_eval(1, 1, 1, 2, 1, tc, ac, jt_bad, belief, next_b, sc,
                                                 nv, tt, ot, fp, po, pa, 1e-9, 1e-9, oq, oexp,
                                                 ocond, oinc, opriv, obc, onash, obcon,
                                                 oqfin) == PHX_COMPUTE_INDEX_RANGE_ERROR);
    // NaN next_beliefs must fail closed on Bayes consistency.
    const double next_b_nan[1] = {nan_v};
    PHX_CHECK(phx_compute_common_info_stage_eval(1, 1, 1, 2, 1, tc, ac, jt_ok, belief, next_b_nan,
                                                 sc, nv, tt, ot, fp, po, pa, 1e-9, 1e-9, oq, oexp,
                                                 ocond, oinc, opriv, obc, onash, obcon,
                                                 oqfin) == PHX_COMPUTE_OK);
    PHX_CHECK(oqfin[0] == 1 && onash[0] == 1 && obcon[0] == 0);
  }

  // H8: master_eq_solve refuses mismatched binomial C(N+S-1, S-1) != L without OOM.
  {
    std::vector<int32_t> counts(20, 0);
    std::vector<double> term(20, 0.0), rcost(20, 0.0), ptrans(400, 0.0);
    std::vector<double> vals(40, 0.0), avals(20, 0.0), ltrans(1, 0.0), lres(1, 0.0);
    std::vector<int32_t> sels(20, 0);
    int32_t st = -1;
    // N=50, S=20 -> C(69, 19) overflows or vastly exceeds L=1; must return immediately!
    const int32_t rc = phx_compute_master_eq_solve(
        1, 20, 1, 1, 50, counts.data(), term.data(), rcost.data(), ptrans.data(), 1e-7, vals.data(),
        avals.data(), sels.data(), ltrans.data(), lres.data(), &st);
    PHX_CHECK(rc == PHX_COMPUTE_INVALID_INPUT || rc == PHX_COMPUTE_INDEX_RANGE_ERROR);
  }

  // H10: chaos_corr_sum rejects unsorted and NaN radii; chaos_rqa works with nullptr matrices.
  {
    const double states[6] = {0.0, 1.0, 0.0, 1.0, 0.0, 1.0};
    const uint8_t svalid[6] = {1, 1, 1, 1, 1, 1};
    const double unsorted_r[2] = {1.0, 0.5};
    const double nan_r[2] = {0.5, nan_v};
    int64_t pcnt[1] = {};
    double csum[2] = {};
    PHX_CHECK(phx_compute_chaos_corr_sum(1, 6, 1, 0, 0, 2, states, svalid, unsorted_r, pcnt,
                                         csum) == PHX_COMPUTE_INVALID_ARGUMENT);
    PHX_CHECK(phx_compute_chaos_corr_sum(1, 6, 1, 0, 0, 2, states, svalid, nan_r, pcnt, csum) ==
              PHX_COMPUTE_NONFINITE_INPUT);

    const double rad[1] = {0.1};
    double scalars[10] = {};
    int32_t dhist[7] = {}, vhist[7] = {}, status[1] = {};
    uint8_t valid[1] = {};
    PHX_CHECK(phx_compute_chaos_rqa(1, 6, 1, 0, 0, 2, 2, states, svalid, rad, nullptr, nullptr,
                                    nullptr, scalars, dhist, vhist, valid,
                                    status) == PHX_COMPUTE_OK);
    PHX_CHECK(valid[0] == 1 && status[0] == 0);
    PHX_CHECK_NEAR(scalars[0], 0.4, 1e-12);
  }

  // H7: cif_expand rejects non-finite inputs cleanly.
  {
    const double sf_bad[3] = {nan_v, 0.0, 0.0};
    const double rot[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const double tr[3] = {0, 0, 0};
    const double cell[9] = {4, 0, 0, 0, 4, 0, 0, 0, 4};
    double out_f[3] = {};
    int64_t out_s[1] = {}, out_o[1] = {}, total = 0, err_site = -1;
    int32_t mult[1] = {};
    PHX_CHECK(phx_compute_cif_expand(1, 1, sf_bad, rot, tr, cell, 1e-3, out_f, out_s, out_o, mult,
                                     &total, &err_site) == PHX_COMPUTE_NONFINITE_INPUT);
  }

  // C8 & L2: hep_pack_events null input checks, non-monotonic offsets, and stable_sort tie order.
  {
    const int64_t ep_bad[2] = {2, 1}, ev_ok[2] = {0, 0};
    int64_t o_pids[2] = {}, o_vids[2] = {};
    int32_t o_pdg[2] = {}, o_rol[2] = {}, o_pst[2] = {}, o_m[4] = {-1, -1, -1, -1};
    int32_t o_pv[2] = {-1, -1}, o_ev[2] = {-1, -1}, o_cf[4] = {}, o_st[1] = {};
    double o_mom[8] = {}, o_rest[2] = {}, o_vp[8] = {};
    uint8_t o_pa[2] = {}, o_va[2] = {}, o_ov[1] = {};
    phx_hep_pack_outputs ho{o_pids, o_pdg, o_rol, o_pst, o_mom,  o_rest, o_pa, o_m,
                            o_pv,   o_ev,  o_cf,  o_vp,  o_vids, o_va,   o_ov, o_st};
    phx_hep_pack_inputs hi_bad{1,       1,       2,       2,       ep_bad,  ev_ok,   nullptr,
                               nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                               nullptr, nullptr, nullptr, nullptr, nullptr};
    PHX_CHECK(phx_compute_hep_pack_events(&hi_bad, &ho) == PHX_COMPUTE_INDEX_RANGE_ERROR);

    const int64_t ep_nonempty[2] = {0, 2};
    phx_hep_pack_inputs hi_null{1,       1,       2,       2,       ep_nonempty, ev_ok,   nullptr,
                                nullptr, nullptr, nullptr, nullptr, nullptr,     nullptr, nullptr,
                                nullptr, nullptr, nullptr, nullptr, nullptr};
    PHX_CHECK(phx_compute_hep_pack_events(&hi_null, &ho) == PHX_COMPUTE_INVALID_ARGUMENT);

    // Equal particle IDs preserve original order via std::stable_sort.
    const int64_t pids_tie[2] = {7, 7};
    const int32_t pdgs_tie[2] = {11, 22}, roles_tie[2] = {0, 0}, pstat_tie[2] = {1, 1};
    const double mom_tie[8] = {1, 0, 0, 0, 2, 0, 0, 0};
    const double rest_tie[2] = {0.0, 0.0};
    const int32_t cf_tie[4] = {0, 0, 0, 0};
    const int64_t pv_tie[2] = {-1, -1}, ev_tie[2] = {-1, -1};
    phx_hep_pack_inputs hi_tie{1,       1,        2,        2,         ep_nonempty,
                               ev_ok,   pids_tie, pdgs_tie, roles_tie, pstat_tie,
                               mom_tie, rest_tie, cf_tie,   pv_tie,    ev_tie,
                               nullptr, nullptr,  nullptr,  nullptr};
    PHX_CHECK(phx_compute_hep_pack_events(&hi_tie, &ho) == PHX_COMPUTE_OK);
    PHX_CHECK(o_pdg[0] == 11 && o_pdg[1] == 22);
  }
}

}  // namespace

int main() {
  test_master_equation();
  test_chaos_rqa_and_corr_sum();
  test_wannier_cif_xyz_hep();
  test_audit_regressions_secondary();
  return phx::compute::test::finish("test_domain_secondary");
}
