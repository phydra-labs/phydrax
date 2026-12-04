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

}  // namespace

int main() {
  test_master_equation();
  test_chaos_rqa_and_corr_sum();
  test_wannier_cif_xyz_hep();
  return phx::compute::test::finish("test_domain_secondary");
}
