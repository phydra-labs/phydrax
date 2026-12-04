//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Sub-Slice 6.4 C++ unit tests: FCI/CASCI dense builder, Knowles-Handy matvec,
// and Davidson eigensolver (real & complex), parallel 3-phonon RTA determinism
// across thread counts, and quantum lattice symmetry group closure / orbit /
// irrep cocycle & Gram-Schmidt.
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <vector>

#include "check.hpp"
#include "phx_domain_cpu.h"

namespace {

void test_fci_real_and_complex() {
  // Minimal 2-orbital H2 model (n_spatial=2, n_alpha=1, n_beta=1 => 4 determinants).
  const double one[4] = {-1.25, 0.0, 0.0, -0.475};
  double two[16] = {};
  two[(0 * 2 + 0) * 4 + (0 * 2 + 0)] = 0.675;
  two[(1 * 2 + 1) * 4 + (1 * 2 + 1)] = 0.698;
  two[(0 * 2 + 0) * 4 + (1 * 2 + 1)] = 0.663;
  two[(1 * 2 + 1) * 4 + (0 * 2 + 0)] = 0.663;
  two[(0 * 2 + 1) * 4 + (1 * 2 + 0)] = 0.181;
  two[(1 * 2 + 0) * 4 + (0 * 2 + 1)] = 0.181;
  two[(0 * 2 + 1) * 4 + (0 * 2 + 1)] = 0.181;
  two[(1 * 2 + 0) * 4 + (1 * 2 + 0)] = 0.181;

  double h_real[16] = {};
  uint64_t dets[4] = {};
  PHX_CHECK(phx_compute_fci_build_hamiltonian(2, 1, 1, 0, 0.715, one, nullptr, two, nullptr, h_real,
                                              nullptr, dets) == PHX_COMPUTE_OK);
  // Check bit layout: (a0=0,b0=0)->0b0101=5, (0,1)->0b1001=9, (1,0)->0b0110=6, (1,1)->0b1010=10.
  PHX_CHECK(dets[0] == 5 && dets[1] == 9 && dets[2] == 6 && dets[3] == 10);

  // Verify matvec agrees with dense H * c to machine precision.
  const double c[4] = {0.7, -0.3, 0.5, -0.4};
  double hc[4] = {};
  PHX_CHECK(phx_compute_fci_matvec(2, 1, 1, 0, 0.715, one, nullptr, two, nullptr, c, nullptr, hc,
                                   nullptr) == PHX_COMPUTE_OK);
  for (int i = 0; i < 4; ++i) {
    double expected = 0.0;
    for (int j = 0; j < 4; ++j)
      expected += h_real[i * 4 + j] * c[j];
    PHX_CHECK_NEAR(hc[i], expected, 1e-13);
  }

  // Test Davidson on larger 6-orbital, (2a, 2b) => 15*15 = 225 determinants (matrix-free path).
  const int32_t m = 6;
  std::vector<double> h1(36, 0.0), h1_im(36, 0.0);
  std::vector<double> g2(36 * 36, 0.0), g2_im(36 * 36, 0.0);
  for (int i = 0; i < m; ++i) {
    h1[static_cast<std::size_t>(i * m + i)] = -1.5 + 0.4 * i;
    if (i + 1 < m) {
      h1[static_cast<std::size_t>(i * m + (i + 1))] = -0.3;
      h1[static_cast<std::size_t>((i + 1) * m + i)] = -0.3;
      h1_im[static_cast<std::size_t>(i * m + (i + 1))] = 0.1;
      h1_im[static_cast<std::size_t>((i + 1) * m + i)] = -0.1;
    }
    g2[static_cast<std::size_t>((i * m + i) * 36 + (i * m + i))] = 0.5;
  }
  double energies[2] = {}, residuals[2] = {};
  std::vector<double> vr(225 * 2), vi(225 * 2);
  uint8_t converged = 0;
  PHX_CHECK(phx_compute_fci_davidson(m, 2, 2, 1, 0.25, h1.data(), h1_im.data(), g2.data(),
                                     g2_im.data(), 2, 1e-10, 80, energies, vr.data(), vi.data(),
                                     residuals, &converged, nullptr) == PHX_COMPUTE_OK);
  PHX_CHECK(converged == 1);
  PHX_CHECK(residuals[0] <= 1e-10 && residuals[1] <= 1e-10);
  PHX_CHECK(energies[0] <= energies[1]);
}

void test_phonon_rta_determinism() {
  // 4-point 1D mesh, 2 branches: check thread-count determinism (parallelism=1 vs 2).
  const int32_t shape[1] = {4};
  const int32_t qidx[4] = {0, 1, 2, 3};
  const double qw[4] = {0.25, 0.25, 0.25, 0.25};
  const double freq[8] = {1.0, 2.0, 1.3, 2.2, 1.5, 2.4, 1.3, 2.2};
  const std::size_t n_vert = 4 * 2 * 4 * 2 * 2;
  std::vector<double> dec_v(n_vert * 2, 0.0);
  std::vector<double> coal_v(n_vert * 2, 0.0);
  for (std::size_t i = 0; i < n_vert; ++i) {
    dec_v[i * 2] = 0.05 * static_cast<double>((i % 7) + 1);
    dec_v[i * 2 + 1] = 0.01 * static_cast<double>(i % 3);
    coal_v[i * 2] = 0.04 * static_cast<double>((i % 5) + 1);
  }

  double dec1[8] = {}, coal1[8] = {}, num1 = 0.0, den1 = 0.0;
  double dec2[8] = {}, coal2[8] = {}, num2 = 0.0, den2 = 0.0;
  PHX_CHECK(phx_compute_phonon_rta_scatter(4, 2, 1, shape, qidx, qw, freq, dec_v.data(),
                                           coal_v.data(), 0.5, 0.15, 1, dec1, coal1, &num1,
                                           &den1) == PHX_COMPUTE_OK);
  PHX_CHECK(phx_compute_phonon_rta_scatter(4, 2, 1, shape, qidx, qw, freq, dec_v.data(),
                                           coal_v.data(), 0.5, 0.15, 2, dec2, coal2, &num2,
                                           &den2) == PHX_COMPUTE_OK);
  for (int i = 0; i < 8; ++i) {
    PHX_CHECK(dec1[i] == dec2[i]);
    PHX_CHECK(coal1[i] == coal2[i]);
    PHX_CHECK(dec1[i] > 0.0);
  }
  PHX_CHECK(num1 == num2 && den1 == den2);
}

void test_lattice_symmetry() {
  // 2-site spin-1/2 (dim=4) with cyclic swap generator (order 2).
  const int32_t coords[8] = {0, 0, 0, 1, 1, 0, 1, 1};
  const int32_t site_perm[2] = {1, 0};
  const int32_t map_off[3] = {0, 2, 4};
  const int32_t lmaps[4] = {0, 1, 0, 1};
  const double lphases[8] = {1, 0, 1, 0, 1, 0, 1, 0};
  int32_t gen_perm[4] = {};
  double gen_phase[8] = {};
  int32_t err = -1;
  PHX_CHECK(phx_compute_lattice_generator_table(4, 2, coords, site_perm, map_off, lmaps, lphases, 0,
                                                nullptr, gen_perm, gen_phase,
                                                &err) == PHX_COMPUTE_OK);
  PHX_CHECK(err == 0);
  PHX_CHECK(gen_perm[0] == 0 && gen_perm[1] == 2 && gen_perm[2] == 1 && gen_perm[3] == 3);

  const double gen_char[2] = {1.0, 0.0};
  int32_t perms[4 * 4] = {};
  double phases[4 * 4 * 2] = {}, chars[4 * 2] = {};
  int32_t wpar[4] = {}, wgen[4] = {}, order = 0;
  PHX_CHECK(phx_compute_lattice_group_closure(4, 1, gen_perm, gen_phase, gen_char, 1e-10, 4, perms,
                                              phases, chars, wpar, wgen, &order,
                                              &err) == PHX_COMPUTE_OK);
  PHX_CHECK(err == 0 && order == 2);

  // Even sector has 3 orbits: {0}, {1,2}, {3}.
  int32_t raw_to_orb[4] = {}, reps[4] = {}, sizes[4] = {}, orb_dim = 0;
  double emb[8] = {};
  PHX_CHECK(phx_compute_lattice_orbit_projector(4, order, perms, phases, chars, 1e-10, 4,
                                                raw_to_orb, emb, reps, sizes, &orb_dim,
                                                &err) == PHX_COMPUTE_OK);
  PHX_CHECK(err == 0 && orb_dim == 3);
  PHX_CHECK(reps[0] == 0 && reps[1] == 1 && reps[2] == 3);
  PHX_CHECK_NEAR(emb[1 * 2], std::sqrt(0.5), 1e-12);
  PHX_CHECK_NEAR(emb[2 * 2], std::sqrt(0.5), 1e-12);

  // Gram-Schmidt positive-real gauge check on rank-1 projector.
  const double proj[8] = {0.5, 0.0, 0.0, 0.5, 0.0, -0.5, 0.5, 0.0};  // 2x2 Hermitian
  double seeds[4] = {};
  int32_t pivots[1] = {}, found = 0;
  PHX_CHECK(phx_compute_lattice_gram_schmidt(2, 1, proj, 1e-10, seeds, pivots, &found) ==
            PHX_COMPUTE_OK);
  PHX_CHECK(found == 1 && pivots[0] == 0);
  PHX_CHECK_NEAR(seeds[0], std::sqrt(0.5), 1e-12);
  PHX_CHECK_NEAR(seeds[1], 0.0, 1e-12);
}

void test_audit_regressions_quantum() {
  // C5: n_spatial == 32 FCI build_hamiltonian, matvec, and determinant bit layout (bit 31 & bit
  // 63).
  {
    const int32_t m = 32;
    const std::size_t m2 = static_cast<std::size_t>(m) * m;
    const std::size_t m4 = m2 * m2;
    std::vector<double> one(m2, 0.0);
    std::vector<double> two(m4, 0.0);
    for (int32_t i = 0; i < m; ++i) {
      one[static_cast<std::size_t>(i * m + i)] = -2.0 + 0.05 * static_cast<double>(i);
    }
    one[0 * m + 31] = -0.25;
    one[31 * m + 0] = -0.25;
    // (32, 1, 0): dim = 32 (alpha bits 0..31, beta = 0).
    std::vector<double> h32(32 * 32, 0.0);
    std::vector<uint64_t> dets32(32, 0);
    PHX_CHECK(phx_compute_fci_build_hamiltonian(32, 1, 0, 0, 0.5, one.data(), nullptr, two.data(),
                                                nullptr, h32.data(), nullptr,
                                                dets32.data()) == PHX_COMPUTE_OK);
    PHX_CHECK(dets32[0] == (uint64_t{1} << 0));
    PHX_CHECK(dets32[31] == (uint64_t{1} << 31));
    // (32, 0, 1): dim = 32 (beta bits 32..63).
    PHX_CHECK(phx_compute_fci_build_hamiltonian(32, 0, 1, 0, 0.5, one.data(), nullptr, two.data(),
                                                nullptr, h32.data(), nullptr,
                                                dets32.data()) == PHX_COMPUTE_OK);
    PHX_CHECK(dets32[31] == (uint64_t{1} << 63));
    // Verify real matvec agrees with dense H * c for n_spatial == 32.
    std::vector<double> c(32, 0.0), hc(32, 0.0);
    c[0] = 0.6;
    c[31] = -0.8;
    PHX_CHECK(phx_compute_fci_matvec(32, 0, 1, 0, 0.5, one.data(), nullptr, two.data(), nullptr,
                                     c.data(), nullptr, hc.data(), nullptr) == PHX_COMPUTE_OK);
    for (std::size_t i = 0; i < 32; ++i) {
      double expected = 0.0;
      for (std::size_t j = 0; j < 32; ++j)
        expected += h32[i * 32 + j] * c[j];
      PHX_CHECK_NEAR(hc[i], expected, 1e-12);
    }

    // H8: Combinatorial overflow (32, 16, 16) refused BEFORE allocating string spaces.
    double dummy_h = 0.0;
    PHX_CHECK(phx_compute_fci_build_hamiltonian(32, 16, 16, 0, 0.0, one.data(), nullptr, two.data(),
                                                nullptr, &dummy_h, nullptr,
                                                nullptr) == PHX_COMPUTE_INDEX_RANGE_ERROR);
  }

  // M6.2 & H9: Real-valued FCI Davidson parity with complex path (zero imag) + tiny 1e-20 scale
  // Jacobi tolerance scaling + non-finite input refusal.
  {
    const int32_t m = 6;
    std::vector<double> h1(36, 0.0), h1_zero(36, 0.0);
    std::vector<double> g2(36 * 36, 0.0), g2_zero(36 * 36, 0.0);
    for (int i = 0; i < m; ++i) {
      h1[static_cast<std::size_t>(i * m + i)] = -1.2 + 0.35 * i;
      if (i + 1 < m) {
        h1[static_cast<std::size_t>(i * m + (i + 1))] = -0.25;
        h1[static_cast<std::size_t>((i + 1) * m + i)] = -0.25;
      }
      g2[static_cast<std::size_t>((i * m + i) * 36 + (i * m + i))] = 0.4;
    }
    double e_real[2] = {}, r_real[2] = {}, e_cplx[2] = {}, r_cplx[2] = {};
    std::vector<double> vr(225 * 2), vc_r(225 * 2), vc_i(225 * 2);
    uint8_t conv_r = 0, conv_c = 0;
    PHX_CHECK(phx_compute_fci_davidson(m, 2, 2, 0, 0.1, h1.data(), nullptr, g2.data(), nullptr, 2,
                                       1e-10, 80, e_real, vr.data(), nullptr, r_real, &conv_r,
                                       nullptr) == PHX_COMPUTE_OK);
    PHX_CHECK(phx_compute_fci_davidson(m, 2, 2, 1, 0.1, h1.data(), h1_zero.data(), g2.data(),
                                       g2_zero.data(), 2, 1e-10, 80, e_cplx, vc_r.data(),
                                       vc_i.data(), r_cplx, &conv_c, nullptr) == PHX_COMPUTE_OK);
    PHX_CHECK(conv_r == 1 && conv_c == 1);
    PHX_CHECK_NEAR(e_real[0], e_cplx[0], 1e-10);
    PHX_CHECK_NEAR(e_real[1], e_cplx[1], 1e-10);

    // H9: Tiny 1e-20 Hamiltonian (dim=4 direct Jacobi path) must still diagonalize accurately.
    const double one_tiny[4] = {0.0, 1.0e-20, 1.0e-20, 0.0};
    const double two_tiny[16] = {};
    double et[1] = {}, rt[1] = {}, vt[4] = {};
    uint8_t conv_t = 0;
    PHX_CHECK(phx_compute_fci_davidson(2, 1, 1, 0, 0.0, one_tiny, nullptr, two_tiny, nullptr, 1,
                                       1e-30, 50, et, vt, nullptr, rt, &conv_t,
                                       nullptr) == PHX_COMPUTE_OK);
    PHX_CHECK(conv_t == 1);
    PHX_CHECK_NEAR(et[0], -2.0e-20, 1e-33);

    // H9: Non-finite integral refused.
    double one_bad[4] = {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0, 0.0};
    PHX_CHECK(phx_compute_fci_davidson(2, 1, 1, 0, 0.0, one_bad, nullptr, two_tiny, nullptr, 1,
                                       1e-10, 10, et, vt, nullptr, rt, &conv_t,
                                       nullptr) == PHX_COMPUTE_NONFINITE_INPUT);
  }

  // C7 & C8: Phonon RTA zero/negative/NaN frequency refusal + OOB atom_triplets refusal.
  {
    const int32_t shape[1] = {2};
    const int32_t qidx[2] = {0, 1};
    const double qw[2] = {0.5, 0.5};
    const double freq_zero[2] = {0.0, 1.0};
    const double freq_neg[2] = {-0.5, 1.0};
    const double freq_nan[2] = {std::numeric_limits<double>::quiet_NaN(), 1.0};
    std::vector<double> vert(2 * 1 * 2 * 1 * 1 * 2, 0.0);
    double dec[2] = {}, coal[2] = {}, num = 0.0, den = 0.0;
    PHX_CHECK(phx_compute_phonon_rta_scatter(2, 1, 1, shape, qidx, qw, freq_zero, vert.data(),
                                             vert.data(), 1.0, 0.1, 1, dec, coal, &num,
                                             &den) == PHX_COMPUTE_RANGE_ERROR);
    PHX_CHECK(phx_compute_phonon_rta_scatter(2, 1, 1, shape, qidx, qw, freq_neg, vert.data(),
                                             vert.data(), 1.0, 0.1, 1, dec, coal, &num,
                                             &den) == PHX_COMPUTE_RANGE_ERROR);
    PHX_CHECK(phx_compute_phonon_rta_scatter(2, 1, 1, shape, qidx, qw, freq_nan, vert.data(),
                                             vert.data(), 1.0, 0.1, 1, dec, coal, &num,
                                             &den) == PHX_COMPUTE_NONFINITE_INPUT);

    // OOB atom_triplets in phonon_ifc3_vertices.
    const double fq[2] = {0.0, 0.5};
    std::vector<double> modes(2 * 1 * 3 * 3 * 2, 0.0);
    const int32_t bad_trip[3] = {0, 1, 0};  // atom_count == 1 -> index 1 is OOB!
    const double trans[2] = {0.0, 0.0};
    const double ifc3[27] = {};
    std::vector<double> odec(2 * 3 * 2 * 3 * 3 * 2, 0.0);
    std::vector<double> ocoal(2 * 3 * 2 * 3 * 3 * 2, 0.0);
    PHX_CHECK(phx_compute_phonon_ifc3_vertices(2, 3, 1, 1, 1, shape, qidx, fq, modes.data(),
                                               bad_trip, trans, ifc3, 1, odec.data(),
                                               ocoal.data()) == PHX_COMPUTE_INDEX_RANGE_ERROR);
  }

  // H1 & C8 & H10: Non-unitary cocycle modulus error + OOB mult_table + NaN phase refusal.
  {
    // Trivial group G={e} (order=1) with non-unitary 1x1 matrix M = [2.0]:
    // prod = M*M = [4.0], tr(prod * M^H) / 1 = 8.0 -> |phase| = 8.0, modulus error = |8 - 1| = 7.0!
    const int32_t mt[1] = {0};
    const double mats[2] = {2.0, 0.0};
    const uint8_t anti[1] = {0};
    double coc[2] = {}, max_res = 0.0, max_mod = 0.0, coc_res = 0.0;
    int32_t err = 0;
    PHX_CHECK(phx_compute_lattice_irrep_cocycle(1, 1, mt, mats, anti, 1, 1e-8, coc, &max_res,
                                                &max_mod, &coc_res, &err) == PHX_COMPUTE_OK);
    PHX_CHECK(err == 4);
    PHX_CHECK_NEAR(max_mod, 7.0, 1e-12);

    // OOB mult_table rejected.
    const int32_t bad_mt[1] = {5};
    PHX_CHECK(phx_compute_lattice_irrep_cocycle(1, 1, bad_mt, mats, anti, 1, 1e-8, coc, &max_res,
                                                &max_mod, &coc_res,
                                                &err) == PHX_COMPUTE_INDEX_RANGE_ERROR);

    // H10: NaN phase in generator_table must fail closed with err == 3 (not unitary).
    const int32_t coords[2] = {0, 1};
    const int32_t sp[1] = {0};
    const int32_t off[2] = {0, 2};
    const int32_t lmap[2] = {0, 1};
    const double lph_nan[4] = {std::numeric_limits<double>::quiet_NaN(), 0.0, 1.0, 0.0};
    int32_t out_p[2] = {};
    double out_ph[4] = {};
    PHX_CHECK(phx_compute_lattice_generator_table(2, 1, coords, sp, off, lmap, lph_nan, 0, nullptr,
                                                  out_p, out_ph, &err) == PHX_COMPUTE_OK);
    PHX_CHECK(err == 3);
  }
}

}  // namespace

int main() {
  test_fci_real_and_complex();
  test_phonon_rta_determinism();
  test_lattice_symmetry();
  test_audit_regressions_quantum();
  return phx::compute::test::finish("test_domain_quantum");
}
