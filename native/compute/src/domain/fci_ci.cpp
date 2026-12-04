//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Sub-Slice 6.4: Knowles-Handy / Slater-Condon alpha/beta-string FCI/CASCI
// Hamiltonian builder, matrix-free H|c>, and Davidson eigensolver (real & complex).
#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "base/blas_dispatch.hpp"
#include "base/capi_guard.hpp"
#include "base/flat_hash.hpp"
#include "phx_domain_cpu.h"

namespace {

using C128 = std::complex<double>;
using phx::compute::addressable;
using phx::compute::FlatHashMap;
using phx::compute::guarded;

struct SingleEx {
  int32_t target;
  int16_t p;  // creation orbital
  int16_t r;  // annihilation orbital
  int8_t phase;
};

struct StringSpace {
  int32_t n_orb = 0;
  int32_t n_elec = 0;
  std::vector<uint32_t> bits;
  FlatHashMap<uint32_t, int32_t> index_of;
  std::vector<std::vector<SingleEx>> excitations;
};

void generate_combinations(int32_t n_orb, int32_t n_elec, int32_t start, int32_t left,
                           uint32_t cur_bits, std::vector<uint32_t>& out) {
  if (left == 0) {
    out.push_back(cur_bits);
    return;
  }
  for (int32_t i = start; i <= n_orb - left; ++i) {
    generate_combinations(n_orb, n_elec, i + 1, left - 1, cur_bits | (uint32_t{1} << i), out);
  }
}

StringSpace build_string_space(int32_t n_orb, int32_t n_elec) {
  StringSpace sp;
  sp.n_orb = n_orb;
  sp.n_elec = n_elec;
  generate_combinations(n_orb, n_elec, 0, n_elec, 0u, sp.bits);
  for (std::size_t idx = 0; idx < sp.bits.size(); ++idx) {
    sp.index_of.emplace(sp.bits[idx], static_cast<int32_t>(idx));
  }
  sp.excitations.resize(sp.bits.size());
  for (std::size_t idx = 0; idx < sp.bits.size(); ++idx) {
    const uint32_t det = sp.bits[idx];
    auto& list = sp.excitations[idx];
    for (int32_t r = 0; r < n_orb; ++r) {
      const uint32_t mask_r = uint32_t{1} << r;
      if ((det & mask_r) == 0u) continue;
      const int8_t phase_r = (std::popcount(det & (mask_r - 1u)) & 1) ? int8_t{-1} : int8_t{1};
      const uint32_t state_r = det ^ mask_r;
      for (int32_t p = 0; p < n_orb; ++p) {
        const uint32_t mask_p = uint32_t{1} << p;
        if ((state_r & mask_p) != 0u) continue;
        const int8_t phase_p =
            (std::popcount(state_r & (mask_p - 1u)) & 1) ? int8_t{-1} : int8_t{1};
        const uint32_t state_p = state_r | mask_p;
        auto it = sp.index_of.find(state_p);
        if (it != sp.index_of.end()) {
          list.push_back({it->second, static_cast<int16_t>(p), static_cast<int16_t>(r),
                          static_cast<int8_t>(phase_r * phase_p)});
        }
      }
    }
  }
  return sp;
}

struct PreparedIntegrals {
  int32_t m = 0;
  double core = 0.0;
  bool is_complex = false;
  // Symmetrized V(p, r, q, s) stored as ((p*m + r) * m*m + (q*m + s)), size m^4.
  std::vector<C128> v2;
  // Modified 1-body h1_eff(p, s) = h_eff(p, s) - 0.5 * sum_q V(p, q, q, s), size m^2.
  std::vector<C128> h1_eff;
  // Hermitianized 1-body h_eff(p, q), size m^2 (used for exact diagonals).
  std::vector<C128> h1;
};

PreparedIntegrals prepare_integrals(int32_t m, bool is_complex, double core, const double* one_r,
                                    const double* one_i, const double* two_r, const double* two_i) {
  PreparedIntegrals prep;
  prep.m = m;
  prep.core = core;
  prep.is_complex = is_complex;
  const std::size_t mu = static_cast<std::size_t>(m);
  const std::size_t m2 = mu * mu;
  prep.h1.assign(m2, C128(0.0, 0.0));
  prep.h1_eff.assign(m2, C128(0.0, 0.0));
  prep.v2.assign(m2 * m2, C128(0.0, 0.0));

  auto load_one = [&](std::size_t p, std::size_t q) -> C128 {
    const std::size_t idx = p * mu + q;
    return is_complex ? C128(one_r[idx], one_i[idx]) : C128(one_r[idx], 0.0);
  };
  auto load_two = [&](std::size_t p, std::size_t r, std::size_t q, std::size_t s) -> C128 {
    const std::size_t idx = ((p * mu + r) * mu + q) * mu + s;
    return is_complex ? C128(two_r[idx], two_i[idx]) : C128(two_r[idx], 0.0);
  };

  for (std::size_t p = 0; p < mu; ++p) {
    for (std::size_t q = 0; q < mu; ++q) {
      prep.h1[p * mu + q] = 0.5 * (load_one(p, q) + std::conj(load_one(q, p)));
    }
  }
  for (std::size_t p = 0; p < mu; ++p) {
    for (std::size_t r = 0; r < mu; ++r) {
      const std::size_t pr = p * mu + r;
      for (std::size_t q = 0; q < mu; ++q) {
        for (std::size_t s = 0; s < mu; ++s) {
          const std::size_t qs = q * mu + s;
          prep.v2[pr * m2 + qs] =
              0.25 * (load_two(p, r, q, s) + load_two(q, s, p, r) +
                      std::conj(load_two(r, p, s, q)) + std::conj(load_two(s, q, r, p)));
        }
      }
    }
  }
  for (std::size_t p = 0; p < mu; ++p) {
    for (std::size_t s = 0; s < mu; ++s) {
      C128 corr(0.0, 0.0);
      for (std::size_t q = 0; q < mu; ++q) {
        corr += prep.v2[(p * mu + q) * m2 + (q * mu + s)];
      }
      prep.h1_eff[p * mu + s] = prep.h1[p * mu + s] - 0.5 * corr;
    }
  }
  return prep;
}

// Sparse same-spin Hamiltonian H_spin on one string space:
// H_spin = sum_{p,s} h1_eff(p,s) E_{ps} + 0.5 * sum_{p,r,q,s} V(p,r,q,s) E_{pr} E_{qs}.
struct SpinHamiltonian {
  std::vector<std::vector<std::pair<int32_t, C128>>> cols;  // cols[j] = list of (row i, val H_ij)
};

SpinHamiltonian build_spin_hamiltonian(const StringSpace& sp, const PreparedIntegrals& prep) {
  SpinHamiltonian sh;
  const std::size_t n = sp.bits.size();
  const std::size_t mu = static_cast<std::size_t>(prep.m);
  const std::size_t m2 = mu * mu;
  sh.cols.resize(n);
  FlatHashMap<int32_t, C128> accum;

  for (std::size_t j = 0; j < n; ++j) {
    accum.clear();
    for (const auto& ex1 : sp.excitations[j]) {
      const std::size_t qs = static_cast<std::size_t>(ex1.p) * mu + static_cast<std::size_t>(ex1.r);
      const double ph1 = static_cast<double>(ex1.phase);
      accum[ex1.target] += ph1 * prep.h1_eff[qs];
      for (const auto& ex2 : sp.excitations[static_cast<std::size_t>(ex1.target)]) {
        const std::size_t pr =
            static_cast<std::size_t>(ex2.p) * mu + static_cast<std::size_t>(ex2.r);
        const double ph2 = ph1 * static_cast<double>(ex2.phase);
        accum[ex2.target] += (0.5 * ph2) * prep.v2[pr * m2 + qs];
      }
    }
    auto& col = sh.cols[j];
    col.reserve(accum.size());
    for (const auto& [row, val] : accum) {
      if (std::abs(val) > 0.0) {
        col.emplace_back(row, val);
      }
    }
    std::sort(col.begin(), col.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
  }
  return sh;
}

void compute_diagonals(const StringSpace& alpha, const StringSpace& beta,
                       const PreparedIntegrals& prep, std::vector<double>& diag) {
  const std::size_t na = alpha.bits.size();
  const std::size_t nb = beta.bits.size();
  const std::size_t mu = static_cast<std::size_t>(prep.m);
  const std::size_t m2 = mu * mu;
  diag.assign(na * nb, 0.0);

  // Precompute occupied orbital lists and pure-spin diagonals.
  std::vector<std::vector<std::size_t>> occ_a(na);
  std::vector<double> diag_a(na, 0.0);
  for (std::size_t a = 0; a < na; ++a) {
    uint32_t bits = alpha.bits[a];
    while (bits != 0u) {
      const std::size_t orb = static_cast<std::size_t>(std::countr_zero(bits));
      occ_a[a].push_back(orb);
      bits &= (bits - 1u);
    }
    double e = 0.0;
    for (std::size_t i : occ_a[a]) {
      e += prep.h1[i * mu + i].real();
      for (std::size_t j : occ_a[a]) {
        e += 0.5 * (prep.v2[(i * mu + i) * m2 + (j * mu + j)].real() -
                    prep.v2[(i * mu + j) * m2 + (j * mu + i)].real());
      }
    }
    diag_a[a] = e;
  }

  std::vector<std::vector<std::size_t>> occ_b(nb);
  std::vector<double> diag_b(nb, 0.0);
  for (std::size_t b = 0; b < nb; ++b) {
    uint32_t bits = beta.bits[b];
    while (bits != 0u) {
      const std::size_t orb = static_cast<std::size_t>(std::countr_zero(bits));
      occ_b[b].push_back(orb);
      bits &= (bits - 1u);
    }
    double e = 0.0;
    for (std::size_t i : occ_b[b]) {
      e += prep.h1[i * mu + i].real();
      for (std::size_t j : occ_b[b]) {
        e += 0.5 * (prep.v2[(i * mu + i) * m2 + (j * mu + j)].real() -
                    prep.v2[(i * mu + j) * m2 + (j * mu + i)].real());
      }
    }
    diag_b[b] = e;
  }

  for (std::size_t a = 0; a < na; ++a) {
    for (std::size_t b = 0; b < nb; ++b) {
      double e = prep.core + diag_a[a] + diag_b[b];
      for (std::size_t i : occ_a[a]) {
        for (std::size_t j : occ_b[b]) {
          e += prep.v2[(i * mu + i) * m2 + (j * mu + j)].real();
        }
      }
      diag[a * nb + b] = e;
    }
  }
}

void fci_matvec_core(const StringSpace& alpha, const StringSpace& beta,
                     const SpinHamiltonian& h_alpha, const SpinHamiltonian& h_beta,
                     const PreparedIntegrals& prep, const C128* c, C128* hc) {
  const std::size_t na = alpha.bits.size();
  const std::size_t nb = beta.bits.size();
  const std::size_t dim = na * nb;
  const std::size_t mu = static_cast<std::size_t>(prep.m);
  const std::size_t m2 = mu * mu;

  // Core energy term.
  for (std::size_t idx = 0; idx < dim; ++idx) {
    hc[idx] = prep.core * c[idx];
  }

  // Pure alpha term: HC[ka, b] += sum_ja H_alpha[ka, ja] * C[ja, b].
  for (std::size_t ja = 0; ja < na; ++ja) {
    const C128* c_row = c + ja * nb;
    for (const auto& [ka, val] : h_alpha.cols[ja]) {
      C128* hc_row = hc + static_cast<std::size_t>(ka) * nb;
      for (std::size_t b = 0; b < nb; ++b) {
        hc_row[b] += val * c_row[b];
      }
    }
  }

  // Pure beta term: HC[a, kb] += sum_jb H_beta[kb, jb] * C[a, jb].
  for (std::size_t a = 0; a < na; ++a) {
    const C128* c_row = c + a * nb;
    C128* hc_row = hc + a * nb;
    for (std::size_t jb = 0; jb < nb; ++jb) {
      const C128 cij = c_row[jb];
      if (cij == C128(0.0, 0.0)) continue;
      for (const auto& [kb, val] : h_beta.cols[jb]) {
        hc_row[static_cast<std::size_t>(kb)] += val * cij;
      }
    }
  }

  // Alpha-beta two-body term via Knowles-Handy factorization:
  // HC[ka, kb] += sum_{pr, qs} <ka|E^a_{pr}|ia> <kb|E^b_{qs}|ib> V[pr, qs] C[ia, ib].
  // Note <kb|E^b_{qs}|ib> == <ib|E^b_{sq}|kb>.
  std::vector<C128> d_buf;
  std::vector<C128> v_sub;
  std::vector<C128> f_buf(na * m2);

  for (std::size_t kb = 0; kb < nb; ++kb) {
    const auto& ex_b = beta.excitations[kb];
    const std::size_t lb = ex_b.size();
    if (lb == 0) continue;

    // Column-major layouts for BLAS GEMM:
    // D is (na x lb) col-major, V_sub is (lb x m2) col-major -> F = D * V_sub is (na x m2)
    // col-major.
    d_buf.resize(na * lb);
    v_sub.resize(lb * m2);
    for (std::size_t e = 0; e < lb; ++e) {
      const std::size_t ib = static_cast<std::size_t>(ex_b[e].target);
      const double ph_b = static_cast<double>(ex_b[e].phase);
      // ex_b[e] represents E^b_{p_e, r_e} |kb> = ph_b |ib>, so <kb|E^b_{r_e, p_e}|ib> = ph_b.
      // Thus q = r_e, s = p_e!
      const std::size_t q = static_cast<std::size_t>(ex_b[e].r);
      const std::size_t s = static_cast<std::size_t>(ex_b[e].p);
      const std::size_t qs = q * mu + s;
      C128* d_col = d_buf.data() + e * na;
      for (std::size_t ia = 0; ia < na; ++ia) {
        d_col[ia] = ph_b * c[ia * nb + ib];
      }
      for (std::size_t pr = 0; pr < m2; ++pr) {
        v_sub[pr * lb + e] = prep.v2[pr * m2 + qs];
      }
    }

    phx::compute::blas::gemm('N', 'N', static_cast<int32_t>(na), static_cast<int32_t>(m2),
                             static_cast<int32_t>(lb), C128(1.0, 0.0), d_buf.data(),
                             static_cast<int32_t>(na), v_sub.data(), static_cast<int32_t>(lb),
                             C128(0.0, 0.0), f_buf.data(), static_cast<int32_t>(na));

    for (std::size_t ia = 0; ia < na; ++ia) {
      for (const auto& ex_a : alpha.excitations[ia]) {
        const std::size_t pr =
            static_cast<std::size_t>(ex_a.p) * mu + static_cast<std::size_t>(ex_a.r);
        const std::size_t ka = static_cast<std::size_t>(ex_a.target);
        hc[ka * nb + kb] += static_cast<double>(ex_a.phase) * f_buf[pr * na + ia];
      }
    }
  }
}

// ============================================================================
// Pure-C++ Hermitian Jacobi eigensolver for small subspace matrices (m x m)
// ============================================================================

void hermitian_jacobi_eigh(std::size_t n, std::vector<C128>& a, std::vector<double>& evals,
                           std::vector<C128>& evecs) {
  evals.assign(n, 0.0);
  evecs.assign(n * n, C128(0.0, 0.0));
  for (std::size_t i = 0; i < n; ++i)
    evecs[i * n + i] = C128(1.0, 0.0);
  if (n == 0) return;
  if (n == 1) {
    evals[0] = a[0].real();
    return;
  }

  constexpr int kMaxSweeps = 100;
  for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
    double off_norm = 0.0;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = p + 1; q < n; ++q) {
        off_norm += std::norm(a[p * n + q]);
      }
    }
    if (std::sqrt(off_norm) <= 1.0e-15 * static_cast<double>(n)) break;

    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = p + 1; q < n; ++q) {
        const C128 apq = a[p * n + q];
        const double mag = std::abs(apq);
        if (mag <= 1.0e-16) continue;
        const C128 phase = apq / mag;  // apq = phase * mag, |phase| = 1
        const double app = a[p * n + p].real();
        const double aqq = a[q * n + q].real();
        const double tau = (aqq - app) / (2.0 * mag);
        const double t = (tau >= 0.0) ? (1.0 / (tau + std::hypot(1.0, tau)))
                                      : (-1.0 / (-tau + std::hypot(1.0, tau)));
        const double c = 1.0 / std::hypot(1.0, t);
        const double s = t * c;
        const C128 s_pos = s * phase;
        const C128 s_neg = s * std::conj(phase);

        // Update rows/cols of Hermitian A under similarity U^H A U.
        a[p * n + p] = C128(app - t * mag, 0.0);
        a[q * n + q] = C128(aqq + t * mag, 0.0);
        a[p * n + q] = C128(0.0, 0.0);
        a[q * n + p] = C128(0.0, 0.0);

        for (std::size_t r = 0; r < n; ++r) {
          if (r == p || r == q) continue;
          const C128 arp = a[r * n + p];
          const C128 arq = a[r * n + q];
          const C128 new_rp = c * arp - s_neg * arq;
          const C128 new_rq = s_pos * arp + c * arq;
          a[r * n + p] = new_rp;
          a[p * n + r] = std::conj(new_rp);
          a[r * n + q] = new_rq;
          a[q * n + r] = std::conj(new_rq);
        }
        // Accumulate eigenvectors (columns of evecs).
        for (std::size_t r = 0; r < n; ++r) {
          const C128 vrp = evecs[r * n + p];
          const C128 vrq = evecs[r * n + q];
          evecs[r * n + p] = c * vrp - s_neg * vrq;
          evecs[r * n + q] = s_pos * vrp + c * vrq;
        }
      }
    }
  }

  // Sort eigenpairs ascending by real eigenvalue.
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](std::size_t i, std::size_t j) {
    return a[i * n + i].real() < a[j * n + j].real();
  });
  std::vector<C128> sorted_vecs(n * n);
  for (std::size_t k = 0; k < n; ++k) {
    const std::size_t src = order[k];
    evals[k] = a[src * n + src].real();
    for (std::size_t r = 0; r < n; ++r) {
      sorted_vecs[r * n + k] = evecs[r * n + src];
    }
  }
  evecs.swap(sorted_vecs);
}

bool validate_fci_args(int32_t n_spatial, int32_t n_alpha, int32_t n_beta, int32_t is_complex,
                       const double* one_r, const double* one_i, const double* two_r,
                       const double* two_i) noexcept {
  if (n_spatial <= 0 || n_spatial > 31 || n_alpha < 0 || n_beta < 0 || n_alpha > n_spatial ||
      n_beta > n_spatial) {
    return false;
  }
  if (one_r == nullptr || two_r == nullptr) return false;
  if (is_complex != 0 && (one_i == nullptr || two_i == nullptr)) return false;
  return true;
}

}  // namespace

extern "C" {

PHX_COMPUTE_API int32_t phx_compute_fci_build_hamiltonian(
    int32_t n_spatial, int32_t n_alpha, int32_t n_beta, int32_t is_complex, double core_energy,
    const double* one_real, const double* one_imag, const double* two_real, const double* two_imag,
    double* out_h_real, double* out_h_imag, uint64_t* out_det_bits) {
  return guarded([&]() -> int32_t {
    if (!validate_fci_args(n_spatial, n_alpha, n_beta, is_complex, one_real, one_imag, two_real,
                           two_imag) ||
        out_h_real == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    const bool cplx = is_complex != 0;
    if (cplx && out_h_imag == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;

    const StringSpace alpha = build_string_space(n_spatial, n_alpha);
    const StringSpace beta = build_string_space(n_spatial, n_beta);
    const std::size_t na = alpha.bits.size();
    const std::size_t nb = beta.bits.size();
    const std::size_t dim = na * nb;
    if (!addressable(static_cast<int64_t>(dim), static_cast<int64_t>(dim), sizeof(double))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }

    if (out_det_bits != nullptr) {
      for (std::size_t a = 0; a < na; ++a) {
        const uint64_t ab = static_cast<uint64_t>(alpha.bits[a]);
        for (std::size_t b = 0; b < nb; ++b) {
          out_det_bits[a * nb + b] = ab | (static_cast<uint64_t>(beta.bits[b]) << n_spatial);
        }
      }
    }

    const PreparedIntegrals prep =
        prepare_integrals(n_spatial, cplx, core_energy, one_real, one_imag, two_real, two_imag);
    const SpinHamiltonian h_alpha = build_spin_hamiltonian(alpha, prep);
    const SpinHamiltonian h_beta = build_spin_hamiltonian(beta, prep);

    std::fill(out_h_real, out_h_real + dim * dim, 0.0);
    if (cplx) std::fill(out_h_imag, out_h_imag + dim * dim, 0.0);

    auto add_entry = [&](std::size_t row, std::size_t col, C128 val) {
      out_h_real[row * dim + col] += val.real();
      if (cplx) out_h_imag[row * dim + col] += val.imag();
    };

    const std::size_t mu = static_cast<std::size_t>(n_spatial);
    const std::size_t m2 = mu * mu;

    // Core diagonal.
    for (std::size_t i = 0; i < dim; ++i) {
      out_h_real[i * dim + i] += core_energy;
    }
    // Pure alpha terms.
    for (std::size_t ja = 0; ja < na; ++ja) {
      for (const auto& [ka, val] : h_alpha.cols[ja]) {
        const std::size_t kau = static_cast<std::size_t>(ka);
        for (std::size_t b = 0; b < nb; ++b) {
          add_entry(kau * nb + b, ja * nb + b, val);
        }
      }
    }
    // Pure beta terms.
    for (std::size_t jb = 0; jb < nb; ++jb) {
      for (const auto& [kb, val] : h_beta.cols[jb]) {
        const std::size_t kbu = static_cast<std::size_t>(kb);
        for (std::size_t a = 0; a < na; ++a) {
          add_entry(a * nb + kbu, a * nb + jb, val);
        }
      }
    }
    // Alpha-beta two-body terms.
    for (std::size_t ja = 0; ja < na; ++ja) {
      for (const auto& ex_a : alpha.excitations[ja]) {
        const std::size_t pr =
            static_cast<std::size_t>(ex_a.p) * mu + static_cast<std::size_t>(ex_a.r);
        const std::size_t ka = static_cast<std::size_t>(ex_a.target);
        const double ph_a = static_cast<double>(ex_a.phase);
        for (std::size_t jb = 0; jb < nb; ++jb) {
          for (const auto& ex_b : beta.excitations[jb]) {
            const std::size_t qs =
                static_cast<std::size_t>(ex_b.p) * mu + static_cast<std::size_t>(ex_b.r);
            const std::size_t kb = static_cast<std::size_t>(ex_b.target);
            const C128 val = (ph_a * static_cast<double>(ex_b.phase)) * prep.v2[pr * m2 + qs];
            add_entry(ka * nb + kb, ja * nb + jb, val);
          }
        }
      }
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_fci_matvec(int32_t n_spatial, int32_t n_alpha, int32_t n_beta,
                                               int32_t is_complex, double core_energy,
                                               const double* one_real, const double* one_imag,
                                               const double* two_real, const double* two_imag,
                                               const double* c_real, const double* c_imag,
                                               double* out_hc_real, double* out_hc_imag) {
  return guarded([&]() -> int32_t {
    if (!validate_fci_args(n_spatial, n_alpha, n_beta, is_complex, one_real, one_imag, two_real,
                           two_imag) ||
        c_real == nullptr || out_hc_real == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    const bool cplx = is_complex != 0;
    if (cplx && (c_imag == nullptr || out_hc_imag == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }

    const StringSpace alpha = build_string_space(n_spatial, n_alpha);
    const StringSpace beta = build_string_space(n_spatial, n_beta);
    const std::size_t dim = alpha.bits.size() * beta.bits.size();

    const PreparedIntegrals prep =
        prepare_integrals(n_spatial, cplx, core_energy, one_real, one_imag, two_real, two_imag);
    const SpinHamiltonian h_alpha = build_spin_hamiltonian(alpha, prep);
    const SpinHamiltonian h_beta = build_spin_hamiltonian(beta, prep);

    std::vector<C128> c_vec(dim);
    std::vector<C128> hc_vec(dim, C128(0.0, 0.0));
    for (std::size_t i = 0; i < dim; ++i) {
      c_vec[i] = cplx ? C128(c_real[i], c_imag[i]) : C128(c_real[i], 0.0);
    }
    fci_matvec_core(alpha, beta, h_alpha, h_beta, prep, c_vec.data(), hc_vec.data());
    for (std::size_t i = 0; i < dim; ++i) {
      out_hc_real[i] = hc_vec[i].real();
      if (cplx) out_hc_imag[i] = hc_vec[i].imag();
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_fci_davidson(
    int32_t n_spatial, int32_t n_alpha, int32_t n_beta, int32_t is_complex, double core_energy,
    const double* one_real, const double* one_imag, const double* two_real, const double* two_imag,
    int32_t root_count, double residual_tolerance, int32_t max_iterations, double* out_energies,
    double* out_vecs_real, double* out_vecs_imag, double* out_residuals, uint8_t* out_converged,
    uint64_t* out_det_bits) {
  return guarded([&]() -> int32_t {
    if (!validate_fci_args(n_spatial, n_alpha, n_beta, is_complex, one_real, one_imag, two_real,
                           two_imag) ||
        root_count <= 0 || !std::isfinite(residual_tolerance) || residual_tolerance <= 0.0 ||
        max_iterations <= 0 || out_energies == nullptr || out_vecs_real == nullptr ||
        out_residuals == nullptr || out_converged == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    const bool cplx = is_complex != 0;
    if (cplx && out_vecs_imag == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;

    const StringSpace alpha = build_string_space(n_spatial, n_alpha);
    const StringSpace beta = build_string_space(n_spatial, n_beta);
    const std::size_t na = alpha.bits.size();
    const std::size_t nb = beta.bits.size();
    const std::size_t dim = na * nb;
    const std::size_t n_roots = static_cast<std::size_t>(root_count);
    if (n_roots > dim) return PHX_COMPUTE_INVALID_ARGUMENT;

    if (out_det_bits != nullptr) {
      for (std::size_t a = 0; a < na; ++a) {
        const uint64_t ab = static_cast<uint64_t>(alpha.bits[a]);
        for (std::size_t b = 0; b < nb; ++b) {
          out_det_bits[a * nb + b] = ab | (static_cast<uint64_t>(beta.bits[b]) << n_spatial);
        }
      }
    }

    const PreparedIntegrals prep =
        prepare_integrals(n_spatial, cplx, core_energy, one_real, one_imag, two_real, two_imag);
    const SpinHamiltonian h_alpha = build_spin_hamiltonian(alpha, prep);
    const SpinHamiltonian h_beta = build_spin_hamiltonian(beta, prep);

    std::vector<double> diag;
    compute_diagonals(alpha, beta, prep, diag);

    // Direct exact diagonalization for small determinant spaces.
    if (dim <= 64) {
      std::vector<double> hr(dim * dim, 0.0);
      std::vector<double> hi(cplx ? dim * dim : 0, 0.0);
      const int32_t st = phx_compute_fci_build_hamiltonian(
          n_spatial, n_alpha, n_beta, is_complex, core_energy, one_real, one_imag, two_real,
          two_imag, hr.data(), cplx ? hi.data() : nullptr, nullptr);
      if (st != PHX_COMPUTE_OK) return st;
      std::vector<C128> hmat(dim * dim);
      for (std::size_t i = 0; i < dim * dim; ++i) {
        hmat[i] = cplx ? C128(hr[i], hi[i]) : C128(hr[i], 0.0);
      }
      std::vector<C128> hcopy = hmat;
      std::vector<double> evals;
      std::vector<C128> evecs;
      hermitian_jacobi_eigh(dim, hcopy, evals, evecs);
      bool all_ok = true;
      for (std::size_t k = 0; k < n_roots; ++k) {
        out_energies[k] = evals[k];
        double r2 = 0.0;
        for (std::size_t i = 0; i < dim; ++i) {
          C128 hv(0.0, 0.0);
          for (std::size_t j = 0; j < dim; ++j) {
            hv += hmat[i * dim + j] * evecs[j * dim + k];
          }
          const C128 diff = hv - evals[k] * evecs[i * dim + k];
          r2 += std::norm(diff);
          out_vecs_real[i * n_roots + k] = evecs[i * dim + k].real();
          if (cplx) out_vecs_imag[i * n_roots + k] = evecs[i * dim + k].imag();
        }
        out_residuals[k] = std::sqrt(r2);
        if (!(out_residuals[k] <= residual_tolerance)) all_ok = false;
      }
      *out_converged = all_ok ? uint8_t{1} : uint8_t{0};
      return PHX_COMPUTE_OK;
    }

    // Matrix-free Davidson-Liu solver with diagonal preconditioning and subspace restart.
    const std::size_t init_sub = std::min(dim, std::max(n_roots + 4, 2 * n_roots));
    const std::size_t max_sub = std::min(dim, std::max<std::size_t>(64, 8 * n_roots));

    std::vector<std::size_t> diag_order(dim);
    std::iota(diag_order.begin(), diag_order.end(), 0);
    std::sort(diag_order.begin(), diag_order.end(),
              [&](std::size_t a, std::size_t b) { return diag[a] < diag[b]; });

    std::vector<std::vector<C128>> v_basis;
    std::vector<std::vector<C128>> hv_basis;
    v_basis.reserve(max_sub);
    hv_basis.reserve(max_sub);

    for (std::size_t k = 0; k < init_sub; ++k) {
      std::vector<C128> vec(dim, C128(0.0, 0.0));
      vec[diag_order[k]] = C128(1.0, 0.0);
      std::vector<C128> hvec(dim, C128(0.0, 0.0));
      fci_matvec_core(alpha, beta, h_alpha, h_beta, prep, vec.data(), hvec.data());
      v_basis.push_back(std::move(vec));
      hv_basis.push_back(std::move(hvec));
    }

    std::vector<double> ritz_vals(n_roots, 0.0);
    std::vector<std::vector<C128>> ritz_vecs(n_roots, std::vector<C128>(dim, C128(0.0, 0.0)));
    std::vector<double> res_norms(n_roots, std::numeric_limits<double>::infinity());
    bool converged = false;

    for (int32_t iter = 0; iter < max_iterations; ++iter) {
      const std::size_t m = v_basis.size();
      std::vector<C128> h_sub(m * m, C128(0.0, 0.0));
      for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = i; j < m; ++j) {
          C128 dot(0.0, 0.0);
          for (std::size_t r = 0; r < dim; ++r) {
            dot += std::conj(v_basis[i][r]) * hv_basis[j][r];
          }
          h_sub[i * m + j] = dot;
          h_sub[j * m + i] = std::conj(dot);
        }
        h_sub[i * m + i] = C128(h_sub[i * m + i].real(), 0.0);
      }

      std::vector<double> evals;
      std::vector<C128> evecs;
      hermitian_jacobi_eigh(m, h_sub, evals, evecs);

      bool all_ok = true;
      std::vector<std::vector<C128>> new_vecs;
      for (std::size_t k = 0; k < n_roots; ++k) {
        ritz_vals[k] = evals[k];
        std::fill(ritz_vecs[k].begin(), ritz_vecs[k].end(), C128(0.0, 0.0));
        std::vector<C128> res(dim, C128(0.0, 0.0));
        for (std::size_t j = 0; j < m; ++j) {
          const C128 coeff = evecs[j * m + k];
          for (std::size_t r = 0; r < dim; ++r) {
            ritz_vecs[k][r] += coeff * v_basis[j][r];
            res[r] += coeff * hv_basis[j][r];
          }
        }
        double r2 = 0.0;
        for (std::size_t r = 0; r < dim; ++r) {
          res[r] -= evals[k] * ritz_vecs[k][r];
          r2 += std::norm(res[r]);
        }
        res_norms[k] = std::sqrt(r2);
        if (!(res_norms[k] <= residual_tolerance)) {
          all_ok = false;
          // Diagonal preconditioning.
          std::vector<C128> tvec(dim);
          for (std::size_t r = 0; r < dim; ++r) {
            double denom = diag[r] - evals[k];
            if (std::abs(denom) < 1.0e-6) {
              denom = (denom >= 0.0) ? 1.0e-6 : -1.0e-6;
            }
            tvec[r] = res[r] / denom;
          }
          new_vecs.push_back(std::move(tvec));
        }
      }

      if (all_ok) {
        converged = true;
        break;
      }

      // Collapse subspace if full before adding corrections.
      if (v_basis.size() + new_vecs.size() > max_sub) {
        const std::size_t keep = std::min(m, std::max(2 * n_roots, n_roots + 2));
        std::vector<std::vector<C128>> next_v(keep, std::vector<C128>(dim, C128(0.0, 0.0)));
        std::vector<std::vector<C128>> next_hv(keep, std::vector<C128>(dim, C128(0.0, 0.0)));
        for (std::size_t k = 0; k < keep; ++k) {
          for (std::size_t j = 0; j < m; ++j) {
            const C128 coeff = evecs[j * m + k];
            for (std::size_t r = 0; r < dim; ++r) {
              next_v[k][r] += coeff * v_basis[j][r];
              next_hv[k][r] += coeff * hv_basis[j][r];
            }
          }
        }
        v_basis.swap(next_v);
        hv_basis.swap(next_hv);
      }

      // Twice modified Gram-Schmidt against current basis.
      std::size_t added = 0;
      for (auto& cand : new_vecs) {
        for (int pass = 0; pass < 2; ++pass) {
          for (const auto& bv : v_basis) {
            C128 dot(0.0, 0.0);
            for (std::size_t r = 0; r < dim; ++r)
              dot += std::conj(bv[r]) * cand[r];
            for (std::size_t r = 0; r < dim; ++r)
              cand[r] -= dot * bv[r];
          }
        }
        double nrm2 = 0.0;
        for (std::size_t r = 0; r < dim; ++r)
          nrm2 += std::norm(cand[r]);
        const double nrm = std::sqrt(nrm2);
        if (nrm > 1.0e-12) {
          for (std::size_t r = 0; r < dim; ++r)
            cand[r] /= nrm;
          std::vector<C128> hcand(dim, C128(0.0, 0.0));
          fci_matvec_core(alpha, beta, h_alpha, h_beta, prep, cand.data(), hcand.data());
          v_basis.push_back(std::move(cand));
          hv_basis.push_back(std::move(hcand));
          ++added;
        }
      }
      if (added == 0) break;
    }

    for (std::size_t k = 0; k < n_roots; ++k) {
      out_energies[k] = ritz_vals[k];
      out_residuals[k] = res_norms[k];
      for (std::size_t r = 0; r < dim; ++r) {
        out_vecs_real[r * n_roots + k] = ritz_vecs[k][r].real();
        if (cplx) out_vecs_imag[r * n_roots + k] = ritz_vecs[k][r].imag();
      }
    }
    *out_converged = converged ? uint8_t{1} : uint8_t{0};
    return PHX_COMPUTE_OK;
  });
}

}  // extern "C"
