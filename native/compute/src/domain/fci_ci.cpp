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
#include <type_traits>
#include <utility>
#include <vector>

#include "base/blas_dispatch.hpp"
#include "base/capi_guard.hpp"
#include "base/flat_hash.hpp"
#include "phx_domain_cpu.h"

namespace {

using C128 = std::complex<double>;
using phx::compute::addressable;
using phx::compute::checked_mul_size;
using phx::compute::FlatHashMap;
using phx::compute::guarded;

inline double scalar_real(double x) noexcept { return x; }
inline double scalar_real(C128 x) noexcept { return x.real(); }
inline double scalar_imag(C128 x) noexcept { return x.imag(); }
inline double scalar_conj(double x) noexcept { return x; }
inline C128 scalar_conj(C128 x) noexcept { return std::conj(x); }
inline double scalar_norm_sq(double x) noexcept { return x * x; }
inline double scalar_norm_sq(C128 x) noexcept { return std::norm(x); }
inline double scalar_abs(double x) noexcept { return std::abs(x); }
inline double scalar_abs(C128 x) noexcept { return std::abs(x); }

template <class Scalar>
inline Scalar make_scalar(double r, double i) noexcept {
  if constexpr (std::is_same_v<Scalar, C128>) {
    return C128(r, i);
  } else {
    (void)i;
    return r;
  }
}

bool checked_binomial(int32_t n, int32_t k, std::size_t& out) noexcept {
  if (n < 0 || k < 0 || k > n) return false;
  if (k > n - k) k = n - k;
  std::size_t res = 1;
  for (int32_t i = 1; i <= k; ++i) {
    std::size_t num = static_cast<std::size_t>(n - k + i);
    std::size_t den = static_cast<std::size_t>(i);
    const std::size_t g = std::gcd(num, den);
    num /= g;
    den /= g;
    res /= den;
    if (!checked_mul_size(res, num, res)) return false;
  }
  out = res;
  return true;
}

bool compute_fci_dims(int32_t n_spatial, int32_t n_alpha, int32_t n_beta, std::size_t& na_out,
                      std::size_t& nb_out, std::size_t& dim_out) noexcept {
  std::size_t na = 0;
  std::size_t nb = 0;
  std::size_t dim = 0;
  if (!checked_binomial(n_spatial, n_alpha, na) || !checked_binomial(n_spatial, n_beta, nb)) {
    return false;
  }
  if (na > static_cast<std::size_t>(std::numeric_limits<int32_t>::max()) ||
      nb > static_cast<std::size_t>(std::numeric_limits<int32_t>::max())) {
    return false;
  }
  if (!checked_mul_size(na, nb, dim)) return false;
  if (dim > static_cast<std::size_t>(std::numeric_limits<int64_t>::max())) return false;
  na_out = na;
  nb_out = nb;
  dim_out = dim;
  return true;
}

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

StringSpace build_string_space(int32_t n_orb, int32_t n_elec, std::size_t expected_size) {
  StringSpace sp;
  sp.n_orb = n_orb;
  sp.n_elec = n_elec;
  sp.bits.reserve(expected_size);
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

template <class Scalar>
struct PreparedIntegrals {
  int32_t m = 0;
  double core = 0.0;
  // Symmetrized V(p, r, q, s) stored as ((p*m + r) * m*m + (q*m + s)), size m^4.
  std::vector<Scalar> v2;
  // Modified 1-body h1_eff(p, s) = h_eff(p, s) - 0.5 * sum_q V(p, q, q, s), size m^2.
  std::vector<Scalar> h1_eff;
  // Hermitianized/symmetrized 1-body h_eff(p, q), size m^2 (used for exact diagonals).
  std::vector<Scalar> h1;
};

template <class Scalar>
PreparedIntegrals<Scalar> prepare_integrals(int32_t m, double core, const double* one_r,
                                            const double* one_i, const double* two_r,
                                            const double* two_i) {
  PreparedIntegrals<Scalar> prep;
  prep.m = m;
  prep.core = core;
  const std::size_t mu = static_cast<std::size_t>(m);
  const std::size_t m2 = mu * mu;
  prep.h1.assign(m2, Scalar{0.0});
  prep.h1_eff.assign(m2, Scalar{0.0});
  prep.v2.assign(m2 * m2, Scalar{0.0});

  auto load_one = [&](std::size_t p, std::size_t q) -> Scalar {
    const std::size_t idx = p * mu + q;
    return make_scalar<Scalar>(one_r[idx], (one_i != nullptr) ? one_i[idx] : 0.0);
  };
  auto load_two = [&](std::size_t p, std::size_t r, std::size_t q, std::size_t s) -> Scalar {
    const std::size_t idx = ((p * mu + r) * mu + q) * mu + s;
    return make_scalar<Scalar>(two_r[idx], (two_i != nullptr) ? two_i[idx] : 0.0);
  };

  for (std::size_t p = 0; p < mu; ++p) {
    for (std::size_t q = 0; q < mu; ++q) {
      prep.h1[p * mu + q] = 0.5 * (load_one(p, q) + scalar_conj(load_one(q, p)));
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
                      scalar_conj(load_two(r, p, s, q)) + scalar_conj(load_two(s, q, r, p)));
        }
      }
    }
  }
  for (std::size_t p = 0; p < mu; ++p) {
    for (std::size_t s = 0; s < mu; ++s) {
      Scalar corr{0.0};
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
template <class Scalar>
struct SpinHamiltonian {
  std::vector<std::vector<std::pair<int32_t, Scalar>>> cols;  // cols[j] = list of (row i, val H_ij)
};

template <class Scalar>
SpinHamiltonian<Scalar> build_spin_hamiltonian(const StringSpace& sp,
                                               const PreparedIntegrals<Scalar>& prep) {
  SpinHamiltonian<Scalar> sh;
  const std::size_t n = sp.bits.size();
  const std::size_t mu = static_cast<std::size_t>(prep.m);
  const std::size_t m2 = mu * mu;
  sh.cols.resize(n);
  FlatHashMap<int32_t, Scalar> accum;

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
      if (scalar_abs(val) > 0.0) {
        col.emplace_back(row, val);
      }
    }
    std::sort(col.begin(), col.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
  }
  return sh;
}

template <class Scalar>
void compute_diagonals(const StringSpace& alpha, const StringSpace& beta,
                       const PreparedIntegrals<Scalar>& prep, std::vector<double>& diag) {
  const std::size_t na = alpha.bits.size();
  const std::size_t nb = beta.bits.size();
  const std::size_t mu = static_cast<std::size_t>(prep.m);
  const std::size_t m2 = mu * mu;
  diag.assign(na * nb, 0.0);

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
      e += scalar_real(prep.h1[i * mu + i]);
      for (std::size_t j : occ_a[a]) {
        e += 0.5 * (scalar_real(prep.v2[(i * mu + i) * m2 + (j * mu + j)]) -
                    scalar_real(prep.v2[(i * mu + j) * m2 + (j * mu + i)]));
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
      e += scalar_real(prep.h1[i * mu + i]);
      for (std::size_t j : occ_b[b]) {
        e += 0.5 * (scalar_real(prep.v2[(i * mu + i) * m2 + (j * mu + j)]) -
                    scalar_real(prep.v2[(i * mu + j) * m2 + (j * mu + i)]));
      }
    }
    diag_b[b] = e;
  }

  for (std::size_t a = 0; a < na; ++a) {
    for (std::size_t b = 0; b < nb; ++b) {
      double e = prep.core + diag_a[a] + diag_b[b];
      for (std::size_t i : occ_a[a]) {
        for (std::size_t j : occ_b[b]) {
          e += scalar_real(prep.v2[(i * mu + i) * m2 + (j * mu + j)]);
        }
      }
      diag[a * nb + b] = e;
    }
  }
}

template <class Scalar>
void build_dense_hamiltonian_core(const StringSpace& alpha, const StringSpace& beta,
                                  const SpinHamiltonian<Scalar>& h_alpha,
                                  const SpinHamiltonian<Scalar>& h_beta,
                                  const PreparedIntegrals<Scalar>& prep, Scalar* out_h) {
  const std::size_t na = alpha.bits.size();
  const std::size_t nb = beta.bits.size();
  const std::size_t dim = na * nb;
  const std::size_t mu = static_cast<std::size_t>(prep.m);
  const std::size_t m2 = mu * mu;

  std::fill(out_h, out_h + dim * dim, Scalar{0.0});
  for (std::size_t i = 0; i < dim; ++i) {
    out_h[i * dim + i] += Scalar{prep.core};
  }
  for (std::size_t ja = 0; ja < na; ++ja) {
    for (const auto& [ka, val] : h_alpha.cols[ja]) {
      const std::size_t kau = static_cast<std::size_t>(ka);
      for (std::size_t b = 0; b < nb; ++b) {
        out_h[(kau * nb + b) * dim + (ja * nb + b)] += val;
      }
    }
  }
  for (std::size_t jb = 0; jb < nb; ++jb) {
    for (const auto& [kb, val] : h_beta.cols[jb]) {
      const std::size_t kbu = static_cast<std::size_t>(kb);
      for (std::size_t a = 0; a < na; ++a) {
        out_h[(a * nb + kbu) * dim + (a * nb + jb)] += val;
      }
    }
  }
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
          const Scalar val = (ph_a * static_cast<double>(ex_b.phase)) * prep.v2[pr * m2 + qs];
          out_h[(ka * nb + kb) * dim + (ja * nb + jb)] += val;
        }
      }
    }
  }
}

template <class Scalar>
void fci_matvec_core(const StringSpace& alpha, const StringSpace& beta,
                     const SpinHamiltonian<Scalar>& h_alpha, const SpinHamiltonian<Scalar>& h_beta,
                     const PreparedIntegrals<Scalar>& prep, const Scalar* c, Scalar* hc) {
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
    const Scalar* c_row = c + ja * nb;
    for (const auto& [ka, val] : h_alpha.cols[ja]) {
      Scalar* hc_row = hc + static_cast<std::size_t>(ka) * nb;
      for (std::size_t b = 0; b < nb; ++b) {
        hc_row[b] += val * c_row[b];
      }
    }
  }

  // Pure beta term: HC[a, kb] += sum_jb H_beta[kb, jb] * C[a, jb].
  for (std::size_t a = 0; a < na; ++a) {
    const Scalar* c_row = c + a * nb;
    Scalar* hc_row = hc + a * nb;
    for (std::size_t jb = 0; jb < nb; ++jb) {
      const Scalar cij = c_row[jb];
      if (cij == Scalar{0.0}) continue;
      for (const auto& [kb, val] : h_beta.cols[jb]) {
        hc_row[static_cast<std::size_t>(kb)] += val * cij;
      }
    }
  }

  // Alpha-beta two-body term via Knowles-Handy factorization:
  // HC[ka, kb] += sum_{pr, qs} <ka|E^a_{pr}|ia> <kb|E^b_{qs}|ib> V[pr, qs] C[ia, ib].
  // Note <kb|E^b_{qs}|ib> == <ib|E^b_{sq}|kb>.
  std::vector<Scalar> d_buf;
  std::vector<Scalar> v_sub;
  std::vector<Scalar> f_buf(na * m2);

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
      const std::size_t q = static_cast<std::size_t>(ex_b[e].r);
      const std::size_t s = static_cast<std::size_t>(ex_b[e].p);
      const std::size_t qs = q * mu + s;
      Scalar* d_col = d_buf.data() + e * na;
      for (std::size_t ia = 0; ia < na; ++ia) {
        d_col[ia] = ph_b * c[ia * nb + ib];
      }
      for (std::size_t pr = 0; pr < m2; ++pr) {
        v_sub[pr * lb + e] = prep.v2[pr * m2 + qs];
      }
    }

    phx::compute::blas::gemm('N', 'N', static_cast<int32_t>(na), static_cast<int32_t>(m2),
                             static_cast<int32_t>(lb), Scalar{1.0}, d_buf.data(),
                             static_cast<int32_t>(na), v_sub.data(), static_cast<int32_t>(lb),
                             Scalar{0.0}, f_buf.data(), static_cast<int32_t>(na));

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
// Pure-C++ symmetric / Hermitian Jacobi eigensolver for small subspace matrices
// ============================================================================

template <class Scalar>
void jacobi_eigh(std::size_t n, std::vector<Scalar>& a, std::vector<double>& evals,
                 std::vector<Scalar>& evecs) {
  evals.assign(n, 0.0);
  evecs.assign(n * n, Scalar{0.0});
  for (std::size_t i = 0; i < n; ++i)
    evecs[i * n + i] = Scalar{1.0};
  if (n == 0) return;
  if (n == 1) {
    evals[0] = scalar_real(a[0]);
    return;
  }

  // Scale convergence and pivot thresholds by max(||A||_F, 1e-300) without overflow.
  double max_entry = 0.0;
  for (std::size_t i = 0; i < n * n; ++i) {
    const double v = scalar_abs(a[i]);
    if (v > max_entry) max_entry = v;
  }
  double scale = 1.0e-300;
  if (max_entry > 0.0 && std::isfinite(max_entry)) {
    double scaled_sq = 0.0;
    for (std::size_t i = 0; i < n * n; ++i) {
      const double v = scalar_abs(a[i]) / max_entry;
      scaled_sq += v * v;
    }
    scale = std::max(max_entry * std::sqrt(scaled_sq), 1.0e-300);
  }
  const double sweep_tol = 1.0e-15 * scale * static_cast<double>(n);
  const double pivot_tol = 1.0e-16 * scale;

  constexpr int kMaxSweeps = 100;
  for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
    double off_norm = 0.0;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = p + 1; q < n; ++q) {
        off_norm += scalar_norm_sq(a[p * n + q]);
      }
    }
    if (!std::isfinite(off_norm) || std::sqrt(off_norm) <= sweep_tol) break;

    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = p + 1; q < n; ++q) {
        const Scalar apq = a[p * n + q];
        const double mag = scalar_abs(apq);
        if (!(mag > pivot_tol)) continue;
        const double app = scalar_real(a[p * n + p]);
        const double aqq = scalar_real(a[q * n + q]);

        if constexpr (std::is_same_v<Scalar, C128>) {
          const C128 phase = apq / mag;
          const double tau = (aqq - app) / (2.0 * mag);
          const double t = (tau >= 0.0) ? (1.0 / (tau + std::hypot(1.0, tau)))
                                        : (-1.0 / (-tau + std::hypot(1.0, tau)));
          const double c = 1.0 / std::hypot(1.0, t);
          const double s = t * c;
          const C128 s_pos = s * phase;
          const C128 s_neg = s * std::conj(phase);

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
          for (std::size_t r = 0; r < n; ++r) {
            const C128 vrp = evecs[r * n + p];
            const C128 vrq = evecs[r * n + q];
            evecs[r * n + p] = c * vrp - s_neg * vrq;
            evecs[r * n + q] = s_pos * vrp + c * vrq;
          }
        } else {
          const double tau = (aqq - app) / (2.0 * apq);
          const double t = (tau >= 0.0) ? (1.0 / (tau + std::hypot(1.0, tau)))
                                        : (-1.0 / (-tau + std::hypot(1.0, tau)));
          const double c = 1.0 / std::hypot(1.0, t);
          const double s = t * c;

          a[p * n + p] = app - t * apq;
          a[q * n + q] = aqq + t * apq;
          a[p * n + q] = 0.0;
          a[q * n + p] = 0.0;

          for (std::size_t r = 0; r < n; ++r) {
            if (r == p || r == q) continue;
            const double arp = a[r * n + p];
            const double arq = a[r * n + q];
            const double new_rp = c * arp - s * arq;
            const double new_rq = s * arp + c * arq;
            a[r * n + p] = new_rp;
            a[p * n + r] = new_rp;
            a[r * n + q] = new_rq;
            a[q * n + r] = new_rq;
          }
          for (std::size_t r = 0; r < n; ++r) {
            const double vrp = evecs[r * n + p];
            const double vrq = evecs[r * n + q];
            evecs[r * n + p] = c * vrp - s * vrq;
            evecs[r * n + q] = s * vrp + c * vrq;
          }
        }
      }
    }
  }

  // Sort eigenpairs ascending by real eigenvalue (deterministic tie-break by index).
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](std::size_t i, std::size_t j) {
    const double ei = scalar_real(a[i * n + i]);
    const double ej = scalar_real(a[j * n + j]);
    if (ei != ej) return ei < ej;
    return i < j;
  });
  std::vector<Scalar> sorted_vecs(n * n);
  for (std::size_t k = 0; k < n; ++k) {
    const std::size_t src = order[k];
    evals[k] = scalar_real(a[src * n + src]);
    for (std::size_t r = 0; r < n; ++r) {
      sorted_vecs[r * n + k] = evecs[r * n + src];
    }
  }
  evecs.swap(sorted_vecs);
}

template <class Scalar>
int32_t fci_davidson_core(const StringSpace& alpha, const StringSpace& beta,
                          const PreparedIntegrals<Scalar>& prep, int32_t root_count,
                          double residual_tolerance, int32_t max_iterations, double* out_energies,
                          double* out_vecs_real, double* out_vecs_imag, double* out_residuals,
                          uint8_t* out_converged) {
  constexpr bool kComplex = std::is_same_v<Scalar, C128>;
  const std::size_t na = alpha.bits.size();
  const std::size_t nb = beta.bits.size();
  const std::size_t dim = na * nb;
  const std::size_t n_roots = static_cast<std::size_t>(root_count);

  const SpinHamiltonian<Scalar> h_alpha = build_spin_hamiltonian(alpha, prep);
  const SpinHamiltonian<Scalar> h_beta = build_spin_hamiltonian(beta, prep);

  std::vector<double> diag;
  compute_diagonals(alpha, beta, prep, diag);

  // Direct exact diagonalization for small determinant spaces.
  if (dim <= 64) {
    std::vector<Scalar> hmat(dim * dim, Scalar{0.0});
    build_dense_hamiltonian_core(alpha, beta, h_alpha, h_beta, prep, hmat.data());
    std::vector<Scalar> hcopy = hmat;
    std::vector<double> evals;
    std::vector<Scalar> evecs;
    jacobi_eigh(dim, hcopy, evals, evecs);
    bool all_ok = true;
    for (std::size_t k = 0; k < n_roots; ++k) {
      out_energies[k] = evals[k];
      double r2 = 0.0;
      for (std::size_t i = 0; i < dim; ++i) {
        Scalar hv{0.0};
        for (std::size_t j = 0; j < dim; ++j) {
          hv += hmat[i * dim + j] * evecs[j * dim + k];
        }
        const Scalar diff = hv - evals[k] * evecs[i * dim + k];
        r2 += scalar_norm_sq(diff);
        out_vecs_real[i * n_roots + k] = scalar_real(evecs[i * dim + k]);
        if constexpr (kComplex) {
          out_vecs_imag[i * n_roots + k] = scalar_imag(evecs[i * dim + k]);
        }
      }
      out_residuals[k] = std::sqrt(r2);
      if (!(out_residuals[k] <= residual_tolerance)) all_ok = false;
    }
    *out_converged = all_ok ? uint8_t{1} : uint8_t{0};
    return PHX_COMPUTE_OK;
  }

  // Matrix-free Davidson-Liu solver with diagonal preconditioning, subspace cap,
  // and unpreconditioned residual fallback before stagnation.
  const std::size_t init_sub = std::min(dim, std::max(n_roots + 4, 2 * n_roots));
  const std::size_t max_sub = std::min(dim, std::max<std::size_t>(64, 8 * n_roots));

  double diag_scale = 0.0;
  for (double d : diag) {
    const double ad = std::abs(d);
    if (ad > diag_scale) diag_scale = ad;
  }
  const double shift_floor = std::max(std::min(1.0e-6, 1.0e-6 * diag_scale), 1.0e-30);

  std::vector<std::size_t> diag_order(dim);
  std::iota(diag_order.begin(), diag_order.end(), 0);
  std::sort(diag_order.begin(), diag_order.end(), [&](std::size_t a, std::size_t b) {
    if (diag[a] != diag[b]) return diag[a] < diag[b];
    return a < b;
  });

  std::vector<std::vector<Scalar>> v_basis;
  std::vector<std::vector<Scalar>> hv_basis;
  v_basis.reserve(max_sub);
  hv_basis.reserve(max_sub);

  for (std::size_t k = 0; k < init_sub; ++k) {
    std::vector<Scalar> vec(dim, Scalar{0.0});
    vec[diag_order[k]] = Scalar{1.0};
    std::vector<Scalar> hvec(dim, Scalar{0.0});
    fci_matvec_core(alpha, beta, h_alpha, h_beta, prep, vec.data(), hvec.data());
    v_basis.push_back(std::move(vec));
    hv_basis.push_back(std::move(hvec));
  }

  std::vector<double> ritz_vals(n_roots, 0.0);
  std::vector<std::vector<Scalar>> ritz_vecs(n_roots, std::vector<Scalar>(dim, Scalar{0.0}));
  std::vector<double> res_norms(n_roots, std::numeric_limits<double>::infinity());
  bool converged = false;

  auto try_add_candidates = [&](std::vector<std::vector<Scalar>>& candidates) -> std::size_t {
    std::size_t added = 0;
    for (auto& cand : candidates) {
      if (v_basis.size() >= max_sub) break;
      double orig_nrm2 = 0.0;
      for (std::size_t r = 0; r < dim; ++r)
        orig_nrm2 += scalar_norm_sq(cand[r]);
      const double orig_nrm = std::sqrt(orig_nrm2);
      if (!(orig_nrm > 0.0) || !std::isfinite(orig_nrm)) continue;
      for (std::size_t r = 0; r < dim; ++r)
        cand[r] /= orig_nrm;

      for (int pass = 0; pass < 2; ++pass) {
        for (const auto& bv : v_basis) {
          Scalar dot{0.0};
          for (std::size_t r = 0; r < dim; ++r)
            dot += scalar_conj(bv[r]) * cand[r];
          for (std::size_t r = 0; r < dim; ++r)
            cand[r] -= dot * bv[r];
        }
      }
      double nrm2 = 0.0;
      for (std::size_t r = 0; r < dim; ++r)
        nrm2 += scalar_norm_sq(cand[r]);
      const double nrm = std::sqrt(nrm2);
      if (nrm > 1.0e-12 && std::isfinite(nrm)) {
        for (std::size_t r = 0; r < dim; ++r)
          cand[r] /= nrm;
        std::vector<Scalar> hcand(dim, Scalar{0.0});
        fci_matvec_core(alpha, beta, h_alpha, h_beta, prep, cand.data(), hcand.data());
        v_basis.push_back(std::move(cand));
        hv_basis.push_back(std::move(hcand));
        ++added;
      }
    }
    return added;
  };

  for (int32_t iter = 0; iter < max_iterations; ++iter) {
    const std::size_t m = v_basis.size();
    std::vector<Scalar> h_sub(m * m, Scalar{0.0});
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t j = i; j < m; ++j) {
        Scalar dot{0.0};
        for (std::size_t r = 0; r < dim; ++r) {
          dot += scalar_conj(v_basis[i][r]) * hv_basis[j][r];
        }
        h_sub[i * m + j] = dot;
        h_sub[j * m + i] = scalar_conj(dot);
      }
      if constexpr (kComplex) {
        h_sub[i * m + i] = C128(h_sub[i * m + i].real(), 0.0);
      }
    }

    std::vector<double> evals;
    std::vector<Scalar> evecs;
    jacobi_eigh(m, h_sub, evals, evecs);

    bool all_ok = true;
    std::vector<std::vector<Scalar>> new_vecs;
    std::vector<std::vector<Scalar>> raw_res_vecs;
    for (std::size_t k = 0; k < n_roots; ++k) {
      ritz_vals[k] = evals[k];
      std::fill(ritz_vecs[k].begin(), ritz_vecs[k].end(), Scalar{0.0});
      std::vector<Scalar> res(dim, Scalar{0.0});
      for (std::size_t j = 0; j < m; ++j) {
        const Scalar coeff = evecs[j * m + k];
        for (std::size_t r = 0; r < dim; ++r) {
          ritz_vecs[k][r] += coeff * v_basis[j][r];
          res[r] += coeff * hv_basis[j][r];
        }
      }
      double r2 = 0.0;
      for (std::size_t r = 0; r < dim; ++r) {
        res[r] -= evals[k] * ritz_vecs[k][r];
        r2 += scalar_norm_sq(res[r]);
      }
      res_norms[k] = std::sqrt(r2);
      if (!(res_norms[k] <= residual_tolerance)) {
        all_ok = false;
        std::vector<Scalar> tvec(dim);
        for (std::size_t r = 0; r < dim; ++r) {
          double denom = diag[r] - evals[k];
          if (std::abs(denom) < shift_floor) {
            denom = (denom >= 0.0) ? shift_floor : -shift_floor;
          }
          tvec[r] = res[r] / denom;
        }
        new_vecs.push_back(std::move(tvec));
        raw_res_vecs.push_back(std::move(res));
      }
    }

    if (all_ok) {
      converged = true;
      break;
    }

    // Collapse subspace if full before adding corrections, guaranteeing room within max_sub.
    if (v_basis.size() + new_vecs.size() > max_sub) {
      const std::size_t desired_keep = std::max(2 * n_roots, n_roots + 2);
      const std::size_t max_keep = (max_sub > n_roots) ? (max_sub - 1) : max_sub;
      const std::size_t keep = std::min(m, std::max(n_roots, std::min(desired_keep, max_keep)));
      std::vector<std::vector<Scalar>> next_v(keep, std::vector<Scalar>(dim, Scalar{0.0}));
      std::vector<std::vector<Scalar>> next_hv(keep, std::vector<Scalar>(dim, Scalar{0.0}));
      for (std::size_t k = 0; k < keep; ++k) {
        for (std::size_t j = 0; j < m; ++j) {
          const Scalar coeff = evecs[j * m + k];
          for (std::size_t r = 0; r < dim; ++r) {
            next_v[k][r] += coeff * v_basis[j][r];
            next_hv[k][r] += coeff * hv_basis[j][r];
          }
        }
      }
      v_basis.swap(next_v);
      hv_basis.swap(next_hv);
    }

    const std::size_t room = (v_basis.size() < max_sub) ? (max_sub - v_basis.size()) : 0;
    if (new_vecs.size() > room) {
      new_vecs.resize(room);
      raw_res_vecs.resize(room);
    }

    std::size_t added = try_add_candidates(new_vecs);
    if (added == 0 && v_basis.size() < max_sub) {
      added = try_add_candidates(raw_res_vecs);
    }
    if (added == 0) break;
  }

  for (std::size_t k = 0; k < n_roots; ++k) {
    out_energies[k] = ritz_vals[k];
    out_residuals[k] = res_norms[k];
    for (std::size_t r = 0; r < dim; ++r) {
      out_vecs_real[r * n_roots + k] = scalar_real(ritz_vecs[k][r]);
      if constexpr (kComplex) {
        out_vecs_imag[r * n_roots + k] = scalar_imag(ritz_vecs[k][r]);
      }
    }
  }
  *out_converged = converged ? uint8_t{1} : uint8_t{0};
  return PHX_COMPUTE_OK;
}

int32_t validate_fci_inputs(int32_t n_spatial, int32_t n_alpha, int32_t n_beta, int32_t is_complex,
                            double core_energy, const double* one_r, const double* one_i,
                            const double* two_r, const double* two_i) noexcept {
  if (n_spatial <= 0 || n_spatial > 32 || n_alpha < 0 || n_beta < 0 || n_alpha > n_spatial ||
      n_beta > n_spatial) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (one_r == nullptr || two_r == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
  const bool cplx = is_complex != 0;
  if (cplx && (one_i == nullptr || two_i == nullptr)) return PHX_COMPUTE_INVALID_ARGUMENT;
  if (!std::isfinite(core_energy)) return PHX_COMPUTE_NONFINITE_INPUT;

  const std::size_t mu = static_cast<std::size_t>(n_spatial);
  const std::size_t m2 = mu * mu;
  const std::size_t m4 = m2 * m2;
  for (std::size_t i = 0; i < m2; ++i) {
    if (!std::isfinite(one_r[i])) return PHX_COMPUTE_NONFINITE_INPUT;
    if (cplx && !std::isfinite(one_i[i])) return PHX_COMPUTE_NONFINITE_INPUT;
  }
  for (std::size_t i = 0; i < m4; ++i) {
    if (!std::isfinite(two_r[i])) return PHX_COMPUTE_NONFINITE_INPUT;
    if (cplx && !std::isfinite(two_i[i])) return PHX_COMPUTE_NONFINITE_INPUT;
  }
  return PHX_COMPUTE_OK;
}

}  // namespace

extern "C" {

PHX_COMPUTE_API int32_t phx_compute_fci_build_hamiltonian(
    int32_t n_spatial, int32_t n_alpha, int32_t n_beta, int32_t is_complex, double core_energy,
    const double* one_real, const double* one_imag, const double* two_real, const double* two_imag,
    double* out_h_real, double* out_h_imag, uint64_t* out_det_bits) {
  return guarded([&]() -> int32_t {
    const int32_t vst = validate_fci_inputs(n_spatial, n_alpha, n_beta, is_complex, core_energy,
                                            one_real, one_imag, two_real, two_imag);
    if (vst != PHX_COMPUTE_OK) return vst;
    if (out_h_real == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    const bool cplx = is_complex != 0;
    if (cplx && out_h_imag == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;

    std::size_t na = 0;
    std::size_t nb = 0;
    std::size_t dim = 0;
    if (!compute_fci_dims(n_spatial, n_alpha, n_beta, na, nb, dim) ||
        !addressable(static_cast<int64_t>(dim), static_cast<int64_t>(dim), sizeof(double))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }

    const StringSpace alpha = build_string_space(n_spatial, n_alpha, na);
    const StringSpace beta = build_string_space(n_spatial, n_beta, nb);

    if (out_det_bits != nullptr) {
      for (std::size_t a = 0; a < na; ++a) {
        const uint64_t ab = static_cast<uint64_t>(alpha.bits[a]);
        for (std::size_t b = 0; b < nb; ++b) {
          out_det_bits[a * nb + b] = ab | (static_cast<uint64_t>(beta.bits[b]) << n_spatial);
        }
      }
    }

    if (cplx) {
      const auto prep =
          prepare_integrals<C128>(n_spatial, core_energy, one_real, one_imag, two_real, two_imag);
      const auto h_alpha = build_spin_hamiltonian(alpha, prep);
      const auto h_beta = build_spin_hamiltonian(beta, prep);
      std::vector<C128> hmat(dim * dim, C128(0.0, 0.0));
      build_dense_hamiltonian_core(alpha, beta, h_alpha, h_beta, prep, hmat.data());
      for (std::size_t i = 0; i < dim * dim; ++i) {
        out_h_real[i] = hmat[i].real();
        out_h_imag[i] = hmat[i].imag();
      }
    } else {
      const auto prep =
          prepare_integrals<double>(n_spatial, core_energy, one_real, nullptr, two_real, nullptr);
      const auto h_alpha = build_spin_hamiltonian(alpha, prep);
      const auto h_beta = build_spin_hamiltonian(beta, prep);
      build_dense_hamiltonian_core(alpha, beta, h_alpha, h_beta, prep, out_h_real);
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
    const int32_t vst = validate_fci_inputs(n_spatial, n_alpha, n_beta, is_complex, core_energy,
                                            one_real, one_imag, two_real, two_imag);
    if (vst != PHX_COMPUTE_OK) return vst;
    if (c_real == nullptr || out_hc_real == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    const bool cplx = is_complex != 0;
    if (cplx && (c_imag == nullptr || out_hc_imag == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }

    std::size_t na = 0;
    std::size_t nb = 0;
    std::size_t dim = 0;
    if (!compute_fci_dims(n_spatial, n_alpha, n_beta, na, nb, dim) ||
        !addressable(static_cast<int64_t>(dim), 1, sizeof(double))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    for (std::size_t i = 0; i < dim; ++i) {
      if (!std::isfinite(c_real[i])) return PHX_COMPUTE_NONFINITE_INPUT;
      if (cplx && !std::isfinite(c_imag[i])) return PHX_COMPUTE_NONFINITE_INPUT;
    }

    const StringSpace alpha = build_string_space(n_spatial, n_alpha, na);
    const StringSpace beta = build_string_space(n_spatial, n_beta, nb);

    if (cplx) {
      const auto prep =
          prepare_integrals<C128>(n_spatial, core_energy, one_real, one_imag, two_real, two_imag);
      const auto h_alpha = build_spin_hamiltonian(alpha, prep);
      const auto h_beta = build_spin_hamiltonian(beta, prep);
      std::vector<C128> c_vec(dim);
      std::vector<C128> hc_vec(dim, C128(0.0, 0.0));
      for (std::size_t i = 0; i < dim; ++i) {
        c_vec[i] = C128(c_real[i], c_imag[i]);
      }
      fci_matvec_core(alpha, beta, h_alpha, h_beta, prep, c_vec.data(), hc_vec.data());
      for (std::size_t i = 0; i < dim; ++i) {
        out_hc_real[i] = hc_vec[i].real();
        out_hc_imag[i] = hc_vec[i].imag();
      }
    } else {
      const auto prep =
          prepare_integrals<double>(n_spatial, core_energy, one_real, nullptr, two_real, nullptr);
      const auto h_alpha = build_spin_hamiltonian(alpha, prep);
      const auto h_beta = build_spin_hamiltonian(beta, prep);
      fci_matvec_core(alpha, beta, h_alpha, h_beta, prep, c_real, out_hc_real);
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
    const int32_t vst = validate_fci_inputs(n_spatial, n_alpha, n_beta, is_complex, core_energy,
                                            one_real, one_imag, two_real, two_imag);
    if (vst != PHX_COMPUTE_OK) return vst;
    if (root_count <= 0 || !std::isfinite(residual_tolerance) || residual_tolerance <= 0.0 ||
        max_iterations <= 0 || out_energies == nullptr || out_vecs_real == nullptr ||
        out_residuals == nullptr || out_converged == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    const bool cplx = is_complex != 0;
    if (cplx && out_vecs_imag == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;

    std::size_t na = 0;
    std::size_t nb = 0;
    std::size_t dim = 0;
    if (!compute_fci_dims(n_spatial, n_alpha, n_beta, na, nb, dim)) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    const std::size_t n_roots = static_cast<std::size_t>(root_count);
    if (n_roots > dim) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (!addressable(static_cast<int64_t>(dim), static_cast<int64_t>(n_roots), sizeof(double))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }

    const StringSpace alpha = build_string_space(n_spatial, n_alpha, na);
    const StringSpace beta = build_string_space(n_spatial, n_beta, nb);

    if (out_det_bits != nullptr) {
      for (std::size_t a = 0; a < na; ++a) {
        const uint64_t ab = static_cast<uint64_t>(alpha.bits[a]);
        for (std::size_t b = 0; b < nb; ++b) {
          out_det_bits[a * nb + b] = ab | (static_cast<uint64_t>(beta.bits[b]) << n_spatial);
        }
      }
    }

    if (cplx) {
      const auto prep =
          prepare_integrals<C128>(n_spatial, core_energy, one_real, one_imag, two_real, two_imag);
      return fci_davidson_core(alpha, beta, prep, root_count, residual_tolerance, max_iterations,
                               out_energies, out_vecs_real, out_vecs_imag, out_residuals,
                               out_converged);
    }
    const auto prep =
        prepare_integrals<double>(n_spatial, core_energy, one_real, nullptr, two_real, nullptr);
    return fci_davidson_core(alpha, beta, prep, root_count, residual_tolerance, max_iterations,
                             out_energies, out_vecs_real, nullptr, out_residuals, out_converged);
  });
}

}  // extern "C"
