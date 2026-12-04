//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// C++20 unit tests for phydrax-libcint C ABI: identity, deterministic FP64
// self-test, ABI validation, dynamic symbol table, mock-CINT 1e/ECP/DF, and
// 8-fold shell-quartet symmetry, Schwarz screening, and direct J/K (+ JVP1/2).
#include "phx_libcint.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if defined(PHX_LIBCINT_HAS_XLA_FFI) && PHX_LIBCINT_HAS_XLA_FFI
#include <xla/ffi/api/c_api.h>
#endif

namespace {

int g_failures = 0;

void check_true(bool cond, const char* expr, int line) {
  if (!cond) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    ++g_failures;
  }
}

void check_near(double actual, double expected, double tol, const char* label, int line) {
  const double diff = std::abs(actual - expected);
  if (!(diff <= tol)) {
    std::fprintf(stderr, "FAIL line %d (%s): actual=%.16g expected=%.16g diff=%.3e tol=%.3e\n",
                 line, label, actual, expected, diff, tol);
    ++g_failures;
  }
}

#define CHECK(expr) check_true((expr), #expr, __LINE__)
#define CHECK_NEAR(a, b, tol) check_near((a), (b), (tol), #a " vs " #b, __LINE__)

// Synthetic basis: 3 shells on 2 atoms:
//   shell 0: atom 0, L=0 (1 fn, offset 0)
//   shell 1: atom 0, L=1 (3 fns, offset 1)
//   shell 2: atom 1, L=2 (5 sph fns, offset 4)
// Total nao (sph) = 9.
struct TestSystem {
  std::vector<int32_t> atm;
  std::vector<int32_t> bas;
  std::vector<double> env;
  int32_t natm = 2;
  int32_t nbas = 3;
  int32_t nao_sph = 9;
  int32_t ao_offsets[3] = {0, 1, 4};
  int32_t ao_dims[3] = {1, 3, 5};
  int32_t shell_atoms[3] = {0, 0, 1};
};

TestSystem make_test_system() {
  TestSystem sys;
  sys.env.assign(PHX_LIBCINT_PTR_ENV_START, 0.0);
  // Atom 0 coord at 20, Atom 1 coord at 23
  const int32_t p0 = static_cast<int32_t>(sys.env.size());
  sys.env.insert(sys.env.end(), {0.0, 0.0, 0.0});
  const int32_t p1 = static_cast<int32_t>(sys.env.size());
  sys.env.insert(sys.env.end(), {0.0, 0.0, 1.4});
  sys.atm = {
      1, p0, 1, 0, 0, 0,  // atom 0: Z=1
      6, p1, 1, 0, 0, 0,  // atom 1: Z=6
  };
  // Shell exponents & coeffs
  auto add_shell = [&](int32_t atom, int32_t ang, double expv, double coeffv) {
    const int32_t pe = static_cast<int32_t>(sys.env.size());
    sys.env.push_back(expv);
    const int32_t pc = static_cast<int32_t>(sys.env.size());
    sys.env.push_back(coeffv);
    sys.bas.insert(sys.bas.end(), {atom, ang, 1, 1, 0, pe, pc, 0});
  };
  add_shell(0, 0, 1.2, 0.9);
  add_shell(0, 1, 0.7, 0.8);
  add_shell(1, 2, 0.5, 0.6);
  return sys;
}

// Helper computing AO offset for a shell in a bas array (sph only).
int32_t bas_ao_offset_sph(const int* bas, int sh) {
  int32_t off = 0;
  for (int s = 0; s < sh; ++s) {
    const int ang = bas[s * PHX_LIBCINT_BAS_SLOTS + PHX_LIBCINT_ANG_OF];
    const int nctr = bas[s * PHX_LIBCINT_BAS_SLOTS + PHX_LIBCINT_NCTR_OF];
    off += (2 * ang + 1) * nctr;
  }
  return off;
}

// Deterministic synthetic 8-fold symmetric ERI kernel over global AO indices:
//   (a, b | c, d) = w(a, b) * w(c, d) + 0.1 * g(a, b) * g(c, d)
// where w(a, b) = w(b, a) and g(a, b) = g(b, a).
// Notice this is PSD (exact Cholesky rank 2!), so Schwarz inequality holds!
double synth_w(int a, int b) {
  const double s = static_cast<double>(a + b + 1);
  const double d = static_cast<double>(a - b);
  return std::exp(-0.15 * d * d) / (1.0 + 0.25 * s);
}

double synth_g(int a, int b) {
  const double p = static_cast<double>((a + 1) * (b + 1));
  return std::cos(0.3 * p) / (1.0 + 0.1 * static_cast<double>(a + b));
}

double synth_eri(int a, int b, int c, int d) {
  // Make shell 2 far-smaller to exercise Schwarz screening cleanly if desired,
  // while keeping strict 8-fold symmetry and PSD property.
  return synth_w(a, b) * synth_w(c, d) + 0.25 * synth_g(a, b) * synth_g(c, d);
}

// Synthetic 1-electron kernels (signatures match libcint's non-const C ABI).
// NOLINTBEGIN(readability-non-const-parameter)
int mock_int1e_ovlp_sph(double* out, int* dims, int* shls, int*, int, int* bas, int, double*, void*,
                        double*) {
  if (out == nullptr) return 16;
  const int di = dims[0];
  const int dj = dims[1];
  const int oi = bas_ao_offset_sph(bas, shls[0]);
  const int oj = bas_ao_offset_sph(bas, shls[1]);
  for (int j = 0; j < dj; ++j) {
    for (int i = 0; i < di; ++i) {
      out[j * di + i] = synth_w(oi + i, oj + j);
    }
  }
  return 1;
}

int mock_int1e_ipovlp_sph(double* out, int* dims, int* shls, int*, int, int* bas, int, double*,
                          void*, double*) {
  if (out == nullptr) return 32;
  const int di = dims[0];
  const int dj = dims[1];
  const int oi = bas_ao_offset_sph(bas, shls[0]);
  const int oj = bas_ao_offset_sph(bas, shls[1]);
  const int block = di * dj;
  for (int c = 0; c < 3; ++c) {
    for (int j = 0; j < dj; ++j) {
      for (int i = 0; i < di; ++i) {
        // Asymmetric in (i, j) to verify non-symmetric scatter.
        out[c * block + j * di + i] =
            (c + 1) * 0.1 * static_cast<double>(oi + i + 1) - 0.03 * static_cast<double>(oj + j);
      }
    }
  }
  return 1;
}

int mock_ecp_scalar_sph(double* out, int* dims, int* shls, int*, int, int* bas, int nbas_ao,
                        double* env, void*, double*) {
  if (out == nullptr) return 16;
  const int ecp_off = static_cast<int>(env[PHX_LIBCINT_AS_ECPBAS_OFFSET]);
  const int necp = static_cast<int>(env[PHX_LIBCINT_AS_NECPBAS]);
  if (ecp_off != nbas_ao || necp <= 0) return 0;
  // Read first ECP shell coefficient to prove ECP tail was passed intact.
  const int ptr_c = bas[ecp_off * PHX_LIBCINT_BAS_SLOTS + PHX_LIBCINT_PTR_COEFF];
  const double scale = env[ptr_c];
  const int di = dims[0];
  const int dj = dims[1];
  const int oi = bas_ao_offset_sph(bas, shls[0]);
  const int oj = bas_ao_offset_sph(bas, shls[1]);
  for (int j = 0; j < dj; ++j) {
    for (int i = 0; i < di; ++i) {
      out[j * di + i] = scale * synth_w(oi + i, oj + j);
    }
  }
  return 1;
}

int mock_int2e_sph(double* out, int* dims, int* shls, int*, int, int* bas, int, double*, void*,
                   double*) {
  if (out == nullptr) return 64;
  const int di = dims[0], dj = dims[1], dk = dims[2], dl = dims[3];
  const int oi = bas_ao_offset_sph(bas, shls[0]);
  const int oj = bas_ao_offset_sph(bas, shls[1]);
  const int ok = bas_ao_offset_sph(bas, shls[2]);
  const int ol = bas_ao_offset_sph(bas, shls[3]);
  int idx = 0;
  for (int l = 0; l < dl; ++l) {
    for (int k = 0; k < dk; ++k) {
      for (int j = 0; j < dj; ++j) {
        for (int i = 0; i < di; ++i) {
          out[idx++] = synth_eri(oi + i, oj + j, ok + k, ol + l);
        }
      }
    }
  }
  return 1;
}

double synth_ip1(int comp, int a, int b, int c, int d) {
  return (comp + 1) * 0.05 * (a + 1.5) * synth_w(b, c) * synth_g(c, d) * 0.5 +
         (comp + 1) * 0.05 * (a + 1.5) * synth_w(b, d) * synth_g(d, c) * 0.5;
}

int mock_int2e_ip1_sph(double* out, int* dims, int* shls, int*, int, int* bas, int, double*, void*,
                       double*) {
  if (out == nullptr) return 64;
  const int di = dims[0], dj = dims[1], dk = dims[2], dl = dims[3];
  const int oi = bas_ao_offset_sph(bas, shls[0]);
  const int oj = bas_ao_offset_sph(bas, shls[1]);
  const int ok = bas_ao_offset_sph(bas, shls[2]);
  const int ol = bas_ao_offset_sph(bas, shls[3]);
  const int block = di * dj * dk * dl;
  for (int comp = 0; comp < 3; ++comp) {
    int idx = 0;
    for (int l = 0; l < dl; ++l) {
      for (int k = 0; k < dk; ++k) {
        for (int j = 0; j < dj; ++j) {
          for (int i = 0; i < di; ++i) {
            out[comp * block + idx++] = synth_ip1(comp, oi + i, oj + j, ok + k, ol + l);
          }
        }
      }
    }
  }
  return 1;
}

double synth_9(int kind, int d1, int d2, int a, int b, int c, int d) {
  const double f = 0.01 * static_cast<double>(kind + 1) * static_cast<double>((d1 + 1) * (d2 + 2));
  if (kind == 2) {
    // ip1ip2: NOT symmetric in (c, d) in general.
    return f * (a + 1.0) * (b + 2.0) * (c + 3.0) / (1.0 + 0.1 * static_cast<double>(d + 1));
  }
  // ipip1 and ipvip1 are symmetric in (c, d).
  return f * (a + 1.0) * (b + 2.0) * synth_w(c, d);
}

template <int kKind>
int mock_int2e_9comp_sph(double* out, int* dims, int* shls, int*, int, int* bas, int, double*,
                         void*, double*) {
  if (out == nullptr) return 64;
  const int di = dims[0], dj = dims[1], dk = dims[2], dl = dims[3];
  const int oi = bas_ao_offset_sph(bas, shls[0]);
  const int oj = bas_ao_offset_sph(bas, shls[1]);
  const int ok = bas_ao_offset_sph(bas, shls[2]);
  const int ol = bas_ao_offset_sph(bas, shls[3]);
  const int block = di * dj * dk * dl;
  for (int d1 = 0; d1 < 3; ++d1) {
    for (int d2 = 0; d2 < 3; ++d2) {
      const int comp = d1 * 3 + d2;
      int idx = 0;
      for (int l = 0; l < dl; ++l) {
        for (int k = 0; k < dk; ++k) {
          for (int j = 0; j < dj; ++j) {
            for (int i = 0; i < di; ++i) {
              out[comp * block + idx++] = synth_9(kKind, d1, d2, oi + i, oj + j, ok + k, ol + l);
            }
          }
        }
      }
    }
  }
  return 1;
}

int mock_int3c2e_sph(double* out, int* dims, int* shls, int*, int, int* bas, int, double*, void*,
                     double*) {
  if (out == nullptr) return 32;
  const int di = dims[0], dj = dims[1], dk = dims[2];
  const int oi = bas_ao_offset_sph(bas, shls[0]);
  const int oj = bas_ao_offset_sph(bas, shls[1]);
  const int ok = bas_ao_offset_sph(bas, shls[2]);
  int idx = 0;
  for (int k = 0; k < dk; ++k) {
    for (int j = 0; j < dj; ++j) {
      for (int i = 0; i < di; ++i) {
        out[idx++] = synth_w(oi + i, oj + j) * (1.0 + 0.1 * static_cast<double>(ok + k));
      }
    }
  }
  return 1;
}

int mock_int2c2e_sph(double* out, int* dims, int* shls, int*, int, int* bas, int, double*, void*,
                     double*) {
  if (out == nullptr) return 16;
  const int di = dims[0], dj = dims[1];
  const int oi = bas_ao_offset_sph(bas, shls[0]);
  const int oj = bas_ao_offset_sph(bas, shls[1]);
  for (int j = 0; j < dj; ++j) {
    for (int i = 0; i < di; ++i) {
      out[j * di + i] = synth_w(oi + i, oj + j) + (oi + i == oj + j ? 0.5 : 0.0);
    }
  }
  return 1;
}
// NOLINTEND(readability-non-const-parameter)

void test_identity_and_self_test() {
  const char* ver = phx_libcint_version();
  CHECK(ver != nullptr && std::strcmp(ver, "0.2.2") == 0);
  const char* hash = phx_libcint_build_hash();
  CHECK(hash != nullptr && std::strlen(hash) == 64);
  for (std::size_t i = 0; hash != nullptr && i < 64; ++i) {
    const char c = hash[i];
    CHECK((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'));
  }
  int32_t failed_check = -1;
  CHECK(phx_libcint_self_test(&failed_check) == PHX_LIBCINT_OK);
  CHECK(failed_check == 0);
  CHECK(phx_libcint_self_test(nullptr) == PHX_LIBCINT_INVALID_ARGUMENT);

  // Analytical CINTgto_norm fallback (works even before binding libcint).
  double norm = 0.0;
  CHECK(phx_libcint_gto_norm(0, 1.0, &norm) == PHX_LIBCINT_OK);
  // N_rad(0, 1) = sqrt(2 * 2^1.5 / Gamma(1.5)) = (2/pi)^(3/4) * sqrt(4*pi)
  const double expected_s =
      std::pow(2.0 / 3.14159265358979323846, 0.75) * std::sqrt(4.0 * 3.14159265358979323846);
  CHECK_NEAR(norm, expected_s, 1e-14);
  CHECK(phx_libcint_gto_norm(-1, 1.0, &norm) == PHX_LIBCINT_INVALID_ARGUMENT);
  CHECK(phx_libcint_gto_norm(0, 0.0, &norm) == PHX_LIBCINT_NONFINITE_INPUT);
  CHECK(phx_libcint_gto_norm(0, 1.0, nullptr) == PHX_LIBCINT_INVALID_ARGUMENT);

  // Component counts
  CHECK(phx_libcint_component_count(PHX_LIBCINT_CAT_INT1E, PHX_LIBCINT_1E_OVLP) == 1);
  CHECK(phx_libcint_component_count(PHX_LIBCINT_CAT_INT1E, PHX_LIBCINT_1E_IPOVLP) == 3);
  CHECK(phx_libcint_component_count(PHX_LIBCINT_CAT_INT1E, PHX_LIBCINT_1E_IPIPOVLP) == 9);
  CHECK(phx_libcint_component_count(PHX_LIBCINT_CAT_INT2E, PHX_LIBCINT_2E_ERI) == 1);
  CHECK(phx_libcint_component_count(PHX_LIBCINT_CAT_INT2E, PHX_LIBCINT_2E_IP1) == 3);
  CHECK(phx_libcint_component_count(PHX_LIBCINT_CAT_INT2E, PHX_LIBCINT_2E_IP1IP2) == 9);
  CHECK(phx_libcint_component_count(PHX_LIBCINT_CAT_DF, PHX_LIBCINT_DF_3C2E) == 1);
  CHECK(phx_libcint_component_count(99, 0) == -1);
}

void test_unbound_and_validation() {
  CHECK(phx_libcint_unbind_library() == PHX_LIBCINT_OK);
  CHECK(phx_libcint_is_bound() == 0);
  CHECK(std::strcmp(phx_libcint_bound_path(), "") == 0);
  CHECK(phx_libcint_bind_library("/nonexistent/path/libcint_missing.so") ==
        PHX_LIBCINT_LOAD_FAILURE);

  const TestSystem sys = make_test_system();
  std::vector<double> out(static_cast<std::size_t>(sys.nao_sph * sys.nao_sph), 0.0);
  CHECK(phx_libcint_int1e(PHX_LIBCINT_1E_OVLP, 1, sys.atm.data(), sys.natm, sys.bas.data(),
                          sys.nbas, sys.nbas, sys.env.data(), static_cast<int64_t>(sys.env.size()),
                          1, out.data(),
                          static_cast<int64_t>(out.size())) == PHX_LIBCINT_NOT_BOUND);

  // Empty symbol table rejected.
  phx_libcint_symbol_table empty{};
  CHECK(phx_libcint_bind_table(&empty, "empty") == PHX_LIBCINT_INVALID_ARGUMENT);
  CHECK(phx_libcint_bind_table(nullptr, "null") == PHX_LIBCINT_INVALID_ARGUMENT);
}

void test_mock_cint_kernels() {
  phx_libcint_symbol_table tbl{};
  tbl.int1e_sph[PHX_LIBCINT_1E_OVLP] = &mock_int1e_ovlp_sph;
  tbl.int1e_sph[PHX_LIBCINT_1E_IPOVLP] = &mock_int1e_ipovlp_sph;
  tbl.int1e_sph[PHX_LIBCINT_1E_ECP_SCALAR] = &mock_ecp_scalar_sph;
  tbl.int2e_sph[PHX_LIBCINT_2E_ERI] = &mock_int2e_sph;
  tbl.int2e_sph[PHX_LIBCINT_2E_IP1] = &mock_int2e_ip1_sph;
  tbl.int2e_sph[PHX_LIBCINT_2E_IPIP1] = &mock_int2e_9comp_sph<0>;
  tbl.int2e_sph[PHX_LIBCINT_2E_IPVIP1] = &mock_int2e_9comp_sph<1>;
  tbl.int2e_sph[PHX_LIBCINT_2E_IP1IP2] = &mock_int2e_9comp_sph<2>;
  tbl.df_sph[PHX_LIBCINT_DF_3C2E] = &mock_int3c2e_sph;
  tbl.df_sph[PHX_LIBCINT_DF_2C2E] = &mock_int2c2e_sph;

  CHECK(phx_libcint_bind_table(&tbl, "mock-cint") == PHX_LIBCINT_OK);
  CHECK(phx_libcint_is_bound() == 1);
  CHECK(std::strcmp(phx_libcint_bound_path(), "mock-cint") == 0);
  CHECK(phx_libcint_has_symbol(PHX_LIBCINT_CAT_INT1E, PHX_LIBCINT_1E_OVLP, 1) == 1);
  CHECK(phx_libcint_has_symbol(PHX_LIBCINT_CAT_INT1E, PHX_LIBCINT_1E_OVLP, 0) == 0);
  CHECK(phx_libcint_has_symbol(PHX_LIBCINT_CAT_INT2E, PHX_LIBCINT_2E_ERI, 1) == 1);

  const TestSystem sys = make_test_system();
  const int nao = sys.nao_sph;

  // ABI invalid-input rejections while bound.
  std::vector<double> bad_out(4, 0.0);
  CHECK(phx_libcint_int1e(PHX_LIBCINT_1E_OVLP, 1, sys.atm.data(), sys.natm, sys.bas.data(),
                          sys.nbas, sys.nbas, sys.env.data(), static_cast<int64_t>(sys.env.size()),
                          1, bad_out.data(), 4) == PHX_LIBCINT_INVALID_ARGUMENT);
  CHECK(phx_libcint_int1e(PHX_LIBCINT_1E_OVLP, 0, sys.atm.data(), sys.natm, sys.bas.data(),
                          sys.nbas, sys.nbas, sys.env.data(), static_cast<int64_t>(sys.env.size()),
                          1, bad_out.data(), 4) == PHX_LIBCINT_SYMBOL_MISSING);

  // 1. Symmetric 1e overlap (1 thread vs 3 threads).
  std::vector<double> ovlp1(static_cast<std::size_t>(nao * nao), 0.0);
  std::vector<double> ovlp3(static_cast<std::size_t>(nao * nao), 0.0);
  CHECK(phx_libcint_int1e(PHX_LIBCINT_1E_OVLP, 1, sys.atm.data(), sys.natm, sys.bas.data(),
                          sys.nbas, sys.nbas, sys.env.data(), static_cast<int64_t>(sys.env.size()),
                          1, ovlp1.data(), static_cast<int64_t>(ovlp1.size())) == PHX_LIBCINT_OK);
  CHECK(phx_libcint_int1e(PHX_LIBCINT_1E_OVLP, 1, sys.atm.data(), sys.natm, sys.bas.data(),
                          sys.nbas, sys.nbas, sys.env.data(), static_cast<int64_t>(sys.env.size()),
                          3, ovlp3.data(), static_cast<int64_t>(ovlp3.size())) == PHX_LIBCINT_OK);
  for (int i = 0; i < nao; ++i) {
    for (int j = 0; j < nao; ++j) {
      CHECK_NEAR(ovlp1[i * nao + j], synth_w(i, j), 1e-15);
      CHECK_NEAR(ovlp3[i * nao + j], ovlp1[i * nao + j], 0.0);
    }
  }

  // 2. Asymmetric 3-component 1e ipovlp.
  std::vector<double> ipovlp(static_cast<std::size_t>(3 * nao * nao), 0.0);
  CHECK(phx_libcint_int1e(PHX_LIBCINT_1E_IPOVLP, 1, sys.atm.data(), sys.natm, sys.bas.data(),
                          sys.nbas, sys.nbas, sys.env.data(), static_cast<int64_t>(sys.env.size()),
                          2, ipovlp.data(), static_cast<int64_t>(ipovlp.size())) == PHX_LIBCINT_OK);
  for (int c = 0; c < 3; ++c) {
    for (int i = 0; i < nao; ++i) {
      for (int j = 0; j < nao; ++j) {
        const double expected = (c + 1) * 0.1 * (i + 1) - 0.03 * j;
        CHECK_NEAR(ipovlp[(c * nao + i) * nao + j], expected, 1e-15);
      }
    }
  }

  // 3. ECPscalar with ECP tail in bas + env[AS_ECPBAS_OFFSET / AS_NECPBAS].
  {
    std::vector<int32_t> bas_ecp = sys.bas;
    std::vector<double> env_ecp = sys.env;
    const int32_t pe = static_cast<int32_t>(env_ecp.size());
    env_ecp.push_back(1.5);
    const int32_t pc = static_cast<int32_t>(env_ecp.size());
    env_ecp.push_back(-2.25);
    // Local ECP channel (ANG_OF = -1, RADI_POWER = 2) on atom 1.
    bas_ecp.insert(bas_ecp.end(), {1, -1, 1, 2, 0, pe, pc, 0});
    env_ecp[PHX_LIBCINT_AS_ECPBAS_OFFSET] = static_cast<double>(sys.nbas);
    env_ecp[PHX_LIBCINT_AS_NECPBAS] = 1.0;
    std::vector<double> ecp_mat(static_cast<std::size_t>(nao * nao), 0.0);
    CHECK(phx_libcint_int1e(PHX_LIBCINT_1E_ECP_SCALAR, 1, sys.atm.data(), sys.natm, bas_ecp.data(),
                            sys.nbas + 1, sys.nbas, env_ecp.data(),
                            static_cast<int64_t>(env_ecp.size()), 2, ecp_mat.data(),
                            static_cast<int64_t>(ecp_mat.size())) == PHX_LIBCINT_OK);
    for (int i = 0; i < nao; ++i) {
      for (int j = 0; j < nao; ++j) {
        CHECK_NEAR(ecp_mat[i * nao + j], -2.25 * synth_w(i, j), 1e-15);
      }
    }
  }

  // 4. Dense 2e ERI with 8-fold symmetry (1 thread vs 4 threads).
  const std::size_t n4 = static_cast<std::size_t>(nao) * nao * nao * nao;
  std::vector<double> eri1(n4, 0.0);
  std::vector<double> eri4(n4, 0.0);
  CHECK(phx_libcint_int2e(PHX_LIBCINT_2E_ERI, 1, sys.atm.data(), sys.natm, sys.bas.data(), sys.nbas,
                          sys.env.data(), static_cast<int64_t>(sys.env.size()), 0.0, 1, eri1.data(),
                          static_cast<int64_t>(n4)) == PHX_LIBCINT_OK);
  CHECK(phx_libcint_int2e(PHX_LIBCINT_2E_ERI, 1, sys.atm.data(), sys.natm, sys.bas.data(), sys.nbas,
                          sys.env.data(), static_cast<int64_t>(sys.env.size()), 0.0, 4, eri4.data(),
                          static_cast<int64_t>(n4)) == PHX_LIBCINT_OK);
  for (int a = 0; a < nao; ++a) {
    for (int b = 0; b < nao; ++b) {
      for (int c = 0; c < nao; ++c) {
        for (int d = 0; d < nao; ++d) {
          const std::size_t idx = (((static_cast<std::size_t>(a) * nao + b) * nao + c) * nao) + d;
          const double expected = synth_eri(a, b, c, d);
          CHECK_NEAR(eri1[idx], expected, 1e-15);
          CHECK_NEAR(eri4[idx], eri1[idx], 0.0);
        }
      }
    }
  }

  // 5. Schwarz shell-pair bounds.
  std::vector<double> schwarz(static_cast<std::size_t>(sys.nbas * sys.nbas), 0.0);
  CHECK(phx_libcint_schwarz_bounds(1, sys.atm.data(), sys.natm, sys.bas.data(), sys.nbas,
                                   sys.env.data(), static_cast<int64_t>(sys.env.size()), 2,
                                   schwarz.data(),
                                   static_cast<int64_t>(schwarz.size())) == PHX_LIBCINT_OK);
  for (int i = 0; i < sys.nbas; ++i) {
    for (int j = 0; j < sys.nbas; ++j) {
      double max_diag = 0.0;
      for (int p = 0; p < sys.ao_dims[i]; ++p) {
        for (int q = 0; q < sys.ao_dims[j]; ++q) {
          const int a = sys.ao_offsets[i] + p;
          const int b = sys.ao_offsets[j] + q;
          max_diag = std::max(max_diag, std::abs(synth_eri(a, b, a, b)));
        }
      }
      CHECK_NEAR(schwarz[i * sys.nbas + j], std::sqrt(max_diag), 1e-15);
    }
  }

  // 6. Direct J/K with general NON-SYMMETRIC density D: 1 thread vs 4 threads vs naive contraction!
  std::vector<double> density(static_cast<std::size_t>(nao * nao), 0.0);
  for (int a = 0; a < nao; ++a) {
    for (int b = 0; b < nao; ++b) {
      density[a * nao + b] = 0.3 * std::sin(0.7 * (a + 1) + 0.4 * (b + 1)) + 0.05 * (a - b);
    }
  }
  std::vector<double> ref_j(static_cast<std::size_t>(nao * nao), 0.0);
  std::vector<double> ref_k(static_cast<std::size_t>(nao * nao), 0.0);
  for (int a = 0; a < nao; ++a) {
    for (int b = 0; b < nao; ++b) {
      for (int c = 0; c < nao; ++c) {
        for (int d = 0; d < nao; ++d) {
          const double e = synth_eri(a, b, c, d);
          ref_j[a * nao + b] += e * density[c * nao + d];
          ref_k[a * nao + c] += e * density[b * nao + d];
        }
      }
    }
  }
  std::vector<double> j1(static_cast<std::size_t>(nao * nao), 0.0);
  std::vector<double> k1(static_cast<std::size_t>(nao * nao), 0.0);
  std::vector<double> j4(static_cast<std::size_t>(nao * nao), 0.0);
  std::vector<double> k4(static_cast<std::size_t>(nao * nao), 0.0);
  int64_t retained = -1, screened = -1;
  CHECK(phx_libcint_direct_jk(1, sys.atm.data(), sys.natm, sys.bas.data(), sys.nbas, sys.env.data(),
                              static_cast<int64_t>(sys.env.size()), density.data(), nao, 0.0, 1,
                              j1.data(), k1.data(), &retained, &screened) == PHX_LIBCINT_OK);
  // 3 shells -> 6 unique pairs -> 21 unique canonical quartets.
  CHECK(retained == 21 && screened == 0);
  CHECK(phx_libcint_direct_jk(1, sys.atm.data(), sys.natm, sys.bas.data(), sys.nbas, sys.env.data(),
                              static_cast<int64_t>(sys.env.size()), density.data(), nao, 0.0, 4,
                              j4.data(), k4.data(), &retained, &screened) == PHX_LIBCINT_OK);
  CHECK(retained == 21 && screened == 0);
  for (int p = 0; p < nao * nao; ++p) {
    CHECK_NEAR(j1[p], ref_j[p], 1e-13);
    CHECK_NEAR(k1[p], ref_k[p], 1e-13);
    CHECK_NEAR(j4[p], ref_j[p], 1e-13);
    CHECK_NEAR(k4[p], ref_k[p], 1e-13);
  }
  // Screening threshold high enough to prune some quartets.
  int64_t retained_s = 0, screened_s = 0;
  std::vector<double> js(static_cast<std::size_t>(nao * nao), 0.0);
  std::vector<double> ks(static_cast<std::size_t>(nao * nao), 0.0);
  CHECK(phx_libcint_direct_jk(1, sys.atm.data(), sys.natm, sys.bas.data(), sys.nbas, sys.env.data(),
                              static_cast<int64_t>(sys.env.size()), density.data(), nao, 0.2, 2,
                              js.data(), ks.data(), &retained_s, &screened_s) == PHX_LIBCINT_OK);
  CHECK(retained_s + screened_s == 21);
  CHECK(screened_s > 0);

  // 7. Direct J/K 1st & 2nd nuclear JVP parity against naive full-tensor contraction!
  const double dpos1[6] = {0.3, -0.5, 0.2, -0.4, 0.1, 0.7};
  const double dpos2[6] = {-0.2, 0.6, -0.1, 0.5, -0.3, 0.4};
  int ao_atom[9] = {0, 0, 0, 0, 1, 1, 1, 1, 1};

  std::vector<double> dj_ref(static_cast<std::size_t>(nao * nao), 0.0);
  std::vector<double> dk_ref(static_cast<std::size_t>(nao * nao), 0.0);
  for (int a = 0; a < nao; ++a) {
    for (int b = 0; b < nao; ++b) {
      for (int c = 0; c < nao; ++c) {
        for (int d = 0; d < nao; ++d) {
          double deri = 0.0;
          for (int x = 0; x < 3; ++x) {
            deri -= dpos1[ao_atom[a] * 3 + x] * synth_ip1(x, a, b, c, d);
            deri -= dpos1[ao_atom[b] * 3 + x] * synth_ip1(x, b, a, c, d);
            deri -= dpos1[ao_atom[c] * 3 + x] * synth_ip1(x, c, d, a, b);
            deri -= dpos1[ao_atom[d] * 3 + x] * synth_ip1(x, d, c, a, b);
          }
          dj_ref[a * nao + b] += deri * density[c * nao + d];
          dk_ref[a * nao + c] += deri * density[b * nao + d];
        }
      }
    }
  }
  std::vector<double> dj_got(static_cast<std::size_t>(nao * nao), 0.0);
  std::vector<double> dk_got(static_cast<std::size_t>(nao * nao), 0.0);
  CHECK(phx_libcint_direct_jk_jvp1(1, sys.atm.data(), sys.natm, sys.bas.data(), sys.nbas,
                                   sys.env.data(), static_cast<int64_t>(sys.env.size()),
                                   density.data(), nao, dpos1, 0.0, 2, dj_got.data(),
                                   dk_got.data()) == PHX_LIBCINT_OK);
  for (int p = 0; p < nao * nao; ++p) {
    CHECK_NEAR(dj_got[p], dj_ref[p], 1e-12);
    CHECK_NEAR(dk_got[p], dk_ref[p], 1e-12);
  }

  std::vector<double> ddj_ref(static_cast<std::size_t>(nao * nao), 0.0);
  std::vector<double> ddk_ref(static_cast<std::size_t>(nao * nao), 0.0);
  for (int a = 0; a < nao; ++a) {
    for (int b = 0; b < nao; ++b) {
      for (int c = 0; c < nao; ++c) {
        for (int d = 0; d < nao; ++d) {
          double d2 = 0.0;
          for (int x = 0; x < 3; ++x) {
            for (int y = 0; y < 3; ++y) {
              // 4 ipip1
              d2 += dpos1[ao_atom[a] * 3 + x] * dpos2[ao_atom[a] * 3 + y] *
                    synth_9(0, x, y, a, b, c, d);
              d2 += dpos1[ao_atom[b] * 3 + x] * dpos2[ao_atom[b] * 3 + y] *
                    synth_9(0, x, y, b, a, c, d);
              d2 += dpos1[ao_atom[c] * 3 + x] * dpos2[ao_atom[c] * 3 + y] *
                    synth_9(0, x, y, c, d, a, b);
              d2 += dpos1[ao_atom[d] * 3 + x] * dpos2[ao_atom[d] * 3 + y] *
                    synth_9(0, x, y, d, c, a, b);
              // 4 ipvip1
              d2 += dpos1[ao_atom[a] * 3 + x] * dpos2[ao_atom[b] * 3 + y] *
                    synth_9(1, x, y, a, b, c, d);
              d2 += dpos1[ao_atom[b] * 3 + x] * dpos2[ao_atom[a] * 3 + y] *
                    synth_9(1, x, y, b, a, c, d);
              d2 += dpos1[ao_atom[c] * 3 + x] * dpos2[ao_atom[d] * 3 + y] *
                    synth_9(1, x, y, c, d, a, b);
              d2 += dpos1[ao_atom[d] * 3 + x] * dpos2[ao_atom[c] * 3 + y] *
                    synth_9(1, x, y, d, c, a, b);
              // 8 ip1ip2
              d2 += dpos1[ao_atom[a] * 3 + x] * dpos2[ao_atom[c] * 3 + y] *
                    synth_9(2, x, y, a, b, c, d);
              d2 += dpos1[ao_atom[a] * 3 + x] * dpos2[ao_atom[d] * 3 + y] *
                    synth_9(2, x, y, a, b, d, c);
              d2 += dpos1[ao_atom[b] * 3 + x] * dpos2[ao_atom[c] * 3 + y] *
                    synth_9(2, x, y, b, a, c, d);
              d2 += dpos1[ao_atom[b] * 3 + x] * dpos2[ao_atom[d] * 3 + y] *
                    synth_9(2, x, y, b, a, d, c);
              d2 += dpos1[ao_atom[c] * 3 + x] * dpos2[ao_atom[a] * 3 + y] *
                    synth_9(2, x, y, c, d, a, b);
              d2 += dpos1[ao_atom[c] * 3 + x] * dpos2[ao_atom[b] * 3 + y] *
                    synth_9(2, x, y, c, d, b, a);
              d2 += dpos1[ao_atom[d] * 3 + x] * dpos2[ao_atom[a] * 3 + y] *
                    synth_9(2, x, y, d, c, a, b);
              d2 += dpos1[ao_atom[d] * 3 + x] * dpos2[ao_atom[b] * 3 + y] *
                    synth_9(2, x, y, d, c, b, a);
            }
          }
          ddj_ref[a * nao + b] += d2 * density[c * nao + d];
          ddk_ref[a * nao + c] += d2 * density[b * nao + d];
        }
      }
    }
  }
  std::vector<double> ddj_got(static_cast<std::size_t>(nao * nao), 0.0);
  std::vector<double> ddk_got(static_cast<std::size_t>(nao * nao), 0.0);
  CHECK(phx_libcint_direct_jk_jvp2(1, sys.atm.data(), sys.natm, sys.bas.data(), sys.nbas,
                                   sys.env.data(), static_cast<int64_t>(sys.env.size()),
                                   density.data(), nao, dpos1, dpos2, 0.0, 2, ddj_got.data(),
                                   ddk_got.data()) == PHX_LIBCINT_OK);
  for (int p = 0; p < nao * nao; ++p) {
    CHECK_NEAR(ddj_got[p], ddj_ref[p], 1e-11);
    CHECK_NEAR(ddk_got[p], ddk_ref[p], 1e-11);
  }

  // 8. 3c2e and 2c2e density-fitting scatter.
  {
    std::vector<int32_t> bas_df = sys.bas;
    std::vector<double> env_df = sys.env;
    // Append 2 auxiliary shells: s (1 fn) + p (3 fns) -> naux = 4.
    const int32_t pe0 = static_cast<int32_t>(env_df.size());
    env_df.push_back(1.8);
    const int32_t pc0 = static_cast<int32_t>(env_df.size());
    env_df.push_back(1.0);
    bas_df.insert(bas_df.end(), {0, 0, 1, 1, 0, pe0, pc0, 0});
    const int32_t pe1 = static_cast<int32_t>(env_df.size());
    env_df.push_back(0.9);
    const int32_t pc1 = static_cast<int32_t>(env_df.size());
    env_df.push_back(1.0);
    bas_df.insert(bas_df.end(), {1, 1, 1, 1, 0, pe1, pc1, 0});
    const int naux = 4;
    std::vector<double> out3c(static_cast<std::size_t>(naux * nao * nao), 0.0);
    CHECK(phx_libcint_int3c2e(PHX_LIBCINT_DF_3C2E, 1, sys.atm.data(), sys.natm, bas_df.data(),
                              sys.nbas, 2, env_df.data(), static_cast<int64_t>(env_df.size()), 2,
                              out3c.data(), static_cast<int64_t>(out3c.size())) == PHX_LIBCINT_OK);
    for (int p = 0; p < naux; ++p) {
      for (int a = 0; a < nao; ++a) {
        for (int b = 0; b < nao; ++b) {
          const double expected = synth_w(a, b) * (1.0 + 0.1 * static_cast<double>(nao + p));
          CHECK_NEAR(out3c[(p * nao + a) * nao + b], expected, 1e-15);
        }
      }
    }
    // 2c2e on auxiliary shells alone.
    const int32_t* bas_aux =
        bas_df.data() + static_cast<std::size_t>(sys.nbas) * PHX_LIBCINT_BAS_SLOTS;
    std::vector<double> out2c(static_cast<std::size_t>(naux * naux), 0.0);
    CHECK(phx_libcint_int2c2e(PHX_LIBCINT_DF_2C2E, 1, sys.atm.data(), sys.natm, bas_aux, 2,
                              env_df.data(), static_cast<int64_t>(env_df.size()), 2, out2c.data(),
                              static_cast<int64_t>(out2c.size())) == PHX_LIBCINT_OK);
    for (int p = 0; p < naux; ++p) {
      for (int q = 0; q < naux; ++q) {
        const double expected = synth_w(p, q) + (p == q ? 0.5 : 0.0);
        CHECK_NEAR(out2c[p * naux + q], expected, 1e-15);
      }
    }
  }

  CHECK(phx_libcint_unbind_library() == PHX_LIBCINT_OK);
}

// ---------------------------------------------------------------------------
// Regression tests for Wave 7 audit fixes
// ---------------------------------------------------------------------------

std::atomic<int> g_hetero_cache_hits{0};
std::atomic<int> g_int2c2e_opt_query_ok{0};
std::atomic<int> g_int2c2e_opt_exec_ok{0};
int g_opt_sentinel_storage = 42;

// NOLINTBEGIN(readability-non-const-parameter)
void mock_opt_init(void** opt, int*, int, int*, int, double*) {
  *opt = static_cast<void*>(&g_opt_sentinel_storage);
}

void mock_opt_del(void** opt) { *opt = nullptr; }

int mock_hetero_cache_int2e_sph(double* out, int* dims, int* shls, int*, int, int* bas, int,
                                double*, void*, double* cache) {
  const bool off_diag = !(shls[0] == shls[1] && shls[1] == shls[2] && shls[2] == shls[3]);
  const int needed = off_diag ? 4096 : 16;
  if (out == nullptr) return needed;
  if (cache == nullptr) return 0;
  // Touch the full requested cache range so ASan/heap checks detect any under-allocation.
  cache[0] = 1.0;
  cache[needed - 1] = 2.0;
  if (off_diag && cache[0] + cache[needed - 1] == 3.0) {
    g_hetero_cache_hits.fetch_add(1, std::memory_order_relaxed);
  }
  const int di = dims[0], dj = dims[1], dk = dims[2], dl = dims[3];
  const int oi = bas_ao_offset_sph(bas, shls[0]);
  const int oj = bas_ao_offset_sph(bas, shls[1]);
  const int ok = bas_ao_offset_sph(bas, shls[2]);
  const int ol = bas_ao_offset_sph(bas, shls[3]);
  int idx = 0;
  for (int l = 0; l < dl; ++l) {
    for (int k = 0; k < dk; ++k) {
      for (int j = 0; j < dj; ++j) {
        for (int i = 0; i < di; ++i) {
          out[idx++] = synth_eri(oi + i, oj + j, ok + k, ol + l);
        }
      }
    }
  }
  return 1;
}

int mock_opt_checking_int2c2e_sph(double* out, int* dims, int* shls, int*, int, int* bas, int,
                                  double*, void* opt, double* cache) {
  const bool off_diag = (shls[0] != shls[1]);
  const int needed = off_diag ? 2048 : 8;
  if (out == nullptr) {
    if (opt == static_cast<void*>(&g_opt_sentinel_storage)) {
      g_int2c2e_opt_query_ok.fetch_add(1, std::memory_order_relaxed);
    }
    return needed;
  }
  if (opt == static_cast<void*>(&g_opt_sentinel_storage)) {
    g_int2c2e_opt_exec_ok.fetch_add(1, std::memory_order_relaxed);
  }
  if (cache == nullptr) return 0;
  cache[0] = 1.0;
  cache[needed - 1] = 2.0;
  const int di = dims[0], dj = dims[1];
  const int oi = bas_ao_offset_sph(bas, shls[0]);
  const int oj = bas_ao_offset_sph(bas, shls[1]);
  for (int j = 0; j < dj; ++j) {
    for (int i = 0; i < di; ++i) {
      out[j * di + i] = synth_w(oi + i, oj + j);
    }
  }
  return 1;
}
// NOLINTEND(readability-non-const-parameter)

void test_heterogeneous_cache_and_int2c2e_opt() {
  g_hetero_cache_hits.store(0);
  g_int2c2e_opt_query_ok.store(0);
  g_int2c2e_opt_exec_ok.store(0);

  phx_libcint_symbol_table tbl{};
  tbl.int2e_sph[PHX_LIBCINT_2E_ERI] = &mock_hetero_cache_int2e_sph;
  tbl.df_sph[PHX_LIBCINT_DF_2C2E] = &mock_opt_checking_int2c2e_sph;
  tbl.int2c2e_opt_init = &mock_opt_init;
  tbl.opt_del = &mock_opt_del;
  CHECK(phx_libcint_bind_table(&tbl, "hetero-cache-mock") == PHX_LIBCINT_OK);

  const TestSystem sys = make_test_system();
  const int nao = sys.nao_sph;
  std::vector<double> density(static_cast<std::size_t>(nao * nao), 0.1);
  std::vector<double> out_j(static_cast<std::size_t>(nao * nao), 0.0);
  std::vector<double> out_k(static_cast<std::size_t>(nao * nao), 0.0);
  CHECK(phx_libcint_direct_jk(1, sys.atm.data(), sys.natm, sys.bas.data(), sys.nbas, sys.env.data(),
                              static_cast<int64_t>(sys.env.size()), density.data(), nao, 0.0, 2,
                              out_j.data(), out_k.data(), nullptr, nullptr) == PHX_LIBCINT_OK);
  CHECK(g_hetero_cache_hits.load() > 0);

  std::vector<double> out2c(static_cast<std::size_t>(nao * nao), 0.0);
  CHECK(phx_libcint_int2c2e(PHX_LIBCINT_DF_2C2E, 1, sys.atm.data(), sys.natm, sys.bas.data(),
                            sys.nbas, sys.env.data(), static_cast<int64_t>(sys.env.size()), 2,
                            out2c.data(), static_cast<int64_t>(out2c.size())) == PHX_LIBCINT_OK);
  CHECK(g_int2c2e_opt_query_ok.load() > 0);
  CHECK(g_int2c2e_opt_exec_ok.load() > 0);
  CHECK(phx_libcint_unbind_library() == PHX_LIBCINT_OK);
}

void test_is_sph_order_and_ecp_zeta_validation() {
  const TestSystem sys = make_test_system();
  const int nao = sys.nao_sph;
  std::vector<double> mat(static_cast<std::size_t>(nao * nao), 0.0);
  std::vector<double> mat2(static_cast<std::size_t>(nao * nao), 0.0);
  std::vector<double> grad(static_cast<std::size_t>(sys.natm * 3), 0.0);
  const double dpos[6] = {0.1, 0.2, 0.3, -0.1, -0.2, -0.3};

  // Unbound: invalid is_sph must return PHX_LIBCINT_INVALID_ARGUMENT (not NOT_BOUND).
  CHECK(phx_libcint_unbind_library() == PHX_LIBCINT_OK);
  for (int32_t bad_sph : {2, -1}) {
    CHECK(phx_libcint_int1e(PHX_LIBCINT_1E_OVLP, bad_sph, sys.atm.data(), sys.natm, sys.bas.data(),
                            sys.nbas, sys.nbas, sys.env.data(),
                            static_cast<int64_t>(sys.env.size()), 1, mat.data(),
                            static_cast<int64_t>(mat.size())) == PHX_LIBCINT_INVALID_ARGUMENT);
    CHECK(phx_libcint_schwarz_bounds(bad_sph, sys.atm.data(), sys.natm, sys.bas.data(), sys.nbas,
                                     sys.env.data(), static_cast<int64_t>(sys.env.size()), 1,
                                     mat.data(),
                                     sys.nbas * sys.nbas) == PHX_LIBCINT_INVALID_ARGUMENT);
    CHECK(phx_libcint_int2e(PHX_LIBCINT_2E_ERI, bad_sph, sys.atm.data(), sys.natm, sys.bas.data(),
                            sys.nbas, sys.env.data(), static_cast<int64_t>(sys.env.size()), 0.0, 1,
                            mat.data(), 1) == PHX_LIBCINT_INVALID_ARGUMENT);
    CHECK(phx_libcint_direct_jk(bad_sph, sys.atm.data(), sys.natm, sys.bas.data(), sys.nbas,
                                sys.env.data(), static_cast<int64_t>(sys.env.size()), mat.data(),
                                nao, 0.0, 1, mat.data(), mat2.data(), nullptr,
                                nullptr) == PHX_LIBCINT_INVALID_ARGUMENT);
    CHECK(phx_libcint_direct_jk_jvp1(bad_sph, sys.atm.data(), sys.natm, sys.bas.data(), sys.nbas,
                                     sys.env.data(), static_cast<int64_t>(sys.env.size()),
                                     mat.data(), nao, dpos, 0.0, 1, mat.data(),
                                     mat2.data()) == PHX_LIBCINT_INVALID_ARGUMENT);
    CHECK(phx_libcint_direct_jk_jvp2(bad_sph, sys.atm.data(), sys.natm, sys.bas.data(), sys.nbas,
                                     sys.env.data(), static_cast<int64_t>(sys.env.size()),
                                     mat.data(), nao, dpos, dpos, 0.0, 1, mat.data(),
                                     mat2.data()) == PHX_LIBCINT_INVALID_ARGUMENT);
    CHECK(phx_libcint_direct_jk_vjp(bad_sph, sys.atm.data(), sys.natm, sys.bas.data(), sys.nbas,
                                    sys.env.data(), static_cast<int64_t>(sys.env.size()),
                                    mat.data(), mat.data(), mat2.data(), nao, 0.0, 1,
                                    grad.data()) == PHX_LIBCINT_INVALID_ARGUMENT);
    CHECK(phx_libcint_int3c2e(PHX_LIBCINT_DF_3C2E, bad_sph, sys.atm.data(), sys.natm,
                              sys.bas.data(), 2, 1, sys.env.data(),
                              static_cast<int64_t>(sys.env.size()), 1, mat.data(),
                              1) == PHX_LIBCINT_INVALID_ARGUMENT);
    CHECK(phx_libcint_int2c2e(PHX_LIBCINT_DF_2C2E, bad_sph, sys.atm.data(), sys.natm,
                              sys.bas.data(), sys.nbas, sys.env.data(),
                              static_cast<int64_t>(sys.env.size()), 1, mat.data(),
                              static_cast<int64_t>(mat.size())) == PHX_LIBCINT_INVALID_ARGUMENT);
  }

  // Bind sph-only symbols; invalid is_sph must still return INVALID_ARGUMENT (not SYMBOL_MISSING).
  phx_libcint_symbol_table tbl{};
  tbl.int1e_sph[PHX_LIBCINT_1E_OVLP] = &mock_int1e_ovlp_sph;
  tbl.int1e_sph[PHX_LIBCINT_1E_ECP_SCALAR] = &mock_ecp_scalar_sph;
  CHECK(phx_libcint_bind_table(&tbl, "val-mock") == PHX_LIBCINT_OK);
  CHECK(phx_libcint_int1e(PHX_LIBCINT_1E_OVLP, 2, sys.atm.data(), sys.natm, sys.bas.data(),
                          sys.nbas, sys.nbas, sys.env.data(), static_cast<int64_t>(sys.env.size()),
                          1, mat.data(),
                          static_cast<int64_t>(mat.size())) == PHX_LIBCINT_INVALID_ARGUMENT);

  // Gaussian nuclear zeta (nuc_mod == 2) bounds check.
  {
    std::vector<int32_t> atm_bad = sys.atm;
    std::vector<double> env_ok = sys.env;
    const int32_t zeta_ptr = static_cast<int32_t>(env_ok.size());
    env_ok.push_back(1.25);
    atm_bad[PHX_LIBCINT_NUC_MOD_OF] = 2;
    atm_bad[PHX_LIBCINT_PTR_ZETA] = static_cast<int32_t>(env_ok.size());  // out of bounds
    CHECK(phx_libcint_int1e(PHX_LIBCINT_1E_OVLP, 1, atm_bad.data(), sys.natm, sys.bas.data(),
                            sys.nbas, sys.nbas, env_ok.data(), static_cast<int64_t>(env_ok.size()),
                            1, mat.data(),
                            static_cast<int64_t>(mat.size())) == PHX_LIBCINT_INVALID_INPUT);
    atm_bad[PHX_LIBCINT_PTR_ZETA] = zeta_ptr;
    env_ok[static_cast<std::size_t>(zeta_ptr)] = -0.5;
    CHECK(phx_libcint_int1e(PHX_LIBCINT_1E_OVLP, 1, atm_bad.data(), sys.natm, sys.bas.data(),
                            sys.nbas, sys.nbas, env_ok.data(), static_cast<int64_t>(env_ok.size()),
                            1, mat.data(),
                            static_cast<int64_t>(mat.size())) == PHX_LIBCINT_INVALID_INPUT);
    env_ok[static_cast<std::size_t>(zeta_ptr)] = 1.25;
    CHECK(phx_libcint_int1e(PHX_LIBCINT_1E_OVLP, 1, atm_bad.data(), sys.natm, sys.bas.data(),
                            sys.nbas, sys.nbas, env_ok.data(), static_cast<int64_t>(env_ok.size()),
                            1, mat.data(), static_cast<int64_t>(mat.size())) == PHX_LIBCINT_OK);
  }

  // ECP tail validation (AS_ECPBAS_OFFSET, AS_NECPBAS, AS_RINV_ORIG_ATOM).
  {
    std::vector<int32_t> bas_ecp = sys.bas;
    std::vector<double> env_ecp = sys.env;
    const int32_t pe = static_cast<int32_t>(env_ecp.size());
    env_ecp.push_back(1.5);
    const int32_t pc = static_cast<int32_t>(env_ecp.size());
    env_ecp.push_back(-2.25);
    bas_ecp.insert(bas_ecp.end(), {1, -1, 1, 2, 0, pe, pc, 0});

    auto call_ecp = [&](const std::vector<double>& env_case) {
      return phx_libcint_int1e(PHX_LIBCINT_1E_ECP_SCALAR, 1, sys.atm.data(), sys.natm,
                               bas_ecp.data(), sys.nbas + 1, sys.nbas, env_case.data(),
                               static_cast<int64_t>(env_case.size()), 1, mat.data(),
                               static_cast<int64_t>(mat.size()));
    };

    // offset < nbas_ao
    auto env_bad = env_ecp;
    env_bad[PHX_LIBCINT_AS_ECPBAS_OFFSET] = static_cast<double>(sys.nbas - 1);
    env_bad[PHX_LIBCINT_AS_NECPBAS] = 1.0;
    CHECK(call_ecp(env_bad) == PHX_LIBCINT_INVALID_INPUT);

    // non-integral offset
    env_bad = env_ecp;
    env_bad[PHX_LIBCINT_AS_ECPBAS_OFFSET] = static_cast<double>(sys.nbas) + 0.5;
    env_bad[PHX_LIBCINT_AS_NECPBAS] = 1.0;
    CHECK(call_ecp(env_bad) == PHX_LIBCINT_INVALID_INPUT);

    // offset + necp > nbas_total
    env_bad = env_ecp;
    env_bad[PHX_LIBCINT_AS_ECPBAS_OFFSET] = static_cast<double>(sys.nbas);
    env_bad[PHX_LIBCINT_AS_NECPBAS] = 2.0;
    CHECK(call_ecp(env_bad) == PHX_LIBCINT_INVALID_INPUT);

    // negative necp
    env_bad = env_ecp;
    env_bad[PHX_LIBCINT_AS_ECPBAS_OFFSET] = static_cast<double>(sys.nbas);
    env_bad[PHX_LIBCINT_AS_NECPBAS] = -1.0;
    CHECK(call_ecp(env_bad) == PHX_LIBCINT_INVALID_INPUT);

    // AS_RINV_ORIG_ATOM out of [0, natm)
    env_bad = std::move(env_ecp);
    env_bad[PHX_LIBCINT_AS_ECPBAS_OFFSET] = static_cast<double>(sys.nbas);
    env_bad[PHX_LIBCINT_AS_NECPBAS] = 1.0;
    env_bad[PHX_LIBCINT_AS_RINV_ORIG_ATOM] = static_cast<double>(sys.natm);
    CHECK(call_ecp(env_bad) == PHX_LIBCINT_INVALID_INPUT);
    env_bad[PHX_LIBCINT_AS_RINV_ORIG_ATOM] = -1.0;
    CHECK(call_ecp(env_bad) == PHX_LIBCINT_INVALID_INPUT);
  }
  CHECK(phx_libcint_unbind_library() == PHX_LIBCINT_OK);
}

void test_conservative_screened_derivatives_and_vjp() {
  phx_libcint_symbol_table tbl{};
  tbl.int2e_sph[PHX_LIBCINT_2E_ERI] = &mock_int2e_sph;
  tbl.int2e_sph[PHX_LIBCINT_2E_IP1] = &mock_int2e_ip1_sph;
  tbl.int2e_sph[PHX_LIBCINT_2E_IPIP1] = &mock_int2e_9comp_sph<0>;
  tbl.int2e_sph[PHX_LIBCINT_2E_IPVIP1] = &mock_int2e_9comp_sph<1>;
  tbl.int2e_sph[PHX_LIBCINT_2E_IP1IP2] = &mock_int2e_9comp_sph<2>;
  CHECK(phx_libcint_bind_table(&tbl, "screen-deriv-mock") == PHX_LIBCINT_OK);

  const TestSystem sys = make_test_system();
  const int nao = sys.nao_sph;
  const double threshold = 0.2;

  std::vector<double> q(static_cast<std::size_t>(sys.nbas * sys.nbas), 0.0);
  CHECK(phx_libcint_schwarz_bounds(1, sys.atm.data(), sys.natm, sys.bas.data(), sys.nbas,
                                   sys.env.data(), static_cast<int64_t>(sys.env.size()), 2,
                                   q.data(), static_cast<int64_t>(q.size())) == PHX_LIBCINT_OK);

  int ao_shell[9] = {0, 1, 1, 1, 2, 2, 2, 2, 2};
  int ao_atom[9] = {0, 0, 0, 0, 1, 1, 1, 1, 1};
  auto kept = [&](int a, int b, int c, int d) -> bool {
    const int si = ao_shell[a], sj = ao_shell[b], sk = ao_shell[c], sl = ao_shell[d];
    return q[static_cast<std::size_t>(si) * sys.nbas + sj] *
               q[static_cast<std::size_t>(sk) * sys.nbas + sl] >=
           threshold;
  };

  // Verify dense screened IP1 matches exact masked synth_ip1.
  const std::size_t n4 = static_cast<std::size_t>(nao) * nao * nao * nao;
  std::vector<double> ip1_scr(3 * n4, 0.0);
  CHECK(phx_libcint_int2e(PHX_LIBCINT_2E_IP1, 1, sys.atm.data(), sys.natm, sys.bas.data(), sys.nbas,
                          sys.env.data(), static_cast<int64_t>(sys.env.size()), threshold, 2,
                          ip1_scr.data(), static_cast<int64_t>(ip1_scr.size())) == PHX_LIBCINT_OK);
  for (int comp = 0; comp < 3; ++comp) {
    for (int a = 0; a < nao; ++a) {
      for (int b = 0; b < nao; ++b) {
        for (int c = 0; c < nao; ++c) {
          for (int d = 0; d < nao; ++d) {
            const std::size_t idx = static_cast<std::size_t>(comp) * n4 +
                                    (((static_cast<std::size_t>(a) * nao + b) * nao + c) * nao) + d;
            const double expected = kept(a, b, c, d) ? synth_ip1(comp, a, b, c, d) : 0.0;
            CHECK_NEAR(ip1_scr[idx], expected, 1e-14);
          }
        }
      }
    }
  }

  // Non-symmetric density & cotangents for direct_jk_jvp1, direct_jk_jvp2, direct_jk_vjp.
  std::vector<double> density(static_cast<std::size_t>(nao * nao), 0.0);
  std::vector<double> ct_j(static_cast<std::size_t>(nao * nao), 0.0);
  std::vector<double> ct_k(static_cast<std::size_t>(nao * nao), 0.0);
  for (int a = 0; a < nao; ++a) {
    for (int b = 0; b < nao; ++b) {
      density[a * nao + b] = 0.25 * std::sin(0.5 * (a + 1) + 0.3 * (b + 1)) + 0.04 * (a - b);
      ct_j[a * nao + b] = 0.31 * std::cos(0.6 * (a + 1) - 0.2 * (b + 1)) + 0.03 * (2 * a - b);
      ct_k[a * nao + b] = -0.19 * std::sin(0.4 * (a + 1) + 0.7 * (b + 1)) + 0.05 * (a - 2 * b);
    }
  }
  const double dpos1[6] = {0.3, -0.5, 0.2, -0.4, 0.1, 0.7};
  const double dpos2[6] = {-0.2, 0.6, -0.1, 0.5, -0.3, 0.4};

  std::vector<double> dj_ref(static_cast<std::size_t>(nao * nao), 0.0);
  std::vector<double> dk_ref(static_cast<std::size_t>(nao * nao), 0.0);
  std::vector<double> ddj_ref(static_cast<std::size_t>(nao * nao), 0.0);
  std::vector<double> ddk_ref(static_cast<std::size_t>(nao * nao), 0.0);
  for (int a = 0; a < nao; ++a) {
    for (int b = 0; b < nao; ++b) {
      for (int c = 0; c < nao; ++c) {
        for (int d = 0; d < nao; ++d) {
          if (!kept(a, b, c, d)) continue;
          double deri = 0.0;
          double d2 = 0.0;
          for (int x = 0; x < 3; ++x) {
            deri -= dpos1[ao_atom[a] * 3 + x] * synth_ip1(x, a, b, c, d);
            deri -= dpos1[ao_atom[b] * 3 + x] * synth_ip1(x, b, a, c, d);
            deri -= dpos1[ao_atom[c] * 3 + x] * synth_ip1(x, c, d, a, b);
            deri -= dpos1[ao_atom[d] * 3 + x] * synth_ip1(x, d, c, a, b);
            for (int y = 0; y < 3; ++y) {
              d2 += dpos1[ao_atom[a] * 3 + x] * dpos2[ao_atom[a] * 3 + y] *
                    synth_9(0, x, y, a, b, c, d);
              d2 += dpos1[ao_atom[b] * 3 + x] * dpos2[ao_atom[b] * 3 + y] *
                    synth_9(0, x, y, b, a, c, d);
              d2 += dpos1[ao_atom[c] * 3 + x] * dpos2[ao_atom[c] * 3 + y] *
                    synth_9(0, x, y, c, d, a, b);
              d2 += dpos1[ao_atom[d] * 3 + x] * dpos2[ao_atom[d] * 3 + y] *
                    synth_9(0, x, y, d, c, a, b);
              d2 += dpos1[ao_atom[a] * 3 + x] * dpos2[ao_atom[b] * 3 + y] *
                    synth_9(1, x, y, a, b, c, d);
              d2 += dpos1[ao_atom[b] * 3 + x] * dpos2[ao_atom[a] * 3 + y] *
                    synth_9(1, x, y, b, a, c, d);
              d2 += dpos1[ao_atom[c] * 3 + x] * dpos2[ao_atom[d] * 3 + y] *
                    synth_9(1, x, y, c, d, a, b);
              d2 += dpos1[ao_atom[d] * 3 + x] * dpos2[ao_atom[c] * 3 + y] *
                    synth_9(1, x, y, d, c, a, b);
              d2 += dpos1[ao_atom[a] * 3 + x] * dpos2[ao_atom[c] * 3 + y] *
                    synth_9(2, x, y, a, b, c, d);
              d2 += dpos1[ao_atom[a] * 3 + x] * dpos2[ao_atom[d] * 3 + y] *
                    synth_9(2, x, y, a, b, d, c);
              d2 += dpos1[ao_atom[b] * 3 + x] * dpos2[ao_atom[c] * 3 + y] *
                    synth_9(2, x, y, b, a, c, d);
              d2 += dpos1[ao_atom[b] * 3 + x] * dpos2[ao_atom[d] * 3 + y] *
                    synth_9(2, x, y, b, a, d, c);
              d2 += dpos1[ao_atom[c] * 3 + x] * dpos2[ao_atom[a] * 3 + y] *
                    synth_9(2, x, y, c, d, a, b);
              d2 += dpos1[ao_atom[c] * 3 + x] * dpos2[ao_atom[b] * 3 + y] *
                    synth_9(2, x, y, c, d, b, a);
              d2 += dpos1[ao_atom[d] * 3 + x] * dpos2[ao_atom[a] * 3 + y] *
                    synth_9(2, x, y, d, c, a, b);
              d2 += dpos1[ao_atom[d] * 3 + x] * dpos2[ao_atom[b] * 3 + y] *
                    synth_9(2, x, y, d, c, b, a);
            }
          }
          dj_ref[a * nao + b] += deri * density[c * nao + d];
          dk_ref[a * nao + c] += deri * density[b * nao + d];
          ddj_ref[a * nao + b] += d2 * density[c * nao + d];
          ddk_ref[a * nao + c] += d2 * density[b * nao + d];
        }
      }
    }
  }

  std::vector<double> dj_got(static_cast<std::size_t>(nao * nao), 0.0);
  std::vector<double> dk_got(static_cast<std::size_t>(nao * nao), 0.0);
  std::vector<double> ddj_got(static_cast<std::size_t>(nao * nao), 0.0);
  std::vector<double> ddk_got(static_cast<std::size_t>(nao * nao), 0.0);
  CHECK(phx_libcint_direct_jk_jvp1(1, sys.atm.data(), sys.natm, sys.bas.data(), sys.nbas,
                                   sys.env.data(), static_cast<int64_t>(sys.env.size()),
                                   density.data(), nao, dpos1, threshold, 2, dj_got.data(),
                                   dk_got.data()) == PHX_LIBCINT_OK);
  CHECK(phx_libcint_direct_jk_jvp2(1, sys.atm.data(), sys.natm, sys.bas.data(), sys.nbas,
                                   sys.env.data(), static_cast<int64_t>(sys.env.size()),
                                   density.data(), nao, dpos1, dpos2, threshold, 2, ddj_got.data(),
                                   ddk_got.data()) == PHX_LIBCINT_OK);
  for (int p = 0; p < nao * nao; ++p) {
    CHECK_NEAR(dj_got[p], dj_ref[p], 1e-12);
    CHECK_NEAR(dk_got[p], dk_ref[p], 1e-12);
    CHECK_NEAR(ddj_got[p], ddj_ref[p], 1e-11);
    CHECK_NEAR(ddk_got[p], ddk_ref[p], 1e-11);
  }

  // Exact VJP adjoint identity <grad_R, dR> == <ct_j, dJ> + <ct_k, dK> for both 0.0 and threshold!
  for (double thr : {0.0, threshold}) {
    std::vector<double> dj_t(static_cast<std::size_t>(nao * nao), 0.0);
    std::vector<double> dk_t(static_cast<std::size_t>(nao * nao), 0.0);
    CHECK(phx_libcint_direct_jk_jvp1(1, sys.atm.data(), sys.natm, sys.bas.data(), sys.nbas,
                                     sys.env.data(), static_cast<int64_t>(sys.env.size()),
                                     density.data(), nao, dpos1, thr, 2, dj_t.data(),
                                     dk_t.data()) == PHX_LIBCINT_OK);
    std::vector<double> grad1(static_cast<std::size_t>(sys.natm * 3), 0.0);
    std::vector<double> grad4(static_cast<std::size_t>(sys.natm * 3), 0.0);
    CHECK(phx_libcint_direct_jk_vjp(1, sys.atm.data(), sys.natm, sys.bas.data(), sys.nbas,
                                    sys.env.data(), static_cast<int64_t>(sys.env.size()),
                                    density.data(), ct_j.data(), ct_k.data(), nao, thr, 1,
                                    grad1.data()) == PHX_LIBCINT_OK);
    CHECK(phx_libcint_direct_jk_vjp(1, sys.atm.data(), sys.natm, sys.bas.data(), sys.nbas,
                                    sys.env.data(), static_cast<int64_t>(sys.env.size()),
                                    density.data(), ct_j.data(), ct_k.data(), nao, thr, 4,
                                    grad4.data()) == PHX_LIBCINT_OK);
    double lhs = 0.0;
    double rhs = 0.0;
    for (int i = 0; i < sys.natm * 3; ++i) {
      CHECK_NEAR(grad1[static_cast<std::size_t>(i)], grad4[static_cast<std::size_t>(i)], 1e-12);
      lhs += grad1[static_cast<std::size_t>(i)] * dpos1[i];
    }
    for (int p = 0; p < nao * nao; ++p) {
      rhs += ct_j[static_cast<std::size_t>(p)] * dj_t[static_cast<std::size_t>(p)] +
             ct_k[static_cast<std::size_t>(p)] * dk_t[static_cast<std::size_t>(p)];
    }
    CHECK_NEAR(lhs, rhs, 1e-11);
  }
  CHECK(phx_libcint_unbind_library() == PHX_LIBCINT_OK);
}

#if defined(PHX_LIBCINT_HAS_XLA_FFI) && PHX_LIBCINT_HAS_XLA_FFI
struct TestFfiError {
  XLA_FFI_Error_Code code;
  std::string message;
};

XLA_FFI_Error* test_ffi_error_create(XLA_FFI_Error_Create_Args* args) {
  auto* err = new TestFfiError{args->errc, args->message != nullptr ? args->message : ""};
  return reinterpret_cast<XLA_FFI_Error*>(err);
}

void test_ffi_error_destroy(XLA_FFI_Error_Destroy_Args* args) {
  delete reinterpret_cast<TestFfiError*>(args->error);
}

void test_ffi_direct_jk_shape_mismatch() {
  phx_libcint_symbol_table tbl{};
  tbl.int2e_sph[PHX_LIBCINT_2E_ERI] = &mock_int2e_sph;
  CHECK(phx_libcint_bind_table(&tbl, "ffi-shape-mock") == PHX_LIBCINT_OK);

  XLA_FFI_Handler* handler = nullptr;
  const int64_t count = phx_libcint_ffi_handler_count();
  for (int64_t i = 0; i < count; ++i) {
    const char* name = phx_libcint_ffi_handler_name(i);
    if (name != nullptr && std::strcmp(name, "phydrax_cpu_libcint_direct_jk") == 0) {
      const auto addr = reinterpret_cast<std::uintptr_t>(phx_libcint_ffi_handler_ptr(i));
      handler = reinterpret_cast<XLA_FFI_Handler*>(addr);  // NOLINT(performance-no-int-to-ptr)
      break;
    }
  }
  CHECK(handler != nullptr);
  if (handler == nullptr) {
    phx_libcint_unbind_library();
    return;
  }

  TestSystem sys = make_test_system();
  const int64_t nao = sys.nao_sph;
  std::vector<double> density(static_cast<std::size_t>(nao * nao), 0.1);
  std::vector<double> out_j(static_cast<std::size_t>(nao * nao), 0.0);
  std::vector<double> out_k(static_cast<std::size_t>(nao * nao), 0.0);

  XLA_FFI_Api api{};
  api.struct_size = XLA_FFI_Api_STRUCT_SIZE;
  api.api_version.struct_size = XLA_FFI_Api_Version_STRUCT_SIZE;
  api.api_version.major_version = XLA_FFI_API_MAJOR;
  api.api_version.minor_version = XLA_FFI_API_MINOR;
  api.XLA_FFI_Error_Create = &test_ffi_error_create;
  api.XLA_FFI_Error_Destroy = &test_ffi_error_destroy;

  auto invoke_with_out_dims = [&](int64_t j0, int64_t j1, int64_t k0, int64_t k1) {
    int64_t atm_dims[2] = {sys.natm, PHX_LIBCINT_ATM_SLOTS};
    int64_t bas_dims[2] = {sys.nbas, PHX_LIBCINT_BAS_SLOTS};
    int64_t env_dims[1] = {static_cast<int64_t>(sys.env.size())};
    int64_t d_dims[2] = {nao, nao};
    int64_t j_dims[2] = {j0, j1};
    int64_t k_dims[2] = {k0, k1};

    auto make_buf = [](XLA_FFI_DataType dtype, void* data, int64_t rank, int64_t* dims) {
      XLA_FFI_Buffer b{};
      b.struct_size = XLA_FFI_Buffer_STRUCT_SIZE;
      b.dtype = dtype;
      b.data = data;
      b.rank = rank;
      b.dims = dims;
      return b;
    };
    XLA_FFI_Buffer b_atm = make_buf(XLA_FFI_DataType_S32, sys.atm.data(), 2, atm_dims);
    XLA_FFI_Buffer b_bas = make_buf(XLA_FFI_DataType_S32, sys.bas.data(), 2, bas_dims);
    XLA_FFI_Buffer b_env = make_buf(XLA_FFI_DataType_F64, sys.env.data(), 1, env_dims);
    XLA_FFI_Buffer b_d = make_buf(XLA_FFI_DataType_F64, density.data(), 2, d_dims);
    XLA_FFI_Buffer b_j = make_buf(XLA_FFI_DataType_F64, out_j.data(), 2, j_dims);
    XLA_FFI_Buffer b_k = make_buf(XLA_FFI_DataType_F64, out_k.data(), 2, k_dims);

    XLA_FFI_ArgType arg_types[4] = {XLA_FFI_ArgType_BUFFER, XLA_FFI_ArgType_BUFFER,
                                    XLA_FFI_ArgType_BUFFER, XLA_FFI_ArgType_BUFFER};
    void* args_ptrs[4] = {&b_atm, &b_bas, &b_env, &b_d};
    XLA_FFI_RetType ret_types[2] = {XLA_FFI_RetType_BUFFER, XLA_FFI_RetType_BUFFER};
    void* rets_ptrs[2] = {&b_j, &b_k};

    // Attributes sorted alphabetically: is_sph, num_threads, screening.
    int32_t attr_is_sph = 1;
    int32_t attr_threads = 1;
    double attr_screening = 0.0;
    XLA_FFI_Scalar s_is_sph{XLA_FFI_DataType_S32, &attr_is_sph};
    XLA_FFI_Scalar s_threads{XLA_FFI_DataType_S32, &attr_threads};
    XLA_FFI_Scalar s_screening{XLA_FFI_DataType_F64, &attr_screening};
    XLA_FFI_ByteSpan n_is_sph{"is_sph", 6};
    XLA_FFI_ByteSpan n_threads{"num_threads", 11};
    XLA_FFI_ByteSpan n_screening{"screening", 9};
    XLA_FFI_AttrType attr_types[3] = {XLA_FFI_AttrType_SCALAR, XLA_FFI_AttrType_SCALAR,
                                      XLA_FFI_AttrType_SCALAR};
    XLA_FFI_ByteSpan* attr_names[3] = {&n_is_sph, &n_threads, &n_screening};
    void* attr_vals[3] = {&s_is_sph, &s_threads, &s_screening};

    XLA_FFI_CallFrame frame{};
    frame.struct_size = XLA_FFI_CallFrame_STRUCT_SIZE;
    frame.api = &api;
    frame.stage = XLA_FFI_ExecutionStage_EXECUTE;
    frame.args.struct_size = XLA_FFI_Args_STRUCT_SIZE;
    frame.args.size = 4;
    frame.args.types = arg_types;
    frame.args.args = args_ptrs;
    frame.rets.struct_size = XLA_FFI_Rets_STRUCT_SIZE;
    frame.rets.size = 2;
    frame.rets.types = ret_types;
    frame.rets.rets = rets_ptrs;
    frame.attrs.struct_size = XLA_FFI_Attrs_STRUCT_SIZE;
    frame.attrs.size = 3;
    frame.attrs.types = attr_types;
    frame.attrs.names = attr_names;
    frame.attrs.attrs = attr_vals;
    return handler(&frame);
  };

  // Mismatched out_j shape -> INVALID_ARGUMENT.
  XLA_FFI_Error* err_j = invoke_with_out_dims(nao - 1, nao, nao, nao);
  CHECK(err_j != nullptr);
  if (err_j != nullptr) {
    auto* details = reinterpret_cast<TestFfiError*>(err_j);
    CHECK(details->code == XLA_FFI_Error_Code_INVALID_ARGUMENT);
    delete details;
  }

  // Mismatched out_k shape -> INVALID_ARGUMENT.
  XLA_FFI_Error* err_k = invoke_with_out_dims(nao, nao, nao, nao - 1);
  CHECK(err_k != nullptr);
  if (err_k != nullptr) {
    auto* details = reinterpret_cast<TestFfiError*>(err_k);
    CHECK(details->code == XLA_FFI_Error_Code_INVALID_ARGUMENT);
    delete details;
  }

  // Matching shapes -> Success (nullptr).
  XLA_FFI_Error* err_ok = invoke_with_out_dims(nao, nao, nao, nao);
  CHECK(err_ok == nullptr);
  if (err_ok != nullptr) {
    delete reinterpret_cast<TestFfiError*>(err_ok);
  }
  CHECK(phx_libcint_unbind_library() == PHX_LIBCINT_OK);
}
#endif

void test_concurrent_bind_unbind_and_bound_path_safety() {
  phx_libcint_symbol_table tbl{};
  tbl.int1e_sph[PHX_LIBCINT_1E_OVLP] = &mock_int1e_ovlp_sph;
  CHECK(phx_libcint_bind_table(&tbl, "concurrent-mock") == PHX_LIBCINT_OK);

  const TestSystem sys = make_test_system();
  const int nao = sys.nao_sph;
  std::atomic<bool> stop{false};
  std::atomic<int> bad_status{0};

  std::thread toggler([&]() {
    for (int i = 0; i < 50; ++i) {
      phx_libcint_unbind_library();
      phx_libcint_bind_table(&tbl, (i % 2 == 0) ? "label-a" : "label-b");
    }
    stop.store(true, std::memory_order_release);
  });

  std::thread reader([&]() {
    std::vector<double> ovlp(static_cast<std::size_t>(nao * nao), 0.0);
    while (!stop.load(std::memory_order_acquire)) {
      const char* p = phx_libcint_bound_path();
      if (p == nullptr) {
        bad_status.fetch_add(1);
      } else {
        const std::string copy(p);
        if (!copy.empty() && copy != "concurrent-mock" && copy != "label-a" && copy != "label-b") {
          bad_status.fetch_add(1);
        }
      }
      const int32_t st = phx_libcint_int1e(PHX_LIBCINT_1E_OVLP, 1, sys.atm.data(), sys.natm,
                                           sys.bas.data(), sys.nbas, sys.nbas, sys.env.data(),
                                           static_cast<int64_t>(sys.env.size()), 1, ovlp.data(),
                                           static_cast<int64_t>(ovlp.size()));
      if (st != PHX_LIBCINT_OK && st != PHX_LIBCINT_NOT_BOUND) {
        bad_status.fetch_add(1);
      }
    }
  });

  toggler.join();
  reader.join();
  CHECK(bad_status.load() == 0);
  CHECK(phx_libcint_unbind_library() == PHX_LIBCINT_OK);
}

}  // namespace

int main() {
  test_identity_and_self_test();
  test_unbound_and_validation();
  test_mock_cint_kernels();
  test_heterogeneous_cache_and_int2c2e_opt();
  test_is_sph_order_and_ecp_zeta_validation();
  test_conservative_screened_derivatives_and_vjp();
#if defined(PHX_LIBCINT_HAS_XLA_FFI) && PHX_LIBCINT_HAS_XLA_FFI
  test_ffi_direct_jk_shape_mismatch();
#endif
  test_concurrent_bind_unbind_and_bound_path_safety();
  if (g_failures != 0) {
    std::fprintf(stderr, "test_libcint_ffi FAILED with %d failure(s).\n", g_failures);
    return 1;
  }
  std::printf("test_libcint_ffi PASSED.\n");
  return 0;
}
