/*
 * Copyright © 2026 PHYDRA, Inc. All rights reserved.
 *
 * Plain C ABI for CPU molecular Gaussian integrals, ECP, density fitting,
 * Schwarz-screened direct J/K, and 1st/2nd nuclear derivative integrals backed
 * by a dynamically bound BSD-2-Clause libcint shared library.
 *
 * No C++ exception crosses the ABI. Every allocation and extent is
 * overflow-checked before allocation or indexing.
 */
#ifndef PHX_LIBCINT_H
#define PHX_LIBCINT_H

#include <stdint.h>

#if defined(_WIN32)
#if defined(PHX_LIBCINT_BUILDING)
#define PHX_LIBCINT_API __declspec(dllexport)
#else
#define PHX_LIBCINT_API __declspec(dllimport)
#endif
#else
#define PHX_LIBCINT_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum phx_libcint_status {
  PHX_LIBCINT_OK = 0,
  PHX_LIBCINT_INVALID_ARGUMENT = 1,
  PHX_LIBCINT_NONFINITE_INPUT = 2,
  PHX_LIBCINT_RANGE_ERROR = 3,
  PHX_LIBCINT_INVALID_INPUT = 4,
  PHX_LIBCINT_NOT_BOUND = 5,
  PHX_LIBCINT_SYMBOL_MISSING = 6,
  PHX_LIBCINT_LOAD_FAILURE = 7,
  PHX_LIBCINT_ALLOCATION_FAILURE = 8,
  PHX_LIBCINT_INDEX_RANGE_ERROR = 9,
  PHX_LIBCINT_INTERNAL_ERROR = 10
};

/* libcint atm/bas/env layout constants (mirroring cint_const.h). */
enum phx_libcint_layout_constants {
  PHX_LIBCINT_CHARGE_OF = 0,
  PHX_LIBCINT_PTR_COORD = 1,
  PHX_LIBCINT_NUC_MOD_OF = 2,
  PHX_LIBCINT_PTR_ZETA = 3,
  PHX_LIBCINT_PTR_FRAC_CHARGE = 4,
  PHX_LIBCINT_ATM_SLOTS = 6,

  PHX_LIBCINT_ATOM_OF = 0,
  PHX_LIBCINT_ANG_OF = 1,
  PHX_LIBCINT_NPRIM_OF = 2,
  PHX_LIBCINT_NCTR_OF = 3,
  PHX_LIBCINT_RADI_POWER = 3,
  PHX_LIBCINT_KAPPA_OF = 4,
  PHX_LIBCINT_PTR_EXP = 5,
  PHX_LIBCINT_PTR_COEFF = 6,
  PHX_LIBCINT_BAS_SLOTS = 8,

  PHX_LIBCINT_PTR_RINV_ORIG = 4,
  PHX_LIBCINT_AS_RINV_ORIG_ATOM = 17,
  PHX_LIBCINT_AS_ECPBAS_OFFSET = 18,
  PHX_LIBCINT_AS_NECPBAS = 19,
  PHX_LIBCINT_PTR_ENV_START = 20
};

/* Symbol categories for phx_libcint_has_symbol. */
enum phx_libcint_category {
  PHX_LIBCINT_CAT_INT1E = 0,
  PHX_LIBCINT_CAT_INT2E = 1,
  PHX_LIBCINT_CAT_DF = 2
};

/* One-electron and scalar ECP operators (including 1st and 2nd derivatives). */
enum phx_libcint_int1e_op {
  PHX_LIBCINT_1E_OVLP = 0,
  PHX_LIBCINT_1E_KIN = 1,
  PHX_LIBCINT_1E_NUC = 2,
  PHX_LIBCINT_1E_RINV = 3,
  PHX_LIBCINT_1E_IPOVLP = 4,
  PHX_LIBCINT_1E_IPKIN = 5,
  PHX_LIBCINT_1E_IPNUC = 6,
  PHX_LIBCINT_1E_IPRINV = 7,
  PHX_LIBCINT_1E_IPIPOVLP = 8,
  PHX_LIBCINT_1E_IPOVLPIP = 9,
  PHX_LIBCINT_1E_IPIPKIN = 10,
  PHX_LIBCINT_1E_IPKINIP = 11,
  PHX_LIBCINT_1E_IPIPNUC = 12,
  PHX_LIBCINT_1E_IPNUCIP = 13,
  PHX_LIBCINT_1E_IPIPRINV = 14,
  PHX_LIBCINT_1E_IPRINVIP = 15,
  PHX_LIBCINT_1E_ECP_SCALAR = 16,
  PHX_LIBCINT_1E_ECP_SCALAR_IPNUC = 17,
  PHX_LIBCINT_1E_ECP_SCALAR_IPRINV = 18,
  PHX_LIBCINT_1E_ECP_SCALAR_IPIPNUC = 19,
  PHX_LIBCINT_1E_ECP_SCALAR_IPNUCIP = 20,
  PHX_LIBCINT_1E_ECP_SCALAR_IPIPRINV = 21,
  PHX_LIBCINT_1E_ECP_SCALAR_IPRINVIP = 22,
  PHX_LIBCINT_1E_COUNT = 23
};

/* Four-center two-electron operators (primal, 1st, and 2nd derivatives). */
enum phx_libcint_int2e_op {
  PHX_LIBCINT_2E_ERI = 0,
  PHX_LIBCINT_2E_IP1 = 1,
  PHX_LIBCINT_2E_IPIP1 = 2,
  PHX_LIBCINT_2E_IP1IP2 = 3,
  PHX_LIBCINT_2E_IPVIP1 = 4,
  PHX_LIBCINT_2E_COUNT = 5
};

/* Three-center and two-center density-fitting operators. */
enum phx_libcint_df_op {
  PHX_LIBCINT_DF_3C2E = 0,
  PHX_LIBCINT_DF_3C2E_IP1 = 1,
  PHX_LIBCINT_DF_3C2E_IP2 = 2,
  PHX_LIBCINT_DF_3C2E_IPIP1 = 3,
  PHX_LIBCINT_DF_3C2E_IPVIP1 = 4,
  PHX_LIBCINT_DF_3C2E_IP1IP2 = 5,
  PHX_LIBCINT_DF_3C2E_IPIP2 = 6,
  PHX_LIBCINT_DF_2C2E = 7,
  PHX_LIBCINT_DF_2C2E_IP1 = 8,
  PHX_LIBCINT_DF_2C2E_IP2 = 9,
  PHX_LIBCINT_DF_2C2E_IPIP1 = 10,
  PHX_LIBCINT_DF_2C2E_IP1IP2 = 11,
  PHX_LIBCINT_DF_COUNT = 12
};

/* Standard libcint kernel and optimizer C function pointer types. */
typedef int (*phx_cint_kernel_fn)(double* out, int* dims, int* shls, int* atm, int natm, int* bas,
                                  int nbas, double* env, void* opt, double* cache);
typedef double (*phx_cint_gto_norm_fn)(int n, double a);
typedef void (*phx_cint_opt_init_fn)(void** opt, int* atm, int natm, int* bas, int nbas,
                                     double* env);
typedef void (*phx_cint_opt_del_fn)(void** opt);

/* Dynamic dispatch table populated by phx_libcint_bind_library or
 * phx_libcint_bind_table (e.g., for deterministic mock-CINT testing). */
typedef struct phx_libcint_symbol_table {
  phx_cint_gto_norm_fn gto_norm;
  phx_cint_kernel_fn int1e_sph[PHX_LIBCINT_1E_COUNT];
  phx_cint_kernel_fn int1e_cart[PHX_LIBCINT_1E_COUNT];
  phx_cint_kernel_fn int2e_sph[PHX_LIBCINT_2E_COUNT];
  phx_cint_kernel_fn int2e_cart[PHX_LIBCINT_2E_COUNT];
  phx_cint_kernel_fn df_sph[PHX_LIBCINT_DF_COUNT];
  phx_cint_kernel_fn df_cart[PHX_LIBCINT_DF_COUNT];
  phx_cint_opt_init_fn int2e_opt_init;
  phx_cint_opt_init_fn int3c2e_opt_init;
  phx_cint_opt_init_fn int2c2e_opt_init;
  phx_cint_opt_del_fn opt_del;
} phx_libcint_symbol_table;

/* ------------------------------------------------------ identity & self-test */

PHX_LIBCINT_API const char* phx_libcint_version(void);
/* SHA-256 of the library sources recorded at configure time. */
PHX_LIBCINT_API const char* phx_libcint_build_hash(void);
/* Deterministic IEEE-754 binary64 arithmetic self-test (1: round-to-nearest-even,
 * 2: no FMA contraction, 3: gradual underflow without FTZ/DAZ). */
PHX_LIBCINT_API int32_t phx_libcint_self_test(int32_t* failed_check);

/* ----------------------------------------------------- CPU XLA FFI discovery */

PHX_LIBCINT_API int32_t phx_libcint_has_xla_ffi(void);
PHX_LIBCINT_API int64_t phx_libcint_ffi_handler_count(void);
PHX_LIBCINT_API const char* phx_libcint_ffi_handler_name(int64_t index);
PHX_LIBCINT_API void* phx_libcint_ffi_handler_ptr(int64_t index);

/* ----------------------------------------------------- dynamic libcint bind */

/* Dynamically load a runtime-supplied libcint shared library via dlopen /
 * LoadLibrary and populate the active dispatch table. If path is null or empty
 * and PHX_LIBCINT_ROOT was configured at CMake time, binds that default path. */
PHX_LIBCINT_API int32_t phx_libcint_bind_library(const char* path);
/* Bind an explicit caller-provided function table (for testing or custom builds). */
PHX_LIBCINT_API int32_t phx_libcint_bind_table(const phx_libcint_symbol_table* table,
                                               const char* label);
/* Release any dynamically loaded library and clear the active dispatch table. */
PHX_LIBCINT_API int32_t phx_libcint_unbind_library(void);
/* Nonzero if a libcint backend or symbol table is currently bound. */
PHX_LIBCINT_API int32_t phx_libcint_is_bound(void);
/* Bound library path or table label, or empty string when unbound. */
PHX_LIBCINT_API const char* phx_libcint_bound_path(void);
/* Nonzero if the bound backend resolves the requested (category, op_code, is_sph). */
PHX_LIBCINT_API int32_t phx_libcint_has_symbol(int32_t category, int32_t op_code, int32_t is_sph);

/* -------------------------------------------------------- core GTO utilities */

/* Compute libcint radial primitive normalization CINTgto_norm(l, alpha). */
PHX_LIBCINT_API int32_t phx_libcint_gto_norm(int32_t angular_momentum, double exponent,
                                             double* out_norm);

/* Component count per (category, op_code): 1, 3, or 9; returns -1 on invalid input. */
PHX_LIBCINT_API int32_t phx_libcint_component_count(int32_t category, int32_t op_code);

/* ------------------------------------------------- batched integral kernels */

/* Evaluate 1-electron or scalar ECP integrals into C-contiguous
 * (ncomp, nao, nao) (or (nao, nao) when ncomp == 1). For ECP operators, `bas`
 * holds `nbas_total = nbas_ao + necpbas` rows, while `nbas_ao` is the AO shell
 * count and `env[AS_ECPBAS_OFFSET] = nbas_ao`, `env[AS_NECPBAS] = necpbas`. */
PHX_LIBCINT_API int32_t phx_libcint_int1e(int32_t op_code, int32_t is_sph, const int32_t* atm,
                                          int32_t natm, const int32_t* bas, int32_t nbas_total,
                                          int32_t nbas_ao, const double* env, int64_t env_size,
                                          int32_t num_threads, double* out, int64_t out_size);

/* Compute shell-pair Schwarz upper bounds Q[i, j] = sqrt(max_{p in i, q in j} |(pq|pq)|)
 * into C-contiguous (nbas, nbas). */
PHX_LIBCINT_API int32_t phx_libcint_schwarz_bounds(int32_t is_sph, const int32_t* atm, int32_t natm,
                                                   const int32_t* bas, int32_t nbas,
                                                   const double* env, int64_t env_size,
                                                   int32_t num_threads, double* out_bounds,
                                                   int64_t out_size);

/* Evaluate 4-center 2-electron integrals (primal, ip1, ipip1, ip1ip2, ipvip1)
 * into C-contiguous (ncomp, nao, nao, nao, nao). Exploits 8-fold symmetry for
 * primal ERIs and ket (k, l) symmetry for ip1/ipip1/ipvip1, with optional
 * Schwarz screening when screening_threshold > 0. */
PHX_LIBCINT_API int32_t phx_libcint_int2e(int32_t op_code, int32_t is_sph, const int32_t* atm,
                                          int32_t natm, const int32_t* bas, int32_t nbas,
                                          const double* env, int64_t env_size,
                                          double screening_threshold, int32_t num_threads,
                                          double* out, int64_t out_size);

/* Integral-direct Coulomb J[a,b] = sum_{c,d} (ab|cd) D[c,d] and exchange
 * K[a,c] = sum_{b,d} (ab|cd) D[b,d] using 8-fold shell-quartet symmetry,
 * Schwarz screening, and deterministic chunk-ordered thread accumulation. */
PHX_LIBCINT_API int32_t phx_libcint_direct_jk(int32_t is_sph, const int32_t* atm, int32_t natm,
                                              const int32_t* bas, int32_t nbas, const double* env,
                                              int64_t env_size, const double* density, int32_t nao,
                                              double screening_threshold, int32_t num_threads,
                                              double* out_j, double* out_k,
                                              int64_t* out_retained_quartets,
                                              int64_t* out_screened_quartets);

/* Direct 1st-order nuclear directional derivative of (J, K) along nuclear
 * tangent `d_positions` (shape (natm, 3)) via int2e_ip1 without forming O(N^4). */
PHX_LIBCINT_API int32_t phx_libcint_direct_jk_jvp1(int32_t is_sph, const int32_t* atm, int32_t natm,
                                                   const int32_t* bas, int32_t nbas,
                                                   const double* env, int64_t env_size,
                                                   const double* density, int32_t nao,
                                                   const double* d_positions,
                                                   double screening_threshold, int32_t num_threads,
                                                   double* out_dj, double* out_dk);

/* Direct 2nd-order nuclear directional derivative of (J, K) along nuclear
 * tangents `d_positions_1`, `d_positions_2` (each (natm, 3)) via int2e_ipip1,
 * int2e_ipvip1, and int2e_ip1ip2 without forming O(N^4). */
PHX_LIBCINT_API int32_t phx_libcint_direct_jk_jvp2(
    int32_t is_sph, const int32_t* atm, int32_t natm, const int32_t* bas, int32_t nbas,
    const double* env, int64_t env_size, const double* density, int32_t nao,
    const double* d_positions_1, const double* d_positions_2, double screening_threshold,
    int32_t num_threads, double* out_ddj, double* out_ddk);

/* Direct 1st-order nuclear adjoint (VJP) of (J, K) contracting cotangents
 * `cotangent_j` and `cotangent_k` (each (nao, nao)) into nuclear gradient
 * `out_grad_positions` (shape (natm, 3)) via a single Schwarz-screened
 * int2e_ip1 pass without forming O(N^4). */
PHX_LIBCINT_API int32_t phx_libcint_direct_jk_vjp(int32_t is_sph, const int32_t* atm, int32_t natm,
                                                  const int32_t* bas, int32_t nbas,
                                                  const double* env, int64_t env_size,
                                                  const double* density, const double* cotangent_j,
                                                  const double* cotangent_k, int32_t nao,
                                                  double screening_threshold, int32_t num_threads,
                                                  double* out_grad_positions);

/* Three-center two-electron density-fitting integrals into C-contiguous
 * (ncomp, naux, nao, nao). `bas` stores `nbas_orb` orbital shells followed by
 * `nbas_aux` auxiliary shells. */
PHX_LIBCINT_API int32_t phx_libcint_int3c2e(int32_t op_code, int32_t is_sph, const int32_t* atm,
                                            int32_t natm, const int32_t* bas, int32_t nbas_orb,
                                            int32_t nbas_aux, const double* env, int64_t env_size,
                                            int32_t num_threads, double* out, int64_t out_size);

/* Two-center two-electron density-fitting metric integrals into C-contiguous
 * (ncomp, naux, naux). */
PHX_LIBCINT_API int32_t phx_libcint_int2c2e(int32_t op_code, int32_t is_sph, const int32_t* atm,
                                            int32_t natm, const int32_t* bas, int32_t nbas_aux,
                                            const double* env, int64_t env_size,
                                            int32_t num_threads, double* out, int64_t out_size);

#ifdef __cplusplus
}
#endif

#endif /* PHX_LIBCINT_H */
