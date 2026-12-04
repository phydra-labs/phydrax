/*
 * Copyright © 2026 PHYDRA, Inc. All rights reserved.
 *
 * Layer 0 (Foundation) plain C ABI of the Phydrax unified native compute
 * library: identity, deterministic IEEE-754 floating-point self-test, CPU XLA
 * FFI handler discovery, LP64 Fortran-77 BLAS/LAPACK dispatch table
 * registration, and deterministic parallel chunk execution.
 *
 * No C++ exception crosses the ABI: allocation failure reports
 * PHX_COMPUTE_ALLOCATION_FAILURE, invalid arguments report
 * PHX_COMPUTE_INVALID_ARGUMENT, overflowed extents report
 * PHX_COMPUTE_INDEX_RANGE_ERROR, and any other escaped failure reports
 * PHX_COMPUTE_INTERNAL_ERROR.
 */
#ifndef PHX_COMPUTE_BASE_H
#define PHX_COMPUTE_BASE_H

#include <stdint.h>

#if defined(_WIN32)
#if defined(PHX_COMPUTE_BUILDING)
#define PHX_COMPUTE_API __declspec(dllexport)
#else
#define PHX_COMPUTE_API __declspec(dllimport)
#endif
#else
#define PHX_COMPUTE_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum phx_compute_status {
  PHX_COMPUTE_OK = 0,
  PHX_COMPUTE_INVALID_ARGUMENT = 1,
  PHX_COMPUTE_NONFINITE_INPUT = 2,
  PHX_COMPUTE_RANGE_ERROR = 3,
  PHX_COMPUTE_DEGENERATE_INPUT = 4,
  PHX_COMPUTE_INVALID_INPUT = 5,
  PHX_COMPUTE_CAPACITY_EXCEEDED = 6,
  PHX_COMPUTE_UNRESOLVED = 7,
  PHX_COMPUTE_TIMEOUT = 8,
  PHX_COMPUTE_INTERNAL_ERROR = 9,
  PHX_COMPUTE_ALLOCATION_FAILURE = 10,
  PHX_COMPUTE_INDEX_RANGE_ERROR = 11,
  PHX_COMPUTE_NOT_INITIALIZED = 12
};

/* ------------------------------------------------------ identity & self-test */

PHX_COMPUTE_API const char* phx_compute_version(void);
/* SHA-256 of the library sources recorded at configure time. */
PHX_COMPUTE_API const char* phx_compute_build_hash(void);

/* Verify deterministic binary64 arithmetic (1: round-to-nearest-even,
 * 2: no FMA contraction, 3: gradual underflow without FTZ/DAZ,
 * 4: Threefry2x32 reference vector). Returns PHX_COMPUTE_OK with *failed_check = 0
 * on success, PHX_COMPUTE_INVALID_ARGUMENT if failed_check is null, or
 * PHX_COMPUTE_INTERNAL_ERROR with the first failed check code. */
PHX_COMPUTE_API int32_t phx_compute_self_test(int32_t* failed_check);

/* ----------------------------------------------------- CPU XLA FFI discovery */

/* Nonzero when this build includes compiled CPU XLA FFI handlers. */
PHX_COMPUTE_API int32_t phx_compute_has_xla_ffi(void);
PHX_COMPUTE_API int64_t phx_compute_ffi_handler_count(void);
/* Canonical alphabetically sorted FFI target name and function pointer, or null
 * if index is out of [0, phx_compute_ffi_handler_count()). */
PHX_COMPUTE_API const char* phx_compute_ffi_handler_name(int64_t index);
PHX_COMPUTE_API void* phx_compute_ffi_handler_ptr(int64_t index);

/* -------------------------------------------- LP64 BLAS/LAPACK dispatch table
 * Function pointers match SciPy's portable LP64 (int32_t*) Cython BLAS/LAPACK
 * C wrappers (no trailing Fortran hidden character-length arguments). Complex
 * buffers and scalars are passed as void* pointing to interleaved real/imag
 * float[2] or double[2] pairs (matching Fortran COMPLEX / DOUBLE COMPLEX and
 * C++ std::complex<float> / std::complex<double>).
 */
typedef void (*phx_spotrf_fn)(const char* uplo, const int32_t* n, float* a, const int32_t* lda,
                              int32_t* info);
typedef void (*phx_dpotrf_fn)(const char* uplo, const int32_t* n, double* a, const int32_t* lda,
                              int32_t* info);
typedef void (*phx_cpotrf_fn)(const char* uplo, const int32_t* n, void* a, const int32_t* lda,
                              int32_t* info);
typedef void (*phx_zpotrf_fn)(const char* uplo, const int32_t* n, void* a, const int32_t* lda,
                              int32_t* info);

typedef void (*phx_strsm_fn)(const char* side, const char* uplo, const char* transa,
                             const char* diag, const int32_t* m, const int32_t* n,
                             const float* alpha, const float* a, const int32_t* lda, float* b,
                             const int32_t* ldb);
typedef void (*phx_dtrsm_fn)(const char* side, const char* uplo, const char* transa,
                             const char* diag, const int32_t* m, const int32_t* n,
                             const double* alpha, const double* a, const int32_t* lda, double* b,
                             const int32_t* ldb);
typedef void (*phx_ctrsm_fn)(const char* side, const char* uplo, const char* transa,
                             const char* diag, const int32_t* m, const int32_t* n,
                             const void* alpha, const void* a, const int32_t* lda, void* b,
                             const int32_t* ldb);
typedef void (*phx_ztrsm_fn)(const char* side, const char* uplo, const char* transa,
                             const char* diag, const int32_t* m, const int32_t* n,
                             const void* alpha, const void* a, const int32_t* lda, void* b,
                             const int32_t* ldb);

typedef void (*phx_ssyrk_fn)(const char* uplo, const char* trans, const int32_t* n,
                             const int32_t* k, const float* alpha, const float* a,
                             const int32_t* lda, const float* beta, float* c, const int32_t* ldc);
typedef void (*phx_dsyrk_fn)(const char* uplo, const char* trans, const int32_t* n,
                             const int32_t* k, const double* alpha, const double* a,
                             const int32_t* lda, const double* beta, double* c, const int32_t* ldc);
typedef void (*phx_cherk_fn)(const char* uplo, const char* trans, const int32_t* n,
                             const int32_t* k, const float* alpha, const void* a,
                             const int32_t* lda, const float* beta, void* c, const int32_t* ldc);
typedef void (*phx_zherk_fn)(const char* uplo, const char* trans, const int32_t* n,
                             const int32_t* k, const double* alpha, const void* a,
                             const int32_t* lda, const double* beta, void* c, const int32_t* ldc);

typedef void (*phx_sgemm_fn)(const char* transa, const char* transb, const int32_t* m,
                             const int32_t* n, const int32_t* k, const float* alpha, const float* a,
                             const int32_t* lda, const float* b, const int32_t* ldb,
                             const float* beta, float* c, const int32_t* ldc);
typedef void (*phx_dgemm_fn)(const char* transa, const char* transb, const int32_t* m,
                             const int32_t* n, const int32_t* k, const double* alpha,
                             const double* a, const int32_t* lda, const double* b,
                             const int32_t* ldb, const double* beta, double* c, const int32_t* ldc);
typedef void (*phx_cgemm_fn)(const char* transa, const char* transb, const int32_t* m,
                             const int32_t* n, const int32_t* k, const void* alpha, const void* a,
                             const int32_t* lda, const void* b, const int32_t* ldb,
                             const void* beta, void* c, const int32_t* ldc);
typedef void (*phx_zgemm_fn)(const char* transa, const char* transb, const int32_t* m,
                             const int32_t* n, const int32_t* k, const void* alpha, const void* a,
                             const int32_t* lda, const void* b, const int32_t* ldb,
                             const void* beta, void* c, const int32_t* ldc);

typedef void (*phx_dgeqp3_fn)(const int32_t* m, const int32_t* n, double* a, const int32_t* lda,
                              int32_t* jpvt, double* tau, double* work, const int32_t* lwork,
                              int32_t* info);
typedef void (*phx_zgeqp3_fn)(const int32_t* m, const int32_t* n, void* a, const int32_t* lda,
                              int32_t* jpvt, void* tau, void* work, const int32_t* lwork,
                              double* rwork, int32_t* info);

typedef struct phx_blas_table {
  phx_spotrf_fn spotrf_;
  phx_dpotrf_fn dpotrf_;
  phx_cpotrf_fn cpotrf_;
  phx_zpotrf_fn zpotrf_;
  phx_strsm_fn strsm_;
  phx_dtrsm_fn dtrsm_;
  phx_ctrsm_fn ctrsm_;
  phx_ztrsm_fn ztrsm_;
  phx_ssyrk_fn ssyrk_;
  phx_dsyrk_fn dsyrk_;
  phx_cherk_fn cherk_;
  phx_zherk_fn zherk_;
  phx_sgemm_fn sgemm_;
  phx_dgemm_fn dgemm_;
  phx_cgemm_fn cgemm_;
  phx_zgemm_fn zgemm_;
  phx_dgeqp3_fn dgeqp3_;
  phx_zgeqp3_fn zgeqp3_;
} phx_blas_table;

/* Validate every function pointer with a 2x2 real and complex numerical
 * self-test, then atomically publish the dispatch table. Returns
 * PHX_COMPUTE_INVALID_ARGUMENT if table or any pointer is null, or
 * PHX_COMPUTE_INTERNAL_ERROR if the self-test fails. */
PHX_COMPUTE_API int32_t phx_compute_register_blas_table(const phx_blas_table* table);
/* Nonzero if a verified BLAS/LAPACK dispatch table has been registered. */
PHX_COMPUTE_API int32_t phx_compute_blas_registered(void);

/* ---------------------------------------------------------- parallel worker */

/* Invoke disjoint indexed chunks through the native process-wide worker pool.
 * The callback receives [begin, end) and a stable zero-based chunk index.
 * All chunks complete; returns the first non-OK callback status in chunk order.
 * A zero count invokes no callbacks but still validates the request.
 * After fork, a child that inherited a worker pool returns
 * PHX_COMPUTE_INTERNAL_ERROR without invoking callbacks. Inline-only parent
 * calls do not create a pool. */
typedef int32_t (*phx_compute_parallel_chunk_callback)(void* context, int64_t begin, int64_t end,
                                                       int64_t chunk_index);
PHX_COMPUTE_API int32_t phx_compute_parallel_for(int64_t count, int64_t chunk_size,
                                                 int32_t parallelism,
                                                 phx_compute_parallel_chunk_callback callback,
                                                 void* context);

#ifdef __cplusplus
}
#endif

#endif /* PHX_COMPUTE_BASE_H */
