//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Thread-safe LP64 Fortran-77 BLAS/LAPACK dispatch with wait-free read path,
// 2x2 real/complex numerical self-test on registration, and pure-C++ fallback
// kernels for tiny fronts (<= kSmallFrontThreshold) and BLAS-free builds.
#pragma once

#include <complex>
#include <cstdint>

#include "phx_compute_base.h"

namespace phx::compute {

static_assert(sizeof(std::complex<float>) == 2 * sizeof(float),
              "std::complex<float> must match interleaved float[2] Fortran layout");
static_assert(sizeof(std::complex<double>) == 2 * sizeof(double),
              "std::complex<double> must match interleaved double[2] Fortran layout");

// Matrices up to this extent bypass dynamic BLAS dispatch in favor of inline
// pure-C++ kernels to avoid call overhead on tiny fronts.
inline constexpr int32_t kSmallFrontThreshold = 8;

// Verify all 18 entries with a 2x2 real & complex self-test and atomically
// publish the table on success. Returns PHX_COMPUTE_INVALID_ARGUMENT if table
// or any entry is null, or PHX_COMPUTE_INTERNAL_ERROR if the self-test fails.
int32_t register_blas_table(const phx_blas_table* table) noexcept;
bool blas_registered() noexcept;
const phx_blas_table* registered_blas_table() noexcept;

// Returns a complete phx_blas_table backed by the pure-C++ fallback routines.
phx_blas_table fallback_blas_table() noexcept;

// Pure-C++ column-major BLAS/LAPACK fallback implementations (noexcept, zero
// heap allocations).
namespace blas_fallback {

void potrf(char uplo, int32_t n, float* a, int32_t lda, int32_t& info) noexcept;
void potrf(char uplo, int32_t n, double* a, int32_t lda, int32_t& info) noexcept;
void potrf(char uplo, int32_t n, std::complex<float>* a, int32_t lda, int32_t& info) noexcept;
void potrf(char uplo, int32_t n, std::complex<double>* a, int32_t lda, int32_t& info) noexcept;

void trsm(char side, char uplo, char transa, char diag, int32_t m, int32_t n, float alpha,
          const float* a, int32_t lda, float* b, int32_t ldb) noexcept;
void trsm(char side, char uplo, char transa, char diag, int32_t m, int32_t n, double alpha,
          const double* a, int32_t lda, double* b, int32_t ldb) noexcept;
void trsm(char side, char uplo, char transa, char diag, int32_t m, int32_t n,
          std::complex<float> alpha, const std::complex<float>* a, int32_t lda,
          std::complex<float>* b, int32_t ldb) noexcept;
void trsm(char side, char uplo, char transa, char diag, int32_t m, int32_t n,
          std::complex<double> alpha, const std::complex<double>* a, int32_t lda,
          std::complex<double>* b, int32_t ldb) noexcept;

void syrk(char uplo, char trans, int32_t n, int32_t k, float alpha, const float* a, int32_t lda,
          float beta, float* c, int32_t ldc) noexcept;
void syrk(char uplo, char trans, int32_t n, int32_t k, double alpha, const double* a, int32_t lda,
          double beta, double* c, int32_t ldc) noexcept;

void herk(char uplo, char trans, int32_t n, int32_t k, float alpha, const std::complex<float>* a,
          int32_t lda, float beta, std::complex<float>* c, int32_t ldc) noexcept;
void herk(char uplo, char trans, int32_t n, int32_t k, double alpha, const std::complex<double>* a,
          int32_t lda, double beta, std::complex<double>* c, int32_t ldc) noexcept;

void gemm(char transa, char transb, int32_t m, int32_t n, int32_t k, float alpha, const float* a,
          int32_t lda, const float* b, int32_t ldb, float beta, float* c, int32_t ldc) noexcept;
void gemm(char transa, char transb, int32_t m, int32_t n, int32_t k, double alpha, const double* a,
          int32_t lda, const double* b, int32_t ldb, double beta, double* c, int32_t ldc) noexcept;
void gemm(char transa, char transb, int32_t m, int32_t n, int32_t k, std::complex<float> alpha,
          const std::complex<float>* a, int32_t lda, const std::complex<float>* b, int32_t ldb,
          std::complex<float> beta, std::complex<float>* c, int32_t ldc) noexcept;
void gemm(char transa, char transb, int32_t m, int32_t n, int32_t k, std::complex<double> alpha,
          const std::complex<double>* a, int32_t lda, const std::complex<double>* b, int32_t ldb,
          std::complex<double> beta, std::complex<double>* c, int32_t ldc) noexcept;

void geqp3(int32_t m, int32_t n, double* a, int32_t lda, int32_t* jpvt, double* tau, double* work,
           int32_t lwork, int32_t& info) noexcept;
void geqp3(int32_t m, int32_t n, std::complex<double>* a, int32_t lda, int32_t* jpvt,
           std::complex<double>* tau, std::complex<double>* work, int32_t lwork, double* rwork,
           int32_t& info) noexcept;

}  // namespace blas_fallback

// Unified dispatch: uses pure-C++ fallback for tiny fronts (<= kSmallFrontThreshold)
// or when no external BLAS table is registered, otherwise calls the registered
// LP64 BLAS/LAPACK table.
namespace blas {

void potrf(char uplo, int32_t n, float* a, int32_t lda, int32_t& info) noexcept;
void potrf(char uplo, int32_t n, double* a, int32_t lda, int32_t& info) noexcept;
void potrf(char uplo, int32_t n, std::complex<float>* a, int32_t lda, int32_t& info) noexcept;
void potrf(char uplo, int32_t n, std::complex<double>* a, int32_t lda, int32_t& info) noexcept;

void trsm(char side, char uplo, char transa, char diag, int32_t m, int32_t n, float alpha,
          const float* a, int32_t lda, float* b, int32_t ldb) noexcept;
void trsm(char side, char uplo, char transa, char diag, int32_t m, int32_t n, double alpha,
          const double* a, int32_t lda, double* b, int32_t ldb) noexcept;
void trsm(char side, char uplo, char transa, char diag, int32_t m, int32_t n,
          std::complex<float> alpha, const std::complex<float>* a, int32_t lda,
          std::complex<float>* b, int32_t ldb) noexcept;
void trsm(char side, char uplo, char transa, char diag, int32_t m, int32_t n,
          std::complex<double> alpha, const std::complex<double>* a, int32_t lda,
          std::complex<double>* b, int32_t ldb) noexcept;

void syrk(char uplo, char trans, int32_t n, int32_t k, float alpha, const float* a, int32_t lda,
          float beta, float* c, int32_t ldc) noexcept;
void syrk(char uplo, char trans, int32_t n, int32_t k, double alpha, const double* a, int32_t lda,
          double beta, double* c, int32_t ldc) noexcept;

void herk(char uplo, char trans, int32_t n, int32_t k, float alpha, const std::complex<float>* a,
          int32_t lda, float beta, std::complex<float>* c, int32_t ldc) noexcept;
void herk(char uplo, char trans, int32_t n, int32_t k, double alpha, const std::complex<double>* a,
          int32_t lda, double beta, std::complex<double>* c, int32_t ldc) noexcept;

void gemm(char transa, char transb, int32_t m, int32_t n, int32_t k, float alpha, const float* a,
          int32_t lda, const float* b, int32_t ldb, float beta, float* c, int32_t ldc) noexcept;
void gemm(char transa, char transb, int32_t m, int32_t n, int32_t k, double alpha, const double* a,
          int32_t lda, const double* b, int32_t ldb, double beta, double* c, int32_t ldc) noexcept;
void gemm(char transa, char transb, int32_t m, int32_t n, int32_t k, std::complex<float> alpha,
          const std::complex<float>* a, int32_t lda, const std::complex<float>* b, int32_t ldb,
          std::complex<float> beta, std::complex<float>* c, int32_t ldc) noexcept;
void gemm(char transa, char transb, int32_t m, int32_t n, int32_t k, std::complex<double> alpha,
          const std::complex<double>* a, int32_t lda, const std::complex<double>* b, int32_t ldb,
          std::complex<double> beta, std::complex<double>* c, int32_t ldc) noexcept;

void geqp3(int32_t m, int32_t n, double* a, int32_t lda, int32_t* jpvt, double* tau, double* work,
           int32_t lwork, int32_t& info) noexcept;
void geqp3(int32_t m, int32_t n, std::complex<double>* a, int32_t lda, int32_t* jpvt,
           std::complex<double>* tau, std::complex<double>* work, int32_t lwork, double* rwork,
           int32_t& info) noexcept;

}  // namespace blas

}  // namespace phx::compute
