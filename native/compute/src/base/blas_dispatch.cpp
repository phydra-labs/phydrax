//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Thread-safe BLAS/LAPACK dispatch table registration, 2x2 real & complex
// numerical verification, and pure-C++ column-major fallback kernels.
#include "base/blas_dispatch.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace phx::compute {
namespace {

std::mutex table_mutex;
// Published tables are retained for the process lifetime so wait-free atomic
// readers never observe a dangling pointer.
std::vector<std::unique_ptr<phx_blas_table>> published_tables;
std::atomic<const phx_blas_table*> active_table{nullptr};

constexpr char to_upper(char ch) noexcept {
  return (ch >= 'a' && ch <= 'z') ? static_cast<char>(ch - ('a' - 'A')) : ch;
}

template <class T>
struct ScalarTraits {
  using Real = T;
  static constexpr bool kIsComplex = false;
  static constexpr T zero() noexcept { return T{0}; }
  static constexpr T conj(T value) noexcept { return value; }
  static constexpr Real real_part(T value) noexcept { return value; }
  static constexpr Real abs2(T value) noexcept { return value * value; }
  static Real abs_val(T value) noexcept { return std::abs(value); }
  static constexpr T from_real(Real value) noexcept { return value; }
};

template <class R>
struct ScalarTraits<std::complex<R>> {
  using Real = R;
  static constexpr bool kIsComplex = true;
  static constexpr std::complex<R> zero() noexcept { return std::complex<R>{R{0}, R{0}}; }
  static constexpr std::complex<R> conj(std::complex<R> value) noexcept {
    return std::complex<R>{value.real(), -value.imag()};
  }
  static constexpr R real_part(std::complex<R> value) noexcept { return value.real(); }
  static constexpr R abs2(std::complex<R> value) noexcept {
    return value.real() * value.real() + value.imag() * value.imag();
  }
  static R abs_val(std::complex<R> value) noexcept {
    return std::hypot(value.real(), value.imag());
  }
  static constexpr std::complex<R> from_real(R value) noexcept {
    return std::complex<R>{value, R{0}};
  }
};

inline std::size_t col_idx(int32_t row, int32_t col, int32_t ld) noexcept {
  return static_cast<std::size_t>(row) +
         static_cast<std::size_t>(col) * static_cast<std::size_t>(ld);
}

template <class T>
T op_entry(const T* mat, int32_t ld, char trans, int32_t row, int32_t col) noexcept {
  if (trans == 'N') {
    return mat[col_idx(row, col, ld)];
  }
  const T value = mat[col_idx(col, row, ld)];
  return trans == 'C' ? ScalarTraits<T>::conj(value) : value;
}

template <class T>
void potrf_impl(char uplo_raw, int32_t n, T* a, int32_t lda, int32_t& info) noexcept {
  using Traits = ScalarTraits<T>;
  using Real = typename Traits::Real;

  const char uplo = to_upper(uplo_raw);
  if (uplo != 'L' && uplo != 'U') {
    info = -1;
    return;
  }
  if (n < 0) {
    info = -2;
    return;
  }
  if (lda < std::max<int32_t>(1, n)) {
    info = -4;
    return;
  }
  if (n == 0) {
    info = 0;
    return;
  }
  if (a == nullptr) {
    info = -3;
    return;
  }

  if (uplo == 'L') {
    for (int32_t j = 0; j < n; ++j) {
      Real diag = Traits::real_part(a[col_idx(j, j, lda)]);
      for (int32_t k = 0; k < j; ++k) {
        diag -= Traits::abs2(a[col_idx(j, k, lda)]);
      }
      if (!(diag > Real{0})) {
        info = j + 1;
        return;
      }
      const Real ljj = std::sqrt(diag);
      a[col_idx(j, j, lda)] = Traits::from_real(ljj);
      for (int32_t i = j + 1; i < n; ++i) {
        T sum = a[col_idx(i, j, lda)];
        for (int32_t k = 0; k < j; ++k) {
          sum -= a[col_idx(i, k, lda)] * Traits::conj(a[col_idx(j, k, lda)]);
        }
        a[col_idx(i, j, lda)] = sum / ljj;
      }
    }
  } else {
    for (int32_t j = 0; j < n; ++j) {
      for (int32_t i = 0; i < j; ++i) {
        T sum = a[col_idx(i, j, lda)];
        for (int32_t k = 0; k < i; ++k) {
          sum -= Traits::conj(a[col_idx(k, i, lda)]) * a[col_idx(k, j, lda)];
        }
        const Real uii = Traits::real_part(a[col_idx(i, i, lda)]);
        a[col_idx(i, j, lda)] = sum / uii;
      }
      Real diag = Traits::real_part(a[col_idx(j, j, lda)]);
      for (int32_t k = 0; k < j; ++k) {
        diag -= Traits::abs2(a[col_idx(k, j, lda)]);
      }
      if (!(diag > Real{0})) {
        info = j + 1;
        return;
      }
      a[col_idx(j, j, lda)] = Traits::from_real(std::sqrt(diag));
    }
  }
  info = 0;
}

template <class T>
void trsm_impl(char side_raw, char uplo_raw, char transa_raw, char diag_raw, int32_t m, int32_t n,
               T alpha, const T* a, int32_t lda, T* b, int32_t ldb) noexcept {
  using Traits = ScalarTraits<T>;
  const char side = to_upper(side_raw);
  const char uplo = to_upper(uplo_raw);
  const char transa = to_upper(transa_raw);
  const char diag = to_upper(diag_raw);
  if (m <= 0 || n <= 0 || a == nullptr || b == nullptr) return;
  if ((side != 'L' && side != 'R') || (uplo != 'L' && uplo != 'U') ||
      (transa != 'N' && transa != 'T' && transa != 'C') || (diag != 'N' && diag != 'U')) {
    return;
  }

  if (alpha == Traits::zero()) {
    for (int32_t j = 0; j < n; ++j) {
      for (int32_t i = 0; i < m; ++i) {
        b[col_idx(i, j, ldb)] = Traits::zero();
      }
    }
    return;
  }

  for (int32_t j = 0; j < n; ++j) {
    for (int32_t i = 0; i < m; ++i) {
      b[col_idx(i, j, ldb)] *= alpha;
    }
  }

  const bool unit = (diag == 'U');
  if (side == 'L') {
    const bool eff_lower = (uplo == 'L' && transa == 'N') || (uplo == 'U' && transa != 'N');
    if (eff_lower) {
      for (int32_t j = 0; j < n; ++j) {
        for (int32_t i = 0; i < m; ++i) {
          T sum = b[col_idx(i, j, ldb)];
          for (int32_t k = 0; k < i; ++k) {
            sum -= op_entry(a, lda, transa, i, k) * b[col_idx(k, j, ldb)];
          }
          if (!unit) {
            sum /= op_entry(a, lda, transa, i, i);
          }
          b[col_idx(i, j, ldb)] = sum;
        }
      }
    } else {
      for (int32_t j = 0; j < n; ++j) {
        for (int32_t i = m - 1; i >= 0; --i) {
          T sum = b[col_idx(i, j, ldb)];
          for (int32_t k = i + 1; k < m; ++k) {
            sum -= op_entry(a, lda, transa, i, k) * b[col_idx(k, j, ldb)];
          }
          if (!unit) {
            sum /= op_entry(a, lda, transa, i, i);
          }
          b[col_idx(i, j, ldb)] = sum;
        }
      }
    }
  } else {
    const bool eff_upper = (uplo == 'U' && transa == 'N') || (uplo == 'L' && transa != 'N');
    if (eff_upper) {
      for (int32_t j = 0; j < n; ++j) {
        const T diag_val =
            unit ? Traits::from_real(typename Traits::Real{1}) : op_entry(a, lda, transa, j, j);
        for (int32_t i = 0; i < m; ++i) {
          T sum = b[col_idx(i, j, ldb)];
          for (int32_t k = 0; k < j; ++k) {
            sum -= b[col_idx(i, k, ldb)] * op_entry(a, lda, transa, k, j);
          }
          if (!unit) {
            sum /= diag_val;
          }
          b[col_idx(i, j, ldb)] = sum;
        }
      }
    } else {
      for (int32_t j = n - 1; j >= 0; --j) {
        const T diag_val =
            unit ? Traits::from_real(typename Traits::Real{1}) : op_entry(a, lda, transa, j, j);
        for (int32_t i = 0; i < m; ++i) {
          T sum = b[col_idx(i, j, ldb)];
          for (int32_t k = j + 1; k < n; ++k) {
            sum -= b[col_idx(i, k, ldb)] * op_entry(a, lda, transa, k, j);
          }
          if (!unit) {
            sum /= diag_val;
          }
          b[col_idx(i, j, ldb)] = sum;
        }
      }
    }
  }
}

template <class Real>
void syrk_impl(char uplo_raw, char trans_raw, int32_t n, int32_t k, Real alpha, const Real* a,
               int32_t lda, Real beta, Real* c, int32_t ldc) noexcept {
  const char uplo = to_upper(uplo_raw);
  const char trans = to_upper(trans_raw);
  if (n <= 0 || k < 0 || c == nullptr) return;
  if (k > 0 && a == nullptr) return;
  if ((uplo != 'L' && uplo != 'U') || (trans != 'N' && trans != 'T' && trans != 'C')) return;

  for (int32_t j = 0; j < n; ++j) {
    const int32_t row_begin = (uplo == 'U') ? 0 : j;
    const int32_t row_end = (uplo == 'U') ? (j + 1) : n;
    for (int32_t i = row_begin; i < row_end; ++i) {
      Real acc{0};
      if (alpha != Real{0}) {
        if (trans == 'N') {
          for (int32_t p = 0; p < k; ++p) {
            acc += a[col_idx(i, p, lda)] * a[col_idx(j, p, lda)];
          }
        } else {
          for (int32_t p = 0; p < k; ++p) {
            acc += a[col_idx(p, i, lda)] * a[col_idx(p, j, lda)];
          }
        }
        acc *= alpha;
      }
      if (beta == Real{0}) {
        c[col_idx(i, j, ldc)] = acc;
      } else {
        c[col_idx(i, j, ldc)] = beta * c[col_idx(i, j, ldc)] + acc;
      }
    }
  }
}

template <class Real>
void herk_impl(char uplo_raw, char trans_raw, int32_t n, int32_t k, Real alpha,
               const std::complex<Real>* a, int32_t lda, Real beta, std::complex<Real>* c,
               int32_t ldc) noexcept {
  using C = std::complex<Real>;
  const char uplo = to_upper(uplo_raw);
  const char trans = to_upper(trans_raw);
  if (n <= 0 || k < 0 || c == nullptr) return;
  if (k > 0 && a == nullptr) return;
  if ((uplo != 'L' && uplo != 'U') || (trans != 'N' && trans != 'C')) return;

  for (int32_t j = 0; j < n; ++j) {
    const int32_t row_begin = (uplo == 'U') ? 0 : j;
    const int32_t row_end = (uplo == 'U') ? (j + 1) : n;
    for (int32_t i = row_begin; i < row_end; ++i) {
      if (i == j) {
        Real diag_acc{0};
        if (alpha != Real{0}) {
          if (trans == 'N') {
            for (int32_t p = 0; p < k; ++p) {
              diag_acc += ScalarTraits<C>::abs2(a[col_idx(j, p, lda)]);
            }
          } else {
            for (int32_t p = 0; p < k; ++p) {
              diag_acc += ScalarTraits<C>::abs2(a[col_idx(p, j, lda)]);
            }
          }
          diag_acc *= alpha;
        }
        const Real prev = (beta == Real{0}) ? Real{0} : (beta * c[col_idx(j, j, ldc)].real());
        c[col_idx(j, j, ldc)] = C{prev + diag_acc, Real{0}};
      } else {
        C acc{Real{0}, Real{0}};
        if (alpha != Real{0}) {
          if (trans == 'N') {
            for (int32_t p = 0; p < k; ++p) {
              acc += a[col_idx(i, p, lda)] * std::conj(a[col_idx(j, p, lda)]);
            }
          } else {
            for (int32_t p = 0; p < k; ++p) {
              acc += std::conj(a[col_idx(p, i, lda)]) * a[col_idx(p, j, lda)];
            }
          }
          acc *= alpha;
        }
        if (beta == Real{0}) {
          c[col_idx(i, j, ldc)] = acc;
        } else {
          c[col_idx(i, j, ldc)] = beta * c[col_idx(i, j, ldc)] + acc;
        }
      }
    }
  }
}

template <class T>
void gemm_impl(char transa_raw, char transb_raw, int32_t m, int32_t n, int32_t k, T alpha,
               const T* a, int32_t lda, const T* b, int32_t ldb, T beta, T* c,
               int32_t ldc) noexcept {
  using Traits = ScalarTraits<T>;
  const char transa = to_upper(transa_raw);
  const char transb = to_upper(transb_raw);
  if (m <= 0 || n <= 0 || k < 0 || c == nullptr) return;
  if (k > 0 && (a == nullptr || b == nullptr)) return;
  if ((transa != 'N' && transa != 'T' && transa != 'C') ||
      (transb != 'N' && transb != 'T' && transb != 'C')) {
    return;
  }

  for (int32_t j = 0; j < n; ++j) {
    for (int32_t i = 0; i < m; ++i) {
      T acc = Traits::zero();
      if (alpha != Traits::zero()) {
        for (int32_t p = 0; p < k; ++p) {
          acc += op_entry(a, lda, transa, i, p) * op_entry(b, ldb, transb, p, j);
        }
        acc *= alpha;
      }
      if (beta == Traits::zero()) {
        c[col_idx(i, j, ldc)] = acc;
      } else {
        c[col_idx(i, j, ldc)] = beta * c[col_idx(i, j, ldc)] + acc;
      }
    }
  }
}

template <class T>
void swap_columns(T* a, int32_t m, int32_t lda, int32_t c1, int32_t c2) noexcept {
  if (c1 == c2) return;
  for (int32_t i = 0; i < m; ++i) {
    std::swap(a[col_idx(i, c1, lda)], a[col_idx(i, c2, lda)]);
  }
}

template <class T>
double column_tail_norm2(const T* a, int32_t lda, int32_t row_start, int32_t m,
                         int32_t col) noexcept {
  using Traits = ScalarTraits<T>;
  double scale = 0.0;
  double sumsq = 1.0;
  bool any = false;
  for (int32_t i = row_start; i < m; ++i) {
    const double mag = static_cast<double>(Traits::abs_val(a[col_idx(i, col, lda)]));
    if (mag == 0.0) continue;
    if (!any) {
      scale = mag;
      sumsq = 1.0;
      any = true;
    } else if (mag > scale) {
      const double ratio = scale / mag;
      sumsq = 1.0 + sumsq * (ratio * ratio);
      scale = mag;
    } else {
      const double ratio = mag / scale;
      sumsq += ratio * ratio;
    }
  }
  return any ? (scale * std::sqrt(sumsq)) : 0.0;
}

// LAPACK-compatible Householder reflector generation (DLARFG / ZLARFG):
// computes real beta and scalar tau such that H^H * x = beta * e_0 with
// H = I - tau * v * v^H and v = [1, x[1..len-1]^T]^T stored in place.
template <class T>
void larfg_impl(int32_t len, T* x, T& tau) noexcept {
  using Traits = ScalarTraits<T>;
  using Real = typename Traits::Real;
  if (len <= 0) {
    tau = Traits::zero();
    return;
  }
  const T alpha = x[0];
  double scale = static_cast<double>(Traits::abs_val(alpha));
  double xnorm_scale = 0.0;
  bool has_nonfinite = !std::isfinite(scale);
  for (int32_t i = 1; i < len; ++i) {
    const double mag = static_cast<double>(Traits::abs_val(x[i]));
    if (!std::isfinite(mag)) {
      has_nonfinite = true;
    } else if (mag > xnorm_scale) {
      xnorm_scale = mag;
    }
  }
  if (has_nonfinite) {
    const Real nan_val = std::numeric_limits<Real>::quiet_NaN();
    tau = Traits::from_real(nan_val);
    x[0] = Traits::from_real(nan_val);
    for (int32_t i = 1; i < len; ++i) {
      x[i] = Traits::from_real(nan_val);
    }
    return;
  }
  if (xnorm_scale == 0.0) {
    if constexpr (!Traits::kIsComplex) {
      tau = 0.0;
      return;
    } else {
      if (alpha.imag() == 0.0) {
        tau = Traits::zero();
        return;
      }
    }
  }
  if (xnorm_scale > scale) scale = xnorm_scale;
  double sumsq = 0.0;
  for (int32_t i = 0; i < len; ++i) {
    const double mag = static_cast<double>(Traits::abs_val(x[i])) / scale;
    sumsq += mag * mag;
  }
  const double norm = scale * std::sqrt(sumsq);
  const double beta = (Traits::real_part(alpha) >= 0.0) ? -norm : norm;
  tau = (Traits::from_real(beta) - alpha) / beta;
  const T denom = alpha - Traits::from_real(beta);
  for (int32_t i = 1; i < len; ++i) {
    x[i] /= denom;
  }
  x[0] = Traits::from_real(beta);
}

template <class T>
void geqp3_impl(int32_t m, int32_t n, T* a, int32_t lda, int32_t* jpvt, T* tau, T* work,
                int32_t lwork, int32_t& info) noexcept {
  using Traits = ScalarTraits<T>;
  if (m < 0) {
    info = -1;
    return;
  }
  if (n < 0) {
    info = -2;
    return;
  }
  if (lda < std::max<int32_t>(1, m)) {
    info = -4;
    return;
  }
  const int32_t min_lwork =
      Traits::kIsComplex ? std::max<int32_t>(1, n + 1) : std::max<int32_t>(1, 3 * n + 1);
  if (lwork == -1) {
    if (work == nullptr) {
      info = -7;
      return;
    }
    work[0] = Traits::from_real(static_cast<double>(min_lwork));
    info = 0;
    return;
  }
  if (lwork < min_lwork) {
    info = -8;
    return;
  }
  if (n == 0) {
    info = 0;
    return;
  }
  if (jpvt == nullptr) {
    info = -5;
    return;
  }
  if (m == 0) {
    for (int32_t j = 0; j < n; ++j) {
      jpvt[j] = (jpvt[j] != 0) ? -(j + 1) : (j + 1);
    }
    int32_t nfxd = 0;
    for (int32_t j = 0; j < n; ++j) {
      if (jpvt[j] < 0) {
        jpvt[j] = -jpvt[j];
        if (j != nfxd) {
          std::swap(jpvt[j], jpvt[nfxd]);
        }
        ++nfxd;
      }
    }
    info = 0;
    return;
  }
  if (a == nullptr) {
    info = -3;
    return;
  }
  if (tau == nullptr) {
    info = -6;
    return;
  }

  // Encode fixed vs free columns in-place using sign of 1-based original index.
  for (int32_t j = 0; j < n; ++j) {
    jpvt[j] = (jpvt[j] != 0) ? -(j + 1) : (j + 1);
  }
  int32_t nfxd = 0;
  for (int32_t j = 0; j < n; ++j) {
    if (jpvt[j] < 0) {
      jpvt[j] = -jpvt[j];
      if (j != nfxd) {
        swap_columns(a, m, lda, j, nfxd);
        std::swap(jpvt[j], jpvt[nfxd]);
      }
      ++nfxd;
    }
  }

  const int32_t min_mn = std::min(m, n);
  for (int32_t k = 0; k < min_mn; ++k) {
    if (k >= nfxd) {
      int32_t pivot = k;
      double best_norm = column_tail_norm2(a, lda, k, m, k);
      for (int32_t j = k + 1; j < n; ++j) {
        const double cand = column_tail_norm2(a, lda, k, m, j);
        if (cand > best_norm) {
          best_norm = cand;
          pivot = j;
        }
      }
      if (pivot != k) {
        swap_columns(a, m, lda, k, pivot);
        std::swap(jpvt[k], jpvt[pivot]);
      }
    }

    T* col_k = a + col_idx(k, k, lda);
    larfg_impl(m - k, col_k, tau[k]);
    if (tau[k] != Traits::zero()) {
      const T conj_tau = Traits::conj(tau[k]);
      for (int32_t j = k + 1; j < n; ++j) {
        T dot = a[col_idx(k, j, lda)];
        for (int32_t i = k + 1; i < m; ++i) {
          dot += Traits::conj(a[col_idx(i, k, lda)]) * a[col_idx(i, j, lda)];
        }
        const T w = conj_tau * dot;
        a[col_idx(k, j, lda)] -= w;
        for (int32_t i = k + 1; i < m; ++i) {
          a[col_idx(i, j, lda)] -= a[col_idx(i, k, lda)] * w;
        }
      }
    }
  }
  info = 0;
}

// C-ABI wrapper functions for fallback_blas_table().
void fallback_spotrf(const char* uplo, const int32_t* n, float* a, const int32_t* lda,
                     int32_t* info) {
  int32_t status = 0;
  blas_fallback::potrf(*uplo, *n, a, *lda, status);
  *info = status;
}
void fallback_dpotrf(const char* uplo, const int32_t* n, double* a, const int32_t* lda,
                     int32_t* info) {
  int32_t status = 0;
  blas_fallback::potrf(*uplo, *n, a, *lda, status);
  *info = status;
}
void fallback_cpotrf(const char* uplo, const int32_t* n, void* a, const int32_t* lda,
                     int32_t* info) {
  int32_t status = 0;
  blas_fallback::potrf(*uplo, *n, static_cast<std::complex<float>*>(a), *lda, status);
  *info = status;
}
void fallback_zpotrf(const char* uplo, const int32_t* n, void* a, const int32_t* lda,
                     int32_t* info) {
  int32_t status = 0;
  blas_fallback::potrf(*uplo, *n, static_cast<std::complex<double>*>(a), *lda, status);
  *info = status;
}

void fallback_strsm(const char* side, const char* uplo, const char* transa, const char* diag,
                    const int32_t* m, const int32_t* n, const float* alpha, const float* a,
                    const int32_t* lda, float* b, const int32_t* ldb) {
  blas_fallback::trsm(*side, *uplo, *transa, *diag, *m, *n, *alpha, a, *lda, b, *ldb);
}
void fallback_dtrsm(const char* side, const char* uplo, const char* transa, const char* diag,
                    const int32_t* m, const int32_t* n, const double* alpha, const double* a,
                    const int32_t* lda, double* b, const int32_t* ldb) {
  blas_fallback::trsm(*side, *uplo, *transa, *diag, *m, *n, *alpha, a, *lda, b, *ldb);
}
void fallback_ctrsm(const char* side, const char* uplo, const char* transa, const char* diag,
                    const int32_t* m, const int32_t* n, const void* alpha, const void* a,
                    const int32_t* lda, void* b, const int32_t* ldb) {
  blas_fallback::trsm(
      *side, *uplo, *transa, *diag, *m, *n, *static_cast<const std::complex<float>*>(alpha),
      static_cast<const std::complex<float>*>(a), *lda, static_cast<std::complex<float>*>(b), *ldb);
}
void fallback_ztrsm(const char* side, const char* uplo, const char* transa, const char* diag,
                    const int32_t* m, const int32_t* n, const void* alpha, const void* a,
                    const int32_t* lda, void* b, const int32_t* ldb) {
  blas_fallback::trsm(*side, *uplo, *transa, *diag, *m, *n,
                      *static_cast<const std::complex<double>*>(alpha),
                      static_cast<const std::complex<double>*>(a), *lda,
                      static_cast<std::complex<double>*>(b), *ldb);
}

void fallback_ssyrk(const char* uplo, const char* trans, const int32_t* n, const int32_t* k,
                    const float* alpha, const float* a, const int32_t* lda, const float* beta,
                    float* c, const int32_t* ldc) {
  blas_fallback::syrk(*uplo, *trans, *n, *k, *alpha, a, *lda, *beta, c, *ldc);
}
void fallback_dsyrk(const char* uplo, const char* trans, const int32_t* n, const int32_t* k,
                    const double* alpha, const double* a, const int32_t* lda, const double* beta,
                    double* c, const int32_t* ldc) {
  blas_fallback::syrk(*uplo, *trans, *n, *k, *alpha, a, *lda, *beta, c, *ldc);
}
void fallback_cherk(const char* uplo, const char* trans, const int32_t* n, const int32_t* k,
                    const float* alpha, const void* a, const int32_t* lda, const float* beta,
                    void* c, const int32_t* ldc) {
  blas_fallback::herk(*uplo, *trans, *n, *k, *alpha, static_cast<const std::complex<float>*>(a),
                      *lda, *beta, static_cast<std::complex<float>*>(c), *ldc);
}
void fallback_zherk(const char* uplo, const char* trans, const int32_t* n, const int32_t* k,
                    const double* alpha, const void* a, const int32_t* lda, const double* beta,
                    void* c, const int32_t* ldc) {
  blas_fallback::herk(*uplo, *trans, *n, *k, *alpha, static_cast<const std::complex<double>*>(a),
                      *lda, *beta, static_cast<std::complex<double>*>(c), *ldc);
}

void fallback_sgemm(const char* transa, const char* transb, const int32_t* m, const int32_t* n,
                    const int32_t* k, const float* alpha, const float* a, const int32_t* lda,
                    const float* b, const int32_t* ldb, const float* beta, float* c,
                    const int32_t* ldc) {
  blas_fallback::gemm(*transa, *transb, *m, *n, *k, *alpha, a, *lda, b, *ldb, *beta, c, *ldc);
}
void fallback_dgemm(const char* transa, const char* transb, const int32_t* m, const int32_t* n,
                    const int32_t* k, const double* alpha, const double* a, const int32_t* lda,
                    const double* b, const int32_t* ldb, const double* beta, double* c,
                    const int32_t* ldc) {
  blas_fallback::gemm(*transa, *transb, *m, *n, *k, *alpha, a, *lda, b, *ldb, *beta, c, *ldc);
}
void fallback_cgemm(const char* transa, const char* transb, const int32_t* m, const int32_t* n,
                    const int32_t* k, const void* alpha, const void* a, const int32_t* lda,
                    const void* b, const int32_t* ldb, const void* beta, void* c,
                    const int32_t* ldc) {
  blas_fallback::gemm(*transa, *transb, *m, *n, *k, *static_cast<const std::complex<float>*>(alpha),
                      static_cast<const std::complex<float>*>(a), *lda,
                      static_cast<const std::complex<float>*>(b), *ldb,
                      *static_cast<const std::complex<float>*>(beta),
                      static_cast<std::complex<float>*>(c), *ldc);
}
void fallback_zgemm(const char* transa, const char* transb, const int32_t* m, const int32_t* n,
                    const int32_t* k, const void* alpha, const void* a, const int32_t* lda,
                    const void* b, const int32_t* ldb, const void* beta, void* c,
                    const int32_t* ldc) {
  blas_fallback::gemm(
      *transa, *transb, *m, *n, *k, *static_cast<const std::complex<double>*>(alpha),
      static_cast<const std::complex<double>*>(a), *lda,
      static_cast<const std::complex<double>*>(b), *ldb,
      *static_cast<const std::complex<double>*>(beta), static_cast<std::complex<double>*>(c), *ldc);
}

void fallback_dgeqp3(const int32_t* m, const int32_t* n, double* a, const int32_t* lda,
                     int32_t* jpvt, double* tau, double* work, const int32_t* lwork,
                     int32_t* info) {
  int32_t status = 0;
  blas_fallback::geqp3(*m, *n, a, *lda, jpvt, tau, work, *lwork, status);
  *info = status;
}
void fallback_zgeqp3(const int32_t* m, const int32_t* n, void* a, const int32_t* lda, int32_t* jpvt,
                     void* tau, void* work, const int32_t* lwork, double* rwork, int32_t* info) {
  int32_t status = 0;
  blas_fallback::geqp3(*m, *n, static_cast<std::complex<double>*>(a), *lda, jpvt,
                       static_cast<std::complex<double>*>(tau),
                       static_cast<std::complex<double>*>(work), *lwork, rwork, status);
  *info = status;
}

template <class Real>
bool close_real(Real actual, Real expected, Real tol) noexcept {
  return std::isfinite(actual) && std::abs(actual - expected) <= tol;
}

template <class Real>
bool close_complex(std::complex<Real> actual, std::complex<Real> expected, Real tol) noexcept {
  return close_real(actual.real(), expected.real(), tol) &&
         close_real(actual.imag(), expected.imag(), tol);
}

template <class Real, class PotrfFn, class TrsmFn, class SyrkFn, class GemmFn>
bool verify_real_blas_quad(PotrfFn potrf_fn, TrsmFn trsm_fn, SyrkFn syrk_fn, GemmFn gemm_fn,
                           Real tol) noexcept {
  const char uplo = 'L';
  const char side = 'L';
  const char trans_n = 'N';
  const char trans_t = 'T';
  const char diag = 'N';
  const int32_t n = 2;
  const Real one = Real{1};
  const Real zero = Real{0};

  // A = [[4, 2], [2, 5]] = L L^T with L = [[2, 0], [1, 2]] (column-major).
  Real a[4] = {Real{4}, Real{2}, Real{2}, Real{5}};
  int32_t info = -1;
  potrf_fn(&uplo, &n, a, &n, &info);
  if (info != 0 || !close_real(a[0], Real{2}, tol) || !close_real(a[1], Real{1}, tol) ||
      !close_real(a[3], Real{2}, tol)) {
    return false;
  }

  // Zero strict upper triangle so L is well-defined for gemm/syrk.
  a[2] = zero;
  // Solve L X = B with B = [[2, 4], [5, 6]] -> X = [[1, 2], [2, 2]].
  Real b[4] = {Real{2}, Real{5}, Real{4}, Real{6}};
  trsm_fn(&side, &uplo, &trans_n, &diag, &n, &n, &one, a, &n, b, &n);
  if (!close_real(b[0], Real{1}, tol) || !close_real(b[1], Real{2}, tol) ||
      !close_real(b[2], Real{2}, tol) || !close_real(b[3], Real{2}, tol)) {
    return false;
  }

  // C = L L^T via syrk (lower triangle).
  Real c_syrk[4] = {Real{-9}, Real{-9}, Real{-9}, Real{-9}};
  syrk_fn(&uplo, &trans_n, &n, &n, &one, a, &n, &zero, c_syrk, &n);
  if (!close_real(c_syrk[0], Real{4}, tol) || !close_real(c_syrk[1], Real{2}, tol) ||
      !close_real(c_syrk[3], Real{5}, tol)) {
    return false;
  }

  // C = L L^T via gemm.
  Real c_gemm[4] = {Real{-9}, Real{-9}, Real{-9}, Real{-9}};
  gemm_fn(&trans_n, &trans_t, &n, &n, &n, &one, a, &n, a, &n, &zero, c_gemm, &n);
  return close_real(c_gemm[0], Real{4}, tol) && close_real(c_gemm[1], Real{2}, tol) &&
         close_real(c_gemm[2], Real{2}, tol) && close_real(c_gemm[3], Real{5}, tol);
}

template <class Real, class PotrfFn, class TrsmFn, class HerkFn, class GemmFn>
bool verify_complex_blas_quad(PotrfFn potrf_fn, TrsmFn trsm_fn, HerkFn herk_fn, GemmFn gemm_fn,
                              Real tol) noexcept {
  using C = std::complex<Real>;
  const char uplo = 'L';
  const char side = 'L';
  const char trans_n = 'N';
  const char trans_c = 'C';
  const char diag = 'N';
  const int32_t n = 2;
  const Real one_r = Real{1};
  const Real zero_r = Real{0};
  const C one_c{Real{1}, Real{0}};
  const C zero_c{Real{0}, Real{0}};

  // A = [[4, 2-2i], [2+2i, 6]] = L L^H with L = [[2, 0], [1+i, 2]].
  C a[4] = {C{Real{4}, Real{0}}, C{Real{2}, Real{2}}, C{Real{2}, Real{-2}}, C{Real{6}, Real{0}}};
  int32_t info = -1;
  potrf_fn(&uplo, &n, a, &n, &info);
  if (info != 0 || !close_complex(a[0], C{Real{2}, Real{0}}, tol) ||
      !close_complex(a[1], C{Real{1}, Real{1}}, tol) ||
      !close_complex(a[3], C{Real{2}, Real{0}}, tol)) {
    return false;
  }

  a[2] = zero_c;
  // Solve L X = B with B = [[2, 2i], [3+i, -1+3i]] -> X = [[1, i], [1, i]].
  C b[4] = {C{Real{2}, Real{0}}, C{Real{3}, Real{1}}, C{Real{0}, Real{2}}, C{Real{-1}, Real{3}}};
  trsm_fn(&side, &uplo, &trans_n, &diag, &n, &n, &one_c, a, &n, b, &n);
  if (!close_complex(b[0], C{Real{1}, Real{0}}, tol) ||
      !close_complex(b[1], C{Real{1}, Real{0}}, tol) ||
      !close_complex(b[2], C{Real{0}, Real{1}}, tol) ||
      !close_complex(b[3], C{Real{0}, Real{1}}, tol)) {
    return false;
  }

  // C = L L^H via herk (lower triangle).
  C c_herk[4] = {C{Real{-9}, Real{9}}, C{Real{-9}, Real{9}}, C{Real{-9}, Real{9}},
                 C{Real{-9}, Real{9}}};
  herk_fn(&uplo, &trans_n, &n, &n, &one_r, a, &n, &zero_r, c_herk, &n);
  if (!close_complex(c_herk[0], C{Real{4}, Real{0}}, tol) ||
      !close_complex(c_herk[1], C{Real{2}, Real{2}}, tol) ||
      !close_complex(c_herk[3], C{Real{6}, Real{0}}, tol)) {
    return false;
  }

  // C = L L^H via gemm.
  C c_gemm[4] = {C{Real{-9}, Real{9}}, C{Real{-9}, Real{9}}, C{Real{-9}, Real{9}},
                 C{Real{-9}, Real{9}}};
  gemm_fn(&trans_n, &trans_c, &n, &n, &n, &one_c, a, &n, a, &n, &zero_c, c_gemm, &n);
  return close_complex(c_gemm[0], C{Real{4}, Real{0}}, tol) &&
         close_complex(c_gemm[1], C{Real{2}, Real{2}}, tol) &&
         close_complex(c_gemm[2], C{Real{2}, Real{-2}}, tol) &&
         close_complex(c_gemm[3], C{Real{6}, Real{0}}, tol);
}

bool verify_geqp3_pair(phx_dgeqp3_fn dgeqp3_fn, phx_zgeqp3_fn zgeqp3_fn) noexcept {
  constexpr double kTol = 1e-12;
  const int32_t m = 2;
  const int32_t n = 2;
  const int32_t query = -1;

  // Real 2x2: M = [[1, 3], [0, 4]] -> pivot col 2 (norm 5) before col 1 (norm 1).
  double a_real[4] = {1.0, 0.0, 3.0, 4.0};
  int32_t jpvt_real[2] = {0, 0};
  double tau_real[2] = {0.0, 0.0};
  double work_query_real = 0.0;
  int32_t info = -1;
  dgeqp3_fn(&m, &n, a_real, &m, jpvt_real, tau_real, &work_query_real, &query, &info);
  if (info != 0 || !(work_query_real >= 1.0)) return false;
  const int32_t lwork_real = std::max<int32_t>(32, static_cast<int32_t>(work_query_real) + 1);
  if (lwork_real > 4096) return false;
  double work_real[4096]{};
  dgeqp3_fn(&m, &n, a_real, &m, jpvt_real, tau_real, work_real, &lwork_real, &info);
  if (info != 0 || jpvt_real[0] != 2 || jpvt_real[1] != 1) return false;
  if (!close_real(std::abs(a_real[0]), 5.0, kTol) || !close_real(std::abs(a_real[3]), 0.8, kTol)) {
    return false;
  }

  // Complex 2x2: M = [[1, 3i], [0, 4]] -> pivot col 2 (norm 5) before col 1 (norm 1).
  std::complex<double> a_cplx[4] = {{1.0, 0.0}, {0.0, 0.0}, {0.0, 3.0}, {4.0, 0.0}};
  int32_t jpvt_cplx[2] = {0, 0};
  std::complex<double> tau_cplx[2] = {{0.0, 0.0}, {0.0, 0.0}};
  std::complex<double> work_query_cplx{0.0, 0.0};
  double rwork[4] = {0.0, 0.0, 0.0, 0.0};
  info = -1;
  zgeqp3_fn(&m, &n, a_cplx, &m, jpvt_cplx, tau_cplx, &work_query_cplx, &query, rwork, &info);
  if (info != 0 || !(work_query_cplx.real() >= 1.0)) return false;
  const int32_t lwork_cplx =
      std::max<int32_t>(32, static_cast<int32_t>(work_query_cplx.real()) + 1);
  if (lwork_cplx > 4096) return false;
  std::complex<double> work_cplx[4096]{};
  zgeqp3_fn(&m, &n, a_cplx, &m, jpvt_cplx, tau_cplx, work_cplx, &lwork_cplx, rwork, &info);
  if (info != 0 || jpvt_cplx[0] != 2 || jpvt_cplx[1] != 1) return false;
  return close_real(std::abs(a_cplx[0]), 5.0, kTol) && close_real(std::abs(a_cplx[3]), 0.8, kTol);
}

bool table_has_all_entries(const phx_blas_table& tbl) noexcept {
  return tbl.spotrf_ != nullptr && tbl.dpotrf_ != nullptr && tbl.cpotrf_ != nullptr &&
         tbl.zpotrf_ != nullptr && tbl.strsm_ != nullptr && tbl.dtrsm_ != nullptr &&
         tbl.ctrsm_ != nullptr && tbl.ztrsm_ != nullptr && tbl.ssyrk_ != nullptr &&
         tbl.dsyrk_ != nullptr && tbl.cherk_ != nullptr && tbl.zherk_ != nullptr &&
         tbl.sgemm_ != nullptr && tbl.dgemm_ != nullptr && tbl.cgemm_ != nullptr &&
         tbl.zgemm_ != nullptr && tbl.dgeqp3_ != nullptr && tbl.zgeqp3_ != nullptr;
}

bool verify_blas_table(const phx_blas_table& tbl) noexcept {
  if (!verify_real_blas_quad<float>(tbl.spotrf_, tbl.strsm_, tbl.ssyrk_, tbl.sgemm_, 1e-5f)) {
    return false;
  }
  if (!verify_real_blas_quad<double>(tbl.dpotrf_, tbl.dtrsm_, tbl.dsyrk_, tbl.dgemm_, 1e-12)) {
    return false;
  }
  if (!verify_complex_blas_quad<float>(tbl.cpotrf_, tbl.ctrsm_, tbl.cherk_, tbl.cgemm_, 1e-5f)) {
    return false;
  }
  if (!verify_complex_blas_quad<double>(tbl.zpotrf_, tbl.ztrsm_, tbl.zherk_, tbl.zgemm_, 1e-12)) {
    return false;
  }
  return verify_geqp3_pair(tbl.dgeqp3_, tbl.zgeqp3_);
}

}  // namespace

phx_blas_table fallback_blas_table() noexcept {
  return phx_blas_table{
      fallback_spotrf, fallback_dpotrf, fallback_cpotrf, fallback_zpotrf, fallback_strsm,
      fallback_dtrsm,  fallback_ctrsm,  fallback_ztrsm,  fallback_ssyrk,  fallback_dsyrk,
      fallback_cherk,  fallback_zherk,  fallback_sgemm,  fallback_dgemm,  fallback_cgemm,
      fallback_zgemm,  fallback_dgeqp3, fallback_zgeqp3,
  };
}

int32_t register_blas_table(const phx_blas_table* table) noexcept {
  if (table == nullptr || !table_has_all_entries(*table)) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  const phx_blas_table candidate = *table;
  if (!verify_blas_table(candidate)) {
    return PHX_COMPUTE_INTERNAL_ERROR;
  }
  try {
    auto owned = std::make_unique<phx_blas_table>(candidate);
    const phx_blas_table* ptr = owned.get();
    const std::lock_guard lock(table_mutex);
    published_tables.push_back(std::move(owned));
    active_table.store(ptr, std::memory_order_release);
    return PHX_COMPUTE_OK;
  } catch (const std::bad_alloc&) {
    return PHX_COMPUTE_ALLOCATION_FAILURE;
  } catch (...) {
    return PHX_COMPUTE_INTERNAL_ERROR;
  }
}

bool blas_registered() noexcept { return active_table.load(std::memory_order_acquire) != nullptr; }

const phx_blas_table* registered_blas_table() noexcept {
  return active_table.load(std::memory_order_acquire);
}

namespace blas_fallback {

void potrf(char uplo, int32_t n, float* a, int32_t lda, int32_t& info) noexcept {
  potrf_impl(uplo, n, a, lda, info);
}
void potrf(char uplo, int32_t n, double* a, int32_t lda, int32_t& info) noexcept {
  potrf_impl(uplo, n, a, lda, info);
}
void potrf(char uplo, int32_t n, std::complex<float>* a, int32_t lda, int32_t& info) noexcept {
  potrf_impl(uplo, n, a, lda, info);
}
void potrf(char uplo, int32_t n, std::complex<double>* a, int32_t lda, int32_t& info) noexcept {
  potrf_impl(uplo, n, a, lda, info);
}

void trsm(char side, char uplo, char transa, char diag, int32_t m, int32_t n, float alpha,
          const float* a, int32_t lda, float* b, int32_t ldb) noexcept {
  trsm_impl(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb);
}
void trsm(char side, char uplo, char transa, char diag, int32_t m, int32_t n, double alpha,
          const double* a, int32_t lda, double* b, int32_t ldb) noexcept {
  trsm_impl(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb);
}
void trsm(char side, char uplo, char transa, char diag, int32_t m, int32_t n,
          std::complex<float> alpha, const std::complex<float>* a, int32_t lda,
          std::complex<float>* b, int32_t ldb) noexcept {
  trsm_impl(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb);
}
void trsm(char side, char uplo, char transa, char diag, int32_t m, int32_t n,
          std::complex<double> alpha, const std::complex<double>* a, int32_t lda,
          std::complex<double>* b, int32_t ldb) noexcept {
  trsm_impl(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb);
}

void syrk(char uplo, char trans, int32_t n, int32_t k, float alpha, const float* a, int32_t lda,
          float beta, float* c, int32_t ldc) noexcept {
  syrk_impl(uplo, trans, n, k, alpha, a, lda, beta, c, ldc);
}
void syrk(char uplo, char trans, int32_t n, int32_t k, double alpha, const double* a, int32_t lda,
          double beta, double* c, int32_t ldc) noexcept {
  syrk_impl(uplo, trans, n, k, alpha, a, lda, beta, c, ldc);
}

void herk(char uplo, char trans, int32_t n, int32_t k, float alpha, const std::complex<float>* a,
          int32_t lda, float beta, std::complex<float>* c, int32_t ldc) noexcept {
  herk_impl(uplo, trans, n, k, alpha, a, lda, beta, c, ldc);
}
void herk(char uplo, char trans, int32_t n, int32_t k, double alpha, const std::complex<double>* a,
          int32_t lda, double beta, std::complex<double>* c, int32_t ldc) noexcept {
  herk_impl(uplo, trans, n, k, alpha, a, lda, beta, c, ldc);
}

void gemm(char transa, char transb, int32_t m, int32_t n, int32_t k, float alpha, const float* a,
          int32_t lda, const float* b, int32_t ldb, float beta, float* c, int32_t ldc) noexcept {
  gemm_impl(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}
void gemm(char transa, char transb, int32_t m, int32_t n, int32_t k, double alpha, const double* a,
          int32_t lda, const double* b, int32_t ldb, double beta, double* c, int32_t ldc) noexcept {
  gemm_impl(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}
void gemm(char transa, char transb, int32_t m, int32_t n, int32_t k, std::complex<float> alpha,
          const std::complex<float>* a, int32_t lda, const std::complex<float>* b, int32_t ldb,
          std::complex<float> beta, std::complex<float>* c, int32_t ldc) noexcept {
  gemm_impl(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}
void gemm(char transa, char transb, int32_t m, int32_t n, int32_t k, std::complex<double> alpha,
          const std::complex<double>* a, int32_t lda, const std::complex<double>* b, int32_t ldb,
          std::complex<double> beta, std::complex<double>* c, int32_t ldc) noexcept {
  gemm_impl(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

void geqp3(int32_t m, int32_t n, double* a, int32_t lda, int32_t* jpvt, double* tau, double* work,
           int32_t lwork, int32_t& info) noexcept {
  geqp3_impl(m, n, a, lda, jpvt, tau, work, lwork, info);
}
void geqp3(int32_t m, int32_t n, std::complex<double>* a, int32_t lda, int32_t* jpvt,
           std::complex<double>* tau, std::complex<double>* work, int32_t lwork, double* /*rwork*/,
           int32_t& info) noexcept {
  geqp3_impl(m, n, a, lda, jpvt, tau, work, lwork, info);
}

}  // namespace blas_fallback

namespace blas {

void potrf(char uplo, int32_t n, float* a, int32_t lda, int32_t& info) noexcept {
  const phx_blas_table* tbl = registered_blas_table();
  if (tbl == nullptr || n <= kSmallFrontThreshold) {
    blas_fallback::potrf(uplo, n, a, lda, info);
    return;
  }
  tbl->spotrf_(&uplo, &n, a, &lda, &info);
}

void potrf(char uplo, int32_t n, double* a, int32_t lda, int32_t& info) noexcept {
  const phx_blas_table* tbl = registered_blas_table();
  if (tbl == nullptr || n <= kSmallFrontThreshold) {
    blas_fallback::potrf(uplo, n, a, lda, info);
    return;
  }
  tbl->dpotrf_(&uplo, &n, a, &lda, &info);
}

void potrf(char uplo, int32_t n, std::complex<float>* a, int32_t lda, int32_t& info) noexcept {
  const phx_blas_table* tbl = registered_blas_table();
  if (tbl == nullptr || n <= kSmallFrontThreshold) {
    blas_fallback::potrf(uplo, n, a, lda, info);
    return;
  }
  tbl->cpotrf_(&uplo, &n, a, &lda, &info);
}

void potrf(char uplo, int32_t n, std::complex<double>* a, int32_t lda, int32_t& info) noexcept {
  const phx_blas_table* tbl = registered_blas_table();
  if (tbl == nullptr || n <= kSmallFrontThreshold) {
    blas_fallback::potrf(uplo, n, a, lda, info);
    return;
  }
  tbl->zpotrf_(&uplo, &n, a, &lda, &info);
}

void trsm(char side, char uplo, char transa, char diag, int32_t m, int32_t n, float alpha,
          const float* a, int32_t lda, float* b, int32_t ldb) noexcept {
  const phx_blas_table* tbl = registered_blas_table();
  if (tbl == nullptr || std::max(m, n) <= kSmallFrontThreshold) {
    blas_fallback::trsm(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb);
    return;
  }
  tbl->strsm_(&side, &uplo, &transa, &diag, &m, &n, &alpha, a, &lda, b, &ldb);
}

void trsm(char side, char uplo, char transa, char diag, int32_t m, int32_t n, double alpha,
          const double* a, int32_t lda, double* b, int32_t ldb) noexcept {
  const phx_blas_table* tbl = registered_blas_table();
  if (tbl == nullptr || std::max(m, n) <= kSmallFrontThreshold) {
    blas_fallback::trsm(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb);
    return;
  }
  tbl->dtrsm_(&side, &uplo, &transa, &diag, &m, &n, &alpha, a, &lda, b, &ldb);
}

void trsm(char side, char uplo, char transa, char diag, int32_t m, int32_t n,
          std::complex<float> alpha, const std::complex<float>* a, int32_t lda,
          std::complex<float>* b, int32_t ldb) noexcept {
  const phx_blas_table* tbl = registered_blas_table();
  if (tbl == nullptr || std::max(m, n) <= kSmallFrontThreshold) {
    blas_fallback::trsm(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb);
    return;
  }
  tbl->ctrsm_(&side, &uplo, &transa, &diag, &m, &n, &alpha, a, &lda, b, &ldb);
}

void trsm(char side, char uplo, char transa, char diag, int32_t m, int32_t n,
          std::complex<double> alpha, const std::complex<double>* a, int32_t lda,
          std::complex<double>* b, int32_t ldb) noexcept {
  const phx_blas_table* tbl = registered_blas_table();
  if (tbl == nullptr || std::max(m, n) <= kSmallFrontThreshold) {
    blas_fallback::trsm(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb);
    return;
  }
  tbl->ztrsm_(&side, &uplo, &transa, &diag, &m, &n, &alpha, a, &lda, b, &ldb);
}

void syrk(char uplo, char trans, int32_t n, int32_t k, float alpha, const float* a, int32_t lda,
          float beta, float* c, int32_t ldc) noexcept {
  const phx_blas_table* tbl = registered_blas_table();
  if (tbl == nullptr || std::max(n, k) <= kSmallFrontThreshold) {
    blas_fallback::syrk(uplo, trans, n, k, alpha, a, lda, beta, c, ldc);
    return;
  }
  tbl->ssyrk_(&uplo, &trans, &n, &k, &alpha, a, &lda, &beta, c, &ldc);
}

void syrk(char uplo, char trans, int32_t n, int32_t k, double alpha, const double* a, int32_t lda,
          double beta, double* c, int32_t ldc) noexcept {
  const phx_blas_table* tbl = registered_blas_table();
  if (tbl == nullptr || std::max(n, k) <= kSmallFrontThreshold) {
    blas_fallback::syrk(uplo, trans, n, k, alpha, a, lda, beta, c, ldc);
    return;
  }
  tbl->dsyrk_(&uplo, &trans, &n, &k, &alpha, a, &lda, &beta, c, &ldc);
}

void herk(char uplo, char trans, int32_t n, int32_t k, float alpha, const std::complex<float>* a,
          int32_t lda, float beta, std::complex<float>* c, int32_t ldc) noexcept {
  const phx_blas_table* tbl = registered_blas_table();
  if (tbl == nullptr || std::max(n, k) <= kSmallFrontThreshold) {
    blas_fallback::herk(uplo, trans, n, k, alpha, a, lda, beta, c, ldc);
    return;
  }
  tbl->cherk_(&uplo, &trans, &n, &k, &alpha, a, &lda, &beta, c, &ldc);
}

void herk(char uplo, char trans, int32_t n, int32_t k, double alpha, const std::complex<double>* a,
          int32_t lda, double beta, std::complex<double>* c, int32_t ldc) noexcept {
  const phx_blas_table* tbl = registered_blas_table();
  if (tbl == nullptr || std::max(n, k) <= kSmallFrontThreshold) {
    blas_fallback::herk(uplo, trans, n, k, alpha, a, lda, beta, c, ldc);
    return;
  }
  tbl->zherk_(&uplo, &trans, &n, &k, &alpha, a, &lda, &beta, c, &ldc);
}

void gemm(char transa, char transb, int32_t m, int32_t n, int32_t k, float alpha, const float* a,
          int32_t lda, const float* b, int32_t ldb, float beta, float* c, int32_t ldc) noexcept {
  const phx_blas_table* tbl = registered_blas_table();
  if (tbl == nullptr || std::max({m, n, k}) <= kSmallFrontThreshold) {
    blas_fallback::gemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    return;
  }
  tbl->sgemm_(&transa, &transb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
}

void gemm(char transa, char transb, int32_t m, int32_t n, int32_t k, double alpha, const double* a,
          int32_t lda, const double* b, int32_t ldb, double beta, double* c, int32_t ldc) noexcept {
  const phx_blas_table* tbl = registered_blas_table();
  if (tbl == nullptr || std::max({m, n, k}) <= kSmallFrontThreshold) {
    blas_fallback::gemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    return;
  }
  tbl->dgemm_(&transa, &transb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
}

void gemm(char transa, char transb, int32_t m, int32_t n, int32_t k, std::complex<float> alpha,
          const std::complex<float>* a, int32_t lda, const std::complex<float>* b, int32_t ldb,
          std::complex<float> beta, std::complex<float>* c, int32_t ldc) noexcept {
  const phx_blas_table* tbl = registered_blas_table();
  if (tbl == nullptr || std::max({m, n, k}) <= kSmallFrontThreshold) {
    blas_fallback::gemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    return;
  }
  tbl->cgemm_(&transa, &transb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
}

void gemm(char transa, char transb, int32_t m, int32_t n, int32_t k, std::complex<double> alpha,
          const std::complex<double>* a, int32_t lda, const std::complex<double>* b, int32_t ldb,
          std::complex<double> beta, std::complex<double>* c, int32_t ldc) noexcept {
  const phx_blas_table* tbl = registered_blas_table();
  if (tbl == nullptr || std::max({m, n, k}) <= kSmallFrontThreshold) {
    blas_fallback::gemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    return;
  }
  tbl->zgemm_(&transa, &transb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
}

void geqp3(int32_t m, int32_t n, double* a, int32_t lda, int32_t* jpvt, double* tau, double* work,
           int32_t lwork, int32_t& info) noexcept {
  const phx_blas_table* tbl = registered_blas_table();
  if (tbl == nullptr || std::max(m, n) <= kSmallFrontThreshold) {
    blas_fallback::geqp3(m, n, a, lda, jpvt, tau, work, lwork, info);
    return;
  }
  tbl->dgeqp3_(&m, &n, a, &lda, jpvt, tau, work, &lwork, &info);
}

void geqp3(int32_t m, int32_t n, std::complex<double>* a, int32_t lda, int32_t* jpvt,
           std::complex<double>* tau, std::complex<double>* work, int32_t lwork, double* rwork,
           int32_t& info) noexcept {
  const phx_blas_table* tbl = registered_blas_table();
  if (tbl == nullptr || std::max(m, n) <= kSmallFrontThreshold) {
    blas_fallback::geqp3(m, n, a, lda, jpvt, tau, work, lwork, rwork, info);
    return;
  }
  tbl->zgeqp3_(&m, &n, a, &lda, jpvt, tau, work, &lwork, rwork, &info);
}

}  // namespace blas

}  // namespace phx::compute
