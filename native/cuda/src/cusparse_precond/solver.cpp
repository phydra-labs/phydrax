// Copyright (c) 2026 PHYDRA, Inc. All rights reserved.

#ifndef DISABLE_CUSPARSE_DEPRECATED
#define DISABLE_CUSPARSE_DEPRECATED
#endif

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <cuComplex.h>
#include <cuda_runtime_api.h>
#include <cusparse.h>
#include <xla/ffi/api/ffi.h>

#include "phx_cuda_common.hpp"

namespace ffi = xla::ffi;

namespace {

static_assert(sizeof(std::complex<float>) == sizeof(cuComplex),
              "std::complex<float> must match cuComplex byte size");
static_assert(sizeof(std::complex<double>) == sizeof(cuDoubleComplex),
              "std::complex<double> must match cuDoubleComplex byte size");

// Matches phydrax.linalg._sparse_factorizations.SparseFactorizationStatus.
constexpr int32_t kFactorStatusSuccess = 0;
constexpr int32_t kFactorStatusZeroPivot = 1;
constexpr int32_t kFactorStatusNonpositivePivot = 2;

// Matches phydrax.linalg._sparse_triangular.SparseTriangularStatus.
constexpr int32_t kTriStatusSuccess = 0;
constexpr int32_t kTriStatusZeroPivot = 1;

constexpr int64_t kModeIlu0 = 0;
constexpr int64_t kModeIc0 = 1;
constexpr int64_t kModeTriangular = 2;

constexpr int64_t kTriangleLower = 0;
constexpr int64_t kTriangleUpper = 1;

constexpr int64_t kOpNonTranspose = 0;
constexpr int64_t kOpTranspose = 1;
constexpr int64_t kOpConjTranspose = 2;

#define PHX_CUDA_CHECK(call)                                                                 \
  do {                                                                                       \
    const cudaError_t status_ = (call);                                                      \
    if (status_ != cudaSuccess)                                                              \
      return phx::cuda::ffi_error(std::string("cuSPARSE precond CUDA failure in ") + #call + \
                                  ": " + cudaGetErrorString(status_));                       \
  } while (0)

#define PHX_CUSPARSE_CHECK(call)                                                               \
  do {                                                                                         \
    const cusparseStatus_t status_ = (call);                                                   \
    if (status_ != CUSPARSE_STATUS_SUCCESS)                                                    \
      return phx::cuda::ffi_error(std::string("cuSPARSE precond failure in ") + #call + ": " + \
                                  cusparseGetErrorString(status_) + " (status " +              \
                                  std::to_string(static_cast<int>(status_)) + ")");            \
  } while (0)

bool checked_mul_bytes(int64_t count, size_t item_bytes, size_t* out) noexcept {
  if (count < 0 || item_bytes == 0 || out == nullptr) return false;
  const uint64_t ucount = static_cast<uint64_t>(count);
  if (ucount > std::numeric_limits<size_t>::max() / item_bytes) return false;
  *out = static_cast<size_t>(ucount) * item_bytes;
  return true;
}

template <ffi::DataType T>
struct Traits;

template <>
struct Traits<ffi::F32> {
  using Scalar = float;
  using CusparseScalar = float;
  static constexpr cudaDataType kCudaType = CUDA_R_32F;
  static constexpr bool kIsComplex = false;

  static CusparseScalar one() noexcept { return 1.0f; }

  static cusparseStatus_t csrilu02_buffer_size(cusparseHandle_t handle, int m, int nnz,
                                               cusparseMatDescr_t descr, void* values,
                                               const int* offsets, const int* columns,
                                               csrilu02Info_t info, int* buffer_bytes) {
    return cusparseScsrilu02_bufferSize(handle, m, nnz, descr, static_cast<float*>(values), offsets,
                                        columns, info, buffer_bytes);
  }
  static cusparseStatus_t csrilu02_analysis(cusparseHandle_t handle, int m, int nnz,
                                            cusparseMatDescr_t descr, const void* values,
                                            const int* offsets, const int* columns,
                                            csrilu02Info_t info, cusparseSolvePolicy_t policy,
                                            void* buffer) {
    return cusparseScsrilu02_analysis(handle, m, nnz, descr, static_cast<const float*>(values),
                                      offsets, columns, info, policy, buffer);
  }
  static cusparseStatus_t csrilu02(cusparseHandle_t handle, int m, int nnz,
                                   cusparseMatDescr_t descr, void* values, const int* offsets,
                                   const int* columns, csrilu02Info_t info,
                                   cusparseSolvePolicy_t policy, void* buffer) {
    return cusparseScsrilu02(handle, m, nnz, descr, static_cast<float*>(values), offsets, columns,
                             info, policy, buffer);
  }
  static cusparseStatus_t csric02_buffer_size(cusparseHandle_t handle, int m, int nnz,
                                              cusparseMatDescr_t descr, void* values,
                                              const int* offsets, const int* columns,
                                              csric02Info_t info, int* buffer_bytes) {
    return cusparseScsric02_bufferSize(handle, m, nnz, descr, static_cast<float*>(values), offsets,
                                       columns, info, buffer_bytes);
  }
  static cusparseStatus_t csric02_analysis(cusparseHandle_t handle, int m, int nnz,
                                           cusparseMatDescr_t descr, const void* values,
                                           const int* offsets, const int* columns,
                                           csric02Info_t info, cusparseSolvePolicy_t policy,
                                           void* buffer) {
    return cusparseScsric02_analysis(handle, m, nnz, descr, static_cast<const float*>(values),
                                     offsets, columns, info, policy, buffer);
  }
  static cusparseStatus_t csric02(cusparseHandle_t handle, int m, int nnz, cusparseMatDescr_t descr,
                                  void* values, const int* offsets, const int* columns,
                                  csric02Info_t info, cusparseSolvePolicy_t policy, void* buffer) {
    return cusparseScsric02(handle, m, nnz, descr, static_cast<float*>(values), offsets, columns,
                            info, policy, buffer);
  }
};

template <>
struct Traits<ffi::F64> {
  using Scalar = double;
  using CusparseScalar = double;
  static constexpr cudaDataType kCudaType = CUDA_R_64F;
  static constexpr bool kIsComplex = false;

  static CusparseScalar one() noexcept { return 1.0; }

  static cusparseStatus_t csrilu02_buffer_size(cusparseHandle_t handle, int m, int nnz,
                                               cusparseMatDescr_t descr, void* values,
                                               const int* offsets, const int* columns,
                                               csrilu02Info_t info, int* buffer_bytes) {
    return cusparseDcsrilu02_bufferSize(handle, m, nnz, descr, static_cast<double*>(values),
                                        offsets, columns, info, buffer_bytes);
  }
  static cusparseStatus_t csrilu02_analysis(cusparseHandle_t handle, int m, int nnz,
                                            cusparseMatDescr_t descr, const void* values,
                                            const int* offsets, const int* columns,
                                            csrilu02Info_t info, cusparseSolvePolicy_t policy,
                                            void* buffer) {
    return cusparseDcsrilu02_analysis(handle, m, nnz, descr, static_cast<const double*>(values),
                                      offsets, columns, info, policy, buffer);
  }
  static cusparseStatus_t csrilu02(cusparseHandle_t handle, int m, int nnz,
                                   cusparseMatDescr_t descr, void* values, const int* offsets,
                                   const int* columns, csrilu02Info_t info,
                                   cusparseSolvePolicy_t policy, void* buffer) {
    return cusparseDcsrilu02(handle, m, nnz, descr, static_cast<double*>(values), offsets, columns,
                             info, policy, buffer);
  }
  static cusparseStatus_t csric02_buffer_size(cusparseHandle_t handle, int m, int nnz,
                                              cusparseMatDescr_t descr, void* values,
                                              const int* offsets, const int* columns,
                                              csric02Info_t info, int* buffer_bytes) {
    return cusparseDcsric02_bufferSize(handle, m, nnz, descr, static_cast<double*>(values), offsets,
                                       columns, info, buffer_bytes);
  }
  static cusparseStatus_t csric02_analysis(cusparseHandle_t handle, int m, int nnz,
                                           cusparseMatDescr_t descr, const void* values,
                                           const int* offsets, const int* columns,
                                           csric02Info_t info, cusparseSolvePolicy_t policy,
                                           void* buffer) {
    return cusparseDcsric02_analysis(handle, m, nnz, descr, static_cast<const double*>(values),
                                     offsets, columns, info, policy, buffer);
  }
  static cusparseStatus_t csric02(cusparseHandle_t handle, int m, int nnz, cusparseMatDescr_t descr,
                                  void* values, const int* offsets, const int* columns,
                                  csric02Info_t info, cusparseSolvePolicy_t policy, void* buffer) {
    return cusparseDcsric02(handle, m, nnz, descr, static_cast<double*>(values), offsets, columns,
                            info, policy, buffer);
  }
};

template <>
struct Traits<ffi::C64> {
  using Scalar = std::complex<float>;
  using CusparseScalar = cuComplex;
  static constexpr cudaDataType kCudaType = CUDA_C_32F;
  static constexpr bool kIsComplex = true;

  static CusparseScalar one() noexcept { return make_cuComplex(1.0f, 0.0f); }

  static cusparseStatus_t csrilu02_buffer_size(cusparseHandle_t handle, int m, int nnz,
                                               cusparseMatDescr_t descr, void* values,
                                               const int* offsets, const int* columns,
                                               csrilu02Info_t info, int* buffer_bytes) {
    return cusparseCcsrilu02_bufferSize(handle, m, nnz, descr, static_cast<cuComplex*>(values),
                                        offsets, columns, info, buffer_bytes);
  }
  static cusparseStatus_t csrilu02_analysis(cusparseHandle_t handle, int m, int nnz,
                                            cusparseMatDescr_t descr, const void* values,
                                            const int* offsets, const int* columns,
                                            csrilu02Info_t info, cusparseSolvePolicy_t policy,
                                            void* buffer) {
    return cusparseCcsrilu02_analysis(handle, m, nnz, descr, static_cast<const cuComplex*>(values),
                                      offsets, columns, info, policy, buffer);
  }
  static cusparseStatus_t csrilu02(cusparseHandle_t handle, int m, int nnz,
                                   cusparseMatDescr_t descr, void* values, const int* offsets,
                                   const int* columns, csrilu02Info_t info,
                                   cusparseSolvePolicy_t policy, void* buffer) {
    return cusparseCcsrilu02(handle, m, nnz, descr, static_cast<cuComplex*>(values), offsets,
                             columns, info, policy, buffer);
  }
  static cusparseStatus_t csric02_buffer_size(cusparseHandle_t handle, int m, int nnz,
                                              cusparseMatDescr_t descr, void* values,
                                              const int* offsets, const int* columns,
                                              csric02Info_t info, int* buffer_bytes) {
    return cusparseCcsric02_bufferSize(handle, m, nnz, descr, static_cast<cuComplex*>(values),
                                       offsets, columns, info, buffer_bytes);
  }
  static cusparseStatus_t csric02_analysis(cusparseHandle_t handle, int m, int nnz,
                                           cusparseMatDescr_t descr, const void* values,
                                           const int* offsets, const int* columns,
                                           csric02Info_t info, cusparseSolvePolicy_t policy,
                                           void* buffer) {
    return cusparseCcsric02_analysis(handle, m, nnz, descr, static_cast<const cuComplex*>(values),
                                     offsets, columns, info, policy, buffer);
  }
  static cusparseStatus_t csric02(cusparseHandle_t handle, int m, int nnz, cusparseMatDescr_t descr,
                                  void* values, const int* offsets, const int* columns,
                                  csric02Info_t info, cusparseSolvePolicy_t policy, void* buffer) {
    return cusparseCcsric02(handle, m, nnz, descr, static_cast<cuComplex*>(values), offsets,
                            columns, info, policy, buffer);
  }
};

template <>
struct Traits<ffi::C128> {
  using Scalar = std::complex<double>;
  using CusparseScalar = cuDoubleComplex;
  static constexpr cudaDataType kCudaType = CUDA_C_64F;
  static constexpr bool kIsComplex = true;

  static CusparseScalar one() noexcept { return make_cuDoubleComplex(1.0, 0.0); }

  static cusparseStatus_t csrilu02_buffer_size(cusparseHandle_t handle, int m, int nnz,
                                               cusparseMatDescr_t descr, void* values,
                                               const int* offsets, const int* columns,
                                               csrilu02Info_t info, int* buffer_bytes) {
    return cusparseZcsrilu02_bufferSize(handle, m, nnz, descr,
                                        static_cast<cuDoubleComplex*>(values), offsets, columns,
                                        info, buffer_bytes);
  }
  static cusparseStatus_t csrilu02_analysis(cusparseHandle_t handle, int m, int nnz,
                                            cusparseMatDescr_t descr, const void* values,
                                            const int* offsets, const int* columns,
                                            csrilu02Info_t info, cusparseSolvePolicy_t policy,
                                            void* buffer) {
    return cusparseZcsrilu02_analysis(handle, m, nnz, descr,
                                      static_cast<const cuDoubleComplex*>(values), offsets, columns,
                                      info, policy, buffer);
  }
  static cusparseStatus_t csrilu02(cusparseHandle_t handle, int m, int nnz,
                                   cusparseMatDescr_t descr, void* values, const int* offsets,
                                   const int* columns, csrilu02Info_t info,
                                   cusparseSolvePolicy_t policy, void* buffer) {
    return cusparseZcsrilu02(handle, m, nnz, descr, static_cast<cuDoubleComplex*>(values), offsets,
                             columns, info, policy, buffer);
  }
  static cusparseStatus_t csric02_buffer_size(cusparseHandle_t handle, int m, int nnz,
                                              cusparseMatDescr_t descr, void* values,
                                              const int* offsets, const int* columns,
                                              csric02Info_t info, int* buffer_bytes) {
    return cusparseZcsric02_bufferSize(handle, m, nnz, descr, static_cast<cuDoubleComplex*>(values),
                                       offsets, columns, info, buffer_bytes);
  }
  static cusparseStatus_t csric02_analysis(cusparseHandle_t handle, int m, int nnz,
                                           cusparseMatDescr_t descr, const void* values,
                                           const int* offsets, const int* columns,
                                           csric02Info_t info, cusparseSolvePolicy_t policy,
                                           void* buffer) {
    return cusparseZcsric02_analysis(handle, m, nnz, descr,
                                     static_cast<const cuDoubleComplex*>(values), offsets, columns,
                                     info, policy, buffer);
  }
  static cusparseStatus_t csric02(cusparseHandle_t handle, int m, int nnz, cusparseMatDescr_t descr,
                                  void* values, const int* offsets, const int* columns,
                                  csric02Info_t info, cusparseSolvePolicy_t policy, void* buffer) {
    return cusparseZcsric02(handle, m, nnz, descr, static_cast<cuDoubleComplex*>(values), offsets,
                            columns, info, policy, buffer);
  }
};

struct Options {
  int64_t partition = 0;
  int64_t capacity = 0;
  int64_t mode = 0;
  int64_t triangle = 0;
  int64_t unit_diagonal = 0;

  ffi::Error validate() const {
    if (partition <= 0) {
      return ffi::Error::InvalidArgument("cuSPARSE precond partition must be positive");
    }
    if (capacity < 1) {
      return ffi::Error::InvalidArgument("cuSPARSE precond capacity must be positive");
    }
    if (mode != kModeIlu0 && mode != kModeIc0 && mode != kModeTriangular) {
      return ffi::Error::InvalidArgument(
          "cuSPARSE precond mode must be 0 (ilu0), 1 (ic0), or 2 (triangular)");
    }
    if (triangle != kTriangleLower && triangle != kTriangleUpper) {
      return ffi::Error::InvalidArgument(
          "cuSPARSE precond triangle must be 0 (lower) or 1 (upper)");
    }
    if (unit_diagonal != 0 && unit_diagonal != 1) {
      return ffi::Error::InvalidArgument("cuSPARSE precond unit_diagonal must be 0 or 1");
    }
    if ((mode == kModeIlu0 || mode == kModeIc0) &&
        (triangle != kTriangleLower || unit_diagonal != 0)) {
      return ffi::Error::InvalidArgument(
          "cuSPARSE precond ILU0/IC0 require triangle=0 (lower) and unit_diagonal=0");
    }
    return ffi::Error::Success();
  }
};

int32_t structural_zero_status(int64_t mode) noexcept {
  if (mode == kModeIc0) return kFactorStatusNonpositivePivot;
  if (mode == kModeTriangular) return kTriStatusZeroPivot;
  return kFactorStatusZeroPivot;
}

struct SpSvPlan {
  cusparseSpMatDescr_t mat = nullptr;
  cusparseSpSVDescr_t descr = nullptr;
  void* buffer = nullptr;
  size_t buffer_bytes = 0;
  uint64_t synced_generation = 0;
  bool analyzed = false;
};

struct PrecondEntry {
  std::mutex operation_mu;
  cudaEvent_t done = nullptr;
  cusparseHandle_t handle = nullptr;
  cusparseMatDescr_t legacy_descr = nullptr;
  csrilu02Info_t ilu_info = nullptr;
  csric02Info_t ic_info = nullptr;
  void* factor_buffer = nullptr;
  int32_t* d_offsets = nullptr;
  int32_t* d_columns = nullptr;
  void* d_factor_values = nullptr;
  void* d_vec_buf = nullptr;
  cusparseDnVecDescr_t vec_x = nullptr;
  cusparseDnVecDescr_t vec_y = nullptr;
  // [sweep_idx][op_idx]: sweep 0 = lower/primary, sweep 1 = upper (ILU0).
  std::array<std::array<SpSvPlan, 3>, 2> spsv_plans{};
  uint32_t fp[2] = {0, 0};
  int64_t n = 0;
  int64_t nnz = 0;
  int64_t batch = 1;
  size_t scalar_bytes = 0;
  int device = -1;
  cudaDataType dtype = CUDA_R_64F;
  Options options{};
  uint64_t values_generation = 0;
  bool structural_zero_pivot = false;
  bool factorized = false;
  int32_t factor_status = kFactorStatusSuccess;

  ~PrecondEntry() noexcept {
    int previous = -1;
    bool restore = false;
    bool device_ready = false;
    if (device >= 0) {
      const cudaError_t get_status = cudaGetDevice(&previous);
      if (get_status != cudaSuccess) {
        phx::cuda::set_cleanup_error("cuSPARSE precond get device", cudaGetErrorString(get_status));
      } else {
        restore = previous != device;
        const cudaError_t set_status = restore ? cudaSetDevice(device) : cudaSuccess;
        if (set_status != cudaSuccess) {
          phx::cuda::set_cleanup_error("cuSPARSE precond set device",
                                       cudaGetErrorString(set_status));
        } else {
          device_ready = true;
        }
      }
    }

    // Drain queued work on the owning device before destroying any cuSPARSE or
    // device buffer, including on LRU eviction.
    bool drained = device_ready;
    if (device_ready && done != nullptr) {
      const cudaError_t sync_status = cudaEventSynchronize(done);
      if (sync_status != cudaSuccess) {
        phx::cuda::set_cleanup_error("cuSPARSE precond event synchronize",
                                     cudaGetErrorString(sync_status));
        drained = false;
      }
      const cudaError_t destroy_status = cudaEventDestroy(done);
      if (destroy_status != cudaSuccess) {
        phx::cuda::set_cleanup_error("cuSPARSE precond event destroy",
                                     cudaGetErrorString(destroy_status));
      }
      done = nullptr;
    }

    if (drained) {
      for (auto& sweep : spsv_plans) {
        for (auto& plan : sweep) {
          if (plan.descr != nullptr) {
            const cusparseStatus_t status = cusparseSpSV_destroyDescr(plan.descr);
            if (status != CUSPARSE_STATUS_SUCCESS) {
              phx::cuda::set_cleanup_error("cuSPARSE precond destroy SpSV descr",
                                           cusparseGetErrorString(status));
            }
            plan.descr = nullptr;
          }
          if (plan.mat != nullptr) {
            const cusparseStatus_t status = cusparseDestroySpMat(plan.mat);
            if (status != CUSPARSE_STATUS_SUCCESS) {
              phx::cuda::set_cleanup_error("cuSPARSE precond destroy SpMat",
                                           cusparseGetErrorString(status));
            }
            plan.mat = nullptr;
          }
          if (plan.buffer != nullptr) {
            const cudaError_t status = cudaFree(plan.buffer);
            if (status != cudaSuccess) {
              phx::cuda::set_cleanup_error("cuSPARSE precond free SpSV buffer",
                                           cudaGetErrorString(status));
            }
            plan.buffer = nullptr;
          }
        }
      }
      if (vec_x != nullptr) {
        const cusparseStatus_t status = cusparseDestroyDnVec(vec_x);
        if (status != CUSPARSE_STATUS_SUCCESS) {
          phx::cuda::set_cleanup_error("cuSPARSE precond destroy vec_x",
                                       cusparseGetErrorString(status));
        }
        vec_x = nullptr;
      }
      if (vec_y != nullptr) {
        const cusparseStatus_t status = cusparseDestroyDnVec(vec_y);
        if (status != CUSPARSE_STATUS_SUCCESS) {
          phx::cuda::set_cleanup_error("cuSPARSE precond destroy vec_y",
                                       cusparseGetErrorString(status));
        }
        vec_y = nullptr;
      }
      if (ilu_info != nullptr) {
        const cusparseStatus_t status = cusparseDestroyCsrilu02Info(ilu_info);
        if (status != CUSPARSE_STATUS_SUCCESS) {
          phx::cuda::set_cleanup_error("cuSPARSE precond destroy csrilu02 info",
                                       cusparseGetErrorString(status));
        }
        ilu_info = nullptr;
      }
      if (ic_info != nullptr) {
        const cusparseStatus_t status = cusparseDestroyCsric02Info(ic_info);
        if (status != CUSPARSE_STATUS_SUCCESS) {
          phx::cuda::set_cleanup_error("cuSPARSE precond destroy csric02 info",
                                       cusparseGetErrorString(status));
        }
        ic_info = nullptr;
      }
      if (legacy_descr != nullptr) {
        const cusparseStatus_t status = cusparseDestroyMatDescr(legacy_descr);
        if (status != CUSPARSE_STATUS_SUCCESS) {
          phx::cuda::set_cleanup_error("cuSPARSE precond destroy mat descr",
                                       cusparseGetErrorString(status));
        }
        legacy_descr = nullptr;
      }
      auto free_device_buffer = [](void*& pointer, const char* label) noexcept {
        if (pointer == nullptr) return;
        const cudaError_t status = cudaFree(pointer);
        if (status != cudaSuccess) {
          phx::cuda::set_cleanup_error(label, cudaGetErrorString(status));
        }
        pointer = nullptr;
      };
      free_device_buffer(factor_buffer, "cuSPARSE precond free factor buffer");
      free_device_buffer(d_vec_buf, "cuSPARSE precond free vector workspace");
      free_device_buffer(d_factor_values, "cuSPARSE precond free factor values");
      if (d_columns != nullptr) {
        const cudaError_t status = cudaFree(d_columns);
        if (status != cudaSuccess) {
          phx::cuda::set_cleanup_error("cuSPARSE precond free CSR columns",
                                       cudaGetErrorString(status));
        }
        d_columns = nullptr;
      }
      if (d_offsets != nullptr) {
        const cudaError_t status = cudaFree(d_offsets);
        if (status != cudaSuccess) {
          phx::cuda::set_cleanup_error("cuSPARSE precond free CSR offsets",
                                       cudaGetErrorString(status));
        }
        d_offsets = nullptr;
      }
      if (handle != nullptr) {
        const cusparseStatus_t status = cusparseDestroy(handle);
        if (status != CUSPARSE_STATUS_SUCCESS) {
          phx::cuda::set_cleanup_error("cuSPARSE precond destroy handle",
                                       cusparseGetErrorString(status));
        }
        handle = nullptr;
      }
    }

    if (restore && previous >= 0) {
      const cudaError_t restore_status = cudaSetDevice(previous);
      if (restore_status != cudaSuccess) {
        phx::cuda::set_cleanup_error("cuSPARSE precond device restore",
                                     cudaGetErrorString(restore_status));
      }
    }
  }
};

phx::cuda::Registry<PrecondEntry>& registry() {
  static auto* instance = new phx::cuda::Registry<PrecondEntry>();
  return *instance;
}

struct PhaseLease {
  std::shared_ptr<PrecondEntry> entry;
  std::unique_lock<std::mutex> lock;
  int32_t id = 0;
  int device = -1;
};

ffi::Error write_scalar(cudaStream_t stream, ffi::ResultBuffer<ffi::S32>& output, int32_t value) {
  if (output->element_count() != 1) {
    return ffi::Error::InvalidArgument("cuSPARSE precond scalar result must have one element");
  }
  PHX_CUDA_CHECK(
      cudaMemcpyAsync(output->typed_data(), &value, sizeof(value), cudaMemcpyHostToDevice, stream));
  PHX_CUDA_CHECK(cudaStreamSynchronize(stream));
  return ffi::Error::Success();
}

void drain_on_failure(PrecondEntry* e, cudaStream_t stream) noexcept {
  if (e != nullptr && e->done != nullptr) {
    (void)cudaEventRecord(e->done, stream);
  }
  (void)cudaStreamSynchronize(stream);
}

struct StreamFailureGuard {
  PrecondEntry* entry = nullptr;
  cudaStream_t stream = nullptr;
  bool armed = true;

  ~StreamFailureGuard() noexcept {
    if (armed) drain_on_failure(entry, stream);
  }
};

template <ffi::DataType T>
cusparseOperation_t resolve_cusparse_op(int64_t op_code) noexcept {
  if (op_code == kOpTranspose) return CUSPARSE_OPERATION_TRANSPOSE;
  if (op_code == kOpConjTranspose) {
    return Traits<T>::kIsComplex ? CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE
                                 : CUSPARSE_OPERATION_TRANSPOSE;
  }
  return CUSPARSE_OPERATION_NON_TRANSPOSE;
}

template <ffi::DataType T>
int resolve_op_slot(int64_t op_code) noexcept {
  if (op_code == kOpTranspose) return 1;
  if (op_code == kOpConjTranspose) return Traits<T>::kIsComplex ? 2 : 1;
  return 0;
}

template <ffi::DataType T>
ffi::Error ensure_spsv_plan(PrecondEntry* e, cudaStream_t stream, int sweep_idx, int op_slot,
                            cusparseFillMode_t fill, cusparseDiagType_t diag,
                            cusparseOperation_t op) {
  auto& plan = e->spsv_plans[static_cast<size_t>(sweep_idx)][static_cast<size_t>(op_slot)];
  if (!plan.analyzed) {
    PHX_CUSPARSE_CHECK(cusparseCreateCsr(&plan.mat, e->n, e->n, e->nnz, e->d_offsets, e->d_columns,
                                         e->d_factor_values, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                         CUSPARSE_INDEX_BASE_ZERO, Traits<T>::kCudaType));
    PHX_CUSPARSE_CHECK(
        cusparseSpMatSetAttribute(plan.mat, CUSPARSE_SPMAT_FILL_MODE, &fill, sizeof(fill)));
    PHX_CUSPARSE_CHECK(
        cusparseSpMatSetAttribute(plan.mat, CUSPARSE_SPMAT_DIAG_TYPE, &diag, sizeof(diag)));
    PHX_CUSPARSE_CHECK(cusparseSpSV_createDescr(&plan.descr));

    size_t vec_bytes = 0;
    if (!checked_mul_bytes(e->n, e->scalar_bytes, &vec_bytes)) {
      return ffi::Error::InvalidArgument("cuSPARSE precond vector byte size overflow");
    }
    void* dummy_x = e->d_vec_buf;
    void* dummy_y = static_cast<char*>(e->d_vec_buf) + vec_bytes;
    PHX_CUSPARSE_CHECK(cusparseDnVecSetValues(e->vec_x, dummy_x));
    PHX_CUSPARSE_CHECK(cusparseDnVecSetValues(e->vec_y, dummy_y));

    const auto alpha = Traits<T>::one();
    size_t buffer_bytes = 0;
    PHX_CUSPARSE_CHECK(cusparseSpSV_bufferSize(e->handle, op, &alpha, plan.mat, e->vec_x, e->vec_y,
                                               Traits<T>::kCudaType, CUSPARSE_SPSV_ALG_DEFAULT,
                                               plan.descr, &buffer_bytes));
    const size_t alloc_bytes = std::max<size_t>(buffer_bytes, 16);
    PHX_CUDA_CHECK(cudaMalloc(&plan.buffer, alloc_bytes));
    plan.buffer_bytes = alloc_bytes;
    const cusparseStatus_t analysis_status = cusparseSpSV_analysis(
        e->handle, op, &alpha, plan.mat, e->vec_x, e->vec_y, Traits<T>::kCudaType,
        CUSPARSE_SPSV_ALG_DEFAULT, plan.descr, plan.buffer);
    if (analysis_status != CUSPARSE_STATUS_SUCCESS) {
      drain_on_failure(e, stream);
      return phx::cuda::ffi_error(std::string("cuSPARSE precond SpSV analysis failed: ") +
                                  cusparseGetErrorString(analysis_status));
    }
    plan.analyzed = true;
    plan.synced_generation = e->values_generation;
    return ffi::Error::Success();
  }
  if (plan.synced_generation != e->values_generation) {
    const cusparseStatus_t update_status = cusparseSpSV_updateMatrix(
        e->handle, plan.descr, e->d_factor_values, CUSPARSE_SPSV_UPDATE_GENERAL);
    if (update_status != CUSPARSE_STATUS_SUCCESS) {
      drain_on_failure(e, stream);
      return phx::cuda::ffi_error(std::string("cuSPARSE precond SpSV updateMatrix failed: ") +
                                  cusparseGetErrorString(update_status));
    }
    plan.synced_generation = e->values_generation;
  }
  return ffi::Error::Success();
}

template <ffi::DataType T>
ffi::Error begin_phase(cudaStream_t stream, ffi::Buffer<ffi::S32>& token, const Options& options,
                       PhaseLease* lease) {
  if (auto err = options.validate(); err.failure()) return err;
  PHX_CUDA_CHECK(cudaGetDevice(&lease->device));
  const int64_t count = static_cast<int64_t>(token.element_count());
  if (count < 1) {
    return ffi::Error::InvalidArgument("cuSPARSE precond token must not be empty");
  }
  size_t token_bytes = 0;
  if (!checked_mul_bytes(count, sizeof(int32_t), &token_bytes)) {
    return ffi::Error::InvalidArgument("cuSPARSE precond token size overflow");
  }
  int32_t single_id = 0;
  std::vector<int32_t> batch_ids(count > 1 ? static_cast<size_t>(count) : 0);
  int32_t* ids = count == 1 ? &single_id : batch_ids.data();
  PHX_CUDA_CHECK(
      cudaMemcpyAsync(ids, token.typed_data(), token_bytes, cudaMemcpyDeviceToHost, stream));
  PHX_CUDA_CHECK(cudaStreamSynchronize(stream));
  for (int64_t i = 1; i < count; ++i) {
    if (ids[i] != ids[0]) {
      return ffi::Error::InvalidArgument(
          "cuSPARSE precond batched token ids differ; analyze one block-diagonal batch instead");
    }
  }
  lease->id = ids[0];
  auto& r = registry();
  const int owner_device = r.find_device(options.partition, lease->id);
  if (owner_device >= 0 && owner_device != lease->device) {
    return ffi::Error::InvalidArgument(
        "cuSPARSE precond token device differs from the FFI stream device");
  }
  while (true) {
    auto e = r.find(lease->device, options.partition, lease->id);
    if (!e) return ffi::Error::Success();
    std::unique_lock<std::mutex> lock(e->operation_mu);
    // A waiting operation may have retired or rekeyed this immutable state.
    if (r.find(lease->device, options.partition, lease->id) != e) continue;
    if (e->device != lease->device) {
      return ffi::Error::InvalidArgument(
          "cuSPARSE precond token device differs from the FFI stream device");
    }
    if (e->dtype != Traits<T>::kCudaType) {
      return ffi::Error::InvalidArgument("cuSPARSE precond token dtype mismatch");
    }
    if (count != 1 && e->batch != 1 && count != e->batch) {
      return ffi::Error::InvalidArgument("cuSPARSE precond token batch size mismatch");
    }
    const auto& o = e->options;
    if (o.mode != options.mode || o.triangle != options.triangle ||
        o.unit_diagonal != options.unit_diagonal) {
      return ffi::Error::InvalidArgument("cuSPARSE precond token configuration mismatch");
    }
    PHX_CUDA_CHECK(cudaStreamWaitEvent(stream, e->done, 0));
    PHX_CUSPARSE_CHECK(cusparseSetStream(e->handle, stream));
    lease->entry = std::move(e);
    lease->lock = std::move(lock);
    return ffi::Error::Success();
  }
}

template <ffi::DataType T>
ffi::Error validate_structure(const PrecondEntry* e, cudaStream_t stream,
                              ffi::Buffer<ffi::S32>& offsets, ffi::Buffer<ffi::S32>& columns,
                              ffi::Buffer<ffi::U32>& fingerprint, ffi::Buffer<T>& values) {
  if (static_cast<int64_t>(offsets.element_count()) != e->n + 1 ||
      static_cast<int64_t>(columns.element_count()) != e->nnz ||
      static_cast<int64_t>(values.element_count()) != e->nnz || fingerprint.element_count() != 2) {
    return ffi::Error::InvalidArgument("cuSPARSE precond CSR structure size mismatch");
  }
  uint32_t fp[2] = {0, 0};
  PHX_CUDA_CHECK(
      cudaMemcpyAsync(fp, fingerprint.typed_data(), sizeof(fp), cudaMemcpyDeviceToHost, stream));
  PHX_CUDA_CHECK(cudaStreamSynchronize(stream));
  if (fp[0] != e->fp[0] || fp[1] != e->fp[1]) {
    return ffi::Error::InvalidArgument(
        "cuSPARSE precond CSR structure fingerprint mismatch; analyze the new pattern");
  }
  return ffi::Error::Success();
}

template <ffi::DataType T>
ffi::Error create_entry(cudaStream_t stream, ffi::Buffer<T>& values, ffi::Buffer<ffi::S32>& offsets,
                        ffi::Buffer<ffi::S32>& columns, ffi::Buffer<ffi::U32>& fingerprint,
                        int64_t batch, int device, const Options& options,
                        std::shared_ptr<PrecondEntry>* output) {
  if (auto err = options.validate(); err.failure()) return err;
  const int64_t offset_count = static_cast<int64_t>(offsets.element_count());
  const int64_t nnz = static_cast<int64_t>(columns.element_count());
  const int64_t n = offset_count - 1;
  if (n < 1 || nnz < 0 || batch < 1 || n % batch != 0 || nnz % batch != 0 ||
      static_cast<int64_t>(values.element_count()) != nnz || fingerprint.element_count() != 2 ||
      n > std::numeric_limits<int32_t>::max() || nnz > std::numeric_limits<int32_t>::max()) {
    return ffi::Error::InvalidArgument(
        "cuSPARSE precond invalid 32-bit CSR dimensions or fingerprint");
  }

  size_t offset_bytes = 0;
  size_t col_alloc_bytes = 0;
  size_t val_alloc_bytes = 0;
  size_t vec_buf_bytes = 0;
  size_t vec_bytes = 0;
  const size_t scalar_bytes = sizeof(typename Traits<T>::Scalar);
  if (!checked_mul_bytes(offset_count, sizeof(int32_t), &offset_bytes) ||
      !checked_mul_bytes(std::max<int64_t>(nnz, 1), sizeof(int32_t), &col_alloc_bytes) ||
      !checked_mul_bytes(std::max<int64_t>(nnz, 1), scalar_bytes, &val_alloc_bytes) ||
      !checked_mul_bytes(n, scalar_bytes, &vec_bytes) ||
      !checked_mul_bytes(2 * n, scalar_bytes, &vec_buf_bytes)) {
    return ffi::Error::InvalidArgument("cuSPARSE precond allocation size overflow");
  }

  auto e = std::make_shared<PrecondEntry>();
  e->device = device;
  e->n = n;
  e->nnz = nnz;
  e->batch = batch;
  e->scalar_bytes = scalar_bytes;
  e->dtype = Traits<T>::kCudaType;
  e->options = options;

  PHX_CUDA_CHECK(cudaEventCreateWithFlags(&e->done, cudaEventDisableTiming));
  PHX_CUDA_CHECK(cudaEventRecord(e->done, stream));
  StreamFailureGuard failure_guard{e.get(), stream, true};
  PHX_CUDA_CHECK(cudaMemcpyAsync(e->fp, fingerprint.typed_data(), sizeof(e->fp),
                                 cudaMemcpyDeviceToHost, stream));
  PHX_CUDA_CHECK(cudaStreamSynchronize(stream));

  PHX_CUSPARSE_CHECK(cusparseCreate(&e->handle));
  PHX_CUSPARSE_CHECK(cusparseSetPointerMode(e->handle, CUSPARSE_POINTER_MODE_HOST));
  PHX_CUSPARSE_CHECK(cusparseSetStream(e->handle, stream));

  PHX_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&e->d_offsets), offset_bytes));
  PHX_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&e->d_columns), col_alloc_bytes));
  PHX_CUDA_CHECK(cudaMalloc(&e->d_factor_values, val_alloc_bytes));
  PHX_CUDA_CHECK(cudaMalloc(&e->d_vec_buf, vec_buf_bytes));

  PHX_CUDA_CHECK(cudaMemcpyAsync(e->d_offsets, offsets.typed_data(), offset_bytes,
                                 cudaMemcpyDeviceToDevice, stream));
  if (nnz > 0) {
    size_t col_copy_bytes = 0;
    size_t val_copy_bytes = 0;
    if (!checked_mul_bytes(nnz, sizeof(int32_t), &col_copy_bytes) ||
        !checked_mul_bytes(nnz, scalar_bytes, &val_copy_bytes)) {
      return ffi::Error::InvalidArgument("cuSPARSE precond copy size overflow");
    }
    PHX_CUDA_CHECK(cudaMemcpyAsync(e->d_columns, columns.typed_data(), col_copy_bytes,
                                   cudaMemcpyDeviceToDevice, stream));
    PHX_CUDA_CHECK(cudaMemcpyAsync(e->d_factor_values, values.untyped_data(), val_copy_bytes,
                                   cudaMemcpyDeviceToDevice, stream));
  } else {
    PHX_CUDA_CHECK(cudaMemsetAsync(e->d_columns, 0, col_alloc_bytes, stream));
    PHX_CUDA_CHECK(cudaMemsetAsync(e->d_factor_values, 0, val_alloc_bytes, stream));
  }
  PHX_CUDA_CHECK(cudaMemsetAsync(e->d_vec_buf, 0, vec_buf_bytes, stream));

  void* dummy_x = e->d_vec_buf;
  void* dummy_y = static_cast<char*>(e->d_vec_buf) + vec_bytes;
  PHX_CUSPARSE_CHECK(cusparseCreateDnVec(&e->vec_x, e->n, dummy_x, Traits<T>::kCudaType));
  PHX_CUSPARSE_CHECK(cusparseCreateDnVec(&e->vec_y, e->n, dummy_y, Traits<T>::kCudaType));

  if (nnz == 0) {
    if (options.mode == kModeTriangular && options.unit_diagonal == 1) {
      e->structural_zero_pivot = false;
      e->factor_status = kTriStatusSuccess;
    } else {
      e->structural_zero_pivot = true;
      e->factor_status = structural_zero_status(options.mode);
    }
    PHX_CUDA_CHECK(cudaEventRecord(e->done, stream));
    failure_guard.armed = false;
    *output = std::move(e);
    return ffi::Error::Success();
  }

  const int m = static_cast<int>(e->n);
  const int nnz_i32 = static_cast<int>(e->nnz);

  if (options.mode == kModeIlu0 || options.mode == kModeIc0) {
    PHX_CUSPARSE_CHECK(cusparseCreateMatDescr(&e->legacy_descr));
    PHX_CUSPARSE_CHECK(cusparseSetMatType(e->legacy_descr, CUSPARSE_MATRIX_TYPE_GENERAL));
    PHX_CUSPARSE_CHECK(cusparseSetMatIndexBase(e->legacy_descr, CUSPARSE_INDEX_BASE_ZERO));

    int buffer_bytes = 0;
    if (options.mode == kModeIlu0) {
      PHX_CUSPARSE_CHECK(cusparseCreateCsrilu02Info(&e->ilu_info));
      PHX_CUSPARSE_CHECK(Traits<T>::csrilu02_buffer_size(e->handle, m, nnz_i32, e->legacy_descr,
                                                         e->d_factor_values, e->d_offsets,
                                                         e->d_columns, e->ilu_info, &buffer_bytes));
      if (buffer_bytes < 0) {
        return phx::cuda::ffi_error("cuSPARSE csrilu02 returned negative buffer size");
      }
      const size_t alloc_bytes = std::max<size_t>(static_cast<size_t>(buffer_bytes), 16);
      PHX_CUDA_CHECK(cudaMalloc(&e->factor_buffer, alloc_bytes));
      const cusparseStatus_t analysis_status = Traits<T>::csrilu02_analysis(
          e->handle, m, nnz_i32, e->legacy_descr, e->d_factor_values, e->d_offsets, e->d_columns,
          e->ilu_info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, e->factor_buffer);
      if (analysis_status != CUSPARSE_STATUS_SUCCESS) {
        drain_on_failure(e.get(), stream);
        return phx::cuda::ffi_error(std::string("cuSPARSE csrilu02 analysis failed: ") +
                                    cusparseGetErrorString(analysis_status));
      }
      int structural_zero = -1;
      const cusparseStatus_t zp_status =
          cusparseXcsrilu02_zeroPivot(e->handle, e->ilu_info, &structural_zero);
      if (zp_status == CUSPARSE_STATUS_ZERO_PIVOT || structural_zero >= 0) {
        e->structural_zero_pivot = true;
        e->factor_status = kFactorStatusZeroPivot;
      } else if (zp_status != CUSPARSE_STATUS_SUCCESS) {
        drain_on_failure(e.get(), stream);
        return phx::cuda::ffi_error(std::string("cuSPARSE csrilu02 zeroPivot failed: ") +
                                    cusparseGetErrorString(zp_status));
      }
    } else {
      PHX_CUSPARSE_CHECK(cusparseCreateCsric02Info(&e->ic_info));
      PHX_CUSPARSE_CHECK(Traits<T>::csric02_buffer_size(e->handle, m, nnz_i32, e->legacy_descr,
                                                        e->d_factor_values, e->d_offsets,
                                                        e->d_columns, e->ic_info, &buffer_bytes));
      if (buffer_bytes < 0) {
        return phx::cuda::ffi_error("cuSPARSE csric02 returned negative buffer size");
      }
      const size_t alloc_bytes = std::max<size_t>(static_cast<size_t>(buffer_bytes), 16);
      PHX_CUDA_CHECK(cudaMalloc(&e->factor_buffer, alloc_bytes));
      const cusparseStatus_t analysis_status = Traits<T>::csric02_analysis(
          e->handle, m, nnz_i32, e->legacy_descr, e->d_factor_values, e->d_offsets, e->d_columns,
          e->ic_info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, e->factor_buffer);
      if (analysis_status != CUSPARSE_STATUS_SUCCESS) {
        drain_on_failure(e.get(), stream);
        return phx::cuda::ffi_error(std::string("cuSPARSE csric02 analysis failed: ") +
                                    cusparseGetErrorString(analysis_status));
      }
      int structural_zero = -1;
      const cusparseStatus_t zp_status =
          cusparseXcsric02_zeroPivot(e->handle, e->ic_info, &structural_zero);
      if (zp_status == CUSPARSE_STATUS_ZERO_PIVOT || structural_zero >= 0) {
        e->structural_zero_pivot = true;
        e->factor_status = kFactorStatusNonpositivePivot;
      } else if (zp_status != CUSPARSE_STATUS_SUCCESS) {
        drain_on_failure(e.get(), stream);
        return phx::cuda::ffi_error(std::string("cuSPARSE csric02 zeroPivot failed: ") +
                                    cusparseGetErrorString(zp_status));
      }
    }
  }

  // Eagerly analyze the forward SpSV plan(s) when structurally nonsingular.
  if (!e->structural_zero_pivot) {
    if (options.mode == kModeIlu0) {
      if (auto err = ensure_spsv_plan<T>(e.get(), stream, 0, 0, CUSPARSE_FILL_MODE_LOWER,
                                         CUSPARSE_DIAG_TYPE_UNIT, CUSPARSE_OPERATION_NON_TRANSPOSE);
          err.failure()) {
        return err;
      }
      if (auto err =
              ensure_spsv_plan<T>(e.get(), stream, 1, 0, CUSPARSE_FILL_MODE_UPPER,
                                  CUSPARSE_DIAG_TYPE_NON_UNIT, CUSPARSE_OPERATION_NON_TRANSPOSE);
          err.failure()) {
        return err;
      }
    } else if (options.mode == kModeIc0) {
      if (auto err =
              ensure_spsv_plan<T>(e.get(), stream, 0, 0, CUSPARSE_FILL_MODE_LOWER,
                                  CUSPARSE_DIAG_TYPE_NON_UNIT, CUSPARSE_OPERATION_NON_TRANSPOSE);
          err.failure()) {
        return err;
      }
      const int adj_slot = resolve_op_slot<T>(kOpConjTranspose);
      const cusparseOperation_t adj_op = resolve_cusparse_op<T>(kOpConjTranspose);
      if (auto err = ensure_spsv_plan<T>(e.get(), stream, 0, adj_slot, CUSPARSE_FILL_MODE_LOWER,
                                         CUSPARSE_DIAG_TYPE_NON_UNIT, adj_op);
          err.failure()) {
        return err;
      }
    } else {
      const cusparseFillMode_t fill =
          options.triangle == kTriangleLower ? CUSPARSE_FILL_MODE_LOWER : CUSPARSE_FILL_MODE_UPPER;
      const cusparseDiagType_t diag =
          options.unit_diagonal == 1 ? CUSPARSE_DIAG_TYPE_UNIT : CUSPARSE_DIAG_TYPE_NON_UNIT;
      if (auto err = ensure_spsv_plan<T>(e.get(), stream, 0, 0, fill, diag,
                                         CUSPARSE_OPERATION_NON_TRANSPOSE);
          err.failure()) {
        return err;
      }
    }
  }

  PHX_CUDA_CHECK(cudaEventRecord(e->done, stream));
  failure_guard.armed = false;
  *output = std::move(e);
  return ffi::Error::Success();
}

template <ffi::DataType T>
ffi::Error factor_entry(PrecondEntry* e, cudaStream_t stream, ffi::Buffer<T>& values) {
  if (e->nnz > 0) {
    size_t val_copy_bytes = 0;
    if (!checked_mul_bytes(e->nnz, e->scalar_bytes, &val_copy_bytes)) {
      return ffi::Error::InvalidArgument("cuSPARSE precond value copy size overflow");
    }
    PHX_CUDA_CHECK(cudaMemcpyAsync(e->d_factor_values, values.untyped_data(), val_copy_bytes,
                                   cudaMemcpyDeviceToDevice, stream));
  }

  if (e->structural_zero_pivot) {
    e->factor_status = structural_zero_status(e->options.mode);
    ++e->values_generation;
    e->factorized = true;
    PHX_CUDA_CHECK(cudaEventRecord(e->done, stream));
    return ffi::Error::Success();
  }

  const int m = static_cast<int>(e->n);
  const int nnz_i32 = static_cast<int>(e->nnz);

  if (e->options.mode == kModeIlu0) {
    const cusparseStatus_t factor_status = Traits<T>::csrilu02(
        e->handle, m, nnz_i32, e->legacy_descr, e->d_factor_values, e->d_offsets, e->d_columns,
        e->ilu_info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, e->factor_buffer);
    if (factor_status != CUSPARSE_STATUS_SUCCESS) {
      drain_on_failure(e, stream);
      return phx::cuda::ffi_error(std::string("cuSPARSE csrilu02 failed: ") +
                                  cusparseGetErrorString(factor_status));
    }
    int numerical_zero = -1;
    const cusparseStatus_t zp_status =
        cusparseXcsrilu02_zeroPivot(e->handle, e->ilu_info, &numerical_zero);
    if (zp_status == CUSPARSE_STATUS_ZERO_PIVOT || numerical_zero >= 0) {
      e->factor_status = kFactorStatusZeroPivot;
    } else if (zp_status != CUSPARSE_STATUS_SUCCESS) {
      drain_on_failure(e, stream);
      return phx::cuda::ffi_error(std::string("cuSPARSE csrilu02 zeroPivot failed: ") +
                                  cusparseGetErrorString(zp_status));
    } else {
      e->factor_status = kFactorStatusSuccess;
    }
  } else if (e->options.mode == kModeIc0) {
    const cusparseStatus_t factor_status = Traits<T>::csric02(
        e->handle, m, nnz_i32, e->legacy_descr, e->d_factor_values, e->d_offsets, e->d_columns,
        e->ic_info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, e->factor_buffer);
    if (factor_status != CUSPARSE_STATUS_SUCCESS) {
      drain_on_failure(e, stream);
      return phx::cuda::ffi_error(std::string("cuSPARSE csric02 failed: ") +
                                  cusparseGetErrorString(factor_status));
    }
    int numerical_zero = -1;
    const cusparseStatus_t zp_status =
        cusparseXcsric02_zeroPivot(e->handle, e->ic_info, &numerical_zero);
    if (zp_status == CUSPARSE_STATUS_ZERO_PIVOT || numerical_zero >= 0) {
      e->factor_status = kFactorStatusNonpositivePivot;
    } else if (zp_status != CUSPARSE_STATUS_SUCCESS) {
      drain_on_failure(e, stream);
      return phx::cuda::ffi_error(std::string("cuSPARSE csric02 zeroPivot failed: ") +
                                  cusparseGetErrorString(zp_status));
    } else {
      e->factor_status = kFactorStatusSuccess;
    }
  } else {
    e->factor_status = kTriStatusSuccess;
  }

  ++e->values_generation;
  e->factorized = true;
  PHX_CUDA_CHECK(cudaEventRecord(e->done, stream));
  return ffi::Error::Success();
}

template <ffi::DataType T>
ffi::Error run_spsv_sweep(PrecondEntry* e, cudaStream_t stream, int sweep_idx, int op_slot,
                          cusparseOperation_t op, void* rhs_ptr, void* out_ptr,
                          bool* zero_pivot_out) {
  auto& plan = e->spsv_plans[static_cast<size_t>(sweep_idx)][static_cast<size_t>(op_slot)];
  PHX_CUSPARSE_CHECK(cusparseDnVecSetValues(e->vec_x, rhs_ptr));
  PHX_CUSPARSE_CHECK(cusparseDnVecSetValues(e->vec_y, out_ptr));
  const auto alpha = Traits<T>::one();
  const cusparseStatus_t status =
      cusparseSpSV_solve(e->handle, op, &alpha, plan.mat, e->vec_x, e->vec_y, Traits<T>::kCudaType,
                         CUSPARSE_SPSV_ALG_DEFAULT, plan.descr);
  if (status == CUSPARSE_STATUS_ZERO_PIVOT) {
    *zero_pivot_out = true;
    return ffi::Error::Success();
  }
  if (status != CUSPARSE_STATUS_SUCCESS) {
    drain_on_failure(e, stream);
    return phx::cuda::ffi_error(std::string("cuSPARSE precond SpSV solve failed: ") +
                                cusparseGetErrorString(status));
  }
  return ffi::Error::Success();
}

template <ffi::DataType T>
ffi::Error factor_for_read(cudaStream_t stream, ffi::Buffer<ffi::S32>& token,
                           ffi::Buffer<ffi::S32>& offsets, ffi::Buffer<ffi::S32>& columns,
                           ffi::Buffer<ffi::U32>& fingerprint, ffi::Buffer<T>& values,
                           const Options& options, PhaseLease* lease, bool* rebuilt) {
  if (auto err = begin_phase<T>(stream, token, options, lease); err.failure()) return err;
  auto& e = lease->entry;
  if (e) {
    if (auto err = validate_structure(e.get(), stream, offsets, columns, fingerprint, values);
        err.failure()) {
      registry().erase(lease->device, options.partition, lease->id);
      return err;
    }
  }
  *rebuilt = !e || !e->factorized;
  if (*rebuilt) {
    if (lease->lock.owns_lock()) lease->lock.unlock();
    if (auto err = create_entry<T>(stream, values, offsets, columns, fingerprint, 1, lease->device,
                                   options, &e);
        err.failure()) {
      return err;
    }
    if (auto err = factor_entry<T>(e.get(), stream, values); err.failure()) return err;
    lease->lock = std::unique_lock<std::mutex>(e->operation_mu);
    lease->id = registry().insert(lease->device, options.partition, options.capacity, e);
    registry().count_rebuild(lease->device, options.partition);
  }
  return ffi::Error::Success();
}

#define PHX_PRECOND_OPTIONS_ARGS                                                               \
  const int64_t partition, const int64_t capacity, const int64_t mode, const int64_t triangle, \
      const int64_t unit_diagonal
#define PHX_PRECOND_OPTIONS_VALUE \
  Options { partition, capacity, mode, triangle, unit_diagonal }

template <ffi::DataType T>
ffi::Error analyze(cudaStream_t stream, ffi::Buffer<T> values, ffi::Buffer<ffi::S32> offsets,
                   ffi::Buffer<ffi::S32> columns, ffi::Buffer<ffi::U32> fingerprint,
                   ffi::ResultBuffer<ffi::S32> token, ffi::ResultBuffer<ffi::S32> status_output,
                   PHX_PRECOND_OPTIONS_ARGS, const int64_t batch) {
  int device = -1;
  PHX_CUDA_CHECK(cudaGetDevice(&device));
  std::shared_ptr<PrecondEntry> e;
  if (auto err = create_entry<T>(stream, values, offsets, columns, fingerprint, batch, device,
                                 PHX_PRECOND_OPTIONS_VALUE, &e);
      err.failure()) {
    return err;
  }
  const int32_t status_code = e->factor_status;
  const int32_t id = registry().insert(device, partition, capacity, std::move(e));
  if (auto err = write_scalar(stream, token, id); err.failure()) return err;
  return write_scalar(stream, status_output, status_code);
}

template <ffi::DataType T>
ffi::Error factor(cudaStream_t stream, ffi::Buffer<ffi::S32> token, ffi::Buffer<ffi::S32> offsets,
                  ffi::Buffer<ffi::S32> columns, ffi::Buffer<ffi::U32> fingerprint,
                  ffi::Buffer<T> values, ffi::ResultBuffer<ffi::S32> out_token,
                  ffi::ResultBuffer<T> factor_values, ffi::ResultBuffer<ffi::S32> status_output,
                  ffi::ResultBuffer<ffi::S32> rebuilt_output, PHX_PRECOND_OPTIONS_ARGS) {
  const auto options = PHX_PRECOND_OPTIONS_VALUE;
  PhaseLease lease;
  if (auto err = begin_phase<T>(stream, token, options, &lease); err.failure()) return err;
  auto& e = lease.entry;
  const bool rebuilt = !e;
  auto& r = registry();
  if (rebuilt) {
    if (auto err = create_entry<T>(stream, values, offsets, columns, fingerprint, 1, lease.device,
                                   options, &e);
        err.failure()) {
      return err;
    }
  } else if (auto err = validate_structure(e.get(), stream, offsets, columns, fingerprint, values);
             err.failure()) {
    e->factorized = false;
    r.erase(lease.device, partition, lease.id);
    return err;
  }
  if (static_cast<int64_t>(factor_values->element_count()) != e->nnz) {
    if (!rebuilt) r.erase(lease.device, partition, lease.id);
    return ffi::Error::InvalidArgument("cuSPARSE precond factor_values output size mismatch");
  }
  e->factorized = false;
  if (auto err = factor_entry<T>(e.get(), stream, values); err.failure()) {
    if (!rebuilt) r.erase(lease.device, partition, lease.id);
    return err;
  }
  if (e->nnz > 0) {
    size_t val_copy_bytes = 0;
    if (!checked_mul_bytes(e->nnz, e->scalar_bytes, &val_copy_bytes)) {
      if (!rebuilt) r.erase(lease.device, partition, lease.id);
      return ffi::Error::InvalidArgument("cuSPARSE precond factor output size overflow");
    }
    const cudaError_t copy_status =
        cudaMemcpyAsync(factor_values->untyped_data(), e->d_factor_values, val_copy_bytes,
                        cudaMemcpyDeviceToDevice, stream);
    const cudaError_t event_status = cudaEventRecord(e->done, stream);
    if (copy_status != cudaSuccess || event_status != cudaSuccess) {
      drain_on_failure(e.get(), stream);
      if (!rebuilt) r.erase(lease.device, partition, lease.id);
      if (copy_status != cudaSuccess) {
        return phx::cuda::cuda_error(copy_status, "cuSPARSE precond copy factor values");
      }
      return phx::cuda::cuda_error(event_status, "cuSPARSE precond record factor event");
    }
  }
  const int32_t status_code = e->factor_status;
  const int32_t id = rebuilt ? r.insert(lease.device, partition, capacity, e)
                             : r.rekey(lease.device, partition, capacity, lease.id, e);
  if (rebuilt) r.count_rebuild(lease.device, partition);
  if (auto err = write_scalar(stream, out_token, id); err.failure()) return err;
  if (auto err = write_scalar(stream, status_output, status_code); err.failure()) return err;
  return write_scalar(stream, rebuilt_output, rebuilt ? 1 : 0);
}

template <ffi::DataType T>
ffi::Error solve(cudaStream_t stream, ffi::Buffer<ffi::S32> token, ffi::Buffer<ffi::S32> offsets,
                 ffi::Buffer<ffi::S32> columns, ffi::Buffer<ffi::U32> fingerprint,
                 ffi::Buffer<T> values, ffi::Buffer<T> rhs, ffi::ResultBuffer<T> output,
                 ffi::ResultBuffer<ffi::S32> status_output,
                 ffi::ResultBuffer<ffi::S32> rebuilt_output, PHX_PRECOND_OPTIONS_ARGS,
                 const int64_t op_code) {
  if (op_code != kOpNonTranspose && op_code != kOpTranspose && op_code != kOpConjTranspose) {
    return ffi::Error::InvalidArgument(
        "cuSPARSE precond op must be 0 (non_transpose), 1 (transpose), or 2 (conjugate_transpose)");
  }
  if (mode == kModeIc0 && Traits<T>::kIsComplex && op_code == kOpTranspose) {
    return ffi::Error::InvalidArgument(
        "cuSPARSE precond complex IC0 is Hermitian; use op=0/2 or conjugate externally for "
        "algebraic transpose");
  }
  PhaseLease lease;
  bool rebuilt = false;
  if (auto err = factor_for_read<T>(stream, token, offsets, columns, fingerprint, values,
                                    PHX_PRECOND_OPTIONS_VALUE, &lease, &rebuilt);
      err.failure()) {
    return err;
  }
  auto& e = lease.entry;
  const int64_t rhs_count = static_cast<int64_t>(rhs.element_count());
  if (rhs_count == 0 || rhs_count % e->n != 0 || rhs.dimensions().size() == 0 ||
      rhs.dimensions().back() != e->n ||
      static_cast<int64_t>(output->element_count()) != rhs_count) {
    return ffi::Error::InvalidArgument(
        "cuSPARSE precond rhs must have shape [..., N] and output must match");
  }
  size_t out_bytes = 0;
  size_t vec_bytes = 0;
  if (!checked_mul_bytes(rhs_count, e->scalar_bytes, &out_bytes) ||
      !checked_mul_bytes(e->n, e->scalar_bytes, &vec_bytes)) {
    return ffi::Error::InvalidArgument("cuSPARSE precond solve buffer size overflow");
  }

  if (e->factor_status != 0) {
    PHX_CUDA_CHECK(cudaMemsetAsync(output->untyped_data(), 0, out_bytes, stream));
    PHX_CUDA_CHECK(cudaEventRecord(e->done, stream));
    if (auto err = write_scalar(stream, status_output, e->factor_status); err.failure()) {
      return err;
    }
    return write_scalar(stream, rebuilt_output, rebuilt ? 1 : 0);
  }

  const int64_t nrhs = rhs_count / e->n;
  auto* rhs_base = static_cast<char*>(rhs.untyped_data());
  auto* out_base = static_cast<char*>(output->untyped_data());
  bool zero_pivot = false;

  if (e->options.mode == kModeTriangular) {
    if (e->nnz == 0 && e->options.unit_diagonal == 1) {
      PHX_CUDA_CHECK(cudaMemcpyAsync(output->untyped_data(), rhs.untyped_data(), out_bytes,
                                     cudaMemcpyDeviceToDevice, stream));
    } else {
      const cusparseFillMode_t fill = e->options.triangle == kTriangleLower
                                          ? CUSPARSE_FILL_MODE_LOWER
                                          : CUSPARSE_FILL_MODE_UPPER;
      const cusparseDiagType_t diag =
          e->options.unit_diagonal == 1 ? CUSPARSE_DIAG_TYPE_UNIT : CUSPARSE_DIAG_TYPE_NON_UNIT;
      const int op_slot = resolve_op_slot<T>(op_code);
      const cusparseOperation_t cu_op = resolve_cusparse_op<T>(op_code);
      if (auto err = ensure_spsv_plan<T>(e.get(), stream, 0, op_slot, fill, diag, cu_op);
          err.failure()) {
        e->factorized = false;
        registry().erase(lease.device, partition, lease.id);
        return err;
      }
      for (int64_t k = 0; k < nrhs && !zero_pivot; ++k) {
        const size_t offset = static_cast<size_t>(k) * vec_bytes;
        if (auto err = run_spsv_sweep<T>(e.get(), stream, 0, op_slot, cu_op, rhs_base + offset,
                                         out_base + offset, &zero_pivot);
            err.failure()) {
          e->factorized = false;
          registry().erase(lease.device, partition, lease.id);
          return err;
        }
      }
    }
  } else if (e->options.mode == kModeIlu0) {
    const int op_slot = resolve_op_slot<T>(op_code);
    const cusparseOperation_t cu_op = resolve_cusparse_op<T>(op_code);
    if (auto err = ensure_spsv_plan<T>(e.get(), stream, 0, op_slot, CUSPARSE_FILL_MODE_LOWER,
                                       CUSPARSE_DIAG_TYPE_UNIT, cu_op);
        err.failure()) {
      e->factorized = false;
      registry().erase(lease.device, partition, lease.id);
      return err;
    }
    if (auto err = ensure_spsv_plan<T>(e.get(), stream, 1, op_slot, CUSPARSE_FILL_MODE_UPPER,
                                       CUSPARSE_DIAG_TYPE_NON_UNIT, cu_op);
        err.failure()) {
      e->factorized = false;
      registry().erase(lease.device, partition, lease.id);
      return err;
    }
    const bool forward = op_code == kOpNonTranspose;
    const int first_sweep = forward ? 0 : 1;
    const int second_sweep = forward ? 1 : 0;
    for (int64_t k = 0; k < nrhs && !zero_pivot; ++k) {
      const size_t offset = static_cast<size_t>(k) * vec_bytes;
      if (auto err = run_spsv_sweep<T>(e.get(), stream, first_sweep, op_slot, cu_op,
                                       rhs_base + offset, e->d_vec_buf, &zero_pivot);
          err.failure()) {
        e->factorized = false;
        registry().erase(lease.device, partition, lease.id);
        return err;
      }
      if (!zero_pivot) {
        if (auto err = run_spsv_sweep<T>(e.get(), stream, second_sweep, op_slot, cu_op,
                                         e->d_vec_buf, out_base + offset, &zero_pivot);
            err.failure()) {
          e->factorized = false;
          registry().erase(lease.device, partition, lease.id);
          return err;
        }
      }
    }
  } else {
    // IC0: A ~= L L^H (L L^T for real). Forward and adjoint solves are identical.
    if (auto err =
            ensure_spsv_plan<T>(e.get(), stream, 0, 0, CUSPARSE_FILL_MODE_LOWER,
                                CUSPARSE_DIAG_TYPE_NON_UNIT, CUSPARSE_OPERATION_NON_TRANSPOSE);
        err.failure()) {
      e->factorized = false;
      registry().erase(lease.device, partition, lease.id);
      return err;
    }
    const int adj_slot = resolve_op_slot<T>(kOpConjTranspose);
    const cusparseOperation_t adj_op = resolve_cusparse_op<T>(kOpConjTranspose);
    if (auto err = ensure_spsv_plan<T>(e.get(), stream, 0, adj_slot, CUSPARSE_FILL_MODE_LOWER,
                                       CUSPARSE_DIAG_TYPE_NON_UNIT, adj_op);
        err.failure()) {
      e->factorized = false;
      registry().erase(lease.device, partition, lease.id);
      return err;
    }
    for (int64_t k = 0; k < nrhs && !zero_pivot; ++k) {
      const size_t offset = static_cast<size_t>(k) * vec_bytes;
      if (auto err = run_spsv_sweep<T>(e.get(), stream, 0, 0, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                       rhs_base + offset, e->d_vec_buf, &zero_pivot);
          err.failure()) {
        e->factorized = false;
        registry().erase(lease.device, partition, lease.id);
        return err;
      }
      if (!zero_pivot) {
        if (auto err = run_spsv_sweep<T>(e.get(), stream, 0, adj_slot, adj_op, e->d_vec_buf,
                                         out_base + offset, &zero_pivot);
            err.failure()) {
          e->factorized = false;
          registry().erase(lease.device, partition, lease.id);
          return err;
        }
      }
    }
  }

  int32_t status_code =
      e->options.mode == kModeTriangular ? kTriStatusSuccess : kFactorStatusSuccess;
  if (zero_pivot) {
    PHX_CUDA_CHECK(cudaMemsetAsync(output->untyped_data(), 0, out_bytes, stream));
    status_code = structural_zero_status(e->options.mode);
  }
  PHX_CUDA_CHECK(cudaEventRecord(e->done, stream));
  if (auto err = write_scalar(stream, status_output, status_code); err.failure()) return err;
  return write_scalar(stream, rebuilt_output, rebuilt ? 1 : 0);
}

ffi::Error release(cudaStream_t stream, ffi::Buffer<ffi::S32> tokens,
                   ffi::ResultBuffer<ffi::S32> output, const int64_t partition,
                   const int64_t release_partition) {
  int32_t released = 0;
  if (release_partition == 1) {
    const auto completion = cudaStreamSynchronize(stream);
    released = static_cast<int32_t>(registry().release_partition(partition));
    PHX_CUDA_CHECK(completion);
  } else {
    if (release_partition != 0) {
      return ffi::Error::InvalidArgument("cuSPARSE precond release mode must be zero or one");
    }
    const int64_t token_count = static_cast<int64_t>(tokens.element_count());
    size_t token_bytes = 0;
    if (!checked_mul_bytes(token_count, sizeof(int32_t), &token_bytes)) {
      return ffi::Error::InvalidArgument("cuSPARSE precond release token count overflow");
    }
    std::vector<int32_t> ids(static_cast<size_t>(token_count));
    if (!ids.empty()) {
      PHX_CUDA_CHECK(cudaMemcpyAsync(ids.data(), tokens.typed_data(), token_bytes,
                                     cudaMemcpyDeviceToHost, stream));
      PHX_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    released = static_cast<int32_t>(
        registry().release(partition, ids.data(), static_cast<int64_t>(ids.size())));
  }
  if (output->element_count() == 1) return write_scalar(stream, output, released);
  const int64_t out_count = static_cast<int64_t>(output->element_count());
  size_t out_bytes = 0;
  if (!checked_mul_bytes(out_count, sizeof(int32_t), &out_bytes)) {
    return ffi::Error::InvalidArgument("cuSPARSE precond release output size overflow");
  }
  std::vector<int32_t> counts(static_cast<size_t>(out_count), released);
  if (!counts.empty()) {
    PHX_CUDA_CHECK(cudaMemcpyAsync(output->typed_data(), counts.data(), out_bytes,
                                   cudaMemcpyHostToDevice, stream));
    PHX_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  return ffi::Error::Success();
}

}  // namespace

phx::cuda::RegistryBase* component_registry() { return &registry(); }

int32_t component_shutdown() {
  (void)registry().release_all();
  return PHX_CUDA_SUCCESS;
}

#define PHX_PRECOND_COMMON_ATTRIBUTES \
  .Attr<int64_t>("partition")         \
      .Attr<int64_t>("capacity")      \
      .Attr<int64_t>("mode")          \
      .Attr<int64_t>("triangle")      \
      .Attr<int64_t>("unit_diagonal")

#define PHX_PRECOND_STATE_ARGUMENTS(Type) \
  .Arg<ffi::Buffer<ffi::S32>>()           \
      .Arg<ffi::Buffer<ffi::S32>>()       \
      .Arg<ffi::Buffer<ffi::S32>>()       \
      .Arg<ffi::Buffer<ffi::U32>>()       \
      .Arg<ffi::Buffer<(Type)>>()

#define PHX_PRECOND_DEFINE_HANDLERS(Suffix, Type)                                                 \
  PHX_CUDA_EXPORT XLA_FFI_Error* phydrax_cusparse_precond_analyze_##Suffix(XLA_FFI_CallFrame*);   \
  PHX_CUDA_EXPORT XLA_FFI_Error* phydrax_cusparse_precond_factor_##Suffix(XLA_FFI_CallFrame*);    \
  PHX_CUDA_EXPORT XLA_FFI_Error* phydrax_cusparse_precond_solve_##Suffix(XLA_FFI_CallFrame*);     \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(phydrax_cusparse_precond_analyze_##Suffix, analyze<(Type)>,       \
                                ffi::Ffi::Bind()                                                  \
                                    .Ctx<ffi::PlatformStream<cudaStream_t>>()                     \
                                    .Arg<ffi::Buffer<(Type)>>()                                   \
                                    .Arg<ffi::Buffer<ffi::S32>>()                                 \
                                    .Arg<ffi::Buffer<ffi::S32>>()                                 \
                                    .Arg<ffi::Buffer<ffi::U32>>()                                 \
                                    .Ret<ffi::Buffer<ffi::S32>>()                                 \
                                    .Ret<ffi::Buffer<ffi::S32>>()                                 \
                                        PHX_PRECOND_COMMON_ATTRIBUTES.Attr<int64_t>("batch"));    \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(phydrax_cusparse_precond_factor_##Suffix, factor<(Type)>,         \
                                ffi::Ffi::Bind()                                                  \
                                    .Ctx<ffi::PlatformStream<cudaStream_t>>()                     \
                                        PHX_PRECOND_STATE_ARGUMENTS(Type)                         \
                                    .Ret<ffi::Buffer<ffi::S32>>()                                 \
                                    .Ret<ffi::Buffer<(Type)>>()                                   \
                                    .Ret<ffi::Buffer<ffi::S32>>()                                 \
                                    .Ret<ffi::Buffer<ffi::S32>>() PHX_PRECOND_COMMON_ATTRIBUTES); \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(                                                                  \
      phydrax_cusparse_precond_solve_##Suffix, solve<(Type)>,                                     \
      ffi::Ffi::Bind()                                                                            \
          .Ctx<ffi::PlatformStream<cudaStream_t>>() PHX_PRECOND_STATE_ARGUMENTS(Type)             \
          .Arg<ffi::Buffer<(Type)>>()                                                             \
          .Ret<ffi::Buffer<(Type)>>()                                                             \
          .Ret<ffi::Buffer<ffi::S32>>()                                                           \
          .Ret<ffi::Buffer<ffi::S32>>() PHX_PRECOND_COMMON_ATTRIBUTES.Attr<int64_t>("op"))

extern "C" {
PHX_PRECOND_DEFINE_HANDLERS(f32, ffi::F32);
PHX_PRECOND_DEFINE_HANDLERS(f64, ffi::F64);
PHX_PRECOND_DEFINE_HANDLERS(c64, ffi::C64);
PHX_PRECOND_DEFINE_HANDLERS(c128, ffi::C128);
PHX_CUDA_EXPORT XLA_FFI_Error* phydrax_cusparse_precond_release(XLA_FFI_CallFrame*);
XLA_FFI_DEFINE_HANDLER_SYMBOL(phydrax_cusparse_precond_release, release,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Ret<ffi::Buffer<ffi::S32>>()
                                  .Attr<int64_t>("partition")
                                  .Attr<int64_t>("release_partition"));
}

PHX_CUDA_HANDLER_TABLE(
    {"phydrax_cusparse_precond_analyze_f32", phydrax_cusparse_precond_analyze_f32},
    {"phydrax_cusparse_precond_analyze_f64", phydrax_cusparse_precond_analyze_f64},
    {"phydrax_cusparse_precond_analyze_c64", phydrax_cusparse_precond_analyze_c64},
    {"phydrax_cusparse_precond_analyze_c128", phydrax_cusparse_precond_analyze_c128},
    {"phydrax_cusparse_precond_factor_f32", phydrax_cusparse_precond_factor_f32},
    {"phydrax_cusparse_precond_factor_f64", phydrax_cusparse_precond_factor_f64},
    {"phydrax_cusparse_precond_factor_c64", phydrax_cusparse_precond_factor_c64},
    {"phydrax_cusparse_precond_factor_c128", phydrax_cusparse_precond_factor_c128},
    {"phydrax_cusparse_precond_solve_f32", phydrax_cusparse_precond_solve_f32},
    {"phydrax_cusparse_precond_solve_f64", phydrax_cusparse_precond_solve_f64},
    {"phydrax_cusparse_precond_solve_c64", phydrax_cusparse_precond_solve_c64},
    {"phydrax_cusparse_precond_solve_c128", phydrax_cusparse_precond_solve_c128},
    {"phydrax_cusparse_precond_release", phydrax_cusparse_precond_release})
