#include "phx_cuda_common.hpp"
#include <exception>
#include <cstdio>
#include <cstring>
#include <utility>
namespace {
thread_local std::string last_error;
thread_local char cleanup_error[1024]{};
template <class Function>
int32_t guard(Function&& function) noexcept {
  try {
    last_error.clear();
    cleanup_error[0] = '\0';
    function();
    // Destructors cannot throw; cleanup failures use this same error channel.
    return last_error.empty() && !cleanup_error[0] ? PHX_CUDA_SUCCESS : PHX_CUDA_PROVIDER_ERROR;
  } catch (const std::invalid_argument& error) {
    phx::cuda::set_last_error(error.what());
    return PHX_CUDA_INVALID_ARGUMENT;
  } catch (const std::exception& error) {
    phx::cuda::set_last_error(error.what());
    return PHX_CUDA_PROVIDER_ERROR;
  } catch (...) {
    phx::cuda::set_last_error("Unknown native CUDA failure");
    return PHX_CUDA_PROVIDER_ERROR;
  }
}
}  // namespace
namespace phx::cuda {
void set_last_error(const std::string& message) {
  last_error = message;
  cleanup_error[0] = '\0';
}
void set_cleanup_error(const char* operation, const char* detail) noexcept {
  // Restoration and partition summaries must not replace the first failure.
  if (cleanup_error[0]) return;
  last_error.clear();
  std::snprintf(cleanup_error, sizeof(cleanup_error), "%s%s%s", operation, detail ? ": " : "",
                detail ? detail : "");
}
xla::ffi::Error ffi_error(const std::string& message) {
  set_last_error(message);
  return xla::ffi::Error::Internal(message);
}
xla::ffi::Error cuda_error(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return xla::ffi::Error::Success();
  return ffi_error(std::string(operation) + ": " + cudaGetErrorString(status));
}
int32_t current_device() {
  int device = -1;
  const cudaError_t status = cudaGetDevice(&device);
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("cudaGetDevice: ") + cudaGetErrorString(status));
  return device;
}
}  // namespace phx::cuda
extern "C" {
const char* phx_cuda_last_error() { return cleanup_error[0] ? cleanup_error : last_error.c_str(); }
void* phx_cuda_runtime_function(const char* name) {
  void* result = nullptr;
  const auto status = guard([&] {
    if (!name) throw std::invalid_argument("CUDA runtime function name is null");
    struct RuntimeFunction {
      const char* name;
      void* address;
    };
    static const RuntimeFunction functions[] = {
        {"cudaGetDevice", reinterpret_cast<void*>(&cudaGetDevice)},
        {"cudaSetDevice", reinterpret_cast<void*>(&cudaSetDevice)},
        {"cudaDeviceSynchronize", reinterpret_cast<void*>(&cudaDeviceSynchronize)},
        {"cudaDriverGetVersion", reinterpret_cast<void*>(&cudaDriverGetVersion)},
        {"cudaRuntimeGetVersion", reinterpret_cast<void*>(&cudaRuntimeGetVersion)},
        {"cudaMemGetInfo", reinterpret_cast<void*>(&cudaMemGetInfo)},
        {"cudaDeviceGetAttribute", reinterpret_cast<void*>(&cudaDeviceGetAttribute)},
        {"cudaDeviceCanAccessPeer", reinterpret_cast<void*>(&cudaDeviceCanAccessPeer)},
        {"cudaMalloc", reinterpret_cast<void*>(&cudaMalloc)},
        {"cudaFree", reinterpret_cast<void*>(&cudaFree)},
        {"cudaMemcpy", reinterpret_cast<void*>(&cudaMemcpy)},
        {"cudaMemcpyPeer", reinterpret_cast<void*>(&cudaMemcpyPeer)},
        {"cudaGetDriverEntryPointByVersion",
         reinterpret_cast<void*>(&cudaGetDriverEntryPointByVersion)},
        {"cudaGetDeviceCount", reinterpret_cast<void*>(&cudaGetDeviceCount)},
    };
    for (const auto& function : functions) {
      if (std::strcmp(name, function.name) == 0) {
        result = function.address;
        return;
      }
    }
    throw std::invalid_argument("CUDA runtime function is not in the supported ABI");
  });
  return status == PHX_CUDA_SUCCESS ? result : nullptr;
}
int32_t phx_cuda_registry_partitions() {
  int32_t count = -1;
  const auto status = guard([&] {
    auto* registry = component_registry();
    count = registry ? static_cast<int32_t>(registry->stats().size()) : 0;
  });
  return status == PHX_CUDA_SUCCESS ? count : -1;
}
int32_t phx_cuda_registry_partition(int32_t index, int32_t* device, int64_t* partition,
                                    int64_t* live, int64_t* capacity, int64_t* rebuilds) {
  return guard([&] {
    if (!device || !partition || !live || !capacity || !rebuilds || index < 0)
      throw std::invalid_argument("Invalid CUDA registry stats output or index");
    auto* registry = component_registry();
    if (!registry) throw std::invalid_argument("Component has no registry");
    const auto stats = registry->stats();
    if (static_cast<size_t>(index) >= stats.size())
      throw std::invalid_argument("CUDA registry partition index out of range");
    const auto& item = stats[index];
    *device = item.device;
    *partition = item.partition;
    *live = item.live;
    *capacity = item.capacity;
    *rebuilds = item.rebuilds;
  });
}
int32_t phx_cuda_release(int64_t partition, const int32_t* ids, int64_t count, int64_t* released) {
  return guard([&] {
    if (!released || count < 0 || (count > 0 && !ids))
      throw std::invalid_argument("Invalid CUDA release arguments");
    auto* registry = component_registry();
    *released = registry ? registry->release(partition, ids, count) : 0;
  });
}
int32_t phx_cuda_release_partition(int64_t partition, int64_t* released) {
  return guard([&] {
    if (partition <= 0 || !released)
      throw std::invalid_argument("Invalid CUDA partition release arguments");
    auto* registry = component_registry();
    *released = registry ? registry->release_partition(partition) : 0;
  });
}
int32_t phx_cuda_release_all(int64_t* released) {
  return guard([&] {
    if (!released) throw std::invalid_argument("CUDA release_all requires an output pointer");
    auto* registry = component_registry();
    *released = registry ? registry->release_all() : 0;
  });
}
int32_t phx_cuda_shutdown() {
  try {
    return component_shutdown();
  } catch (const std::exception& error) {
    phx::cuda::set_last_error(error.what());
    return PHX_CUDA_PROVIDER_ERROR;
  } catch (...) {
    phx::cuda::set_last_error("Unknown CUDA shutdown failure");
    return PHX_CUDA_PROVIDER_ERROR;
  }
}
}
