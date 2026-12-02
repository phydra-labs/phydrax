// Copyright (c) 2026 PHYDRA, Inc. All rights reserved.
#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace phx::cuda::graph_pipeline {

enum class ArenaTier : size_t {
  kStaticDescHost,
  kStaticDescDevice,
  kDynamicDescHost,
  kDynamicDescDevice,
  kDeviceTensors,
  kCount,
};

struct ArenaSlice {
  ArenaTier tier;
  size_t offset_bytes;
};

inline bool is_power_of_two(size_t value) noexcept {
  return value != 0 && (value & (value - 1)) == 0;
}

inline size_t align_up(size_t offset, size_t alignment) {
  const size_t mask = alignment - 1;
  if (offset > std::numeric_limits<size_t>::max() - mask) {
    throw std::overflow_error("Arena aligned byte offset overflow");
  }
  return (offset + mask) & ~mask;
}

class FiveTierArena final {
 public:
  explicit FiveTierArena(size_t alignment) : alignment_(alignment) {
    if (!is_power_of_two(alignment_)) {
      throw std::invalid_argument("Arena alignment must be a positive power of two");
    }
  }

  ~FiveTierArena() { (void)release(); }
  FiveTierArena(const FiveTierArena&) = delete;
  FiveTierArena& operator=(const FiveTierArena&) = delete;

  ArenaSlice reserve(ArenaTier tier, size_t bytes) {
    if (allocated_) throw std::logic_error("Cannot reserve after arena allocation");
    auto& size = sizes_[static_cast<size_t>(tier)];
    const size_t offset = align_up(size, alignment_);
    if (bytes > std::numeric_limits<size_t>::max() - offset) {
      throw std::overflow_error("Arena tier byte size overflow");
    }
    if (bytes != 0) size = offset + bytes;
    return ArenaSlice{tier, offset};
  }

  void allocate() {
    for (size_t i = 0; i < sizes_.size(); ++i) {
      if (sizes_[i] == 0) continue;
      const size_t bytes = align_up(sizes_[i], alignment_);
      const auto status =
          host_tier(i) ? cudaMallocHost(&bases_[i], bytes) : cudaMalloc(&bases_[i], bytes);
      if (status != cudaSuccess) {
        throw std::runtime_error(std::string("Arena allocation failed: ") +
                                 cudaGetErrorString(status));
      }
      if (reinterpret_cast<uintptr_t>(bases_[i]) % alignment_ != 0) {
        throw std::runtime_error("Arena allocation does not meet requested alignment");
      }
    }
    allocated_ = true;
  }

  void* slice_pointer(ArenaSlice slice) const noexcept {
    return static_cast<uint8_t*>(bases_[static_cast<size_t>(slice.tier)]) + slice.offset_bytes;
  }

  cudaError_t release() noexcept {
    cudaError_t error = cudaSuccess;
    for (size_t i = 0; i < bases_.size(); ++i) {
      if (bases_[i] == nullptr) continue;
      const auto status = host_tier(i) ? cudaFreeHost(bases_[i]) : cudaFree(bases_[i]);
      if (error == cudaSuccess) error = status;
      bases_[i] = nullptr;
    }
    allocated_ = false;
    return error;
  }

 private:
  static bool host_tier(size_t tier) noexcept {
    return tier == static_cast<size_t>(ArenaTier::kStaticDescHost) ||
           tier == static_cast<size_t>(ArenaTier::kDynamicDescHost);
  }

  const size_t alignment_;
  bool allocated_ = false;
  std::array<size_t, static_cast<size_t>(ArenaTier::kCount)> sizes_{};
  std::array<void*, static_cast<size_t>(ArenaTier::kCount)> bases_{};
};

}  // namespace phx::cuda::graph_pipeline
