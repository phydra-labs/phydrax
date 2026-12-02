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
  kStaticDescHost = 0,
  kStaticDescDevice = 1,
  kDynamicDescHost = 2,
  kDynamicDescDevice = 3,
  kDeviceTensors = 4,
  kCount = 5,
};

struct ArenaSlice {
  ArenaTier tier = ArenaTier::kDeviceTensors;
  size_t offset_bytes = 0;
  size_t size_bytes = 0;
  size_t alignment_bytes = 128;
};

inline bool is_power_of_two(size_t value) noexcept {
  return value != 0 && (value & (value - 1)) == 0;
}

inline size_t align_up(size_t offset, size_t alignment) {
  if (!is_power_of_two(alignment)) {
    throw std::invalid_argument("Arena alignment must be a positive power of two");
  }
  const size_t mask = alignment - 1;
  if (offset > std::numeric_limits<size_t>::max() - mask) {
    throw std::overflow_error("Arena aligned byte offset overflow");
  }
  return (offset + mask) & ~mask;
}

// Five-tier static monotonic bump arena:
//   - Static descriptors (pinned host + device mirror, uploaded once after prepare)
//   - Dynamic descriptors (pinned host + device mirror, uploaded via one bulk DMA per step)
//   - Device tensors (fixed-address device workspace for zero-copy stages and CUDA Graphs)
// Once allocate() completes, steady-state execution performs zero heap/device allocations.
class FiveTierArena final {
 public:
  explicit FiveTierArena(size_t default_alignment = 128)
      : default_alignment_(default_alignment) {
    if (!is_power_of_two(default_alignment_)) {
      throw std::invalid_argument("FiveTierArena default alignment must be a power of two");
    }
  }

  ~FiveTierArena() { release_nothrow(); }

  FiveTierArena(const FiveTierArena&) = delete;
  FiveTierArena& operator=(const FiveTierArena&) = delete;

  FiveTierArena(FiveTierArena&& other) noexcept
      : default_alignment_(other.default_alignment_),
        allocated_(other.allocated_),
        tier_sizes_(other.tier_sizes_),
        tier_ptrs_(other.tier_ptrs_) {
    other.allocated_ = false;
    other.tier_sizes_.fill(0);
    other.tier_ptrs_.fill(nullptr);
  }

  FiveTierArena& operator=(FiveTierArena&& other) noexcept {
    if (this != &other) {
      release_nothrow();
      default_alignment_ = other.default_alignment_;
      allocated_ = other.allocated_;
      tier_sizes_ = other.tier_sizes_;
      tier_ptrs_ = other.tier_ptrs_;
      other.allocated_ = false;
      other.tier_sizes_.fill(0);
      other.tier_ptrs_.fill(nullptr);
    }
    return *this;
  }

  ArenaSlice reserve(ArenaTier tier, size_t size_bytes, size_t alignment_bytes = 0) {
    if (allocated_) {
      throw std::logic_error("Cannot reserve arena slices after allocate()");
    }
    const size_t idx = static_cast<size_t>(tier);
    if (idx >= static_cast<size_t>(ArenaTier::kCount)) {
      throw std::invalid_argument("Invalid FiveTierArena tier");
    }
    const size_t req_align = alignment_bytes == 0 ? default_alignment_ : alignment_bytes;
    if (!is_power_of_two(req_align)) {
      throw std::invalid_argument("Arena slice alignment must be a positive power of two");
    }
    const size_t eff_align = req_align > default_alignment_ ? req_align : default_alignment_;
    const size_t offset = align_up(tier_sizes_[idx], eff_align);
    if (size_bytes > 0) {
      if (size_bytes > std::numeric_limits<size_t>::max() - offset) {
        throw std::overflow_error("FiveTierArena tier byte size overflow");
      }
      tier_sizes_[idx] = offset + size_bytes;
    }
    return ArenaSlice{tier, offset, size_bytes, eff_align};
  }

  void allocate() {
    if (allocated_) return;
    for (size_t i = 0; i < tier_sizes_.size(); ++i) {
      if (tier_sizes_[i] > 0) {
        tier_sizes_[i] = align_up(tier_sizes_[i], default_alignment_);
      }
    }
    try {
      allocate_host_tier(ArenaTier::kStaticDescHost, cudaHostAllocDefault);
      allocate_device_tier(ArenaTier::kStaticDescDevice);
      allocate_host_tier(ArenaTier::kDynamicDescHost, cudaHostAllocDefault);
      allocate_device_tier(ArenaTier::kDynamicDescDevice);
      allocate_device_tier(ArenaTier::kDeviceTensors);
      allocated_ = true;
    } catch (...) {
      release_nothrow();
      throw;
    }
  }

  void release() {
    cudaError_t first_error = release_internal();
    if (first_error != cudaSuccess) {
      throw std::runtime_error(
          std::string("FiveTierArena release failed: ") + cudaGetErrorString(first_error));
    }
  }

  void release_nothrow() noexcept { (void)release_internal(); }

  bool is_allocated() const noexcept { return allocated_; }
  size_t default_alignment() const noexcept { return default_alignment_; }

  size_t tier_bytes(ArenaTier tier) const noexcept {
    return tier_sizes_[static_cast<size_t>(tier)];
  }

  void* tier_base(ArenaTier tier) const noexcept {
    return tier_ptrs_[static_cast<size_t>(tier)];
  }

  void* slice_pointer(const ArenaSlice& slice) const {
    void* base = tier_base(slice.tier);
    if (!base) {
      if (slice.size_bytes == 0) return nullptr;
      throw std::logic_error("Arena tier is not allocated for non-empty slice");
    }
    return static_cast<uint8_t*>(base) + slice.offset_bytes;
  }

  cudaError_t upload_static_descriptors(cudaStream_t stream) const noexcept {
    const size_t bytes = tier_bytes(ArenaTier::kStaticDescDevice);
    if (bytes == 0) return cudaSuccess;
    const void* src = tier_base(ArenaTier::kStaticDescHost);
    void* dst = tier_base(ArenaTier::kStaticDescDevice);
    if (!src || !dst) return cudaErrorInvalidValue;
    return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream);
  }

  // Single bulk H2D descriptor upload covering every stage's dynamic parameters.
  cudaError_t upload_dynamic_descriptors(cudaStream_t stream) const noexcept {
    const size_t bytes = tier_bytes(ArenaTier::kDynamicDescDevice);
    if (bytes == 0) return cudaSuccess;
    const void* src = tier_base(ArenaTier::kDynamicDescHost);
    void* dst = tier_base(ArenaTier::kDynamicDescDevice);
    if (!src || !dst) return cudaErrorInvalidValue;
    return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream);
  }

 private:
  void allocate_host_tier(ArenaTier tier, unsigned int flags) {
    const size_t idx = static_cast<size_t>(tier);
    if (tier_sizes_[idx] == 0) return;
    void* ptr = nullptr;
    const cudaError_t status = cudaHostAlloc(&ptr, tier_sizes_[idx], flags);
    if (status != cudaSuccess) {
      throw std::runtime_error(
          std::string("FiveTierArena cudaHostAlloc failed: ") + cudaGetErrorString(status));
    }
    tier_ptrs_[idx] = ptr;
  }

  void allocate_device_tier(ArenaTier tier) {
    const size_t idx = static_cast<size_t>(tier);
    if (tier_sizes_[idx] == 0) return;
    void* ptr = nullptr;
    const cudaError_t status = cudaMalloc(&ptr, tier_sizes_[idx]);
    if (status != cudaSuccess) {
      throw std::runtime_error(
          std::string("FiveTierArena cudaMalloc failed: ") + cudaGetErrorString(status));
    }
    tier_ptrs_[idx] = ptr;
  }

  cudaError_t release_internal() noexcept {
    cudaError_t first_error = cudaSuccess;
    auto record = [&](cudaError_t status) {
      if (status != cudaSuccess && first_error == cudaSuccess) first_error = status;
    };
    for (ArenaTier host_tier : {ArenaTier::kStaticDescHost, ArenaTier::kDynamicDescHost}) {
      const size_t idx = static_cast<size_t>(host_tier);
      if (tier_ptrs_[idx] != nullptr) {
        record(cudaFreeHost(tier_ptrs_[idx]));
        tier_ptrs_[idx] = nullptr;
      }
    }
    for (ArenaTier dev_tier :
         {ArenaTier::kStaticDescDevice, ArenaTier::kDynamicDescDevice, ArenaTier::kDeviceTensors}) {
      const size_t idx = static_cast<size_t>(dev_tier);
      if (tier_ptrs_[idx] != nullptr) {
        record(cudaFree(tier_ptrs_[idx]));
        tier_ptrs_[idx] = nullptr;
      }
    }
    allocated_ = false;
    return first_error;
  }

  size_t default_alignment_ = 128;
  bool allocated_ = false;
  std::array<size_t, static_cast<size_t>(ArenaTier::kCount)> tier_sizes_{};
  std::array<void*, static_cast<size_t>(ArenaTier::kCount)> tier_ptrs_{};
};

}  // namespace phx::cuda::graph_pipeline
