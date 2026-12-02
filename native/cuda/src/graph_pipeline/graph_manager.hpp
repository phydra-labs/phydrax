// Copyright (c) 2026 PHYDRA, Inc. All rights reserved.
#pragma once

#include "arena_allocator.hpp"

#include <cuda_runtime_api.h>

#include <cstddef>

namespace phx::cuda::graph_pipeline {

void check_cuda(cudaError_t status, const char* operation);
void copy_device(cudaStream_t stream, void* dst, const void* src, size_t bytes);

// A parent graph binds only persistent arena addresses. Copies at the XLA
// boundary stay on the caller stream so replay needs no pointer updates.
class GraphManager final {
 public:
  explicit GraphManager(int device_ordinal, size_t alignment);
  ~GraphManager();

  GraphManager(const GraphManager&) = delete;
  GraphManager& operator=(const GraphManager&) = delete;

  FiveTierArena& arena() noexcept { return arena_; }
  void add_copy(void* dst, const void* src, size_t bytes, bool capture_child);
  void instantiate();
  void launch(cudaStream_t stream) const;

 private:
  int device_ordinal_;
  FiveTierArena arena_;
  cudaGraph_t graph_ = nullptr;
  cudaGraphExec_t executable_ = nullptr;
  cudaGraphNode_t tail_ = nullptr;
};

}  // namespace phx::cuda::graph_pipeline
