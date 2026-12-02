// Copyright (c) 2026 PHYDRA, Inc. All rights reserved.
#pragma once

#include "arena_allocator.hpp"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace phx::cuda::graph_pipeline {

// CPU-visible, GPU-writable status word channel. Uses optional Linux GDRCopy
// BAR1 mapping when enabled and available, transparently falling back to
// cudaHostAllocMapped pinned host memory on Windows or hosts without GDRCopy.
class StatusWordChannel final {
 public:
  StatusWordChannel() = default;
  ~StatusWordChannel();

  StatusWordChannel(const StatusWordChannel&) = delete;
  StatusWordChannel& operator=(const StatusWordChannel&) = delete;

  void initialize(size_t word_count, bool prefer_gdrcopy);
  void release_nothrow() noexcept;

  bool is_initialized() const noexcept { return host_words_ != nullptr; }
  bool gdrcopy_active() const noexcept { return gdrcopy_active_; }
  size_t word_count() const noexcept { return word_count_; }
  volatile uint32_t* host_pointer() const noexcept { return host_words_; }
  uint32_t* device_pointer() const noexcept { return device_words_; }

 private:
  size_t word_count_ = 0;
  bool gdrcopy_active_ = false;
  volatile uint32_t* host_words_ = nullptr;
  uint32_t* device_words_ = nullptr;
  void* gdr_lib_ = nullptr;
  void* gdr_handle_ = nullptr;
  void* gdr_dev_alloc_ = nullptr;
  void* gdr_map_ptr_ = nullptr;
  uint64_t gdr_mh_handle_ = 0;
  size_t gdr_alloc_bytes_ = 0;
};

// Manages one compiled CUDA Graph (CUgraph / CUgraphExec) alongside a
// FiveTierArena, optional CUDA 12.4+/13.1+ Green Context SM partition,
// optional device-launched conditional handles, and warmup child-graph splicing.
class GraphManager final {
 public:
  explicit GraphManager(int32_t device_ordinal, size_t default_alignment = 128);
  ~GraphManager();

  GraphManager(const GraphManager&) = delete;
  GraphManager& operator=(const GraphManager&) = delete;

  FiveTierArena& arena() noexcept { return arena_; }
  const FiveTierArena& arena() const noexcept { return arena_; }
  StatusWordChannel& status_channel() noexcept { return status_channel_; }
  const StatusWordChannel& status_channel() const noexcept { return status_channel_; }

  int32_t device_ordinal() const noexcept { return device_ordinal_; }
  int64_t replay_count() const noexcept { return replay_count_; }
  size_t child_graph_count() const noexcept { return child_nodes_.size(); }
  bool green_context_active() const noexcept { return green_context_active_; }
  bool conditional_handle_active() const noexcept { return conditional_active_; }
  bool is_instantiated() const noexcept { return graph_exec_ != nullptr; }

  void initialize_status_channel(size_t word_count, bool prefer_gdrcopy);
  bool configure_green_context(unsigned int min_sm_count);
  bool create_conditional_handle(unsigned int default_value, unsigned int flags);

  CUgraphNode add_kernel_node(
      const CUDA_KERNEL_NODE_PARAMS& params,
      const std::vector<CUgraphNode>& dependencies = {});

  CUgraphNode add_memcpy_d2d_node(
      void* dst,
      const void* src,
      size_t bytes,
      const std::vector<CUgraphNode>& dependencies = {});

  CUgraphNode add_child_graph(
      CUgraph child_graph,
      const std::vector<CUgraphNode>& dependencies = {});

  void add_dependency(CUgraphNode from, CUgraphNode to);

  // Captures opaque stream work (e.g., TensorRT / cuDSS / PJRT) via
  // cudaStreamBeginCapture -> cudaStreamEndCapture and splices it into the
  // parent CUgraph via cuGraphAddChildGraphNode.
  CUgraphNode capture_and_add_child_graph(
      cudaStream_t capture_stream,
      const std::function<cudaError_t(cudaStream_t)>& work,
      const std::vector<CUgraphNode>& dependencies = {});

  void update_kernel_node_params(size_t kernel_index, const CUDA_KERNEL_NODE_PARAMS& params);
  void update_memcpy_d2d_node(size_t memcpy_index, void* dst, const void* src, size_t bytes);

  void instantiate();
  void launch_graph(cudaStream_t caller_stream);

  // Stream-mode counterpart for stream-vs-graph numerical parity.
  void execute_stream_stage(
      cudaStream_t caller_stream,
      void* dst,
      const void* src,
      size_t bytes);

  void release_nothrow() noexcept;

 private:
  void ensure_graph_created();
  CUcontext current_context() const;

  int32_t device_ordinal_ = 0;
  FiveTierArena arena_;
  StatusWordChannel status_channel_;
  CUgraph graph_ = nullptr;
  CUgraphExec graph_exec_ = nullptr;
  std::vector<CUgraphNode> kernel_nodes_;
  std::vector<CUgraphNode> memcpy_nodes_;
  std::vector<CUgraphNode> child_nodes_;
  int64_t replay_count_ = 0;

  bool green_context_active_ = false;
  bool conditional_active_ = false;
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12040
  CUgreenCtx green_ctx_ = nullptr;
  CUstream green_stream_ = nullptr;
  CUgraphConditionalHandle conditional_handle_{};
#endif
};

}  // namespace phx::cuda::graph_pipeline
