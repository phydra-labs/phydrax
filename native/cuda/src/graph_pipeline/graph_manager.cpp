// Copyright (c) 2026 PHYDRA, Inc. All rights reserved.
#include "graph_manager.hpp"

#include "phx_cuda_common.hpp"

#include <stdexcept>
#include <string>

namespace phx::cuda::graph_pipeline {

void check_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
  }
}

void copy_device(cudaStream_t stream, void* dst, const void* src, size_t bytes) {
  check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream),
             "graph_pipeline device copy");
}

namespace {

cudaGraph_t capture_copy(void* dst, const void* src, size_t bytes) {
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
  cudaGraph_t graph = nullptr;
  auto status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
  if (status != cudaSuccess) {
    (void)cudaStreamDestroy(stream);
    check_cuda(status, "cudaStreamBeginCapture");
  }
  const auto copied = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream);
  const auto ended = cudaStreamEndCapture(stream, &graph);
  const auto destroyed = cudaStreamDestroy(stream);
  try {
    check_cuda(copied, "capture graph_pipeline device copy");
    check_cuda(ended, "cudaStreamEndCapture");
    check_cuda(destroyed, "cudaStreamDestroy");
  } catch (...) {
    if (graph != nullptr) (void)cudaGraphDestroy(graph);
    throw;
  }
  return graph;
}

void record_cleanup(cudaError_t status, const char* operation) noexcept {
  if (status != cudaSuccess) phx::cuda::set_cleanup_error(operation);
}

}  // namespace

GraphManager::GraphManager(int device_ordinal, size_t alignment)
    : device_ordinal_(device_ordinal), arena_(alignment) {}

GraphManager::~GraphManager() {
  int previous = -1;
  const auto query = cudaGetDevice(&previous);
  record_cleanup(query, "cudaGetDevice");
  if (query != cudaSuccess || previous != device_ordinal_) {
    record_cleanup(cudaSetDevice(device_ordinal_), "graph_pipeline cudaSetDevice");
  }
  if (executable_ != nullptr) {
    record_cleanup(cudaGraphExecDestroy(executable_), "cudaGraphExecDestroy");
  }
  if (graph_ != nullptr) record_cleanup(cudaGraphDestroy(graph_), "cudaGraphDestroy");
  record_cleanup(arena_.release(), "graph_pipeline arena release");
  if (query == cudaSuccess && previous != device_ordinal_) {
    record_cleanup(cudaSetDevice(previous), "graph_pipeline restore CUDA device");
  }
}

void GraphManager::add_copy(void* dst, const void* src, size_t bytes, bool capture_child) {
  if (graph_ == nullptr) check_cuda(cudaGraphCreate(&graph_, 0), "cudaGraphCreate");
  const cudaGraphNode_t* dependencies = tail_ == nullptr ? nullptr : &tail_;
  const size_t count = tail_ == nullptr ? 0 : 1;
  cudaGraphNode_t node = nullptr;
  if (capture_child) {
    cudaGraph_t child = capture_copy(dst, src, bytes);
    const auto added = cudaGraphAddChildGraphNode(&node, graph_, dependencies, count, child);
    const auto destroyed = cudaGraphDestroy(child);
    check_cuda(added, "cudaGraphAddChildGraphNode");
    check_cuda(destroyed, "cudaGraphDestroy captured child");
  } else {
    check_cuda(cudaGraphAddMemcpyNode1D(&node, graph_, dependencies, count, dst, src, bytes,
                                        cudaMemcpyDeviceToDevice),
               "cudaGraphAddMemcpyNode1D");
  }
  tail_ = node;
}

void GraphManager::instantiate() {
  check_cuda(cudaGraphInstantiate(&executable_, graph_, 0), "cudaGraphInstantiate");
}

void GraphManager::launch(cudaStream_t stream) const {
  check_cuda(cudaGraphLaunch(executable_, stream), "cudaGraphLaunch");
}

}  // namespace phx::cuda::graph_pipeline
