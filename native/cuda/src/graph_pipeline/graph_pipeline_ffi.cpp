// Copyright (c) 2026 PHYDRA, Inc. All rights reserved.
#include "graph_manager.hpp"
#include "phx_cuda_common.hpp"

#include <xla/ffi/api/ffi.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace ffi = xla::ffi;
namespace gp = phx::cuda::graph_pipeline;

namespace {

struct PipelineEntry {
  std::mutex mutex;
  gp::GraphManager manager;
  std::vector<void*> tensors;
  const size_t bytes;
  const bool graph;

  PipelineEntry(int device, size_t alignment, size_t nbytes, bool use_graph)
      : manager(device, alignment), bytes(nbytes), graph(use_graph) {}

  void prepare(std::string_view route) {
    auto& arena = manager.arena();
    std::vector<gp::ArenaSlice> slices;
    slices.reserve(route.size() + 1);
    for (size_t i = 0; i <= route.size(); ++i) {
      slices.push_back(arena.reserve(gp::ArenaTier::kDeviceTensors, bytes));
    }
    arena.allocate();
    tensors.reserve(slices.size());
    for (auto slice : slices)
      tensors.push_back(arena.slice_pointer(slice));
    if (graph) {
      for (size_t i = 0; i < route.size(); ++i) {
        manager.add_copy(tensors[i + 1], tensors[i], bytes, route[i] == 'c');
      }
      manager.instantiate();
    }
  }

  void enqueue(cudaStream_t stream, void* output, const void* input) {
    gp::copy_device(stream, tensors.front(), input, bytes);
    if (graph) {
      manager.launch(stream);
    } else {
      for (size_t i = 1; i < tensors.size(); ++i) {
        gp::copy_device(stream, tensors[i], tensors[i - 1], bytes);
      }
    }
    gp::copy_device(stream, output, tensors.back(), bytes);
  }
};

auto* g_registry = new phx::cuda::Registry<PipelineEntry>();

ffi::Error execute_handler(cudaStream_t stream, ffi::AnyBuffer input,
                           ffi::Result<ffi::AnyBuffer> output, ffi::ResultBuffer<ffi::S32> token,
                           int64_t partition, int64_t handle_id, int64_t graph, int64_t alignment,
                           std::string_view route) {
  try {
    const bool warmup = handle_id == 0;
    const size_t bytes = input.size_bytes();
    if (partition <= 0 || handle_id < 0 || handle_id > std::numeric_limits<int32_t>::max() ||
        alignment <= 0 || (graph != 0 && graph != 1) ||
        token->element_count() != (warmup ? 1 : 0) || bytes == 0 || bytes != output->size_bytes()) {
      throw std::invalid_argument("Invalid graph_pipeline buffer or handle contract");
    }
    const auto device = phx::cuda::current_device();
    auto entry = warmup ? std::make_shared<PipelineEntry>(device, alignment, bytes, graph != 0)
                        : g_registry->find(device, partition, static_cast<int32_t>(handle_id));
    if (!entry)
      throw std::invalid_argument("graph_pipeline handle is no longer live on this device");
    std::lock_guard<std::mutex> lock(entry->mutex);
    if (warmup) {
      if (route.empty() || std::any_of(route.begin(), route.end(), [graph](char operation) {
            return operation != 'm' && (operation != 'c' || graph == 0);
          })) {
        throw std::invalid_argument("Unsupported native graph_pipeline route");
      }
      entry->prepare(route);
    } else if (entry->bytes != bytes || entry->graph != (graph != 0)) {
      throw std::invalid_argument(
          "graph_pipeline execution differs from its prepared capacity or mode");
    }
    try {
      entry->enqueue(stream, output->untyped_data(), input.untyped_data());
      gp::check_cuda(cudaStreamSynchronize(stream), "graph_pipeline wait for copies");
    } catch (...) {
      // Drain a partially enqueued submission before releasing the arena or
      // allowing another step to reuse it from a different XLA stream.
      (void)cudaStreamSynchronize(stream);
      throw;
    }
    if (warmup) {
      const auto id = g_registry->insert(device, partition, 1, entry);
      const auto copied =
          cudaMemcpyAsync(token->typed_data(), &id, sizeof(id), cudaMemcpyHostToDevice, stream);
      const auto synchronized = cudaStreamSynchronize(stream);
      if (copied != cudaSuccess || synchronized != cudaSuccess) {
        g_registry->erase(device, partition, id);
        gp::check_cuda(copied, "graph_pipeline publish handle");
        gp::check_cuda(synchronized, "graph_pipeline wait for handle");
      }
    }
    return ffi::Error::Success();
  } catch (const std::invalid_argument& error) {
    phx::cuda::set_last_error(error.what());
    return ffi::Error::InvalidArgument(error.what());
  } catch (const std::exception& error) {
    return phx::cuda::ffi_error(error.what());
  }
}

}  // namespace

phx::cuda::RegistryBase* component_registry() { return g_registry; }

int32_t component_shutdown() {
  (void)g_registry->release_all();
  return PHX_CUDA_SUCCESS;
}

extern "C" {
PHX_CUDA_EXPORT XLA_FFI_Error* phydrax_graph_pipeline_execute(XLA_FFI_CallFrame*);

XLA_FFI_DEFINE_HANDLER_SYMBOL(phydrax_graph_pipeline_execute, execute_handler,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>()
                                  .Ret<ffi::Buffer<ffi::S32>>()
                                  .Attr<int64_t>("partition")
                                  .Attr<int64_t>("handle_id")
                                  .Attr<int64_t>("graph")
                                  .Attr<int64_t>("alignment")
                                  .Attr<std::string_view>("route"));
}

PHX_CUDA_HANDLER_TABLE({"phydrax_graph_pipeline_execute", phydrax_graph_pipeline_execute})
