// Copyright (c) 2026 PHYDRA, Inc. All rights reserved.
// Native CUDA Graph Pipeline FFI component: five-tier static bump arena,
// bulk dynamic-descriptor DMA, stream-vs-graph execution, and child-graph capture.
#include "graph_manager.hpp"
#include "phx_cuda_common.hpp"

#include <cuda_runtime_api.h>
#include <xla/ffi/api/ffi.h>

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace ffi = xla::ffi;
namespace gp = phx::cuda::graph_pipeline;

namespace {

struct PipelineEntry {
  std::mutex mutex;
  gp::GraphManager manager;
  gp::ArenaSlice static_desc_host_slice{};
  gp::ArenaSlice static_desc_dev_slice{};
  gp::ArenaSlice dynamic_desc_host_slice{};
  gp::ArenaSlice dynamic_desc_dev_slice{};
  gp::ArenaSlice input_tensor_slice{};
  gp::ArenaSlice output_tensor_slice{};
  size_t payload_bytes = 0;
  size_t dynamic_desc_bytes = 0;
  size_t static_desc_bytes = 0;
  std::vector<CUgraphNode> captured_child_nodes;
  size_t egress_memcpy_index = 0;
  bool graph_io_built = false;

  PipelineEntry(int32_t device, size_t alignment) : manager(device, alignment) {}
};

auto* g_registry = new phx::cuda::Registry<PipelineEntry>();
constexpr int64_t kDefaultRegistryCapacity = 64;

void check_cuda_rt(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string(operation) + ": " + cudaGetErrorString(status));
  }
}

std::shared_ptr<PipelineEntry> get_or_create_entry(
    int32_t device,
    int64_t partition,
    int64_t handle_id,
    size_t alignment,
    int32_t* out_handle_id) {
  if (partition <= 0) {
    throw std::invalid_argument("graph_pipeline partition must be a positive int64");
  }
  if (!gp::is_power_of_two(alignment)) {
    throw std::invalid_argument("graph_pipeline alignment must be a positive power of two");
  }
  if (handle_id > 0) {
    auto existing = g_registry->find(device, partition, static_cast<int32_t>(handle_id));
    if (existing) {
      if (out_handle_id) *out_handle_id = static_cast<int32_t>(handle_id);
      return existing;
    }
  }
  auto created = std::make_shared<PipelineEntry>(device, alignment);
  const int32_t minted = g_registry->insert(device, partition, kDefaultRegistryCapacity, created);
  if (out_handle_id) *out_handle_id = minted;
  return created;
}

void ensure_arena_ready(
    PipelineEntry& entry,
    size_t payload_bytes,
    size_t dynamic_desc_bytes,
    size_t static_desc_bytes,
    int64_t green_ctx_sm_count,
    bool enable_gdrcopy,
    cudaStream_t stream) {
  if (entry.manager.arena().is_allocated()) {
    if (entry.payload_bytes != payload_bytes) {
      throw std::invalid_argument(
          "graph_pipeline fixed-capacity payload size cannot change in steady state");
    }
    if (dynamic_desc_bytes > entry.dynamic_desc_bytes) {
      throw std::invalid_argument(
          "graph_pipeline dynamic descriptor size exceeds prepared arena capacity");
    }
    return;
  }
  auto& arena = entry.manager.arena();
  const size_t align = arena.default_alignment();
  if (static_desc_bytes > 0) {
    entry.static_desc_host_slice =
        arena.reserve(gp::ArenaTier::kStaticDescHost, static_desc_bytes, align);
    entry.static_desc_dev_slice =
        arena.reserve(gp::ArenaTier::kStaticDescDevice, static_desc_bytes, align);
  }
  if (dynamic_desc_bytes > 0) {
    entry.dynamic_desc_host_slice =
        arena.reserve(gp::ArenaTier::kDynamicDescHost, dynamic_desc_bytes, align);
    entry.dynamic_desc_dev_slice =
        arena.reserve(gp::ArenaTier::kDynamicDescDevice, dynamic_desc_bytes, align);
  }
  if (payload_bytes > 0) {
    entry.input_tensor_slice =
        arena.reserve(gp::ArenaTier::kDeviceTensors, payload_bytes, align);
    entry.output_tensor_slice =
        arena.reserve(gp::ArenaTier::kDeviceTensors, payload_bytes, align);
  }
  arena.allocate();
  entry.payload_bytes = payload_bytes;
  entry.dynamic_desc_bytes = dynamic_desc_bytes;
  entry.static_desc_bytes = static_desc_bytes;

  entry.manager.initialize_status_channel(4, enable_gdrcopy);
  if (green_ctx_sm_count > 0) {
    (void)entry.manager.configure_green_context(static_cast<unsigned int>(green_ctx_sm_count));
  }
  check_cuda_rt(arena.upload_static_descriptors(stream),
                "graph_pipeline static descriptor upload");
}

ffi::Error execute_handler(
    cudaStream_t stream,
    ffi::Buffer<ffi::U8> input_bytes,
    ffi::Buffer<ffi::U8> dynamic_desc_bytes,
    ffi::ResultBuffer<ffi::U8> output_bytes,
    ffi::ResultBuffer<ffi::S64> metrics,
    int64_t partition,
    int64_t handle_id,
    int64_t mode,
    int64_t alignment,
    int64_t green_ctx_sm_count,
    int64_t enable_gdrcopy,
    int64_t static_desc_bytes) {
  try {
    if (mode != 0 && mode != 1) {
      throw std::invalid_argument("graph_pipeline mode must be 0 (stream) or 1 (graph)");
    }
    if (alignment <= 0 || green_ctx_sm_count < 0 || static_desc_bytes < 0) {
      throw std::invalid_argument("graph_pipeline attributes contain invalid negative values");
    }
    const size_t n_payload = static_cast<size_t>(input_bytes.element_count());
    const size_t n_desc = static_cast<size_t>(dynamic_desc_bytes.element_count());
    if (static_cast<size_t>(output_bytes->element_count()) != n_payload) {
      throw std::invalid_argument("graph_pipeline output_bytes length must match input_bytes");
    }
    if (metrics->element_count() != 4) {
      throw std::invalid_argument("graph_pipeline metrics output must have shape (4,)");
    }

    const int32_t device = phx::cuda::current_device();
    int32_t resolved_id = 0;
    auto entry = get_or_create_entry(
        device, partition, handle_id, static_cast<size_t>(alignment), &resolved_id);
    std::lock_guard<std::mutex> lock(entry->mutex);

    ensure_arena_ready(
        *entry,
        n_payload,
        n_desc,
        static_cast<size_t>(static_desc_bytes),
        green_ctx_sm_count,
        enable_gdrcopy != 0,
        stream);

    if (n_desc > 0 && entry->dynamic_desc_bytes > 0) {
      void* host_dyn = entry->manager.arena().slice_pointer(entry->dynamic_desc_host_slice);
      check_cuda_rt(
          cudaMemcpyAsync(
              host_dyn,
              dynamic_desc_bytes.typed_data(),
              n_desc,
              cudaMemcpyDeviceToHost,
              stream),
          "graph_pipeline stage dynamic descriptor");
    }

    void* arena_in = entry->manager.arena().slice_pointer(entry->input_tensor_slice);
    void* arena_out = entry->manager.arena().slice_pointer(entry->output_tensor_slice);
    if (mode == 0) {
      if (n_payload > 0) {
        entry->manager.execute_stream_stage(
            stream, arena_in, input_bytes.typed_data(), n_payload);
        check_cuda_rt(
            cudaMemcpyAsync(
                arena_out, arena_in, n_payload, cudaMemcpyDeviceToDevice, stream),
            "graph_pipeline stream internal stage");
        check_cuda_rt(
            cudaMemcpyAsync(
                output_bytes->typed_data(),
                arena_out,
                n_payload,
                cudaMemcpyDeviceToDevice,
                stream),
            "graph_pipeline stream output memcpy");
      } else {
        entry->manager.execute_stream_stage(stream, nullptr, nullptr, 0);
      }
    } else {
      if (!entry->graph_io_built) {
        if (n_payload > 0) {
          CUgraphNode ingress = entry->manager.add_memcpy_d2d_node(
              arena_in, input_bytes.typed_data(), n_payload);
          CUgraphNode tail = ingress;
          if (!entry->captured_child_nodes.empty()) {
            // Wire ingress -> child_0 -> child_1 -> ... -> egress sequentially.
            for (CUgraphNode child : entry->captured_child_nodes) {
              entry->manager.add_dependency(tail, child);
              tail = child;
            }
            entry->egress_memcpy_index = 1;
          } else {
            tail = entry->manager.add_memcpy_d2d_node(
                arena_out, arena_in, n_payload, {ingress});
            entry->egress_memcpy_index = 2;
          }
          (void)entry->manager.add_memcpy_d2d_node(
              output_bytes->typed_data(), arena_out, n_payload, {tail});
        }
        entry->manager.instantiate();
        entry->graph_io_built = true;
      } else if (n_payload > 0) {
        // Update boundary XLA pointers in-place; arena addresses remain fixed.
        entry->manager.update_memcpy_d2d_node(
            0, arena_in, input_bytes.typed_data(), n_payload);
        entry->manager.update_memcpy_d2d_node(
            entry->egress_memcpy_index, output_bytes->typed_data(), arena_out, n_payload);
      }
      entry->manager.launch_graph(stream);
    }

    const std::array<int64_t, 4> host_metrics = {
        entry->manager.replay_count(),
        static_cast<int64_t>(
            entry->manager.arena().tier_bytes(gp::ArenaTier::kDynamicDescDevice)),
        entry->manager.green_context_active() ? int64_t{1} : int64_t{0},
        entry->manager.status_channel().gdrcopy_active() ? int64_t{1} : int64_t{0},
    };
    check_cuda_rt(
        cudaMemcpyAsync(
            metrics->typed_data(),
            host_metrics.data(),
            sizeof(host_metrics),
            cudaMemcpyHostToDevice,
            stream),
        "graph_pipeline metrics upload");
    return ffi::Error::Success();
  } catch (const std::invalid_argument& error) {
    phx::cuda::set_last_error(error.what());
    return ffi::Error::InvalidArgument(error.what());
  } catch (const std::exception& error) {
    return phx::cuda::ffi_error(error.what());
  }
}

ffi::Error capture_child_handler(
    cudaStream_t stream,
    ffi::Buffer<ffi::U8> input_bytes,
    ffi::ResultBuffer<ffi::U8> output_bytes,
    ffi::ResultBuffer<ffi::S64> capture_info,
    int64_t partition,
    int64_t handle_id,
    int64_t alignment) {
  try {
    if (alignment <= 0) {
      throw std::invalid_argument("graph_pipeline alignment must be positive");
    }
    const size_t n_payload = static_cast<size_t>(input_bytes.element_count());
    if (static_cast<size_t>(output_bytes->element_count()) != n_payload) {
      throw std::invalid_argument("capture_child output_bytes length must match input_bytes");
    }
    if (capture_info->element_count() != 2) {
      throw std::invalid_argument("capture_child capture_info output must have shape (2,)");
    }
    const int32_t device = phx::cuda::current_device();
    int32_t resolved_id = 0;
    auto entry = get_or_create_entry(
        device, partition, handle_id, static_cast<size_t>(alignment), &resolved_id);
    std::lock_guard<std::mutex> lock(entry->mutex);

    // Pre-allocate the fixed-address arena so captured child graphs bind only
    // to persistent arena slices rather than transient XLA warmup buffers.
    ensure_arena_ready(*entry, n_payload, 0, 0, 0, false, stream);
    void* arena_in = entry->manager.arena().slice_pointer(entry->input_tensor_slice);
    void* arena_out = entry->manager.arena().slice_pointer(entry->output_tensor_slice);

    cudaStream_t capture_stream = nullptr;
    check_cuda_rt(cudaStreamCreateWithFlags(&capture_stream, cudaStreamNonBlocking),
                  "graph_pipeline capture stream create");
    try {
      CUgraphNode child = entry->manager.capture_and_add_child_graph(
          capture_stream,
          [&](cudaStream_t cap) -> cudaError_t {
            if (n_payload == 0) return cudaSuccess;
            return cudaMemcpyAsync(
                arena_out, arena_in, n_payload, cudaMemcpyDeviceToDevice, cap);
          });
      entry->captured_child_nodes.push_back(child);
    } catch (...) {
      (void)cudaStreamDestroy(capture_stream);
      throw;
    }
    check_cuda_rt(cudaStreamDestroy(capture_stream), "graph_pipeline capture stream destroy");

    if (n_payload > 0) {
      check_cuda_rt(
          cudaMemcpyAsync(
              output_bytes->typed_data(),
              input_bytes.typed_data(),
              n_payload,
              cudaMemcpyDeviceToDevice,
              stream),
          "graph_pipeline warmup output copy");
    }

    const std::array<int64_t, 2> host_info = {
        static_cast<int64_t>(resolved_id),
        static_cast<int64_t>(entry->manager.child_graph_count()),
    };
    check_cuda_rt(
        cudaMemcpyAsync(
            capture_info->typed_data(),
            host_info.data(),
            sizeof(host_info),
            cudaMemcpyHostToDevice,
            stream),
        "graph_pipeline capture_info upload");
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
PHX_CUDA_EXPORT XLA_FFI_Error* phydrax_graph_pipeline_capture_child(XLA_FFI_CallFrame*);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    phydrax_graph_pipeline_execute,
    execute_handler,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::U8>>()
        .Ret<ffi::Buffer<ffi::U8>>()
        .Ret<ffi::Buffer<ffi::S64>>()
        .Attr<int64_t>("partition")
        .Attr<int64_t>("handle_id")
        .Attr<int64_t>("mode")
        .Attr<int64_t>("alignment")
        .Attr<int64_t>("green_ctx_sm_count")
        .Attr<int64_t>("enable_gdrcopy")
        .Attr<int64_t>("static_desc_bytes"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    phydrax_graph_pipeline_capture_child,
    capture_child_handler,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::U8>>()
        .Ret<ffi::Buffer<ffi::U8>>()
        .Ret<ffi::Buffer<ffi::S64>>()
        .Attr<int64_t>("partition")
        .Attr<int64_t>("handle_id")
        .Attr<int64_t>("alignment"));
}

PHX_CUDA_HANDLER_TABLE(
    {"phydrax_graph_pipeline_execute", phydrax_graph_pipeline_execute},
    {"phydrax_graph_pipeline_capture_child", phydrax_graph_pipeline_capture_child})
