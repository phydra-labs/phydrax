// Copyright (c) 2026 PHYDRA, Inc. All rights reserved.
#include "graph_manager.hpp"

#include "phx_cuda_common.hpp"

#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

#if defined(__linux__)
#include <dlfcn.h>
#endif

namespace phx::cuda::graph_pipeline {
namespace {

using CuGetErrorStringFn = CUresult (*)(CUresult, const char**);
using CuCtxGetCurrentFn = CUresult (*)(CUcontext*);
using CuGraphCreateFn = CUresult (*)(CUgraph*, unsigned int);
using CuGraphDestroyFn = CUresult (*)(CUgraph);
using CuGraphAddKernelNodeFn = CUresult (*)(
    CUgraphNode*, CUgraph, const CUgraphNode*, size_t, const CUDA_KERNEL_NODE_PARAMS*);
using CuGraphAddMemcpyNodeFn = CUresult (*)(
    CUgraphNode*, CUgraph, const CUgraphNode*, size_t, const CUDA_MEMCPY3D*, CUcontext);
using CuGraphAddChildGraphNodeFn = CUresult (*)(
    CUgraphNode*, CUgraph, const CUgraphNode*, size_t, CUgraph);
using CuGraphAddDependenciesFn = CUresult (*)(
    CUgraph, const CUgraphNode*, const CUgraphNode*, size_t);
using CuGraphInstantiateWithFlagsFn = CUresult (*)(CUgraphExec*, CUgraph, unsigned long long);
using CuGraphExecDestroyFn = CUresult (*)(CUgraphExec);
using CuGraphLaunchFn = CUresult (*)(CUgraphExec, CUstream);
using CuGraphExecKernelNodeSetParamsFn = CUresult (*)(
    CUgraphExec, CUgraphNode, const CUDA_KERNEL_NODE_PARAMS*);
using CuGraphExecMemcpyNodeSetParamsFn = CUresult (*)(
    CUgraphExec, CUgraphNode, const CUDA_MEMCPY3D*, CUcontext);
using CuStreamDestroyFn = CUresult (*)(CUstream);
using CuEventCreateFn = CUresult (*)(CUevent*, unsigned int);
using CuEventDestroyFn = CUresult (*)(CUevent);
using CuEventRecordFn = CUresult (*)(CUevent, CUstream);
using CuStreamWaitEventFn = CUresult (*)(CUstream, CUevent, unsigned int);

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12040
using CuDeviceGetFn = CUresult (*)(CUdevice*, int);
using CuDeviceGetDevResourceFn = CUresult (*)(CUdevice, CUdevResource*, CUdevResourceType);
using CuDevSmResourceSplitByCountFn = CUresult (*)(
    CUdevResource*, unsigned int*, const CUdevResource*, CUdevResource*, unsigned int, unsigned int);
using CuDevResourceGenerateDescFn = CUresult (*)(
    CUdevResourceDesc*, CUdevResource*, unsigned int);
using CuGreenCtxCreateFn = CUresult (*)(CUgreenCtx*, CUdevResourceDesc, CUdevice, unsigned int);
using CuGreenCtxDestroyFn = CUresult (*)(CUgreenCtx);
using CuGreenCtxStreamCreateFn = CUresult (*)(CUstream*, CUgreenCtx, unsigned int, int);
using CuGraphConditionalHandleCreateFn = CUresult (*)(
    CUgraphConditionalHandle*, CUgraph, CUcontext, unsigned int, unsigned int);
#endif

template <class Fn>
Fn resolve_driver_symbol(const char* name, unsigned int version, bool required) {
  void* ptr = nullptr;
  cudaDriverEntryPointQueryResult query_status = cudaDriverEntryPointSuccess;
  const cudaError_t status = cudaGetDriverEntryPointByVersion(
      name, &ptr, version, cudaEnableDefault, &query_status);
  if (status != cudaSuccess || query_status != cudaDriverEntryPointSuccess || ptr == nullptr) {
    if (required) {
      throw std::runtime_error(
          std::string("Unable to resolve CUDA driver entry point ") + name);
    }
    return nullptr;
  }
  return reinterpret_cast<Fn>(ptr);
}

struct DriverApiTable {
  CuGetErrorStringFn get_error_string = nullptr;
  CuCtxGetCurrentFn ctx_get_current = nullptr;
  CuGraphCreateFn graph_create = nullptr;
  CuGraphDestroyFn graph_destroy = nullptr;
  CuGraphAddKernelNodeFn graph_add_kernel_node = nullptr;
  CuGraphAddMemcpyNodeFn graph_add_memcpy_node = nullptr;
  CuGraphAddChildGraphNodeFn graph_add_child_graph_node = nullptr;
  CuGraphAddDependenciesFn graph_add_dependencies = nullptr;
  CuGraphInstantiateWithFlagsFn graph_instantiate_with_flags = nullptr;
  CuGraphExecDestroyFn graph_exec_destroy = nullptr;
  CuGraphLaunchFn graph_launch = nullptr;
  CuGraphExecKernelNodeSetParamsFn graph_exec_kernel_set_params = nullptr;
  CuGraphExecMemcpyNodeSetParamsFn graph_exec_memcpy_set_params = nullptr;
  CuStreamDestroyFn stream_destroy = nullptr;
  CuEventCreateFn event_create = nullptr;
  CuEventDestroyFn event_destroy = nullptr;
  CuEventRecordFn event_record = nullptr;
  CuStreamWaitEventFn stream_wait_event = nullptr;

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12040
  CuDeviceGetFn device_get = nullptr;
  CuDeviceGetDevResourceFn device_get_dev_resource = nullptr;
  CuDevSmResourceSplitByCountFn dev_sm_split_by_count = nullptr;
  CuDevResourceGenerateDescFn dev_resource_generate_desc = nullptr;
  CuGreenCtxCreateFn green_ctx_create = nullptr;
  CuGreenCtxDestroyFn green_ctx_destroy = nullptr;
  CuGreenCtxStreamCreateFn green_ctx_stream_create = nullptr;
  CuGraphConditionalHandleCreateFn graph_conditional_handle_create = nullptr;
#endif
};

const DriverApiTable& driver_api() {
  static std::once_flag init_flag;
  static DriverApiTable table;
  std::call_once(init_flag, [] {
    const unsigned int core_ver = 12000U;
    table.get_error_string = resolve_driver_symbol<CuGetErrorStringFn>(
        "cuGetErrorString", core_ver, false);
    table.ctx_get_current = resolve_driver_symbol<CuCtxGetCurrentFn>(
        "cuCtxGetCurrent", core_ver, true);
    table.graph_create = resolve_driver_symbol<CuGraphCreateFn>(
        "cuGraphCreate", core_ver, true);
    table.graph_destroy = resolve_driver_symbol<CuGraphDestroyFn>(
        "cuGraphDestroy", core_ver, true);
    table.graph_add_kernel_node = resolve_driver_symbol<CuGraphAddKernelNodeFn>(
        "cuGraphAddKernelNode", core_ver, true);
    table.graph_add_memcpy_node = resolve_driver_symbol<CuGraphAddMemcpyNodeFn>(
        "cuGraphAddMemcpyNode", core_ver, true);
    table.graph_add_child_graph_node = resolve_driver_symbol<CuGraphAddChildGraphNodeFn>(
        "cuGraphAddChildGraphNode", core_ver, true);
    table.graph_add_dependencies = resolve_driver_symbol<CuGraphAddDependenciesFn>(
        "cuGraphAddDependencies", core_ver, true);
    table.graph_instantiate_with_flags = resolve_driver_symbol<CuGraphInstantiateWithFlagsFn>(
        "cuGraphInstantiateWithFlags", core_ver, true);
    table.graph_exec_destroy = resolve_driver_symbol<CuGraphExecDestroyFn>(
        "cuGraphExecDestroy", core_ver, true);
    table.graph_launch = resolve_driver_symbol<CuGraphLaunchFn>(
        "cuGraphLaunch", core_ver, true);
    table.graph_exec_kernel_set_params = resolve_driver_symbol<CuGraphExecKernelNodeSetParamsFn>(
        "cuGraphExecKernelNodeSetParams", core_ver, true);
    table.graph_exec_memcpy_set_params = resolve_driver_symbol<CuGraphExecMemcpyNodeSetParamsFn>(
        "cuGraphExecMemcpyNodeSetParams", core_ver, true);
    table.stream_destroy = resolve_driver_symbol<CuStreamDestroyFn>(
        "cuStreamDestroy", core_ver, false);
    table.event_create = resolve_driver_symbol<CuEventCreateFn>(
        "cuEventCreate", core_ver, false);
    table.event_destroy = resolve_driver_symbol<CuEventDestroyFn>(
        "cuEventDestroy", core_ver, false);
    table.event_record = resolve_driver_symbol<CuEventRecordFn>(
        "cuEventRecord", core_ver, false);
    table.stream_wait_event = resolve_driver_symbol<CuStreamWaitEventFn>(
        "cuStreamWaitEvent", core_ver, false);

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12040
    const unsigned int gc_ver = 12040U;
    table.device_get = resolve_driver_symbol<CuDeviceGetFn>(
        "cuDeviceGet", core_ver, false);
    table.device_get_dev_resource = resolve_driver_symbol<CuDeviceGetDevResourceFn>(
        "cuDeviceGetDevResource", gc_ver, false);
    table.dev_sm_split_by_count = resolve_driver_symbol<CuDevSmResourceSplitByCountFn>(
        "cuDevSmResourceSplitByCount", gc_ver, false);
    table.dev_resource_generate_desc = resolve_driver_symbol<CuDevResourceGenerateDescFn>(
        "cuDevResourceGenerateDesc", gc_ver, false);
    table.green_ctx_create = resolve_driver_symbol<CuGreenCtxCreateFn>(
        "cuGreenCtxCreate", gc_ver, false);
    table.green_ctx_destroy = resolve_driver_symbol<CuGreenCtxDestroyFn>(
        "cuGreenCtxDestroy", gc_ver, false);
    table.green_ctx_stream_create = resolve_driver_symbol<CuGreenCtxStreamCreateFn>(
        "cuGreenCtxStreamCreate", gc_ver, false);
    table.graph_conditional_handle_create = resolve_driver_symbol<CuGraphConditionalHandleCreateFn>(
        "cuGraphConditionalHandleCreate", gc_ver, false);
#endif
  });
  return table;
}

void check_cu(CUresult result, const char* operation) {
  if (result == CUDA_SUCCESS) return;
  const char* detail = nullptr;
  const auto& api = driver_api();
  if (api.get_error_string) {
    (void)api.get_error_string(result, &detail);
  }
  throw std::runtime_error(
      std::string(operation) + ": " + (detail ? detail : "CUDA driver error"));
}

void check_rt(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string(operation) + ": " + cudaGetErrorString(status));
  }
}

CUDA_MEMCPY3D make_d2d_copy_params(void* dst, const void* src, size_t bytes) {
  CUDA_MEMCPY3D params{};
  params.srcMemoryType = CU_MEMORYTYPE_DEVICE;
  params.srcDevice = reinterpret_cast<CUdeviceptr>(src);
  params.dstMemoryType = CU_MEMORYTYPE_DEVICE;
  params.dstDevice = reinterpret_cast<CUdeviceptr>(dst);
  params.WidthInBytes = bytes;
  params.Height = 1;
  params.Depth = 1;
  return params;
}

#if defined(__linux__)
struct GdrMh {
  uint64_t h;
};
using GdrOpenFn = void* (*)();
using GdrCloseFn = int (*)(void*);
using GdrPinBufferFn = int (*)(void*, uint64_t, size_t, uint64_t, uint64_t, GdrMh*);
using GdrUnpinBufferFn = int (*)(void*, GdrMh);
using GdrMapFn = int (*)(void*, GdrMh, void**, size_t);
using GdrUnmapFn = int (*)(void*, GdrMh, void*, size_t);
#endif

}  // namespace

StatusWordChannel::~StatusWordChannel() { release_nothrow(); }

void StatusWordChannel::initialize(size_t word_count, bool prefer_gdrcopy) {
  release_nothrow();
  if (word_count == 0) return;
  word_count_ = word_count;
  const size_t raw_bytes = word_count * sizeof(uint32_t);

#if defined(__linux__)
  if (prefer_gdrcopy) {
    void* lib = dlopen("libgdrapi.so.2", RTLD_LAZY | RTLD_LOCAL);
    if (lib != nullptr) {
      auto open_fn = reinterpret_cast<GdrOpenFn>(dlsym(lib, "gdr_open"));
      auto close_fn = reinterpret_cast<GdrCloseFn>(dlsym(lib, "gdr_close"));
      auto pin_fn = reinterpret_cast<GdrPinBufferFn>(dlsym(lib, "gdr_pin_buffer"));
      auto unpin_fn = reinterpret_cast<GdrUnpinBufferFn>(dlsym(lib, "gdr_unpin_buffer"));
      auto map_fn = reinterpret_cast<GdrMapFn>(dlsym(lib, "gdr_map"));
      auto unmap_fn = reinterpret_cast<GdrUnmapFn>(dlsym(lib, "gdr_unmap"));
      if (open_fn && close_fn && pin_fn && unpin_fn && map_fn && unmap_fn) {
        const size_t page_bytes = align_up(raw_bytes, 65536U);
        void* handle = open_fn();
        void* dev_ptr = nullptr;
        if (handle && cudaMalloc(&dev_ptr, page_bytes) == cudaSuccess) {
          GdrMh mh{0};
          void* mapped = nullptr;
          if (pin_fn(handle, reinterpret_cast<uint64_t>(dev_ptr), page_bytes, 0, 0, &mh) == 0 &&
              map_fn(handle, mh, &mapped, page_bytes) == 0 && mapped != nullptr) {
            gdr_lib_ = lib;
            gdr_handle_ = handle;
            gdr_dev_alloc_ = dev_ptr;
            gdr_map_ptr_ = mapped;
            gdr_mh_handle_ = mh.h;
            gdr_alloc_bytes_ = page_bytes;
            host_words_ = static_cast<volatile uint32_t*>(mapped);
            device_words_ = static_cast<uint32_t*>(dev_ptr);
            gdrcopy_active_ = true;
            for (size_t i = 0; i < word_count_; ++i) host_words_[i] = 0U;
            return;
          }
          if (mh.h != 0) unpin_fn(handle, mh);
          cudaFree(dev_ptr);
        }
        if (handle) close_fn(handle);
      }
      dlclose(lib);
    }
  }
#else
  (void)prefer_gdrcopy;
#endif

  // Portable pinned mapped host status words (Linux fallback & Windows primary).
  void* host_ptr = nullptr;
  void* dev_ptr = nullptr;
  check_rt(cudaHostAlloc(&host_ptr, raw_bytes, cudaHostAllocMapped),
           "StatusWordChannel cudaHostAlloc");
  const cudaError_t dev_err = cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0);
  if (dev_err != cudaSuccess) {
    cudaFreeHost(host_ptr);
    check_rt(dev_err, "StatusWordChannel cudaHostGetDevicePointer");
  }
  std::memset(host_ptr, 0, raw_bytes);
  host_words_ = static_cast<volatile uint32_t*>(host_ptr);
  device_words_ = static_cast<uint32_t*>(dev_ptr);
  gdrcopy_active_ = false;
}

void StatusWordChannel::release_nothrow() noexcept {
  if (gdrcopy_active_) {
#if defined(__linux__)
    if (gdr_lib_ && gdr_handle_) {
      auto unmap_fn = reinterpret_cast<GdrUnmapFn>(dlsym(gdr_lib_, "gdr_unmap"));
      auto unpin_fn = reinterpret_cast<GdrUnpinBufferFn>(dlsym(gdr_lib_, "gdr_unpin_buffer"));
      auto close_fn = reinterpret_cast<GdrCloseFn>(dlsym(gdr_lib_, "gdr_close"));
      GdrMh mh{gdr_mh_handle_};
      if (unmap_fn && gdr_map_ptr_) unmap_fn(gdr_handle_, mh, gdr_map_ptr_, gdr_alloc_bytes_);
      if (unpin_fn && gdr_mh_handle_ != 0) unpin_fn(gdr_handle_, mh);
      if (close_fn) close_fn(gdr_handle_);
    }
    if (gdr_dev_alloc_) cudaFree(gdr_dev_alloc_);
    if (gdr_lib_) dlclose(gdr_lib_);
#endif
  } else if (host_words_ != nullptr) {
    cudaFreeHost(const_cast<uint32_t*>(host_words_));
  }
  word_count_ = 0;
  gdrcopy_active_ = false;
  host_words_ = nullptr;
  device_words_ = nullptr;
  gdr_lib_ = nullptr;
  gdr_handle_ = nullptr;
  gdr_dev_alloc_ = nullptr;
  gdr_map_ptr_ = nullptr;
  gdr_mh_handle_ = 0;
  gdr_alloc_bytes_ = 0;
}

GraphManager::GraphManager(int32_t device_ordinal, size_t default_alignment)
    : device_ordinal_(device_ordinal), arena_(default_alignment) {}

GraphManager::~GraphManager() { release_nothrow(); }

void GraphManager::initialize_status_channel(size_t word_count, bool prefer_gdrcopy) {
  status_channel_.initialize(word_count, prefer_gdrcopy);
}

bool GraphManager::configure_green_context(unsigned int min_sm_count) {
  if (min_sm_count == 0) return false;
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12040
  const auto& api = driver_api();
  if (!api.device_get || !api.device_get_dev_resource || !api.dev_sm_split_by_count ||
      !api.dev_resource_generate_desc || !api.green_ctx_create ||
      !api.green_ctx_destroy || !api.green_ctx_stream_create) {
    return false;
  }
  CUdevice dev = 0;
  if (api.device_get(&dev, device_ordinal_) != CUDA_SUCCESS) return false;
  CUdevResource input_sm{};
  if (api.device_get_dev_resource(dev, &input_sm, CU_DEV_RESOURCE_TYPE_SM) != CUDA_SUCCESS) {
    return false;
  }
  CUdevResource split_sm{};
  CUdevResource remaining_sm{};
  unsigned int nb_groups = 1;
  if (api.dev_sm_split_by_count(
          &split_sm, &nb_groups, &input_sm, &remaining_sm, 0U, min_sm_count) != CUDA_SUCCESS ||
      nb_groups == 0) {
    return false;
  }
  CUdevResourceDesc desc = nullptr;
  if (api.dev_resource_generate_desc(&desc, &split_sm, 1U) != CUDA_SUCCESS) {
    return false;
  }
  CUgreenCtx ctx = nullptr;
  if (api.green_ctx_create(&ctx, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS) {
    return false;
  }
  CUstream stream = nullptr;
  if (api.green_ctx_stream_create(&stream, ctx, CU_STREAM_NON_BLOCKING, 0) != CUDA_SUCCESS) {
    (void)api.green_ctx_destroy(ctx);
    return false;
  }
  green_ctx_ = ctx;
  green_stream_ = stream;
  green_context_active_ = true;
  return true;
#else
  return false;
#endif
}

bool GraphManager::create_conditional_handle(unsigned int default_value, unsigned int flags) {
  ensure_graph_created();
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12040
  const auto& api = driver_api();
  if (!api.graph_conditional_handle_create) return false;
  const CUcontext ctx = current_context();
  const CUresult res = api.graph_conditional_handle_create(
      &conditional_handle_, graph_, ctx, default_value, flags);
  if (res != CUDA_SUCCESS) return false;
  conditional_active_ = true;
  return true;
#else
  (void)default_value;
  (void)flags;
  return false;
#endif
}

void GraphManager::ensure_graph_created() {
  if (graph_ != nullptr) return;
  check_cu(driver_api().graph_create(&graph_, 0U), "cuGraphCreate");
}

CUcontext GraphManager::current_context() const {
  CUcontext ctx = nullptr;
  check_cu(driver_api().ctx_get_current(&ctx), "cuCtxGetCurrent");
  if (ctx == nullptr) {
    // Trigger runtime primary-context binding if not yet active on this thread.
    check_rt(cudaFree(nullptr), "cudaFree(0) primary context activation");
    check_cu(driver_api().ctx_get_current(&ctx), "cuCtxGetCurrent");
  }
  return ctx;
}

CUgraphNode GraphManager::add_kernel_node(
    const CUDA_KERNEL_NODE_PARAMS& params,
    const std::vector<CUgraphNode>& dependencies) {
  ensure_graph_created();
  CUgraphNode node = nullptr;
  check_cu(
      driver_api().graph_add_kernel_node(
          &node,
          graph_,
          dependencies.empty() ? nullptr : dependencies.data(),
          dependencies.size(),
          &params),
      "cuGraphAddKernelNode");
  kernel_nodes_.push_back(node);
  return node;
}

CUgraphNode GraphManager::add_memcpy_d2d_node(
    void* dst,
    const void* src,
    size_t bytes,
    const std::vector<CUgraphNode>& dependencies) {
  ensure_graph_created();
  const CUDA_MEMCPY3D params = make_d2d_copy_params(dst, src, bytes);
  CUgraphNode node = nullptr;
  check_cu(
      driver_api().graph_add_memcpy_node(
          &node,
          graph_,
          dependencies.empty() ? nullptr : dependencies.data(),
          dependencies.size(),
          &params,
          current_context()),
      "cuGraphAddMemcpyNode");
  memcpy_nodes_.push_back(node);
  return node;
}

CUgraphNode GraphManager::add_child_graph(
    CUgraph child_graph,
    const std::vector<CUgraphNode>& dependencies) {
  ensure_graph_created();
  if (child_graph == nullptr) {
    throw std::invalid_argument("Child CUgraph handle cannot be null");
  }
  CUgraphNode node = nullptr;
  check_cu(
      driver_api().graph_add_child_graph_node(
          &node,
          graph_,
          dependencies.empty() ? nullptr : dependencies.data(),
          dependencies.size(),
          child_graph),
      "cuGraphAddChildGraphNode");
  child_nodes_.push_back(node);
  return node;
}

void GraphManager::add_dependency(CUgraphNode from, CUgraphNode to) {
  ensure_graph_created();
  check_cu(
      driver_api().graph_add_dependencies(graph_, &from, &to, 1U),
      "cuGraphAddDependencies");
}

CUgraphNode GraphManager::capture_and_add_child_graph(
    cudaStream_t capture_stream,
    const std::function<cudaError_t(cudaStream_t)>& work,
    const std::vector<CUgraphNode>& dependencies) {
  if (!work) {
    throw std::invalid_argument("Child graph capture requires a non-empty work callback");
  }
  check_rt(
      cudaStreamBeginCapture(capture_stream, cudaStreamCaptureModeThreadLocal),
      "cudaStreamBeginCapture");
  cudaError_t work_err = cudaSuccess;
  try {
    work_err = work(capture_stream);
  } catch (...) {
    cudaGraph_t discarded = nullptr;
    (void)cudaStreamEndCapture(capture_stream, &discarded);
    if (discarded != nullptr) (void)cudaGraphDestroy(discarded);
    throw;
  }
  cudaGraph_t captured_rt = nullptr;
  const cudaError_t end_err = cudaStreamEndCapture(capture_stream, &captured_rt);
  if (work_err != cudaSuccess) {
    if (captured_rt != nullptr) (void)cudaGraphDestroy(captured_rt);
    check_rt(work_err, "child graph captured work");
  }
  check_rt(end_err, "cudaStreamEndCapture");
  if (captured_rt == nullptr) {
    throw std::runtime_error("cudaStreamEndCapture produced a null child graph");
  }
  try {
    CUgraphNode spliced = add_child_graph(
        reinterpret_cast<CUgraph>(captured_rt), dependencies);
    // cuGraphAddChildGraphNode clones the child graph; release the temporary capture.
    check_rt(cudaGraphDestroy(captured_rt), "cudaGraphDestroy captured child");
    return spliced;
  } catch (...) {
    (void)cudaGraphDestroy(captured_rt);
    throw;
  }
}

void GraphManager::update_kernel_node_params(
    size_t kernel_index, const CUDA_KERNEL_NODE_PARAMS& params) {
  if (graph_exec_ == nullptr) {
    throw std::logic_error("Cannot update kernel params before instantiate()");
  }
  if (kernel_index >= kernel_nodes_.size()) {
    throw std::out_of_range("Kernel node index out of range");
  }
  check_cu(
      driver_api().graph_exec_kernel_set_params(
          graph_exec_, kernel_nodes_[kernel_index], &params),
      "cuGraphExecKernelNodeSetParams");
}

void GraphManager::update_memcpy_d2d_node(
    size_t memcpy_index, void* dst, const void* src, size_t bytes) {
  if (graph_exec_ == nullptr) {
    throw std::logic_error("Cannot update memcpy node before instantiate()");
  }
  if (memcpy_index >= memcpy_nodes_.size()) {
    throw std::out_of_range("Memcpy node index out of range");
  }
  const CUDA_MEMCPY3D params = make_d2d_copy_params(dst, src, bytes);
  check_cu(
      driver_api().graph_exec_memcpy_set_params(
          graph_exec_, memcpy_nodes_[memcpy_index], &params, current_context()),
      "cuGraphExecMemcpyNodeSetParams");
}

void GraphManager::instantiate() {
  ensure_graph_created();
  const auto& api = driver_api();
  if (graph_exec_ != nullptr) {
    check_cu(api.graph_exec_destroy(graph_exec_), "cuGraphExecDestroy");
    graph_exec_ = nullptr;
  }
  check_cu(api.graph_instantiate_with_flags(&graph_exec_, graph_, 0ULL),
           "cuGraphInstantiateWithFlags");
}

void GraphManager::launch_graph(cudaStream_t caller_stream) {
  if (graph_exec_ == nullptr) instantiate();
  check_rt(arena_.upload_dynamic_descriptors(caller_stream),
           "FiveTierArena upload_dynamic_descriptors");
  const auto& api = driver_api();
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12040
  if (green_context_active_ && green_stream_ != nullptr &&
      api.event_create && api.event_destroy && api.event_record && api.stream_wait_event) {
    CUevent entry_evt = nullptr;
    CUevent exit_evt = nullptr;
    check_cu(api.event_create(&entry_evt, CU_EVENT_DISABLE_TIMING), "cuEventCreate entry");
    const CUresult exit_create = api.event_create(&exit_evt, CU_EVENT_DISABLE_TIMING);
    if (exit_create != CUDA_SUCCESS) {
      (void)api.event_destroy(entry_evt);
      check_cu(exit_create, "cuEventCreate exit");
    }
    try {
      const CUstream caller_cu = reinterpret_cast<CUstream>(caller_stream);
      check_cu(api.event_record(entry_evt, caller_cu), "cuEventRecord entry");
      check_cu(api.stream_wait_event(green_stream_, entry_evt, 0U), "cuStreamWaitEvent entry");
      check_cu(api.graph_launch(graph_exec_, green_stream_), "cuGraphLaunch green");
      check_cu(api.event_record(exit_evt, green_stream_), "cuEventRecord exit");
      check_cu(api.stream_wait_event(caller_cu, exit_evt, 0U), "cuStreamWaitEvent exit");
    } catch (...) {
      (void)api.event_destroy(entry_evt);
      (void)api.event_destroy(exit_evt);
      throw;
    }
    (void)api.event_destroy(entry_evt);
    (void)api.event_destroy(exit_evt);
  } else {
    check_cu(api.graph_launch(graph_exec_, reinterpret_cast<CUstream>(caller_stream)),
             "cuGraphLaunch");
  }
#else
  check_cu(api.graph_launch(graph_exec_, reinterpret_cast<CUstream>(caller_stream)),
           "cuGraphLaunch");
#endif
  ++replay_count_;
  if (status_channel_.host_pointer() != nullptr && status_channel_.word_count() > 0) {
    status_channel_.host_pointer()[0] = static_cast<uint32_t>(replay_count_);
  }
}

void GraphManager::execute_stream_stage(
    cudaStream_t caller_stream, void* dst, const void* src, size_t bytes) {
  check_rt(arena_.upload_dynamic_descriptors(caller_stream),
           "FiveTierArena stream dynamic upload");
  if (bytes > 0) {
    check_rt(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, caller_stream),
             "GraphManager stream stage memcpy");
  }
}

void GraphManager::release_nothrow() noexcept {
  int previous = -1;
  const bool have_prev = (cudaGetDevice(&previous) == cudaSuccess);
  if (have_prev && previous != device_ordinal_) {
    (void)cudaSetDevice(device_ordinal_);
  }
  try {
    const auto& api = driver_api();
    if (graph_exec_ != nullptr) {
      if (api.graph_exec_destroy(graph_exec_) != CUDA_SUCCESS) {
        phx::cuda::set_cleanup_error("cuGraphExecDestroy");
      }
      graph_exec_ = nullptr;
    }
    if (graph_ != nullptr) {
      if (api.graph_destroy(graph_) != CUDA_SUCCESS) {
        phx::cuda::set_cleanup_error("cuGraphDestroy");
      }
      graph_ = nullptr;
    }
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12040
    if (green_stream_ != nullptr) {
      if (api.stream_destroy) (void)api.stream_destroy(green_stream_);
      green_stream_ = nullptr;
    }
    if (green_ctx_ != nullptr) {
      if (api.green_ctx_destroy) (void)api.green_ctx_destroy(green_ctx_);
      green_ctx_ = nullptr;
    }
#endif
  } catch (...) {
    phx::cuda::set_cleanup_error("GraphManager driver teardown");
  }
  kernel_nodes_.clear();
  memcpy_nodes_.clear();
  child_nodes_.clear();
  green_context_active_ = false;
  conditional_active_ = false;
  status_channel_.release_nothrow();
  arena_.release_nothrow();
  if (have_prev && previous != device_ordinal_) {
    (void)cudaSetDevice(previous);
  }
}

}  // namespace phx::cuda::graph_pipeline
