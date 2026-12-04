//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Layer 4 (CPU XLA FFI): Stateless CPU XLA FFI handler
// `phydrax_cpu_shortest_path_field_f64` wrapping `phx_compute_shortest_path_field`.
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <new>
#include <string>

#include "ffi/compute_ffi_registry.hpp"
#include "phx_compute_base.h"
#include "phx_graph_tda_csr.h"

#if defined(PHX_COMPUTE_HAS_XLA_FFI) && PHX_COMPUTE_HAS_XLA_FFI
#include <xla/ffi/api/ffi.h>

namespace {

static_assert(sizeof(bool) == sizeof(uint8_t),
              "XLA FFI PRED buffers must match uint8_t element width.");

xla::ffi::Error map_compute_status(int32_t status) {
  switch (status) {
    case PHX_COMPUTE_OK:
      return xla::ffi::Error::Success();
    case PHX_COMPUTE_INVALID_ARGUMENT:
    case PHX_COMPUTE_NONFINITE_INPUT:
    case PHX_COMPUTE_DEGENERATE_INPUT:
    case PHX_COMPUTE_INVALID_INPUT:
      return xla::ffi::Error::InvalidArgument(
          "phydrax_cpu_shortest_path_field_f64: invalid native shortest-path input (status " +
          std::to_string(status) + ").");
    case PHX_COMPUTE_RANGE_ERROR:
    case PHX_COMPUTE_INDEX_RANGE_ERROR:
      return xla::ffi::Error(
          xla::ffi::ErrorCode::kOutOfRange,
          "phydrax_cpu_shortest_path_field_f64: input value or index out of range (status " +
              std::to_string(status) + ").");
    case PHX_COMPUTE_ALLOCATION_FAILURE:
    case PHX_COMPUTE_CAPACITY_EXCEEDED:
      return xla::ffi::Error(
          xla::ffi::ErrorCode::kResourceExhausted,
          "phydrax_cpu_shortest_path_field_f64: native resource or allocation limit exceeded "
          "(status " +
              std::to_string(status) + ").");
    case PHX_COMPUTE_TIMEOUT:
      return xla::ffi::Error(xla::ffi::ErrorCode::kDeadlineExceeded,
                             "phydrax_cpu_shortest_path_field_f64: native kernel timed out.");
    case PHX_COMPUTE_NOT_INITIALIZED:
    case PHX_COMPUTE_UNRESOLVED:
      return xla::ffi::Error(
          xla::ffi::ErrorCode::kFailedPrecondition,
          "phydrax_cpu_shortest_path_field_f64: native precondition failed (status " +
              std::to_string(status) + ").");
    default:
      return xla::ffi::Error::Internal(
          "phydrax_cpu_shortest_path_field_f64: native shortest-path kernel failed (status " +
          std::to_string(status) + ").");
  }
}

xla::ffi::Error shortest_path_field_f64_handler(
    xla::ffi::BufferR1<xla::ffi::F64> costs, xla::ffi::BufferR1<xla::ffi::S32> sources,
    xla::ffi::BufferR1<xla::ffi::F64> offsets, xla::ffi::BufferR1<xla::ffi::S32> edge_sources,
    xla::ffi::BufferR1<xla::ffi::S32> edge_targets, xla::ffi::BufferR1<xla::ffi::PRED> edge_valid,
    xla::ffi::ResultBufferR1<xla::ffi::F64> out_distance,
    xla::ffi::ResultBufferR1<xla::ffi::S32> out_predecessor,
    xla::ffi::ResultBufferR1<xla::ffi::S32> out_hops,
    xla::ffi::ResultBufferR1<xla::ffi::S32> out_order,
    xla::ffi::ResultBufferR1<xla::ffi::S32> out_root,
    xla::ffi::ResultBufferR0<xla::ffi::S32> out_sweeps,
    xla::ffi::ResultBufferR0<xla::ffi::S64> out_work) {
  try {
    const std::size_t num_vertices = out_distance->element_count();
    const std::size_t num_edges = costs.element_count();
    const std::size_t num_sources = sources.element_count();

    if (offsets.element_count() != num_sources || edge_sources.element_count() != num_edges ||
        edge_targets.element_count() != num_edges || edge_valid.element_count() != num_edges) {
      return xla::ffi::Error::InvalidArgument(
          "phydrax_cpu_shortest_path_field_f64: input buffer lengths are inconsistent.");
    }
    if (out_predecessor->element_count() != num_vertices ||
        out_hops->element_count() != num_vertices || out_order->element_count() != num_vertices ||
        out_root->element_count() != num_vertices) {
      return xla::ffi::Error::InvalidArgument(
          "phydrax_cpu_shortest_path_field_f64: output buffer lengths must match vertex count.");
    }
    constexpr auto kMaxI64 = static_cast<std::size_t>(std::numeric_limits<int64_t>::max());
    if (num_vertices > kMaxI64 || num_edges > kMaxI64 || num_sources > kMaxI64) {
      return xla::ffi::Error(xla::ffi::ErrorCode::kOutOfRange,
                             "phydrax_cpu_shortest_path_field_f64: buffer extent exceeds int64.");
    }

    const double* costs_ptr = num_edges > 0 ? costs.typed_data() : nullptr;
    const int32_t* edge_sources_ptr = num_edges > 0 ? edge_sources.typed_data() : nullptr;
    const int32_t* edge_targets_ptr = num_edges > 0 ? edge_targets.typed_data() : nullptr;
    const uint8_t* valid_u8_ptr =
        num_edges > 0 ? reinterpret_cast<const uint8_t*>(edge_valid.typed_data()) : nullptr;

    const int32_t status = phx_compute_shortest_path_field(
        static_cast<int64_t>(num_vertices), static_cast<int64_t>(num_edges),
        static_cast<int64_t>(num_sources), costs_ptr,
        num_sources > 0 ? sources.typed_data() : nullptr,
        num_sources > 0 ? offsets.typed_data() : nullptr, edge_sources_ptr, edge_targets_ptr,
        valid_u8_ptr, num_vertices > 0 ? out_distance->typed_data() : nullptr,
        num_vertices > 0 ? out_predecessor->typed_data() : nullptr,
        num_vertices > 0 ? out_hops->typed_data() : nullptr,
        num_vertices > 0 ? out_order->typed_data() : nullptr,
        num_vertices > 0 ? out_root->typed_data() : nullptr, out_sweeps->typed_data(),
        out_work->typed_data());

    return map_compute_status(status);
  } catch (const std::bad_alloc&) {
    return xla::ffi::Error(xla::ffi::ErrorCode::kResourceExhausted,
                           "phydrax_cpu_shortest_path_field_f64: native allocation failure.");
  } catch (const std::exception& exc) {
    return xla::ffi::Error::Internal(std::string("phydrax_cpu_shortest_path_field_f64: ") +
                                     exc.what());
  } catch (...) {
    return xla::ffi::Error::Internal(
        "phydrax_cpu_shortest_path_field_f64: unexpected native error.");
  }
}

}  // namespace

extern "C" {
PHX_COMPUTE_API XLA_FFI_Error* phydrax_cpu_shortest_path_field_f64(XLA_FFI_CallFrame* call_frame);

XLA_FFI_DEFINE_HANDLER_SYMBOL(phydrax_cpu_shortest_path_field_f64, shortest_path_field_f64_handler,
                              xla::ffi::Ffi::Bind()
                                  .Arg<xla::ffi::BufferR1<xla::ffi::F64>>()
                                  .Arg<xla::ffi::BufferR1<xla::ffi::S32>>()
                                  .Arg<xla::ffi::BufferR1<xla::ffi::F64>>()
                                  .Arg<xla::ffi::BufferR1<xla::ffi::S32>>()
                                  .Arg<xla::ffi::BufferR1<xla::ffi::S32>>()
                                  .Arg<xla::ffi::BufferR1<xla::ffi::PRED>>()
                                  .Ret<xla::ffi::BufferR1<xla::ffi::F64>>()
                                  .Ret<xla::ffi::BufferR1<xla::ffi::S32>>()
                                  .Ret<xla::ffi::BufferR1<xla::ffi::S32>>()
                                  .Ret<xla::ffi::BufferR1<xla::ffi::S32>>()
                                  .Ret<xla::ffi::BufferR1<xla::ffi::S32>>()
                                  .Ret<xla::ffi::BufferR0<xla::ffi::S32>>()
                                  .Ret<xla::ffi::BufferR0<xla::ffi::S64>>());
}

namespace {

const phx::compute::FfiHandlerRegistrar kRegisterShortestPathFieldF64{
    "phydrax_cpu_shortest_path_field_f64",
    reinterpret_cast<void*>(&phydrax_cpu_shortest_path_field_f64),
};

}  // namespace
#endif
