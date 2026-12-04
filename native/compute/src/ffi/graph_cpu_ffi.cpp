//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Layer 4 (CPU XLA FFI): Stateless CPU XLA FFI handler
// `phydrax_cpu_shortest_path_field_f64` wrapping `phx_compute_shortest_path_field`.
#include <cstddef>
#include <cstdint>
#include <vector>

#include "ffi/compute_ffi_registry.hpp"
#include "phx_compute_base.h"
#include "phx_graph_tda_csr.h"

#if defined(PHX_COMPUTE_HAS_XLA_FFI) && PHX_COMPUTE_HAS_XLA_FFI
#include <xla/ffi/api/ffi.h>

namespace {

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

  std::vector<uint8_t> valid_u8(num_edges);
  const bool* valid_ptr = edge_valid.typed_data();
  for (std::size_t i = 0; i < num_edges; ++i) {
    valid_u8[i] = valid_ptr[i] ? 1u : 0u;
  }

  const int32_t status = phx_compute_shortest_path_field(
      static_cast<int64_t>(num_vertices), static_cast<int64_t>(num_edges),
      static_cast<int64_t>(num_sources), costs.typed_data(), sources.typed_data(),
      offsets.typed_data(), edge_sources.typed_data(), edge_targets.typed_data(),
      valid_u8.empty() ? nullptr : valid_u8.data(), out_distance->typed_data(),
      out_predecessor->typed_data(), out_hops->typed_data(), out_order->typed_data(),
      out_root->typed_data(), out_sweeps->typed_data(), out_work->typed_data());

  if (status != PHX_COMPUTE_OK) {
    return xla::ffi::Error::InvalidArgument(
        "phydrax_cpu_shortest_path_field_f64: native shortest-path kernel failed.");
  }
  return xla::ffi::Error::Success();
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
