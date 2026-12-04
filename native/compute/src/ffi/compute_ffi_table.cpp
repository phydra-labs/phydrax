//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// CPU XLA FFI handler table. Compiles both with and without
// PHX_COMPUTE_ENABLE_XLA_FFI; when enabled, exports the smoke handler
// `phydrax_cpu_compute_ping_f64` so Python/JAX end-to-end CPU FFI dispatch can
// be verified at Layer 0.
#include "ffi/compute_ffi_registry.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>

#include "phx_compute_base.h"

#if defined(PHX_COMPUTE_HAS_XLA_FFI) && PHX_COMPUTE_HAS_XLA_FFI
#include <xla/ffi/api/ffi.h>

namespace {

xla::ffi::Error compute_ping_f64(xla::ffi::BufferR1<xla::ffi::F64> input,
                                 xla::ffi::ResultBufferR1<xla::ffi::F64> output) {
  const std::size_t count = input.element_count();
  if (output->element_count() != count) {
    return xla::ffi::Error::InvalidArgument(
        "phydrax_cpu_compute_ping_f64: input and output element counts must match.");
  }
  const double* src = input.typed_data();
  double* dst = output->typed_data();
  for (std::size_t i = 0; i < count; ++i) {
    dst[i] = src[i] + 1.0;
  }
  return xla::ffi::Error::Success();
}

}  // namespace

extern "C" {
PHX_COMPUTE_API XLA_FFI_Error* phydrax_cpu_compute_ping_f64(XLA_FFI_CallFrame* call_frame);

XLA_FFI_DEFINE_HANDLER_SYMBOL(phydrax_cpu_compute_ping_f64, compute_ping_f64,
                              xla::ffi::Ffi::Bind()
                                  .Arg<xla::ffi::BufferR1<xla::ffi::F64>>()
                                  .Ret<xla::ffi::BufferR1<xla::ffi::F64>>());
}
#endif

namespace phx::compute {
namespace {

struct FfiRegistry {
  static constexpr std::size_t kMaxHandlers = 256;
  std::mutex mutex;
  std::array<FfiHandlerEntry, kMaxHandlers> entries{};
  std::size_t count = 0;

  FfiRegistry() noexcept {
#if defined(PHX_COMPUTE_HAS_XLA_FFI) && PHX_COMPUTE_HAS_XLA_FFI
    entries[0] = FfiHandlerEntry{
        "phydrax_cpu_compute_ping_f64",
        reinterpret_cast<void*>(&phydrax_cpu_compute_ping_f64),
    };
    count = 1;
#endif
  }
};

FfiRegistry& ffi_registry() noexcept {
  static FfiRegistry instance;
  return instance;
}

}  // namespace

bool register_ffi_handler(const char* name, void* handler) noexcept {
  if (name == nullptr || name[0] == '\0' || handler == nullptr) {
    return false;
  }
  FfiRegistry& reg = ffi_registry();
  const std::lock_guard lock(reg.mutex);
  for (std::size_t i = 0; i < reg.count; ++i) {
    if (std::strcmp(reg.entries[i].name, name) == 0) {
      reg.entries[i].handler = handler;
      return true;
    }
  }
  if (reg.count >= FfiRegistry::kMaxHandlers) {
    return false;
  }
  reg.entries[reg.count] = FfiHandlerEntry{name, handler};
  ++reg.count;
  std::sort(reg.entries.begin(), reg.entries.begin() + static_cast<std::ptrdiff_t>(reg.count),
            [](const FfiHandlerEntry& a, const FfiHandlerEntry& b) {
              return std::strcmp(a.name, b.name) < 0;
            });
  return true;
}

int32_t has_xla_ffi() noexcept {
#if defined(PHX_COMPUTE_HAS_XLA_FFI) && PHX_COMPUTE_HAS_XLA_FFI
  return 1;
#else
  return 0;
#endif
}

int64_t ffi_handler_count() noexcept {
  FfiRegistry& reg = ffi_registry();
  const std::lock_guard lock(reg.mutex);
  return static_cast<int64_t>(reg.count);
}

const char* ffi_handler_name(int64_t index) noexcept {
  if (index < 0) return nullptr;
  FfiRegistry& reg = ffi_registry();
  const std::lock_guard lock(reg.mutex);
  const auto idx = static_cast<std::size_t>(index);
  if (idx >= reg.count) return nullptr;
  return reg.entries[idx].name;
}

void* ffi_handler_ptr(int64_t index) noexcept {
  if (index < 0) return nullptr;
  FfiRegistry& reg = ffi_registry();
  const std::lock_guard lock(reg.mutex);
  const auto idx = static_cast<std::size_t>(index);
  if (idx >= reg.count) return nullptr;
  return reg.entries[idx].handler;
}

}  // namespace phx::compute
