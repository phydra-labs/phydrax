//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Canonical registry of CPU XLA FFI handlers exported by phydrax_compute.
// Handlers are stored in deterministic alphabetical order by target name.
#pragma once

#include <cstdint>

namespace phx::compute {

struct FfiHandlerEntry {
  const char* name;
  void* handler;
};

int32_t has_xla_ffi() noexcept;
int64_t ffi_handler_count() noexcept;
const char* ffi_handler_name(int64_t index) noexcept;
void* ffi_handler_ptr(int64_t index) noexcept;

// Register one CPU XLA FFI handler into the process-wide table.
// Safe to invoke from static initializers in Layer 4 (phx_compute_ffi_objects).
// Returns false if arguments are invalid or the static table is full.
bool register_ffi_handler(const char* name, void* handler) noexcept;

struct FfiHandlerRegistrar final {
  FfiHandlerRegistrar(const char* name, void* handler) noexcept {
    (void)register_ffi_handler(name, handler);
  }
};

}  // namespace phx::compute
