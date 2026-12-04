//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Layer 0 C ABI: library identity, deterministic IEEE-754 floating-point
// self-test, BLAS/LAPACK dispatch registration, FFI discovery, and parallel
// chunk execution.
#include <bit>
#include <cstdint>
#include <limits>

#include "base/blas_dispatch.hpp"
#include "base/capi_guard.hpp"
#include "base/parallel.hpp"
#include "base/threefry.hpp"
#include "ffi/compute_ffi_registry.hpp"
#include "phx_compute_base.h"

#ifndef PHX_COMPUTE_VERSION
#error "PHX_COMPUTE_VERSION must be defined by the build."
#endif
#ifndef PHX_COMPUTE_BUILD_HASH
#error "PHX_COMPUTE_BUILD_HASH must be defined by the build."
#endif
#if !defined(PHX_COMPUTE_FP_CONTRACT_OFF) || !PHX_COMPUTE_FP_CONTRACT_OFF
#error "PHX_COMPUTE_FP_CONTRACT_OFF must be enabled by the build."
#endif

namespace {

int32_t run_fp_and_prng_self_test() noexcept {
  // Operands are volatile so checks exercise this thread's live binary64
  // hardware/code generation and are never constant-folded.
  volatile double one = 1.0;
  volatile double half_ulp = 0x1p-53;
  volatile double above_half_ulp = 0x1.8p-53;
  volatile double above_one = 0x1.00000004p+0;
  volatile double below_one = 0x1.fffffff8p-1;
  volatile double smallest_normal = 0x1p-1022;
  volatile double half = 0.5;

  // Check 1: round-to-nearest, ties-to-even in IEEE-754 binary64.
  const double tie = one + half_ulp;
  const double up = one + above_half_ulp;
  const double down = -one - above_half_ulp;
  if (std::bit_cast<std::uint64_t>(tie) != std::bit_cast<std::uint64_t>(1.0) ||
      std::bit_cast<std::uint64_t>(up) != std::bit_cast<std::uint64_t>(0x1.0000000000001p+0) ||
      std::bit_cast<std::uint64_t>(down) != std::bit_cast<std::uint64_t>(-0x1.0000000000001p+0)) {
    return 1;
  }

  // Check 2: no FMA contraction of a * b + c.
  const double product_difference = above_one * below_one - one;
  if (product_difference != 0.0) {
    return 2;
  }
  volatile double horner_a = 0x1.5555555555555p-3;
  volatile double horner_r = 0x1.25fd6058ff452p-2;
  const double horner = horner_a * horner_r + half;
  if (std::bit_cast<std::uint64_t>(horner) != 0x3fe187fc8076a9b2ULL) {
    return 2;
  }

  // Check 3: gradual underflow (no FTZ and no DAZ).
  volatile double least_subnormal = 0x1p-1074;
  const double subnormal = smallest_normal * half;
  const double doubled_sub = least_subnormal + least_subnormal;
  if (std::bit_cast<std::uint64_t>(subnormal) != std::bit_cast<std::uint64_t>(0x1p-1023) ||
      std::bit_cast<std::uint64_t>(subnormal + subnormal) !=
          std::bit_cast<std::uint64_t>(0x1p-1022) ||
      std::bit_cast<std::uint64_t>(doubled_sub) != std::bit_cast<std::uint64_t>(0x1p-1073)) {
    return 3;
  }

  // Check 4: JAX-compatible Threefry2x32 reference vector.
  const phx::compute::ThreefryKey key = phx::compute::threefry_key(42ULL);
  const phx::compute::ThreefryKey folded = phx::compute::fold_in(key, 7u);
  if (folded.k0 != 2547012911u || folded.k1 != 1371500959u) {
    return 4;
  }
  if (std::bit_cast<std::uint64_t>(phx::compute::uniform_f64(key, 0u)) != 0x3fdb4f8123c40884ULL) {
    return 4;
  }
  return 0;
}

}  // namespace

extern "C" {

const char* phx_compute_version(void) { return PHX_COMPUTE_VERSION; }

const char* phx_compute_build_hash(void) { return PHX_COMPUTE_BUILD_HASH; }

int32_t phx_compute_self_test(int32_t* failed_check) {
  if (failed_check == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  *failed_check = 0;
  const int32_t failure = run_fp_and_prng_self_test();
  *failed_check = failure;
  return failure == 0 ? PHX_COMPUTE_OK : PHX_COMPUTE_INTERNAL_ERROR;
}

int32_t phx_compute_has_xla_ffi(void) { return phx::compute::has_xla_ffi(); }

int64_t phx_compute_ffi_handler_count(void) { return phx::compute::ffi_handler_count(); }

const char* phx_compute_ffi_handler_name(int64_t index) {
  return phx::compute::ffi_handler_name(index);
}

void* phx_compute_ffi_handler_ptr(int64_t index) { return phx::compute::ffi_handler_ptr(index); }

int32_t phx_compute_register_blas_table(const phx_blas_table* table) {
  return phx::compute::guarded(
      [&]() -> int32_t { return phx::compute::register_blas_table(table); });
}

int32_t phx_compute_blas_registered(void) { return phx::compute::blas_registered() ? 1 : 0; }

int32_t phx_compute_parallel_for(int64_t count, int64_t chunk_size, int32_t parallelism,
                                 phx_compute_parallel_chunk_callback callback, void* context) {
  return phx::compute::guarded([&]() -> int32_t {
    if (count < 0 || chunk_size <= 0 || parallelism <= 0 || callback == nullptr ||
        static_cast<std::uint64_t>(count) > std::numeric_limits<std::size_t>::max() ||
        static_cast<std::uint64_t>(chunk_size) > std::numeric_limits<std::size_t>::max()) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    const phx::compute::ParallelRequest request{static_cast<std::size_t>(chunk_size),
                                                static_cast<uint32_t>(parallelism)};
    return phx::compute::parallel_for(
        static_cast<std::size_t>(count), request,
        [callback, context](std::size_t begin, std::size_t end,
                            phx::compute::ChunkContext& chunk) -> int32_t {
          return callback(context, static_cast<int64_t>(begin), static_cast<int64_t>(end),
                          static_cast<int64_t>(chunk.chunk_index));
        });
  });
}

}  // extern "C"
