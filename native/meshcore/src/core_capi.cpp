//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Layer 0 C ABI: library identity, parallel dispatch, and batched exact predicates.
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>

#include "capi_guard.hpp"
#include "floating_point_mode.hpp"
#include "parallel.hpp"
#include "phx_geom_base.h"
#include "predicates.hpp"

#ifndef PHX_MC_VERSION
#error "PHX_MC_VERSION must be defined by the build."
#endif
#ifndef PHX_MC_BUILD_HASH
#error "PHX_MC_BUILD_HASH must be defined by the build."
#endif

namespace {

using phx::mc::addressable;
using phx::mc::coordinate_in_domain;
using phx::mc::GradualNearestScope;
using phx::mc::guarded;

int32_t validate_coordinates(int64_t count, int width, const double* const* arrays, int arity) {
  for (int k = 0; k < arity; ++k) {
    for (int64_t index = 0; index < count * width; ++index) {
      if (!std::isfinite(arrays[k][index])) {
        return PHX_MC_NONFINITE_INPUT;
      }
    }
  }
  for (int k = 0; k < arity; ++k) {
    for (int64_t index = 0; index < count * width; ++index) {
      if (!coordinate_in_domain(arrays[k][index])) {
        return PHX_MC_RANGE_ERROR;
      }
    }
  }
  return PHX_MC_OK;
}

// Rejects a negative or unaddressable count before any `count * width` offset.
int32_t validate_batch(int64_t count, int width, const double* const* arrays, int arity,
                       const void* output) {
  if (count < 0 || output == nullptr || !addressable(count, width, sizeof(double))) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  for (int k = 0; k < arity; ++k) {
    if (count > 0 && arrays[k] == nullptr) {
      return PHX_MC_INVALID_ARGUMENT;
    }
  }
  return validate_coordinates(count, width, arrays, arity);
}

int32_t validate_ids(int64_t count, int arity, const int64_t* ids) {
  if ((count > 0 && ids == nullptr) || !addressable(count, arity, sizeof(int64_t))) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  for (int64_t row = 0; row < count; ++row) {
    const int64_t* r = ids + row * arity;
    for (int i = 0; i < arity; ++i) {
      for (int j = i + 1; j < arity; ++j) {
        if (r[i] == r[j]) {
          return PHX_MC_INVALID_INPUT;
        }
      }
    }
  }
  return PHX_MC_OK;
}

}  // namespace

extern "C" {

const char* phx_mc_version(void) { return PHX_MC_VERSION; }

const char* phx_mc_build_hash(void) { return PHX_MC_BUILD_HASH; }

void phx_mc_exact_domain(int32_t* min_exponent, int32_t* max_exponent) {
  if (min_exponent != nullptr) {
    *min_exponent = phx::mc::kCoordinateMinExponent;
  }
  if (max_exponent != nullptr) {
    *max_exponent = phx::mc::kCoordinateMaxExponent;
  }
}

int32_t phx_mc_parallel_for(int64_t count, int64_t chunk_size, int32_t parallelism,
                            phx_mc_parallel_chunk_callback callback, void* context) {
  return guarded([&]() -> int32_t {
    if (count < 0 || chunk_size <= 0 || parallelism <= 0 || callback == nullptr ||
        static_cast<uint64_t>(count) > std::numeric_limits<std::size_t>::max() ||
        static_cast<uint64_t>(chunk_size) > std::numeric_limits<std::size_t>::max()) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const phx::mc::ParallelRequest request{static_cast<std::size_t>(chunk_size),
                                           static_cast<uint32_t>(parallelism)};
    return phx::mc::parallel_for(static_cast<std::size_t>(count), request,
                                 [callback, context](std::size_t begin, std::size_t end,
                                                     phx::mc::ChunkContext& chunk) -> int32_t {
                                   return callback(context, static_cast<int64_t>(begin),
                                                   static_cast<int64_t>(end),
                                                   static_cast<int64_t>(chunk.chunk_index));
                                 });
  });
}

int32_t phx_mc_orient2d(int64_t count, const double* a, const double* b, const double* c,
                        int8_t* signs) {
  return guarded([&]() -> int32_t {
    const GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    const double* arrays[3] = {a, b, c};
    const int32_t status = validate_batch(count, 2, arrays, 3, signs);
    if (status != PHX_MC_OK) {
      return status;
    }
    for (int64_t i = 0; i < count; ++i) {
      signs[i] = static_cast<int8_t>(phx::mc::orient2d(a + 2 * i, b + 2 * i, c + 2 * i));
    }
    return PHX_MC_OK;
  });
}

int32_t phx_mc_orient3d(int64_t count, const double* a, const double* b, const double* c,
                        const double* d, int8_t* signs) {
  return guarded([&]() -> int32_t {
    const GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    const double* arrays[4] = {a, b, c, d};
    const int32_t status = validate_batch(count, 3, arrays, 4, signs);
    if (status != PHX_MC_OK) {
      return status;
    }
    for (int64_t i = 0; i < count; ++i) {
      signs[i] = static_cast<int8_t>(phx::mc::orient3d(a + 3 * i, b + 3 * i, c + 3 * i, d + 3 * i));
    }
    return PHX_MC_OK;
  });
}

int32_t phx_mc_tetrahedra_positive_orientation(int64_t point_count, const double* points,
                                               int64_t cell_count, const int32_t* cells,
                                               int32_t parallelism, int8_t* positive) {
  return guarded([&]() -> int32_t {
    if (point_count <= 0 || cell_count <= 0 || parallelism < 1 || points == nullptr ||
        cells == nullptr || positive == nullptr || !addressable(point_count, 3, sizeof(double)) ||
        !addressable(cell_count, 4, sizeof(int32_t))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    for (int64_t at = 0; at < 4 * cell_count; ++at) {
      if (cells[at] < 0 || cells[at] >= point_count) return PHX_MC_INVALID_INPUT;
    }
    for (int64_t at = 0; at < 3 * point_count; ++at) {
      if (!coordinate_in_domain(points[at])) {
        *positive = 0;
        return PHX_MC_OK;
      }
    }
    const auto range_positive = [&](std::size_t begin, std::size_t end) {
      for (std::size_t row = begin; row < end; ++row) {
        const int32_t* vertex = cells + 4 * row;
        const auto point = [&](int corner) {
          return points + 3 * static_cast<std::size_t>(vertex[corner]);
        };
        if (phx::mc::orient3d(point(0), point(1), point(2), point(3)) != 1) return false;
      }
      return true;
    };
    const auto count = static_cast<std::size_t>(cell_count);
    constexpr std::size_t block = 1024;
    if (parallelism == 1 || count <= block) {
      *positive = range_positive(0, count) ? 1 : 0;
      return PHX_MC_OK;
    }
    std::atomic<bool> all_positive{true};
    const int32_t status = phx::mc::parallel_for(
        count, phx::mc::ParallelRequest{block, static_cast<uint32_t>(parallelism)},
        [&](std::size_t begin, std::size_t end, phx::mc::ChunkContext&) -> int32_t {
          const GradualNearestScope worker_mode;
          if (!worker_mode.established()) return PHX_MC_INTERNAL_ERROR;
          if (!range_positive(begin, end)) {
            all_positive.store(false, std::memory_order_relaxed);
          }
          return PHX_MC_OK;
        });
    if (status != PHX_MC_OK) return status;
    *positive = all_positive.load(std::memory_order_relaxed) ? 1 : 0;
    return PHX_MC_OK;
  });
}

int32_t phx_mc_incircle(int64_t count, const double* a, const double* b, const double* c,
                        const double* d, int8_t* signs) {
  return guarded([&]() -> int32_t {
    const GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    const double* arrays[4] = {a, b, c, d};
    const int32_t status = validate_batch(count, 2, arrays, 4, signs);
    if (status != PHX_MC_OK) {
      return status;
    }
    for (int64_t i = 0; i < count; ++i) {
      signs[i] = static_cast<int8_t>(phx::mc::incircle(a + 2 * i, b + 2 * i, c + 2 * i, d + 2 * i));
    }
    return PHX_MC_OK;
  });
}

int32_t phx_mc_insphere(int64_t count, const double* a, const double* b, const double* c,
                        const double* d, const double* e, int8_t* signs) {
  return guarded([&]() -> int32_t {
    const GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    const double* arrays[5] = {a, b, c, d, e};
    const int32_t status = validate_batch(count, 3, arrays, 5, signs);
    if (status != PHX_MC_OK) {
      return status;
    }
    for (int64_t i = 0; i < count; ++i) {
      signs[i] = static_cast<int8_t>(
          phx::mc::insphere(a + 3 * i, b + 3 * i, c + 3 * i, d + 3 * i, e + 3 * i));
    }
    return PHX_MC_OK;
  });
}

int32_t phx_mc_orient2d_sos(int64_t count, const double* a, const double* b, const double* c,
                            const int64_t* ids, int8_t* signs) {
  return guarded([&]() -> int32_t {
    const GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    const double* arrays[3] = {a, b, c};
    int32_t status = validate_batch(count, 2, arrays, 3, signs);
    if (status == PHX_MC_OK) {
      status = validate_ids(count, 3, ids);
    }
    if (status != PHX_MC_OK) {
      return status;
    }
    for (int64_t i = 0; i < count; ++i) {
      const int64_t* r = ids + 3 * i;
      signs[i] = static_cast<int8_t>(
          phx::mc::orient2d_sos(a + 2 * i, b + 2 * i, c + 2 * i, r[0], r[1], r[2]));
    }
    return PHX_MC_OK;
  });
}

int32_t phx_mc_orient3d_sos(int64_t count, const double* a, const double* b, const double* c,
                            const double* d, const int64_t* ids, int8_t* signs) {
  return guarded([&]() -> int32_t {
    const GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    const double* arrays[4] = {a, b, c, d};
    int32_t status = validate_batch(count, 3, arrays, 4, signs);
    if (status == PHX_MC_OK) {
      status = validate_ids(count, 4, ids);
    }
    if (status != PHX_MC_OK) {
      return status;
    }
    for (int64_t i = 0; i < count; ++i) {
      const int64_t* r = ids + 4 * i;
      signs[i] = static_cast<int8_t>(phx::mc::orient3d_sos(a + 3 * i, b + 3 * i, c + 3 * i,
                                                           d + 3 * i, r[0], r[1], r[2], r[3]));
    }
    return PHX_MC_OK;
  });
}

int32_t phx_mc_incircle_sos(int64_t count, const double* a, const double* b, const double* c,
                            const double* d, const int64_t* ids, int8_t* signs) {
  return guarded([&]() -> int32_t {
    const GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    const double* arrays[4] = {a, b, c, d};
    int32_t status = validate_batch(count, 2, arrays, 4, signs);
    if (status == PHX_MC_OK) {
      status = validate_ids(count, 4, ids);
    }
    if (status != PHX_MC_OK) {
      return status;
    }
    for (int64_t i = 0; i < count; ++i) {
      const int64_t* r = ids + 4 * i;
      signs[i] = static_cast<int8_t>(phx::mc::incircle_sos(a + 2 * i, b + 2 * i, c + 2 * i,
                                                           d + 2 * i, r[0], r[1], r[2], r[3]));
    }
    return PHX_MC_OK;
  });
}

int32_t phx_mc_insphere_sos(int64_t count, const double* a, const double* b, const double* c,
                            const double* d, const double* e, const int64_t* ids, int8_t* signs) {
  return guarded([&]() -> int32_t {
    const GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    const double* arrays[5] = {a, b, c, d, e};
    int32_t status = validate_batch(count, 3, arrays, 5, signs);
    if (status == PHX_MC_OK) {
      status = validate_ids(count, 5, ids);
    }
    if (status != PHX_MC_OK) {
      return status;
    }
    for (int64_t i = 0; i < count; ++i) {
      const int64_t* r = ids + 5 * i;
      signs[i] = static_cast<int8_t>(phx::mc::insphere_sos(
          a + 3 * i, b + 3 * i, c + 3 * i, d + 3 * i, e + 3 * i, r[0], r[1], r[2], r[3], r[4]));
    }
    return PHX_MC_OK;
  });
}

}  // extern "C"
