// Copyright (c) 2026 PHYDRA, Inc. All rights reserved.
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace phx::cuda::ray_trace {

struct TraversalConfig {
  bool any_hit;
  int32_t stack_capacity;
  int32_t max_traversal_steps;
  double determinant_tolerance;
  double barycentric_tolerance;
  double forward_tolerance;
  double tie_tolerance;
};

inline constexpr int32_t kMaxStackCapacity = 128;

template <class Real>
struct TraversalBuffers {
  const Real* triangle_vertices;
  const Real* bbox_min;
  const Real* bbox_max;
  const int32_t* left;
  const int32_t* right;
  const int32_t* leaf_id;
  const int32_t* leaf_items;
  const int32_t* entity_ids;
  const Real* origins;
  const Real* unit_directions;
  const Real* max_distances;
  const bool* active;
  int32_t* triangle;
  int32_t* tie_count;
  Real* second_distance;
  int32_t* steps;
  int32_t* tests;
  int32_t* status;
  int64_t leaf_size;
  int64_t ray_count;
};

template <class Real>
cudaError_t launch_traversal(cudaStream_t stream, TraversalConfig config,
                             TraversalBuffers<Real> buffers);

}  // namespace phx::cuda::ray_trace
