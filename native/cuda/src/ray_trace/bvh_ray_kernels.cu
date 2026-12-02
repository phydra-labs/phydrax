// Copyright (c) 2026 PHYDRA, Inc. All rights reserved.
#include "bvh_ray_kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <limits>

namespace phx::cuda::ray_trace {
namespace {

enum RayStatus : int32_t {
  kSuccess = 0,
  kMiss = 1,
  kAmbiguousHit = 4,
  kTraversalCapacityExhausted = 5,
};

template <class Real>
constexpr Real kInfinity = std::numeric_limits<Real>::infinity();

template <class Real>
struct Vec3 {
  Real x;
  Real y;
  Real z;
};

template <class Real>
__device__ Vec3<Real> load_vec3(const Real* data, int64_t index) {
  const Real* v = data + 3 * index;
  return {v[0], v[1], v[2]};
}

template <class Real>
__device__ Vec3<Real> operator-(Vec3<Real> a, Vec3<Real> b) {
  return {a.x - b.x, a.y - b.y, a.z - b.z};
}

template <class Real>
__device__ Real dot(Vec3<Real> a, Vec3<Real> b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

template <class Real>
__device__ Vec3<Real> cross(Vec3<Real> a, Vec3<Real> b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

template <class Real>
struct Ray {
  Vec3<Real> origin;
  Vec3<Real> direction;
  Real max_distance;
};

template <class Real>
__device__ Real tie_band(Real distance, Real tolerance) {
  return tolerance * fmax(Real{1}, fabs(distance));
}

template <class Real>
__device__ bool box_hit(const TraversalBuffers<Real>& data, const Ray<Real>& ray, int32_t node,
                        Real limit, Real tolerance, Real& near) {
  near = Real{0};
  Real far = kInfinity<Real>;
  const Real origin[3] = {ray.origin.x, ray.origin.y, ray.origin.z};
  const Real direction[3] = {ray.direction.x, ray.direction.y, ray.direction.z};
  const Real* lower = data.bbox_min + 3 * static_cast<int64_t>(node);
  const Real* upper = data.bbox_max + 3 * static_cast<int64_t>(node);
#pragma unroll
  for (int axis = 0; axis < 3; ++axis) {
    if (direction[axis] == Real{0}) {
      if (origin[axis] < lower[axis] || origin[axis] > upper[axis]) return false;
    } else {
      const Real inv = Real{1} / direction[axis];
      const Real a = (lower[axis] - origin[axis]) * inv;
      const Real b = (upper[axis] - origin[axis]) * inv;
      near = fmax(near, fmin(a, b));
      far = fmin(far, fmax(a, b));
    }
  }
  const Real bound = isfinite(limit) ? limit + tie_band(limit, tolerance) : kInfinity<Real>;
  return far >= near && near <= bound;
}

template <class Real>
__device__ Real triangle_distance(const TraversalBuffers<Real>& data, const Ray<Real>& ray,
                                  int32_t triangle, const TraversalConfig& config) {
  const int64_t first = 3 * static_cast<int64_t>(triangle);
  const auto v0 = load_vec3(data.triangle_vertices, first);
  const auto e1 = load_vec3(data.triangle_vertices, first + 1) - v0;
  const auto e2 = load_vec3(data.triangle_vertices, first + 2) - v0;
  const auto p = cross(ray.direction, e2);
  const Real det = dot(e1, p);
  const Real det_scale = sqrt(dot(e1, e1) * dot(e2, e2));
  if (!(fabs(det) > static_cast<Real>(config.determinant_tolerance) * det_scale)) {
    return kInfinity<Real>;
  }
  const auto rel = ray.origin - v0;
  const auto q = cross(rel, e1);
  const Real u = dot(rel, p) / det;
  const Real v = dot(ray.direction, q) / det;
  const Real distance = dot(e2, q) / det;
  const Real bary_tol = static_cast<Real>(config.barycentric_tolerance);
  return u >= -bary_tol && v >= -bary_tol && u + v <= Real{1} + bary_tol &&
                 distance > static_cast<Real>(config.forward_tolerance) &&
                 distance <= ray.max_distance && isfinite(distance)
             ? distance
             : kInfinity<Real>;
}

template <class Real>
struct Candidate {
  Real nearest = kInfinity<Real>;
  Real second = kInfinity<Real>;
  int32_t triangle = -1;
  int32_t tie_count = 0;
  bool ambiguous = false;
};

template <class Real>
__device__ bool in_tie_band(Real distance, Real nearest, Real tolerance) {
  return isfinite(distance) && distance - nearest <= tie_band(nearest, tolerance);
}

template <class Real>
__device__ void merge_hit(const int32_t* entities, Real distance, int32_t triangle, Real tie_anchor,
                          Real tolerance, Candidate<Real>& best) {
  if (!isfinite(tie_anchor) && distance < best.nearest) {
    best.second = best.nearest;
    best.nearest = distance;
    best.triangle = -1;
    best.tie_count = 0;
    best.ambiguous = false;
  }
  const bool tied = isfinite(tie_anchor) ? in_tie_band(distance, tie_anchor, tolerance)
                                         : distance == best.nearest;
  if (!tied) {
    best.second = fmin(best.second, distance);
    return;
  }
  ++best.tie_count;
  best.ambiguous |= best.triangle >= 0 && entities[best.triangle] != entities[triangle];
  if (best.triangle < 0 || triangle < best.triangle) best.triangle = triangle;
}

template <class Real>
__device__ bool traverse_pass(const TraversalConfig& config, const TraversalBuffers<Real>& data,
                              const Ray<Real>& ray, Real tie_anchor, int32_t* stack,
                              Candidate<Real>& best, int32_t& steps, int32_t& tests) {
  const Real tolerance = static_cast<Real>(config.tie_tolerance);
  stack[0] = 0;
  int32_t size = 1;
  while (size > 0 && steps < config.max_traversal_steps) {
    const int32_t node = stack[--size];
    ++steps;
    const Real limit = fmin(ray.max_distance, best.second);
    Real near;
    if (!box_hit(data, ray, node, limit, tolerance, near)) continue;
    const int32_t leaf = data.leaf_id[node];
    if (leaf >= 0) {
      const int32_t* items = data.leaf_items + leaf * data.leaf_size;
      for (int64_t slot = 0; slot < data.leaf_size; ++slot) {
        const int32_t item = items[slot];
        if (item < 0) continue;
        if (tests == INT32_MAX) return false;
        ++tests;
        const Real distance = triangle_distance(data, ray, item, config);
        if (!isfinite(distance)) continue;
        merge_hit(data.entity_ids, distance, item, tie_anchor, tolerance, best);
        if (config.any_hit) return true;
      }
      continue;
    }

    const int32_t left = data.left[node];
    const int32_t right = data.right[node];
    Real left_near, right_near;
    const bool left_hit = box_hit(data, ray, left, limit, tolerance, left_near);
    const bool right_hit = box_hit(data, ray, right, limit, tolerance, right_near);
    if (size + left_hit + right_hit > config.stack_capacity) return false;
    if (left_near <= right_near) {
      if (right_hit) stack[size++] = right;
      if (left_hit) stack[size++] = left;
    } else {
      if (left_hit) stack[size++] = left;
      if (right_hit) stack[size++] = right;
    }
  }
  return size == 0;
}

template <class Real>
__global__ void traverse(TraversalConfig config, TraversalBuffers<Real> data) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= data.ray_count) return;

  Candidate<Real> best;
  int32_t steps = 0;
  int32_t tests = 0;
  bool complete = true;
  if (data.active[index]) {
    const Ray<Real> ray = {load_vec3(data.origins, index), load_vec3(data.unit_directions, index),
                           data.max_distances[index]};
    const Real tolerance = static_cast<Real>(config.tie_tolerance);
    int32_t stack[kMaxStackCapacity];
    complete = traverse_pass(config, data, ray, kInfinity<Real>, stack, best, steps, tests);
    if (complete && !config.any_hit && tolerance > Real{0} &&
        in_tie_band(best.second, best.nearest, tolerance)) {
      const Real anchor = best.nearest;
      best = {};
      complete = traverse_pass(config, data, ray, anchor, stack, best, steps, tests);
    }
  }
  data.triangle[index] = best.triangle;
  data.tie_count[index] = best.tie_count;
  data.second_distance[index] = best.second;
  data.steps[index] = steps;
  data.tests[index] = tests;
  data.status[index] = !complete            ? kTraversalCapacityExhausted
                       : best.ambiguous     ? kAmbiguousHit
                       : best.triangle >= 0 ? kSuccess
                                            : kMiss;
}

}  // namespace

template <class Real>
cudaError_t launch_traversal(cudaStream_t stream, TraversalConfig config,
                             TraversalBuffers<Real> buffers) {
  if (buffers.ray_count == 0) return cudaSuccess;
  constexpr int32_t block_size = 128;
  const auto blocks = (buffers.ray_count - 1) / block_size + 1;
  if (blocks > std::numeric_limits<int32_t>::max()) return cudaErrorInvalidConfiguration;
  traverse<<<static_cast<unsigned int>(blocks), block_size, 0, stream>>>(config, buffers);
  return cudaGetLastError();
}

template cudaError_t launch_traversal<float>(cudaStream_t, TraversalConfig,
                                             TraversalBuffers<float>);
template cudaError_t launch_traversal<double>(cudaStream_t, TraversalConfig,
                                              TraversalBuffers<double>);

}  // namespace phx::cuda::ray_trace
