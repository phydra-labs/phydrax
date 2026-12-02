// Copyright (c) 2026 PHYDRA, Inc. All rights reserved.
// Near-first DFS PackedBVH traversal with FP64 Moller-Trumbore hit refinement,
// any-hit early exit, entity-aware tie/ambiguity detection, and optional OptiX hook.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>

#ifdef PHX_ENABLE_OPTIX
#include <optix.h>
#endif

namespace phx::cuda::ray_trace {
namespace {

constexpr int32_t kStatusSuccess = 0;
constexpr int32_t kStatusMiss = 1;
constexpr int32_t kStatusNonfiniteInput = 2;
constexpr int32_t kStatusDegenerateDirection = 3;
constexpr int32_t kStatusAmbiguousHit = 4;
constexpr int32_t kStatusTraversalCapacityExhausted = 5;
constexpr int32_t kMaxStackCapacity = 128;

struct Vec3d {
  double x;
  double y;
  double z;
};

__device__ __forceinline__ Vec3d operator-(Vec3d a, Vec3d b) {
  return {a.x - b.x, a.y - b.y, a.z - b.z};
}

__device__ __forceinline__ double dot3(Vec3d a, Vec3d b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ __forceinline__ Vec3d cross3(Vec3d a, Vec3d b) {
  return {
      a.y * b.z - a.z * b.y,
      a.z * b.x - a.x * b.z,
      a.x * b.y - a.y * b.x,
  };
}

template <class Real>
__device__ __forceinline__ Vec3d load_vec3(const Real* data, int64_t index) {
  const int64_t base = index * 3;
  return {
      static_cast<double>(data[base]),
      static_cast<double>(data[base + 1]),
      static_cast<double>(data[base + 2]),
  };
}

__device__ __forceinline__ bool is_finite_vec3(Vec3d v) {
  return isfinite(v.x) && isfinite(v.y) && isfinite(v.z);
}

// Conservative FP64 slab ray-AABB intersection handling axis-aligned zero directions.
__device__ __forceinline__ bool intersect_aabb(
    Vec3d origin,
    Vec3d direction,
    Vec3d bmin,
    Vec3d bmax,
    double t_min_bound,
    double t_max_bound,
    double* out_t_near) {
  double t0 = t_min_bound;
  double t1 = t_max_bound;
  const double o[3] = {origin.x, origin.y, origin.z};
  const double d[3] = {direction.x, direction.y, direction.z};
  const double lo[3] = {bmin.x, bmin.y, bmin.z};
  const double hi[3] = {bmax.x, bmax.y, bmax.z};

  #pragma unroll
  for (int axis = 0; axis < 3; ++axis) {
    if (d[axis] == 0.0) {
      if (o[axis] < lo[axis] || o[axis] > hi[axis]) return false;
    } else {
      const double inv_d = 1.0 / d[axis];
      double near_a = (lo[axis] - o[axis]) * inv_d;
      double far_a = (hi[axis] - o[axis]) * inv_d;
      if (near_a > far_a) {
        const double tmp = near_a;
        near_a = far_a;
        far_a = tmp;
      }
      if (near_a > t0) t0 = near_a;
      if (far_a < t1) t1 = far_a;
      if (t0 > t1) return false;
    }
  }
  *out_t_near = t0;
  return true;
}

// FP64 Moller-Trumbore triangle intersection matching Phydrax tolerance semantics.
__device__ __forceinline__ bool intersect_triangle_fp64(
    Vec3d origin,
    Vec3d direction,
    Vec3d v0,
    Vec3d v1,
    Vec3d v2,
    double det_tol,
    double bary_tol,
    double fwd_tol,
    double max_t,
    double* out_t,
    double* out_u,
    double* out_v) {
  const Vec3d e1 = v1 - v0;
  const Vec3d e2 = v2 - v0;
  const Vec3d pvec = cross3(direction, e2);
  const double det = dot3(e1, pvec);
  if (fabs(det) <= det_tol) return false;

  const double inv_det = 1.0 / det;
  const Vec3d tvec = origin - v0;
  const double u = dot3(tvec, pvec) * inv_det;
  if (u < -bary_tol || u > 1.0 + bary_tol) return false;

  const Vec3d qvec = cross3(tvec, e1);
  const double v = dot3(direction, qvec) * inv_det;
  if (v < -bary_tol || u + v > 1.0 + bary_tol) return false;

  const double t = dot3(e2, qvec) * inv_det;
  if (!isfinite(t) || t < fwd_tol || t > max_t) return false;

  *out_t = t;
  *out_u = u;
  *out_v = v;
  return true;
}

template <class Real>
__global__ void bvh_ray_trace_kernel(
    const Real* __restrict__ vertices,
    const int32_t* __restrict__ triangles,
    const int32_t* __restrict__ entity_ids,
    const Real* __restrict__ bbox_min,
    const Real* __restrict__ bbox_max,
    const int32_t* __restrict__ left,
    const int32_t* __restrict__ right,
    const int32_t* __restrict__ leaf_id,
    const int32_t* __restrict__ leaf_items,
    int64_t n_nodes,
    int64_t leaf_size,
    const Real* __restrict__ origins,
    const Real* __restrict__ directions,
    const Real* __restrict__ max_distances,
    int64_t n_rays,
    int32_t any_hit,
    int32_t stack_capacity,
    double det_tol,
    double bary_tol,
    double fwd_tol,
    double tie_tol,
    Real* __restrict__ out_t,
    Real* __restrict__ out_u,
    Real* __restrict__ out_v,
    int32_t* __restrict__ out_triangle,
    int32_t* __restrict__ out_status,
    int32_t* __restrict__ out_steps) {
  const int64_t ray_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ray_idx >= n_rays) return;

  const Vec3d origin = load_vec3(origins, ray_idx);
  const Vec3d dir = load_vec3(directions, ray_idx);
  const double max_dist = static_cast<double>(max_distances[ray_idx]);

  out_t[ray_idx] = static_cast<Real>(0.0);
  out_u[ray_idx] = static_cast<Real>(0.0);
  out_v[ray_idx] = static_cast<Real>(0.0);
  out_triangle[ray_idx] = -1;
  out_steps[ray_idx] = 0;

  if (!is_finite_vec3(origin) || !is_finite_vec3(dir) || !isfinite(max_dist) || max_dist < 0.0) {
    out_status[ray_idx] = kStatusNonfiniteInput;
    return;
  }
  const double dir_norm2 = dot3(dir, dir);
  if (dir_norm2 <= det_tol * det_tol) {
    out_status[ray_idx] = kStatusDegenerateDirection;
    return;
  }
  if (n_nodes <= 0) {
    out_status[ray_idx] = kStatusMiss;
    return;
  }

  const int32_t eff_cap =
      stack_capacity > kMaxStackCapacity ? kMaxStackCapacity : stack_capacity;
  int32_t stack[kMaxStackCapacity];
  int32_t sp = 0;

  double root_t_near = 0.0;
  if (!intersect_aabb(
          origin,
          dir,
          load_vec3(bbox_min, 0),
          load_vec3(bbox_max, 0),
          fwd_tol,
          max_dist,
          &root_t_near)) {
    out_status[ray_idx] = kStatusMiss;
    return;
  }
  stack[sp++] = 0;

  double best_t = max_dist;
  double best_u = 0.0;
  double best_v = 0.0;
  int32_t best_tri = -1;
  int32_t best_entity = -1;
  bool ambiguous = false;
  bool overflow = false;
  int32_t steps = 0;

  while (sp > 0) {
    const int32_t node = stack[--sp];
    ++steps;

    const int32_t lid = leaf_id[node];
    if (lid >= 0) {
      const int64_t base = static_cast<int64_t>(lid) * leaf_size;
      for (int64_t slot = 0; slot < leaf_size; ++slot) {
        const int32_t tri = leaf_items[base + slot];
        if (tri < 0) break;

        const int64_t tbase = static_cast<int64_t>(tri) * 3;
        const Vec3d v0 = load_vec3(vertices, triangles[tbase]);
        const Vec3d v1 = load_vec3(vertices, triangles[tbase + 1]);
        const Vec3d v2 = load_vec3(vertices, triangles[tbase + 2]);

        double hit_t = 0.0;
        double hit_u = 0.0;
        double hit_v = 0.0;
        const double test_limit =
            best_tri >= 0 ? (best_t + tie_tol < max_dist ? best_t + tie_tol : max_dist) : max_dist;
        if (!intersect_triangle_fp64(
                origin, dir, v0, v1, v2, det_tol, bary_tol, fwd_tol, test_limit,
                &hit_t, &hit_u, &hit_v)) {
          continue;
        }

        if (any_hit != 0) {
          out_t[ray_idx] = static_cast<Real>(hit_t);
          out_u[ray_idx] = static_cast<Real>(hit_u);
          out_v[ray_idx] = static_cast<Real>(hit_v);
          out_triangle[ray_idx] = tri;
          out_status[ray_idx] = kStatusSuccess;
          out_steps[ray_idx] = steps;
          return;
        }

        const int32_t ent = entity_ids[tri];
        if (best_tri < 0 || hit_t < best_t - tie_tol) {
          best_t = hit_t;
          best_u = hit_u;
          best_v = hit_v;
          best_tri = tri;
          best_entity = ent;
          ambiguous = false;
        } else if (fabs(hit_t - best_t) <= tie_tol) {
          if (ent != best_entity) {
            ambiguous = true;
          } else if (hit_t < best_t || (hit_t == best_t && tri < best_tri)) {
            best_t = hit_t;
            best_u = hit_u;
            best_v = hit_v;
            best_tri = tri;
          }
        }
      }
      continue;
    }

    const int32_t l_child = left[node];
    const int32_t r_child = right[node];
    double t_left = 0.0;
    double t_right = 0.0;
    const double prune_limit =
        best_tri >= 0 ? (best_t + tie_tol < max_dist ? best_t + tie_tol : max_dist) : max_dist;
    const bool hit_left =
        l_child >= 0 && intersect_aabb(
            origin, dir, load_vec3(bbox_min, l_child), load_vec3(bbox_max, l_child),
            fwd_tol, prune_limit, &t_left);
    const bool hit_right =
        r_child >= 0 && intersect_aabb(
            origin, dir, load_vec3(bbox_min, r_child), load_vec3(bbox_max, r_child),
            fwd_tol, prune_limit, &t_right);

    if (hit_left && hit_right) {
      if (sp + 2 > eff_cap) {
        overflow = true;
        break;
      }
      // Push farther child first so the nearer child is popped first (near-first DFS).
      if (t_left <= t_right) {
        stack[sp++] = r_child;
        stack[sp++] = l_child;
      } else {
        stack[sp++] = l_child;
        stack[sp++] = r_child;
      }
    } else if (hit_left) {
      if (sp + 1 > eff_cap) {
        overflow = true;
        break;
      }
      stack[sp++] = l_child;
    } else if (hit_right) {
      if (sp + 1 > eff_cap) {
        overflow = true;
        break;
      }
      stack[sp++] = r_child;
    }
  }

  out_steps[ray_idx] = steps;
  if (overflow) {
    out_status[ray_idx] = kStatusTraversalCapacityExhausted;
    return;
  }
  if (best_tri < 0) {
    out_status[ray_idx] = kStatusMiss;
    return;
  }
  out_t[ray_idx] = static_cast<Real>(best_t);
  out_u[ray_idx] = static_cast<Real>(best_u);
  out_v[ray_idx] = static_cast<Real>(best_v);
  out_triangle[ray_idx] = best_tri;
  out_status[ray_idx] = ambiguous ? kStatusAmbiguousHit : kStatusSuccess;
}

template <class Real>
cudaError_t launch_typed(
    cudaStream_t stream,
    const Real* vertices,
    const int32_t* triangles,
    const int32_t* entity_ids,
    const Real* bbox_min,
    const Real* bbox_max,
    const int32_t* left,
    const int32_t* right,
    const int32_t* leaf_id,
    const int32_t* leaf_items,
    int64_t n_nodes,
    int64_t leaf_size,
    const Real* origins,
    const Real* directions,
    const Real* max_distances,
    int64_t n_rays,
    int32_t any_hit,
    int32_t stack_capacity,
    double det_tol,
    double bary_tol,
    double fwd_tol,
    double tie_tol,
    Real* out_t,
    Real* out_u,
    Real* out_v,
    int32_t* out_triangle,
    int32_t* out_status,
    int32_t* out_steps) {
  if (n_rays <= 0) return cudaSuccess;
  constexpr int32_t kBlockSize = 128;
  const int64_t grid = (n_rays + kBlockSize - 1) / kBlockSize;
  bvh_ray_trace_kernel<Real><<<static_cast<unsigned int>(grid), kBlockSize, 0, stream>>>(
      vertices,
      triangles,
      entity_ids,
      bbox_min,
      bbox_max,
      left,
      right,
      leaf_id,
      leaf_items,
      n_nodes,
      leaf_size,
      origins,
      directions,
      max_distances,
      n_rays,
      any_hit,
      stack_capacity,
      det_tol,
      bary_tol,
      fwd_tol,
      tie_tol,
      out_t,
      out_u,
      out_v,
      out_triangle,
      out_status,
      out_steps);
  return cudaGetLastError();
}

}  // namespace

bool optix_hook_compiled() noexcept {
#ifdef PHX_ENABLE_OPTIX
  return true;
#else
  return false;
#endif
}

cudaError_t launch_bvh_ray_trace_f64(
    cudaStream_t stream,
    const double* vertices,
    const int32_t* triangles,
    const int32_t* entity_ids,
    const double* bbox_min,
    const double* bbox_max,
    const int32_t* left,
    const int32_t* right,
    const int32_t* leaf_id,
    const int32_t* leaf_items,
    int64_t n_nodes,
    int64_t leaf_size,
    const double* origins,
    const double* directions,
    const double* max_distances,
    int64_t n_rays,
    int32_t any_hit,
    int32_t stack_capacity,
    double det_tol,
    double bary_tol,
    double fwd_tol,
    double tie_tol,
    double* out_t,
    double* out_u,
    double* out_v,
    int32_t* out_triangle,
    int32_t* out_status,
    int32_t* out_steps) {
  return launch_typed<double>(
      stream, vertices, triangles, entity_ids, bbox_min, bbox_max,
      left, right, leaf_id, leaf_items, n_nodes, leaf_size,
      origins, directions, max_distances, n_rays,
      any_hit, stack_capacity, det_tol, bary_tol, fwd_tol, tie_tol,
      out_t, out_u, out_v, out_triangle, out_status, out_steps);
}

cudaError_t launch_bvh_ray_trace_f32(
    cudaStream_t stream,
    const float* vertices,
    const int32_t* triangles,
    const int32_t* entity_ids,
    const float* bbox_min,
    const float* bbox_max,
    const int32_t* left,
    const int32_t* right,
    const int32_t* leaf_id,
    const int32_t* leaf_items,
    int64_t n_nodes,
    int64_t leaf_size,
    const float* origins,
    const float* directions,
    const float* max_distances,
    int64_t n_rays,
    int32_t any_hit,
    int32_t stack_capacity,
    double det_tol,
    double bary_tol,
    double fwd_tol,
    double tie_tol,
    float* out_t,
    float* out_u,
    float* out_v,
    int32_t* out_triangle,
    int32_t* out_status,
    int32_t* out_steps) {
  return launch_typed<float>(
      stream, vertices, triangles, entity_ids, bbox_min, bbox_max,
      left, right, leaf_id, leaf_items, n_nodes, leaf_size,
      origins, directions, max_distances, n_rays,
      any_hit, stack_capacity, det_tol, bary_tol, fwd_tol, tie_tol,
      out_t, out_u, out_v, out_triangle, out_status, out_steps);
}

}  // namespace phx::cuda::ray_trace
