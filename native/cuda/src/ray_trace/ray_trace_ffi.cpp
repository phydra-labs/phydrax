// Copyright (c) 2026 PHYDRA, Inc. All rights reserved.
// Native CUDA BVH triangle ray-tracing XLA FFI handler.
#include "phx_cuda_common.hpp"

#include <cuda_runtime_api.h>
#include <xla/ffi/api/ffi.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ffi = xla::ffi;

namespace phx::cuda::ray_trace {
bool optix_hook_compiled() noexcept;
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
    int32_t* out_steps);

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
    int32_t* out_steps);
}  // namespace phx::cuda::ray_trace

namespace {

void require_shape_2d(const ffi::AnyBuffer& buf, int64_t cols, const char* name) {
  const auto dims = buf.dimensions();
  if (dims.size() != 2 || dims[1] != cols) {
    throw std::invalid_argument(
        std::string("ray_trace buffer ") + name + " must have shape (N, " +
        std::to_string(cols) + ")");
  }
}

ffi::Error ray_trace_triangles_handler(
    cudaStream_t stream,
    ffi::AnyBuffer vertices,
    ffi::Buffer<ffi::S32> triangles,
    ffi::Buffer<ffi::S32> entity_ids,
    ffi::AnyBuffer bbox_min,
    ffi::AnyBuffer bbox_max,
    ffi::Buffer<ffi::S32> left,
    ffi::Buffer<ffi::S32> right,
    ffi::Buffer<ffi::S32> leaf_id,
    ffi::Buffer<ffi::S32> leaf_items,
    ffi::AnyBuffer origins,
    ffi::AnyBuffer directions,
    ffi::AnyBuffer max_distances,
    ffi::Result<ffi::AnyBuffer> out_t,
    ffi::Result<ffi::AnyBuffer> out_u,
    ffi::Result<ffi::AnyBuffer> out_v,
    ffi::ResultBuffer<ffi::S32> out_triangle,
    ffi::ResultBuffer<ffi::S32> out_status,
    ffi::ResultBuffer<ffi::S32> out_steps,
    int64_t any_hit,
    int64_t stack_capacity,
    double determinant_tolerance,
    double barycentric_tolerance,
    double forward_tolerance,
    double tie_tolerance) {
  try {
    const ffi::DataType real_dtype = vertices.element_type();
    if (real_dtype != ffi::F64 && real_dtype != ffi::F32) {
      throw std::invalid_argument("ray_trace requires float32 or float64 geometry and rays");
    }
    if (bbox_min.element_type() != real_dtype || bbox_max.element_type() != real_dtype ||
        origins.element_type() != real_dtype || directions.element_type() != real_dtype ||
        max_distances.element_type() != real_dtype || out_t->element_type() != real_dtype ||
        out_u->element_type() != real_dtype || out_v->element_type() != real_dtype) {
      throw std::invalid_argument("ray_trace real-valued buffers must share one dtype");
    }

    require_shape_2d(vertices, 3, "vertices");
    require_shape_2d(bbox_min, 3, "bbox_min");
    require_shape_2d(bbox_max, 3, "bbox_max");
    require_shape_2d(origins, 3, "origins");
    require_shape_2d(directions, 3, "directions");

    const auto tri_dims = triangles.dimensions();
    if (tri_dims.size() != 2 || tri_dims[1] != 3 || tri_dims[0] < 1) {
      throw std::invalid_argument("ray_trace triangles must have shape (n_triangles, 3)");
    }
    const int64_t n_triangles = tri_dims[0];
    if (entity_ids.dimensions().size() != 1 || entity_ids.element_count() != n_triangles) {
      throw std::invalid_argument("ray_trace entity_ids must have shape (n_triangles,)");
    }

    const int64_t n_nodes = bbox_min.dimensions()[0];
    if (bbox_max.dimensions()[0] != n_nodes || left.element_count() != n_nodes ||
        right.element_count() != n_nodes || leaf_id.element_count() != n_nodes) {
      throw std::invalid_argument("ray_trace BVH node arrays must have matching n_nodes");
    }
    const auto leaf_dims = leaf_items.dimensions();
    if (leaf_dims.size() != 2 || leaf_dims[1] < 1) {
      throw std::invalid_argument("ray_trace leaf_items must have shape (n_leaves, leaf_size)");
    }
    const int64_t leaf_size = leaf_dims[1];

    const int64_t n_rays = origins.dimensions()[0];
    if (directions.dimensions()[0] != n_rays || max_distances.element_count() != n_rays ||
        out_t->element_count() != n_rays || out_u->element_count() != n_rays ||
        out_v->element_count() != n_rays || out_triangle->element_count() != n_rays ||
        out_status->element_count() != n_rays || out_steps->element_count() != n_rays) {
      throw std::invalid_argument("ray_trace ray inputs and outputs must share n_rays");
    }

    if (any_hit != 0 && any_hit != 1) {
      throw std::invalid_argument("ray_trace any_hit must be 0 or 1");
    }
    if (stack_capacity < 1 || stack_capacity > 128) {
      throw std::invalid_argument("ray_trace stack_capacity must lie in [1, 128]");
    }
    if (!std::isfinite(determinant_tolerance) || determinant_tolerance <= 0.0 ||
        !std::isfinite(barycentric_tolerance) || barycentric_tolerance < 0.0 ||
        !std::isfinite(forward_tolerance) || forward_tolerance < 0.0 ||
        !std::isfinite(tie_tolerance) || tie_tolerance < 0.0) {
      throw std::invalid_argument("ray_trace tolerances must be finite and valid");
    }

    cudaError_t launch_status = cudaSuccess;
    if (real_dtype == ffi::F64) {
      launch_status = phx::cuda::ray_trace::launch_bvh_ray_trace_f64(
          stream,
          static_cast<const double*>(vertices.untyped_data()),
          triangles.typed_data(),
          entity_ids.typed_data(),
          static_cast<const double*>(bbox_min.untyped_data()),
          static_cast<const double*>(bbox_max.untyped_data()),
          left.typed_data(),
          right.typed_data(),
          leaf_id.typed_data(),
          leaf_items.typed_data(),
          n_nodes,
          leaf_size,
          static_cast<const double*>(origins.untyped_data()),
          static_cast<const double*>(directions.untyped_data()),
          static_cast<const double*>(max_distances.untyped_data()),
          n_rays,
          static_cast<int32_t>(any_hit),
          static_cast<int32_t>(stack_capacity),
          determinant_tolerance,
          barycentric_tolerance,
          forward_tolerance,
          tie_tolerance,
          static_cast<double*>(out_t->untyped_data()),
          static_cast<double*>(out_u->untyped_data()),
          static_cast<double*>(out_v->untyped_data()),
          out_triangle->typed_data(),
          out_status->typed_data(),
          out_steps->typed_data());
    } else {
      launch_status = phx::cuda::ray_trace::launch_bvh_ray_trace_f32(
          stream,
          static_cast<const float*>(vertices.untyped_data()),
          triangles.typed_data(),
          entity_ids.typed_data(),
          static_cast<const float*>(bbox_min.untyped_data()),
          static_cast<const float*>(bbox_max.untyped_data()),
          left.typed_data(),
          right.typed_data(),
          leaf_id.typed_data(),
          leaf_items.typed_data(),
          n_nodes,
          leaf_size,
          static_cast<const float*>(origins.untyped_data()),
          static_cast<const float*>(directions.untyped_data()),
          static_cast<const float*>(max_distances.untyped_data()),
          n_rays,
          static_cast<int32_t>(any_hit),
          static_cast<int32_t>(stack_capacity),
          determinant_tolerance,
          barycentric_tolerance,
          forward_tolerance,
          tie_tolerance,
          static_cast<float*>(out_t->untyped_data()),
          static_cast<float*>(out_u->untyped_data()),
          static_cast<float*>(out_v->untyped_data()),
          out_triangle->typed_data(),
          out_status->typed_data(),
          out_steps->typed_data());
    }
    return phx::cuda::cuda_error(launch_status, "phydrax_ray_trace_triangles launch");
  } catch (const std::invalid_argument& error) {
    phx::cuda::set_last_error(error.what());
    return ffi::Error::InvalidArgument(error.what());
  } catch (const std::exception& error) {
    return phx::cuda::ffi_error(error.what());
  }
}

}  // namespace

phx::cuda::RegistryBase* component_registry() { return nullptr; }
int32_t component_shutdown() { return PHX_CUDA_SUCCESS; }

extern "C" {
PHX_CUDA_EXPORT XLA_FFI_Error* phydrax_ray_trace_triangles(XLA_FFI_CallFrame*);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    phydrax_ray_trace_triangles,
    ray_trace_triangles_handler,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::Buffer<ffi::S32>>()
        .Ret<ffi::Buffer<ffi::S32>>()
        .Ret<ffi::Buffer<ffi::S32>>()
        .Attr<int64_t>("any_hit")
        .Attr<int64_t>("stack_capacity")
        .Attr<double>("determinant_tolerance")
        .Attr<double>("barycentric_tolerance")
        .Attr<double>("forward_tolerance")
        .Attr<double>("tie_tolerance"));
}

PHX_CUDA_HANDLER_TABLE(
    {"phydrax_ray_trace_triangles", phydrax_ray_trace_triangles})
