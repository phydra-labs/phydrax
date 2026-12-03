// Copyright (c) 2026 PHYDRA, Inc. All rights reserved.
#include "bvh_ray_kernels.hpp"
#include "phx_cuda_common.hpp"

#include <xla/ffi/api/ffi.h>

#include <cmath>
#include <limits>

namespace ffi = xla::ffi;

namespace {

using phx::cuda::ray_trace::TraversalBuffers;
using phx::cuda::ray_trace::TraversalConfig;
using Indices = ffi::BufferR1<ffi::S32>;
using LeafItems = ffi::BufferR2<ffi::S32>;
using ActiveRays = ffi::BufferR1<ffi::PRED>;

bool matrix_shape(const ffi::AnyBuffer& buffer, int64_t columns) {
  const auto dims = buffer.dimensions();
  return dims.size() == 2 && dims[1] == columns;
}

template <class Buffer>
bool vector_shape(const Buffer& buffer, int64_t size) {
  const auto dims = buffer.dimensions();
  return dims.size() == 1 && dims[0] == size;
}

ffi::Error ray_trace_triangles_handler(
    cudaStream_t stream, ffi::AnyBuffer triangle_vertices, ffi::AnyBuffer bbox_min,
    ffi::AnyBuffer bbox_max, Indices left, Indices right, Indices leaf_id, LeafItems leaf_items,
    Indices entity_ids, ffi::AnyBuffer origins, ffi::AnyBuffer unit_directions,
    ffi::AnyBuffer max_distances, ActiveRays active, ffi::Result<Indices> out_triangle,
    ffi::Result<Indices> out_tie_count, ffi::Result<ffi::AnyBuffer> out_second_distance,
    ffi::Result<Indices> out_steps, ffi::Result<Indices> out_tests, ffi::Result<Indices> out_status,
    int64_t any_hit, int64_t stack_capacity, int64_t max_traversal_steps,
    double determinant_tolerance, double barycentric_tolerance, double forward_tolerance,
    double tie_tolerance) {
  const auto dtype = triangle_vertices.element_type();
  if ((dtype != ffi::F64 && dtype != ffi::F32) || bbox_min.element_type() != dtype ||
      bbox_max.element_type() != dtype || origins.element_type() != dtype ||
      unit_directions.element_type() != dtype || max_distances.element_type() != dtype ||
      out_second_distance->element_type() != dtype) {
    return ffi::Error::InvalidArgument(
        "ray_trace real buffers must share float32 or float64 dtype");
  }

  if (!matrix_shape(triangle_vertices, 3) || !matrix_shape(bbox_min, 3) ||
      !matrix_shape(bbox_max, 3) || !matrix_shape(origins, 3) ||
      !matrix_shape(unit_directions, 3)) {
    return ffi::Error::InvalidArgument("ray_trace coordinates must have shape (N, 3)");
  }

  const int64_t vertices = triangle_vertices.dimensions()[0];
  const int64_t nodes = bbox_min.dimensions()[0];
  const auto leaves = leaf_items.dimensions();
  const int64_t rays = origins.dimensions()[0];
  constexpr auto max_index = std::numeric_limits<int32_t>::max();
  if (vertices < 3 || vertices % 3 != 0 || vertices / 3 > max_index ||
      !vector_shape(entity_ids, vertices / 3)) {
    return ffi::Error::InvalidArgument(
        "ray_trace requires three vertices and one entity per triangle");
  }
  if (nodes < 1 || nodes > max_index || bbox_max.dimensions()[0] != nodes ||
      !vector_shape(left, nodes) || !vector_shape(right, nodes) || !vector_shape(leaf_id, nodes) ||
      leaves[0] < 1 || leaves[0] > nodes || leaves[1] < 1) {
    return ffi::Error::InvalidArgument("ray_trace BVH node or leaf shape mismatch");
  }
  if (unit_directions.dimensions()[0] != rays || !vector_shape(max_distances, rays) ||
      !vector_shape(active, rays) || !vector_shape(*out_triangle, rays) ||
      !vector_shape(*out_tie_count, rays) || !vector_shape(*out_second_distance, rays) ||
      !vector_shape(*out_steps, rays) || !vector_shape(*out_tests, rays) ||
      !vector_shape(*out_status, rays)) {
    return ffi::Error::InvalidArgument("ray_trace ray inputs and outputs must share a ray count");
  }

  if ((any_hit != 0 && any_hit != 1) || stack_capacity < 1 ||
      stack_capacity > phx::cuda::ray_trace::kMaxStackCapacity || max_traversal_steps < 1 ||
      max_traversal_steps > max_index) {
    return ffi::Error::InvalidArgument("ray_trace hit mode or traversal capacity is invalid");
  }
  if (!std::isfinite(determinant_tolerance) || determinant_tolerance <= 0.0 ||
      !std::isfinite(barycentric_tolerance) || barycentric_tolerance < 0.0 ||
      !std::isfinite(forward_tolerance) || forward_tolerance < 0.0 ||
      !std::isfinite(tie_tolerance) || tie_tolerance < 0.0) {
    return ffi::Error::InvalidArgument("ray_trace tolerances must be finite and valid");
  }

  const TraversalConfig config{any_hit != 0,
                               static_cast<int32_t>(stack_capacity),
                               static_cast<int32_t>(max_traversal_steps),
                               determinant_tolerance,
                               barycentric_tolerance,
                               forward_tolerance,
                               tie_tolerance};
  const auto launch = [&](auto real) {
    using Real = decltype(real);
    return phx::cuda::ray_trace::launch_traversal(
        stream, config,
        TraversalBuffers<Real>{
            static_cast<const Real*>(triangle_vertices.untyped_data()),
            static_cast<const Real*>(bbox_min.untyped_data()),
            static_cast<const Real*>(bbox_max.untyped_data()),
            left.typed_data(),
            right.typed_data(),
            leaf_id.typed_data(),
            leaf_items.typed_data(),
            entity_ids.typed_data(),
            static_cast<const Real*>(origins.untyped_data()),
            static_cast<const Real*>(unit_directions.untyped_data()),
            static_cast<const Real*>(max_distances.untyped_data()),
            active.typed_data(),
            out_triangle->typed_data(),
            out_tie_count->typed_data(),
            static_cast<Real*>(out_second_distance->untyped_data()),
            out_steps->typed_data(),
            out_tests->typed_data(),
            out_status->typed_data(),
            leaves[1],
            rays,
        });
  };
  return phx::cuda::cuda_error(dtype == ffi::F64 ? launch(double{0}) : launch(float{0}),
                               "phydrax_ray_trace_triangles launch");
}

}  // namespace

phx::cuda::RegistryBase* component_registry() { return nullptr; }
int32_t component_shutdown() { return PHX_CUDA_SUCCESS; }

extern "C" {
PHX_CUDA_EXPORT XLA_FFI_Error* phydrax_ray_trace_triangles(XLA_FFI_CallFrame*);

XLA_FFI_DEFINE_HANDLER_SYMBOL(phydrax_ray_trace_triangles, ray_trace_triangles_handler,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<Indices>()
                                  .Arg<Indices>()
                                  .Arg<Indices>()
                                  .Arg<LeafItems>()
                                  .Arg<Indices>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ActiveRays>()
                                  .Ret<Indices>()
                                  .Ret<Indices>()
                                  .Ret<ffi::AnyBuffer>()
                                  .Ret<Indices>()
                                  .Ret<Indices>()
                                  .Ret<Indices>()
                                  .Attr<int64_t>("any_hit")
                                  .Attr<int64_t>("stack_capacity")
                                  .Attr<int64_t>("max_traversal_steps")
                                  .Attr<double>("determinant_tolerance")
                                  .Attr<double>("barycentric_tolerance")
                                  .Attr<double>("forward_tolerance")
                                  .Attr<double>("tie_tolerance"));
}

PHX_CUDA_HANDLER_TABLE({"phydrax_ray_trace_triangles", phydrax_ray_trace_triangles})
