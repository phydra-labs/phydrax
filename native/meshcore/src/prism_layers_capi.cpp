//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// C entry of the prism layers: argument validation, then prism_layers.cpp.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "capi_guard.hpp"
#include "floating_point_mode.hpp"
#include "phx_mesh_wave2.h"
#include "phydrax_meshcore.h"
#include "predicates.hpp"
#include "prism_layers.hpp"

namespace phx::mc::prism_layers {
int32_t grow_extended(const phx_mc_prism_layers_ext_request& req,
                      phx_mc_prism_layers_ext_result& out);
int32_t certify_tri_collisions(int64_t point_count, const double* points, int64_t new_tri_count,
                               int64_t total_tri_count, int64_t fixed_start,
                               const int32_t* triangles, const uint8_t* warped_mask,
                               const uint8_t* side_mask, int32_t parallelism, uint8_t* out_tri_bad,
                               int64_t* out_hit_count);
}  // namespace phx::mc::prism_layers

namespace {

int32_t validate(const phx_mc_prism_layers_request* in, const phx_mc_prism_layers_result* out) {
  if (in == nullptr || out == nullptr || in->vertex_count < 3 || in->triangle_count < 4 ||
      in->layer_count < 1 || in->vertices == nullptr || in->triangles == nullptr ||
      in->heights == nullptr || out->points == nullptr || out->prisms == nullptr ||
      out->displacement == nullptr || out->scale == nullptr || out->vertex_kind == nullptr ||
      out->stats == nullptr || (in->prove != 0 && in->prove != 1) ||
      (in->source_normals == nullptr) != (in->source_shape_operators == nullptr) ||
      !(in->feature_angle_degrees > 0.0 && in->feature_angle_degrees < 180.0) ||
      !(in->minimum_scale > 0.0 && in->minimum_scale <= 1.0)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  const int64_t levels = static_cast<int64_t>(in->layer_count) + 1;
  if (in->vertex_count > std::numeric_limits<int32_t>::max() / levels ||
      !phx::mc::addressable(in->vertex_count * levels, 3, sizeof(double)) ||
      !phx::mc::addressable(in->triangle_count, 3 * levels, sizeof(int32_t)) ||
      in->triangle_count > std::numeric_limits<int64_t>::max() / 3) {
    return PHX_MC_INDEX_RANGE_ERROR;
  }
  for (int64_t k = 0; k < 3 * in->vertex_count; ++k) {
    if (!std::isfinite(in->vertices[k])) return PHX_MC_NONFINITE_INPUT;
    if (!phx::mc::coordinate_in_domain(in->vertices[k])) return PHX_MC_RANGE_ERROR;
  }
  double previous = 0.0;
  for (int32_t k = 0; k < in->layer_count; ++k) {
    if (!std::isfinite(in->heights[k])) return PHX_MC_NONFINITE_INPUT;
    if (!(in->heights[k] > previous)) return PHX_MC_INVALID_ARGUMENT;
    previous = in->heights[k];
  }
  for (int64_t k = 0; k < 3 * in->triangle_count; ++k) {
    if (in->triangles[k] < 0 || in->triangles[k] >= in->vertex_count) {
      return PHX_MC_INVALID_INPUT;
    }
  }
  if (in->source_normals != nullptr) {
    // A corner frame is a unit normal, or a zero normal and zero S (none).
    for (int64_t c = 0; c < 3 * in->triangle_count; ++c) {
      const double* g = in->source_normals + 3 * c;
      const double* s = in->source_shape_operators + 6 * c;
      double length = 0.0, curvature = 0.0;
      for (int k = 0; k < 3; ++k) {
        if (!std::isfinite(g[k])) return PHX_MC_NONFINITE_INPUT;
        length += g[k] * g[k];
      }
      for (int k = 0; k < 6; ++k) {
        if (!std::isfinite(s[k])) return PHX_MC_NONFINITE_INPUT;
        curvature = std::max(curvature, std::fabs(s[k]));
      }
      if (length == 0.0 ? curvature != 0.0 : !(std::fabs(length - 1.0) <= 2e-10)) {
        return PHX_MC_INVALID_ARGUMENT;
      }
    }
  }
  return PHX_MC_OK;
}

}  // namespace

extern "C" {

int32_t phx_mc_prism_layers(const phx_mc_prism_layers_request* request,
                            const phx_mc_prism_layers_result* result) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    const int32_t status = validate(request, result);
    if (status != PHX_MC_OK) return status;
    const phx::mc::prism_layers::Input input{request->vertex_count,
                                             request->vertices,
                                             request->triangle_count,
                                             request->triangles,
                                             request->layer_count,
                                             request->heights,
                                             request->feature_angle_degrees,
                                             request->minimum_scale,
                                             request->prove,
                                             request->source_normals,
                                             request->source_shape_operators};
    const phx::mc::prism_layers::Output output{result->points,       result->prisms,
                                               result->displacement, result->scale,
                                               result->vertex_kind,  result->stats};
    return phx::mc::prism_layers::grow(input, output);
  });
}

int32_t phx_mc_prism_layers_extended(const phx_mc_prism_layers_ext_request* request,
                                     phx_mc_prism_layers_ext_result* result) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (request == nullptr || result == nullptr || request->vertex_count < 3 ||
        request->face_count < 1 || request->layer_count < 1 || request->vertices == nullptr ||
        request->faces == nullptr || request->face_arity == nullptr ||
        request->face_grow == nullptr || request->heights == nullptr ||
        (request->prove != 0 && request->prove != 1) ||
        !(request->feature_angle_degrees > 0.0 && request->feature_angle_degrees < 180.0) ||
        !(request->minimum_scale > 0.0 && request->minimum_scale <= 1.0) ||
        request->smoothing_iterations < 0 || request->collision_policy < 0 ||
        request->collision_policy > 2 || request->corner_policy < 0 || request->corner_policy > 1 ||
        request->obstacle_vertex_count < 0 || request->obstacle_tri_count < 0 ||
        (request->obstacle_vertex_count > 0 &&
         (request->obstacle_vertices == nullptr ||
          !phx::mc::addressable(request->obstacle_vertex_count, 3, sizeof(double)))) ||
        (request->obstacle_tri_count > 0 &&
         (request->obstacle_vertex_count < 3 || request->obstacle_triangles == nullptr ||
          !phx::mc::addressable(request->obstacle_tri_count, 3, sizeof(int32_t)))) ||
        !phx::mc::addressable(request->vertex_count, 3, sizeof(double)) ||
        !phx::mc::addressable(request->face_count, 4, sizeof(int32_t))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (result->points != nullptr &&
        (result->column_vertex == nullptr || result->displacement == nullptr ||
         result->scale == nullptr || result->active_layers == nullptr ||
         result->vertex_kind == nullptr || result->stats == nullptr ||
         result->column_capacity < 0)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int64_t k = 0; k < 3 * request->vertex_count; ++k) {
      if (!std::isfinite(request->vertices[k])) return PHX_MC_NONFINITE_INPUT;
      if (!phx::mc::coordinate_in_domain(request->vertices[k])) return PHX_MC_RANGE_ERROR;
    }
    for (int64_t k = 0; k < 3 * request->obstacle_vertex_count; ++k) {
      if (!std::isfinite(request->obstacle_vertices[k])) return PHX_MC_NONFINITE_INPUT;
      if (!phx::mc::coordinate_in_domain(request->obstacle_vertices[k])) return PHX_MC_RANGE_ERROR;
    }
    double prev_h = 0.0;
    for (int32_t k = 0; k < request->layer_count; ++k) {
      if (!std::isfinite(request->heights[k])) return PHX_MC_NONFINITE_INPUT;
      if (!(request->heights[k] > prev_h)) return PHX_MC_INVALID_ARGUMENT;
      prev_h = request->heights[k];
    }
    for (int64_t f = 0; f < request->face_count; ++f) {
      const uint8_t ar = request->face_arity[f];
      if (ar != 3 && ar != 4) return PHX_MC_INVALID_INPUT;
      for (int k = 0; k < ar; ++k) {
        const int32_t v = request->faces[4 * f + k];
        if (v < 0 || v >= request->vertex_count) return PHX_MC_INVALID_INPUT;
      }
    }
    for (int64_t k = 0; k < 3 * request->obstacle_tri_count; ++k) {
      if (request->obstacle_triangles[k] < 0 ||
          request->obstacle_triangles[k] >= request->obstacle_vertex_count) {
        return PHX_MC_INVALID_INPUT;
      }
    }
    if (request->vertex_orbits != nullptr) {
      for (int64_t v = 0; v < request->vertex_count; ++v) {
        if (request->vertex_orbits[v] < 0 || request->vertex_orbits[v] >= request->vertex_count) {
          return PHX_MC_INVALID_INPUT;
        }
      }
    }
    return phx::mc::prism_layers::grow_extended(*request, *result);
  });
}

int32_t phx_mc_prism_certify_tri_collisions(int64_t point_count, const double* points,
                                            int64_t new_tri_count, int64_t total_tri_count,
                                            int64_t fixed_start, const int32_t* triangles,
                                            const uint8_t* warped_mask, const uint8_t* side_mask,
                                            int32_t parallelism, uint8_t* out_tri_bad,
                                            int64_t* out_hit_count) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (point_count < 0 || new_tri_count < 0 || total_tri_count < new_tri_count ||
        fixed_start < new_tri_count || fixed_start > total_tri_count || parallelism < 1 ||
        !phx::mc::addressable(point_count, 3, sizeof(double)) ||
        !phx::mc::addressable(total_tri_count, 3, sizeof(int32_t)) ||
        (point_count > 0 && points == nullptr) || (total_tri_count > 0 && triangles == nullptr) ||
        (new_tri_count > 0 && out_tri_bad == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int64_t k = 0; k < 3 * point_count; ++k) {
      if (!std::isfinite(points[k])) return PHX_MC_NONFINITE_INPUT;
      if (!phx::mc::coordinate_in_domain(points[k])) return PHX_MC_RANGE_ERROR;
    }
    for (int64_t k = 0; k < 3 * total_tri_count; ++k) {
      if (triangles[k] < 0 || triangles[k] >= point_count) return PHX_MC_INVALID_INPUT;
    }
    return phx::mc::prism_layers::certify_tri_collisions(
        point_count, points, new_tri_count, total_tri_count, fixed_start, triangles, warped_mask,
        side_mask, parallelism, out_tri_bad, out_hit_count);
  });
}

}  // extern "C"
