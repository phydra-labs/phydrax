// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Wave 2A-4: C ABI entry points for anisotropic 2D metric adaptation, UV
// pullback, 2D location, physical-angle flips, and mixed template closure.
#include <cmath>
#include <cstdint>
#include <limits>

#include "capi_guard.hpp"
#include "floating_point_mode.hpp"
#include "metric_adapt2d.hpp"
#include "phx_mesh_wave2.h"
#include "predicates.hpp"

extern "C" {

int32_t phx_mc_metric2d_edge_lengths(int64_t vertex_count, const double* points,
                                     const double* metrics, int64_t edge_count,
                                     const int64_t* edges, double* out_lengths) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_scope;
    if (!fp_scope.established()) return PHX_MC_INTERNAL_ERROR;
    if (vertex_count < 0 || edge_count < 0 ||
        !phx::mc::addressable(vertex_count, 4, sizeof(double)) ||
        !phx::mc::addressable(edge_count, 2, sizeof(int64_t)) ||
        (vertex_count > 0 && (points == nullptr || metrics == nullptr)) ||
        (edge_count > 0 && (edges == nullptr || out_lengths == nullptr))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int64_t i = 0; i < 2 * vertex_count; ++i) {
      if (!std::isfinite(points[i])) return PHX_MC_NONFINITE_INPUT;
    }
    for (int64_t i = 0; i < 4 * vertex_count; ++i) {
      if (!std::isfinite(metrics[i])) return PHX_MC_NONFINITE_INPUT;
    }
    for (int64_t e = 0; e < edge_count; ++e) {
      const int64_t u = edges[2 * e + 0];
      const int64_t v = edges[2 * e + 1];
      if (u < 0 || u >= vertex_count || v < 0 || v >= vertex_count) return PHX_MC_INVALID_INPUT;
      out_lengths[e] = phx::mc::metric2d::edge_length_2d(points + 2 * u, points + 2 * v,
                                                         metrics + 4 * u, metrics + 4 * v);
    }
    return PHX_MC_OK;
  });
}

int32_t phx_mc_metric2d_log_euclidean_mean(int64_t count, int64_t width, const double* tensors,
                                           const double* weights, double* out_metrics) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_scope;
    if (!fp_scope.established()) return PHX_MC_INTERNAL_ERROR;
    if (count < 0 || width <= 0 || !phx::mc::addressable(count, width, sizeof(double)) ||
        !phx::mc::addressable(count * width, 4, sizeof(double)) ||
        (count > 0 && (tensors == nullptr || weights == nullptr || out_metrics == nullptr))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int64_t i = 0; i < count; ++i) {
      if (!phx::mc::metric2d::log_euclidean_mean_2d(width, tensors + 4 * width * i,
                                                    weights + width * i, out_metrics + 4 * i)) {
        return PHX_MC_INVALID_INPUT;
      }
    }
    return PHX_MC_OK;
  });
}

int32_t phx_mc_metric2d_pullback(int64_t count, const double* jacobians,
                                 const double* physical_metrics, double* out_pullback,
                                 uint8_t* out_spd_valid) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_scope;
    if (!fp_scope.established()) return PHX_MC_INTERNAL_ERROR;
    if (count < 0 || !phx::mc::addressable(count, 9, sizeof(double)) ||
        (count > 0 &&
         (jacobians == nullptr || physical_metrics == nullptr || out_pullback == nullptr))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int64_t i = 0; i < 6 * count; ++i) {
      if (!std::isfinite(jacobians[i])) return PHX_MC_NONFINITE_INPUT;
    }
    for (int64_t i = 0; i < 9 * count; ++i) {
      if (!std::isfinite(physical_metrics[i])) return PHX_MC_NONFINITE_INPUT;
    }
    for (int64_t i = 0; i < count; ++i) {
      phx::mc::metric2d::pullback_2d(jacobians + 6 * i, physical_metrics + 9 * i,
                                     out_pullback + 4 * i,
                                     out_spd_valid != nullptr ? out_spd_valid + i : nullptr);
    }
    return PHX_MC_OK;
  });
}

int32_t phx_mc_metric2d_triangle_quality(int64_t count, const double* edge_lengths,
                                         double* out_quality) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_scope;
    if (!fp_scope.established()) return PHX_MC_INTERNAL_ERROR;
    if (count < 0 || !phx::mc::addressable(count, 3, sizeof(double)) ||
        (count > 0 && (edge_lengths == nullptr || out_quality == nullptr))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int64_t i = 0; i < count; ++i) {
      out_quality[i] = phx::mc::metric2d::triangle_quality_2d(
          edge_lengths[3 * i + 0], edge_lengths[3 * i + 1], edge_lengths[3 * i + 2]);
    }
    return PHX_MC_OK;
  });
}

int32_t phx_mc_metric2d_locate(int64_t source_vertex_count, const double* source_points,
                               int64_t source_cell_count, const int64_t* source_cells,
                               const int64_t* source_cell_ids, int64_t query_count,
                               const double* query_points, double tolerance, int64_t* out_cells,
                               double* out_weights, uint8_t* out_located) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_scope;
    if (!fp_scope.established()) return PHX_MC_INTERNAL_ERROR;
    if (source_vertex_count < 0 || source_cell_count < 0 || query_count < 0 ||
        !std::isfinite(tolerance) || tolerance < 0.0 ||
        !phx::mc::addressable(source_vertex_count, 2, sizeof(double)) ||
        !phx::mc::addressable(source_cell_count, 3, sizeof(int64_t)) ||
        !phx::mc::addressable(query_count, 3, sizeof(double)) ||
        (source_vertex_count > 0 && source_points == nullptr) ||
        (source_cell_count > 0 && (source_cells == nullptr || source_cell_ids == nullptr)) ||
        (query_count > 0 && (query_points == nullptr || out_cells == nullptr ||
                             out_weights == nullptr || out_located == nullptr))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int64_t i = 0; i < 2 * source_vertex_count; ++i) {
      if (!std::isfinite(source_points[i])) return PHX_MC_NONFINITE_INPUT;
      if (!phx::mc::coordinate_in_domain(source_points[i])) return PHX_MC_RANGE_ERROR;
    }
    for (int64_t i = 0; i < 2 * query_count; ++i) {
      if (!std::isfinite(query_points[i])) return PHX_MC_NONFINITE_INPUT;
      if (!phx::mc::coordinate_in_domain(query_points[i])) return PHX_MC_RANGE_ERROR;
    }
    for (int64_t i = 0; i < 3 * source_cell_count; ++i) {
      if (source_cells[i] < 0 || source_cells[i] >= source_vertex_count) {
        return PHX_MC_INVALID_INPUT;
      }
    }
    return phx::mc::metric2d::locate_2d(source_vertex_count, source_points, source_cell_count,
                                        source_cells, source_cell_ids, query_count, query_points,
                                        tolerance, out_cells, out_weights, out_located);
  });
}

int32_t phx_mc_surface_physical_angle_flips(
    int64_t vertex_count, const double* uv_points, const double* physical_points, int64_t tri_count,
    int64_t* triangles, int64_t protected_edge_count, const int64_t* protected_edges,
    const int64_t* cell_roots, const uint8_t* locked_vertices, double minimum_angle_degrees,
    double angle_gain_degrees, int64_t* out_flips) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_scope;
    if (!fp_scope.established()) return PHX_MC_INTERNAL_ERROR;
    if (vertex_count < 0 || tri_count < 0 || protected_edge_count < 0 ||
        !std::isfinite(minimum_angle_degrees) || !std::isfinite(angle_gain_degrees) ||
        angle_gain_degrees < 0.0 || !phx::mc::addressable(vertex_count, 3, sizeof(double)) ||
        !phx::mc::addressable(tri_count, 3, sizeof(int64_t)) ||
        !phx::mc::addressable(protected_edge_count, 2, sizeof(int64_t)) ||
        (vertex_count > 0 && (uv_points == nullptr || physical_points == nullptr)) ||
        (tri_count > 0 && triangles == nullptr) ||
        (protected_edge_count > 0 && protected_edges == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int64_t i = 0; i < 2 * vertex_count; ++i) {
      if (!std::isfinite(uv_points[i])) return PHX_MC_NONFINITE_INPUT;
      if (!phx::mc::coordinate_in_domain(uv_points[i])) return PHX_MC_RANGE_ERROR;
    }
    for (int64_t i = 0; i < 3 * vertex_count; ++i) {
      if (!std::isfinite(physical_points[i])) return PHX_MC_NONFINITE_INPUT;
    }
    for (int64_t i = 0; i < 3 * tri_count; ++i) {
      if (triangles[i] < 0 || triangles[i] >= vertex_count) return PHX_MC_INVALID_INPUT;
    }
    for (int64_t i = 0; i < 2 * protected_edge_count; ++i) {
      if (protected_edges[i] < 0 || protected_edges[i] >= vertex_count) return PHX_MC_INVALID_INPUT;
    }
    return phx::mc::metric2d::surface_physical_angle_flips(
        vertex_count, uv_points, physical_points, tri_count, triangles, protected_edge_count,
        protected_edges, cell_roots, locked_vertices, minimum_angle_degrees, angle_gain_degrees,
        out_flips);
  });
}

int32_t phx_mc_metric2d_adapt(const phx_mc_metric_adapt2d_request* request,
                              phx_mc_metric_adapt2d_result* result) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_scope;
    if (!fp_scope.established()) return PHX_MC_INTERNAL_ERROR;
    if (request == nullptr || result == nullptr || request->vertex_count < 3 ||
        request->cell_count < 1 || request->edge_count < 0 || request->points == nullptr ||
        request->metrics == nullptr || request->vertex_ids == nullptr ||
        request->fixed_vertices == nullptr || request->cells == nullptr ||
        request->cell_ids == nullptr || request->cell_classes == nullptr ||
        (request->edge_count > 0 &&
         (request->edges == nullptr || request->edge_classes == nullptr ||
          request->protected_edges == nullptr)) ||
        (request->topology_operations != 0 && request->topology_operations != 1) ||
        (request->relocation != 0 && request->relocation != 1) || request->max_passes < 0 ||
        !std::isfinite(request->lower_length) || !std::isfinite(request->upper_length) ||
        !(request->lower_length > 0.0) || !(request->lower_length < request->upper_length) ||
        !phx::mc::addressable(request->vertex_count, 4, sizeof(double)) ||
        !phx::mc::addressable(request->cell_count, 3, sizeof(int64_t)) ||
        !phx::mc::addressable(request->edge_count, 2, sizeof(int64_t))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (result->points != nullptr &&
        (result->metrics == nullptr || result->vertex_ids == nullptr ||
         result->stencil_offsets == nullptr || result->stencil_source_rows == nullptr ||
         result->stencil_weights == nullptr || result->cells == nullptr ||
         result->cell_ids == nullptr || result->cell_classes == nullptr ||
         result->cell_lineage_ranks == nullptr || result->ancestry_offsets == nullptr ||
         result->ancestry_source_ids == nullptr || result->vertex_capacity < 0 ||
         result->cell_capacity < 0 || result->stencil_capacity < 0 ||
         result->ancestry_capacity < 0)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int64_t i = 0; i < 2 * request->vertex_count; ++i) {
      if (!std::isfinite(request->points[i])) return PHX_MC_NONFINITE_INPUT;
      if (!phx::mc::coordinate_in_domain(request->points[i])) return PHX_MC_RANGE_ERROR;
    }
    for (int64_t i = 0; i < 4 * request->vertex_count; ++i) {
      if (!std::isfinite(request->metrics[i])) return PHX_MC_NONFINITE_INPUT;
    }
    for (int64_t i = 0; i < 3 * request->cell_count; ++i) {
      if (request->cells[i] < 0 || request->cells[i] >= request->vertex_count) {
        return PHX_MC_INVALID_INPUT;
      }
    }
    for (int64_t i = 0; i < 2 * request->edge_count; ++i) {
      if (request->edges[i] < 0 || request->edges[i] >= request->vertex_count) {
        return PHX_MC_INVALID_INPUT;
      }
    }
    return phx::mc::metric2d::adapt_anisotropic_2d(*request, *result);
  });
}

int32_t phx_mc_mixed_close_templates(int64_t cell_count, const int64_t* cell_ids,
                                     const int64_t* domain_offsets,
                                     const int32_t* domain_is_identity, int64_t interface_count,
                                     const int64_t* iface_left, const int64_t* iface_right,
                                     const int64_t* left_sig_offsets, const int64_t* left_sig_ids,
                                     const int64_t* right_sig_offsets, const int64_t* right_sig_ids,
                                     int32_t* out_chosen_slots, int64_t* out_steps) {
  return phx::mc::guarded([&]() -> int32_t {
    if (cell_count < 0 || interface_count < 0 ||
        (cell_count > 0 && (cell_ids == nullptr || domain_offsets == nullptr ||
                            domain_is_identity == nullptr || out_chosen_slots == nullptr)) ||
        (interface_count > 0 &&
         (iface_left == nullptr || iface_right == nullptr || left_sig_offsets == nullptr ||
          left_sig_ids == nullptr || right_sig_offsets == nullptr || right_sig_ids == nullptr))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (cell_count == 0) {
      if (out_steps != nullptr) *out_steps = 0;
      return PHX_MC_OK;
    }
    if (domain_offsets[0] != 0) return PHX_MC_INVALID_ARGUMENT;
    for (int64_t i = 0; i < cell_count; ++i) {
      if (domain_offsets[i + 1] <= domain_offsets[i]) return PHX_MC_INVALID_ARGUMENT;
    }
    if (interface_count > 0 && (left_sig_offsets[0] != 0 || right_sig_offsets[0] != 0)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int64_t e = 0; e < interface_count; ++e) {
      const int64_t l = iface_left[e];
      const int64_t r = iface_right[e];
      if (l < 0 || l >= cell_count || r < 0 || r >= cell_count) return PHX_MC_INVALID_INPUT;
      const int64_t dl = domain_offsets[l + 1] - domain_offsets[l];
      const int64_t dr = domain_offsets[r + 1] - domain_offsets[r];
      if (left_sig_offsets[e + 1] - left_sig_offsets[e] != dl ||
          right_sig_offsets[e + 1] - right_sig_offsets[e] != dr) {
        return PHX_MC_INVALID_ARGUMENT;
      }
    }
    return phx::mc::metric2d::mixed_close_templates(
        cell_count, cell_ids, domain_offsets, domain_is_identity, interface_count, iface_left,
        iface_right, left_sig_offsets, left_sig_ids, right_sig_offsets, right_sig_ids,
        out_chosen_slots, out_steps);
  });
}

}  // extern "C"
