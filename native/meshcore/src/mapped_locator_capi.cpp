// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// C ABI validation boundary for batched curved-cell polynomial inverse location.

#include <cmath>
#include <cstdint>

#include "bvh_query.hpp"
#include "capi_guard.hpp"
#include "phx_mesh_wave2.h"

namespace phx::mc::mapped {
int32_t locate_polynomial(const phx_mc_mapped_locate_request& req,
                          phx_mc_mapped_locate_output& out);
int32_t eval_jacobians(int32_t ref_dim, int32_t ambient_dim, int64_t cell_count,
                       const int64_t* term_offsets, const int32_t* term_exponents,
                       const double* term_coeffs, int64_t count, const int64_t* cell_indices,
                       const double* reference_points, double* out_jacobians) noexcept;
}  // namespace phx::mc::mapped

namespace {

bool validate_monomial_table(int32_t ref_dim, int32_t ambient_dim, int64_t cell_count,
                             const uint8_t* cell_poly_valid, const int64_t* term_offsets,
                             const int32_t* term_exponents, const double* term_coeffs) noexcept {
  if (ref_dim < 1 || ref_dim > 3 || ambient_dim < ref_dim || ambient_dim > 3 || cell_count < 0) {
    return false;
  }
  if (cell_count == 0) return true;
  if (!phx::mc::addressable(cell_count, ambient_dim, sizeof(int64_t)) || term_offsets == nullptr) {
    return false;
  }
  const int64_t slots = cell_count * ambient_dim;
  if (term_offsets[0] != 0) return false;
  for (int64_t s = 0; s < slots; ++s) {
    if (term_offsets[s + 1] < term_offsets[s]) return false;
  }
  const int64_t total_terms = term_offsets[slots];
  if (!phx::mc::addressable(total_terms, ref_dim, sizeof(int32_t)) ||
      !phx::mc::addressable(total_terms, 1, sizeof(double))) {
    return false;
  }
  if (total_terms > 0 && (term_exponents == nullptr || term_coeffs == nullptr)) return false;
  for (int64_t c = 0; c < cell_count; ++c) {
    if (cell_poly_valid != nullptr && cell_poly_valid[c] == 0) continue;
    const int64_t begin = term_offsets[c * ambient_dim];
    const int64_t end = term_offsets[(c + 1) * ambient_dim];
    for (int64_t t = begin; t < end; ++t) {
      if (!std::isfinite(term_coeffs[t])) return false;
      for (int32_t d = 0; d < ref_dim; ++d) {
        const int32_t e = term_exponents[t * ref_dim + d];
        if (e < 0 || e > 64) return false;
      }
    }
  }
  return true;
}

}  // namespace

extern "C" PHX_MC_API int32_t phx_mc_mapped_locate_polynomial(
    const phx_mc_mapped_locate_request* request, phx_mc_mapped_locate_output* output) {
  return phx::mc::guarded([&]() -> int32_t {
    if (request == nullptr || output == nullptr) return PHX_MC_INVALID_ARGUMENT;
    if (request->cell_kind < PHX_MC_MAPPED_SIMPLEX || request->cell_kind > PHX_MC_MAPPED_PYRAMID) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if ((request->cell_kind == PHX_MC_MAPPED_PRISM ||
         request->cell_kind == PHX_MC_MAPPED_PYRAMID) &&
        request->ref_dim != 3) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (!validate_monomial_table(request->ref_dim, request->ambient_dim, request->cell_count,
                                 request->cell_poly_valid, request->term_offsets,
                                 request->term_exponents, request->term_coeffs)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (request->query_count < 0 || request->max_subdivisions < 0 || request->parallelism < 1 ||
        !std::isfinite(request->residual_tolerance) || request->residual_tolerance <= 0.0 ||
        !std::isfinite(request->reference_tolerance) || request->reference_tolerance < 0.0 ||
        !std::isfinite(request->parameter_resolution) || request->parameter_resolution <= 0.0 ||
        !phx::mc::addressable(request->query_count, request->ambient_dim, sizeof(double)) ||
        (request->query_count > 0 && request->query_points == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (request->cell_count > 0) {
      if (request->tree == nullptr ||
          !phx::mc::bvh::tree_valid(request->tree, request->ambient_dim) ||
          request->tree->item_count != request->cell_count) {
        return PHX_MC_INVALID_ARGUMENT;
      }
    }
    if (output->pair_points != nullptr) {
      if (output->pair_capacity < 0 ||
          !phx::mc::addressable(output->pair_capacity, request->ref_dim, sizeof(double))) {
        return PHX_MC_INVALID_ARGUMENT;
      }
      if (output->pair_capacity > 0 &&
          (output->pair_cells == nullptr || output->pair_status == nullptr ||
           output->pair_reference == nullptr || output->pair_enclosure_lower == nullptr ||
           output->pair_enclosure_upper == nullptr || output->pair_residual == nullptr ||
           output->pair_condition == nullptr || output->pair_steps == nullptr ||
           output->pair_selected_rows == nullptr)) {
        return PHX_MC_INVALID_ARGUMENT;
      }
    }
    return phx::mc::mapped::locate_polynomial(*request, *output);
  });
}

extern "C" PHX_MC_API int32_t phx_mc_mapped_eval_jacobians(
    int32_t ref_dim, int32_t ambient_dim, int64_t cell_count, const int64_t* term_offsets,
    const int32_t* term_exponents, const double* term_coeffs, int64_t count,
    const int64_t* cell_indices, const double* reference_points, double* out_jacobians) {
  return phx::mc::guarded([&]() -> int32_t {
    if (!validate_monomial_table(ref_dim, ambient_dim, cell_count, nullptr, term_offsets,
                                 term_exponents, term_coeffs)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (count < 0 || !phx::mc::addressable(count, ref_dim, sizeof(double)) ||
        !phx::mc::addressable(count, static_cast<int64_t>(ambient_dim) * ref_dim, sizeof(double))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (count == 0) return PHX_MC_OK;
    if (cell_indices == nullptr || reference_points == nullptr || out_jacobians == nullptr) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int64_t i = 0; i < count; ++i) {
      if (cell_indices[i] < 0 || cell_indices[i] >= cell_count) return PHX_MC_INVALID_ARGUMENT;
      for (int32_t d = 0; d < ref_dim; ++d) {
        if (!std::isfinite(reference_points[i * ref_dim + d])) return PHX_MC_INVALID_ARGUMENT;
      }
    }
    return phx::mc::mapped::eval_jacobians(ref_dim, ambient_dim, cell_count, term_offsets,
                                           term_exponents, term_coeffs, count, cell_indices,
                                           reference_points, out_jacobians);
  });
}
