// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Guarded plain C ABI entry points for B-Spline/NURBS Bezier extraction,
// tensor Bernstein products, and ASTS2D bicubic T-spline kernels.
#include <cstdint>

#include "bspline_extract.hpp"
#include "capi_guard.hpp"
#include "floating_point_mode.hpp"
#include "phx_tspline.h"
#include "tspline_core.hpp"

extern "C" {

PHX_MC_API int32_t phx_mc_bspline_bezier_extract_f64(int64_t control_count, int64_t trailing_width,
                                                     int32_t degree, const double* knots,
                                                     const double* controls, int64_t max_spans,
                                                     int64_t* out_span_count, double* out_pieces,
                                                     double* out_span_bounds) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_mode;
    if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;
    return phx::mc::spline::bezier_extract_f64(control_count, trailing_width, degree, knots,
                                               controls, max_spans, out_span_count, out_pieces,
                                               out_span_bounds);
  });
}

PHX_MC_API int32_t phx_mc_bspline_bezier_extract_interval(
    int64_t control_count, int64_t trailing_width, int32_t degree, const double* knots,
    const double* controls_lower, const double* controls_upper, int64_t max_spans,
    int64_t* out_span_count, double* out_pieces_lower, double* out_pieces_upper,
    double* out_span_bounds) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope fp_mode;
    if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;
    return phx::mc::spline::bezier_extract_interval(
        control_count, trailing_width, degree, knots, controls_lower, controls_upper, max_spans,
        out_span_count, out_pieces_lower, out_pieces_upper, out_span_bounds);
  });
}

PHX_MC_API int32_t phx_mc_bspline_span_extract_exact(int32_t degree, int32_t word_limbs,
                                                     const uint8_t* local_knots_num,
                                                     const uint8_t* local_knots_den,
                                                     uint8_t* out_num, uint8_t* out_den) {
  return phx::mc::guarded([&]() {
    return phx::mc::spline::span_extract_exact(degree, word_limbs, local_knots_num, local_knots_den,
                                               out_num, out_den);
  });
}

PHX_MC_API int32_t phx_mc_bspline_basis_extract_exact(
    int64_t knot_count, int32_t degree, int64_t basis_index, int32_t word_limbs,
    const uint8_t* knots_num, const uint8_t* knots_den, const uint8_t* lower_num,
    const uint8_t* lower_den, const uint8_t* upper_num, const uint8_t* upper_den, uint8_t* out_num,
    uint8_t* out_den) {
  return phx::mc::guarded([&]() {
    return phx::mc::spline::basis_extract_exact(knot_count, degree, basis_index, word_limbs,
                                                knots_num, knots_den, lower_num, lower_den,
                                                upper_num, upper_den, out_num, out_den);
  });
}

PHX_MC_API int32_t phx_mc_bernstein_product_1d_exact(int32_t left_degree, int32_t right_degree,
                                                     int32_t word_limbs, const uint8_t* left_num,
                                                     const uint8_t* left_den,
                                                     const uint8_t* right_num,
                                                     const uint8_t* right_den, uint8_t* out_num,
                                                     uint8_t* out_den) {
  return phx::mc::guarded([&]() {
    return phx::mc::spline::bernstein_product_1d_exact(left_degree, right_degree, word_limbs,
                                                       left_num, left_den, right_num, right_den,
                                                       out_num, out_den);
  });
}

PHX_MC_API int32_t phx_mc_bernstein_product_2d_exact(
    int32_t left_u, int32_t left_v, int32_t right_u, int32_t right_v, int32_t word_limbs,
    const uint8_t* left_num, const uint8_t* left_den, const uint8_t* right_num,
    const uint8_t* right_den, uint8_t* out_num, uint8_t* out_den) {
  return phx::mc::guarded([&]() {
    return phx::mc::spline::bernstein_product_2d_exact(left_u, left_v, right_u, right_v, word_limbs,
                                                       left_num, left_den, right_num, right_den,
                                                       out_num, out_den);
  });
}

PHX_MC_API int32_t phx_mc_tspline_junction_extensions(
    int64_t vertex_count, const int64_t* vertex_uv, int64_t edge_count, const int32_t* edge_verts,
    const uint8_t* edge_axis, const int64_t* domain_uv, int64_t max_extensions,
    int64_t* out_extension_count, phx_mc_tspline_extension* out_extensions,
    int32_t* out_analysis_suitable) {
  return phx::mc::guarded([&]() {
    return phx::mc::spline::tspline_junction_extensions(
        vertex_count, vertex_uv, edge_count, edge_verts, edge_axis, domain_uv, max_extensions,
        out_extension_count, out_extensions, out_analysis_suitable);
  });
}

PHX_MC_API int32_t phx_mc_tspline_verify_trace_continuity(
    int64_t piece_count, int32_t continuity_order, int32_t word_limbs,
    const uint8_t* piece_bounds_num, const uint8_t* piece_bounds_den,
    const int64_t* piece_row_offsets, const int32_t* anchor_rows, const uint8_t* ops_num,
    const uint8_t* ops_den, int32_t* out_continuous) {
  return phx::mc::guarded([&]() {
    return phx::mc::spline::tspline_verify_trace_continuity(
        piece_count, continuity_order, word_limbs, piece_bounds_num, piece_bounds_den,
        piece_row_offsets, anchor_rows, ops_num, ops_den, out_continuous);
  });
}

PHX_MC_API int32_t phx_mc_tspline_piece_jacobian_bounds(
    int64_t piece_count, int32_t ambient_dim, int32_t word_limbs,
    const uint8_t* homogeneous_pieces_num, const uint8_t* homogeneous_pieces_den,
    const uint8_t* piece_widths_num, const uint8_t* piece_widths_den, int32_t* out_denom_positive,
    uint8_t* out_piece_valid, uint8_t* out_piece_denom_lower_num,
    uint8_t* out_piece_denom_lower_den, uint8_t* out_deriv_lower_num, uint8_t* out_deriv_lower_den,
    uint8_t* out_deriv_upper_num, uint8_t* out_deriv_upper_den) {
  return phx::mc::guarded([&]() {
    return phx::mc::spline::tspline_piece_jacobian_bounds(
        piece_count, ambient_dim, word_limbs, homogeneous_pieces_num, homogeneous_pieces_den,
        piece_widths_num, piece_widths_den, out_denom_positive, out_piece_valid,
        out_piece_denom_lower_num, out_piece_denom_lower_den, out_deriv_lower_num,
        out_deriv_lower_den, out_deriv_upper_num, out_deriv_upper_den);
  });
}

PHX_MC_API int32_t phx_mc_tspline_solve_local_transfer(int32_t rows, int32_t cols,
                                                       int32_t rhs_count, int32_t word_limbs,
                                                       const uint8_t* a_num, const uint8_t* a_den,
                                                       const uint8_t* b_num, const uint8_t* b_den,
                                                       int32_t* out_rank, int32_t* out_consistent,
                                                       uint8_t* out_x_num, uint8_t* out_x_den) {
  return phx::mc::guarded([&]() {
    return phx::mc::spline::tspline_solve_local_transfer(rows, cols, rhs_count, word_limbs, a_num,
                                                         a_den, b_num, b_den, out_rank,
                                                         out_consistent, out_x_num, out_x_den);
  });
}

}  // extern "C"
