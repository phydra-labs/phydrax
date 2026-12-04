// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Internal C++ declarations for ASTS2D bicubic T-spline topology ray marching,
// cross-piece trace continuity certification, piece Jacobian bounds, and local
// exact basis-transfer solving.
#pragma once

#include <cstdint>

#include "phx_tspline.h"

namespace phx::mc::spline {

int32_t tspline_junction_extensions(int64_t vertex_count, const int64_t* vertex_uv,
                                    int64_t edge_count, const int32_t* edge_verts,
                                    const uint8_t* edge_axis, const int64_t* domain_uv,
                                    int64_t max_extensions, int64_t* out_extension_count,
                                    phx_mc_tspline_extension* out_extensions,
                                    int32_t* out_analysis_suitable);

int32_t tspline_verify_trace_continuity(int64_t piece_count, int32_t continuity_order,
                                        int32_t word_limbs, const uint8_t* piece_bounds_num,
                                        const uint8_t* piece_bounds_den,
                                        const int64_t* piece_row_offsets,
                                        const int32_t* anchor_rows, const uint8_t* ops_num,
                                        const uint8_t* ops_den, int32_t* out_continuous);

int32_t tspline_piece_jacobian_bounds(int64_t piece_count, int32_t ambient_dim, int32_t word_limbs,
                                      const uint8_t* homogeneous_pieces_num,
                                      const uint8_t* homogeneous_pieces_den,
                                      const uint8_t* piece_widths_num,
                                      const uint8_t* piece_widths_den, int32_t* out_denom_positive,
                                      uint8_t* out_piece_valid, uint8_t* out_piece_denom_lower_num,
                                      uint8_t* out_piece_denom_lower_den,
                                      uint8_t* out_deriv_lower_num, uint8_t* out_deriv_lower_den,
                                      uint8_t* out_deriv_upper_num, uint8_t* out_deriv_upper_den);

int32_t tspline_solve_local_transfer(int32_t rows, int32_t cols, int32_t rhs_count,
                                     int32_t word_limbs, const uint8_t* a_num, const uint8_t* a_den,
                                     const uint8_t* b_num, const uint8_t* b_den, int32_t* out_rank,
                                     int32_t* out_consistent, uint8_t* out_x_num,
                                     uint8_t* out_x_den);

}  // namespace phx::mc::spline
