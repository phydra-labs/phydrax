/*
 * Copyright © 2026 PHYDRA, Inc. All rights reserved.
 *
 * Layer 1 (CAD) plain C ABI for B-Spline/NURBS Boehm knot insertion, Bezier
 * extraction (binary64, outward-rounded interval, and checked bounded-limb
 * exact rational), tensor Bernstein products, and analysis-suitable bicubic
 * T-spline topology/ray-marching, trace continuity, piece Jacobian bounds,
 * and local basis-transfer inclusion/solve kernels.
 *
 * Checked exact kernels operate on little-endian two's-complement words of
 * `8 * word_limbs` bytes (`word_limbs` in {4, 8, 16}) and report
 * PHX_MC_RANGE_ERROR on any checked limb overflow so callers can retry wider
 * limbs or escalate cleanly to arbitrary-precision Python Fraction /
 * RadicalElement arithmetic.
 */
#ifndef PHX_TSPLINE_H
#define PHX_TSPLINE_H

#include "phx_geom_base.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------- B-Spline Bezier extraction */

/* Binary64 Boehm knot-insertion Bezier extraction along axis 0 of a
 * (control_count, trailing_width) control array.
 * `knots` has length `control_count + degree + 1`.
 * Writes at most `max_spans` Bezier pieces into `out_pieces` of shape
 * `(span_count, degree + 1, trailing_width)` and `[lo, hi]` into
 * `out_span_bounds` of shape `(span_count, 2)`.
 * If `span_count > max_spans`, writes the required count into `*out_span_count`
 * and returns PHX_MC_CAPACITY_EXCEEDED.
 */
PHX_MC_API int32_t phx_mc_bspline_bezier_extract_f64(int64_t control_count, int64_t trailing_width,
                                                     int32_t degree, const double* knots,
                                                     const double* controls, int64_t max_spans,
                                                     int64_t* out_span_count, double* out_pieces,
                                                     double* out_span_bounds);

/* Outward-rounded interval Boehm knot-insertion Bezier extraction.
 * Every Boehm ratio and convex combination is rounded outward (never tightened
 * inward), matching `_insert_knot_bounds` / `bezier_refinement(..., control_upper=...)`.
 */
PHX_MC_API int32_t phx_mc_bspline_bezier_extract_interval(
    int64_t control_count, int64_t trailing_width, int32_t degree, const double* knots,
    const double* controls_lower, const double* controls_upper, int64_t max_spans,
    int64_t* out_span_count, double* out_pieces_lower, double* out_pieces_upper,
    double* out_span_bounds);

/* Exact checked wide-integer rational univariate span extraction matrix
 * of shape `(degree + 1, degree + 1)` (row = local control, col = Bernstein)
 * for one active knot span given `2 * degree + 2` local knots.
 * Each rational is stored as `(num, den)` with `den > 0` in `8 * word_limbs`
 * little-endian two's-complement bytes (`word_limbs` in {4, 8, 16}).
 * Returns PHX_MC_RANGE_ERROR on checked limb overflow.
 */
PHX_MC_API int32_t phx_mc_bspline_span_extract_exact(int32_t degree, int32_t word_limbs,
                                                     const uint8_t* local_knots_num,
                                                     const uint8_t* local_knots_den,
                                                     uint8_t* out_num, uint8_t* out_den);

/* Exact checked wide-integer rational univariate extraction of one single
 * B-spline basis function `basis_index` over `[lower, upper]` (matching
 * `_tspline._univariate_extraction`), writing `degree + 1` reduced rationals.
 */
PHX_MC_API int32_t phx_mc_bspline_basis_extract_exact(
    int64_t knot_count, int32_t degree, int64_t basis_index, int32_t word_limbs,
    const uint8_t* knots_num, const uint8_t* knots_den, const uint8_t* lower_num,
    const uint8_t* lower_den, const uint8_t* upper_num, const uint8_t* upper_den, uint8_t* out_num,
    uint8_t* out_den);

/* Exact checked wide-integer rational 1D Bernstein product of two nets of
 * degrees `left_degree` and `right_degree` (output length `left_degree + right_degree + 1`).
 */
PHX_MC_API int32_t phx_mc_bernstein_product_1d_exact(int32_t left_degree, int32_t right_degree,
                                                     int32_t word_limbs, const uint8_t* left_num,
                                                     const uint8_t* left_den,
                                                     const uint8_t* right_num,
                                                     const uint8_t* right_den, uint8_t* out_num,
                                                     uint8_t* out_den);

/* Exact checked wide-integer rational 2D tensor Bernstein product of two nets of
 * shapes `(left_u + 1, left_v + 1)` and `(right_u + 1, right_v + 1)` in row-major order.
 */
PHX_MC_API int32_t phx_mc_bernstein_product_2d_exact(
    int32_t left_u, int32_t left_v, int32_t right_u, int32_t right_v, int32_t word_limbs,
    const uint8_t* left_num, const uint8_t* left_den, const uint8_t* right_num,
    const uint8_t* right_den, uint8_t* out_num, uint8_t* out_den);

/* ------------------------------------------- ASTS2D T-Spline core */

/* Direction codes for T-junction missing_direction:
 * 0 = "left", 1 = "right", 2 = "down", 3 = "up".
 * Axis codes: 0 = "u", 1 = "v".
 */
typedef struct phx_mc_tspline_extension {
  int32_t junction_vertex_id;
  int32_t axis;
  int32_t missing_direction;
  int32_t backward_crossings;
  int32_t forward_crossings;
  int64_t segment[4]; /* (u0, u1, v0, v1) in scaled exact integer coordinates */
} phx_mc_tspline_extension;

/* T-junction ray marching and ASTS closed-segment non-intersection test over
 * scaled exact integer vertex coordinates `(U_i, V_i)` (with common positive
 * denominator D held by caller).
 * `vertex_uv` is `(vertex_count, 2)` int64, `edge_verts` is `(edge_count, 2)`
 * int32, `edge_axis` is `(edge_count,)` uint8 (0='u', 1='v'), `domain_uv` is
 * `[u0, u1, v0, v1]` int64.
 * Writes up to `max_extensions` entries into `out_extensions` and sets
 * `*out_extension_count` and `*out_analysis_suitable` (1 iff pairwise disjoint).
 * Returns PHX_MC_CAPACITY_EXCEEDED if `out_extension_count > max_extensions`.
 */
PHX_MC_API int32_t phx_mc_tspline_junction_extensions(
    int64_t vertex_count, const int64_t* vertex_uv, int64_t edge_count, const int32_t* edge_verts,
    const uint8_t* edge_axis, const int64_t* domain_uv, int64_t max_extensions,
    int64_t* out_extension_count, phx_mc_tspline_extension* out_extensions,
    int32_t* out_analysis_suitable);

/* Exact C^k cross-piece trace continuity certification for bicubic T-spline
 * extracted Bernstein pieces in checked wide-integer rational arithmetic.
 * `piece_bounds_num`/`piece_bounds_den` are `(piece_count, 4)` rationals.
 * Piece `p` has local rows `[piece_row_offsets[p], piece_row_offsets[p + 1])`;
 * each local row `r` owns global `anchor_rows[r]` and 16 exact Bernstein
 * coefficients `ops_num[r * 16 ..] / ops_den[r * 16 ..]`.
 * Sets `*out_continuous` to 1 iff every adjacent piece pair agrees on every
 * normal derivative `0..continuity_order` across all 4 cubic tangential nodes.
 * Returns PHX_MC_RANGE_ERROR on checked limb overflow.
 */
PHX_MC_API int32_t phx_mc_tspline_verify_trace_continuity(
    int64_t piece_count, int32_t continuity_order, int32_t word_limbs,
    const uint8_t* piece_bounds_num, const uint8_t* piece_bounds_den,
    const int64_t* piece_row_offsets, const int32_t* anchor_rows, const uint8_t* ops_num,
    const uint8_t* ops_den, int32_t* out_continuous);

/* Exact rational piece denominator lower bounds and per-piece rational
 * derivative bounds (du, dv per physical axis) for bicubic T-spline geometry
 * certification (`_bound_tspline_piece_jacobians`).
 * `homogeneous_pieces_num`/`den` have shape `(piece_count, 16, ambient_dim + 1)`.
 * `piece_widths_num`/`den` have shape `(piece_count, 2)` for `(u1 - u0, v1 - v0)`.
 * Writes:
 *   `out_denom_positive` (1 iff all piece denominators & squared denominators > 0),
 *   `out_piece_denom_lower_num`/`den` (length `piece_count`),
 *   `out_deriv_lower_num`/`den`, `out_deriv_upper_num`/`den` of shape
 *     `(piece_count, ambient_dim, 2)` (valid when piece denom_lower > 0 and sq_lower > 0;
 *     `out_piece_valid[p]` is 1 iff that piece contributed valid derivative bounds).
 * Returns PHX_MC_RANGE_ERROR on checked limb overflow.
 */
PHX_MC_API int32_t phx_mc_tspline_piece_jacobian_bounds(
    int64_t piece_count, int32_t ambient_dim, int32_t word_limbs,
    const uint8_t* homogeneous_pieces_num, const uint8_t* homogeneous_pieces_den,
    const uint8_t* piece_widths_num, const uint8_t* piece_widths_den, int32_t* out_denom_positive,
    uint8_t* out_piece_valid, uint8_t* out_piece_denom_lower_num,
    uint8_t* out_piece_denom_lower_den, uint8_t* out_deriv_lower_num, uint8_t* out_deriv_lower_den,
    uint8_t* out_deriv_upper_num, uint8_t* out_deriv_upper_den);

/* Exact checked wide-integer rational local dense solve A X = B for ASTS
 * local basis-transfer route extraction (overdetermined full-column-rank
 * systems of shape `(rows, cols)` with `rhs_count` right-hand columns).
 * Sets `*out_rank` and writes `(cols, rhs_count)` reduced rationals into
 * `out_x_num`/`out_x_den` when full column rank and consistent; sets
 * `*out_consistent = 0` if inconsistent or `*out_rank < cols` if rank-deficient.
 * Returns PHX_MC_RANGE_ERROR on checked limb overflow.
 */
PHX_MC_API int32_t phx_mc_tspline_solve_local_transfer(int32_t rows, int32_t cols,
                                                       int32_t rhs_count, int32_t word_limbs,
                                                       const uint8_t* a_num, const uint8_t* a_den,
                                                       const uint8_t* b_num, const uint8_t* b_den,
                                                       int32_t* out_rank, int32_t* out_consistent,
                                                       uint8_t* out_x_num, uint8_t* out_x_den);

#ifdef __cplusplus
}
#endif

#endif /* PHX_TSPLINE_H */
