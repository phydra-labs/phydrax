/*
 * Copyright © 2026 PHYDRA, Inc. All rights reserved.
 *
 * Layer 0 (Foundation) plain C ABI for filtered directed-interval algebraic
 * certification (sparse multivariate polynomial evaluation, Smale alpha
 * enclosure, Krawczyk operator, preconditioned continuation tube screening)
 * and checked bounded-limb exact integer Smith Normal Form with elementary
 * unimodular trace recording and replay.
 *
 * Every floating-point decision uses outward-rounded binary64 interval
 * arithmetic under gradual round-to-nearest-even without FP contraction,
 * returning CERTIFIED_TRUE, CERTIFIED_FALSE, or UNDECIDED (never contradicting
 * exact rational proof). Every wide-integer operation is overflow-checked and
 * reports PHX_MC_RANGE_ERROR on limb overflow so callers can escalate cleanly.
 */
#ifndef PHX_ALGEBRAIC_CERT_H
#define PHX_ALGEBRAIC_CERT_H

#include "phx_geom_base.h"

#ifdef __cplusplus
extern "C" {
#endif

enum phx_mc_cert_decision {
  PHX_MC_CERT_UNDECIDED = 0,
  PHX_MC_CERT_TRUE = 1,
  PHX_MC_CERT_FALSE = 2
};

/* Outward-rounded binary64 interval evaluation of a sparse multivariate
 * polynomial system f: R^v -> R^m with `term_count` terms:
 *   f_e(x) = sum_{t: eq[t]==e} c_t * prod_j x_j^{exp[t, j]}.
 * `coeff_lower` and `coeff_upper` enclose each term coefficient.
 * `value_lower`/`value_upper` (length `variable_count`) define the box for f.
 * If `deriv_lower`/`deriv_upper` are non-null:
 *   - when `jac_lower`/`jac_upper` are non-null, writes the (equation_count,
 *     variable_count) row-major Jacobian enclosure over `deriv_box`;
 *   - when `hess_lower`/`hess_upper` are non-null, writes the (equation_count,
 *     variable_count, variable_count) row-major Hessian enclosure over `deriv_box`.
 */
PHX_MC_API int32_t phx_mc_algebraic_poly_eval_interval(
    int32_t equation_count, int32_t variable_count, int64_t term_count,
    const int32_t* equation_indices, const int32_t* exponents, const double* coeff_lower,
    const double* coeff_upper, const double* value_lower, const double* value_upper,
    const double* deriv_lower, const double* deriv_upper, double* out_val_lower,
    double* out_val_upper, double* out_jac_lower, double* out_jac_upper, double* out_hess_lower,
    double* out_hess_upper);

/* Filtered directed-interval Smale alpha-theory certification for a square
 * system of dimension `n` at a binary64 real or complex point.
 * `coeff_imag` and `point_imag` may be null for purely real inputs.
 * When `*decision` is PHX_MC_CERT_TRUE or PHX_MC_CERT_FALSE, the verdict is
 * guaranteed to agree with the exact algebraic decision alpha < alpha_0 where
 * alpha_0 = (13 - 3*sqrt(17)) / 4, `*beta_sq_upper` is a rigorous upper bound
 * on beta^2 = ||J^{-1} f(x)||_2^2, and `out_orders[0..*gamma_count)` /
 * `out_gamma_power_upper[0..*gamma_count)` hold certified upper bounds on
 * gamma_k^{2(k-1)} for every present higher derivative order k >= 2.
 * Returns PHX_MC_CAPACITY_EXCEEDED if `gamma_capacity` is smaller than the
 * distinct higher-order count (writing the required count into `*gamma_count`).
 */
PHX_MC_API int32_t phx_mc_algebraic_smale_alpha_cert(
    int32_t n, int64_t term_count, const int32_t* equation_indices, const int32_t* exponents,
    const double* coeff_real, const double* coeff_imag, const double* point_real,
    const double* point_imag, int32_t gamma_capacity, int32_t* decision, double* beta_sq_upper,
    int32_t* gamma_count, int32_t* out_orders, double* out_gamma_power_upper);

/* Filtered directed-interval Krawczyk operator certification for a real square
 * polynomial system over the exact box X = [center - radius, center + radius].
 * If `preconditioner` is null, computes a deterministic partial-pivoting binary64
 * inverse of J(center); otherwise uses the caller-supplied row-major (n, n) Y.
 * `out_image_lower`/`out_image_upper` receive a rigorous outer enclosure of
 * K(X) = center - Y f(center) + (I - Y [J](X))(X - center).
 * `*decision` is PHX_MC_CERT_TRUE only when K(X) is strictly inside int(X),
 * PHX_MC_CERT_FALSE only when center - Y f(center) is proven outside int(X),
 * and PHX_MC_CERT_UNDECIDED otherwise.
 */
PHX_MC_API int32_t phx_mc_algebraic_krawczyk_cert(int32_t n, int64_t term_count,
                                                  const int32_t* equation_indices,
                                                  const int32_t* exponents,
                                                  const double* coefficients, const double* center,
                                                  const double* radius,
                                                  const double* preconditioner, int32_t* decision,
                                                  double* out_image_lower, double* out_image_upper);

/* Directed-interval preconditioned continuation tube enclosure for a system
 * F(x, t) = 0 of `equation_count` equations in `equation_count + 1` variables.
 * `unknown_columns` (length `equation_count`) maps unknown order to variable
 * indices in [0, equation_count]; `param_column` is the remaining variable.
 * `param_lower`/`param_upper` enclose the parameter interval, `box_lower`/
 * `box_upper` (length `equation_count`) enclose the unknown box, and
 * `precond_lower`/`precond_upper` (row-major n x n) enclose the preconditioner R.
 * The six optional enclosure arrays `center_lower`/`center_upper`,
 * `radius_lower`/`radius_upper`, and `weight_lower`/`weight_upper` (each of
 * length `equation_count`) must be either all null (in which case `box_lower`
 * and `box_upper` are treated as exact binary64 box endpoints) or all non-null
 * outward-rounded enclosures of the exact rational center, radius, and
 * contraction weights (`radius` when nonzero, `1` for point coordinates).
 * Sets `*decision` to PHX_MC_CERT_TRUE if rigorous outer bounds certify both
 * theta < 1 and K(box) <= box; PHX_MC_CERT_FALSE only when sound interval
 * enclosures over the ENTIRE parameter interval `[param_lower, param_upper]`
 * prove exact theta >= 1 or |R f(center)| + spread_lower > radius_upper; else
 * PHX_MC_CERT_UNDECIDED. Also writes rigorous enclosures `[theta_lower,
 * theta_upper]` and outer image bounds `out_image_lower`/`out_image_upper`.
 */
PHX_MC_API int32_t phx_mc_algebraic_continuation_tube(
    int32_t equation_count, int64_t term_count, const int32_t* equation_indices,
    const int32_t* exponents, const double* coeff_lower, const double* coeff_upper,
    const int32_t* unknown_columns, int32_t param_column, double param_lower, double param_upper,
    const double* box_lower, const double* box_upper, const double* center_lower,
    const double* center_upper, const double* radius_lower, const double* radius_upper,
    const double* weight_lower, const double* weight_upper, const double* precond_lower,
    const double* precond_upper, int32_t* decision, double* theta_lower, double* theta_upper,
    double* out_image_lower, double* out_image_upper);

/* ------------------------------------------- checked wide_integer SNF */

enum phx_mc_snf_op_kind {
  PHX_MC_SNF_ROW_SWAP = 0,
  PHX_MC_SNF_COL_SWAP = 1,
  PHX_MC_SNF_ROW_ADD = 2,
  PHX_MC_SNF_COL_ADD = 3,
  PHX_MC_SNF_ROW_NEGATE = 4
};

enum phx_mc_snf_limit_kind {
  PHX_MC_SNF_LIMIT_NONE = 0,
  PHX_MC_SNF_LIMIT_OPERATIONS = 1,
  PHX_MC_SNF_LIMIT_ENTRIES = 2,
  PHX_MC_SNF_LIMIT_BITS = 3
};

typedef struct phx_mc_snf_work_limits {
  int64_t max_entries;
  int64_t max_operations;
  int64_t max_bits;
  int64_t initial_operations;
  int64_t initial_peak_bits;
  int64_t initial_peak_dense_entries;
  int64_t initial_trace_entries;
} phx_mc_snf_work_limits;

typedef struct phx_mc_snf_work_stats {
  int64_t operations;
  int64_t peak_bits;
  int64_t peak_dense_entries;
  int64_t trace_entries;
  int32_t limit_hit;
} phx_mc_snf_work_stats;

/* Checked wide-integer Smith Normal Form reduction and elementary trace replay.
 * Uses little-endian two's-complement words of `8 * word_limbs` bytes with
 * `word_limbs` in {4, 8, 16}.
 * - If `replay_count < 0`, runs the canonical smallest-pivot Smith reduction
 *   matching Python floor-division semantics and optionally records elementary
 *   operations into `out_trace_meta` (3 int32 per op: kind, target, source)
 *   and `out_trace_factors` (`8 * word_limbs` bytes per op).
 * - If `replay_count >= 0`, validates and replays the supplied operations and
 *   verifies that the final matrix is in canonical Smith Normal Form.
 * Returns:
 *   PHX_MC_OK on completion;
 *   PHX_MC_RANGE_ERROR if any intermediate overflows the checked `WideInt` width;
 *   PHX_MC_CAPACITY_EXCEEDED if either a resource cap in `work_limits` was hit
 *     (`out_stats->limit_hit != PHX_MC_SNF_LIMIT_NONE`) or `trace_capacity`
 *     is smaller than the recorded trace length (`*out_trace_count` receives
 *     the required length, `limit_hit == PHX_MC_SNF_LIMIT_NONE`);
 *   PHX_MC_INVALID_INPUT if a replay operation is malformed or fails to produce
 *     Smith form.
 */
PHX_MC_API int32_t phx_mc_exact_integer_snf(
    int64_t rows, int64_t cols, int32_t word_limbs, const uint8_t* input_matrix,
    int32_t compute_left_inverse, int32_t compute_right_inverse, int32_t record_trace,
    int64_t replay_count, const int32_t* replay_meta, const uint8_t* replay_factors,
    const phx_mc_snf_work_limits* work_limits, uint8_t* out_diagonal, uint8_t* out_left,
    uint8_t* out_right, uint8_t* out_left_inverse, uint8_t* out_right_inverse, int64_t* out_rank,
    int64_t trace_capacity, int64_t* out_trace_count, int32_t* out_trace_meta,
    uint8_t* out_trace_factors, phx_mc_snf_work_stats* out_stats);

/* Checked wide-integer matrix multiplication C = A @ B with optional
 * _IntegerWork accounting (`work_limits` nullable). Returns PHX_MC_RANGE_ERROR
 * on limb overflow or PHX_MC_CAPACITY_EXCEEDED if a work limit is exceeded.
 */
PHX_MC_API int32_t phx_mc_exact_integer_matmul(int64_t rows, int64_t inner, int64_t cols,
                                               int32_t word_limbs, const uint8_t* left_matrix,
                                               const uint8_t* right_matrix,
                                               const phx_mc_snf_work_limits* work_limits,
                                               uint8_t* out_matrix,
                                               phx_mc_snf_work_stats* out_stats);

#ifdef __cplusplus
}
#endif

#endif /* PHX_ALGEBRAIC_CERT_H */
