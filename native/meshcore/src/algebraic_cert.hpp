// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Internal C++ declarations for filtered directed-interval algebraic
// certification (Layer 0, phx_geom_base).
#pragma once

#include <cstdint>
#include <vector>

#include "directed_interval.hpp"
#include "phx_algebraic_cert.h"

namespace phx::mc::algebraic {

using Interval = phx::mc::remesh::Interval;

// Rigorous binary64 bracket of Smale's alpha_0 = (13 - 3 * sqrt(17)) / 4:
//   kAlpha0Lower < alpha_0 < kAlpha0Upper, adjacent binary64 values verified
//   against (13 - 4*x)^2 > 153 vs < 153 in exact integer arithmetic.
inline constexpr double kAlpha0Lower = 0x1.42e8e5f81c758p-3;
inline constexpr double kAlpha0Upper = 0x1.42e8e5f81c759p-3;

// Outward-rounded power x^e for nonnegative integer exponent e.
Interval interval_power(const Interval& x, int32_t exponent) noexcept;

// Outward-rounded product A * B where A is binary64 (rows x inner) and
// [B_lo, B_hi] is (inner x cols). Zero weights contribute exact zero.
void point_times_interval(int32_t rows, int32_t inner, int32_t cols, const double* matrix,
                          const double* b_lo, const double* b_hi, double* out_lo,
                          double* out_hi) noexcept;

// Outward-rounded product [A_lo, A_hi] * [B_lo, B_hi] for (rows x inner) * (inner x cols).
void interval_matmul(int32_t rows, int32_t inner, int32_t cols, const double* a_lo,
                     const double* a_hi, const double* b_lo, const double* b_hi, double* out_lo,
                     double* out_hi) noexcept;

// Deterministic partial-pivoting binary64 Gauss-Jordan matrix inversion for
// general dim >= 1 (delegates to deterministic::invert_small_matrix for dim <= 6).
bool invert_matrix_deterministic(int32_t dim, const double* matrix, double* inverse);

int32_t poly_eval_interval(int32_t equation_count, int32_t variable_count, int64_t term_count,
                           const int32_t* equation_indices, const int32_t* exponents,
                           const double* coeff_lower, const double* coeff_upper,
                           const double* value_lower, const double* value_upper,
                           const double* deriv_lower, const double* deriv_upper,
                           double* out_val_lower, double* out_val_upper, double* out_jac_lower,
                           double* out_jac_upper, double* out_hess_lower, double* out_hess_upper);

int32_t smale_alpha_cert(int32_t n, int64_t term_count, const int32_t* equation_indices,
                         const int32_t* exponents, const double* coeff_real,
                         const double* coeff_imag, const double* point_real,
                         const double* point_imag, int32_t gamma_capacity, int32_t* decision,
                         double* beta_sq_upper, int32_t* gamma_count, int32_t* out_orders,
                         double* out_gamma_power_upper);

int32_t krawczyk_cert(int32_t n, int64_t term_count, const int32_t* equation_indices,
                      const int32_t* exponents, const double* coefficients, const double* center,
                      const double* radius, const double* preconditioner, int32_t* decision,
                      double* out_image_lower, double* out_image_upper);

int32_t continuation_tube(int32_t equation_count, int64_t term_count,
                          const int32_t* equation_indices, const int32_t* exponents,
                          const double* coeff_lower, const double* coeff_upper,
                          const int32_t* unknown_columns, int32_t param_column, double param_lower,
                          double param_upper, const double* box_lower, const double* box_upper,
                          const double* precond_lower, const double* precond_upper,
                          int32_t* decision, double* theta_lower, double* theta_upper,
                          double* out_image_lower, double* out_image_upper);

}  // namespace phx::mc::algebraic
