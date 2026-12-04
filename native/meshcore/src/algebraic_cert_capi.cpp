// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// C ABI entry points for filtered directed-interval algebraic certification.
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "algebraic_cert.hpp"
#include "capi_guard.hpp"
#include "floating_point_mode.hpp"
#include "phx_algebraic_cert.h"

namespace phx::mc::algebraic {

int32_t continuation_tube_enclosed(
    int32_t equation_count, int64_t term_count, const int32_t* equation_indices,
    const int32_t* exponents, const double* coeff_lower, const double* coeff_upper,
    const int32_t* unknown_columns, int32_t param_column, double param_lower, double param_upper,
    const double* box_lower, const double* box_upper, const double* center_lower,
    const double* center_upper, const double* radius_lower, const double* radius_upper,
    const double* weight_lower, const double* weight_upper, const double* precond_lower,
    const double* precond_upper, int32_t* decision, double* theta_lower, double* theta_upper,
    double* out_image_lower, double* out_image_upper);

}  // namespace phx::mc::algebraic

namespace {

constexpr int32_t kMaxDegree = 1 << 20;

bool validate_sparse_support(int32_t equation_count, int32_t variable_count, int64_t term_count,
                             const int32_t* equation_indices, const int32_t* exponents) noexcept {
  if (equation_count < 1 || variable_count < 1 || term_count < 0) return false;
  if (!phx::mc::addressable(term_count, variable_count, sizeof(int32_t))) return false;
  if (term_count == 0) return true;
  if (equation_indices == nullptr || exponents == nullptr) return false;
  for (int64_t t = 0; t < term_count; ++t) {
    const int32_t eq = equation_indices[t];
    if (eq < 0 || eq >= equation_count) return false;
    const int32_t* row = exponents + t * variable_count;
    for (int32_t j = 0; j < variable_count; ++j) {
      if (row[j] < 0 || row[j] > kMaxDegree) return false;
    }
  }
  return true;
}

bool validate_intervals(int64_t count, const double* lower, const double* upper) noexcept {
  if (count == 0) return true;
  if (lower == nullptr || upper == nullptr) return false;
  for (int64_t i = 0; i < count; ++i) {
    if (!std::isfinite(lower[i]) || !std::isfinite(upper[i]) || lower[i] > upper[i]) {
      return false;
    }
  }
  return true;
}

bool validate_finite(int64_t count, const double* values) noexcept {
  if (count == 0) return true;
  if (values == nullptr) return false;
  for (int64_t i = 0; i < count; ++i) {
    if (!std::isfinite(values[i])) return false;
  }
  return true;
}

}  // namespace

extern "C" {

int32_t phx_mc_algebraic_poly_eval_interval(int32_t equation_count, int32_t variable_count,
                                            int64_t term_count, const int32_t* equation_indices,
                                            const int32_t* exponents, const double* coeff_lower,
                                            const double* coeff_upper, const double* value_lower,
                                            const double* value_upper, const double* deriv_lower,
                                            const double* deriv_upper, double* out_val_lower,
                                            double* out_val_upper, double* out_jac_lower,
                                            double* out_jac_upper, double* out_hess_lower,
                                            double* out_hess_upper) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (!validate_sparse_support(equation_count, variable_count, term_count, equation_indices,
                                 exponents) ||
        out_val_lower == nullptr || out_val_upper == nullptr) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if ((deriv_lower == nullptr) != (deriv_upper == nullptr)) return PHX_MC_INVALID_ARGUMENT;
    if ((out_jac_lower == nullptr) != (out_jac_upper == nullptr)) return PHX_MC_INVALID_ARGUMENT;
    if ((out_hess_lower == nullptr) != (out_hess_upper == nullptr)) return PHX_MC_INVALID_ARGUMENT;
    if ((out_jac_lower != nullptr || out_hess_lower != nullptr) && deriv_lower == nullptr) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (!phx::mc::addressable(equation_count, variable_count, sizeof(double))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (out_hess_lower != nullptr &&
        !phx::mc::addressable(static_cast<int64_t>(equation_count) * variable_count, variable_count,
                              sizeof(double))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (!validate_intervals(term_count, coeff_lower, coeff_upper) ||
        !validate_intervals(variable_count, value_lower, value_upper) ||
        (deriv_lower != nullptr && !validate_intervals(variable_count, deriv_lower, deriv_upper))) {
      return PHX_MC_NONFINITE_INPUT;
    }
    return phx::mc::algebraic::poly_eval_interval(
        equation_count, variable_count, term_count, equation_indices, exponents, coeff_lower,
        coeff_upper, value_lower, value_upper, deriv_lower, deriv_upper, out_val_lower,
        out_val_upper, out_jac_lower, out_jac_upper, out_hess_lower, out_hess_upper);
  });
}

int32_t phx_mc_algebraic_smale_alpha_cert(int32_t n, int64_t term_count,
                                          const int32_t* equation_indices, const int32_t* exponents,
                                          const double* coeff_real, const double* coeff_imag,
                                          const double* point_real, const double* point_imag,
                                          int32_t gamma_capacity, int32_t* decision,
                                          double* beta_sq_upper, int32_t* gamma_count,
                                          int32_t* out_orders, double* out_gamma_power_upper) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (!validate_sparse_support(n, n, term_count, equation_indices, exponents) ||
        gamma_capacity < 0 || decision == nullptr || beta_sq_upper == nullptr ||
        gamma_count == nullptr || point_real == nullptr) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (term_count > 0 && coeff_real == nullptr) return PHX_MC_INVALID_ARGUMENT;
    if (gamma_capacity > 0 && (out_orders == nullptr || out_gamma_power_upper == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (!phx::mc::addressable(static_cast<int64_t>(2) * n, static_cast<int64_t>(2) * n,
                              sizeof(double))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (!validate_finite(term_count, coeff_real) ||
        (coeff_imag != nullptr && !validate_finite(term_count, coeff_imag)) ||
        !validate_finite(n, point_real) ||
        (point_imag != nullptr && !validate_finite(n, point_imag))) {
      return PHX_MC_NONFINITE_INPUT;
    }
    return phx::mc::algebraic::smale_alpha_cert(
        n, term_count, equation_indices, exponents, coeff_real, coeff_imag, point_real, point_imag,
        gamma_capacity, decision, beta_sq_upper, gamma_count, out_orders, out_gamma_power_upper);
  });
}

int32_t phx_mc_algebraic_krawczyk_cert(int32_t n, int64_t term_count,
                                       const int32_t* equation_indices, const int32_t* exponents,
                                       const double* coefficients, const double* center,
                                       const double* radius, const double* preconditioner,
                                       int32_t* decision, double* out_image_lower,
                                       double* out_image_upper) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (!validate_sparse_support(n, n, term_count, equation_indices, exponents) ||
        center == nullptr || radius == nullptr || decision == nullptr ||
        out_image_lower == nullptr || out_image_upper == nullptr) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (term_count > 0 && coefficients == nullptr) return PHX_MC_INVALID_ARGUMENT;
    if (!phx::mc::addressable(n, n, sizeof(double))) return PHX_MC_INVALID_ARGUMENT;
    if (!validate_finite(term_count, coefficients) || !validate_finite(n, center) ||
        !validate_finite(n, radius)) {
      return PHX_MC_NONFINITE_INPUT;
    }
    for (int32_t i = 0; i < n; ++i) {
      if (!(radius[i] > 0.0)) return PHX_MC_INVALID_ARGUMENT;
    }
    if (preconditioner != nullptr &&
        !validate_finite(static_cast<int64_t>(n) * n, preconditioner)) {
      return PHX_MC_NONFINITE_INPUT;
    }
    return phx::mc::algebraic::krawczyk_cert(n, term_count, equation_indices, exponents,
                                             coefficients, center, radius, preconditioner, decision,
                                             out_image_lower, out_image_upper);
  });
}

int32_t phx_mc_algebraic_continuation_tube(
    int32_t equation_count, int64_t term_count, const int32_t* equation_indices,
    const int32_t* exponents, const double* coeff_lower, const double* coeff_upper,
    const int32_t* unknown_columns, int32_t param_column, double param_lower, double param_upper,
    const double* box_lower, const double* box_upper, const double* center_lower,
    const double* center_upper, const double* radius_lower, const double* radius_upper,
    const double* weight_lower, const double* weight_upper, const double* precond_lower,
    const double* precond_upper, int32_t* decision, double* theta_lower, double* theta_upper,
    double* out_image_lower, double* out_image_upper) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (equation_count < 1 || equation_count >= std::numeric_limits<int32_t>::max()) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const int32_t vars = equation_count + 1;
    if (!validate_sparse_support(equation_count, vars, term_count, equation_indices, exponents) ||
        unknown_columns == nullptr || box_lower == nullptr || box_upper == nullptr ||
        precond_lower == nullptr || precond_upper == nullptr || decision == nullptr ||
        theta_lower == nullptr || theta_upper == nullptr || out_image_lower == nullptr ||
        out_image_upper == nullptr) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const bool has_center_lo = center_lower != nullptr;
    const bool has_any_enclosure = has_center_lo || center_upper != nullptr ||
                                   radius_lower != nullptr || radius_upper != nullptr ||
                                   weight_lower != nullptr || weight_upper != nullptr;
    const bool has_all_enclosures = has_center_lo && center_upper != nullptr &&
                                    radius_lower != nullptr && radius_upper != nullptr &&
                                    weight_lower != nullptr && weight_upper != nullptr;
    if (has_any_enclosure && !has_all_enclosures) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (param_column < 0 || param_column >= vars) return PHX_MC_INVALID_ARGUMENT;
    if (!phx::mc::addressable(equation_count, vars, sizeof(double))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    // Verify unknown_columns and param_column form a permutation of [0, vars).
    std::vector<uint8_t> seen(static_cast<std::size_t>(vars), 0);
    seen[static_cast<std::size_t>(param_column)] = 1;
    for (int32_t i = 0; i < equation_count; ++i) {
      const int32_t col = unknown_columns[i];
      if (col < 0 || col >= vars || seen[static_cast<std::size_t>(col)] != 0) {
        return PHX_MC_INVALID_ARGUMENT;
      }
      seen[static_cast<std::size_t>(col)] = 1;
    }
    if (!std::isfinite(param_lower) || !std::isfinite(param_upper) || param_lower > param_upper ||
        !validate_intervals(term_count, coeff_lower, coeff_upper) ||
        !validate_intervals(equation_count, box_lower, box_upper) ||
        !validate_intervals(static_cast<int64_t>(equation_count) * equation_count, precond_lower,
                            precond_upper)) {
      return PHX_MC_NONFINITE_INPUT;
    }
    if (has_all_enclosures) {
      if (!validate_intervals(equation_count, center_lower, center_upper) ||
          !validate_intervals(equation_count, radius_lower, radius_upper) ||
          !validate_intervals(equation_count, weight_lower, weight_upper)) {
        return PHX_MC_NONFINITE_INPUT;
      }
      for (int32_t i = 0; i < equation_count; ++i) {
        if (radius_lower[i] < 0.0 || weight_lower[i] < 0.0 || !(weight_upper[i] > 0.0)) {
          return PHX_MC_INVALID_ARGUMENT;
        }
      }
    }
    return phx::mc::algebraic::continuation_tube_enclosed(
        equation_count, term_count, equation_indices, exponents, coeff_lower, coeff_upper,
        unknown_columns, param_column, param_lower, param_upper, box_lower, box_upper, center_lower,
        center_upper, radius_lower, radius_upper, weight_lower, weight_upper, precond_lower,
        precond_upper, decision, theta_lower, theta_upper, out_image_lower, out_image_upper);
  });
}

}  // extern "C"
