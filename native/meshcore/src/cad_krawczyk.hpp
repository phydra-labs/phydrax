// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Certified Krawczyk interval Newton operators (1D-6D) and SSI tangency
// singularity deflation over CadGeometry. Every interval operation is
// outward-rounded binary64 arithmetic without platform libm or extended precision,
// requiring round-to-nearest with gradual underflow (GradualNearestScope).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <type_traits>

#include "cad_geometry.hpp"
#include "directed_interval.hpp"
#include "phydrax_meshcore.h"

namespace phx::mc::cad {

using Interval = phx::mc::remesh::Interval;

inline constexpr int32_t kMaxKrawczykDim = 6;
inline constexpr int32_t kMaxDenseSolveDim = 10;

// ------------------------------------------------ outward-rounded intervals

inline Interval interval_neg(const Interval& a) noexcept { return {-a.upper, -a.lower}; }

inline Interval interval_sq(const Interval& a) noexcept {
  if (std::isnan(a.lower) || std::isnan(a.upper)) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    return {nan, nan};
  }
  if (a.lower >= 0.0) {
    return {geometry::next_down(a.lower * a.lower), geometry::next_up(a.upper * a.upper)};
  }
  if (a.upper <= 0.0) {
    return {geometry::next_down(a.upper * a.upper), geometry::next_up(a.lower * a.lower)};
  }
  const double m = remesh::greatest(-a.lower, a.upper);
  return {0.0, geometry::next_up(m * m)};
}

inline bool interval_div(const Interval& a, const Interval& b, Interval& out) noexcept {
  if (!remesh::finite(a) || !remesh::finite(b)) return false;
  if (b.lower <= 0.0 && b.upper >= 0.0) return false;
  const double q[4] = {a.lower / b.lower, a.lower / b.upper, a.upper / b.lower, a.upper / b.upper};
  const double lo = remesh::least(q[0], q[1], q[2], q[3]);
  const double hi = remesh::greatest(q[0], q[1], q[2], q[3]);
  if (std::isnan(lo) || std::isnan(hi)) return false;
  out = {geometry::next_down(lo), geometry::next_up(hi)};
  return remesh::finite(out);
}

inline bool interval_sqrt(const Interval& a, Interval& out) noexcept {
  if (!remesh::finite(a) || a.lower < 0.0) return false;
  out = {a.lower > 0.0 ? geometry::next_down(std::sqrt(a.lower)) : 0.0,
         a.upper > 0.0 ? geometry::next_up(std::sqrt(a.upper)) : 0.0};
  return remesh::finite(out);
}

inline bool interval_intersect(const Interval& a, const Interval& b, Interval& out) noexcept {
  if (std::isnan(a.lower) || std::isnan(a.upper) || std::isnan(b.lower) || std::isnan(b.upper)) {
    return false;
  }
  const double lo = remesh::greatest(a.lower, b.lower);
  const double hi = remesh::least(a.upper, b.upper);
  if (!(lo <= hi)) return false;
  out = {lo, hi};
  return true;
}

inline Interval interval_hull(const Interval& a, const Interval& b) noexcept {
  if (std::isnan(a.lower) || std::isnan(a.upper) || std::isnan(b.lower) || std::isnan(b.upper)) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    return {nan, nan};
  }
  return {remesh::least(a.lower, b.lower), remesh::greatest(a.upper, b.upper)};
}

inline double interval_midpoint(const Interval& a) noexcept {
  if (!remesh::finite(a)) return std::numeric_limits<double>::quiet_NaN();
  return std::clamp(std::midpoint(a.lower, a.upper), a.lower, a.upper);
}

inline double interval_width_upper(const Interval& a) noexcept {
  return geometry::next_up(a.upper - a.lower);
}

inline bool interval_contains_zero(const Interval& a) noexcept {
  return a.lower <= 0.0 && a.upper >= 0.0;
}

// Matrix/vector interval operations for dimensions 1..kMaxKrawczykDim (row-major).
void interval_mat_vec(int32_t dim, const double* mat, const Interval* vec, Interval* out) noexcept;
void interval_mat_mat(int32_t dim, const double* mat, const Interval* rhs, Interval* out) noexcept;
void interval_residual_identity(int32_t dim, const double* preconditioner, const Interval* jacobian,
                                Interval* residual) noexcept;
double interval_inf_norm(int32_t dim, const Interval* matrix) noexcept;

// --------------------------------------------------- binary64 linear algebra

// Solves A x = b for 1 <= dim <= kMaxDenseSolveDim via partial-pivoting Gaussian elimination.
bool solve_dense_linear(int32_t dim, const double* matrix, const double* rhs,
                        double* solution) noexcept;

// Computes approximate inverse Y ~= A^-1 for 1 <= dim <= kMaxKrawczykDim.
bool invert_dense_matrix(int32_t dim, const double* matrix, double* inverse) noexcept;

// ------------------------------------------------------ Krawczyk core types

enum class KrawczykStatus : int32_t {
  kEmpty = 0,
  kUnique = 1,
  kContracted = 2,
  kUnresolved = 3,
};

struct KrawczykBox {
  int32_t dim = 0;
  double lower[kMaxKrawczykDim]{};
  double upper[kMaxKrawczykDim]{};
  double midpoint[kMaxKrawczykDim]{};
  double preconditioner[kMaxKrawczykDim * kMaxKrawczykDim]{};
  double contraction = std::numeric_limits<double>::infinity();
  KrawczykStatus status = KrawczykStatus::kUnresolved;
};

namespace krawczyk_detail {
using EvalCallback = bool (*)(const void* context, const double* lo, const double* hi,
                              bool need_jacobian, Interval* f_out, Interval* j_out);

KrawczykStatus krawczyk_step_erased(int32_t dim, const double* box_lo, const double* box_hi,
                                    const void* context, EvalCallback callback, KrawczykBox& out);

KrawczykStatus krawczyk_polish_erased(int32_t dim, const double* box_lo, const double* box_hi,
                                      int32_t max_iterations, const void* context,
                                      EvalCallback callback, KrawczykBox& out);
}  // namespace krawczyk_detail

// Generic Krawczyk step on a box [box_lo, box_hi] of dimension 1..6.
// eval_fn signature:
//   bool eval_fn(const double* lo, const double* hi, bool need_jacobian,
//                Interval* f_out, Interval* j_out)
// When f_out != nullptr, writes F([lo, hi]) to f_out[0..dim-1].
// When need_jacobian && j_out != nullptr, writes row-major J([lo, hi]) to j_out[0..dim*dim-1].
template <class EvalFn>
KrawczykStatus krawczyk_step(int32_t dim, const double* box_lo, const double* box_hi,
                             EvalFn&& eval_fn, KrawczykBox& out) {
  auto* fn_ptr = std::addressof(eval_fn);
  return krawczyk_detail::krawczyk_step_erased(
      dim, box_lo, box_hi, fn_ptr,
      [](const void* context, const double* lo, const double* hi, bool need_jacobian,
         Interval* f_out, Interval* j_out) -> bool {
        return (*static_cast<std::remove_reference_t<EvalFn>*>(const_cast<void*>(context)))(
            lo, hi, need_jacobian, f_out, j_out);
      },
      out);
}

// Runs up to max_iterations Krawczyk contraction steps starting from [box_lo, box_hi].
// Preserves kUnique once certified and tightens the certified enclosure until convergence.
template <class EvalFn>
KrawczykStatus krawczyk_polish(int32_t dim, const double* box_lo, const double* box_hi,
                               int32_t max_iterations, EvalFn&& eval_fn, KrawczykBox& out) {
  auto* fn_ptr = std::addressof(eval_fn);
  return krawczyk_detail::krawczyk_polish_erased(
      dim, box_lo, box_hi, max_iterations, fn_ptr,
      [](const void* context, const double* lo, const double* hi, bool need_jacobian,
         Interval* f_out, Interval* j_out) -> bool {
        return (*static_cast<std::remove_reference_t<EvalFn>*>(const_cast<void*>(context)))(
            lo, hi, need_jacobian, f_out, j_out);
      },
      out);
}

// --------------------------------------- CAD interval evaluation utilities

void bind_interval_workspace(IntervalEvaluationWorkspace& ws, const double* coeff_lo,
                             const double* coeff_hi, int64_t coeff_count) noexcept;

// Evaluates interval jets trying direct_template=true first for tight Taylor
// enclosures on template nodes, falling back to direct_template=false.
bool eval_interval_jets_tight(const CadGeometry& geom, int32_t node, const double* input_lo,
                              const double* input_hi, int order, double* out_lo, double* out_hi,
                              IntervalEvaluationWorkspace& ws);

// -------------------------------------- specialized CAD Krawczyk evaluators

// (a) 2D p-curve intersection: pcurve1(t1) - pcurve2(t2) - periodic_shift = 0.
// periodic_shift may be null (treated as zero).
KrawczykStatus krawczyk_trim_curves_2d(const CadGeometry& geom, int32_t pcurve1, int32_t pcurve2,
                                       const double box_lo[2], const double box_hi[2],
                                       const double* periodic_shift,
                                       IntervalEvaluationWorkspace& ws, KrawczykBox& out);

// (b) 2D orthogonal point projection onto surface: (S(u,v)-p).Su = 0, (S(u,v)-p).Sv = 0.
KrawczykStatus krawczyk_point_projection_2d(const CadGeometry& geom, int32_t surf_node,
                                            const double point[3], const double box_lo[2],
                                            const double box_hi[2],
                                            IntervalEvaluationWorkspace& ws, KrawczykBox& out);

// (c) 3D curve-surface intersection: C(t) - S(u, v) = 0, unknowns (t, u, v).
KrawczykStatus krawczyk_curve_surface_3d(const CadGeometry& geom, int32_t curve_node,
                                         int32_t surf_node, const double box_lo[3],
                                         const double box_hi[3], IntervalEvaluationWorkspace& ws,
                                         KrawczykBox& out);

// (d) 3D SSI slice / tube: S1(u1,v1) - S2(u2,v2) = 0 with fixed_axis in {0,1,2,3}
// held in [fixed_lo, fixed_hi] and the remaining 3 coordinates in [box_lo, box_hi].
KrawczykStatus krawczyk_ssi_slice_3d(const CadGeometry& geom, int32_t surf1, int32_t surf2,
                                     int32_t fixed_axis, double fixed_lo, double fixed_hi,
                                     const double box_lo[3], const double box_hi[3],
                                     IntervalEvaluationWorkspace& ws, KrawczykBox& out);

inline KrawczykStatus krawczyk_ssi_slice_3d(const CadGeometry& geom, int32_t surf1, int32_t surf2,
                                            int32_t fixed_axis, double fixed_value,
                                            const double box_lo[3], const double box_hi[3],
                                            IntervalEvaluationWorkspace& ws, KrawczykBox& out) {
  return krawczyk_ssi_slice_3d(geom, surf1, surf2, fixed_axis, fixed_value, fixed_value, box_lo,
                               box_hi, ws, out);
}

// (e) 5D rolling-ball blend: unknowns (u1, v1, u2, v2, s).
//   F[0..2] = (S1(u1,v1) + radius1 * N1) - (S2(u2,v2) + radius2 * N2) = 0
//   F[3]    = (C - Gamma(s)) . Gamma'(s) = 0  (C = S1 + radius1 * N1; when spine_curve < 0,
//             Gamma(s) = p_ref + s * t_ref)
//   F[4]    = (s - fixed_s) = 0 when fix_spine_param is true, else (C - p_ref) . t_ref = 0.
struct RollingBallConfig {
  int32_t surf1 = -1;
  int32_t surf2 = -1;
  double radius1 = 0.0;
  double radius2 = 0.0;
  int32_t spine_curve = -1;
  double p_ref[3]{};
  double t_ref[3]{};
  bool fix_spine_param = true;
  double fixed_s = 0.0;
};

KrawczykStatus krawczyk_rolling_ball_5d(const CadGeometry& geom, const RollingBallConfig& config,
                                        const double box_lo[5], const double box_hi[5],
                                        IntervalEvaluationWorkspace& ws, KrawczykBox& out);

// (f) 6D triple-surface intersection: S1 - S2 = 0, S1 - S3 = 0,
// unknowns (u1, v1, u2, v2, u3, v3).
KrawczykStatus krawczyk_triple_surface_6d(const CadGeometry& geom, int32_t surf1, int32_t surf2,
                                          int32_t surf3, const double box_lo[6],
                                          const double box_hi[6], IntervalEvaluationWorkspace& ws,
                                          KrawczykBox& out);

// --------------------------------------------------- singularity deflation

enum class SingularityKind : int32_t {
  kNone = 0,
  kElliptic = 1,
  kHyperbolic = 2,
  kParabolic = 3,
  kUnresolved = 4,
};

struct SsiSingularity {
  double q[4]{};
  double point[3]{};
  double normal[3]{};
  double branch_tangents[2][4]{};
  SingularityKind kind = SingularityKind::kUnresolved;
  bool certified = false;
};

// Deflates and classifies a surface-surface tangency singularity near q_init
// inside [box_lo, box_hi] using augmented Newton + 4D Krawczyk certification
// and exact relative second fundamental form II_1 - II_2 in the common tangent plane.
int32_t deflate_ssi_singularity(const CadGeometry& geom, int32_t s1, int32_t s2,
                                const double q_init[4], const double box_lo[4],
                                const double box_hi[4], const double* coeff_lo,
                                const double* coeff_hi, int64_t coeff_count,
                                SsiSingularity& out);

// Workspace-reusing overload for callers running many deflations in a loop.
int32_t deflate_ssi_singularity(const CadGeometry& geom, int32_t s1, int32_t s2,
                                const double q_init[4], const double box_lo[4],
                                const double box_hi[4], const double* coeff_lo,
                                const double* coeff_hi, int64_t coeff_count,
                                EvaluationWorkspace& pt_ws, IntervalEvaluationWorkspace& iv_ws,
                                SsiSingularity& out);

}  // namespace phx::mc::cad
