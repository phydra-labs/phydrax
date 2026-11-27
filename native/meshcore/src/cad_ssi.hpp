// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Phase 2 Surface-Surface Intersection (SSI) over CadGeometry:
// - Coincident / overlapping curved surface certification
// - Exact algebraic reductions & Sturm sequence root isolation for Tori & Quadrics
// - Certified Gauss-map loop exclusion + 4x4 critical-point Krawczyk loop detection
// - Boundary iso-parametric seeding via 3D Krawczyk root isolation
// - Certified singularity deflation (Elliptic / Hyperbolic X-crossing / Parabolic tracing)
// - Arc-length dominant-axis certified marching, periodic wrapping, canonical sorting
// - Optional certified C2 cubic B-spline fitting with whole-domain interval bounds
// - Thread-safe CurvedSsiCallback bridge into brep_boolean_sessions
#pragma once

#include <cstdint>
#include <limits>
#include <vector>

#include "brep_boolean.hpp"
#include "cad_geometry.hpp"
#include "cad_krawczyk.hpp"
#include "cad_subdivide.hpp"
#include "phydrax_meshcore.h"

namespace phx::mc::cad {

enum class SsiStatus : int32_t {
  kComplete = 0,
  kEmpty = 1,
  kCoincident = 2,
  kUnresolved = 3,
};

struct SsiFittedSpline {
  int32_t degree = 3;
  std::vector<double> knots;
  std::vector<double> ctrl_3d;
  std::vector<double> ctrl_uv1;
  std::vector<double> ctrl_uv2;
  double certified_position_bound = std::numeric_limits<double>::infinity();
  double certified_angular_bound = std::numeric_limits<double>::infinity();
  bool certified = false;
};

struct SsiBranchResult {
  SsiBranch branch;
  SsiFittedSpline fitted;
  bool has_fitted = false;
  int32_t start_singularity = -1;
  int32_t end_singularity = -1;
};

struct SsiOverlapCertificate {
  bool coincident = false;
  bool partial = false;
  int8_t normal_sign = 0;
  double max_residual_upper = std::numeric_limits<double>::infinity();
  double overlap_b1_lo[2]{};
  double overlap_b1_hi[2]{};
  double overlap_b2_lo[2]{};
  double overlap_b2_hi[2]{};
};

struct SsiOptions {
  double step_size = 0.05;
  int32_t max_steps = 4096;
  int32_t max_depth = 14;
  int32_t max_boxes = 4096;
  bool fit_splines = false;
  double fit_position_tolerance = 1e-6;
  double fit_angular_tolerance = 1e-4;
  uint32_t parallelism = 1;
};

struct SsiResult {
  SsiStatus status = SsiStatus::kEmpty;
  SsiOverlapCertificate overlap;
  std::vector<SsiBranchResult> branches;
  std::vector<SsiSingularity> singularities;
  std::vector<SsiBoxPair> unresolved;
};

struct SsiSeed {
  double q[4]{};
  bool is_singular_hint = false;
};

// Exact Sturm-sequence real-root isolation for a univariate polynomial
// P(t) = sum_k coeffs[k] * t^k over [lo, hi] (or the Cauchy root bound when lo > hi).
// Isolates both simple roots (from square-free part) and multiple/near-double roots
// (from P'(t) with small |P(t)|), returning sorted unique roots.
void isolate_polynomial_roots_sturm(const std::vector<double>& coeffs, double lo, double hi,
                                    std::vector<double>& roots,
                                    std::vector<bool>* is_multiple = nullptr);

// Certifies whether two surface patches overlap over a 2D coincident region via
// closed-form carrier equivalence and/or centered-form interval residual enclosure.
bool certify_coincident_surfaces(const CadGeometry& geom, int32_t s1, const double b1_lo[2],
                                 const double b1_hi[2], const double p1[2], int32_t s2,
                                 const double b2_lo[2], const double b2_hi[2], const double p2[2],
                                 const double* coeff_lo, const double* coeff_hi,
                                 int64_t coeff_count, SsiOverlapCertificate& out);

// Exact degree 4-8 algebraic reductions + Sturm root isolation for Torus x {Plane, Sphere,
// Cylinder, Cone, Torus} pairs. Appends verified/candidate seeds in [b1_lo,b1_hi] x [b2_lo,b2_hi].
void torus_algebraic_seeds(const CadGeometry& geom, int32_t s1, const double b1_lo[2],
                           const double b1_hi[2], const double p1[2], int32_t s2,
                           const double b2_lo[2], const double b2_hi[2], const double p2[2],
                           const double* coeff_lo, const double* coeff_hi, int64_t coeff_count,
                           std::vector<SsiSeed>& seeds);

// Exact quadric pencil discriminant det(lambda Q1 - Q2) + ruling discriminant degree 4-8
// Sturm root isolation for {Plane, Cylinder, Cone, Sphere} pairs.
void quadric_algebraic_seeds(const CadGeometry& geom, int32_t s1, const double b1_lo[2],
                             const double b1_hi[2], const double p1[2], int32_t s2,
                             const double b2_lo[2], const double b2_hi[2], const double p2[2],
                             const double* coeff_lo, const double* coeff_hi, int64_t coeff_count,
                             std::vector<SsiSeed>& seeds);

// Fits a C2 cubic B-spline (3D + paired UV1 & UV2 p-curves on one shared clamped knot vector)
// through a certified SSI branch and certifies whole-domain position and tangent-angle bounds
// across every span via outward-rounded interval jets.
bool fit_ssi_branch_spline(const CadGeometry& geom, int32_t s1, int32_t s2,
                           const double* coeff_lo, const double* coeff_hi, int64_t coeff_count,
                           const SsiBranch& branch, bool is_parabolic,
                           const SsiSingularity* start_sing, const SsiSingularity* end_sing,
                           const double p1[2], const double p2[2], double position_tolerance,
                           double angular_tolerance, SsiFittedSpline& out);

// Unified certified surface-surface intersection entry point.
// Outputs are canonically ordered and bit-identical across opts.parallelism = 1, 2, 4, 8, ...
int32_t intersect_surfaces(const CadGeometry& geom, int32_t s1, const double b1_lo[2],
                           const double b1_hi[2], const double p1[2], int32_t s2,
                           const double b2_lo[2], const double b2_hi[2], const double p2[2],
                           const double* coeff_lo, const double* coeff_hi, int64_t coeff_count,
                           const SsiOptions& opts, SsiResult& out);

// Builds a thread-safe brep::CurvedSsiCallback invoking intersect_surfaces for curved face pairs
// in brep::boolean_brep_sessions. Supports both shared (&geom_a == &geom_b) and distinct graphs.
phx::mc::brep::CurvedSsiCallback make_cad_ssi_callback(const CadGeometry& geom_a,
                                                       const CadGeometry& geom_b,
                                                       const SsiOptions& opts);

}  // namespace phx::mc::cad
