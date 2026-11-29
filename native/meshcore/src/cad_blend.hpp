// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Certified rolling-ball (constant and variable-radius canal-surface envelope),
// G2 quintic, and two-distance / distance-angle chamfer blend engine over
// CadGeometry with whole-domain interval curvature-limit, position, G1/G2,
// regularity, and non-self-intersection certification.
#pragma once

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "cad_geometry.hpp"
#include "cad_krawczyk.hpp"

namespace phx::mc::cad {

enum class BlendProfileKind : int32_t {
  kCircularG1 = 0,
  kQuinticG2 = 1,
  kChamferTwoDistance = 2,
  kChamferDistanceAngle = 3,
};

enum class RadiusLawKind : int32_t {
  kConstant = 0,
  kLinear = 1,
  kCubicHermite = 2,
  kBSpline = 3,
};

struct RadiusLaw {
  RadiusLawKind kind = RadiusLawKind::kConstant;
  double r0 = 0.0;
  double r1 = 0.0;
  double dr0 = 0.0;
  double dr1 = 0.0;
  std::vector<double> knots;
  std::vector<double> control_values;
  int32_t degree = 3;

  bool evaluate(double s, double& r, double& dr, double& d2r) const noexcept;
};

struct BlendOptions {
  BlendProfileKind profile = BlendProfileKind::kCircularG1;
  RadiusLaw radius_law;
  double chamfer_d1 = 0.0;
  double chamfer_d2 = 0.0;
  double chamfer_angle = 0.0;
  int8_t sign1 = 1;
  int8_t sign2 = 1;
  int32_t min_samples = 17;
  int32_t max_samples = 129;
  double position_tolerance = 1e-6;
  double angular_tolerance = 1e-4;
  double curvature_safety_factor = 0.99;
  uint32_t parallelism = 1;
};

enum class BlendStatus : int32_t {
  kCertified = 0,
  kCurvatureViolation = 1,
  kSelfIntersecting = 2,
  kUnresolved = 3,
  kInvalidInput = 4,
};

struct BlendRibbonSample {
  double s = 0.0;
  double spine[3]{};
  double p1[3]{};
  double p2[3]{};
  double uv1[2]{};
  double uv2[2]{};
  double n1[3]{};
  double n2[3]{};
  double radius = 0.0;
  double kappa1_max = 0.0;
  double kappa2_max = 0.0;
  bool krawczyk_certified = false;
};

struct BlendSurfacePatchData {
  int32_t u_degree = 0;
  int32_t v_degree = 0;
  int32_t num_u = 0;
  int32_t num_v = 0;
  std::vector<double> u_knots;
  std::vector<double> v_knots;
  std::vector<double> control_points;  // num_u * num_v * 3 (row-major: (i * num_v + j) * 3)
  std::vector<double> weights;         // num_u * num_v (row-major: i * num_v + j)
};

struct BlendRailCurveData {
  int32_t degree = 0;
  int32_t count = 0;
  std::vector<double> knots;
  std::vector<double> ctrl_3d;  // count * 3
  std::vector<double> ctrl_uv;  // count * 2 (empty for spine_curve)
};

struct BlendRibbonResult {
  BlendStatus status = BlendStatus::kUnresolved;
  std::string reason;
  double failure_s = 0.0;
  std::vector<BlendRibbonSample> samples;
  BlendSurfacePatchData ribbon;
  BlendRailCurveData rail1;
  BlendRailCurveData rail2;
  BlendRailCurveData spine_curve;
  double certified_position_bound = std::numeric_limits<double>::infinity();
  double certified_g1_angle_bound = std::numeric_limits<double>::infinity();
  double certified_g2_curvature_bound = std::numeric_limits<double>::infinity();
  double max_radius_curvature_product = 0.0;
  double minimum_jacobian_lower_bound = 0.0;
  bool regularity_certified = false;
  bool non_self_intersection_certified = false;
};

// Guide specification for tracing a blend between two CadGeometry surfaces.
// Supply either an explicit 3D guide curve node (edge_node >= 0 with [edge_t0, edge_t1])
// or start/end contact parameter seeds (edge_node < 0 with has_seed_start & has_seed_end).
struct BlendGuide {
  int32_t edge_node = -1;
  double edge_t0 = 0.0;
  double edge_t1 = 1.0;

  double domain1_lo[2] = {-1e6, -1e6};
  double domain1_hi[2] = {1e6, 1e6};
  double domain2_lo[2] = {-1e6, -1e6};
  double domain2_hi[2] = {1e6, 1e6};

  bool has_seed_start = false;
  double seed_uv1_start[2]{};
  double seed_uv2_start[2]{};
  bool has_seed_end = false;
  double seed_uv1_end[2]{};
  double seed_uv2_end[2]{};
};

// Solves and Krawczyk-certifies a single rolling-ball, variable-radius envelope, or
// chamfer contact station at normalized spine parameter s in [0, 1].
// uv1_seed and uv2_seed are optional (may be nullptr when guide.edge_node >= 0).
// coeff_lo / coeff_hi may be nullptr to use exact model node_reals.
BlendStatus solve_rolling_ball_station(const CadGeometry& geom, int32_t s1, int32_t s2,
                                       const BlendGuide& guide, const BlendOptions& options,
                                       double s, const double* uv1_seed, const double* uv2_seed,
                                       const double* coeff_lo, const double* coeff_hi,
                                       int64_t coeff_count, BlendRibbonSample& out);

// Traces, constructs, and continuously certifies the full blend ribbon across s in [0, 1].
// Output is deterministic and bit-identical across options.parallelism = 1, 2, 4, 8, ...
BlendRibbonResult trace_rolling_ball_ribbon(const CadGeometry& geom, int32_t s1, int32_t s2,
                                            const BlendGuide& guide, const BlendOptions& options,
                                            const double* coeff_lo = nullptr,
                                            const double* coeff_hi = nullptr,
                                            int64_t coeff_count = 0);

// Evaluates point and derivatives up to order (0..2) of a rational B-spline surface patch.
// Output layout matches CadGeometry::jets: [S, Su, Sv, Suu, Suv, Svv] (each 3 doubles).
bool evaluate_blend_surface(const BlendSurfacePatchData& patch, double u, double v, int order,
                            double* jet_out) noexcept;

// Evaluates point and derivatives up to order (0..2) of a 3D rail/spine curve: [C, C', C''].
bool evaluate_blend_rail_3d(const BlendRailCurveData& rail, double v, int order,
                            double* jet_out) noexcept;

// Evaluates point and derivatives up to order (0..2) of a 2D p-curve rail: [uv, uv', uv''].
bool evaluate_blend_rail_uv(const BlendRailCurveData& rail, double v, int order,
                            double* jet_out) noexcept;

}  // namespace phx::mc::cad
