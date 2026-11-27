// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Certified surface normal cones, Gauss-map closed-loop exclusion, deterministic
// parallel Krawczyk subdivision (2D/3D/6D root isolation and 4D SSI box pruning),
// and certified predictor-corrector SSI marching over CadGeometry.
#pragma once

#include <cstdint>
#include <limits>
#include <vector>

#include "cad_geometry.hpp"
#include "cad_krawczyk.hpp"
#include "directed_interval.hpp"
#include "phydrax_meshcore.h"

namespace phx::mc::cad {

// --------------------------------------------------- normal cones & AABBs

struct NormalCone {
  double axis[3]{};
  double half_angle_upper = phx::mc::remesh::kPiUpper;
  bool degenerate = true;
};

// Computes a certified outward-rounded normal cone enclosing Su x Sv over [uv_lo, uv_hi].
NormalCone surface_normal_cone(const CadGeometry& geom, int32_t surf_node, const double uv_lo[2],
                               const double uv_hi[2], IntervalEvaluationWorkspace& ws);

// Gauss-map loop exclusion theorem (Sederberg-Meyers / Hohmeyer):
// Returns true only when it is certified that N1 x N2 != 0 everywhere AND a
// fixed direction d satisfies d . (N1 x N2) > 0 for all N1 in c1, N2 in c2,
// proving no closed interior SSI loop and no tangency singularity can exist.
bool normal_cones_exclude_closed_loop(const NormalCone& c1, const NormalCone& c2) noexcept;

// Computes an outward-rounded 3D AABB enclosing S(u, v) over [uv_lo, uv_hi].
bool surface_box_aabb(const CadGeometry& geom, int32_t surf_node, const double uv_lo[2],
                      const double uv_hi[2], IntervalEvaluationWorkspace& ws, double aabb_lo[3],
                      double aabb_hi[3]);

// ---------------------------------------------- deterministic subdivision

struct SubdivideOptions {
  int32_t max_depth = 20;
  int32_t max_boxes = 4096;
  double min_width = 1e-12;
  uint32_t parallelism = 1;
};

struct SsiBoxPair {
  double lo[4]{};
  double hi[4]{};
  bool loop_free = false;
  bool tangent_excluded = false;
  int32_t depth = 0;
};

// Isolates certified 2D trim-curve intersection roots pcurve1(t1) - pcurve2(t2) - shift = 0.
// Bit-identical across parallelism = 1, 2, 4, 8, ...
int32_t isolate_trim_curve_roots(const CadGeometry& geom, int32_t pcurve1, double t1_lo,
                                 double t1_hi, int32_t pcurve2, double t2_lo, double t2_hi,
                                 const double* periodic_shift, const double* coeff_lo,
                                 const double* coeff_hi, int64_t coeff_count,
                                 const SubdivideOptions& opts, std::vector<KrawczykBox>& roots,
                                 std::vector<KrawczykBox>* unresolved = nullptr);

// Isolates certified 3D curve-surface intersection roots C(t) - S(u, v) = 0.
// Bit-identical across parallelism = 1, 2, 4, 8, ...
int32_t isolate_curve_surface_roots(const CadGeometry& geom, int32_t curve_node, double t_lo,
                                    double t_hi, int32_t surf_node, const double uv_lo[2],
                                    const double uv_hi[2], const double* coeff_lo,
                                    const double* coeff_hi, int64_t coeff_count,
                                    const SubdivideOptions& opts, std::vector<KrawczykBox>& roots,
                                    std::vector<KrawczykBox>* unresolved = nullptr);

// Isolates certified 6D triple-surface intersection roots S1 = S2 = S3.
// Bit-identical across parallelism = 1, 2, 4, 8, ...
int32_t isolate_triple_surface_roots(const CadGeometry& geom, int32_t surf1, const double uv1_lo[2],
                                     const double uv1_hi[2], int32_t surf2, const double uv2_lo[2],
                                     const double uv2_hi[2], int32_t surf3, const double uv3_lo[2],
                                     const double uv3_hi[2], const double* coeff_lo,
                                     const double* coeff_hi, int64_t coeff_count,
                                     const SubdivideOptions& opts, std::vector<KrawczykBox>& roots,
                                     std::vector<KrawczykBox>* unresolved = nullptr);

// Subdivides 4D SSI parameter domain [b1_lo, b1_hi] x [b2_lo, b2_hi]:
// prunes disjoint AABBs and stops subdividing normal-cone loop-free pairs.
// Remaining non-loop-free pairs (potential singularities or tight loops) are
// returned in candidate_boxes; certified loop-free overlapping pairs are optionally
// returned in loop_free_boxes. Both outputs are canonically sorted and bit-identical
// across parallelism = 1, 2, 4, 8, ...
int32_t subdivide_ssi_boxes(const CadGeometry& geom, int32_t s1, const double b1_lo[2],
                            const double b1_hi[2], int32_t s2, const double b2_lo[2],
                            const double b2_hi[2], const double* coeff_lo, const double* coeff_hi,
                            int64_t coeff_count, const SubdivideOptions& opts,
                            std::vector<SsiBoxPair>& candidate_boxes,
                            std::vector<SsiBoxPair>* loop_free_boxes = nullptr);

// ----------------------------------------- certified SSI branch marching

struct SsiChart {
  int32_t axis = 0;
  double start[4]{};
  double end[4]{};
  double lower[4]{};
  double upper[4]{};
  double preconditioner[9]{};
  double contraction = std::numeric_limits<double>::infinity();
};

struct SsiBranch {
  std::vector<SsiChart> charts;
  bool closed = false;
  bool complete = false;
};

// Certified predictor-corrector SSI marching from q_start along tangent_sign * (N1 x N2).
// Dynamically selects the dominant axis argmax(|dq_k|) at every step to eliminate
// turning-point refusals, Newton-polishes each step, and certifies the entire chart
// tube via interval Krawczyk with contraction < 1.0.
int32_t march_ssi_branch(const CadGeometry& geom, int32_t s1, const double b1_lo[2],
                         const double b1_hi[2], int32_t s2, const double b2_lo[2],
                         const double b2_hi[2], const double* coeff_lo, const double* coeff_hi,
                         int64_t coeff_count, const double q_start[4], int32_t tangent_sign,
                         double step_size, int32_t max_steps, SsiBranch& out);

}  // namespace phx::mc::cad
