// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// General certified 2D p-curve recovery onto arbitrary CAD surfaces and
// displacement-bounded dirty-STEP B-Rep topology healing kernels.
#pragma once

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "brep_session.hpp"
#include "cad_geometry.hpp"
#include "phx_cadcore.h"

namespace phx::mc::cad {

// -------------------------------------------- General Certified P-Curve Recovery

struct PCurveRecoverOptions {
  double max_healing_tolerance = 1e-6;
  int32_t min_samples = 17;
  int32_t max_samples = 257;
  int32_t degree = 3;
  int32_t cert_max_depth = 10;
  uint32_t parallelism = 1;
};

enum class PCurveRecoverStatus : int32_t {
  kCertified = 0,
  kToleranceExceeded = 1,
  kUnresolved = 2,
  kInvalidInput = 3,
};

struct PCurveRecoverResult {
  PCurveRecoverStatus status = PCurveRecoverStatus::kUnresolved;
  int32_t degree = 0;
  std::vector<double> knots;
  std::vector<double> ctrl_uv;  // Interleaved [u0, v0, u1, v1, ...].
  double certified_max_gap = std::numeric_limits<double>::infinity();
  bool crosses_seam = false;
  bool touches_pole = false;
};

// Recovers a clamped 2D B-spline p-curve p(t) on [t0, t1] lifting the 3D curve
// `curve_node` onto any surface kind `surface_node` (Plane, Cylinder, Cone, Sphere,
// Torus, BSplineSurface, TSplineSurface, OffsetSurface, Revolution, Ruled, Extrusion,
// Affine). Tracks continuously across periodic seams, handles degenerate surface poles,
// refines adaptively, and certifies max_{t in [t0, t1]} ||C_3d(t) - S(p(t))|| via
// outward-rounded interval jets over each span's Bernstein convex hull.
// Fail-closed: returns kToleranceExceeded whenever certified_max_gap > max_healing_tolerance.
// Bit-identical across parallelism = 1, 2, 4, 8, ...
PCurveRecoverResult recover_certified_pcurve(const CadGeometry& geom, int32_t curve_node, double t0,
                                             double t1, int32_t surface_node, const double uv_lo[2],
                                             const double uv_hi[2], const double periods[2],
                                             const double* coeff_lo, const double* coeff_hi,
                                             int64_t coeff_count,
                                             const PCurveRecoverOptions& opts = {});

// Evaluates a recovered 2D B-spline p-curve (degree, knots, interleaved ctrl_uv) at t.
bool eval_bspline_2d(int32_t degree, const std::vector<double>& knots,
                     const std::vector<double>& ctrl_uv, double t, double uv_out[2]) noexcept;

// Whole-domain interval certification result for ||C_3d(t) - S(p(t))||.
struct SpanCertResult {
  double max_upper = std::numeric_limits<double>::infinity();
  double max_lower = 0.0;
  bool valid = false;
};

struct WholeDomainCert {
  double max_upper = std::numeric_limits<double>::infinity();
  double max_lower = 0.0;
  bool valid = false;
  std::vector<double> sub_a;
  std::vector<double> sub_b;
  std::vector<SpanCertResult> sub_res;
};

// Whole-domain parallel interval certification of a clamped 2D B-spline p-curve
// (degree 1..3, knots, interleaved ctrl_uv) against curve_node on surface_node.
WholeDomainCert certify_pcurve_whole_domain(
    const CadGeometry& geom, int32_t curve_node, int32_t surface_node, int degree,
    const std::vector<double>& knots, const std::vector<double>& ctrl_uv,
    const std::vector<double>& curve_breaks, const double* coeff_lo, const double* coeff_hi,
    int64_t coeff_count, double target_tol, int32_t max_depth, uint32_t parallelism);

// Whole-domain interval certification of any 1D->2D CadGeometry pcurve_node against
// curve_node on surface_node over [t_lo, t_hi]. Uses the Bernstein convex hull route
// when pcurve_node is a polynomial B-spline of degree 1..3, and direct outward-rounded
// Taylor/mean-value interval jets for general analytic, rational, or composite p-curves.
WholeDomainCert certify_pcurve_node_whole_domain(const CadGeometry& geom, int32_t curve_node,
                                                 int32_t pcurve_node, int32_t surface_node,
                                                 double t_lo, double t_hi, const double* coeff_lo,
                                                 const double* coeff_hi, int64_t coeff_count,
                                                 double target_tol, int32_t max_depth,
                                                 uint32_t parallelism);

// ------------------------------------ Displacement-Bounded Topology Healing

struct HealingOptions {
  double max_healing_tolerance = 0.0;
  double min_edge_length = 0.0;
  bool stitch_gaps = false;
  bool collapse_micro_edges = false;
  bool remove_sliver_faces = false;
  bool normalize_periodic_seams = false;
  bool orient_shells = false;
  int32_t parallelism = 1;
};

struct EntityDisplacement {
  int32_t entity_id = -1;
  double max_displacement = 0.0;

  bool operator==(const EntityDisplacement&) const noexcept = default;
};

struct HealingReport {
  bool succeeded = false;
  std::string reason;
  double max_vertex_displacement = 0.0;
  double max_edge_displacement = 0.0;
  int64_t vertices_merged = 0;
  int64_t edges_stitched = 0;
  int64_t micro_edges_collapsed = 0;
  int64_t sliver_faces_removed = 0;
  int64_t seams_normalized = 0;
  int64_t shells_flipped = 0;
  std::vector<EntityDisplacement> vertex_displacements;
  std::vector<int32_t> unhealed_open_edges;
  // Provenance across compaction: for each compacted output vertex, the canonical
  // minimum original input vertex ID; and for each original input vertex, its output
  // vertex ID (or -1 if removed/unreferenced).
  std::vector<int32_t> output_vertex_source_ids;
  std::vector<int32_t> input_to_output_vertex;
};

// Runs the enabled displacement-bounded topology healing passes on `input` and writes
// the committed healed B-Rep into `output` with full displacement and diagnostic evidence.
// Bit-identical across parallelism = 1, 2, 4, 8, ...
int32_t heal_brep_session(const phx::mc::brep::BrepSession& input, const HealingOptions& opts,
                          phx::mc::brep::BrepSession& output, HealingReport& report);

// Standalone healing pass entry points (each delegates to the corresponding stage).
int32_t stitch_gapped_topology(const phx::mc::brep::BrepSession& input, const HealingOptions& opts,
                               phx::mc::brep::BrepSession& output, HealingReport& report);

int32_t collapse_micro_edges(const phx::mc::brep::BrepSession& input, const HealingOptions& opts,
                             phx::mc::brep::BrepSession& output, HealingReport& report);

int32_t remove_sliver_faces(const phx::mc::brep::BrepSession& input, const HealingOptions& opts,
                            phx::mc::brep::BrepSession& output, HealingReport& report);

int32_t normalize_periodic_seams(const phx::mc::brep::BrepSession& input,
                                 const HealingOptions& opts, phx::mc::brep::BrepSession& output,
                                 HealingReport& report);

int32_t orient_general_shells(const phx::mc::brep::BrepSession& input, const HealingOptions& opts,
                              phx::mc::brep::BrepSession& output, HealingReport& report);

}  // namespace phx::mc::cad
