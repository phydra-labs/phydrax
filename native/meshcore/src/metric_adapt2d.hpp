// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Wave 2A-4: Anisotropic 2D metric adaptation, UV pullback, 2D source location,
// surface physical-angle flips, and mixed-adaptation template closure.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "phx_mesh_wave2.h"

namespace phx::mc::metric2d {

struct Eigen2 {
  double values[2]{};
  double c = 1.0;
  double s = 0.0;
};

// Exact 1-step Jacobi symmetric 2x2 eigendecomposition on scaled matrix.
// Returns false on nonfinite entries or overflow.
bool symmetric_eigen2(const double* m, Eigen2& out) noexcept;

// Deterministic 2x2 SPD log(M) and exp(L).
bool log2d(const double* m, double* out) noexcept;
bool exp2d(const double* l, double* out) noexcept;

// Deterministic 2D Riemannian edge length between (p, mp) and (q, mq).
double edge_length_2d(const double* p, const double* q, const double* mp,
                      const double* mq) noexcept;

// Deterministic constant-preserving 2x2 Log-Euclidean mean.
bool log_euclidean_mean_2d(int64_t width, const double* tensors, const double* weights,
                           double* out) noexcept;

// Symmetrized 2D pullback 0.5 * (J^T M J + (J^T M J)^T) and SPD validity check.
void pullback_2d(const double* jac, const double* phys_m, double* out_m,
                 uint8_t* out_valid) noexcept;

// Heron 2D triangle quality 4*sqrt(3)*A / (a^2 + b^2 + c^2) on sorted edge lengths.
double triangle_quality_2d(double l0, double l1, double l2) noexcept;

// Batched exact 2D point-in-triangle location using orient2d_filtered + grid bins.
int32_t locate_2d(int64_t source_vertex_count, const double* source_points,
                  int64_t source_cell_count, const int64_t* source_cells,
                  const int64_t* source_cell_ids, int64_t query_count, const double* query_points,
                  double tolerance, int64_t* out_cells, double* out_weights, uint8_t* out_located);

// Physical-angle edge-flip pass on a 2D UV chart triangulation.
int32_t surface_physical_angle_flips(int64_t vertex_count, const double* uv_points,
                                     const double* physical_points, int64_t tri_count,
                                     int64_t* triangles, int64_t protected_edge_count,
                                     const int64_t* protected_edges, const int64_t* cell_roots,
                                     const uint8_t* locked_vertices, double minimum_angle_degrees,
                                     double angle_gain_degrees, int64_t* out_flips);

// Full 2D anisotropic local-reconnection metric adaptation.
int32_t adapt_anisotropic_2d(const phx_mc_metric_adapt2d_request& request,
                             phx_mc_metric_adapt2d_result& result);

// Arc-consistency + branch-and-bound template closure for mixed adaptation.
int32_t mixed_close_templates(int64_t cell_count, const int64_t* cell_ids,
                              const int64_t* domain_offsets, const int32_t* domain_is_identity,
                              int64_t interface_count, const int64_t* iface_left,
                              const int64_t* iface_right, const int64_t* left_sig_offsets,
                              const int64_t* left_sig_ids, const int64_t* right_sig_offsets,
                              const int64_t* right_sig_ids, int32_t* out_chosen_slots,
                              int64_t* out_steps);

}  // namespace phx::mc::metric2d
