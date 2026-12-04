// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Unit tests for anisotropic 2D metric adaptation, UV pullback, physical-angle flips,
// and mixed-element template closure.

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "check.hpp"
#include "phx_mesh_wave2.h"

namespace {

void test_edge_lengths_and_log_euclidean_mean() {
  // Constant SPD metric M = [[4, 1], [1, 9]] stored row-major (4 doubles per vertex)
  const double pts[6] = {0.0, 0.0, 1.0, 0.0, 0.0, 1.0};
  const double m[12] = {4.0, 1.0, 1.0, 9.0, 4.0, 1.0, 1.0, 9.0, 4.0, 1.0, 1.0, 9.0};
  const int64_t edges[6] = {0, 1, 0, 2, 1, 2};
  double lengths[3] = {};
  PHX_CHECK(phx_mc_metric2d_edge_lengths(3, pts, m, 3, edges, lengths) == PHX_MC_OK);
  PHX_CHECK(std::fabs(lengths[0] - 2.0) < 1e-12);
  PHX_CHECK(std::fabs(lengths[1] - 3.0) < 1e-12);
  PHX_CHECK(std::fabs(lengths[2] - std::sqrt(11.0)) < 1e-12);

  // Constant-preserving log-Euclidean mean (1 row of width 3)
  const double weights[3] = {0.2, 0.3, 0.5};
  double mean[4] = {};
  PHX_CHECK(phx_mc_metric2d_log_euclidean_mean(1, 3, m, weights, mean) == PHX_MC_OK);
  PHX_CHECK(std::fabs(mean[0] - 4.0) < 1e-12);
  PHX_CHECK(std::fabs(mean[1] - 1.0) < 1e-12);
  PHX_CHECK(std::fabs(mean[2] - 1.0) < 1e-12);
  PHX_CHECK(std::fabs(mean[3] - 9.0) < 1e-12);

  // Diagonal log-Euclidean mean: diag(1, 4) and diag(4, 1) with equal weights -> diag(2, 2)
  const double m2[8] = {1.0, 0.0, 0.0, 4.0, 4.0, 0.0, 0.0, 1.0};
  const double w2[2] = {0.5, 0.5};
  PHX_CHECK(phx_mc_metric2d_log_euclidean_mean(1, 2, m2, w2, mean) == PHX_MC_OK);
  PHX_CHECK(std::fabs(mean[0] - 2.0) < 1e-12);
  PHX_CHECK(std::fabs(mean[1]) < 1e-12);
  PHX_CHECK(std::fabs(mean[3] - 2.0) < 1e-12);
}

void test_pullback_and_quality_and_locate() {
  // J = [[2, 0], [0, 3], [0, 0]], M = diag(1, 4, 9) -> J^T M J = diag(4, 36)
  const double jac[6] = {2.0, 0.0, 0.0, 3.0, 0.0, 0.0};
  const double m3d[9] = {1.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 9.0};
  double m2d[4] = {};
  uint8_t spd_ok = 0;
  PHX_CHECK(phx_mc_metric2d_pullback(1, jac, m3d, m2d, &spd_ok) == PHX_MC_OK);
  PHX_CHECK(spd_ok == 1);
  PHX_CHECK(std::fabs(m2d[0] - 4.0) < 1e-12);
  PHX_CHECK(std::fabs(m2d[1]) < 1e-12);
  PHX_CHECK(std::fabs(m2d[3] - 36.0) < 1e-12);

  // Equilateral triangle edge lengths (1, 1, 1) -> quality 1.0
  const double eq_lens[3] = {1.0, 1.0, 1.0};
  double q = 0.0;
  PHX_CHECK(phx_mc_metric2d_triangle_quality(1, eq_lens, &q) == PHX_MC_OK);
  PHX_CHECK(std::fabs(q - 1.0) < 1e-12);

  // Point location on unit square split into 2 triangles
  const double sq_pts[8] = {0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0};
  const int64_t sq_tris[6] = {0, 1, 2, 0, 2, 3};
  const int64_t loc_ids[2] = {10, 20};
  const double queries[6] = {0.75, 0.25, 0.25, 0.75, 0.5, 0.5};
  int64_t out_tri[3] = {-1, -1, -1};
  double out_bary[9] = {};
  uint8_t out_loc[3] = {};
  PHX_CHECK(phx_mc_metric2d_locate(4, sq_pts, 2, sq_tris, loc_ids, 3, queries, 1e-12, out_tri,
                                   out_bary, out_loc) == PHX_MC_OK);
  PHX_CHECK(out_loc[0] == 1 && out_tri[0] == 0);
  PHX_CHECK(out_loc[1] == 1 && out_tri[1] == 1);
  PHX_CHECK(out_loc[2] == 1 && out_tri[2] == 0);  // lowest location_id tie-break
}

void test_surface_physical_angle_flips() {
  const double uv[8] = {0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0};
  const double p3[12] = {0.0, 0.0, 0.0, 0.1, -0.5, 0.0, 0.2, 0.0, 0.0, 0.1, 0.5, 0.0};
  int64_t skinny[6] = {0, 1, 3, 1, 2, 3};
  int64_t flips = 0;
  PHX_CHECK(phx_mc_surface_physical_angle_flips(4, uv, p3, 2, skinny, 0, nullptr, nullptr, nullptr,
                                                60.0, 1.0, &flips) == PHX_MC_OK);
  PHX_CHECK(flips == 1);

  int64_t locked_skinny[6] = {0, 1, 3, 1, 2, 3};
  const int64_t locked[2] = {1, 3};
  flips = -1;
  PHX_CHECK(phx_mc_surface_physical_angle_flips(4, uv, p3, 2, locked_skinny, 1, locked, nullptr,
                                                nullptr, 60.0, 1.0, &flips) == PHX_MC_OK);
  PHX_CHECK(flips == 0);
}

void test_anisotropic_adapt2d() {
  const double pts[8] = {0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0};
  const double metrics[16] = {16.0, 0.0, 0.0, 4.0, 16.0, 0.0, 0.0, 4.0,
                              16.0, 0.0, 0.0, 4.0, 16.0, 0.0, 0.0, 4.0};
  const int64_t vids[4] = {0, 1, 2, 3};
  const uint8_t fixed[4] = {1, 1, 1, 1};
  const int64_t tris[6] = {0, 1, 2, 0, 2, 3};
  const int64_t cids[2] = {0, 1};
  const int64_t classes[2] = {0, 1};
  const int64_t edges[8] = {0, 1, 1, 2, 2, 3, 3, 0};
  const int64_t eclasses[4] = {10, 11, 12, 13};
  const uint8_t eprot[4] = {0, 0, 0, 0};

  phx_mc_metric_adapt2d_request req{};
  req.vertex_count = 4;
  req.points = pts;
  req.metrics = metrics;
  req.vertex_ids = vids;
  req.fixed_vertices = fixed;
  req.cell_count = 2;
  req.cells = tris;
  req.cell_ids = cids;
  req.cell_classes = classes;
  req.edge_count = 4;
  req.edges = edges;
  req.edge_classes = eclasses;
  req.protected_edges = eprot;
  req.next_vertex_id = 4;
  req.next_cell_id = 2;
  req.topology_operations = 1;
  req.relocation = 1;
  req.max_passes = 8;
  req.lower_length = 1.0 / std::sqrt(2.0);
  req.upper_length = std::sqrt(2.0);

  phx_mc_metric_adapt2d_result out{};
  PHX_CHECK(phx_mc_metric2d_adapt(&req, &out) == PHX_MC_OK);
  PHX_CHECK(out.vertex_count > 4);
  PHX_CHECK(out.cell_count > 2);

  std::vector<double> out_pts(static_cast<std::size_t>(out.vertex_count * 2));
  std::vector<double> out_m(static_cast<std::size_t>(out.vertex_count * 4));
  std::vector<int64_t> out_vids(static_cast<std::size_t>(out.vertex_count));
  std::vector<int64_t> soff(static_cast<std::size_t>(out.vertex_count + 1));
  std::vector<int64_t> srows(static_cast<std::size_t>(out.stencil_entry_count));
  std::vector<double> sw(static_cast<std::size_t>(out.stencil_entry_count));
  std::vector<int64_t> out_cells(static_cast<std::size_t>(out.cell_count * 3));
  std::vector<int64_t> out_cids(static_cast<std::size_t>(out.cell_count));
  std::vector<int64_t> out_cls(static_cast<std::size_t>(out.cell_count));
  std::vector<int32_t> out_rank(static_cast<std::size_t>(out.cell_count));
  std::vector<int64_t> aoff(static_cast<std::size_t>(out.cell_count + 1));
  std::vector<int64_t> asrc(static_cast<std::size_t>(out.ancestry_entry_count));

  out.vertex_capacity = out.vertex_count;
  out.cell_capacity = out.cell_count;
  out.stencil_capacity = out.stencil_entry_count;
  out.ancestry_capacity = out.ancestry_entry_count;
  out.points = out_pts.data();
  out.metrics = out_m.data();
  out.vertex_ids = out_vids.data();
  out.stencil_offsets = soff.data();
  out.stencil_source_rows = srows.data();
  out.stencil_weights = sw.data();
  out.cells = out_cells.data();
  out.cell_ids = out_cids.data();
  out.cell_classes = out_cls.data();
  out.cell_lineage_ranks = out_rank.data();
  out.ancestry_offsets = aoff.data();
  out.ancestry_source_ids = asrc.data();

  PHX_CHECK(phx_mc_metric2d_adapt(&req, &out) == PHX_MC_OK);
  PHX_CHECK(out.counts[1] > 0);  // splits occurred

  double total_area = 0.0;
  bool seen0 = false;
  bool seen1 = false;
  for (int64_t t = 0; t < out.cell_count; ++t) {
    const int64_t a = out_cells[static_cast<std::size_t>(t * 3 + 0)];
    const int64_t b = out_cells[static_cast<std::size_t>(t * 3 + 1)];
    const int64_t c = out_cells[static_cast<std::size_t>(t * 3 + 2)];
    const double area2 =
        (out_pts[static_cast<std::size_t>(b * 2)] - out_pts[static_cast<std::size_t>(a * 2)]) *
            (out_pts[static_cast<std::size_t>(c * 2 + 1)] -
             out_pts[static_cast<std::size_t>(a * 2 + 1)]) -
        (out_pts[static_cast<std::size_t>(b * 2 + 1)] -
         out_pts[static_cast<std::size_t>(a * 2 + 1)]) *
            (out_pts[static_cast<std::size_t>(c * 2)] - out_pts[static_cast<std::size_t>(a * 2)]);
    PHX_CHECK(area2 > 0.0);
    total_area += 0.5 * area2;
    if (out_cls[static_cast<std::size_t>(t)] == 0) seen0 = true;
    if (out_cls[static_cast<std::size_t>(t)] == 1) seen1 = true;
  }
  PHX_CHECK(std::fabs(total_area - 1.0) < 1e-11);
  PHX_CHECK(seen0 && seen1);

  // Invalid lower_length / upper_length bounds must be refused.
  phx_mc_metric_adapt2d_result bad_out{};
  phx_mc_metric_adapt2d_request bad_req = req;
  bad_req.lower_length = 0.0;
  PHX_CHECK(phx_mc_metric2d_adapt(&bad_req, &bad_out) == PHX_MC_INVALID_ARGUMENT);
  bad_req = req;
  bad_req.lower_length = 2.0;
  bad_req.upper_length = 1.0;
  PHX_CHECK(phx_mc_metric2d_adapt(&bad_req, &bad_out) == PHX_MC_INVALID_ARGUMENT);
  bad_req = req;
  bad_req.upper_length = std::numeric_limits<double>::quiet_NaN();
  PHX_CHECK(phx_mc_metric2d_adapt(&bad_req, &bad_out) == PHX_MC_INVALID_ARGUMENT);
  bad_req = req;
  bad_req.upper_length = std::numeric_limits<double>::infinity();
  PHX_CHECK(phx_mc_metric2d_adapt(&bad_req, &bad_out) == PHX_MC_INVALID_ARGUMENT);
}

void test_mixed_template_closure() {
  // 2 cells sharing 1 interface:
  // Cell 0 has domain slots {0 (sig 10), 1 (sig 20)}, slot 0 is non-identity
  // Cell 1 has domain slots {0 (sig 20), 1 (sig 30)}, slot 0 is identity
  // Unique compatible match is cell 0 slot 1 (sig 20) + cell 1 slot 0 (sig 20)!
  const int64_t cell_ids[2] = {0, 1};
  const int64_t dom_off[3] = {0, 2, 4};
  const int32_t dom_ident[4] = {0, 0, 1, 0};
  const int64_t iface_l[1] = {0};
  const int64_t iface_r[1] = {1};
  const int64_t l_off[2] = {0, 2};
  const int64_t l_sigs[2] = {10, 20};
  const int64_t r_off[2] = {0, 2};
  const int64_t r_sigs[2] = {20, 30};
  int32_t chosen[2] = {-1, -1};
  int64_t steps = 0;
  PHX_CHECK(phx_mc_mixed_close_templates(2, cell_ids, dom_off, dom_ident, 1, iface_l, iface_r,
                                         l_off, l_sigs, r_off, r_sigs, chosen,
                                         &steps) == PHX_MC_OK);
  PHX_CHECK(chosen[0] == 1 && chosen[1] == 0);
}

}  // namespace

int main() {
  test_edge_lengths_and_log_euclidean_mean();
  test_pullback_and_quality_and_locate();
  test_surface_physical_angle_flips();
  test_anisotropic_adapt2d();
  test_mixed_template_closure();
  return phx::mc::test::finish("test_metric_adapt2d");
}
