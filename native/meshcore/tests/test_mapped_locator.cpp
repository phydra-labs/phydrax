// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Unit tests for batched curved-cell polynomial inverse location and Jacobian evaluation.

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "check.hpp"
#include "phx_mesh_wave2.h"

namespace {

void test_curved_quad_locate_and_jacobian() {
  // Single curved quadratic 2D box cell:
  //   x(u, v) = u + 0.15 * u * (1 - u) = 1.15*u - 0.15*u^2
  //   y(u, v) = v + 0.1 * u * v
  // Domain [0, 1]^2 -> bounding box [0, 1.05] x [0, 1.15]
  const double item_min[2] = {-0.05, -0.05};
  const double item_max[2] = {1.15, 1.2};
  const int64_t left[1] = {-1};
  const int64_t right[1] = {-1};
  const int64_t leaf_id[1] = {0};
  const int64_t leaf_items[1] = {0};
  phx_mc_bvh_tree_view tree{};
  tree.node_count = 1;
  tree.leaf_count = 1;
  tree.leaf_width = 1;
  tree.item_count = 1;
  tree.node_min = item_min;
  tree.node_max = item_max;
  tree.left = left;
  tree.right = right;
  tree.leaf = leaf_id;
  tree.leaf_items = leaf_items;
  tree.item_min = item_min;
  tree.item_max = item_max;

  const int64_t term_offsets[3] = {0, 2, 4};
  const int32_t term_exponents[8] = {1, 0, 2, 0, 0, 1, 1, 1};
  const double term_coeffs[4] = {1.15, -0.15, 1.0, 0.1};

  // Query 0: exact image of (u=0.4, v=0.7) -> x = 0.4 + 0.15*0.24 = 0.436, y = 0.7 + 0.028 = 0.728
  // Query 1: outside cell (x = 1.08, y = 0.5) inside AABB but outside map image
  // Query 2: interior image of (0.8, 0.2) -> x = 0.8 + 0.15*0.16 = 0.824, y = 0.2 + 0.016 = 0.216
  const double queries[6] = {0.436, 0.728, 1.08, 0.5, 0.824, 0.216};

  phx_mc_mapped_locate_request req{};
  req.tree = &tree;
  req.ref_dim = 2;
  req.ambient_dim = 2;
  req.cell_kind = PHX_MC_MAPPED_BOX;
  req.cell_count = 1;
  req.term_offsets = term_offsets;
  req.term_exponents = term_exponents;
  req.term_coeffs = term_coeffs;
  req.query_count = 3;
  req.query_points = queries;
  req.residual_tolerance = 1e-10;
  req.reference_tolerance = 1e-10;
  req.parameter_resolution = 1e-10;
  req.max_subdivisions = 256;
  req.parallelism = 2;

  phx_mc_mapped_locate_output out{};
  PHX_CHECK(phx_mc_mapped_locate_polynomial(&req, &out) == PHX_MC_OK);
  PHX_CHECK(out.pair_count == 2);  // Query 1 certified excluded!

  std::vector<int64_t> pts(2);
  std::vector<int32_t> cells(2);
  std::vector<int32_t> status(2);
  std::vector<double> refs(4);
  std::vector<double> elo(4);
  std::vector<double> ehi(4);
  std::vector<double> res(2);
  std::vector<double> cond(2);
  std::vector<int32_t> steps(2);
  std::vector<int32_t> srows(4);
  out.pair_capacity = 2;
  out.pair_points = pts.data();
  out.pair_cells = cells.data();
  out.pair_status = status.data();
  out.pair_reference = refs.data();
  out.pair_enclosure_lower = elo.data();
  out.pair_enclosure_upper = ehi.data();
  out.pair_residual = res.data();
  out.pair_condition = cond.data();
  out.pair_steps = steps.data();
  out.pair_selected_rows = srows.data();

  PHX_CHECK(phx_mc_mapped_locate_polynomial(&req, &out) == PHX_MC_OK);
  PHX_CHECK(pts[0] == 0 && cells[0] == 0 && status[0] == PHX_MC_MAPPED_ISOLATED);
  PHX_CHECK(std::fabs(refs[0] - 0.4) < 1e-10 && std::fabs(refs[1] - 0.7) < 1e-10);
  PHX_CHECK(res[0] <= 1e-10 && cond[0] >= 1.0 && std::isfinite(cond[0]));

  PHX_CHECK(pts[1] == 2 && cells[1] == 0 && status[1] == PHX_MC_MAPPED_ISOLATED);
  PHX_CHECK(std::fabs(refs[2] - 0.8) < 1e-10 && std::fabs(refs[3] - 0.2) < 1e-10);

  // Determinism across parallelism = 1 vs 2
  req.parallelism = 1;
  std::vector<double> refs1(4);
  out.pair_reference = refs1.data();
  PHX_CHECK(phx_mc_mapped_locate_polynomial(&req, &out) == PHX_MC_OK);
  PHX_CHECK(refs1 == refs);

  // Non-polynomial cell emits UNRESOLVED
  const uint8_t poly_valid[1] = {0};
  req.cell_poly_valid = poly_valid;
  phx_mc_mapped_locate_output out_u{};
  PHX_CHECK(phx_mc_mapped_locate_polynomial(&req, &out_u) == PHX_MC_OK);
  PHX_CHECK(out_u.pair_count == 3);  // All 3 points in AABB emit UNRESOLVED

  // Jacobian evaluation at (0.4, 0.7): dx/du = 1.15 - 0.3*0.4 = 1.03, dx/dv = 0, dy/du = 0.07,
  // dy/dv = 1.04
  const int64_t j_cells[1] = {0};
  const double j_ref[2] = {0.4, 0.7};
  double jac[4] = {};
  PHX_CHECK(phx_mc_mapped_eval_jacobians(2, 2, 1, term_offsets, term_exponents, term_coeffs, 1,
                                         j_cells, j_ref, jac) == PHX_MC_OK);
  PHX_CHECK(std::fabs(jac[0] - 1.03) < 1e-12);
  PHX_CHECK(std::fabs(jac[1]) < 1e-12);
  PHX_CHECK(std::fabs(jac[2] - 0.07) < 1e-12);
  PHX_CHECK(std::fabs(jac[3] - 1.04) < 1e-12);
}

void test_curved_surface_embedding_and_ambiguous_fold() {
  // 1D folded polynomial x(u) = 4 * u * (1 - u) = 4u - 4u^2 on [0, 1] -> x(0.25) = x(0.75) = 0.75
  // Expect PHX_MC_MAPPED_AMBIGUOUS with 2 distinct isolated roots!
  const double item_min[1] = {-0.05};
  const double item_max[1] = {1.05};
  const int64_t left[1] = {-1};
  const int64_t right[1] = {-1};
  const int64_t leaf_id[1] = {0};
  const int64_t leaf_items[1] = {0};
  phx_mc_bvh_tree_view tree{};
  tree.node_count = 1;
  tree.leaf_count = 1;
  tree.leaf_width = 1;
  tree.item_count = 1;
  tree.node_min = item_min;
  tree.node_max = item_max;
  tree.left = left;
  tree.right = right;
  tree.leaf = leaf_id;
  tree.leaf_items = leaf_items;
  tree.item_min = item_min;
  tree.item_max = item_max;

  const int64_t toff[2] = {0, 2};
  const int32_t texp[2] = {1, 2};
  const double tcoef[2] = {4.0, -4.0};
  const double queries[2] = {0.75, 1.0};  // 0.75 -> 2 roots; 1.0 -> singular vertex -> UNRESOLVED

  phx_mc_mapped_locate_request req{};
  req.tree = &tree;
  req.ref_dim = 1;
  req.ambient_dim = 1;
  req.cell_kind = PHX_MC_MAPPED_BOX;
  req.cell_count = 1;
  req.term_offsets = toff;
  req.term_exponents = texp;
  req.term_coeffs = tcoef;
  req.query_count = 2;
  req.query_points = queries;
  req.residual_tolerance = 1e-10;
  req.reference_tolerance = 1e-10;
  req.parameter_resolution = 1e-10;
  req.max_subdivisions = 128;
  req.parallelism = 1;

  phx_mc_mapped_locate_output out{};
  PHX_CHECK(phx_mc_mapped_locate_polynomial(&req, &out) == PHX_MC_OK);
  PHX_CHECK(out.pair_count == 3);  // 2 AMBIGUOUS rows for q=0, 1 UNRESOLVED row for q=1
  std::vector<int64_t> pts(3);
  std::vector<int32_t> cells(3);
  std::vector<int32_t> status(3);
  std::vector<double> refs(3);
  std::vector<double> elo(3);
  std::vector<double> ehi(3);
  std::vector<double> res(3);
  std::vector<double> cond(3);
  std::vector<int32_t> steps(3);
  std::vector<int32_t> srows(3);
  out.pair_capacity = 3;
  out.pair_points = pts.data();
  out.pair_cells = cells.data();
  out.pair_status = status.data();
  out.pair_reference = refs.data();
  out.pair_enclosure_lower = elo.data();
  out.pair_enclosure_upper = ehi.data();
  out.pair_residual = res.data();
  out.pair_condition = cond.data();
  out.pair_steps = steps.data();
  out.pair_selected_rows = srows.data();
  PHX_CHECK(phx_mc_mapped_locate_polynomial(&req, &out) == PHX_MC_OK);
  PHX_CHECK(pts[0] == 0 && status[0] == PHX_MC_MAPPED_AMBIGUOUS &&
            std::fabs(refs[0] - 0.25) < 1e-9);
  PHX_CHECK(pts[1] == 0 && status[1] == PHX_MC_MAPPED_AMBIGUOUS &&
            std::fabs(refs[1] - 0.75) < 1e-9);
  PHX_CHECK(pts[2] == 1 && status[2] == PHX_MC_MAPPED_UNRESOLVED);
}

void test_pyramid_reference_and_large_parallelism_chunk() {
  // Identity 3D pyramid map x=u, y=v, z=w with query inside pyramid near base z = 2^-1074.
  const double item_min[3] = {-0.1, -0.1, -0.1};
  const double item_max[3] = {1.1, 1.1, 1.1};
  const int64_t left[1] = {-1};
  const int64_t right[1] = {-1};
  const int64_t leaf_id[1] = {0};
  const int64_t leaf_items[1] = {0};
  phx_mc_bvh_tree_view tree{};
  tree.node_count = 1;
  tree.leaf_count = 1;
  tree.leaf_width = 1;
  tree.item_count = 1;
  tree.node_min = item_min;
  tree.node_max = item_max;
  tree.left = left;
  tree.right = right;
  tree.leaf = leaf_id;
  tree.leaf_items = leaf_items;
  tree.item_min = item_min;
  tree.item_max = item_max;

  const int64_t toff[4] = {0, 1, 2, 3};
  const int32_t texp[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  const double tcoef[3] = {1.0, 1.0, 1.0};
  const double queries[3] = {0.5, 0.5, std::numeric_limits<double>::denorm_min()};

  phx_mc_mapped_locate_request req{};
  req.tree = &tree;
  req.ref_dim = 3;
  req.ambient_dim = 3;
  req.cell_kind = PHX_MC_MAPPED_PYRAMID;
  req.cell_count = 1;
  req.term_offsets = toff;
  req.term_exponents = texp;
  req.term_coeffs = tcoef;
  req.query_count = 1;
  req.query_points = queries;
  req.residual_tolerance = 1e-12;
  req.reference_tolerance = 1e-12;
  req.parameter_resolution = 1e-12;
  req.max_subdivisions = 64;
  // Would overflow int32_t if multiplied by 4 without widening to int64_t.
  req.parallelism = (std::numeric_limits<int32_t>::max() / 2) + 1;

  phx_mc_mapped_locate_output out{};
  PHX_CHECK(phx_mc_mapped_locate_polynomial(&req, &out) == PHX_MC_OK);
  PHX_CHECK(out.pair_count == 1);
}

}  // namespace

int main() {
  test_curved_quad_locate_and_jacobian();
  test_curved_surface_embedding_and_ambiguous_fold();
  test_pyramid_reference_and_large_parallelism_chunk();
  return phx::mc::test::finish("test_mapped_locator");
}
