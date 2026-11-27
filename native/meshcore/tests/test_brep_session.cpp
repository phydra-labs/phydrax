// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "angle.hpp"
#include "brep_boolean.hpp"
#include "brep_session.hpp"
#include "brep_trim_arrange.hpp"
#include "bvh_query.hpp"
#include "check.hpp"

namespace {

using namespace phx::mc::brep;

// Helper to verify bitwise equality of two double vectors.
bool bitwise_equal_doubles(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (std::bit_cast<uint64_t>(a[i]) != std::bit_cast<uint64_t>(b[i])) return false;
  }
  return true;
}

bool bitwise_equal_sessions(const BrepSession& a, const BrepSession& b) {
  return bitwise_equal_doubles(a.vertex_points(), b.vertex_points()) &&
         bitwise_equal_doubles(a.vertex_tolerances(), b.vertex_tolerances()) &&
         a.edge_v0() == b.edge_v0() && a.edge_v1() == b.edge_v1() &&
         bitwise_equal_doubles(a.edge_bbox_min(), b.edge_bbox_min()) &&
         bitwise_equal_doubles(a.edge_bbox_max(), b.edge_bbox_max()) &&
         a.coedge_edge() == b.coedge_edge() && a.coedge_sense() == b.coedge_sense() &&
         a.coedge_uv_offset() == b.coedge_uv_offset() &&
         a.coedge_uv_count() == b.coedge_uv_count() &&
         bitwise_equal_doubles(a.coedge_uv_points(), b.coedge_uv_points()) &&
         a.loop_face() == b.loop_face() &&
         a.loop_coedge_offset() == b.loop_coedge_offset() &&
         a.loop_coedge_count() == b.loop_coedge_count() &&
         a.loop_is_outer() == b.loop_is_outer() &&
         a.face_orientation() == b.face_orientation() &&
         bitwise_equal_doubles(a.face_plane_normal(), b.face_plane_normal()) &&
         bitwise_equal_doubles(a.face_plane_offset(), b.face_plane_offset()) &&
         a.face_loop_offset() == b.face_loop_offset() &&
         a.face_loop_count() == b.face_loop_count() &&
         a.shell_face_offset() == b.shell_face_offset() &&
         a.shell_face_count() == b.shell_face_count() &&
         a.shell_faces() == b.shell_faces() &&
         a.shell_face_orientations() == b.shell_face_orientations() &&
         a.shell_is_closed() == b.shell_is_closed() &&
         a.shell_signed_volume_sign() == b.shell_signed_volume_sign() &&
         bitwise_equal_doubles(a.shell_signed_volume(), b.shell_signed_volume()) &&
         a.solid_shell_offset() == b.solid_shell_offset() &&
         a.solid_shell_count() == b.solid_shell_count() &&
         a.solid_shells() == b.solid_shells() &&
         bitwise_equal_doubles(a.face_bvh().node_min(), b.face_bvh().node_min()) &&
         bitwise_equal_doubles(a.face_bvh().node_max(), b.face_bvh().node_max()) &&
         a.face_bvh().order() == b.face_bvh().order();
}

// Verify watertight manifoldness of a single-sided closed B-Rep session:
// every edge has exactly one +1 coedge and one -1 coedge, and every shell is closed.
bool is_watertight_manifold(const BrepSession& s) {
  if (s.shell_count() == 0 || s.solid_count() == 0) return false;
  for (int32_t sh = 0; sh < s.shell_count(); ++sh) {
    if (s.shell_is_closed()[static_cast<std::size_t>(sh)] == 0) return false;
  }
  const int32_t ec = s.edge_count();
  std::vector<int32_t> pos_cnt(static_cast<std::size_t>(ec), 0);
  std::vector<int32_t> neg_cnt(static_cast<std::size_t>(ec), 0);
  for (int32_t c = 0; c < s.coedge_count(); ++c) {
    const int32_t e = s.coedge_edge()[static_cast<std::size_t>(c)];
    if (e < 0 || e >= ec) return false;
    if (s.coedge_sense()[static_cast<std::size_t>(c)] > 0) {
      ++pos_cnt[static_cast<std::size_t>(e)];
    } else {
      ++neg_cnt[static_cast<std::size_t>(e)];
    }
  }
  for (int32_t e = 0; e < ec; ++e) {
    const std::size_t eu = static_cast<std::size_t>(e);
    if (pos_cnt[eu] != neg_cnt[eu] || pos_cnt[eu] == 0) return false;
  }
  return true;
}

TrimArrangeInput make_rect_input(double x0, double y0, double x1, double y1) {
  TrimArrangeInput in;
  const std::array<double, 2> pts[4] = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
  for (int32_t i = 0; i < 4; ++i) {
    TrimArc2D arc;
    arc.source_arc_id = i;
    arc.curve_id = i;
    arc.start_vertex_id = i;
    arc.end_vertex_id = (i + 1) % 4;
    arc.loop_id = 0;
    arc.uv_points = {pts[i], pts[(i + 1) % 4]};
    in.boundary_arcs.push_back(std::move(arc));
  }
  return in;
}

// ------------------------------------------------------------------ Test 1: UV Trim Arrangement

void test_uv_trim_arrangement() {
  // 1a. Rectangle [0, 2] x [0, 1] split by diagonal.
  {
    TrimArrangeInput in = make_rect_input(0.0, 0.0, 2.0, 1.0);
    TrimArc2D diag;
    diag.source_arc_id = 100;
    diag.uv_points = {{0.0, 0.0}, {2.0, 1.0}};
    in.intersection_arcs.push_back(diag);

    const TrimArrangeResult res = TrimArrangement2D::arrange(in);
    PHX_CHECK(res.status == TrimArrangeStatus::kOk);
    PHX_CHECK(res.cells.size() == 2);
    double sum_area = 0.0;
    for (const auto& c : res.cells) {
      PHX_CHECK(c.outer_loop.edges.size() == 3);
      PHX_CHECK(c.hole_loops.empty());
      PHX_CHECK_NEAR(c.signed_area, 1.0, 1e-12);
      PHX_CHECK(std::find(c.parent_arc_ids.begin(), c.parent_arc_ids.end(), 100) !=
                c.parent_arc_ids.end());
      sum_area += c.signed_area;
    }
    PHX_CHECK_NEAR(sum_area, 2.0, 1e-12);
  }

  // 1b. Rectangle [0, 2] x [0, 1] split by cross (4 quadrants).
  {
    TrimArrangeInput in = make_rect_input(0.0, 0.0, 2.0, 1.0);
    TrimArc2D vcut;
    vcut.source_arc_id = 101;
    vcut.uv_points = {{1.0, -0.5}, {1.0, 1.5}};
    TrimArc2D hcut;
    hcut.source_arc_id = 102;
    hcut.uv_points = {{-0.5, 0.5}, {2.5, 0.5}};
    in.intersection_arcs.push_back(vcut);
    in.intersection_arcs.push_back(hcut);

    const TrimArrangeResult res = TrimArrangement2D::arrange(in);
    PHX_CHECK(res.status == TrimArrangeStatus::kOk);
    PHX_CHECK(res.cells.size() == 4);
    double sum_area = 0.0;
    for (const auto& c : res.cells) {
      PHX_CHECK(c.outer_loop.edges.size() == 4);
      PHX_CHECK_NEAR(c.signed_area, 0.5, 1e-12);
      sum_area += c.signed_area;
    }
    PHX_CHECK_NEAR(sum_area, 2.0, 1e-12);
  }

  // 1c. Rectangle [0, 2] x [0, 1] split by interior square hole [0.5, 1.5] x [0.25, 0.75].
  {
    TrimArrangeInput in = make_rect_input(0.0, 0.0, 2.0, 1.0);
    const std::array<double, 2> hpts[4] = {{0.5, 0.25}, {1.5, 0.25}, {1.5, 0.75}, {0.5, 0.75}};
    for (int i = 0; i < 4; ++i) {
      TrimArc2D arc;
      arc.source_arc_id = 200 + i;
      arc.uv_points = {hpts[i], hpts[(i + 1) % 4]};
      in.intersection_arcs.push_back(std::move(arc));
    }

    const TrimArrangeResult res = TrimArrangement2D::arrange(in);
    PHX_CHECK(res.status == TrimArrangeStatus::kOk);
    PHX_CHECK(res.cells.size() == 2);
    bool saw_annulus = false;
    bool saw_inner = false;
    for (const auto& c : res.cells) {
      if (c.hole_loops.size() == 1) {
        saw_annulus = true;
        PHX_CHECK_NEAR(c.signed_area, 1.5, 1e-12);
        // Verify interior_point is strictly outside the inner square!
        const bool in_hole =
            c.interior_point[0] >= 0.5 && c.interior_point[0] <= 1.5 &&
            c.interior_point[1] >= 0.25 && c.interior_point[1] <= 0.75;
        PHX_CHECK(!in_hole);
      } else {
        saw_inner = true;
        PHX_CHECK(c.hole_loops.empty());
        PHX_CHECK_NEAR(c.signed_area, 0.5, 1e-12);
        PHX_CHECK(c.interior_point[0] > 0.5 && c.interior_point[0] < 1.5);
        PHX_CHECK(c.interior_point[1] > 0.25 && c.interior_point[1] < 0.75);
      }
    }
    PHX_CHECK(saw_annulus && saw_inner);
  }

  // 1d. Periodic cylinder seam wrap: [0, 2*pi] x [0, 1] with a cut box straddling u = 0 / 2*pi!
  {
    const double two_pi = 2.0 * phx::mc::angle::kPi;
    TrimArrangeInput in = make_rect_input(0.0, 0.0, two_pi, 1.0);
    in.periods[0] = two_pi;
    in.periods[1] = 0.0;

    // A closed square patch spanning u in [-0.4, +0.4], v in [0.25, 0.75], provided in
    // wrapped [0, 2*pi) coordinates so its horizontal edges jump across the seam!
    const double u_left = two_pi - 0.4;
    const double u_right = 0.4;
    TrimArc2D e0, e1, e2, e3;
    e0.source_arc_id = 300;
    e0.uv_points = {{u_left, 0.25}, {u_right, 0.25}};  // wraps across 2*pi!
    e1.source_arc_id = 301;
    e1.uv_points = {{u_right, 0.25}, {u_right, 0.75}};
    e2.source_arc_id = 302;
    e2.uv_points = {{u_right, 0.75}, {u_left, 0.75}};  // wraps back across 0!
    e3.source_arc_id = 303;
    e3.uv_points = {{u_left, 0.75}, {u_left, 0.25}};
    in.intersection_arcs = {e0, e1, e2, e3};

    const TrimArrangeResult res = TrimArrangement2D::arrange(in);
    PHX_CHECK(res.status == TrimArrangeStatus::kOk);
    // Splits into 3 cells: right half-patch (0.4 x 0.5 = 0.2), left half-patch (0.4 x 0.5 = 0.2),
    // and the complement region (2*pi - 0.4).
    PHX_CHECK(res.cells.size() == 3);
    double sum_area = 0.0;
    int small_patches = 0;
    for (const auto& c : res.cells) {
      sum_area += c.signed_area;
      if (std::fabs(c.signed_area - 0.2) < 1e-9) ++small_patches;
    }
    PHX_CHECK(small_patches == 2);
    PHX_CHECK_NEAR(sum_area, two_pi, 1e-11);
  }

  // 1e. Collinear segment overlap deduplication.
  {
    TrimArrangeInput in = make_rect_input(0.0, 0.0, 2.0, 1.0);
    // Overlapping cuts collinear with bottom edge + two overlapping vertical cuts at x = 1.
    TrimArc2D c0, c1, c2, c3, c4;
    c0.source_arc_id = 400;
    c0.uv_points = {{0.0, 0.0}, {2.0, 0.0}};
    c1.source_arc_id = 401;
    c1.uv_points = {{0.5, 0.0}, {1.5, 0.0}};
    c2.source_arc_id = 402;
    c2.uv_points = {{-0.5, 0.0}, {1.0, 0.0}};
    c3.source_arc_id = 403;
    c3.uv_points = {{1.0, -0.5}, {1.0, 0.7}};
    c4.source_arc_id = 404;
    c4.uv_points = {{1.0, 0.3}, {1.0, 1.5}};
    in.intersection_arcs = {c0, c1, c2, c3, c4};

    const TrimArrangeResult res = TrimArrangement2D::arrange(in);
    PHX_CHECK(res.status == TrimArrangeStatus::kOk);
    PHX_CHECK(res.cells.size() == 2);
    PHX_CHECK_NEAR(res.cells[0].signed_area, 1.0, 1e-12);
    PHX_CHECK_NEAR(res.cells[1].signed_area, 1.0, 1e-12);
  }

  // 1f. Open-loop refusal & self-intersecting boundary refusal.
  {
    TrimArrangeInput open_in = make_rect_input(0.0, 0.0, 1.0, 1.0);
    open_in.boundary_arcs.pop_back();  // Leave loop open!
    const TrimArrangeResult open_res = TrimArrangement2D::arrange(open_in);
    PHX_CHECK(open_res.status == TrimArrangeStatus::kOpenLoop);

    TrimArrangeInput bow_in;
    const std::array<double, 2> bow[4] = {{0.0, 0.0}, {1.0, 1.0}, {1.0, 0.0}, {0.0, 1.0}};
    for (int32_t i = 0; i < 4; ++i) {
      TrimArc2D arc;
      arc.source_arc_id = i;
      arc.loop_id = 0;
      arc.uv_points = {bow[i], bow[(i + 1) % 4]};
      bow_in.boundary_arcs.push_back(std::move(arc));
    }
    const TrimArrangeResult bow_res = TrimArrangement2D::arrange(bow_in);
    PHX_CHECK(bow_res.status == TrimArrangeStatus::kSelfIntersecting);
  }

  // 1g. Large grid O((n+k) log n) arrangement: 20x20 = 400 cells.
  {
    TrimArrangeInput in = make_rect_input(0.0, 0.0, 1.0, 1.0);
    for (int i = 1; i < 20; ++i) {
      const double t = static_cast<double>(i) / 20.0;
      TrimArc2D v, h;
      v.source_arc_id = 500 + i;
      v.uv_points = {{t, 0.0}, {t, 1.0}};
      h.source_arc_id = 600 + i;
      h.uv_points = {{0.0, t}, {1.0, t}};
      in.intersection_arcs.push_back(std::move(v));
      in.intersection_arcs.push_back(std::move(h));
    }
    const TrimArrangeResult res = TrimArrangement2D::arrange(in);
    PHX_CHECK(res.status == TrimArrangeStatus::kOk);
    PHX_CHECK(res.cells.size() == 400);
    double sum_area = 0.0;
    for (const auto& c : res.cells) sum_area += c.signed_area;
    PHX_CHECK_NEAR(sum_area, 1.0, 1e-11);
  }
}

// ------------------------------------------------------------------ Test 2: BVH Broad-Phase Parity

void test_bvh_broad_phase_parity() {
  // Build two multi-box sessions (60 faces each) with deterministic pseudo-random placements.
  auto make_box_grid_session = [](int nx, int ny, double ox, double oy, double oz) -> BrepSession {
    BrepSession s;
    for (int ix = 0; ix < nx; ++ix) {
      for (int iy = 0; iy < ny; ++iy) {
        const double x0 = ox + static_cast<double>(ix) * 1.5;
        const double y0 = oy + static_cast<double>(iy) * 1.5;
        const double z0 = oz + static_cast<double>((ix + iy) % 3) * 0.4;
        const double mn[3] = {x0, y0, z0};
        const double mx[3] = {x0 + 1.0, y0 + 1.0, z0 + 1.0};
        const BrepSession box = make_box_session(mn, mx);
        const int32_t v_off = s.vertex_count();
        const int32_t e_off = s.edge_count();
        for (int32_t v = 0; v < box.vertex_count(); ++v) s.add_vertex(box.vertex_point(v));
        for (int32_t e = 0; e < box.edge_count(); ++e) {
          s.add_edge(box.edge_v0()[static_cast<std::size_t>(e)] + v_off,
                     box.edge_v1()[static_cast<std::size_t>(e)] + v_off);
        }
        for (int32_t f = 0; f < box.face_count(); ++f) {
          const std::size_t fu = static_cast<std::size_t>(f);
          const int32_t new_f = s.face_count();
          const int64_t new_l_off = static_cast<int64_t>(s.loop_count());
          const int64_t l_off = box.face_loop_offset()[fu];
          const int32_t l_cnt = box.face_loop_count()[fu];
          for (int32_t li = 0; li < l_cnt; ++li) {
            const std::size_t lu = static_cast<std::size_t>(l_off + li);
            const int64_t new_c_off = static_cast<int64_t>(s.coedge_count());
            const int64_t c_off = box.loop_coedge_offset()[lu];
            const int32_t c_cnt = box.loop_coedge_count()[lu];
            for (int32_t ci = 0; ci < c_cnt; ++ci) {
              const std::size_t cu = static_cast<std::size_t>(c_off + ci);
              const int64_t uoff = box.coedge_uv_offset()[cu];
              const int32_t ucnt = box.coedge_uv_count()[cu];
              s.add_coedge(box.coedge_edge()[cu] + e_off, box.coedge_sense()[cu],
                           &box.coedge_uv_points()[static_cast<std::size_t>(uoff) * 2], ucnt);
            }
            s.add_loop(new_f, new_c_off, c_cnt, box.loop_is_outer()[lu] != 0);
          }
          s.add_face(-1, box.face_orientation()[fu], &box.face_periods()[fu * 2],
                     &box.face_uv_domain()[fu * 4], new_l_off, l_cnt, true,
                     &box.face_plane_normal()[fu * 3], box.face_plane_offset()[fu]);
        }
      }
    }
    s.reconstruct_shells(nullptr, 1);
    return s;
  };

  const BrepSession a = make_box_grid_session(5, 4, 0.0, 0.0, 0.0);    // 120 faces
  const BrepSession b = make_box_grid_session(5, 4, 0.6, 0.6, 0.2);    // 120 faces
  PHX_CHECK(a.generation() >= 1);
  PHX_CHECK(a.face_count() == 120);
  PHX_CHECK(b.face_count() == 120);
  PHX_CHECK(a.solid_count() == 20);

  // Verify phx_mc_bvh_tree_view validity!
  const phx_mc_bvh_tree_view av = a.face_bvh().view();
  const phx_mc_bvh_tree_view bv = b.face_bvh().view();
  PHX_CHECK(phx::mc::bvh::tree_valid(&av, 3));
  PHX_CHECK(phx::mc::bvh::tree_valid(&bv, 3));

  const double tol = 1e-6;
  // Brute-force cross pairs.
  std::vector<FacePair> brute_cross;
  for (int32_t fa = 0; fa < a.face_count(); ++fa) {
    const double* amin = &a.face_bbox_min()[static_cast<std::size_t>(fa) * 3];
    const double* amax = &a.face_bbox_max()[static_cast<std::size_t>(fa) * 3];
    for (int32_t fb = 0; fb < b.face_count(); ++fb) {
      const double* bmin = &b.face_bbox_min()[static_cast<std::size_t>(fb) * 3];
      const double* bmax = &b.face_bbox_max()[static_cast<std::size_t>(fb) * 3];
      if (amin[0] <= bmax[0] + tol && bmin[0] <= amax[0] + tol &&
          amin[1] <= bmax[1] + tol && bmin[1] <= amax[1] + tol &&
          amin[2] <= bmax[2] + tol && bmin[2] <= amax[2] + tol) {
        brute_cross.push_back({fa, fb});
      }
    }
  }
  std::sort(brute_cross.begin(), brute_cross.end());

  for (int32_t workers : {1, 2, 4, 8}) {
    const auto bvh_pairs = a.broad_phase_face_pairs(b, workers, tol);
    PHX_CHECK(bvh_pairs == brute_cross);
  }

  // Brute-force self pairs.
  std::vector<FacePair> brute_self;
  for (int32_t i = 0; i < a.face_count(); ++i) {
    const double* amin = &a.face_bbox_min()[static_cast<std::size_t>(i) * 3];
    const double* amax = &a.face_bbox_max()[static_cast<std::size_t>(i) * 3];
    for (int32_t j = i + 1; j < a.face_count(); ++j) {
      const double* bmin = &a.face_bbox_min()[static_cast<std::size_t>(j) * 3];
      const double* bmax = &a.face_bbox_max()[static_cast<std::size_t>(j) * 3];
      if (amin[0] <= bmax[0] + tol && bmin[0] <= amax[0] + tol &&
          amin[1] <= bmax[1] + tol && bmin[1] <= amax[1] + tol &&
          amin[2] <= bmax[2] + tol && bmin[2] <= amax[2] + tol) {
        brute_self.push_back({i, j});
      }
    }
  }
  std::sort(brute_self.begin(), brute_self.end());
  for (int32_t workers : {1, 2, 4, 8}) {
    const auto self_pairs = a.broad_phase_self_face_pairs(workers, tol);
    PHX_CHECK(self_pairs == brute_self);
  }

  // Exported phx_mc_cad_model check.
  ExportedCadModel exported;
  PHX_CHECK(a.export_cad_model(exported) == PHX_MC_OK);
  const phx_mc_cad_model view = exported.view();
  PHX_CHECK(view.surface_count == a.face_count());
  PHX_CHECK(view.curve_count == a.edge_count());
  PHX_CHECK(view.corner_count == a.vertex_count());
  PHX_CHECK(view.region_count == a.solid_count());
}

// ------------------------------------------------------------------ Test 3: Box Booleans & Cavity

void test_box_booleans_and_cavity() {
  // 3a. Offset overlapping boxes: A = [0, 2]^3, B = [1, 3]^3.
  const double a_min[3] = {0.0, 0.0, 0.0};
  const double a_max[3] = {2.0, 2.0, 2.0};
  const double b_min[3] = {1.0, 1.0, 1.0};
  const double b_max[3] = {3.0, 3.0, 3.0};
  const BrepSession box_a = make_box_session(a_min, a_max);
  const BrepSession box_b = make_box_session(b_min, b_max);
  PHX_CHECK_NEAR(box_a.total_volume(), 8.0, 1e-12);
  PHX_CHECK_NEAR(box_b.total_volume(), 8.0, 1e-12);

  // Union: V = 20, E = 30, F = 12, V - E + F = 2, vol = 15.
  {
    const BooleanResult u = boolean_brep_sessions(box_a, box_b, BooleanOp::kUnion, {4, 1e-9});
    PHX_CHECK(u.status == BooleanStatus::kOk);
    PHX_CHECK(is_watertight_manifold(u.session));
    PHX_CHECK(u.session.solid_count() == 1);
    PHX_CHECK(u.session.shell_count() == 1);
    PHX_CHECK(u.session.vertex_count() == 20);
    PHX_CHECK(u.session.edge_count() == 30);
    PHX_CHECK(u.session.face_count() == 12);
    PHX_CHECK(u.session.vertex_count() - u.session.edge_count() + u.session.face_count() == 2);
    PHX_CHECK_NEAR(u.session.total_volume(), 15.0, 1e-11);
    PHX_CHECK(static_cast<int32_t>(u.face_lineage.size()) == u.session.face_count());
  }

  // Intersection: V = 8, E = 12, F = 6, V - E + F = 2, vol = 1.
  {
    const BooleanResult inter =
        boolean_brep_sessions(box_a, box_b, BooleanOp::kIntersection, {4, 1e-9});
    PHX_CHECK(inter.status == BooleanStatus::kOk);
    PHX_CHECK(is_watertight_manifold(inter.session));
    PHX_CHECK(inter.session.solid_count() == 1);
    PHX_CHECK(inter.session.vertex_count() == 8);
    PHX_CHECK(inter.session.edge_count() == 12);
    PHX_CHECK(inter.session.face_count() == 6);
    PHX_CHECK(inter.session.vertex_count() - inter.session.edge_count() +
                  inter.session.face_count() ==
              2);
    PHX_CHECK_NEAR(inter.session.total_volume(), 1.0, 1e-11);
  }

  // Difference: V = 14, E = 21, F = 9, V - E + F = 2, vol = 7.
  {
    const BooleanResult diff =
        boolean_brep_sessions(box_a, box_b, BooleanOp::kDifference, {4, 1e-9});
    PHX_CHECK(diff.status == BooleanStatus::kOk);
    PHX_CHECK(is_watertight_manifold(diff.session));
    PHX_CHECK(diff.session.solid_count() == 1);
    PHX_CHECK(diff.session.vertex_count() == 14);
    PHX_CHECK(diff.session.edge_count() == 21);
    PHX_CHECK(diff.session.face_count() == 9);
    PHX_CHECK(diff.session.vertex_count() - diff.session.edge_count() +
                  diff.session.face_count() ==
              2);
    PHX_CHECK_NEAR(diff.session.total_volume(), 7.0, 1e-11);
  }

  // Partition: 3 closed solids (A\B = 7, B\A = 7, A∩B = 1), total volume = 15.
  {
    const BooleanResult part =
        boolean_brep_sessions(box_a, box_b, BooleanOp::kPartition, {4, 1e-9});
    PHX_CHECK(part.status == BooleanStatus::kOk);
    PHX_CHECK(part.session.solid_count() == 3);
    PHX_CHECK_NEAR(part.session.total_volume(), 15.0, 1e-11);
    for (int32_t sh = 0; sh < part.session.shell_count(); ++sh) {
      PHX_CHECK(part.session.shell_is_closed()[static_cast<std::size_t>(sh)] == 1);
    }
    const double probes[9] = {0.5, 0.5, 0.5, 1.5, 1.5, 1.5, 2.5, 2.5, 2.5};
    const auto locs = part.session.locate_point_in_solids(probes, 3, 2);
    PHX_CHECK(locs[0].status == PointSolidStatus::kInside);
    PHX_CHECK(locs[1].status == PointSolidStatus::kInside);
    PHX_CHECK(locs[2].status == PointSolidStatus::kInside);
    PHX_CHECK(locs[0].solid_id != locs[1].solid_id);
    PHX_CHECK(locs[1].solid_id != locs[2].solid_id);
    PHX_CHECK(locs[0].solid_id != locs[2].solid_id);
  }

  // 3b. Hollow box cavity: [0, 10]^3 \ [2, 8]^3 -> V = 16, E = 24, F = 12, V - E + F = 4!
  {
    const double out_min[3] = {0.0, 0.0, 0.0};
    const double out_max[3] = {10.0, 10.0, 10.0};
    const double in_min[3] = {2.0, 2.0, 2.0};
    const double in_max[3] = {8.0, 8.0, 8.0};
    const BrepSession outer = make_box_session(out_min, out_max);
    const BrepSession inner = make_box_session(in_min, in_max);

    const BooleanResult hollow =
        boolean_brep_sessions(outer, inner, BooleanOp::kDifference, {4, 1e-9});
    PHX_CHECK(hollow.status == BooleanStatus::kOk);
    PHX_CHECK(is_watertight_manifold(hollow.session));
    PHX_CHECK(hollow.session.solid_count() == 1);
    PHX_CHECK(hollow.session.shell_count() == 2);
    PHX_CHECK(hollow.session.vertex_count() == 16);
    PHX_CHECK(hollow.session.edge_count() == 24);
    PHX_CHECK(hollow.session.face_count() == 12);
    PHX_CHECK(hollow.session.vertex_count() - hollow.session.edge_count() +
                  hollow.session.face_count() ==
              4);
    PHX_CHECK_NEAR(hollow.session.total_volume(), 784.0, 1e-10);

    // Point location inside cavity vs wall vs boundary vs exterior!
    const double pts[12] = {
        5.0, 5.0, 5.0,   // cavity interior -> outside solid
        1.0, 5.0, 5.0,   // wall interior -> inside solid 0
        0.0, 5.0, 5.0,   // outer boundary
        -2.0, 5.0, 5.0,  // exterior
    };
    const auto locs = hollow.session.locate_point_in_solids(pts, 4, 2);
    PHX_CHECK(locs[0].status == PointSolidStatus::kOutside);
    PHX_CHECK(locs[1].status == PointSolidStatus::kInside && locs[1].solid_id == 0);
    PHX_CHECK(locs[2].status == PointSolidStatus::kOnBoundary);
    PHX_CHECK(locs[3].status == PointSolidStatus::kOutside);
  }

  // 3c. Coplanar flush overlap, face-to-face touch, through-hole, and T-junction stack.
  {
    const double m0[3] = {0.0, 0.0, 0.0}, M0[3] = {2.0, 2.0, 2.0};
    const double m1[3] = {1.0, 0.0, 0.0}, M1[3] = {3.0, 2.0, 2.0};
    const BrepSession s0 = make_box_session(m0, M0);
    const BrepSession s1 = make_box_session(m1, M1);
    const auto u_flush = boolean_brep_sessions(s0, s1, BooleanOp::kUnion, {2, 1e-9});
    const auto i_flush = boolean_brep_sessions(s0, s1, BooleanOp::kIntersection, {2, 1e-9});
    const auto d_flush = boolean_brep_sessions(s0, s1, BooleanOp::kDifference, {2, 1e-9});
    PHX_CHECK(u_flush.status == BooleanStatus::kOk && is_watertight_manifold(u_flush.session));
    PHX_CHECK(i_flush.status == BooleanStatus::kOk && is_watertight_manifold(i_flush.session));
    PHX_CHECK(d_flush.status == BooleanStatus::kOk && is_watertight_manifold(d_flush.session));
    PHX_CHECK_NEAR(u_flush.session.total_volume(), 12.0, 1e-10);
    PHX_CHECK_NEAR(i_flush.session.total_volume(), 4.0, 1e-10);
    PHX_CHECK_NEAR(d_flush.session.total_volume(), 4.0, 1e-10);

    // Face-to-face touch: [0,1]^3 and [1,2]x[0,1]^2.
    const double t0[3] = {0.0, 0.0, 0.0}, T0[3] = {1.0, 1.0, 1.0};
    const double t1[3] = {1.0, 0.0, 0.0}, T1[3] = {2.0, 1.0, 1.0};
    const BrepSession st0 = make_box_session(t0, T0);
    const BrepSession st1 = make_box_session(t1, T1);
    const auto u_touch = boolean_brep_sessions(st0, st1, BooleanOp::kUnion, {2, 1e-9});
    const auto i_touch = boolean_brep_sessions(st0, st1, BooleanOp::kIntersection, {2, 1e-9});
    PHX_CHECK(u_touch.status == BooleanStatus::kOk && is_watertight_manifold(u_touch.session));
    PHX_CHECK_NEAR(u_touch.session.total_volume(), 2.0, 1e-10);
    PHX_CHECK(i_touch.status == BooleanStatus::kOk && i_touch.session.face_count() == 0);

    // Through-hole punch (genus 1): [0,4]x[0,4]x[0,2] \ [1,3]x[1,3]x[-1,3].
    const double p0[3] = {0.0, 0.0, 0.0}, P0[3] = {4.0, 4.0, 2.0};
    const double p1[3] = {1.0, 1.0, -1.0}, P1[3] = {3.0, 3.0, 3.0};
    const BrepSession plate = make_box_session(p0, P0);
    const BrepSession punch = make_box_session(p1, P1);
    const auto holed = boolean_brep_sessions(plate, punch, BooleanOp::kDifference, {4, 1e-9});
    PHX_CHECK(holed.status == BooleanStatus::kOk && is_watertight_manifold(holed.session));
    PHX_CHECK_NEAR(holed.session.total_volume(), 24.0, 1e-10);
    const double q_hole[3] = {2.0, 2.0, 1.0};
    const double q_wall[3] = {0.5, 0.5, 1.0};
    PHX_CHECK(holed.session.locate_single_point(q_hole).status == PointSolidStatus::kOutside);
    PHX_CHECK(holed.session.locate_single_point(q_wall).status == PointSolidStatus::kInside);

    // Stacked T-junction box: [0,2]^3 U [0.5, 1.5] x [0, 1] x [2, 3].
    const double sm[3] = {0.5, 0.0, 2.0}, sM[3] = {1.5, 1.0, 3.0};
    const BrepSession stack_top = make_box_session(sm, sM);
    const auto stacked = boolean_brep_sessions(s0, stack_top, BooleanOp::kUnion, {4, 1e-9});
    PHX_CHECK(stacked.status == BooleanStatus::kOk && is_watertight_manifold(stacked.session));
    PHX_CHECK_NEAR(stacked.session.total_volume(), 9.0, 1e-10);
  }
}

// ------------------------------------------------------------------ Test 4: 1,000-Face Industrial Benchmark

// Build a single watertight ribbed/notched comb solid with `4 * num_fins + 6` faces.
// Base spans [x0, x0 + L] x [y0, y0 + base_h] x [z_min, z_max], with `num_fins` rectangular
// fins of width `fin_w` and height `fin_h` rising along +Y (or transposed if `transpose_xy`).
BrepSession make_ribbed_comb_solid(int num_fins, double pitch, double fin_w, double base_h,
                                   double fin_h, double z_min, double z_max, double ox, double oy,
                                   bool transpose_xy) {
  std::vector<std::array<double, 2>> poly;
  const double total_len = static_cast<double>(num_fins) * pitch + (pitch - fin_w);
  poly.reserve(static_cast<std::size_t>(num_fins) * 4 + 4);
  poly.push_back({ox, oy});
  poly.push_back({ox + total_len, oy});
  poly.push_back({ox + total_len, oy + base_h});
  for (int i = num_fins - 1; i >= 0; --i) {
    const double x_l = ox + (pitch - fin_w) * 0.5 + static_cast<double>(i) * pitch;
    const double x_r = x_l + fin_w;
    poly.push_back({x_r, oy + base_h});
    poly.push_back({x_r, oy + base_h + fin_h});
    poly.push_back({x_l, oy + base_h + fin_h});
    poly.push_back({x_l, oy + base_h});
  }
  poly.push_back({ox, oy + base_h});

  if (transpose_xy) {
    for (auto& p : poly) std::swap(p[0], p[1]);
    std::reverse(poly.begin(), poly.end());
  }
  return make_extruded_prism_session(poly, {}, z_min, z_max);
}

void test_curved_ssi_hook() {
  // Verify non-planar faces refuse with kUnresolved when no curved_ssi callback is supplied,
  // and invoke the supplied CurvedSsiCallback cleanly when provided.
  BrepSession nonplanar;
  const double pts[4][3] = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {1.0, 1.0, 0.0}, {0.0, 1.0, 0.0}};
  for (int i = 0; i < 4; ++i) nonplanar.add_vertex(pts[i]);
  for (int i = 0; i < 4; ++i) nonplanar.add_edge(i, (i + 1) % 4);
  for (int i = 0; i < 4; ++i) {
    const double uv[4] = {pts[i][0], pts[i][1], pts[(i + 1) % 4][0], pts[(i + 1) % 4][1]};
    nonplanar.add_coedge(i, 1, uv, 2);
  }
  nonplanar.add_loop(0, 0, 4, true);
  const double periods[2] = {0.0, 0.0};
  const double dom[4] = {0.0, 1.0, 0.0, 1.0};
  nonplanar.add_face(0, 1, periods, dom, 0, 1, false);
  nonplanar.commit();

  const double bmin[3] = {0.25, 0.25, -0.5};
  const double bmax[3] = {0.75, 0.75, 0.5};
  const BrepSession box = make_box_session(bmin, bmax);

  // Without callback -> kUnresolved.
  const BooleanResult no_cb =
      boolean_brep_sessions(nonplanar, box, BooleanOp::kUnion, {1, 1e-9, nullptr});
  PHX_CHECK(no_cb.status == BooleanStatus::kUnresolved);

  // With callback returning false -> kUnresolved; returning true -> invoked for every broad-phase pair.
  int call_count = 0;
  BooleanOptions opts;
  opts.parallelism = 1;
  opts.tolerance = 1e-9;
  opts.curved_ssi = [&](const BrepSession&, int32_t, const BrepSession&, int32_t,
                        FacePairSsiResult&) -> bool {
    ++call_count;
    return false;
  };
  const BooleanResult cb_fail = boolean_brep_sessions(nonplanar, box, BooleanOp::kUnion, opts);
  PHX_CHECK(cb_fail.status == BooleanStatus::kUnresolved);
  PHX_CHECK(call_count >= 1);
}

void test_industrial_1000_face_boolean_benchmark() {
  // Part A: 1,012-face Industrial Ribbed/Notched Heat-Sink Manifold Boolean Benchmark.
  // Solid A: 125 fins along X (506 faces), z in [0, 4], base y in [0, 20], fins y in [20, 50].
  // Solid B: 125 offset fins along X (506 faces), shifted dx=+0.25, dy=+15.0, z in [2, 6]
  //          (overlapping all 125 fins and base plates across both solids!).
  const int n_fins = 125;
  const double pitch = 1.0;
  const double fin_w = 0.5;
  const double base_a = 20.0;
  const double fin_a = 30.0;
  const double base_b = 10.0;
  const double fin_b = 20.0;
  const double dx = 0.25;
  const double dy = 15.0;

  const BrepSession solid_a =
      make_ribbed_comb_solid(n_fins, pitch, fin_w, base_a, fin_a, 0.0, 4.0, 0.0, 0.0, false);
  const BrepSession solid_b =
      make_ribbed_comb_solid(n_fins, pitch, fin_w, base_b, fin_b, 2.0, 6.0, dx, dy, false);

  PHX_CHECK(solid_a.face_count() == 506);
  PHX_CHECK(solid_b.face_count() == 506);
  PHX_CHECK(is_watertight_manifold(solid_a));
  PHX_CHECK(is_watertight_manifold(solid_b));

  const double len_a = static_cast<double>(n_fins) * pitch + (pitch - fin_w);
  const double area_a = len_a * base_a + static_cast<double>(n_fins) * fin_w * fin_a;
  const double area_b = len_a * base_b + static_cast<double>(n_fins) * fin_w * fin_b;
  const double vol_a = area_a * 4.0;
  const double vol_b = area_b * 4.0;
  PHX_CHECK_NEAR(solid_a.total_volume(), vol_a, 1e-6);
  PHX_CHECK_NEAR(solid_b.total_volume(), vol_b, 1e-6);

  // Exact analytic 2D overlap area between solid_a and shifted solid_b:
  //   y in [15, 20] (height 5): A=base [0, len_a], B=base [0.25, len_a + 0.25] -> overlap (len_a - 0.25) * 5
  //   y in [20, 25] (height 5): A=125 fins (all inside [0.25, len_a]), B=base [0.25, len_a + 0.25]
  //     -> each fin of A [0.25+i, 0.75+i] lies completely inside B's base -> 125 * 0.5 * 5
  //   y in [25, 45] (height 20): A fins [0.25+i, 0.75+i] overlap B fins [0.5+i, 1.0+i]
  //     -> overlap per fin = 0.25 -> 125 * 0.25 * 20
  const double overlap_area =
      (len_a - dx) * 5.0 + static_cast<double>(n_fins) * fin_w * 5.0 +
      static_cast<double>(n_fins) * 0.25 * 20.0;
  const double z_overlap = 4.0 - 2.0;  // z in [2, 4] -> 2.0
  const double expected_inter_vol = overlap_area * z_overlap;
  const double expected_union_vol = vol_a + vol_b - expected_inter_vol;
  const double expected_diff_vol = vol_a - expected_inter_vol;

  BooleanResult baseline_union;
  double best_ms = 1e9;
  for (int32_t workers : {1, 2, 4, 8}) {
    const auto t0 = std::chrono::steady_clock::now();
    BooleanResult res = boolean_brep_sessions(solid_a, solid_b, BooleanOp::kUnion, {workers, 1e-9});
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (workers == 4) best_ms = ms;

    PHX_CHECK(res.status == BooleanStatus::kOk);
    PHX_CHECK(is_watertight_manifold(res.session));
    PHX_CHECK(res.session.solid_count() == 1);
    PHX_CHECK(res.session.vertex_count() - res.session.edge_count() + res.session.face_count() ==
              2);
    PHX_CHECK_NEAR(res.session.total_volume(), expected_union_vol, 1e-6);

    if (workers == 1) {
      baseline_union = std::move(res);
      std::printf(
          "  [1012-face Industrial Union] w=1: %.2f ms (pairs=%lld, out_F=%d, out_E=%d, out_V=%d)\n",
          ms, static_cast<long long>(baseline_union.broad_phase_pairs),
          baseline_union.session.face_count(), baseline_union.session.edge_count(),
          baseline_union.session.vertex_count());
    } else {
      PHX_CHECK(bitwise_equal_sessions(baseline_union.session, res.session));
      PHX_CHECK(baseline_union.face_lineage == res.face_lineage);
      std::printf("  [1012-face Industrial Union] w=%d: %.2f ms (bitwise identical to w=1)\n",
                  workers, ms);
    }
  }

  // Verify Intersection, Difference, and Partition on the 1,012-face industrial assembly.
  {
    const auto inter1 = boolean_brep_sessions(solid_a, solid_b, BooleanOp::kIntersection, {1, 1e-9});
    const auto inter4 = boolean_brep_sessions(solid_a, solid_b, BooleanOp::kIntersection, {4, 1e-9});
    PHX_CHECK(inter1.status == BooleanStatus::kOk && is_watertight_manifold(inter1.session));
    PHX_CHECK_NEAR(inter1.session.total_volume(), expected_inter_vol, 1e-6);
    PHX_CHECK(bitwise_equal_sessions(inter1.session, inter4.session));

    const auto diff1 = boolean_brep_sessions(solid_a, solid_b, BooleanOp::kDifference, {1, 1e-9});
    const auto diff4 = boolean_brep_sessions(solid_a, solid_b, BooleanOp::kDifference, {4, 1e-9});
    PHX_CHECK(diff1.status == BooleanStatus::kOk && is_watertight_manifold(diff1.session));
    PHX_CHECK_NEAR(diff1.session.total_volume(), expected_diff_vol, 1e-6);
    PHX_CHECK(bitwise_equal_sessions(diff1.session, diff4.session));

    const auto part4 = boolean_brep_sessions(solid_a, solid_b, BooleanOp::kPartition, {4, 1e-9});
    PHX_CHECK(part4.status == BooleanStatus::kOk);
    PHX_CHECK(part4.session.solid_count() == 3);
    PHX_CHECK_NEAR(part4.session.total_volume(), expected_union_vol, 1e-6);
    std::printf("  [1012-face Industrial Inter/Diff/Part] inter_vol=%.3f, diff_vol=%.3f, part_solids=%d\n",
                inter1.session.total_volume(), diff1.session.total_volume(),
                part4.session.solid_count());
  }

#ifndef PHX_MC_SANITIZE
  // Release timing target: < 500 ms for 1,000+ face industrial B-Rep Boolean!
  PHX_CHECK(best_ms < 500.0);
#else
  (void)best_ms;
#endif

  // Part B: High-genus transverse crossing waffle stress test (32 x 32 crossing fins -> ~1,500 output faces!).
  {
    const int wfins = 32;
    const double wbase = 5.0;
    const double wfin_h = 27.0;
    const BrepSession wa =
        make_ribbed_comb_solid(wfins, 1.0, 0.5, wbase, wfin_h, 0.0, 4.0, 0.0, 0.0, false);
    const BrepSession wb =
        make_ribbed_comb_solid(wfins, 1.0, 0.5, wbase, wfin_h, 1.5, 5.5, 0.0, 0.0, true);
    double fin_in_b = 0.0;
    double fin_above_b = 0.0;
    for (int i = 0; i < wfins; ++i) {
      const double l = 0.25 + static_cast<double>(i);
      const double r = l + 0.5;
      if (std::min(r, wbase) > std::max(l, 0.0)) fin_in_b += std::min(r, wbase) - std::max(l, 0.0);
      if (std::min(r, wbase + wfin_h) > std::max(l, wbase)) {
        fin_above_b += std::min(r, wbase + wfin_h) - std::max(l, wbase);
      }
    }
    const double w_inter_vol =
        (wbase * wbase + 2.0 * fin_in_b * wfin_h + fin_above_b * fin_above_b) * 2.5;
    const double w_union_vol = wa.total_volume() + wb.total_volume() - w_inter_vol;

    const auto wu1 = boolean_brep_sessions(wa, wb, BooleanOp::kUnion, {1, 1e-9});
    const auto wu4 = boolean_brep_sessions(wa, wb, BooleanOp::kUnion, {4, 1e-9});
    PHX_CHECK(wu1.status == BooleanStatus::kOk && is_watertight_manifold(wu1.session));
    PHX_CHECK_NEAR(wu1.session.total_volume(), w_union_vol, 1e-6);
    PHX_CHECK(bitwise_equal_sessions(wu1.session, wu4.session));
    std::printf("  [High-Genus 32x32 Waffle Union] out_F=%d, out_E=%d, out_V=%d, vol=%.3f (bitwise ok)\n",
                wu1.session.face_count(), wu1.session.edge_count(), wu1.session.vertex_count(),
                wu1.session.total_volume());
  }
}

}  // namespace

int main() {
  test_uv_trim_arrangement();
  test_bvh_broad_phase_parity();
  test_box_booleans_and_cavity();
  test_curved_ssi_hook();
  test_industrial_1000_face_boolean_benchmark();
  return phx::mc::test::finish("test_brep_session");
}
