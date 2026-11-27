// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

#include "brep_session.hpp"
#include "cad_geometry.hpp"
#include "cad_pcurve_recover.hpp"
#include "check.hpp"
#include "elementary.hpp"
#include "floating_point_mode.hpp"
#include "key_map.hpp"
#include "topology_keys.hpp"

namespace {

using namespace phx::mc::cad;
using phx::mc::brep::BrepSession;
using phx::mc::brep::make_plane_frame;
using phx::mc::brep::PlaneFrame;
using phx::mc::brep::project_to_plane;

constexpr double kPi = 2.0 * phx::mc::elementary::constants::kHalfPi.high;
constexpr double kHalfPi = phx::mc::elementary::constants::kHalfPi.high;
constexpr double kTwoPi = 2.0 * kPi;

// ------------------------------------------------------------ CAD Model Builder

struct ModelBuilder {
  std::vector<int32_t> node_kinds;
  std::vector<int64_t> int_offsets{0};
  std::vector<int64_t> ints;
  std::vector<int64_t> real_offsets{0};
  std::vector<double> reals;
  std::vector<int64_t> loop_use_offsets{0};
  std::vector<int64_t> region_surface_offsets{0};

  int32_t add_node(int32_t kind, const std::vector<int64_t>& node_ints,
                   const std::vector<double>& node_reals) {
    const auto id = static_cast<int32_t>(node_kinds.size());
    node_kinds.push_back(kind);
    ints.insert(ints.end(), node_ints.begin(), node_ints.end());
    int_offsets.push_back(static_cast<int64_t>(ints.size()));
    reals.insert(reals.end(), node_reals.begin(), node_reals.end());
    real_offsets.push_back(static_cast<int64_t>(reals.size()));
    return id;
  }

  int32_t add_template(const char* name, const std::vector<double>& coeffs) {
    const int32_t tid = template_index(name);
    PHX_CHECK(tid >= 0);
    return add_node(PHX_MC_CAD_NODE_TEMPLATE, {tid}, coeffs);
  }

  int32_t add_plane(double ox, double oy, double oz, double e1x, double e1y, double e1z, double e2x,
                    double e2y, double e2z) {
    return add_template("plane", {ox, oy, oz, e1x, e1y, e1z, e2x, e2y, e2z});
  }

  int32_t add_cylinder(double ox, double oy, double oz, double e1x, double e1y, double e1z,
                       double e2x, double e2y, double e2z, double ax, double ay, double az,
                       double radius) {
    return add_template("cylinder",
                        {ox, oy, oz, e1x, e1y, e1z, e2x, e2y, e2z, ax, ay, az, radius});
  }

  int32_t add_cone(double ox, double oy, double oz, double e1x, double e1y, double e1z, double e2x,
                   double e2y, double e2z, double ax, double ay, double az, double r0,
                   double semi_angle) {
    return add_template(
        "cone", {ox, oy, oz, e1x, e1y, e1z, e2x, e2y, e2z, ax, ay, az, r0, semi_angle});
  }

  int32_t add_sphere(double cx, double cy, double cz, double e1x, double e1y, double e1z,
                     double e2x, double e2y, double e2z, double ax, double ay, double az,
                     double radius) {
    return add_template("sphere", {cx, cy, cz, e1x, e1y, e1z, e2x, e2y, e2z, ax, ay, az, radius});
  }

  int32_t add_torus(double cx, double cy, double cz, double e1x, double e1y, double e1z, double e2x,
                    double e2y, double e2z, double ax, double ay, double az, double major_r,
                    double minor_r) {
    return add_template(
        "torus", {cx, cy, cz, e1x, e1y, e1z, e2x, e2y, e2z, ax, ay, az, major_r, minor_r});
  }

  int32_t add_line3(double ox, double oy, double oz, double dx, double dy, double dz) {
    return add_template("line3", {ox, oy, oz, dx, dy, dz});
  }

  int32_t add_line2(double ox, double oy, double dx, double dy) {
    return add_template("line2", {ox, oy, dx, dy});
  }

  int32_t add_circle3(double cx, double cy, double cz, double e1x, double e1y, double e1z,
                      double e2x, double e2y, double e2z, double radius) {
    return add_template("circle3", {cx, cy, cz, e1x, e1y, e1z, e2x, e2y, e2z, radius});
  }

  int32_t add_circle2(double cx, double cy, double e1x, double e1y, double e2x, double e2y,
                      double radius) {
    return add_template("circle2", {cx, cy, e1x, e1y, e2x, e2y, radius});
  }

  int32_t add_surface_mapped(int32_t surf_node, int32_t pcurve_node) {
    return add_node(PHX_MC_CAD_NODE_SURFACE_MAPPED, {surf_node, pcurve_node}, {});
  }

  int32_t add_offset_surface(int32_t surf_node, double dist) {
    return add_node(PHX_MC_CAD_NODE_OFFSET_SURFACE, {surf_node}, {dist});
  }

  int32_t add_extrusion(int32_t curve_node, double dx, double dy, double dz) {
    return add_node(PHX_MC_CAD_NODE_EXTRUSION, {curve_node}, {dx, dy, dz});
  }

  int32_t add_ruled(int32_t c0, int32_t c1) {
    return add_node(PHX_MC_CAD_NODE_RULED, {c0, c1}, {});
  }

  int32_t add_revolution(int32_t profile_curve, double ox, double oy, double oz, double ax,
                         double ay, double az) {
    return add_node(PHX_MC_CAD_NODE_REVOLUTION, {profile_curve}, {ox, oy, oz, ax, ay, az});
  }

  int32_t add_bspline_curve(int32_t degree, int32_t count, int32_t dim,
                            const std::vector<double>& knots, const std::vector<double>& ctrl,
                            const std::vector<double>& weights) {
    std::vector<double> r;
    r.reserve(knots.size() + ctrl.size() + weights.size());
    r.insert(r.end(), knots.begin(), knots.end());
    r.insert(r.end(), ctrl.begin(), ctrl.end());
    r.insert(r.end(), weights.begin(), weights.end());
    return add_node(PHX_MC_CAD_NODE_BSPLINE_CURVE, {degree, count, dim}, r);
  }

  int32_t add_bspline_surface(int32_t p, int32_t q, int32_t nu, int32_t nv,
                              const std::vector<double>& u_knots,
                              const std::vector<double>& v_knots, const std::vector<double>& ctrl,
                              const std::vector<double>& weights) {
    std::vector<double> r;
    r.reserve(u_knots.size() + v_knots.size() + ctrl.size() + weights.size());
    r.insert(r.end(), u_knots.begin(), u_knots.end());
    r.insert(r.end(), v_knots.begin(), v_knots.end());
    r.insert(r.end(), ctrl.begin(), ctrl.end());
    r.insert(r.end(), weights.begin(), weights.end());
    return add_node(PHX_MC_CAD_NODE_BSPLINE_SURFACE, {p, q, nu, nv}, r);
  }

  int32_t add_affine3(int32_t child, double tx, double ty, double tz) {
    return add_node(PHX_MC_CAD_NODE_AFFINE, {child, 3},
                    {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, tx, ty, tz});
  }

  phx_mc_cad_model view() const {
    phx_mc_cad_model m{};
    m.node_count = static_cast<int64_t>(node_kinds.size());
    m.node_kinds = node_kinds.data();
    m.node_integer_offsets = int_offsets.data();
    m.node_integers = ints.data();
    m.node_real_offsets = real_offsets.data();
    m.node_reals = reals.data();
    m.loop_use_offsets = loop_use_offsets.data();
    m.region_surface_offsets = region_surface_offsets.data();
    return m;
  }
};

// ------------------------------------------------------------ Helper Checks

bool bitwise_equal_doubles(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (std::bit_cast<uint64_t>(a[i]) != std::bit_cast<uint64_t>(b[i])) return false;
  }
  return true;
}

bool pcurve_results_bit_equal(const PCurveRecoverResult& a, const PCurveRecoverResult& b) {
  return a.status == b.status && a.degree == b.degree &&
         a.crosses_seam == b.crosses_seam && a.touches_pole == b.touches_pole &&
         std::bit_cast<uint64_t>(a.certified_max_gap) ==
             std::bit_cast<uint64_t>(b.certified_max_gap) &&
         bitwise_equal_doubles(a.knots, b.knots) &&
         bitwise_equal_doubles(a.ctrl_uv, b.ctrl_uv);
}

bool sessions_bit_equal(const BrepSession& a, const BrepSession& b) {
  return bitwise_equal_doubles(a.vertex_points(), b.vertex_points()) &&
         bitwise_equal_doubles(a.vertex_tolerances(), b.vertex_tolerances()) &&
         a.edge_v0() == b.edge_v0() && a.edge_v1() == b.edge_v1() &&
         a.coedge_edge() == b.coedge_edge() && a.coedge_sense() == b.coedge_sense() &&
         bitwise_equal_doubles(a.coedge_uv_points(), b.coedge_uv_points()) &&
         a.loop_face() == b.loop_face() && a.loop_coedge_offset() == b.loop_coedge_offset() &&
         a.loop_coedge_count() == b.loop_coedge_count() &&
         a.face_orientation() == b.face_orientation() &&
         a.shell_faces() == b.shell_faces() &&
         a.shell_face_orientations() == b.shell_face_orientations() &&
         a.shell_is_closed() == b.shell_is_closed() &&
         a.shell_signed_volume_sign() == b.shell_signed_volume_sign() &&
         bitwise_equal_doubles(a.shell_signed_volume(), b.shell_signed_volume()) &&
         a.solid_shells() == b.solid_shells();
}

bool reports_bit_equal(const HealingReport& a, const HealingReport& b) {
  if (a.succeeded != b.succeeded || a.reason != b.reason ||
      std::bit_cast<uint64_t>(a.max_vertex_displacement) !=
          std::bit_cast<uint64_t>(b.max_vertex_displacement) ||
      std::bit_cast<uint64_t>(a.max_edge_displacement) !=
          std::bit_cast<uint64_t>(b.max_edge_displacement) ||
      a.vertices_merged != b.vertices_merged || a.edges_stitched != b.edges_stitched ||
      a.micro_edges_collapsed != b.micro_edges_collapsed ||
      a.sliver_faces_removed != b.sliver_faces_removed ||
      a.seams_normalized != b.seams_normalized || a.shells_flipped != b.shells_flipped ||
      a.unhealed_open_edges != b.unhealed_open_edges ||
      a.vertex_displacements.size() != b.vertex_displacements.size()) {
    return false;
  }
  for (std::size_t i = 0; i < a.vertex_displacements.size(); ++i) {
    if (a.vertex_displacements[i].entity_id != b.vertex_displacements[i].entity_id ||
        std::bit_cast<uint64_t>(a.vertex_displacements[i].max_displacement) !=
            std::bit_cast<uint64_t>(b.vertex_displacements[i].max_displacement)) {
      return false;
    }
  }
  return true;
}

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
    if (pos_cnt[eu] != 1 || neg_cnt[eu] != 1) return false;
  }
  return true;
}

void verify_pcurve_samples(const CadGeometry& geom, int32_t curve_node, int32_t surf_node,
                           double t0, double t1, const PCurveRecoverResult& res, double tol) {
  EvaluationWorkspace ws;
  for (int i = 0; i <= 40; ++i) {
    const double t = t0 + (t1 - t0) * static_cast<double>(i) / 40.0;
    double uv[2]{};
    PHX_CHECK(eval_bspline_2d(res.degree, res.knots, res.ctrl_uv, t, uv));
    double pc[3]{}, ps[3]{};
    PHX_CHECK(geom.jets(curve_node, &t, 0, pc, ws));
    PHX_CHECK(geom.jets(surf_node, uv, 0, ps, ws));
    const double dx = pc[0] - ps[0], dy = pc[1] - ps[1], dz = pc[2] - ps[2];
    const double d = std::sqrt(dx * dx + dy * dy + dz * dz);
    PHX_CHECK(d <= tol);
  }
}

// Helper: add a planar face with shared edges via KeyMap.
void add_planar_face(BrepSession& s, phx::mc::KeyMap& edge_map, const double normal[3],
                     double offset, const std::vector<int32_t>& outer_vids) {
  PlaneFrame frame{};
  make_plane_frame(normal, offset, frame);
  const double periods[2] = {0.0, 0.0};
  double uv_dom[4] = {
      std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
      std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
  };
  const int32_t face_id = s.face_count();
  const int64_t loop_off = static_cast<int64_t>(s.loop_count());
  const int64_t coedge_off = static_cast<int64_t>(s.coedge_count());
  const std::size_t n = outer_vids.size();
  for (std::size_t i = 0; i < n; ++i) {
    const int32_t a = outer_vids[i];
    const int32_t b = outer_vids[(i + 1) % n];
    const int32_t u = std::min(a, b);
    const int32_t v = std::max(a, b);
    const uint64_t key = phx::mc::topology::undirected_edge(u, v);
    int64_t& slot = edge_map.slot(key);
    if (slot < 0) slot = static_cast<int64_t>(s.add_edge(u, v));
    const int32_t eid = static_cast<int32_t>(slot);
    const int8_t sense = (a == u) ? static_cast<int8_t>(1) : static_cast<int8_t>(-1);
    const auto uva = project_to_plane(frame, s.vertex_point(a));
    const auto uvb = project_to_plane(frame, s.vertex_point(b));
    uv_dom[0] = std::min({uv_dom[0], uva[0], uvb[0]});
    uv_dom[1] = std::max({uv_dom[1], uva[0], uvb[0]});
    uv_dom[2] = std::min({uv_dom[2], uva[1], uvb[1]});
    uv_dom[3] = std::max({uv_dom[3], uva[1], uvb[1]});
    const double uv_pts[4] = {uva[0], uva[1], uvb[0], uvb[1]};
    s.add_coedge(eid, sense, uv_pts, 2);
  }
  s.add_loop(face_id, coedge_off, static_cast<int32_t>(n), true);
  s.add_face(-1, 1, periods, uv_dom, loop_off, 1, true, frame.normal, frame.offset);
}

// Helper: build a dirty open box where each of the 6 faces has its own 4 separate vertices
// and 4 separate open edges, with deterministic corner perturbations of magnitude `gap`.
BrepSession make_perturbed_open_box(double gap) {
  BrepSession s;
  const double base_pts[8][3] = {
      {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {1.0, 1.0, 0.0}, {0.0, 1.0, 0.0},
      {0.0, 0.0, 1.0}, {1.0, 0.0, 1.0}, {1.0, 1.0, 1.0}, {0.0, 1.0, 1.0},
  };
  const int face_verts[6][4] = {
      {0, 3, 2, 1},  // -Z
      {4, 5, 6, 7},  // +Z
      {0, 1, 5, 4},  // -Y
      {3, 7, 6, 2},  // +Y
      {0, 4, 7, 3},  // -X
      {1, 2, 6, 5},  // +X
  };
  const double normals[6][3] = {
      {0.0, 0.0, -1.0}, {0.0, 0.0, 1.0},  {0.0, -1.0, 0.0},
      {0.0, 1.0, 0.0},  {-1.0, 0.0, 0.0}, {1.0, 0.0, 0.0},
  };
  const double offsets[6] = {0.0, 1.0, 0.0, 1.0, 0.0, 1.0};
  const double periods[2] = {0.0, 0.0};

  // Pull each face outward along its own normal by gap * 0.5 / sqrt(2) so every pair of
  // adjacent face copies at every corner is separated by exactly gap / sqrt(2) < gap,
  // or by 0.5 * gap along each face normal => pairwise distance between perpendicular faces
  // is sqrt(2) * 0.5 * gap = 0.707 * gap; scale by 1/sqrt(2) so exact gap == `gap`!
  const double shift = gap / std::sqrt(2.0);

  for (int f = 0; f < 6; ++f) {
    PlaneFrame frame{};
    make_plane_frame(normals[f], offsets[f] + shift, frame);
    int32_t vids[4];
    for (int k = 0; k < 4; ++k) {
      const double* bp = base_pts[face_verts[f][k]];
      const double p[3] = {
          bp[0] + shift * normals[f][0],
          bp[1] + shift * normals[f][1],
          bp[2] + shift * normals[f][2],
      };
      vids[k] = s.add_vertex(p);
    }
    double uv_dom[4] = {
        std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
    };
    const int32_t fid = s.face_count();
    const int64_t loop_off = static_cast<int64_t>(s.loop_count());
    const int64_t coedge_off = static_cast<int64_t>(s.coedge_count());
    for (int k = 0; k < 4; ++k) {
      const int32_t a = vids[k];
      const int32_t b = vids[(k + 1) % 4];
      const int32_t eid = s.add_edge(a, b);  // Distinct unshared open edge!
      const auto uva = project_to_plane(frame, s.vertex_point(a));
      const auto uvb = project_to_plane(frame, s.vertex_point(b));
      uv_dom[0] = std::min({uv_dom[0], uva[0], uvb[0]});
      uv_dom[1] = std::max({uv_dom[1], uva[0], uvb[0]});
      uv_dom[2] = std::min({uv_dom[2], uva[1], uvb[1]});
      uv_dom[3] = std::max({uv_dom[3], uva[1], uvb[1]});
      const double uv_pts[4] = {uva[0], uva[1], uvb[0], uvb[1]};
      s.add_coedge(eid, 1, uv_pts, 2);
    }
    s.add_loop(fid, coedge_off, 4, true);
    s.add_face(-1, 1, periods, uv_dom, loop_off, 1, true, frame.normal, frame.offset);
  }
  s.commit();
  return s;
}

// Helper: append an axis-aligned box into `s` (oriented outward if `invert == false`,
// or coherently inverted inward if `invert == true`).
void append_box_to_session(BrepSession& s, const double min_pt[3], const double max_pt[3],
                           bool invert) {
  const double x0 = min_pt[0], y0 = min_pt[1], z0 = min_pt[2];
  const double x1 = max_pt[0], y1 = max_pt[1], z1 = max_pt[2];
  const double pts[8][3] = {
      {x0, y0, z0}, {x1, y0, z0}, {x1, y1, z0}, {x0, y1, z0},
      {x0, y0, z1}, {x1, y0, z1}, {x1, y1, z1}, {x0, y1, z1},
  };
  int32_t v[8];
  for (int i = 0; i < 8; ++i) v[i] = s.add_vertex(pts[i]);

  phx::mc::KeyMap edge_map(32);
  const double normals[6][3] = {
      {0.0, 0.0, -1.0}, {0.0, 0.0, 1.0},  {0.0, -1.0, 0.0},
      {0.0, 1.0, 0.0},  {-1.0, 0.0, 0.0}, {1.0, 0.0, 0.0},
  };
  const double offsets[6] = {-z0, z1, -y0, y1, -x0, x1};
  const std::vector<int32_t> loops[6] = {
      {v[0], v[3], v[2], v[1]}, {v[4], v[5], v[6], v[7]}, {v[0], v[1], v[5], v[4]},
      {v[3], v[7], v[6], v[2]}, {v[0], v[4], v[7], v[3]}, {v[1], v[2], v[6], v[5]},
  };
  const double periods[2] = {0.0, 0.0};

  for (int f = 0; f < 6; ++f) {
    PlaneFrame frame{};
    make_plane_frame(normals[f], offsets[f], frame);
    std::vector<int32_t> vids = loops[f];
    if (invert) std::reverse(vids.begin(), vids.end());
    double uv_dom[4] = {
        std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
    };
    const int32_t fid = s.face_count();
    const int64_t loop_off = static_cast<int64_t>(s.loop_count());
    const int64_t coedge_off = static_cast<int64_t>(s.coedge_count());
    for (std::size_t i = 0; i < vids.size(); ++i) {
      const int32_t a = vids[i];
      const int32_t b = vids[(i + 1) % vids.size()];
      const int32_t lo = std::min(a, b), hi = std::max(a, b);
      const uint64_t key = phx::mc::topology::undirected_edge(lo, hi);
      int64_t& slot = edge_map.slot(key);
      if (slot < 0) slot = static_cast<int64_t>(s.add_edge(lo, hi));
      const int32_t eid = static_cast<int32_t>(slot);
      const int8_t sense = (a == lo) ? static_cast<int8_t>(1) : static_cast<int8_t>(-1);
      const auto uva = project_to_plane(frame, s.vertex_point(a));
      const auto uvb = project_to_plane(frame, s.vertex_point(b));
      uv_dom[0] = std::min({uv_dom[0], uva[0], uvb[0]});
      uv_dom[1] = std::max({uv_dom[1], uva[0], uvb[0]});
      uv_dom[2] = std::min({uv_dom[2], uva[1], uvb[1]});
      uv_dom[3] = std::max({uv_dom[3], uva[1], uvb[1]});
      const double uv_pts[4] = {uva[0], uva[1], uvb[0], uvb[1]};
      s.add_coedge(eid, sense, uv_pts, 2);
    }
    s.add_loop(fid, coedge_off, static_cast<int32_t>(vids.size()), true);
    s.add_face(-1, invert ? static_cast<int8_t>(-1) : static_cast<int8_t>(1), periods, uv_dom,
               loop_off, 1, true, frame.normal, frame.offset);
  }
}

// ------------------------------------------------------------ Test 1: General P-Curve Recovery

void test_pcurve_recovery_all_surfaces() {
  ModelBuilder mb;

  // 1. Plane: z = 0.25, curved circular arc on plane.
  const int32_t plane = mb.add_plane(0.0, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0);
  const int32_t plane_arc =
      mb.add_circle3(0.5, -0.3, 0.25, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.2);
  const int32_t plane_arc_shifted = mb.add_affine3(plane_arc, 0.0, 0.0, 1e-3);

  // 2. Cylinder: radius 1.5, helical curve crossing seam u = 2*pi (u from 5.5 to 7.0).
  const int32_t cyl =
      mb.add_cylinder(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.5);
  const int32_t cyl_uv = mb.add_line2(5.5, 0.2, 1.5, 1.2);
  const int32_t cyl_helix = mb.add_surface_mapped(cyl, cyl_uv);

  // 3. Cone: r0 = 0.0 (apex at v = 0), semi_angle = pi/6, curve touching cone apex.
  const int32_t cone =
      mb.add_cone(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, kPi / 6.0);
  const double c_slope = std::tan(kPi / 6.0);
  const int32_t cone_gen =
      mb.add_line3(0.0, 0.0, 0.0, c_slope * std::cos(0.9), c_slope * std::sin(0.9), 1.0);

  // 4. Sphere: unit sphere, (a) meridian arc ending at north pole, (b) tilted circle starting
  //    right at the north pole (0, 0, 1) with nonzero du/dt at the pole.
  const int32_t sphere =
      mb.add_sphere(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0);
  const int32_t sph_meridian = mb.add_circle3(0.0, 0.0, 0.0, std::cos(0.7), std::sin(0.7), 0.0,
                                              0.0, 0.0, 1.0, 1.0);
  const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
  const int32_t sph_tilted_pole = mb.add_circle3(0.5, 0.0, 0.5, -inv_sqrt2, 0.0, inv_sqrt2, 0.0,
                                                 1.0, 0.0, inv_sqrt2);

  // 5. Torus: R = 2.0, r = 0.5, curved helical curve crossing BOTH u and v seams!
  const int32_t torus =
      mb.add_torus(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.5);
  // 2D cubic B-spline p-curve curving across both u = 2*pi and v = 2*pi:
  const int32_t torus_uv_bspl = mb.add_bspline_curve(
      3, 4, 2, {0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0},
      {5.2, 5.1, 6.0, 6.3, 6.9, 6.1, 7.6, 7.5}, {1.0, 1.0, 1.0, 1.0});
  const int32_t torus_helix = mb.add_surface_mapped(torus, torus_uv_bspl);

  // 6. Curved Bicubic BSplineSurface on [0, 1] x [0, 1]: z = dome/saddle polynomial.
  //    Construct both an independent on-surface 3D curve and a +1e-3 shifted off-surface curve!
  const std::vector<double> knots4 = {0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0};
  std::vector<double> bsurf_ctrl;
  std::vector<double> bsurf_w(16, 1.0);
  for (int iu = 0; iu < 4; ++iu) {
    const double u = static_cast<double>(iu) / 3.0;
    for (int iv = 0; iv < 4; ++iv) {
      const double v = static_cast<double>(iv) / 3.0;
      const double z = 0.35 * u * (1.0 - u) + 0.25 * v * (1.0 - v) + 0.2 * u * v - 0.1 * u * u * v;
      bsurf_ctrl.push_back(u);
      bsurf_ctrl.push_back(v);
      bsurf_ctrl.push_back(z);
    }
  }
  const int32_t bsurf = mb.add_bspline_surface(3, 3, 4, 4, knots4, knots4, bsurf_ctrl, bsurf_w);
  const int32_t bsurf_uv_arc = mb.add_circle2(0.5, 0.5, 1.0, 0.0, 0.0, 1.0, 0.3);
  const int32_t bsurf_curve = mb.add_surface_mapped(bsurf, bsurf_uv_arc);
  const int32_t bsurf_curve_shifted = mb.add_affine3(bsurf_curve, 0.0, 0.0, 1e-3);

  // 7. Additional general surface kinds: OffsetSurface, Extrusion, Ruled, Revolution!
  const int32_t offset_cyl = mb.add_offset_surface(cyl, 0.25);
  const int32_t offset_curve = mb.add_surface_mapped(offset_cyl, cyl_uv);

  const int32_t ext_profile = mb.add_circle3(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0);
  const int32_t extr_surf = mb.add_extrusion(ext_profile, 0.0, 0.0, 2.0);
  const int32_t extr_uv = mb.add_line2(0.2, 0.1, 1.1, 0.7);
  const int32_t extr_curve = mb.add_surface_mapped(extr_surf, extr_uv);

  const int32_t ruled_c0 = mb.add_line3(0.0, 0.0, 0.0, 1.0, 0.0, 0.2);
  const int32_t ruled_c1 = mb.add_line3(0.0, 1.0, 0.3, 1.0, 0.0, -0.2);
  const int32_t ruled_surf = mb.add_ruled(ruled_c0, ruled_c1);
  const int32_t ruled_uv = mb.add_line2(0.1, 0.2, 0.8, 0.6);
  const int32_t ruled_curve = mb.add_surface_mapped(ruled_surf, ruled_uv);

  const int32_t rev_profile = mb.add_line3(1.0, 0.0, 0.0, 0.4, 0.0, 1.0);
  const int32_t rev_surf = mb.add_revolution(rev_profile, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0);
  const int32_t rev_uv = mb.add_line2(5.6, 0.1, 1.2, 0.7);
  const int32_t rev_curve = mb.add_surface_mapped(rev_surf, rev_uv);

  CadGeometry geom;
  PHX_CHECK(geom.bind(mb.view()) == PHX_MC_OK);
  const double* coeff = mb.reals.data();
  const int64_t coeff_n = static_cast<int64_t>(mb.reals.size());

  PCurveRecoverOptions opts;
  opts.max_healing_tolerance = 1e-6;
  opts.min_samples = 17;
  opts.max_samples = 257;
  opts.degree = 3;
  opts.cert_max_depth = 10;
  opts.parallelism = 2;

  // (a) Plane
  {
    const double lo[2] = {-5.0, -5.0}, hi[2] = {5.0, 5.0}, per[2] = {0.0, 0.0};
    const PCurveRecoverResult r =
        recover_certified_pcurve(geom, plane_arc, 0.0, 1.5, plane, lo, hi, per, coeff, coeff,
                                 coeff_n, opts);
    PHX_CHECK(r.status == PCurveRecoverStatus::kCertified);
    PHX_CHECK(r.certified_max_gap <= 1e-6);
    PHX_CHECK(!r.crosses_seam && !r.touches_pole);
    verify_pcurve_samples(geom, plane_arc, plane, 0.0, 1.5, r, 1e-6);

    // Fail-closed on 1e-3 shifted plane curve!
    const PCurveRecoverResult rf =
        recover_certified_pcurve(geom, plane_arc_shifted, 0.0, 1.5, plane, lo, hi, per, coeff,
                                 coeff, coeff_n, opts);
    PHX_CHECK(rf.status == PCurveRecoverStatus::kToleranceExceeded);
    PHX_CHECK(rf.certified_max_gap >= 9.9e-4 && rf.certified_max_gap <= 1.1e-3);
  }

  // (b) Cylinder with seam crossing
  {
    const double lo[2] = {0.0, -2.0}, hi[2] = {kTwoPi, 4.0}, per[2] = {kTwoPi, 0.0};
    const PCurveRecoverResult r =
        recover_certified_pcurve(geom, cyl_helix, 0.0, 1.0, cyl, lo, hi, per, coeff, coeff,
                                 coeff_n, opts);
    PHX_CHECK(r.status == PCurveRecoverStatus::kCertified);
    PHX_CHECK(r.certified_max_gap <= 1e-6);
    PHX_CHECK(r.crosses_seam);
    PHX_CHECK(!r.touches_pole);
    // Check continuous unwrapped u across 2*pi (no jump!).
    double uv_start[2]{}, uv_end[2]{};
    PHX_CHECK(eval_bspline_2d(r.degree, r.knots, r.ctrl_uv, 0.0, uv_start));
    PHX_CHECK(eval_bspline_2d(r.degree, r.knots, r.ctrl_uv, 1.0, uv_end));
    PHX_CHECK_NEAR(uv_end[0] - uv_start[0], 1.5, 1e-6);
    PHX_CHECK_NEAR(uv_end[1] - uv_start[1], 1.2, 1e-6);
    verify_pcurve_samples(geom, cyl_helix, cyl, 0.0, 1.0, r, 1e-6);
  }

  // (c) Cone touching apex pole
  {
    const double lo[2] = {0.0, 0.0}, hi[2] = {kTwoPi, 2.0}, per[2] = {kTwoPi, 0.0};
    const PCurveRecoverResult r =
        recover_certified_pcurve(geom, cone_gen, 0.0, 1.0, cone, lo, hi, per, coeff, coeff,
                                 coeff_n, opts);
    PHX_CHECK(r.status == PCurveRecoverStatus::kCertified);
    PHX_CHECK(r.certified_max_gap <= 1e-6);
    PHX_CHECK(r.touches_pole);
    double uv_apex[2]{};
    PHX_CHECK(eval_bspline_2d(r.degree, r.knots, r.ctrl_uv, 0.0, uv_apex));
    PHX_CHECK_NEAR(uv_apex[0], 0.9, 1e-5);
    PHX_CHECK_NEAR(uv_apex[1], 0.0, 1e-7);
    verify_pcurve_samples(geom, cone_gen, cone, 0.0, 1.0, r, 1e-6);
  }

  // (d) Sphere with pole touch (both meridian ending at pole AND tilted circle starting at pole)
  {
    const double lo[2] = {0.0, -kHalfPi}, hi[2] = {kTwoPi, kHalfPi}, per[2] = {kTwoPi, 0.0};
    const PCurveRecoverResult r_mer =
        recover_certified_pcurve(geom, sph_meridian, 0.0, kHalfPi, sphere, lo, hi, per, coeff,
                                 coeff, coeff_n, opts);
    PHX_CHECK(r_mer.status == PCurveRecoverStatus::kCertified);
    PHX_CHECK(r_mer.certified_max_gap <= 1e-6);
    PHX_CHECK(r_mer.touches_pole);
    double uv_pole[2]{};
    PHX_CHECK(eval_bspline_2d(r_mer.degree, r_mer.knots, r_mer.ctrl_uv, kHalfPi, uv_pole));
    PHX_CHECK_NEAR(uv_pole[0], 0.7, 1e-5);
    PHX_CHECK_NEAR(uv_pole[1], kHalfPi, 1e-7);
    verify_pcurve_samples(geom, sph_meridian, sphere, 0.0, kHalfPi, r_mer, 1e-6);

    // Tilted circle starting AT north pole t = 0 with non-constant u(t):
    const PCurveRecoverResult r_tilt =
        recover_certified_pcurve(geom, sph_tilted_pole, 0.0, kHalfPi, sphere, lo, hi, per, coeff,
                                 coeff, coeff_n, opts);
    PHX_CHECK(r_tilt.status == PCurveRecoverStatus::kCertified);
    PHX_CHECK(r_tilt.certified_max_gap <= 1e-6);
    PHX_CHECK(r_tilt.touches_pole);
    double uv0[2]{};
    PHX_CHECK(eval_bspline_2d(r_tilt.degree, r_tilt.knots, r_tilt.ctrl_uv, 0.0, uv0));
    PHX_CHECK_NEAR(uv0[0], kHalfPi, 1e-3);
    PHX_CHECK_NEAR(uv0[1], kHalfPi, 1e-6);
    verify_pcurve_samples(geom, sph_tilted_pole, sphere, 0.0, kHalfPi, r_tilt, 1e-6);
  }

  // (e) Torus helical curve crossing BOTH u and v seams
  {
    const double lo[2] = {0.0, 0.0}, hi[2] = {kTwoPi, kTwoPi}, per[2] = {kTwoPi, kTwoPi};
    const PCurveRecoverResult r =
        recover_certified_pcurve(geom, torus_helix, 0.0, 1.0, torus, lo, hi, per, coeff, coeff,
                                 coeff_n, opts);
    PHX_CHECK(r.status == PCurveRecoverStatus::kCertified);
    PHX_CHECK(r.certified_max_gap <= 1e-6);
    PHX_CHECK(r.crosses_seam);
    PHX_CHECK(!r.touches_pole);
    double uv0[2]{}, uv1[2]{};
    PHX_CHECK(eval_bspline_2d(r.degree, r.knots, r.ctrl_uv, 0.0, uv0));
    PHX_CHECK(eval_bspline_2d(r.degree, r.knots, r.ctrl_uv, 1.0, uv1));
    PHX_CHECK_NEAR(uv1[0] - uv0[0], 7.6 - 5.2, 1e-5);
    PHX_CHECK_NEAR(uv1[1] - uv0[1], 7.5 - 5.1, 1e-5);
    verify_pcurve_samples(geom, torus_helix, torus, 0.0, 1.0, r, 1e-6);
  }

  // (f) Curved BSplineSurface (certified on-surface + fail-closed kToleranceExceeded off-surface!)
  {
    const double lo[2] = {0.0, 0.0}, hi[2] = {1.0, 1.0}, per[2] = {0.0, 0.0};
    const PCurveRecoverResult r =
        recover_certified_pcurve(geom, bsurf_curve, 0.0, 2.0, bsurf, lo, hi, per, coeff, coeff,
                                 coeff_n, opts);
    PHX_CHECK(r.status == PCurveRecoverStatus::kCertified);
    PHX_CHECK(r.certified_max_gap <= 1e-6);
    verify_pcurve_samples(geom, bsurf_curve, bsurf, 0.0, 2.0, r, 1e-6);

    // Shifted 1e-3 off curved BSplineSurface while max_healing_tolerance = 1e-6 -> fail-closed!
    const PCurveRecoverResult rf =
        recover_certified_pcurve(geom, bsurf_curve_shifted, 0.0, 2.0, bsurf, lo, hi, per, coeff,
                                 coeff, coeff_n, opts);
    PHX_CHECK(rf.status == PCurveRecoverStatus::kToleranceExceeded);
    PHX_CHECK(rf.certified_max_gap > 1e-6);
    PHX_CHECK(rf.certified_max_gap <= 1.2e-3);
  }

  // (g) OffsetSurface, Extrusion, Ruled, Revolution
  {
    const double clo[2] = {0.0, -2.0}, chi[2] = {kTwoPi, 4.0}, cper[2] = {kTwoPi, 0.0};
    const PCurveRecoverResult ro =
        recover_certified_pcurve(geom, offset_curve, 0.0, 1.0, offset_cyl, clo, chi, cper, coeff,
                                 coeff, coeff_n, opts);
    PHX_CHECK(ro.status == PCurveRecoverStatus::kCertified);
    PHX_CHECK(ro.certified_max_gap <= 1e-6);
    PHX_CHECK(ro.crosses_seam);

    const double elo[2] = {0.0, 0.0}, ehi[2] = {kTwoPi, 1.0}, eper[2] = {kTwoPi, 0.0};
    const PCurveRecoverResult re =
        recover_certified_pcurve(geom, extr_curve, 0.0, 1.0, extr_surf, elo, ehi, eper, coeff,
                                 coeff, coeff_n, opts);
    PHX_CHECK(re.status == PCurveRecoverStatus::kCertified);
    PHX_CHECK(re.certified_max_gap <= 1e-6);

    const double rlo[2] = {0.0, 0.0}, rhi[2] = {1.0, 1.0}, rper[2] = {0.0, 0.0};
    const PCurveRecoverResult rr =
        recover_certified_pcurve(geom, ruled_curve, 0.0, 1.0, ruled_surf, rlo, rhi, rper, coeff,
                                 coeff, coeff_n, opts);
    PHX_CHECK(rr.status == PCurveRecoverStatus::kCertified);
    PHX_CHECK(rr.certified_max_gap <= 1e-6);

    const double vper[2] = {kTwoPi, 0.0};
    const PCurveRecoverResult rv =
        recover_certified_pcurve(geom, rev_curve, 0.0, 1.0, rev_surf, elo, ehi, vper, coeff, coeff,
                                 coeff_n, opts);
    PHX_CHECK(rv.status == PCurveRecoverStatus::kCertified);
    PHX_CHECK(rv.certified_max_gap <= 1e-6);
    PHX_CHECK(rv.crosses_seam);
  }

  // (h) Invalid input check
  {
    const double lo[2] = {0.0, 0.0}, hi[2] = {1.0, 1.0}, per[2] = {0.0, 0.0};
    const PCurveRecoverResult rbad =
        recover_certified_pcurve(geom, bsurf_curve, 2.0, 1.0, bsurf, lo, hi, per, coeff, coeff,
                                 coeff_n, opts);
    PHX_CHECK(rbad.status == PCurveRecoverStatus::kInvalidInput);
  }

  // (i) Bit-identical worker invariance across parallelism = 1, 2, 4, 8
  {
    const double lo[2] = {0.0, 0.0}, hi[2] = {kTwoPi, kTwoPi}, per[2] = {kTwoPi, kTwoPi};
    PCurveRecoverOptions p1 = opts;
    p1.parallelism = 1;
    const PCurveRecoverResult ref =
        recover_certified_pcurve(geom, torus_helix, 0.0, 1.0, torus, lo, hi, per, coeff, coeff,
                                 coeff_n, p1);
    for (uint32_t w : {2u, 4u, 8u}) {
      PCurveRecoverOptions pw = opts;
      pw.parallelism = w;
      const PCurveRecoverResult rw =
          recover_certified_pcurve(geom, torus_helix, 0.0, 1.0, torus, lo, hi, per, coeff, coeff,
                                   coeff_n, pw);
      PHX_CHECK(pcurve_results_bit_equal(ref, rw));
    }
  }
}

// ------------------------------------------------------------ Test 2: Dirty B-Rep Stitching

void test_dirty_brep_stitching() {
  const BrepSession dirty_box = make_perturbed_open_box(1e-4);
  PHX_CHECK(dirty_box.vertex_count() == 24);
  PHX_CHECK(dirty_box.edge_count() == 24);
  PHX_CHECK(dirty_box.face_count() == 6);

  // (a) Stitched watertight under max_healing_tolerance = 5e-4
  {
    HealingOptions opts;
    opts.max_healing_tolerance = 5e-4;
    opts.stitch_gaps = true;
    opts.parallelism = 2;

    BrepSession healed;
    HealingReport report;
    const int32_t st = heal_brep_session(dirty_box, opts, healed, report);
    PHX_CHECK(st == PHX_MC_OK);
    PHX_CHECK(report.succeeded);
    PHX_CHECK(report.unhealed_open_edges.empty());
    PHX_CHECK(report.max_vertex_displacement > 0.0);
    PHX_CHECK(report.max_vertex_displacement <= 5e-4);
    PHX_CHECK(report.max_edge_displacement <= 5e-4);
    PHX_CHECK(report.vertices_merged == 16);
    PHX_CHECK(report.edges_stitched == 12);
    PHX_CHECK(!report.vertex_displacements.empty());
    for (const EntityDisplacement& ed : report.vertex_displacements) {
      PHX_CHECK(ed.max_displacement <= 5e-4);
    }
    PHX_CHECK(healed.vertex_count() == 8);
    PHX_CHECK(healed.edge_count() == 12);
    PHX_CHECK(healed.face_count() == 6);
    PHX_CHECK(is_watertight_manifold(healed));
    PHX_CHECK_NEAR(healed.total_volume(), 1.0, 5e-3);
  }

  // (b) Refused & reported unhealed under max_healing_tolerance = 1e-6
  {
    HealingOptions opts;
    opts.max_healing_tolerance = 1e-6;
    opts.stitch_gaps = true;
    opts.parallelism = 2;

    BrepSession healed;
    HealingReport report;
    const int32_t st = heal_brep_session(dirty_box, opts, healed, report);
    PHX_CHECK(st == PHX_MC_UNRESOLVED);
    PHX_CHECK(!report.succeeded);
    PHX_CHECK(report.unhealed_open_edges.size() == 24);
    PHX_CHECK(report.vertices_merged == 0);
    PHX_CHECK(report.edges_stitched == 0);
    PHX_CHECK(report.max_vertex_displacement == 0.0);
  }
}

// ------------------------------------------------------------ Test 3: Micro-Edge Collapse

void test_micro_edge_collapse() {
  // Build a watertight box [0,1]^3 whose front-bottom edge (0,0,0)->(1,0,0) is split into
  // (0,0,0)->(1-1e-5,0,0) and a 1e-5 micro-edge (1-1e-5,0,0)->(1,0,0) shared by -Z and -Y faces.
  BrepSession s;
  const double pts[9][3] = {
      {0.0, 0.0, 0.0}, {1.0 - 1e-5, 0.0, 0.0}, {1.0, 0.0, 0.0}, {1.0, 1.0, 0.0}, {0.0, 1.0, 0.0},
      {0.0, 0.0, 1.0}, {1.0, 0.0, 1.0},        {1.0, 1.0, 1.0}, {0.0, 1.0, 1.0},
  };
  for (int i = 0; i < 9; ++i) s.add_vertex(pts[i]);

  phx::mc::KeyMap emap(32);
  const double n_zm[3] = {0.0, 0.0, -1.0};
  const double n_zp[3] = {0.0, 0.0, 1.0};
  const double n_ym[3] = {0.0, -1.0, 0.0};
  const double n_yp[3] = {0.0, 1.0, 0.0};
  const double n_xm[3] = {-1.0, 0.0, 0.0};
  const double n_xp[3] = {1.0, 0.0, 0.0};

  add_planar_face(s, emap, n_zm, 0.0, {0, 4, 3, 2, 1});  // -Z pentagon with micro-edge (2->1)
  add_planar_face(s, emap, n_zp, 1.0, {5, 6, 7, 8});     // +Z
  add_planar_face(s, emap, n_ym, 0.0, {0, 1, 2, 6, 5});  // -Y pentagon with micro-edge (1->2)
  add_planar_face(s, emap, n_yp, 1.0, {4, 8, 7, 3});     // +Y
  add_planar_face(s, emap, n_xm, 0.0, {0, 5, 8, 4});     // -X
  add_planar_face(s, emap, n_xp, 1.0, {2, 3, 7, 6});     // +X
  s.reconstruct_shells();
  PHX_CHECK(is_watertight_manifold(s));
  PHX_CHECK(s.vertex_count() == 9);
  PHX_CHECK(s.edge_count() == 13);

  // (a) Strictly refuse collapse when length/2 = 5e-6 > max_healing_tolerance = 1e-6.
  {
    HealingOptions opts;
    opts.min_edge_length = 1e-4;
    opts.max_healing_tolerance = 1e-6;
    opts.collapse_micro_edges = true;
    BrepSession out;
    HealingReport rep;
    PHX_CHECK(heal_brep_session(s, opts, out, rep) == PHX_MC_OK);
    PHX_CHECK(rep.micro_edges_collapsed == 0);
    PHX_CHECK(out.vertex_count() == 9);
  }

  // (b) Cleanly collapse micro-edge under max_healing_tolerance = 5e-5 into watertight solid.
  {
    HealingOptions opts;
    opts.min_edge_length = 1e-4;
    opts.max_healing_tolerance = 5e-5;
    opts.collapse_micro_edges = true;
    BrepSession out;
    HealingReport rep;
    PHX_CHECK(heal_brep_session(s, opts, out, rep) == PHX_MC_OK);
    PHX_CHECK(rep.succeeded);
    PHX_CHECK(rep.micro_edges_collapsed == 1);
    PHX_CHECK(rep.max_vertex_displacement > 0.0);
    PHX_CHECK(rep.max_vertex_displacement <= 5e-5);
    PHX_CHECK(out.vertex_count() == 8);
    PHX_CHECK(out.edge_count() == 12);
    PHX_CHECK(out.face_count() == 6);
    PHX_CHECK(is_watertight_manifold(out));
    PHX_CHECK_NEAR(out.total_volume(), 1.0, 1e-4);
  }
}

// ------------------------------------------------------------ Test 4: Sliver-Face Removal

void test_sliver_face_removal() {
  // Build a watertight box [0,1]^3 with a 1e-5 wide vertical bevel sliver face along (x=1, y=0).
  const double w = 1e-5;
  BrepSession s;
  const double pts[10][3] = {
      {0.0, 0.0, 0.0}, {1.0 - w, 0.0, 0.0}, {1.0, w, 0.0}, {1.0, 1.0, 0.0}, {0.0, 1.0, 0.0},
      {0.0, 0.0, 1.0}, {1.0 - w, 0.0, 1.0}, {1.0, w, 1.0}, {1.0, 1.0, 1.0}, {0.0, 1.0, 1.0},
  };
  for (int i = 0; i < 10; ++i) s.add_vertex(pts[i]);

  phx::mc::KeyMap emap(64);
  const double n_zm[3] = {0.0, 0.0, -1.0};
  const double n_zp[3] = {0.0, 0.0, 1.0};
  const double n_ym[3] = {0.0, -1.0, 0.0};
  const double n_yp[3] = {0.0, 1.0, 0.0};
  const double n_xm[3] = {-1.0, 0.0, 0.0};
  const double n_xp[3] = {1.0, 0.0, 0.0};
  const double inv_s2 = 1.0 / std::sqrt(2.0);
  const double n_bev[3] = {inv_s2, -inv_s2, 0.0};
  const double off_bev = (1.0 - w) * inv_s2;

  add_planar_face(s, emap, n_zm, 0.0, {0, 4, 3, 2, 1});     // -Z
  add_planar_face(s, emap, n_zp, 1.0, {5, 6, 7, 8, 9});     // +Z
  add_planar_face(s, emap, n_ym, 0.0, {0, 1, 6, 5});        // -Y
  add_planar_face(s, emap, n_bev, off_bev, {1, 2, 7, 6});   // 1e-5 sliver face!
  add_planar_face(s, emap, n_xp, 1.0, {2, 3, 8, 7});        // +X
  add_planar_face(s, emap, n_yp, 1.0, {4, 9, 8, 3});        // +Y
  add_planar_face(s, emap, n_xm, 0.0, {0, 5, 9, 4});        // -X
  s.reconstruct_shells();
  PHX_CHECK(is_watertight_manifold(s));
  PHX_CHECK(s.face_count() == 7);

  HealingOptions opts;
  opts.max_healing_tolerance = 5e-5;
  opts.remove_sliver_faces = true;
  opts.parallelism = 2;

  BrepSession out;
  HealingReport rep;
  PHX_CHECK(heal_brep_session(s, opts, out, rep) == PHX_MC_OK);
  PHX_CHECK(rep.succeeded);
  PHX_CHECK(rep.sliver_faces_removed == 1);
  PHX_CHECK(rep.edges_stitched >= 1);
  PHX_CHECK(rep.max_vertex_displacement > 0.0);
  PHX_CHECK(rep.max_vertex_displacement <= 5e-5);
  PHX_CHECK(out.face_count() == 6);
  PHX_CHECK(out.vertex_count() == 8);
  PHX_CHECK(out.edge_count() == 12);
  PHX_CHECK(is_watertight_manifold(out));
  PHX_CHECK_NEAR(out.total_volume(), 1.0, 1e-4);
}

// ------------------------------------------------------------ Test 5: Periodic Seam Normalization

void test_periodic_seam_normalization() {
  BrepSession s;
  const double pts[4][3] = {
      {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 1.0, 1.0}, {1.0, 0.0, 1.0},
  };
  for (int i = 0; i < 4; ++i) s.add_vertex(pts[i]);
  const int32_t e0 = s.add_edge(0, 1);
  const int32_t e1 = s.add_edge(1, 2);
  const int32_t e2 = s.add_edge(2, 3);
  const int32_t e3 = s.add_edge(3, 0);

  // Coedges with shifted sheets (+2*pi on e0, +4*pi on e1, +2*pi on e2, +2*pi on e3):
  const double uv0[4] = {kTwoPi + 0.0, 0.0, kTwoPi + kHalfPi, 0.0};
  const double uv1[4] = {2.0 * kTwoPi + kHalfPi, 0.0, 2.0 * kTwoPi + kHalfPi, 1.0};
  const double uv2[4] = {kTwoPi + kHalfPi, 1.0, kTwoPi + 0.0, 1.0};
  const double uv3[4] = {kTwoPi + 0.0, 1.0, kTwoPi + 0.0, 0.0};
  s.add_coedge(e0, 1, uv0, 2);
  s.add_coedge(e1, 1, uv1, 2);
  s.add_coedge(e2, 1, uv2, 2);
  s.add_coedge(e3, 1, uv3, 2);
  s.add_loop(0, 0, 4, true);
  const double periods[2] = {kTwoPi, 0.0};
  const double dom[4] = {0.0, kTwoPi, 0.0, 1.0};
  s.add_face(-1, 1, periods, dom, 0, 1, false);
  s.commit();

  HealingOptions opts;
  opts.normalize_periodic_seams = true;
  opts.parallelism = 2;
  BrepSession out;
  HealingReport rep;
  PHX_CHECK(heal_brep_session(s, opts, out, rep) == PHX_MC_OK);
  PHX_CHECK(rep.succeeded);
  PHX_CHECK(rep.seams_normalized >= 2);

  // Every normalized coedge UV must lie continuously in [0, pi/2] x [0, 1].
  for (int32_t c = 0; c < out.coedge_count(); ++c) {
    const int64_t off = out.coedge_uv_offset()[static_cast<std::size_t>(c)];
    const int32_t cnt = out.coedge_uv_count()[static_cast<std::size_t>(c)];
    for (int32_t k = 0; k < cnt; ++k) {
      const double u = out.coedge_uv_points()[static_cast<std::size_t>(off + k) * 2 + 0];
      PHX_CHECK(u >= -1e-12 && u <= kHalfPi + 1e-12);
    }
  }
}

// ------------------------------------------------------------ Test 6: Shell & Cavity Orientation

void test_shell_and_cavity_orientation() {
  // Inverted outer box [-2, 2]^3 (signed volume -64) + inverted inner void cavity [-1, 1]^3
  // (signed volume +8). Both must be flipped (shells_flipped == 2), yielding +64 outer,
  // -8 cavity, and 1 solid of volume 56.0!
  BrepSession inverted;
  const double outer_lo[3] = {-2.0, -2.0, -2.0}, outer_hi[3] = {2.0, 2.0, 2.0};
  const double cav_lo[3] = {-1.0, -1.0, -1.0}, cav_hi[3] = {1.0, 1.0, 1.0};
  append_box_to_session(inverted, outer_lo, outer_hi, true);   // Inverted outer (-64)
  append_box_to_session(inverted, cav_lo, cav_hi, false);      // Inverted cavity (+8)
  inverted.reconstruct_shells();

  HealingOptions opts;
  opts.orient_shells = true;
  opts.parallelism = 2;

  BrepSession fixed;
  HealingReport rep;
  PHX_CHECK(heal_brep_session(inverted, opts, fixed, rep) == PHX_MC_OK);
  PHX_CHECK(rep.succeeded);
  PHX_CHECK(rep.shells_flipped == 2);
  PHX_CHECK(fixed.shell_count() == 2);
  PHX_CHECK(fixed.solid_count() == 1);
  PHX_CHECK(is_watertight_manifold(fixed));

  // Verify outer shell positive (+64) and inner cavity shell negative (-8).
  bool found_outer = false, found_cavity = false;
  for (int32_t sh = 0; sh < fixed.shell_count(); ++sh) {
    const std::size_t su = static_cast<std::size_t>(sh);
    PHX_CHECK(fixed.shell_is_closed()[su] == 1u);
    if (fixed.shell_signed_volume_sign()[su] == 1) {
      PHX_CHECK_NEAR(fixed.shell_signed_volume()[su], 64.0, 1e-9);
      found_outer = true;
    } else if (fixed.shell_signed_volume_sign()[su] == -1) {
      PHX_CHECK_NEAR(fixed.shell_signed_volume()[su], -8.0, 1e-9);
      found_cavity = true;
    }
  }
  PHX_CHECK(found_outer && found_cavity);
  PHX_CHECK_NEAR(fixed.solid_volume(0), 56.0, 1e-9);
}

// ------------------------------------------------------------ Test 7: Worker Invariance

void test_healing_worker_invariance() {
  // Combine dirty stitching + orientation repair across parallelism = 1, 2, 4, 8.
  const BrepSession dirty_box = make_perturbed_open_box(1e-4);

  HealingOptions base_opts;
  base_opts.max_healing_tolerance = 5e-4;
  base_opts.stitch_gaps = true;
  base_opts.orient_shells = true;
  base_opts.parallelism = 1;

  BrepSession ref_out;
  HealingReport ref_rep;
  PHX_CHECK(heal_brep_session(dirty_box, base_opts, ref_out, ref_rep) == PHX_MC_OK);
  PHX_CHECK(ref_rep.succeeded);

  for (int32_t w : {2, 4, 8}) {
    HealingOptions w_opts = base_opts;
    w_opts.parallelism = w;
    BrepSession w_out;
    HealingReport w_rep;
    PHX_CHECK(heal_brep_session(dirty_box, w_opts, w_out, w_rep) == PHX_MC_OK);
    PHX_CHECK(sessions_bit_equal(ref_out, w_out));
    PHX_CHECK(reports_bit_equal(ref_rep, w_rep));
  }

  // Also check shell orientation worker invariance on inverted outer + inverted cavity.
  BrepSession inverted;
  const double outer_lo[3] = {-2.0, -2.0, -2.0}, outer_hi[3] = {2.0, 2.0, 2.0};
  const double cav_lo[3] = {-1.0, -1.0, -1.0}, cav_hi[3] = {1.0, 1.0, 1.0};
  append_box_to_session(inverted, outer_lo, outer_hi, true);
  append_box_to_session(inverted, cav_lo, cav_hi, false);
  inverted.reconstruct_shells();

  HealingOptions o1;
  o1.orient_shells = true;
  o1.parallelism = 1;
  BrepSession oref_out;
  HealingReport oref_rep;
  PHX_CHECK(orient_general_shells(inverted, o1, oref_out, oref_rep) == PHX_MC_OK);
  PHX_CHECK(oref_rep.shells_flipped == 2);

  for (int32_t w : {2, 4, 8}) {
    HealingOptions ow = o1;
    ow.parallelism = w;
    BrepSession ow_out;
    HealingReport ow_rep;
    PHX_CHECK(orient_general_shells(inverted, ow, ow_out, ow_rep) == PHX_MC_OK);
    PHX_CHECK(sessions_bit_equal(oref_out, ow_out));
    PHX_CHECK(reports_bit_equal(oref_rep, ow_rep));
  }
}

// ------------------------------------------------------------ Test 8: Audit Regressions

void test_healing_and_pcurve_audit_regressions() {
  // 1. eval_bspline_2d rejects out-of-range parameter t (M10).
  {
    const std::vector<double> knots = {0.0, 0.0, 1.0, 1.0};
    const std::vector<double> ctrl = {0.0, 0.0, 1.0, 1.0};
    double uv[2]{};
    PHX_CHECK(eval_bspline_2d(1, knots, ctrl, 0.5, uv));
    PHX_CHECK(!eval_bspline_2d(1, knots, ctrl, -0.01, uv));
    PHX_CHECK(!eval_bspline_2d(1, knots, ctrl, 1.01, uv));
    PHX_CHECK(!eval_bspline_2d(1, knots, ctrl, std::numeric_limits<double>::quiet_NaN(), uv));
  }

  // 2. Curved edge stitch refuses without cad_nodes (B 2.10) & refuses curved vs straight bow (H14).
  {
    BrepSession s;
    const double p0[3] = {1.0, 0.0, 0.0}, p1[3] = {-1.0, 0.0, 0.0};
    const double p2[3] = {0.0, -1.0, 0.0}, p3[3] = {0.0, 1.0, 0.0};
    s.add_vertex(p0);
    s.add_vertex(p1);
    s.add_vertex(p2);
    s.add_vertex(p3);
    // Face 0 uses curved edge (curve_node = 0), Face 1 uses straight edge (curve_node = -1) between same endpoints!
    const int32_t e_arc = s.add_edge(0, 1, 0, 0.0, kPi, false);
    const int32_t e_str = s.add_edge(1, 0, -1, 0.0, 1.0, false);
    const int32_t e_a1 = s.add_edge(1, 2);
    const int32_t e_a2 = s.add_edge(2, 0);
    const int32_t e_b1 = s.add_edge(0, 3);
    const int32_t e_b2 = s.add_edge(3, 1);
    s.add_coedge(e_arc, 1, nullptr, 0);
    s.add_coedge(e_a1, 1, nullptr, 0);
    s.add_coedge(e_a2, 1, nullptr, 0);
    s.add_coedge(e_str, 1, nullptr, 0);
    s.add_coedge(e_b1, 1, nullptr, 0);
    s.add_coedge(e_b2, 1, nullptr, 0);
    s.add_loop(0, 0, 3, true);
    s.add_loop(1, 3, 3, true);
    const double per[2] = {0, 0}, dom[4] = {-1, 1, -1, 1}, nz[3] = {0, 0, 1};
    s.add_face(-1, 1, per, dom, 0, 1, true, nz, 0.0);
    s.add_face(-1, 1, per, dom, 1, 1, true, nz, 0.0);
    s.commit();

    // Without cad_nodes, curved edge must NOT be stitched!
    HealingOptions opts;
    opts.max_healing_tolerance = 1e-2;
    opts.stitch_gaps = true;
    BrepSession out1;
    HealingReport rep1;
    heal_brep_session(s, opts, out1, rep1);
    PHX_CHECK(rep1.edges_stitched == 0);

    // Even WITH cad_nodes bound (unit semicircle of bow 1.0), arc vs straight chord MUST NOT stitch!
    ModelBuilder mb;
    mb.add_circle3(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0);
    s.cad_nodes().node_kinds = mb.node_kinds;
    s.cad_nodes().node_integer_offsets = mb.int_offsets;
    s.cad_nodes().node_integers = mb.ints;
    s.cad_nodes().node_real_offsets = mb.real_offsets;
    s.cad_nodes().node_reals = mb.reals;
    BrepSession out2;
    HealingReport rep2;
    heal_brep_session(s, opts, out2, rep2);
    PHX_CHECK(rep2.edges_stitched == 0);
  }

  // 3. Two curved edges separated by h_gap = 2e-4 report exact max_edge_displacement >= 2e-4 (H14).
  {
    ModelBuilder mb;
    const int32_t c0 = mb.add_circle3(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0);
    const int32_t c1 = mb.add_circle3(0.0, 0.0, 2e-4, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0);
    BrepSession s;
    const double pts[6][3] = {
        {1.0, 0.0, 0.0},  {-1.0, 0.0, 0.0},  {0.0, -1.0, 0.0},
        {1.0, 0.0, 2e-4}, {-1.0, 0.0, 2e-4}, {0.0, 1.0, 2e-4},
    };
    for (int i = 0; i < 6; ++i) s.add_vertex(pts[i]);
    const int32_t e0 = s.add_edge(0, 1, c0, 0.0, kPi, false);
    const int32_t e1 = s.add_edge(1, 2);
    const int32_t e2 = s.add_edge(2, 0);
    const int32_t e3 = s.add_edge(4, 3, c1, kPi, 0.0, false);
    const int32_t e4 = s.add_edge(3, 5);
    const int32_t e5 = s.add_edge(5, 4);
    s.add_coedge(e0, 1, nullptr, 0);
    s.add_coedge(e1, 1, nullptr, 0);
    s.add_coedge(e2, 1, nullptr, 0);
    s.add_coedge(e3, 1, nullptr, 0);
    s.add_coedge(e4, 1, nullptr, 0);
    s.add_coedge(e5, 1, nullptr, 0);
    s.add_loop(0, 0, 3, true);
    s.add_loop(1, 3, 3, true);
    const double per[2] = {0, 0}, dom[4] = {-1, 1, -1, 1};
    s.add_face(-1, 1, per, dom, 0, 1, false);
    s.add_face(-1, 1, per, dom, 1, 1, false);
    s.cad_nodes().node_kinds = mb.node_kinds;
    s.cad_nodes().node_integer_offsets = mb.int_offsets;
    s.cad_nodes().node_integers = mb.ints;
    s.cad_nodes().node_real_offsets = mb.real_offsets;
    s.cad_nodes().node_reals = mb.reals;
    s.commit();

    HealingOptions opts;
    opts.max_healing_tolerance = 1e-3;
    opts.stitch_gaps = true;
    BrepSession out;
    HealingReport rep;
    heal_brep_session(s, opts, out, rep);
    PHX_CHECK(rep.edges_stitched == 1);
    PHX_CHECK(rep.max_edge_displacement >= 2e-4 - 1e-12);
    // Vertex provenance surviving compaction (B 2.14):
    PHX_CHECK(rep.input_to_output_vertex.size() == 6);
    PHX_CHECK(rep.output_vertex_source_ids.size() == static_cast<std::size_t>(out.vertex_count()));
    PHX_CHECK(out.vertex_source_ids() == rep.output_vertex_source_ids);
  }

  // 4. 2-edge curved lens planar face is NOT deleted as a sliver (B 2.11) and keeps UV (B 2.3).
  {
    ModelBuilder mb;
    const int32_t c_top = mb.add_circle3(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0);
    const int32_t c_bot = mb.add_circle3(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0);
    BrepSession lens;
    const double p0[3] = {1.0, 0.0, 0.0}, p1[3] = {-1.0, 0.0, 0.0};
    lens.add_vertex(p0);
    lens.add_vertex(p1);
    const int32_t e0 = lens.add_edge(0, 1, c_top, 0.0, kPi, false);
    const int32_t e1 = lens.add_edge(1, 0, c_bot, kPi, kTwoPi, false);
    const double uv0[6] = {1.0, 0.0, 0.0, 1.0, -1.0, 0.0};
    const double uv1[6] = {-1.0, 0.0, 0.0, -1.0, 1.0, 0.0};
    lens.add_coedge(e0, 1, uv0, 3);
    lens.add_coedge(e1, 1, uv1, 3);
    lens.add_loop(0, 0, 2, true);
    const double per[2] = {0, 0}, dom[4] = {-1, 1, -1, 1}, nz[3] = {0, 0, 1};
    lens.add_face(-1, 1, per, dom, 0, 1, true, nz, 0.0);
    lens.cad_nodes().node_kinds = mb.node_kinds;
    lens.cad_nodes().node_integer_offsets = mb.int_offsets;
    lens.cad_nodes().node_integers = mb.ints;
    lens.cad_nodes().node_real_offsets = mb.real_offsets;
    lens.cad_nodes().node_reals = mb.reals;
    lens.commit();

    HealingOptions opts;
    opts.max_healing_tolerance = 1e-3;
    opts.remove_sliver_faces = true;
    BrepSession out;
    HealingReport rep;
    heal_brep_session(lens, opts, out, rep);
    PHX_CHECK(rep.sliver_faces_removed == 0);
    PHX_CHECK(out.face_count() == 1);
    // Multi-point bowed UV polylines must survive untouched (B 2.3):
    PHX_CHECK(out.coedge_uv_count()[0] == 3);
    PHX_CHECK(out.coedge_uv_count()[1] == 3);
    PHX_CHECK_NEAR(out.coedge_uv_points()[3], 1.0, 1e-12);
  }

  // 5. Periodic seam normalization preserves full-winding 2-point [0, 2*pi] coedge (B 2.6).
  {
    BrepSession s;
    const double p0[3] = {1.0, 0.0, 0.0}, p1[3] = {1.0, 0.0, 1.0};
    s.add_vertex(p0);
    s.add_vertex(p1);
    const int32_t e_bot = s.add_edge(0, 0, -1, 0.0, kTwoPi, false);
    const int32_t e_seam = s.add_edge(0, 1);
    const int32_t e_top = s.add_edge(1, 1, -1, 0.0, kTwoPi, false);
    const double uv0[4] = {0.0, 0.0, kTwoPi, 0.0};
    const double uv1[4] = {kTwoPi, 0.0, kTwoPi, 1.0};
    const double uv2[4] = {kTwoPi, 1.0, 0.0, 1.0};
    const double uv3[4] = {0.0, 1.0, 0.0, 0.0};
    s.add_coedge(e_bot, 1, uv0, 2);
    s.add_coedge(e_seam, 1, uv1, 2);
    s.add_coedge(e_top, -1, uv2, 2);
    s.add_coedge(e_seam, -1, uv3, 2);
    s.add_loop(0, 0, 4, true);
    const double per[2] = {kTwoPi, 0.0}, dom[4] = {0.0, kTwoPi, 0.0, 1.0};
    s.add_face(-1, 1, per, dom, 0, 1, false);
    s.commit();

    HealingOptions opts;
    opts.normalize_periodic_seams = true;
    BrepSession out;
    HealingReport rep;
    heal_brep_session(s, opts, out, rep);
    const int64_t off0 = out.coedge_uv_offset()[0];
    const double u_start = out.coedge_uv_points()[static_cast<std::size_t>(off0) * 2 + 0];
    const double u_end = out.coedge_uv_points()[static_cast<std::size_t>(off0 + 1) * 2 + 0];
    PHX_CHECK_NEAR(u_end - u_start, kTwoPi, 1e-12);
    // Open-edge audit must still report non-degenerate closed edges e_bot and e_top (B 2.12):
    PHX_CHECK(rep.unhealed_open_edges.size() == 2);
  }

  // 6. Trimmed curved face signed volume uses trim loop, NOT untrimmed full UV box (B 2.7 / C7).
  {
    ModelBuilder mb;
    // Watertight degree-(2,2) Bezier bubble z(u,v) = 1 + 24*u*v*(1 - u - v) on [0,1]^2:
    // - Identically z = 1 on ALL THREE edges of triangle T = {u>=0, v>=0, u+v<=1}.
    // - Exact trimmed prism volume over T: 0.5 + 24/120 = 0.7 (POSITIVE!).
    // - Untrimmed [0,1]^2 integral is -1.0 (NEGATIVE -> old untrimmed code would invert shell!).
    const std::vector<double> knots = {0.0, 0.0, 0.0, 1.0, 1.0, 1.0};
    const double z_poles[3][3] = {{1.0, 1.0, 1.0}, {1.0, 7.0, 1.0}, {1.0, 1.0, -23.0}};
    std::vector<double> ctrl;
    std::vector<double> wts(9, 1.0);
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        ctrl.push_back(0.5 * static_cast<double>(i));
        ctrl.push_back(0.5 * static_cast<double>(j));
        ctrl.push_back(z_poles[i][j]);
      }
    }
    const int32_t snode = mb.add_bspline_surface(2, 2, 3, 3, knots, knots, ctrl, wts);

    BrepSession prism;
    const double pts[6][3] = {
        {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0}, {1.0, 0.0, 1.0}, {0.0, 1.0, 1.0},
    };
    for (int i = 0; i < 6; ++i) prism.add_vertex(pts[i]);
    phx::mc::KeyMap emap(32);
    const double n_bot[3] = {0, 0, -1}, n_xm[3] = {-1, 0, 0}, n_ym[3] = {0, -1, 0};
    const double is2 = 1.0 / std::sqrt(2.0);
    const double n_hyp[3] = {is2, is2, 0.0};
    add_planar_face(prism, emap, n_bot, 0.0, {0, 2, 1});
    add_planar_face(prism, emap, n_ym, 0.0, {0, 1, 4, 3});
    add_planar_face(prism, emap, n_xm, 0.0, {0, 3, 5, 2});
    add_planar_face(prism, emap, n_hyp, is2, {1, 2, 5, 4});
    // Top trimmed curved face over triangle (3, 4, 5) with UV triangle (0,0)->(1,0)->(0,1):
    auto get_e = [&](int32_t a, int32_t b, int8_t& sense) -> int32_t {
      const uint64_t k = phx::mc::topology::undirected_edge(a, b);
      const int32_t ex = emap.find(k);
      PHX_CHECK(ex >= 0);
      sense = (prism.edge_v0()[static_cast<std::size_t>(ex)] == a) ? 1 : -1;
      return ex;
    };
    int8_t s0 = 1, s1 = 1, s2 = 1;
    const int32_t te0 = get_e(3, 4, s0);
    const int32_t te1 = get_e(4, 5, s1);
    const int32_t te2 = get_e(5, 3, s2);
    const double uv_t0[4] = {0.0, 0.0, 1.0, 0.0};
    const double uv_t1[4] = {1.0, 0.0, 0.0, 1.0};
    const double uv_t2[4] = {0.0, 1.0, 0.0, 0.0};
    const int32_t c_start = prism.add_coedge(te0, s0, uv_t0, 2);
    prism.add_coedge(te1, s1, uv_t1, 2);
    prism.add_coedge(te2, s2, uv_t2, 2);
    const int32_t l_top = prism.add_loop(4, c_start, 3, true);
    const double per[2] = {0, 0}, dom[4] = {0, 1, 0, 1};
    prism.add_face(snode, 1, per, dom, l_top, 1, false);
    prism.cad_nodes().node_kinds = mb.node_kinds;
    prism.cad_nodes().node_integer_offsets = mb.int_offsets;
    prism.cad_nodes().node_integers = mb.ints;
    prism.cad_nodes().node_real_offsets = mb.real_offsets;
    prism.cad_nodes().node_reals = mb.reals;
    PHX_CHECK(prism.reconstruct_shells() == PHX_MC_OK);
    PHX_CHECK(prism.shell_count() == 1);
    PHX_CHECK(prism.shell_is_closed()[0] == 1u);
    PHX_CHECK(prism.shell_signed_volume_sign()[0] == 1);
    PHX_CHECK_NEAR(prism.shell_signed_volume()[0], 0.7, 1e-9);

    // Orienting this already-positive trimmed curved shell must NOT flip it!
    HealingOptions opts;
    opts.orient_shells = true;
    BrepSession fixed;
    HealingReport rep;
    PHX_CHECK(orient_general_shells(prism, opts, fixed, rep) == PHX_MC_OK);
    PHX_CHECK(rep.shells_flipped == 0);
    PHX_CHECK(fixed.solid_count() == 1);
    PHX_CHECK_NEAR(fixed.solid_volume(0), 0.7, 1e-9);
  }
}

}  // namespace

int main() {
  const phx::mc::GradualNearestScope fp_scope;
  PHX_CHECK(fp_scope.established());
  test_pcurve_recovery_all_surfaces();
  test_dirty_brep_stitching();
  test_micro_edge_collapse();
  test_sliver_face_removal();
  test_periodic_seam_normalization();
  test_shell_and_cavity_orientation();
  test_healing_worker_invariance();
  test_healing_and_pcurve_audit_regressions();
  return phx::mc::test::finish("test_cad_pcurve_recover");
}
