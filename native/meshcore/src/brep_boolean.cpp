// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#include "brep_boolean.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "brep_trim_arrange.hpp"
#include "cad_geometry.hpp"
#include "floating_point_mode.hpp"
#include "geometry3.hpp"
#include "key_map.hpp"
#include "parallel.hpp"
#include "predicates.hpp"
#include "topology_keys.hpp"

namespace phx::mc::brep {

namespace {

inline double clean_zero(double x) noexcept { return x == 0.0 ? 0.0 : x; }

inline double snap_tiny(double x) noexcept {
  return std::fabs(x) < 0x1p-110 ? 0.0 : clean_zero(x);
}

enum class CellLocation : int8_t {
  kOutside = 0,
  kInside = 1,
  kCoincidentSame = 2,
  kCoincidentOpposite = 3,
  kUnresolved = 4,
};

bool bind_operand_cad_geometry(const BrepSession& s, ExportedCadModel& storage,
                               cad::CadGeometry& out_geom) {
  const OwnedCadNodes& bank = s.cad_nodes();
  if (bank.node_count() <= 0) return false;
  storage = ExportedCadModel{};
  storage.node_kinds = bank.node_kinds;
  storage.node_integer_offsets = bank.node_integer_offsets;
  storage.node_integers = bank.node_integers;
  storage.node_real_offsets = bank.node_real_offsets;
  storage.node_reals = bank.node_reals;
  storage.loop_use_offsets.assign(1, 0);
  storage.region_surface_offsets.assign(1, 0);
  const phx_mc_cad_model view = storage.view();
  return out_geom.bind(view) == PHX_MC_OK;
}

bool eval_surface_jet_periodic(const cad::CadGeometry& geom, int32_t snode,
                               const double periods[2], const double uv_domain[4],
                               const double uv_in[2], int order, double* jet,
                               cad::EvaluationWorkspace& ws) {
  if (geom.jets(snode, uv_in, order, jet, ws)) return true;
  double folded[2] = {uv_in[0], uv_in[1]};
  bool changed = false;
  for (int a = 0; a < 2; ++a) {
    if (periods[a] > 0.0) {
      const double lo = uv_domain[a * 2];
      const double hi = uv_domain[a * 2 + 1];
      if (std::isfinite(lo) && std::isfinite(hi) && hi > lo) {
        double v = folded[a];
        while (v < lo) v += periods[a];
        while (v > hi) v -= periods[a];
        if (v != folded[a]) {
          folded[a] = v;
          changed = true;
        }
      }
    }
  }
  if (!changed) return false;
  return geom.jets(snode, folded, order, jet, ws);
}

bool eval_curved_point_and_normal(const cad::CadGeometry& geom, int32_t snode, int8_t orientation,
                                  const double periods[2], const double uv_domain[4],
                                  const double uv[2], double out_p3[3], double out_n3[3],
                                  cad::EvaluationWorkspace& ws) {
  double jet[9];
  if (!eval_surface_jet_periodic(geom, snode, periods, uv_domain, uv, 1, jet, ws)) return false;
  if (!std::isfinite(jet[0]) || !std::isfinite(jet[1]) || !std::isfinite(jet[2])) return false;
  out_p3[0] = clean_zero(jet[0]);
  out_p3[1] = clean_zero(jet[1]);
  out_p3[2] = clean_zero(jet[2]);
  double n[3];
  geometry::cross(jet + 3, jet + 6, n);
  const double nlen = geometry::length(n);
  if (!(nlen > 0.0) || !std::isfinite(nlen)) return false;
  const double s = static_cast<double>(orientation >= 0 ? 1 : -1) / nlen;
  out_n3[0] = snap_tiny(n[0] * s);
  out_n3[1] = snap_tiny(n[1] * s);
  out_n3[2] = snap_tiny(n[2] * s);
  return true;
}

void append_owned_cad_nodes(const OwnedCadNodes& src, int32_t node_shift, OwnedCadNodes& dst) {
  const int32_t n = src.node_count();
  for (int32_t i = 0; i < n; ++i) {
    const std::size_t iu = static_cast<std::size_t>(i);
    const int32_t kind = src.node_kinds[iu];
    dst.node_kinds.push_back(kind);
    const int64_t ib = src.node_integer_offsets[iu];
    const int64_t ie = src.node_integer_offsets[iu + 1];
    const int64_t rb = src.node_real_offsets[iu];
    const int64_t re = src.node_real_offsets[iu + 1];
    for (int64_t k = ib; k < ie; ++k) {
      int64_t val = src.node_integers[static_cast<std::size_t>(k)];
      const int64_t local_idx = k - ib;
      const bool is_child_0 =
          local_idx == 0 &&
          (kind == PHX_MC_CAD_NODE_AFFINE || kind == PHX_MC_CAD_NODE_REPARAMETERIZED ||
           kind == PHX_MC_CAD_NODE_OFFSET_SURFACE || kind == PHX_MC_CAD_NODE_OFFSET_CURVE ||
           kind == PHX_MC_CAD_NODE_RULED || kind == PHX_MC_CAD_NODE_EXTRUSION ||
           kind == PHX_MC_CAD_NODE_REVOLUTION || kind == PHX_MC_CAD_NODE_SURFACE_MAPPED ||
           kind == PHX_MC_CAD_NODE_ISOPARAMETRIC || kind == PHX_MC_CAD_NODE_INTERSECTION);
      const bool is_child_1 =
          local_idx == 1 && (kind == PHX_MC_CAD_NODE_RULED ||
                             kind == PHX_MC_CAD_NODE_SURFACE_MAPPED ||
                             kind == PHX_MC_CAD_NODE_INTERSECTION);
      if (is_child_0 || is_child_1) val += static_cast<int64_t>(node_shift);
      dst.node_integers.push_back(val);
    }
    dst.node_integer_offsets.push_back(static_cast<int64_t>(dst.node_integers.size()));
    for (int64_t k = rb; k < re; ++k) {
      dst.node_reals.push_back(src.node_reals[static_cast<std::size_t>(k)]);
    }
    dst.node_real_offsets.push_back(static_cast<int64_t>(dst.node_reals.size()));
  }
}

bool is_closed_solid_operand(const BrepSession& s) noexcept {
  if (s.solid_count() <= 0 || s.shell_count() <= 0) return false;
  for (int32_t sh = 0; sh < s.shell_count(); ++sh) {
    if (s.shell_is_closed()[static_cast<std::size_t>(sh)] == 0) return false;
  }
  return true;
}

bool face_fallback_outward_normal(const BrepSession& s, int32_t face_id, double out_n[3]) noexcept {
  if (s.face_outward_normal(face_id, out_n)) return true;
  if (face_id < 0 || face_id >= s.face_count()) return false;
  const std::size_t fu = static_cast<std::size_t>(face_id);
  const int64_t t_begin = s.face_tri_coord_offsets()[fu];
  const int64_t t_end = s.face_tri_coord_offsets()[fu + 1];
  double acc[3] = {0.0, 0.0, 0.0};
  for (int64_t t = t_begin; t < t_end; ++t) {
    const auto& tri = s.face_tri_coords()[static_cast<std::size_t>(t)];
    double ab[3], ac[3], cr[3];
    geometry::difference(&tri[3], &tri[0], ab);
    geometry::difference(&tri[6], &tri[0], ac);
    geometry::cross(ab, ac, cr);
    acc[0] += cr[0];
    acc[1] += cr[1];
    acc[2] += cr[2];
  }
  const double len = geometry::length(acc);
  if (!(len > 0.0) || !std::isfinite(len)) return false;
  out_n[0] = snap_tiny(acc[0] / len);
  out_n[1] = snap_tiny(acc[1] / len);
  out_n[2] = snap_tiny(acc[2] / len);
  return true;
}

struct FaceLoopPolys2D {
  PlaneFrame frame;
  int8_t orientation = 1;
  double outward_normal[3] = {0.0, 0.0, 1.0};
  double outward_offset = 0.0;
  double uv_min[2] = {0.0, 0.0};
  double uv_max[2] = {0.0, 0.0};
  // Loops normalized to standard 2D CCW-outer / CW-hole in `frame` (outer first).
  std::vector<std::vector<std::array<double, 2>>> loops_uv;
  std::vector<std::vector<int32_t>> loops_vids;
};

// Extract canonical planar face geometry once per face for fast SSI and arrangement.
// Preserves <3-coedge loops (e.g. 1-coedge circular holes) and multi-point UV polylines
// in the supporting PlaneFrame; returns false if curved trims lack valid UV boundary data.
bool extract_planar_face_data(const BrepSession& s, int32_t face_id,
                              const cad::CadGeometry* cad_geom, FaceLoopPolys2D& out) {
  if (!s.face_supporting_plane_frame(face_id, out.frame)) return false;
  const std::size_t fu = static_cast<std::size_t>(face_id);
  out.orientation = s.face_orientation()[fu];
  const double osign = static_cast<double>(out.orientation);
  out.outward_normal[0] = snap_tiny(osign * out.frame.normal[0]);
  out.outward_normal[1] = snap_tiny(osign * out.frame.normal[1]);
  out.outward_normal[2] = snap_tiny(osign * out.frame.normal[2]);
  out.outward_offset = snap_tiny(osign * out.frame.offset);

  constexpr double kInf = std::numeric_limits<double>::infinity();
  out.uv_min[0] = out.uv_min[1] = kInf;
  out.uv_max[0] = out.uv_max[1] = -kInf;

  const int64_t l_begin = s.face_loop_offset()[fu];
  const int32_t l_count = s.face_loop_count()[fu];
  if (l_count <= 0) return false;
  out.loops_uv.reserve(static_cast<std::size_t>(l_count));
  out.loops_vids.reserve(static_cast<std::size_t>(l_count));

  const int32_t snode = s.face_surface_node()[fu];
  const bool can_eval_cad =
      cad_geom != nullptr && snode >= 0 && snode < s.cad_nodes().node_count() &&
      cad_geom->node(snode).inputs == 2 && cad_geom->node(snode).outputs == 3;
  const double* per = &s.face_periods()[fu * 2];
  const double* dom = &s.face_uv_domain()[fu * 4];
  cad::EvaluationWorkspace cad_ws;

  // Emit outer loops before hole loops so loops_uv[0] is always an outer loop.
  for (int pass = 0; pass < 2; ++pass) {
    for (int32_t li = 0; li < l_count; ++li) {
      const std::size_t lu = static_cast<std::size_t>(l_begin + li);
      const bool is_outer = (s.loop_is_outer()[lu] != 0);
      if ((pass == 0) != is_outer) continue;

      const int64_t c_begin = s.loop_coedge_offset()[lu];
      const int32_t c_count = s.loop_coedge_count()[lu];
      if (c_count <= 0) return false;

      bool needs_uv_curve = (c_count < 3);
      for (int32_t ci = 0; ci < c_count && !needs_uv_curve; ++ci) {
        const std::size_t cu = static_cast<std::size_t>(c_begin + ci);
        const int32_t e = s.coedge_edge()[cu];
        if (s.coedge_uv_count()[cu] > 2 || s.edge_curve_node()[static_cast<std::size_t>(e)] >= 0) {
          needs_uv_curve = true;
        }
      }

      std::vector<std::array<double, 2>> uv_loop;
      std::vector<int32_t> vid_loop;

      if (!needs_uv_curve) {
        uv_loop.reserve(static_cast<std::size_t>(c_count));
        vid_loop.reserve(static_cast<std::size_t>(c_count));
        for (int32_t ci = 0; ci < c_count; ++ci) {
          const std::size_t cu = static_cast<std::size_t>(c_begin + ci);
          const int32_t e = s.coedge_edge()[cu];
          const int8_t sense = s.coedge_sense()[cu];
          const int32_t v_start = (sense > 0) ? s.edge_v0()[static_cast<std::size_t>(e)]
                                              : s.edge_v1()[static_cast<std::size_t>(e)];
          const auto uv = project_to_plane(out.frame, s.vertex_point(v_start));
          out.uv_min[0] = std::min(out.uv_min[0], uv[0]);
          out.uv_min[1] = std::min(out.uv_min[1], uv[1]);
          out.uv_max[0] = std::max(out.uv_max[0], uv[0]);
          out.uv_max[1] = std::max(out.uv_max[1], uv[1]);
          uv_loop.push_back(uv);
          vid_loop.push_back(v_start);
        }
      } else {
        // Check whether coedge UV points align directly with PlaneFrame or need CAD lift.
        bool all_have_uv = true;
        bool matches_frame = true;
        for (int32_t ci = 0; ci < c_count; ++ci) {
          const std::size_t cu = static_cast<std::size_t>(c_begin + ci);
          const int32_t uvc = s.coedge_uv_count()[cu];
          if (uvc < 2) {
            all_have_uv = false;
            break;
          }
          const int32_t e = s.coedge_edge()[cu];
          const int8_t sense = s.coedge_sense()[cu];
          const int32_t v_start = (sense > 0) ? s.edge_v0()[static_cast<std::size_t>(e)]
                                              : s.edge_v1()[static_cast<std::size_t>(e)];
          const int32_t v_end = (sense > 0) ? s.edge_v1()[static_cast<std::size_t>(e)]
                                            : s.edge_v0()[static_cast<std::size_t>(e)];
          const double* p_start = s.vertex_point(v_start);
          const double* p_end = s.vertex_point(v_end);
          const auto proj_s = project_to_plane(out.frame, p_start);
          const auto proj_e = project_to_plane(out.frame, p_end);
          const std::size_t uv_off = static_cast<std::size_t>(s.coedge_uv_offset()[cu]) * 2;
          const double* raw = s.coedge_uv_points().data() + uv_off;
          const double scale =
              std::max(1.0, std::max(geometry::length(p_start), geometry::length(p_end)));
          const double check_tol = 1e-5 * scale + 1e-6;
          if (std::hypot(raw[0] - proj_s[0], raw[1] - proj_s[1]) > check_tol ||
              std::hypot(raw[static_cast<std::size_t>(uvc - 1) * 2] - proj_e[0],
                         raw[static_cast<std::size_t>(uvc - 1) * 2 + 1] - proj_e[1]) > check_tol) {
            matches_frame = false;
          }
        }
        if (!all_have_uv || (!matches_frame && !can_eval_cad)) return false;

        for (int32_t ci = 0; ci < c_count; ++ci) {
          const std::size_t cu = static_cast<std::size_t>(c_begin + ci);
          const int32_t e = s.coedge_edge()[cu];
          const int8_t sense = s.coedge_sense()[cu];
          const int32_t v_start = (sense > 0) ? s.edge_v0()[static_cast<std::size_t>(e)]
                                              : s.edge_v1()[static_cast<std::size_t>(e)];
          const int32_t uvc = s.coedge_uv_count()[cu];
          const std::size_t uv_off = static_cast<std::size_t>(s.coedge_uv_offset()[cu]) * 2;
          const double* raw = s.coedge_uv_points().data() + uv_off;
          for (int32_t k = 0; k < uvc - 1; ++k) {
            std::array<double, 2> pt{};
            if (matches_frame) {
              pt = {raw[static_cast<std::size_t>(k) * 2], raw[static_cast<std::size_t>(k) * 2 + 1]};
            } else {
              double jet[3];
              const double uv_q[2] = {raw[static_cast<std::size_t>(k) * 2],
                                      raw[static_cast<std::size_t>(k) * 2 + 1]};
              if (!eval_surface_jet_periodic(*cad_geom, snode, per, dom, uv_q, 0, jet, cad_ws)) {
                return false;
              }
              pt = project_to_plane(out.frame, jet);
            }
            if (!uv_loop.empty() &&
                std::hypot(pt[0] - uv_loop.back()[0], pt[1] - uv_loop.back()[1]) <= 1e-12) {
              continue;
            }
            out.uv_min[0] = std::min(out.uv_min[0], pt[0]);
            out.uv_min[1] = std::min(out.uv_min[1], pt[1]);
            out.uv_max[0] = std::max(out.uv_max[0], pt[0]);
            out.uv_max[1] = std::max(out.uv_max[1], pt[1]);
            uv_loop.push_back(pt);
            vid_loop.push_back(k == 0 ? v_start : -1);
          }
        }
        if (uv_loop.size() >= 2 &&
            std::hypot(uv_loop.back()[0] - uv_loop.front()[0],
                       uv_loop.back()[1] - uv_loop.front()[1]) <= 1e-12) {
          uv_loop.pop_back();
          vid_loop.pop_back();
        }
        if (uv_loop.size() < 3) return false;
      }

      if (out.orientation < 0) {
        std::reverse(uv_loop.begin(), uv_loop.end());
        std::reverse(vid_loop.begin(), vid_loop.end());
      }
      out.loops_uv.push_back(std::move(uv_loop));
      out.loops_vids.push_back(std::move(vid_loop));
    }
  }
  return !out.loops_uv.empty();
}

// Extract normalized (CCW-outer / CW-hole) boundary trim arcs in carrier UV space
// for a non-planar face so TrimArrangement2D::arrange receives its actual trim loops.
bool extract_curved_face_boundary_arcs(const BrepSession& s, int32_t face_id,
                                       std::vector<TrimArc2D>& out_arcs) {
  out_arcs.clear();
  const std::size_t fu = static_cast<std::size_t>(face_id);
  const int64_t l_begin = s.face_loop_offset()[fu];
  const int32_t l_count = s.face_loop_count()[fu];
  if (l_count <= 0) return false;

  const int8_t f_orient = s.face_orientation()[fu];
  int32_t arc_id = 0;

  for (int32_t li = 0; li < l_count; ++li) {
    const std::size_t lu = static_cast<std::size_t>(l_begin + li);
    const int64_t c_begin = s.loop_coedge_offset()[lu];
    const int32_t c_count = s.loop_coedge_count()[lu];
    if (c_count <= 0) return false;

    std::vector<TrimArc2D> loop_arcs;
    loop_arcs.reserve(static_cast<std::size_t>(c_count));
    for (int32_t ci = 0; ci < c_count; ++ci) {
      const std::size_t cu = static_cast<std::size_t>(c_begin + ci);
      const int32_t uvc = s.coedge_uv_count()[cu];
      if (uvc < 2) return false;
      const int32_t e = s.coedge_edge()[cu];
      const int8_t sense = s.coedge_sense()[cu];
      const int32_t v_start = (sense > 0) ? s.edge_v0()[static_cast<std::size_t>(e)]
                                          : s.edge_v1()[static_cast<std::size_t>(e)];
      const int32_t v_end = (sense > 0) ? s.edge_v1()[static_cast<std::size_t>(e)]
                                        : s.edge_v0()[static_cast<std::size_t>(e)];
      const std::size_t uv_off = static_cast<std::size_t>(s.coedge_uv_offset()[cu]) * 2;
      const double* raw = s.coedge_uv_points().data() + uv_off;

      TrimArc2D arc;
      arc.source_arc_id = arc_id++;
      arc.start_vertex_id = v_start;
      arc.end_vertex_id = v_end;
      arc.loop_id = li;
      arc.uv_points.reserve(static_cast<std::size_t>(uvc));
      for (int32_t k = 0; k < uvc; ++k) {
        arc.uv_points.push_back({raw[static_cast<std::size_t>(k) * 2],
                                 raw[static_cast<std::size_t>(k) * 2 + 1]});
      }
      loop_arcs.push_back(std::move(arc));
    }

    if (f_orient < 0) {
      std::reverse(loop_arcs.begin(), loop_arcs.end());
      for (auto& arc : loop_arcs) {
        std::reverse(arc.uv_points.begin(), arc.uv_points.end());
        std::swap(arc.start_vertex_id, arc.end_vertex_id);
      }
    }
    for (auto& arc : loop_arcs) out_arcs.push_back(std::move(arc));
  }
  return !out_arcs.empty();
}

// Point-in-face (interior OR on boundary within tol) in normalized 2D UV loops.
bool point_in_or_on_face_2d(const double p[2], const FaceLoopPolys2D& face, double tol) noexcept {
  if (p[0] < face.uv_min[0] - tol || p[0] > face.uv_max[0] + tol ||
      p[1] < face.uv_min[1] - tol || p[1] > face.uv_max[1] + tol) {
    return false;
  }
  const double tol2 = tol * tol;
  int32_t winding = 0;
  for (const auto& loop : face.loops_uv) {
    const std::size_t n = loop.size();
    for (std::size_t i = 0; i < n; ++i) {
      const double* a = loop[i].data();
      const double* b = loop[(i + 1) % n].data();
      // Fast segment AABB reject before projection.
      if (p[0] >= std::min(a[0], b[0]) - tol && p[0] <= std::max(a[0], b[0]) + tol &&
          p[1] >= std::min(a[1], b[1]) - tol && p[1] <= std::max(a[1], b[1]) + tol) {
        const double abx = b[0] - a[0];
        const double aby = b[1] - a[1];
        const double len2 = abx * abx + aby * aby;
        double t = 0.0;
        if (len2 > 0.0) {
          t = std::clamp(((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / len2, 0.0, 1.0);
        }
        const double dx = p[0] - (a[0] + t * abx);
        const double dy = p[1] - (a[1] + t * aby);
        if (dx * dx + dy * dy <= tol2) return true;
      }
      // Inline Dan Sunday winding update to avoid a second pass over the loop!
      if (a[1] <= p[1]) {
        if (b[1] > p[1] && orient2d_filtered(a, b, p) > 0) ++winding;
      } else {
        if (b[1] <= p[1] && orient2d_filtered(a, b, p) < 0) --winding;
      }
    }
  }
  return winding > 0;
}

// Liang-Barsky 2D segment clip against [lo[0], hi[0]] x [lo[1], hi[1]].
bool clip_segment_to_box_2d(std::array<double, 2>& p0, std::array<double, 2>& p1,
                            const double lo[2], const double hi[2], double pad) noexcept {
  double t0 = 0.0;
  double t1 = 1.0;
  const double dx = p1[0] - p0[0];
  const double dy = p1[1] - p0[1];
  const double p[4] = {-dx, dx, -dy, dy};
  const double q[4] = {p0[0] - (lo[0] - pad), (hi[0] + pad) - p0[0], p0[1] - (lo[1] - pad),
                       (hi[1] + pad) - p0[1]};
  for (int i = 0; i < 4; ++i) {
    if (p[i] == 0.0) {
      if (q[i] < 0.0) return false;
    } else {
      const double r = q[i] / p[i];
      if (p[i] < 0.0) {
        if (r > t1) return false;
        if (r > t0) t0 = r;
      } else {
        if (r < t0) return false;
        if (r < t1) t1 = r;
      }
    }
  }
  if (t1 < t0) return false;
  const std::array<double, 2> a = {snap_tiny(p0[0] + t0 * dx), snap_tiny(p0[1] + t0 * dy)};
  const std::array<double, 2> b = {snap_tiny(p0[0] + t1 * dx), snap_tiny(p0[1] + t1 * dy)};
  p0 = a;
  p1 = b;
  return true;
}

// Clip a 3D line L(s) = line_origin + s * line_dir against a planar face into sorted
// disjoint closed parameter intervals [s_lo, s_hi] where L(s) lies inside or on face.
std::vector<std::pair<double, double>> clip_line_to_planar_face(const double line_origin[3],
                                                                const double line_dir[3],
                                                                const FaceLoopPolys2D& face,
                                                                double tol) {
  std::vector<std::pair<double, double>> intervals;
  const auto o2 = project_to_plane(face.frame, line_origin);
  const double d2[2] = {
      geometry::dot(line_dir, face.frame.u_axis),
      geometry::dot(line_dir, face.frame.v_axis),
  };
  const double d2_len = std::sqrt(d2[0] * d2[0] + d2[1] * d2[1]);
  if (!(d2_len > 0.0)) return intervals;
  const double du = d2[0] / d2_len;
  const double dv = d2[1] / d2_len;
  // Scale factor converting 2D arc-length along (du, dv) back to 3D parameter s.
  // Because line_dir lies in face's plane and (u, v) is orthonormal, d2_len == 1.0 up to ulps.
  const double inv_scale = 1.0 / d2_len;

  std::vector<double> events;
  events.reserve(16);
  for (const auto& loop : face.loops_uv) {
    const std::size_t n = loop.size();
    for (std::size_t i = 0; i < n; ++i) {
      const auto& a = loop[i];
      const auto& b = loop[(i + 1) % n];
      const double ax = a[0] - o2[0];
      const double ay = a[1] - o2[1];
      const double bx = b[0] - o2[0];
      const double by = b[1] - o2[1];
      // Signed perpendicular distance from line L2 to endpoints a, b.
      const double ha = du * ay - dv * ax;
      const double hb = du * by - dv * bx;
      const double sa = (du * ax + dv * ay) * inv_scale;
      const double sb = (du * bx + dv * by) * inv_scale;

      if (std::fabs(ha) <= tol) events.push_back(sa);
      if (std::fabs(hb) <= tol) events.push_back(sb);
      if ((ha < -tol && hb > tol) || (ha > tol && hb < -tol)) {
        const double t = ha / (ha - hb);
        events.push_back(sa + t * (sb - sa));
      } else if ((ha < 0.0 && hb > 0.0) || (ha > 0.0 && hb < 0.0)) {
        const double t = ha / (ha - hb);
        events.push_back(sa + t * (sb - sa));
      }
    }
  }

  if (events.size() < 2) return intervals;
  std::sort(events.begin(), events.end());

  // Deduplicate events within tol.
  std::vector<double> uniq;
  uniq.reserve(events.size());
  for (double s : events) {
    if (uniq.empty() || s - uniq.back() > tol) {
      uniq.push_back(s);
    }
  }
  if (uniq.size() < 2) return intervals;

  for (std::size_t k = 0; k + 1 < uniq.size(); ++k) {
    const double s_lo = uniq[k];
    const double s_hi = uniq[k + 1];
    if (s_hi - s_lo <= tol) continue;
    const double s_mid = 0.5 * (s_lo + s_hi);
    const double mid_uv[2] = {o2[0] + s_mid * d2[0], o2[1] + s_mid * d2[1]};
    if (point_in_or_on_face_2d(mid_uv, face, tol)) {
      if (!intervals.empty() && s_lo - intervals.back().second <= tol) {
        intervals.back().second = s_hi;
      } else {
        intervals.emplace_back(s_lo, s_hi);
      }
    }
  }
  return intervals;
}

// Exact analytic plane-plane intersection (coplanar overlap & transversal segments).
void intersect_planar_faces(const BrepSession& sa, const FaceLoopPolys2D& fa,
                            const BrepSession& sb, const FaceLoopPolys2D& fb, double tol,
                            FacePairSsiResult& out) {
  double dir[3];
  geometry::cross(fa.outward_normal, fb.outward_normal, dir);
  const double dir_len2 = geometry::dot(dir, dir);
  constexpr double kSinSqTol = 1e-20;  // |sin(angle)| <= 1e-10

  if (dir_len2 <= kSinSqTol) {
    // Parallel planes: check signed distance between supporting planes.
    const double ndot = geometry::dot(fa.outward_normal, fb.outward_normal);
    const bool same_dir = ndot > 0.0;
    const double gap = same_dir ? std::fabs(fa.outward_offset - fb.outward_offset)
                                : std::fabs(fa.outward_offset + fb.outward_offset);
    if (gap > tol) return;

    // Coplanar planes! Project B's boundary edges into A's UV space and A's into B's UV space
    // (clipped to target face's UV box) so overlapping coplanar faces split cleanly.
    bool any_overlap_2d = false;
    auto project_edges_onto = [&](const FaceLoopPolys2D& src_f, const FaceLoopPolys2D& dst_f,
                                  std::vector<std::vector<std::array<double, 2>>>& cuts_out) {
      for (const auto& loop : src_f.loops_uv) {
        const std::size_t n = loop.size();
        for (std::size_t i = 0; i < n; ++i) {
          const auto p0_3d = unproject_from_plane(src_f.frame, loop[i][0], loop[i][1]);
          const auto p1_3d =
              unproject_from_plane(src_f.frame, loop[(i + 1) % n][0], loop[(i + 1) % n][1]);
          auto u0 = project_to_plane(dst_f.frame, p0_3d.data());
          auto u1 = project_to_plane(dst_f.frame, p1_3d.data());
          if (!clip_segment_to_box_2d(u0, u1, dst_f.uv_min, dst_f.uv_max, tol * 4.0)) continue;
          const double dx = u1[0] - u0[0];
          const double dy = u1[1] - u0[1];
          if (dx * dx + dy * dy <= tol * tol) continue;
          any_overlap_2d = true;
          cuts_out.push_back({u0, u1});
        }
      }
    };

    (void)sa;
    (void)sb;
    project_edges_onto(fb, fa, out.extra_cuts_a);
    project_edges_onto(fa, fb, out.extra_cuts_b);

    // Also test if one face lies strictly inside the other without edge crossings.
    if (!any_overlap_2d && !fa.loops_uv.empty() && !fb.loops_uv.empty() &&
        !fa.loops_uv[0].empty() && !fb.loops_uv[0].empty()) {
      const auto pa3 = unproject_from_plane(fa.frame, fa.loops_uv[0][0][0], fa.loops_uv[0][0][1]);
      const auto pb3 = unproject_from_plane(fb.frame, fb.loops_uv[0][0][0], fb.loops_uv[0][0][1]);
      const auto a_in_b = project_to_plane(fb.frame, pa3.data());
      const auto b_in_a = project_to_plane(fa.frame, pb3.data());
      if (point_in_or_on_face_2d(a_in_b.data(), fb, tol) ||
          point_in_or_on_face_2d(b_in_a.data(), fa, tol)) {
        any_overlap_2d = true;
      }
    }

    if (any_overlap_2d) {
      out.coincident = true;
      out.coincident_normal_sign = same_dir ? static_cast<int8_t>(1) : static_cast<int8_t>(-1);
    }
    return;
  }

  // Transversal planes: exact intersection line L(s) = P_L + s * D.
  const double dir_len = std::sqrt(dir_len2);
  const double line_dir[3] = {dir[0] / dir_len, dir[1] / dir_len, dir[2] / dir_len};
  const double c = geometry::dot(fa.outward_normal, fb.outward_normal);
  const double alpha = (fa.outward_offset - fb.outward_offset * c) / dir_len2;
  const double beta = (fb.outward_offset - fa.outward_offset * c) / dir_len2;
  const double line_origin[3] = {
      alpha * fa.outward_normal[0] + beta * fb.outward_normal[0],
      alpha * fa.outward_normal[1] + beta * fb.outward_normal[1],
      alpha * fa.outward_normal[2] + beta * fb.outward_normal[2],
  };

  const auto iv_a = clip_line_to_planar_face(line_origin, line_dir, fa, tol);
  if (iv_a.empty()) return;
  const auto iv_b = clip_line_to_planar_face(line_origin, line_dir, fb, tol);
  if (iv_b.empty()) return;

  // Intersect sorted 1D interval lists.
  std::size_t ia = 0;
  std::size_t ib = 0;
  while (ia < iv_a.size() && ib < iv_b.size()) {
    const double lo = std::max(iv_a[ia].first, iv_b[ib].first);
    const double hi = std::min(iv_a[ia].second, iv_b[ib].second);
    if (hi - lo > tol) {
      SsiSegment seg;
      for (int k = 0; k < 3; ++k) {
        seg.p0[static_cast<std::size_t>(k)] = snap_tiny(line_origin[k] + lo * line_dir[k]);
        seg.p1[static_cast<std::size_t>(k)] = snap_tiny(line_origin[k] + hi * line_dir[k]);
      }
      seg.uv_a = {project_to_plane(fa.frame, seg.p0.data()),
                  project_to_plane(fa.frame, seg.p1.data())};
      seg.uv_b = {project_to_plane(fb.frame, seg.p0.data()),
                  project_to_plane(fb.frame, seg.p1.data())};
      out.segments.push_back(std::move(seg));
    }
    if (iv_a[ia].second < iv_b[ib].second) {
      ++ia;
    } else {
      ++ib;
    }
  }
}

struct SubCellCandidate {
  int8_t operand = 0;  // 0 = A, 1 = B
  int32_t source_face_id = -1;
  int32_t subcell_idx = 0;
  int32_t surface_node = -1;
  int8_t orientation = 1;
  bool is_planar = true;
  PlaneFrame frame{};
  double outward_normal[3] = {0.0, 0.0, 1.0};
  double periods[2] = {0.0, 0.0};
  double interior_3d[3] = {0.0, 0.0, 0.0};
  // Loops in 3D outward orientation (outer first, then holes).
  std::vector<std::vector<std::array<double, 3>>> loops_3d;
  std::vector<std::vector<std::array<double, 2>>> loops_uv;
  CellLocation location = CellLocation::kOutside;
};

struct SelectionDecision {
  bool keep = false;
  bool flip = false;
  bool double_sided = false;
};

SelectionDecision evaluate_boolean_truth_table(BooleanOp op, int8_t operand,
                                               CellLocation loc) noexcept {
  switch (op) {
    case BooleanOp::kUnion:
      if (operand == 0) {
        if (loc == CellLocation::kOutside || loc == CellLocation::kCoincidentSame) {
          return {true, false, false};
        }
        return {false, false, false};
      }
      return {loc == CellLocation::kOutside, false, false};

    case BooleanOp::kIntersection:
      if (operand == 0) {
        if (loc == CellLocation::kInside || loc == CellLocation::kCoincidentSame) {
          return {true, false, false};
        }
        return {false, false, false};
      }
      return {loc == CellLocation::kInside, false, false};

    case BooleanOp::kDifference:
      if (operand == 0) {
        if (loc == CellLocation::kOutside || loc == CellLocation::kCoincidentOpposite) {
          return {true, false, false};
        }
        return {false, false, false};
      }
      // B inside A becomes reversed cavity/carved wall of A \ B.
      return {loc == CellLocation::kInside, true, false};

    case BooleanOp::kPartition:
      if (operand == 0) {
        if (loc == CellLocation::kOutside || loc == CellLocation::kCoincidentSame) {
          return {true, false, false};
        }
        // Inside B or coincident-opposite: separates two adjacent partition cells.
        return {true, false, true};
      }
      if (loc == CellLocation::kOutside) return {true, false, false};
      if (loc == CellLocation::kInside) return {true, false, true};
      // Coincident faces already owned by A.
      return {false, false, false};
  }
  return {false, false, false};
}

// Canonicalize a single operand copy (used when the other operand is empty).
bool copy_operand_into_result(const BrepSession& src, int8_t operand_id, int32_t parallelism,
                              BooleanResult& out) {
  out.session = src;
  if (out.session.commit() != PHX_MC_OK) return false;
  const int32_t fc = out.session.face_count();
  out.face_lineage.resize(static_cast<std::size_t>(fc));
  for (int32_t f = 0; f < fc; ++f) {
    out.face_lineage[static_cast<std::size_t>(f)] = {operand_id, f};
  }
  (void)parallelism;
  return true;
}

}  // namespace

BooleanResult boolean_brep_sessions(const BrepSession& a, const BrepSession& b, BooleanOp op,
                                    const BooleanOptions& options) {
  GradualNearestScope fp_scope;
  BooleanResult result;

  if (options.parallelism < 1 || !std::isfinite(options.tolerance) || options.tolerance < 0.0) {
    result.status = BooleanStatus::kInvalidInput;
    return result;
  }
  const int32_t parallelism = options.parallelism;
  const uint32_t workers = static_cast<uint32_t>(parallelism);
  const double tol = options.tolerance;

  const bool a_empty = (a.face_count() == 0);
  const bool b_empty = (b.face_count() == 0);
  if (a_empty && b_empty) {
    if (result.session.commit() != PHX_MC_OK) {
      result.status = BooleanStatus::kUnresolved;
      return result;
    }
    result.status = BooleanStatus::kOk;
    return result;
  }
  if (a_empty) {
    if (op == BooleanOp::kUnion || op == BooleanOp::kPartition) {
      if (!copy_operand_into_result(b, 1, parallelism, result)) {
        result.status = BooleanStatus::kUnresolved;
        return result;
      }
    } else if (result.session.commit() != PHX_MC_OK) {
      result.status = BooleanStatus::kUnresolved;
      return result;
    }
    result.status = BooleanStatus::kOk;
    return result;
  }
  if (b_empty) {
    if (op == BooleanOp::kUnion || op == BooleanOp::kDifference || op == BooleanOp::kPartition) {
      if (!copy_operand_into_result(a, 0, parallelism, result)) {
        result.status = BooleanStatus::kUnresolved;
        return result;
      }
    } else if (result.session.commit() != PHX_MC_OK) {
      result.status = BooleanStatus::kUnresolved;
      return result;
    }
    result.status = BooleanStatus::kOk;
    return result;
  }

  // Bind optional owned CAD geometry for both operands once.
  ExportedCadModel cad_storage_a;
  cad::CadGeometry cad_geom_a;
  const bool has_cad_a = bind_operand_cad_geometry(a, cad_storage_a, cad_geom_a);
  ExportedCadModel cad_storage_b;
  cad::CadGeometry cad_geom_b;
  const bool has_cad_b = bind_operand_cad_geometry(b, cad_storage_b, cad_geom_b);

  // Extract planar face metadata and non-planar boundary trim arcs for both operands once.
  const int32_t fa_count = a.face_count();
  const int32_t fb_count = b.face_count();
  std::vector<FaceLoopPolys2D> faces_a(static_cast<std::size_t>(fa_count));
  std::vector<FaceLoopPolys2D> faces_b(static_cast<std::size_t>(fb_count));
  std::vector<uint8_t> planar_a(static_cast<std::size_t>(fa_count), 0);
  std::vector<uint8_t> planar_b(static_cast<std::size_t>(fb_count), 0);
  std::vector<std::vector<TrimArc2D>> curved_arcs_a(static_cast<std::size_t>(fa_count));
  std::vector<std::vector<TrimArc2D>> curved_arcs_b(static_cast<std::size_t>(fb_count));

  for (int32_t f = 0; f < fa_count; ++f) {
    const std::size_t fu = static_cast<std::size_t>(f);
    if (a.face_is_planar()[fu] != 0) {
      planar_a[fu] =
          extract_planar_face_data(a, f, has_cad_a ? &cad_geom_a : nullptr, faces_a[fu]) ? 1u : 0u;
    } else {
      faces_a[fu].orientation = a.face_orientation()[fu];
      extract_curved_face_boundary_arcs(a, f, curved_arcs_a[fu]);
    }
  }
  for (int32_t f = 0; f < fb_count; ++f) {
    const std::size_t fu = static_cast<std::size_t>(f);
    if (b.face_is_planar()[fu] != 0) {
      planar_b[fu] =
          extract_planar_face_data(b, f, has_cad_b ? &cad_geom_b : nullptr, faces_b[fu]) ? 1u : 0u;
    } else {
      faces_b[fu].orientation = b.face_orientation()[fu];
      extract_curved_face_boundary_arcs(b, f, curved_arcs_b[fu]);
    }
  }

  // ------------------------------------------------------------------
  // Stage 1: BVH O(N log N) broad-phase face-pair discovery between A and B.
  // ------------------------------------------------------------------
  const std::vector<FacePair> pairs = a.broad_phase_face_pairs(b, parallelism, tol);
  result.broad_phase_pairs = static_cast<int64_t>(pairs.size());

  // ------------------------------------------------------------------
  // Stage 2: Parallel deterministic face-pair SSI.
  // ------------------------------------------------------------------
  struct CutPoly2D {
    int32_t partner_face = -1;
    std::vector<std::array<double, 2>> uv;
  };
  std::vector<std::vector<CutPoly2D>> cuts_a(static_cast<std::size_t>(fa_count));
  std::vector<std::vector<CutPoly2D>> cuts_b(static_cast<std::size_t>(fb_count));

  if (!pairs.empty()) {
    struct PairHit {
      int32_t fa = -1;
      int32_t fb = -1;
      FacePairSsiResult ssi;
    };
    const std::size_t chunk_size = 32;
    const std::size_t num_chunks = (pairs.size() + chunk_size - 1) / chunk_size;
    std::vector<std::vector<PairHit>> chunk_hits(num_chunks);
    std::vector<int32_t> chunk_status(num_chunks, PHX_MC_OK);

    ParallelRequest req{chunk_size, workers};
    const int32_t pf_rc =
        parallel_for(pairs.size(), req, [&](std::size_t begin, std::size_t end, ChunkContext& ctx) {
          GradualNearestScope worker_fp;
          if (!worker_fp.established()) {
            chunk_status[ctx.chunk_index] = PHX_MC_INTERNAL_ERROR;
            return;
          }
          auto& local_hits = chunk_hits[ctx.chunk_index];
          for (std::size_t i = begin; i < end; ++i) {
            const FacePair& p = pairs[i];
            FacePairSsiResult ssi;
            if (planar_a[static_cast<std::size_t>(p.a)] != 0 &&
                planar_b[static_cast<std::size_t>(p.b)] != 0) {
              intersect_planar_faces(a, faces_a[static_cast<std::size_t>(p.a)], b,
                                     faces_b[static_cast<std::size_t>(p.b)], tol, ssi);
            } else if (options.curved_ssi != nullptr) {
              if (!options.curved_ssi(a, p.a, b, p.b, ssi)) {
                chunk_status[ctx.chunk_index] = PHX_MC_UNRESOLVED;
                return;
              }
            } else {
              chunk_status[ctx.chunk_index] = PHX_MC_UNRESOLVED;
              return;
            }
            if (ssi.coincident || !ssi.segments.empty() || !ssi.extra_cuts_a.empty() ||
                !ssi.extra_cuts_b.empty()) {
              local_hits.push_back({p.a, p.b, std::move(ssi)});
            }
          }
        });

    if (pf_rc != PHX_MC_OK) {
      result.status = BooleanStatus::kUnresolved;
      return result;
    }
    for (int32_t st : chunk_status) {
      if (st != PHX_MC_OK) {
        result.status = BooleanStatus::kUnresolved;
        return result;
      }
    }

    // Deterministic chunk-ordered merge: pairs is sorted by (a, b), so both cuts_a and cuts_b
    // receive cuts in deterministic canonical order regardless of parallelism!
    int64_t hit_count = 0;
    for (std::size_t c = 0; c < num_chunks; ++c) {
      for (auto& h : chunk_hits[c]) {
        ++hit_count;
        auto& ca = cuts_a[static_cast<std::size_t>(h.fa)];
        auto& cb = cuts_b[static_cast<std::size_t>(h.fb)];
        for (auto& seg : h.ssi.segments) {
          if (seg.uv_a.size() >= 2) ca.push_back({h.fb, std::move(seg.uv_a)});
          if (seg.uv_b.size() >= 2) cb.push_back({h.fa, std::move(seg.uv_b)});
        }
        for (auto& cut : h.ssi.extra_cuts_a) {
          if (cut.size() >= 2) ca.push_back({h.fb, std::move(cut)});
        }
        for (auto& cut : h.ssi.extra_cuts_b) {
          if (cut.size() >= 2) cb.push_back({h.fa, std::move(cut)});
        }
      }
    }
    result.intersected_pairs = hit_count;
  }

  // Enforce closed solid operands before classification (refuse open/zero-solid operands
  // instead of silently classifying all partner cells as kOutside).
  if (!is_closed_solid_operand(a) || !is_closed_solid_operand(b)) {
    result.status = BooleanStatus::kNonClosedOperand;
    return result;
  }

  // Refuse planar faces with unsupported curved trims that lacked UV boundaries.
  for (int32_t f = 0; f < fa_count; ++f) {
    if (a.face_is_planar()[static_cast<std::size_t>(f)] != 0 &&
        planar_a[static_cast<std::size_t>(f)] == 0) {
      result.status = BooleanStatus::kUnresolved;
      return result;
    }
  }
  for (int32_t f = 0; f < fb_count; ++f) {
    if (b.face_is_planar()[static_cast<std::size_t>(f)] != 0 &&
        planar_b[static_cast<std::size_t>(f)] == 0) {
      result.status = BooleanStatus::kUnresolved;
      return result;
    }
  }

  // ------------------------------------------------------------------
  // Stage 3: Parallel per-face 2D UV Trim Arrangement (touched faces only!).
  // ------------------------------------------------------------------
  struct ArrangeJob {
    int8_t operand = 0;
    int32_t face_id = -1;
  };
  std::vector<ArrangeJob> jobs;
  std::vector<int32_t> job_index_a(static_cast<std::size_t>(fa_count), -1);
  std::vector<int32_t> job_index_b(static_cast<std::size_t>(fb_count), -1);

  for (int32_t f = 0; f < fa_count; ++f) {
    if (!cuts_a[static_cast<std::size_t>(f)].empty()) {
      job_index_a[static_cast<std::size_t>(f)] = static_cast<int32_t>(jobs.size());
      jobs.push_back({0, f});
      ++result.touched_faces_a;
    }
  }
  for (int32_t f = 0; f < fb_count; ++f) {
    if (!cuts_b[static_cast<std::size_t>(f)].empty()) {
      job_index_b[static_cast<std::size_t>(f)] = static_cast<int32_t>(jobs.size());
      jobs.push_back({1, f});
      ++result.touched_faces_b;
    }
  }

  std::vector<TrimArrangeResult> arranged(jobs.size());
  if (!jobs.empty()) {
    const double uv_snap = std::max(tol, 1e-11);
    std::vector<uint8_t> missing_boundary(jobs.size(), 0);
    ParallelRequest req{1, workers};
    const int32_t pf_rc =
        parallel_for(jobs.size(), req, [&](std::size_t begin, std::size_t end, ChunkContext&) {
          GradualNearestScope worker_fp;
          for (std::size_t ji = begin; ji < end; ++ji) {
            const ArrangeJob& job = jobs[ji];
            const BrepSession& src = (job.operand == 0) ? a : b;
            const std::size_t fu = static_cast<std::size_t>(job.face_id);
            const bool is_planar_face = (src.face_is_planar()[fu] != 0);
            const auto& cuts = (job.operand == 0) ? cuts_a[fu] : cuts_b[fu];

            TrimArrangeInput tin;
            tin.snap_tolerance = uv_snap;
            tin.periods[0] = src.face_periods()[fu * 2 + 0];
            tin.periods[1] = src.face_periods()[fu * 2 + 1];

            if (is_planar_face) {
              const FaceLoopPolys2D& fdata = (job.operand == 0) ? faces_a[fu] : faces_b[fu];
              int32_t arc_id = 0;
              for (std::size_t li = 0; li < fdata.loops_uv.size(); ++li) {
                const auto& loop_uv = fdata.loops_uv[li];
                const auto& loop_v = fdata.loops_vids[li];
                const std::size_t n = loop_uv.size();
                for (std::size_t i = 0; i < n; ++i) {
                  const std::size_t nxt = (i + 1) % n;
                  TrimArc2D arc;
                  arc.source_arc_id = arc_id++;
                  arc.start_vertex_id = loop_v[i];
                  arc.end_vertex_id = loop_v[nxt];
                  arc.loop_id = static_cast<int32_t>(li);
                  arc.uv_points = {loop_uv[i], loop_uv[nxt]};
                  tin.boundary_arcs.push_back(std::move(arc));
                }
              }
            } else {
              const auto& carcs = (job.operand == 0) ? curved_arcs_a[fu] : curved_arcs_b[fu];
              if (carcs.empty()) {
                missing_boundary[ji] = 1;
                continue;
              }
              tin.boundary_arcs = carcs;
            }

            // Populate incoming intersection p-curve cuts.
            for (const auto& cut : cuts) {
              TrimArc2D arc;
              arc.source_arc_id = -1 - cut.partner_face;
              arc.uv_points = cut.uv;
              tin.intersection_arcs.push_back(std::move(arc));
            }

            arranged[ji] = TrimArrangement2D::arrange(tin);
          }
        });

    if (pf_rc != PHX_MC_OK) {
      result.status = BooleanStatus::kUnresolved;
      return result;
    }
    for (std::size_t ji = 0; ji < jobs.size(); ++ji) {
      if (missing_boundary[ji] != 0) {
        result.status = BooleanStatus::kUnresolved;
        return result;
      }
      if (arranged[ji].status != TrimArrangeStatus::kOk) {
        result.status = BooleanStatus::kTrimArrangeFailed;
        return result;
      }
    }
  }

  // ------------------------------------------------------------------
  // Stage 4: Collect sub-cells (O(1) passthrough for untouched faces) &
  //          parallel deterministic classification against partner solid.
  // ------------------------------------------------------------------
  std::vector<SubCellCandidate> candidates;
  candidates.reserve(static_cast<std::size_t>(fa_count + fb_count) * 2);

  bool candidate_lift_failed = false;
  auto append_operand_candidates = [&](int8_t operand_id, const BrepSession& src,
                                       const cad::CadGeometry* src_cad,
                                       const std::vector<FaceLoopPolys2D>& fdatas,
                                       const std::vector<std::vector<TrimArc2D>>& carcs_bank,
                                       const std::vector<int32_t>& jindices) {
    cad::EvaluationWorkspace cad_ws;
    const int32_t fcount = src.face_count();
    for (int32_t f = 0; f < fcount; ++f) {
      const std::size_t fu = static_cast<std::size_t>(f);
      const FaceLoopPolys2D& fdata = fdatas[fu];
      const int32_t ji = jindices[fu];
      const bool is_planar_face = (src.face_is_planar()[fu] != 0);
      const int32_t snode = src.face_surface_node()[fu];
      const double* per = &src.face_periods()[fu * 2];
      const double* dom = &src.face_uv_domain()[fu * 4];
      const bool can_eval_cad =
          src_cad != nullptr && snode >= 0 && snode < src.cad_nodes().node_count() &&
          src_cad->node(snode).inputs == 2 && src_cad->node(snode).outputs == 3;

      if (ji < 0) {
        // Untouched face passthrough.
        SubCellCandidate cand;
        cand.operand = operand_id;
        cand.source_face_id = f;
        cand.subcell_idx = 0;
        cand.surface_node = snode;
        cand.orientation = src.face_orientation()[fu];
        cand.is_planar = is_planar_face;
        cand.frame = fdata.frame;
        cand.periods[0] = per[0];
        cand.periods[1] = per[1];
        if (!src.face_interior_sample(f, cand.interior_3d)) {
          if (!is_planar_face) {
            candidate_lift_failed = true;
            return;
          }
          continue;
        }
        if (is_planar_face) {
          cand.outward_normal[0] = fdata.outward_normal[0];
          cand.outward_normal[1] = fdata.outward_normal[1];
          cand.outward_normal[2] = fdata.outward_normal[2];
          cand.loops_3d.reserve(fdata.loops_uv.size());
          cand.loops_uv.reserve(fdata.loops_uv.size());
          for (const auto& uv_norm : fdata.loops_uv) {
            std::vector<std::array<double, 3>> l3;
            std::vector<std::array<double, 2>> l2 = uv_norm;
            if (cand.orientation < 0) std::reverse(l2.begin(), l2.end());
            l3.reserve(l2.size());
            for (const auto& uv : l2) l3.push_back(unproject_from_plane(cand.frame, uv[0], uv[1]));
            cand.loops_3d.push_back(std::move(l3));
            cand.loops_uv.push_back(std::move(l2));
          }
        } else {
          if (!face_fallback_outward_normal(src, f, cand.outward_normal)) {
            cand.outward_normal[0] = 0.0;
            cand.outward_normal[1] = 0.0;
            cand.outward_normal[2] = 0.0;
          }
          const int64_t l_begin = src.face_loop_offset()[fu];
          const int32_t l_count = src.face_loop_count()[fu];
          cand.loops_3d.reserve(static_cast<std::size_t>(l_count));
          cand.loops_uv.reserve(static_cast<std::size_t>(l_count));
          for (int pass = 0; pass < 2; ++pass) {
            for (int32_t li = 0; li < l_count; ++li) {
              const std::size_t lu = static_cast<std::size_t>(l_begin + li);
              const bool is_outer = (src.loop_is_outer()[lu] != 0);
              if ((pass == 0) != is_outer) continue;
              const int64_t c_begin = src.loop_coedge_offset()[lu];
              const int32_t c_count = src.loop_coedge_count()[lu];
              if (c_count <= 0) continue;

              std::vector<std::array<double, 3>> l3;
              std::vector<std::array<double, 2>> l2;
              if (can_eval_cad && !carcs_bank[fu].empty()) {
                for (int32_t ci = 0; ci < c_count; ++ci) {
                  const std::size_t cu = static_cast<std::size_t>(c_begin + ci);
                  const int32_t uvc = src.coedge_uv_count()[cu];
                  const std::size_t uv_off = static_cast<std::size_t>(src.coedge_uv_offset()[cu]) * 2;
                  const double* raw = src.coedge_uv_points().data() + uv_off;
                  for (int32_t k = 0; k < uvc - 1; ++k) {
                    const std::array<double, 2> uv = {raw[static_cast<std::size_t>(k) * 2],
                                                      raw[static_cast<std::size_t>(k) * 2 + 1]};
                    double jet[3];
                    if (!eval_surface_jet_periodic(*src_cad, snode, per, dom, uv.data(), 0, jet,
                                                   cad_ws)) {
                      candidate_lift_failed = true;
                      return;
                    }
                    l2.push_back(uv);
                    l3.push_back({clean_zero(jet[0]), clean_zero(jet[1]), clean_zero(jet[2])});
                  }
                }
              } else if (c_count >= 3) {
                for (int32_t ci = 0; ci < c_count; ++ci) {
                  const std::size_t cu = static_cast<std::size_t>(c_begin + ci);
                  const int32_t e = src.coedge_edge()[cu];
                  const int8_t sense = src.coedge_sense()[cu];
                  const int32_t v = (sense > 0) ? src.edge_v0()[static_cast<std::size_t>(e)]
                                                : src.edge_v1()[static_cast<std::size_t>(e)];
                  const double* p = src.vertex_point(v);
                  l3.push_back({p[0], p[1], p[2]});
                  if (src.coedge_uv_count()[cu] > 0) {
                    const std::size_t uv_off =
                        static_cast<std::size_t>(src.coedge_uv_offset()[cu]) * 2;
                    l2.push_back({src.coedge_uv_points()[uv_off],
                                  src.coedge_uv_points()[uv_off + 1]});
                  } else {
                    l2.push_back({p[0], p[1]});
                  }
                }
              }
              if (l3.size() >= 3) {
                cand.loops_3d.push_back(std::move(l3));
                cand.loops_uv.push_back(std::move(l2));
              }
            }
          }
        }
        if (!cand.loops_3d.empty()) candidates.push_back(std::move(cand));
      } else {
        const TrimArrangeResult& ar = arranged[static_cast<std::size_t>(ji)];
        if (!is_planar_face && !can_eval_cad) {
          candidate_lift_failed = true;
          return;
        }
        for (std::size_t ci = 0; ci < ar.cells.size(); ++ci) {
          const ArrangedCell2D& cell = ar.cells[ci];
          SubCellCandidate cand;
          cand.operand = operand_id;
          cand.source_face_id = f;
          cand.subcell_idx = static_cast<int32_t>(ci);
          cand.surface_node = snode;
          cand.orientation = src.face_orientation()[fu];
          cand.is_planar = is_planar_face;
          cand.frame = fdata.frame;
          cand.periods[0] = per[0];
          cand.periods[1] = per[1];

          if (is_planar_face) {
            cand.outward_normal[0] = fdata.outward_normal[0];
            cand.outward_normal[1] = fdata.outward_normal[1];
            cand.outward_normal[2] = fdata.outward_normal[2];
            const auto sample3 =
                unproject_from_plane(cand.frame, cell.interior_point[0], cell.interior_point[1]);
            cand.interior_3d[0] = sample3[0];
            cand.interior_3d[1] = sample3[1];
            cand.interior_3d[2] = sample3[2];
          } else {
            if (!eval_curved_point_and_normal(*src_cad, snode, cand.orientation, per, dom,
                                              cell.interior_point.data(), cand.interior_3d,
                                              cand.outward_normal, cad_ws)) {
              candidate_lift_failed = true;
              return;
            }
          }

          auto convert_loop = [&](const ArrangedLoop2D& aloop) -> bool {
            std::vector<std::array<double, 3>> l3;
            std::vector<std::array<double, 2>> l2;
            l3.reserve(aloop.edges.size());
            l2.reserve(aloop.edges.size());
            for (const auto& he : aloop.edges) {
              const auto& uv = ar.vertices[static_cast<std::size_t>(he.v0)];
              l2.push_back(uv);
              if (is_planar_face) {
                l3.push_back(unproject_from_plane(cand.frame, uv[0], uv[1]));
              } else {
                double jet[3];
                if (!eval_surface_jet_periodic(*src_cad, snode, per, dom, uv.data(), 0, jet,
                                               cad_ws)) {
                  return false;
                }
                l3.push_back({clean_zero(jet[0]), clean_zero(jet[1]), clean_zero(jet[2])});
              }
            }
            // Restore 3D outward orientation when original face_orientation == -1.
            if (cand.orientation < 0) {
              std::reverse(l3.begin(), l3.end());
              std::reverse(l2.begin(), l2.end());
            }
            cand.loops_3d.push_back(std::move(l3));
            cand.loops_uv.push_back(std::move(l2));
            return true;
          };

          if (!convert_loop(cell.outer_loop)) {
            candidate_lift_failed = true;
            return;
          }
          for (const auto& hl : cell.hole_loops) {
            if (!convert_loop(hl)) {
              candidate_lift_failed = true;
              return;
            }
          }
          candidates.push_back(std::move(cand));
        }
      }
    }
  };

  append_operand_candidates(0, a, has_cad_a ? &cad_geom_a : nullptr, faces_a, curved_arcs_a,
                            job_index_a);
  if (!candidate_lift_failed) {
    append_operand_candidates(1, b, has_cad_b ? &cad_geom_b : nullptr, faces_b, curved_arcs_b,
                              job_index_b);
  }
  if (candidate_lift_failed) {
    result.status = BooleanStatus::kUnresolved;
    return result;
  }

  if (!candidates.empty()) {
    ParallelRequest req{32, workers};
    const int32_t pf_rc =
        parallel_for(candidates.size(), req, [&](std::size_t begin, std::size_t end, ChunkContext&) {
          GradualNearestScope worker_fp;
          for (std::size_t i = begin; i < end; ++i) {
            SubCellCandidate& cand = candidates[i];
            const BrepSession& partner = (cand.operand == 0) ? b : a;
            // Require near-parallel normal (> 0.999 cosine) for planar faces to classify as
            // coincident boundary, avoiding false boundary hits near perpendicular sliver edges.
            const double* req_norm = cand.is_planar ? cand.outward_normal : nullptr;
            const PointLocationResult loc =
                partner.locate_single_point(cand.interior_3d, tol, req_norm, 0.999);
            if (loc.status == PointSolidStatus::kUnresolved) {
              cand.location = CellLocation::kUnresolved;
            } else if (loc.status == PointSolidStatus::kOnBoundary) {
              double pn[3] = {0.0, 0.0, 0.0};
              if (!face_fallback_outward_normal(partner, loc.face_id, pn)) {
                cand.location = CellLocation::kUnresolved;
              } else {
                const double d = geometry::dot(cand.outward_normal, pn);
                cand.location =
                    (d >= 0.0) ? CellLocation::kCoincidentSame : CellLocation::kCoincidentOpposite;
              }
            } else if (loc.status == PointSolidStatus::kInside) {
              cand.location = CellLocation::kInside;
            } else {
              cand.location = CellLocation::kOutside;
            }
          }
        });
    if (pf_rc != PHX_MC_OK) {
      result.status = BooleanStatus::kUnresolved;
      return result;
    }
    for (const auto& cand : candidates) {
      if (cand.location == CellLocation::kUnresolved) {
        result.status = BooleanStatus::kUnresolved;
        return result;
      }
    }
  }

  // ------------------------------------------------------------------
  // Stage 5: Truth-table selection, deterministic 3D vertex welding,
  //          shared-edge sewing (+ T-junction imprinting), radial shell
  //          reconstruction, and canonical output assembly.
  // ------------------------------------------------------------------
  struct KeptFace {
    int8_t operand = 0;
    int32_t source_face_id = -1;
    int32_t surface_node = -1;
    int8_t orientation = 1;
    bool is_planar = true;
    bool double_sided = false;
    PlaneFrame frame{};
    double periods[2] = {0.0, 0.0};
    std::vector<std::vector<int32_t>> loops_vids;
    std::vector<std::vector<std::array<double, 2>>> loops_uv;
  };

  struct RawPoint3 {
    std::array<double, 3> p{};
  };

  std::vector<KeptFace> kept;
  std::vector<RawPoint3> raw_pts;
  kept.reserve(candidates.size());

  // First pass: apply truth table and collect raw 3D vertex occurrences alongside UV vertices.
  std::vector<std::vector<std::vector<int32_t>>> kept_raw_loops;
  std::vector<std::vector<std::vector<std::array<double, 2>>>> kept_raw_uvs;
  const int32_t b_node_shift = a.cad_nodes().node_count();
  for (auto& cand : candidates) {
    const SelectionDecision dec = evaluate_boolean_truth_table(op, cand.operand, cand.location);
    if (!dec.keep) continue;

    KeptFace kf;
    kf.operand = cand.operand;
    kf.source_face_id = cand.source_face_id;
    kf.surface_node = (cand.surface_node >= 0 && cand.operand == 1)
                          ? (cand.surface_node + b_node_shift)
                          : cand.surface_node;
    kf.orientation = dec.flip ? static_cast<int8_t>(-cand.orientation) : cand.orientation;
    kf.is_planar = cand.is_planar;
    kf.double_sided = dec.double_sided;
    kf.frame = cand.frame;
    kf.periods[0] = cand.periods[0];
    kf.periods[1] = cand.periods[1];

    std::vector<std::vector<int32_t>> raw_loops;
    std::vector<std::vector<std::array<double, 2>>> raw_uv_loops;
    raw_loops.reserve(cand.loops_3d.size());
    raw_uv_loops.reserve(cand.loops_uv.size());
    for (std::size_t li = 0; li < cand.loops_3d.size(); ++li) {
      auto& loop3 = cand.loops_3d[li];
      auto& loop2 = cand.loops_uv[li];
      if (dec.flip) {
        std::reverse(loop3.begin(), loop3.end());
        std::reverse(loop2.begin(), loop2.end());
      }
      std::vector<int32_t> rids;
      rids.reserve(loop3.size());
      for (const auto& pt : loop3) {
        rids.push_back(static_cast<int32_t>(raw_pts.size()));
        raw_pts.push_back({{snap_tiny(pt[0]), snap_tiny(pt[1]), snap_tiny(pt[2])}});
      }
      raw_loops.push_back(std::move(rids));
      raw_uv_loops.push_back(std::move(loop2));
    }
    kept.push_back(std::move(kf));
    kept_raw_loops.push_back(std::move(raw_loops));
    kept_raw_uvs.push_back(std::move(raw_uv_loops));
  }

  if (kept.empty()) {
    if (result.session.commit() != PHX_MC_OK) {
      result.status = BooleanStatus::kUnresolved;
      return result;
    }
    result.status = BooleanStatus::kOk;
    return result;
  }

  // Deterministic 3D vertex welding within `tol`:
  // Step 1: exact-coordinate sort collapses duplicate corner occurrences in O(N log N).
  const std::size_t nraw = raw_pts.size();
  std::vector<int32_t> raw_order(nraw);
  std::iota(raw_order.begin(), raw_order.end(), 0);
  auto lex_less3 = [&](int32_t i, int32_t j) -> bool {
    const auto& pa = raw_pts[static_cast<std::size_t>(i)].p;
    const auto& pb = raw_pts[static_cast<std::size_t>(j)].p;
    if (pa[0] != pb[0]) return pa[0] < pb[0];
    if (pa[1] != pb[1]) return pa[1] < pb[1];
    if (pa[2] != pb[2]) return pa[2] < pb[2];
    return i < j;
  };
  std::sort(raw_order.begin(), raw_order.end(), lex_less3);

  std::vector<std::array<double, 3>> uniq_pts;
  uniq_pts.reserve(nraw / 2 + 16);
  std::vector<int32_t> raw_to_uniq(nraw, -1);
  for (std::size_t k = 0; k < nraw; ++k) {
    const int32_t idx = raw_order[k];
    const auto& pt = raw_pts[static_cast<std::size_t>(idx)].p;
    if (uniq_pts.empty() || uniq_pts.back() != pt) {
      uniq_pts.push_back(pt);
    }
    raw_to_uniq[static_cast<std::size_t>(idx)] = static_cast<int32_t>(uniq_pts.size() - 1);
  }

  // Step 2: tolerance welding on the deduplicated coordinates via FlatBvh3D + union-find.
  const std::size_t nuniq = uniq_pts.size();
  std::vector<double> pt_coords(nuniq * 3);
  for (std::size_t i = 0; i < nuniq; ++i) {
    pt_coords[i * 3 + 0] = uniq_pts[i][0];
    pt_coords[i * 3 + 1] = uniq_pts[i][1];
    pt_coords[i * 3 + 2] = uniq_pts[i][2];
  }
  FlatBvh3D pt_bvh;
  if (pt_bvh.build(static_cast<int64_t>(nuniq), pt_coords.data(), pt_coords.data(), 4, 16) !=
      PHX_MC_OK) {
    result.status = BooleanStatus::kUnresolved;
    return result;
  }
  const auto close_pairs = pt_bvh.self_overlap_pairs(tol, parallelism);

  std::vector<int32_t> vparent(nuniq);
  std::iota(vparent.begin(), vparent.end(), 0);
  const double tol2 = tol * tol;
  for (const FacePair& fp : close_pairs) {
    if (geometry::squared_distance(uniq_pts[static_cast<std::size_t>(fp.a)].data(),
                                   uniq_pts[static_cast<std::size_t>(fp.b)].data()) <= tol2) {
      const int32_t ra = topology::find_root(vparent, fp.a);
      const int32_t rb = topology::find_root(vparent, fp.b);
      if (ra != rb) {
        // uniq_pts is already canonically sorted by (x, y, z), so smaller index is canonical!
        vparent[static_cast<std::size_t>(std::max(ra, rb))] = std::min(ra, rb);
      }
    }
  }

  std::vector<std::array<double, 3>> welded_pts;
  welded_pts.reserve(nuniq);
  std::vector<int32_t> uniq_to_welded(nuniq, -1);
  for (std::size_t i = 0; i < nuniq; ++i) {
    const int32_t r = topology::find_root(vparent, static_cast<int32_t>(i));
    if (r == static_cast<int32_t>(i)) {
      uniq_to_welded[i] = static_cast<int32_t>(welded_pts.size());
      welded_pts.push_back(uniq_pts[i]);
    } else {
      uniq_to_welded[i] = uniq_to_welded[static_cast<std::size_t>(r)];
    }
  }
  std::vector<int32_t> raw_to_welded(nraw, -1);
  for (std::size_t i = 0; i < nraw; ++i) {
    raw_to_welded[i] = uniq_to_welded[static_cast<std::size_t>(raw_to_uniq[i])];
  }

  // Map face loops to welded vertex indices (keeping UV vertices in sync) and collapse duplicates.
  std::vector<KeptFace> valid_kept;
  valid_kept.reserve(kept.size());
  for (std::size_t fi = 0; fi < kept.size(); ++fi) {
    KeptFace& kf = kept[fi];
    for (std::size_t li = 0; li < kept_raw_loops[fi].size(); ++li) {
      const auto& rloop = kept_raw_loops[fi][li];
      const auto& ruvs = kept_raw_uvs[fi][li];
      std::vector<int32_t> wloop;
      std::vector<std::array<double, 2>> wuv;
      wloop.reserve(rloop.size());
      wuv.reserve(ruvs.size());
      for (std::size_t k = 0; k < rloop.size(); ++k) {
        const int32_t wid = raw_to_welded[static_cast<std::size_t>(rloop[k])];
        if (wloop.empty() || wloop.back() != wid) {
          wloop.push_back(wid);
          wuv.push_back(ruvs[k]);
        }
      }
      while (wloop.size() > 1 && wloop.front() == wloop.back()) {
        wloop.pop_back();
        wuv.pop_back();
      }
      if (wloop.size() >= 3) {
        kf.loops_vids.push_back(std::move(wloop));
        kf.loops_uv.push_back(std::move(wuv));
      }
    }
    if (!kf.loops_vids.empty()) valid_kept.push_back(std::move(kf));
  }

  // Conforming T-junction imprinting on any unpaired edges:
  // Detect directed half-edges (u, v) whose opposite (v, u) has smaller count, and split
  // them at any welded vertex lying strictly in the interior of segment (P_u, P_v).
  {
    auto dir_key = [](int32_t u, int32_t v) -> uint64_t {
      return (static_cast<uint64_t>(static_cast<uint32_t>(u)) << 32) |
             static_cast<uint32_t>(v);
    };
    std::size_t est_edges = 0;
    for (const auto& kf : valid_kept) {
      for (const auto& l : kf.loops_vids) est_edges += l.size();
    }
    KeyMap dir_counts(est_edges * 2);
    for (const auto& kf : valid_kept) {
      for (const auto& l : kf.loops_vids) {
        const std::size_t n = l.size();
        for (std::size_t i = 0; i < n; ++i) {
          const int32_t u = l[i];
          const int32_t v = l[(i + 1) % n];
          int64_t& c_fwd = dir_counts.slot(dir_key(u, v));
          c_fwd = (c_fwd < 0) ? 1 : (c_fwd + 1);
          if (kf.double_sided) {
            int64_t& c_rev = dir_counts.slot(dir_key(v, u));
            c_rev = (c_rev < 0) ? 1 : (c_rev + 1);
          }
        }
      }
    }

    bool any_unpaired = false;
    for (const auto& kf : valid_kept) {
      for (const auto& l : kf.loops_vids) {
        const std::size_t n = l.size();
        for (std::size_t i = 0; i < n; ++i) {
          const int32_t u = l[i];
          const int32_t v = l[(i + 1) % n];
          const int64_t fwd = std::max<int64_t>(0, dir_counts.find(dir_key(u, v)));
          const int64_t rev = std::max<int64_t>(0, dir_counts.find(dir_key(v, u)));
          if (fwd != rev) {
            any_unpaired = true;
            break;
          }
        }
        if (any_unpaired) break;
      }
      if (any_unpaired) break;
    }

    if (any_unpaired) {
      const std::size_t nw = welded_pts.size();
      std::vector<double> wcoords(nw * 3);
      for (std::size_t i = 0; i < nw; ++i) {
        wcoords[i * 3 + 0] = welded_pts[i][0];
        wcoords[i * 3 + 1] = welded_pts[i][1];
        wcoords[i * 3 + 2] = welded_pts[i][2];
      }
      FlatBvh3D wbvh;
      if (wbvh.build(static_cast<int64_t>(nw), wcoords.data(), wcoords.data(), 4, 16) !=
          PHX_MC_OK) {
        result.status = BooleanStatus::kUnresolved;
        return result;
      }

      std::vector<int32_t> hits;
      std::vector<std::pair<double, int32_t>> splits;
      for (auto& kf : valid_kept) {
        for (std::size_t li = 0; li < kf.loops_vids.size(); ++li) {
          auto& loop = kf.loops_vids[li];
          auto& uv_loop = kf.loops_uv[li];
          std::vector<int32_t> updated;
          std::vector<std::array<double, 2>> updated_uv;
          updated.reserve(loop.size());
          updated_uv.reserve(uv_loop.size());
          const std::size_t n = loop.size();
          for (std::size_t i = 0; i < n; ++i) {
            const std::size_t nxt = (i + 1) % n;
            const int32_t u = loop[i];
            const int32_t v = loop[nxt];
            updated.push_back(u);
            updated_uv.push_back(uv_loop[i]);
            const int64_t fwd = std::max<int64_t>(0, dir_counts.find(dir_key(u, v)));
            const int64_t rev = std::max<int64_t>(0, dir_counts.find(dir_key(v, u)));
            if (fwd == rev) continue;

            const double* pu = welded_pts[static_cast<std::size_t>(u)].data();
            const double* pv = welded_pts[static_cast<std::size_t>(v)].data();
            const double bmin[3] = {std::min(pu[0], pv[0]), std::min(pu[1], pv[1]),
                                    std::min(pu[2], pv[2])};
            const double bmax[3] = {std::max(pu[0], pv[0]), std::max(pu[1], pv[1]),
                                    std::max(pu[2], pv[2])};
            wbvh.query_box(bmin, bmax, tol, hits);
            splits.clear();
            double uv_vec[3];
            geometry::difference(pv, pu, uv_vec);
            const double len2 = geometry::dot(uv_vec, uv_vec);
            if (!(len2 > 0.0)) continue;
            for (int32_t w : hits) {
              if (w == u || w == v) continue;
              const double* pw = welded_pts[static_cast<std::size_t>(w)].data();
              if (geometry::point_segment_distance(pw, pu, pv) > tol) continue;
              double uw[3];
              geometry::difference(pw, pu, uw);
              const double t = geometry::dot(uw, uv_vec) / len2;
              if (t > 0.0 && t < 1.0) splits.emplace_back(t, w);
            }
            if (!splits.empty()) {
              std::sort(splits.begin(), splits.end());
              const auto& uva = uv_loop[i];
              const auto& uvb = uv_loop[nxt];
              for (const auto& [t, w] : splits) {
                if (updated.back() != w) {
                  updated.push_back(w);
                  updated_uv.push_back({uva[0] + t * (uvb[0] - uva[0]),
                                        uva[1] + t * (uvb[1] - uva[1])});
                }
              }
            }
          }
          loop.swap(updated);
          uv_loop.swap(updated_uv);
        }
      }
    }
  }

  // Canonicalize loop rotations, hole order, and face order (keeping UV loops in lockstep)!
  auto canonical_rotate = [](std::vector<int32_t>& loop,
                             std::vector<std::array<double, 2>>& uv_loop) {
    const std::size_t n = loop.size();
    if (n <= 1) return;
    std::size_t best = 0;
    for (std::size_t s = 1; s < n; ++s) {
      for (std::size_t k = 0; k < n; ++k) {
        const int32_t va = loop[(s + k) % n];
        const int32_t vb = loop[(best + k) % n];
        if (va != vb) {
          if (va < vb) best = s;
          break;
        }
      }
    }
    std::rotate(loop.begin(), loop.begin() + static_cast<std::ptrdiff_t>(best), loop.end());
    std::rotate(uv_loop.begin(), uv_loop.begin() + static_cast<std::ptrdiff_t>(best),
                uv_loop.end());
  };

  for (auto& kf : valid_kept) {
    for (std::size_t li = 0; li < kf.loops_vids.size(); ++li) {
      canonical_rotate(kf.loops_vids[li], kf.loops_uv[li]);
    }
    if (kf.loops_vids.size() > 2) {
      std::vector<std::size_t> hord(kf.loops_vids.size() - 1);
      std::iota(hord.begin(), hord.end(), 1);
      std::sort(hord.begin(), hord.end(), [&](std::size_t i, std::size_t j) {
        return kf.loops_vids[i] < kf.loops_vids[j];
      });
      std::vector<std::vector<int32_t>> sorted_v;
      std::vector<std::vector<std::array<double, 2>>> sorted_uv;
      sorted_v.reserve(kf.loops_vids.size());
      sorted_uv.reserve(kf.loops_uv.size());
      sorted_v.push_back(std::move(kf.loops_vids[0]));
      sorted_uv.push_back(std::move(kf.loops_uv[0]));
      for (std::size_t idx : hord) {
        sorted_v.push_back(std::move(kf.loops_vids[idx]));
        sorted_uv.push_back(std::move(kf.loops_uv[idx]));
      }
      kf.loops_vids.swap(sorted_v);
      kf.loops_uv.swap(sorted_uv);
    }
  }

  std::sort(valid_kept.begin(), valid_kept.end(), [](const KeptFace& x, const KeptFace& y) {
    if (x.loops_vids != y.loops_vids) return x.loops_vids < y.loops_vids;
    if (x.operand != y.operand) return x.operand < y.operand;
    if (x.source_face_id != y.source_face_id) return x.source_face_id < y.source_face_id;
    return x.orientation < y.orientation;
  });

  // Collect canonical sorted unique undirected edges.
  std::vector<uint64_t> edge_keys;
  for (const auto& kf : valid_kept) {
    for (const auto& l : kf.loops_vids) {
      const std::size_t n = l.size();
      for (std::size_t i = 0; i < n; ++i) {
        edge_keys.push_back(topology::undirected_edge(l[i], l[(i + 1) % n]));
      }
    }
  }
  std::sort(edge_keys.begin(), edge_keys.end());
  edge_keys.erase(std::unique(edge_keys.begin(), edge_keys.end()), edge_keys.end());

  // Populate output BrepSession canonically (including merged owned CAD nodes when present).
  BrepSession& out_s = result.session;
  if (a.cad_nodes().node_count() > 0 || b.cad_nodes().node_count() > 0) {
    out_s.cad_nodes().clear();
    append_owned_cad_nodes(a.cad_nodes(), 0, out_s.cad_nodes());
    append_owned_cad_nodes(b.cad_nodes(), b_node_shift, out_s.cad_nodes());
  }
  for (const auto& p : welded_pts) out_s.add_vertex(p.data(), tol);

  KeyMap edge_id_map(edge_keys.size() + 16);
  for (uint64_t key : edge_keys) {
    const int32_t u = static_cast<int32_t>(key >> 32);
    const int32_t v = static_cast<int32_t>(key & 0xffffffffu);
    const int32_t eid = out_s.add_edge(u, v);
    edge_id_map.slot(key) = static_cast<int64_t>(eid);
  }

  result.face_lineage.reserve(valid_kept.size());
  std::vector<uint8_t> double_sided_flags;
  double_sided_flags.reserve(valid_kept.size());

  for (const auto& kf : valid_kept) {
    const int32_t fid = out_s.face_count();
    const int64_t loop_offset = static_cast<int64_t>(out_s.loop_count());
    constexpr double kInf = std::numeric_limits<double>::infinity();
    double uv_dom[4] = {kInf, -kInf, kInf, -kInf};

    for (std::size_t li = 0; li < kf.loops_vids.size(); ++li) {
      const auto& l = kf.loops_vids[li];
      const auto& luv = kf.loops_uv[li];
      const int64_t coedge_offset = static_cast<int64_t>(out_s.coedge_count());
      const std::size_t n = l.size();
      for (std::size_t i = 0; i < n; ++i) {
        const std::size_t nxt = (i + 1) % n;
        const int32_t va = l[i];
        const int32_t vb = l[nxt];
        const int32_t u = std::min(va, vb);
        const int32_t v = std::max(va, vb);
        const int32_t eid = static_cast<int32_t>(edge_id_map.find(topology::undirected_edge(u, v)));
        const int8_t sense = (va == u) ? static_cast<int8_t>(1) : static_cast<int8_t>(-1);
        const auto uva =
            kf.is_planar ? project_to_plane(kf.frame, out_s.vertex_point(va)) : luv[i];
        const auto uvb =
            kf.is_planar ? project_to_plane(kf.frame, out_s.vertex_point(vb)) : luv[nxt];
        uv_dom[0] = std::min({uv_dom[0], uva[0], uvb[0]});
        uv_dom[1] = std::max({uv_dom[1], uva[0], uvb[0]});
        uv_dom[2] = std::min({uv_dom[2], uva[1], uvb[1]});
        uv_dom[3] = std::max({uv_dom[3], uva[1], uvb[1]});
        const double uv_pts[4] = {uva[0], uva[1], uvb[0], uvb[1]};
        out_s.add_coedge(eid, sense, uv_pts, 2);
      }
      out_s.add_loop(fid, coedge_offset, static_cast<int32_t>(n), li == 0);
    }

    out_s.add_face(kf.surface_node, kf.orientation, kf.periods, uv_dom, loop_offset,
                   static_cast<int32_t>(kf.loops_vids.size()), kf.is_planar,
                   kf.is_planar ? kf.frame.normal : nullptr, kf.frame.offset);
    result.face_lineage.push_back({kf.operand, kf.source_face_id});
    double_sided_flags.push_back(kf.double_sided ? 1u : 0u);
  }

  if (out_s.reconstruct_shells(op == BooleanOp::kPartition ? double_sided_flags.data() : nullptr,
                               parallelism) != PHX_MC_OK) {
    result.status = BooleanStatus::kUnresolved;
    return result;
  }
  result.status = BooleanStatus::kOk;
  return result;
}

}  // namespace phx::mc::brep
