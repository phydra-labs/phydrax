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
};

struct FaceLoopPolys2D {
  PlaneFrame frame;
  int8_t orientation = 1;
  double outward_normal[3] = {0.0, 0.0, 1.0};
  double outward_offset = 0.0;
  double uv_min[2] = {0.0, 0.0};
  double uv_max[2] = {0.0, 0.0};
  // Loops normalized to standard 2D CCW-outer / CW-hole in `frame`.
  std::vector<std::vector<std::array<double, 2>>> loops_uv;
  std::vector<std::vector<int32_t>> loops_vids;
};

// Extract canonical planar face geometry once per face for fast SSI and arrangement.
bool extract_planar_face_data(const BrepSession& s, int32_t face_id, FaceLoopPolys2D& out) {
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
  out.loops_uv.reserve(static_cast<std::size_t>(l_count));
  out.loops_vids.reserve(static_cast<std::size_t>(l_count));

  for (int32_t li = 0; li < l_count; ++li) {
    const std::size_t lu = static_cast<std::size_t>(l_begin + li);
    const int64_t c_begin = s.loop_coedge_offset()[lu];
    const int32_t c_count = s.loop_coedge_count()[lu];
    if (c_count < 3) continue;

    std::vector<std::array<double, 2>> uv_loop;
    std::vector<int32_t> vid_loop;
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
    if (out.orientation < 0) {
      std::reverse(uv_loop.begin(), uv_loop.end());
      std::reverse(vid_loop.begin(), vid_loop.end());
    }
    out.loops_uv.push_back(std::move(uv_loop));
    out.loops_vids.push_back(std::move(vid_loop));
  }
  return !out.loops_uv.empty();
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
    auto project_edges_onto = [&](const BrepSession& src_s, const FaceLoopPolys2D& src_f,
                                  const FaceLoopPolys2D& dst_f,
                                  std::vector<std::vector<std::array<double, 2>>>& cuts_out) {
      for (const auto& loop : src_f.loops_vids) {
        const std::size_t n = loop.size();
        for (std::size_t i = 0; i < n; ++i) {
          const double* p0_3d = src_s.vertex_point(loop[i]);
          const double* p1_3d = src_s.vertex_point(loop[(i + 1) % n]);
          auto u0 = project_to_plane(dst_f.frame, p0_3d);
          auto u1 = project_to_plane(dst_f.frame, p1_3d);
          if (!clip_segment_to_box_2d(u0, u1, dst_f.uv_min, dst_f.uv_max, tol * 4.0)) continue;
          const double dx = u1[0] - u0[0];
          const double dy = u1[1] - u0[1];
          if (dx * dx + dy * dy <= tol * tol) continue;
          any_overlap_2d = true;
          cuts_out.push_back({u0, u1});
        }
      }
    };

    project_edges_onto(sb, fb, fa, out.extra_cuts_a);
    project_edges_onto(sa, fa, fb, out.extra_cuts_b);

    // Also test if one face lies strictly inside the other without edge crossings.
    if (!any_overlap_2d && !fa.loops_vids.empty() && !fb.loops_vids.empty()) {
      const auto a_in_b = project_to_plane(fb.frame, sa.vertex_point(fa.loops_vids[0][0]));
      const auto b_in_a = project_to_plane(fa.frame, sb.vertex_point(fb.loops_vids[0][0]));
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
void copy_operand_into_result(const BrepSession& src, int8_t operand_id, int32_t parallelism,
                              BooleanResult& out) {
  out.session = src;
  out.session.commit();
  const int32_t fc = out.session.face_count();
  out.face_lineage.resize(static_cast<std::size_t>(fc));
  for (int32_t f = 0; f < fc; ++f) {
    out.face_lineage[static_cast<std::size_t>(f)] = {operand_id, f};
  }
  (void)parallelism;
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
    result.session.commit();
    result.status = BooleanStatus::kOk;
    return result;
  }
  if (a_empty) {
    if (op == BooleanOp::kUnion || op == BooleanOp::kPartition) {
      copy_operand_into_result(b, 1, parallelism, result);
    } else {
      result.session.commit();
    }
    result.status = BooleanStatus::kOk;
    return result;
  }
  if (b_empty) {
    if (op == BooleanOp::kUnion || op == BooleanOp::kDifference || op == BooleanOp::kPartition) {
      copy_operand_into_result(a, 0, parallelism, result);
    } else {
      result.session.commit();
    }
    result.status = BooleanStatus::kOk;
    return result;
  }

  // Extract planar face metadata for both operands once.
  const int32_t fa_count = a.face_count();
  const int32_t fb_count = b.face_count();
  std::vector<FaceLoopPolys2D> faces_a(static_cast<std::size_t>(fa_count));
  std::vector<FaceLoopPolys2D> faces_b(static_cast<std::size_t>(fb_count));
  std::vector<uint8_t> planar_a(static_cast<std::size_t>(fa_count), 0);
  std::vector<uint8_t> planar_b(static_cast<std::size_t>(fb_count), 0);

  for (int32_t f = 0; f < fa_count; ++f) {
    if (a.face_is_planar()[static_cast<std::size_t>(f)] != 0) {
      planar_a[static_cast<std::size_t>(f)] =
          extract_planar_face_data(a, f, faces_a[static_cast<std::size_t>(f)]) ? 1u : 0u;
    }
  }
  for (int32_t f = 0; f < fb_count; ++f) {
    if (b.face_is_planar()[static_cast<std::size_t>(f)] != 0) {
      planar_b[static_cast<std::size_t>(f)] =
          extract_planar_face_data(b, f, faces_b[static_cast<std::size_t>(f)]) ? 1u : 0u;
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
    parallel_for(pairs.size(), req, [&](std::size_t begin, std::size_t end, ChunkContext& ctx) {
      GradualNearestScope worker_fp;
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
    ParallelRequest req{1, workers};
    parallel_for(jobs.size(), req, [&](std::size_t begin, std::size_t end, ChunkContext&) {
      GradualNearestScope worker_fp;
      for (std::size_t ji = begin; ji < end; ++ji) {
        const ArrangeJob& job = jobs[ji];
        const BrepSession& src = (job.operand == 0) ? a : b;
        const FaceLoopPolys2D& fdata = (job.operand == 0)
                                           ? faces_a[static_cast<std::size_t>(job.face_id)]
                                           : faces_b[static_cast<std::size_t>(job.face_id)];
        const auto& cuts = (job.operand == 0) ? cuts_a[static_cast<std::size_t>(job.face_id)]
                                              : cuts_b[static_cast<std::size_t>(job.face_id)];

        TrimArrangeInput tin;
        tin.snap_tolerance = uv_snap;
        const std::size_t fu = static_cast<std::size_t>(job.face_id);
        tin.periods[0] = src.face_periods()[fu * 2 + 0];
        tin.periods[1] = src.face_periods()[fu * 2 + 1];

        // Populate oriented boundary trim loops (already normalized to CCW outer / CW holes).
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

    for (const auto& ar : arranged) {
      if (ar.status != TrimArrangeStatus::kOk) {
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

  auto append_operand_candidates = [&](int8_t operand_id, const BrepSession& src,
                                       const std::vector<FaceLoopPolys2D>& fdatas,
                                       const std::vector<int32_t>& jindices) {
    const int32_t fcount = src.face_count();
    for (int32_t f = 0; f < fcount; ++f) {
      const std::size_t fu = static_cast<std::size_t>(f);
      const FaceLoopPolys2D& fdata = fdatas[fu];
      const int32_t ji = jindices[fu];

      if (ji < 0) {
        // O(1) untouched face passthrough!
        SubCellCandidate cand;
        cand.operand = operand_id;
        cand.source_face_id = f;
        cand.subcell_idx = 0;
        cand.surface_node = src.face_surface_node()[fu];
        cand.orientation = fdata.orientation;
        cand.is_planar = (src.face_is_planar()[fu] != 0);
        cand.frame = fdata.frame;
        cand.outward_normal[0] = fdata.outward_normal[0];
        cand.outward_normal[1] = fdata.outward_normal[1];
        cand.outward_normal[2] = fdata.outward_normal[2];
        cand.periods[0] = src.face_periods()[fu * 2 + 0];
        cand.periods[1] = src.face_periods()[fu * 2 + 1];
        if (!src.face_interior_sample(f, cand.interior_3d)) continue;

        const int64_t l_begin = src.face_loop_offset()[fu];
        const int32_t l_count = src.face_loop_count()[fu];
        cand.loops_3d.reserve(static_cast<std::size_t>(l_count));
        cand.loops_uv.reserve(static_cast<std::size_t>(l_count));
        // Emit outer loop(s) before hole loops so index 0 is always outer.
        for (int pass = 0; pass < 2; ++pass) {
          for (int32_t li = 0; li < l_count; ++li) {
            const std::size_t lu = static_cast<std::size_t>(l_begin + li);
            const bool is_outer = (src.loop_is_outer()[lu] != 0);
            if ((pass == 0) != is_outer) continue;
            const int64_t c_begin = src.loop_coedge_offset()[lu];
            const int32_t c_count = src.loop_coedge_count()[lu];
            if (c_count < 3) continue;
            std::vector<std::array<double, 3>> l3;
            std::vector<std::array<double, 2>> l2;
            l3.reserve(static_cast<std::size_t>(c_count));
            l2.reserve(static_cast<std::size_t>(c_count));
            for (int32_t ci = 0; ci < c_count; ++ci) {
              const std::size_t cu = static_cast<std::size_t>(c_begin + ci);
              const int32_t e = src.coedge_edge()[cu];
              const int8_t sense = src.coedge_sense()[cu];
              const int32_t v = (sense > 0) ? src.edge_v0()[static_cast<std::size_t>(e)]
                                            : src.edge_v1()[static_cast<std::size_t>(e)];
              const double* p = src.vertex_point(v);
              l3.push_back({p[0], p[1], p[2]});
              l2.push_back(project_to_plane(cand.frame, p));
            }
            cand.loops_3d.push_back(std::move(l3));
            cand.loops_uv.push_back(std::move(l2));
          }
        }
        if (!cand.loops_3d.empty()) candidates.push_back(std::move(cand));
      } else {
        const TrimArrangeResult& ar = arranged[static_cast<std::size_t>(ji)];
        for (std::size_t ci = 0; ci < ar.cells.size(); ++ci) {
          const ArrangedCell2D& cell = ar.cells[ci];
          SubCellCandidate cand;
          cand.operand = operand_id;
          cand.source_face_id = f;
          cand.subcell_idx = static_cast<int32_t>(ci);
          cand.surface_node = src.face_surface_node()[fu];
          cand.orientation = fdata.orientation;
          cand.is_planar = (src.face_is_planar()[fu] != 0);
          cand.frame = fdata.frame;
          cand.outward_normal[0] = fdata.outward_normal[0];
          cand.outward_normal[1] = fdata.outward_normal[1];
          cand.outward_normal[2] = fdata.outward_normal[2];
          cand.periods[0] = src.face_periods()[fu * 2 + 0];
          cand.periods[1] = src.face_periods()[fu * 2 + 1];

          const auto sample3 =
              unproject_from_plane(cand.frame, cell.interior_point[0], cell.interior_point[1]);
          cand.interior_3d[0] = sample3[0];
          cand.interior_3d[1] = sample3[1];
          cand.interior_3d[2] = sample3[2];

          auto convert_loop = [&](const ArrangedLoop2D& aloop) {
            std::vector<std::array<double, 3>> l3;
            std::vector<std::array<double, 2>> l2;
            l3.reserve(aloop.edges.size());
            l2.reserve(aloop.edges.size());
            for (const auto& he : aloop.edges) {
              const auto& uv = ar.vertices[static_cast<std::size_t>(he.v0)];
              l2.push_back(uv);
              l3.push_back(unproject_from_plane(cand.frame, uv[0], uv[1]));
            }
            // Restore 3D outward orientation when original face_orientation == -1.
            if (fdata.orientation < 0) {
              std::reverse(l3.begin(), l3.end());
              std::reverse(l2.begin(), l2.end());
            }
            cand.loops_3d.push_back(std::move(l3));
            cand.loops_uv.push_back(std::move(l2));
          };

          convert_loop(cell.outer_loop);
          for (const auto& hl : cell.hole_loops) convert_loop(hl);
          candidates.push_back(std::move(cand));
        }
      }
    }
  };

  append_operand_candidates(0, a, faces_a, job_index_a);
  append_operand_candidates(1, b, faces_b, job_index_b);

  if (!candidates.empty()) {
    ParallelRequest req{32, workers};
    parallel_for(candidates.size(), req, [&](std::size_t begin, std::size_t end, ChunkContext&) {
      GradualNearestScope worker_fp;
      for (std::size_t i = begin; i < end; ++i) {
        SubCellCandidate& cand = candidates[i];
        const BrepSession& partner = (cand.operand == 0) ? b : a;
        // Require near-parallel normal (> 0.999 cosine) to classify as coincident boundary,
        // avoiding false boundary hits near perpendicular edges of tiny slivers.
        const PointLocationResult loc = partner.locate_single_point(
            cand.interior_3d, tol, cand.outward_normal, 0.999);
        if (loc.status == PointSolidStatus::kOnBoundary) {
          double pn[3] = {0.0, 0.0, 0.0};
          partner.face_outward_normal(loc.face_id, pn);
          const double d = geometry::dot(cand.outward_normal, pn);
          cand.location =
              (d >= 0.0) ? CellLocation::kCoincidentSame : CellLocation::kCoincidentOpposite;
        } else if (loc.status == PointSolidStatus::kInside) {
          cand.location = CellLocation::kInside;
        } else {
          cand.location = CellLocation::kOutside;
        }
      }
    });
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
  };

  struct RawPoint3 {
    std::array<double, 3> p{};
  };

  std::vector<KeptFace> kept;
  std::vector<RawPoint3> raw_pts;
  kept.reserve(candidates.size());

  // First pass: apply truth table and collect raw 3D vertex occurrences.
  std::vector<std::vector<std::vector<int32_t>>> kept_raw_loops;
  for (auto& cand : candidates) {
    const SelectionDecision dec = evaluate_boolean_truth_table(op, cand.operand, cand.location);
    if (!dec.keep) continue;

    KeptFace kf;
    kf.operand = cand.operand;
    kf.source_face_id = cand.source_face_id;
    kf.surface_node = cand.surface_node;
    kf.orientation = dec.flip ? static_cast<int8_t>(-cand.orientation) : cand.orientation;
    kf.is_planar = cand.is_planar;
    kf.double_sided = dec.double_sided;
    kf.frame = cand.frame;
    kf.periods[0] = cand.periods[0];
    kf.periods[1] = cand.periods[1];

    std::vector<std::vector<int32_t>> raw_loops;
    raw_loops.reserve(cand.loops_3d.size());
    for (auto& loop3 : cand.loops_3d) {
      if (dec.flip) std::reverse(loop3.begin(), loop3.end());
      std::vector<int32_t> rids;
      rids.reserve(loop3.size());
      for (const auto& pt : loop3) {
        rids.push_back(static_cast<int32_t>(raw_pts.size()));
        raw_pts.push_back({{snap_tiny(pt[0]), snap_tiny(pt[1]), snap_tiny(pt[2])}});
      }
      raw_loops.push_back(std::move(rids));
    }
    kept.push_back(std::move(kf));
    kept_raw_loops.push_back(std::move(raw_loops));
  }

  if (kept.empty()) {
    result.session.commit();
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
  pt_bvh.build(static_cast<int64_t>(nuniq), pt_coords.data(), pt_coords.data(), 4, 16);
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

  // Map face loops to welded vertex indices and collapse consecutive duplicates.
  std::vector<KeptFace> valid_kept;
  valid_kept.reserve(kept.size());
  for (std::size_t fi = 0; fi < kept.size(); ++fi) {
    KeptFace& kf = kept[fi];
    for (const auto& rloop : kept_raw_loops[fi]) {
      std::vector<int32_t> wloop;
      wloop.reserve(rloop.size());
      for (int32_t rid : rloop) {
        const int32_t wid = raw_to_welded[static_cast<std::size_t>(rid)];
        if (wloop.empty() || wloop.back() != wid) wloop.push_back(wid);
      }
      while (wloop.size() > 1 && wloop.front() == wloop.back()) wloop.pop_back();
      if (wloop.size() >= 3) kf.loops_vids.push_back(std::move(wloop));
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
      wbvh.build(static_cast<int64_t>(nw), wcoords.data(), wcoords.data(), 4, 16);

      std::vector<int32_t> hits;
      std::vector<std::pair<double, int32_t>> splits;
      for (auto& kf : valid_kept) {
        for (auto& loop : kf.loops_vids) {
          std::vector<int32_t> updated;
          updated.reserve(loop.size());
          const std::size_t n = loop.size();
          for (std::size_t i = 0; i < n; ++i) {
            const int32_t u = loop[i];
            const int32_t v = loop[(i + 1) % n];
            updated.push_back(u);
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
              for (const auto& [t, w] : splits) {
                (void)t;
                if (updated.back() != w) updated.push_back(w);
              }
            }
          }
          loop.swap(updated);
        }
      }
    }
  }

  // Canonicalize loop rotations, hole order, and face order!
  auto canonical_rotate = [](std::vector<int32_t>& loop) {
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
  };

  for (auto& kf : valid_kept) {
    for (auto& l : kf.loops_vids) canonical_rotate(l);
    if (kf.loops_vids.size() > 2) {
      std::sort(kf.loops_vids.begin() + 1, kf.loops_vids.end());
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

  // Populate output BrepSession canonically.
  BrepSession& out_s = result.session;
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
      const int64_t coedge_offset = static_cast<int64_t>(out_s.coedge_count());
      const std::size_t n = l.size();
      for (std::size_t i = 0; i < n; ++i) {
        const int32_t va = l[i];
        const int32_t vb = l[(i + 1) % n];
        const int32_t u = std::min(va, vb);
        const int32_t v = std::max(va, vb);
        const int32_t eid = static_cast<int32_t>(edge_id_map.find(topology::undirected_edge(u, v)));
        const int8_t sense = (va == u) ? static_cast<int8_t>(1) : static_cast<int8_t>(-1);
        const auto uva = project_to_plane(kf.frame, out_s.vertex_point(va));
        const auto uvb = project_to_plane(kf.frame, out_s.vertex_point(vb));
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
                   static_cast<int32_t>(kf.loops_vids.size()), kf.is_planar, kf.frame.normal,
                   kf.frame.offset);
    result.face_lineage.push_back({kf.operand, kf.source_face_id});
    double_sided_flags.push_back(kf.double_sided ? 1u : 0u);
  }

  out_s.reconstruct_shells(op == BooleanOp::kPartition ? double_sided_flags.data() : nullptr,
                           parallelism);
  result.status = BooleanStatus::kOk;
  return result;
}

}  // namespace phx::mc::brep
