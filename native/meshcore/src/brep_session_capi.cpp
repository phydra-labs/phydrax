// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// C-ABI adapter for BrepSession, BVH broad phase, 3D Booleans, and Krawczyk solver.

#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "brep_boolean.hpp"
#include "brep_session.hpp"
#include "cad_geometry.hpp"
#include "cad_krawczyk.hpp"
#include "cad_pcurve_recover.hpp"
#include "cad_subdivide.hpp"
#include "capi_guard.hpp"
#include "floating_point_mode.hpp"
#include "phx_cadcore.h"

namespace {

constexpr int64_t kMaxBrepEntityCount =
    static_cast<int64_t>(std::numeric_limits<int32_t>::max()) / 6;
constexpr int64_t kMaxUvPointCount = static_cast<int64_t>(std::numeric_limits<int32_t>::max()) / 2;

inline bool finite3(const double* p) noexcept {
  return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
}

inline bool finite2(const double* p) noexcept { return std::isfinite(p[0]) && std::isfinite(p[1]); }

inline bool non_nan_interval(double lo, double hi) noexcept {
  return !std::isnan(lo) && !std::isnan(hi) && lo <= hi;
}

}  // namespace

struct phx_mc_brep_session {
  phx::mc::brep::BrepSession session;
  std::vector<phx::mc::brep::FaceLineage> face_lineage;
};

struct phx_mc_brep_heal_report {
  phx::mc::cad::HealingReport report;
};

extern "C" {

int32_t phx_mc_brep_session_create(const phx_mc_brep_session_create_request* request,
                                   phx_mc_brep_session** out_session) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_session != nullptr) *out_session = nullptr;
    if (request == nullptr || out_session == nullptr) return PHX_MC_INVALID_ARGUMENT;
    if (request->vertex_count < 0 || request->edge_count < 0 || request->coedge_count < 0 ||
        request->coedge_uv_point_count < 0 || request->loop_count < 0 || request->face_count < 0 ||
        request->parallelism < 0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (request->vertex_count > kMaxBrepEntityCount || request->edge_count > kMaxBrepEntityCount ||
        request->coedge_count > kMaxBrepEntityCount || request->loop_count > kMaxBrepEntityCount ||
        request->face_count > kMaxBrepEntityCount ||
        request->coedge_uv_point_count > kMaxUvPointCount) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if ((request->vertex_count > 0 && request->vertex_points == nullptr) ||
        (request->edge_count > 0 && request->edge_vertices == nullptr) ||
        (request->coedge_count > 0 &&
         (request->coedge_edges == nullptr || request->coedge_senses == nullptr)) ||
        (request->coedge_uv_point_count > 0 && request->coedge_uv_points == nullptr) ||
        (request->loop_count > 0 &&
         (request->loop_faces == nullptr || request->loop_coedge_offsets == nullptr ||
          request->loop_is_outer == nullptr)) ||
        (request->face_count > 0 &&
         (request->face_orientations == nullptr || request->face_loop_offsets == nullptr))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (request->coedge_uv_offsets == nullptr && request->coedge_uv_points != nullptr &&
        request->coedge_uv_point_count > 0) {
      return PHX_MC_INVALID_ARGUMENT;
    }

    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;

    // Optional CAD model validation before mutating any session state.
    phx::mc::cad::CadGeometry cad_geom;
    int64_t cad_node_count = 0;
    if (request->cad_model != nullptr) {
      const int32_t bind_rc = cad_geom.bind(*request->cad_model);
      if (bind_rc != PHX_MC_OK) return bind_rc;
      cad_node_count = request->cad_model->node_count;
    }

    // Full preflight validation of all indices, CSR coverage, ownership, and finiteness.
    for (int64_t i = 0; i < request->vertex_count; ++i) {
      if (!finite3(request->vertex_points + static_cast<std::size_t>(i) * 3)) {
        return PHX_MC_INVALID_INPUT;
      }
      if (request->vertex_tolerances != nullptr) {
        const double tol = request->vertex_tolerances[i];
        if (!std::isfinite(tol) || tol < 0.0) return PHX_MC_INVALID_INPUT;
      }
    }

    for (int64_t i = 0; i < request->edge_count; ++i) {
      const std::size_t idx2 = static_cast<std::size_t>(i) * 2;
      const int32_t v0 = request->edge_vertices[idx2];
      const int32_t v1 = request->edge_vertices[idx2 + 1];
      if (v0 < 0 || static_cast<int64_t>(v0) >= request->vertex_count || v1 < 0 ||
          static_cast<int64_t>(v1) >= request->vertex_count) {
        return PHX_MC_INVALID_INPUT;
      }
      if (request->edge_ranges != nullptr && !finite2(request->edge_ranges + idx2)) {
        return PHX_MC_INVALID_INPUT;
      }
      if (request->edge_curve_nodes != nullptr) {
        const int32_t cnode = request->edge_curve_nodes[i];
        if (cnode < -1) return PHX_MC_INVALID_INPUT;
        if (cnode >= 0 && request->cad_model != nullptr) {
          if (static_cast<int64_t>(cnode) >= cad_node_count) return PHX_MC_INVALID_INPUT;
          const auto& node = cad_geom.node(cnode);
          if (node.inputs != 1 || node.outputs != 3) return PHX_MC_INVALID_INPUT;
        }
      }
    }

    if (request->coedge_uv_offsets != nullptr) {
      if (request->coedge_uv_offsets[0] != 0) return PHX_MC_INVALID_INPUT;
    }
    for (int64_t i = 0; i < request->coedge_count; ++i) {
      const int32_t e = request->coedge_edges[i];
      if (e < 0 || static_cast<int64_t>(e) >= request->edge_count) return PHX_MC_INVALID_INPUT;
      const int8_t sense = request->coedge_senses[i];
      if (sense != 1 && sense != -1) return PHX_MC_INVALID_INPUT;
      if (request->coedge_uv_offsets != nullptr) {
        const int64_t a = request->coedge_uv_offsets[i];
        const int64_t b = request->coedge_uv_offsets[i + 1];
        if (a < 0 || b < a || b > request->coedge_uv_point_count || (b - a) > kMaxUvPointCount) {
          return PHX_MC_INVALID_INPUT;
        }
        if (b > a && request->coedge_uv_points == nullptr) return PHX_MC_INVALID_ARGUMENT;
        for (int64_t k = a; k < b; ++k) {
          if (!finite2(request->coedge_uv_points + static_cast<std::size_t>(k) * 2)) {
            return PHX_MC_INVALID_INPUT;
          }
        }
      }
    }

    if (request->loop_count == 0 && request->coedge_count > 0) return PHX_MC_INVALID_INPUT;
    if (request->loop_count > 0) {
      if (request->loop_coedge_offsets[0] != 0) return PHX_MC_INVALID_INPUT;
      for (int64_t i = 0; i < request->loop_count; ++i) {
        const int32_t lf = request->loop_faces[i];
        if (lf < 0 || static_cast<int64_t>(lf) >= request->face_count) return PHX_MC_INVALID_INPUT;
        const int64_t a = request->loop_coedge_offsets[i];
        const int64_t b = request->loop_coedge_offsets[i + 1];
        if (a < 0 || b < a || b > request->coedge_count || (b - a) > kMaxBrepEntityCount) {
          return PHX_MC_INVALID_INPUT;
        }
      }
      if (request->loop_coedge_offsets[request->loop_count] != request->coedge_count) {
        return PHX_MC_INVALID_INPUT;
      }
    }

    if (request->face_count == 0 && request->loop_count > 0) return PHX_MC_INVALID_INPUT;
    if (request->face_count > 0) {
      if (request->face_loop_offsets[0] != 0) return PHX_MC_INVALID_INPUT;
      for (int64_t i = 0; i < request->face_count; ++i) {
        const int64_t a = request->face_loop_offsets[i];
        const int64_t b = request->face_loop_offsets[i + 1];
        if (a < 0 || b < a || b > request->loop_count || (b - a) > kMaxBrepEntityCount) {
          return PHX_MC_INVALID_INPUT;
        }
        for (int64_t l = a; l < b; ++l) {
          if (request->loop_faces[l] != static_cast<int32_t>(i)) return PHX_MC_INVALID_INPUT;
        }
        const int8_t orient = request->face_orientations[i];
        if (orient != 1 && orient != -1) return PHX_MC_INVALID_INPUT;
        if (request->face_surface_nodes != nullptr) {
          const int32_t snode = request->face_surface_nodes[i];
          if (snode < -1) return PHX_MC_INVALID_INPUT;
          if (snode >= 0 && request->cad_model != nullptr) {
            if (static_cast<int64_t>(snode) >= cad_node_count) return PHX_MC_INVALID_INPUT;
            const auto& node = cad_geom.node(snode);
            if (node.inputs != 2 || node.outputs != 3) return PHX_MC_INVALID_INPUT;
          }
        }
        if (request->face_periods != nullptr) {
          const double* per = request->face_periods + static_cast<std::size_t>(i) * 2;
          if (!finite2(per) || per[0] < 0.0 || per[1] < 0.0) return PHX_MC_INVALID_INPUT;
        }
        if (request->face_uv_domains != nullptr) {
          const double* dom = request->face_uv_domains + static_cast<std::size_t>(i) * 4;
          if (!non_nan_interval(dom[0], dom[1]) || !non_nan_interval(dom[2], dom[3])) {
            return PHX_MC_INVALID_INPUT;
          }
        }
        const bool planar =
            request->face_is_planar != nullptr ? (request->face_is_planar[i] != 0) : false;
        if (planar) {
          if (request->face_plane_normals == nullptr) return PHX_MC_INVALID_ARGUMENT;
          const double* pn = request->face_plane_normals + static_cast<std::size_t>(i) * 3;
          if (!finite3(pn)) return PHX_MC_INVALID_INPUT;
          const double n2 = pn[0] * pn[0] + pn[1] * pn[1] + pn[2] * pn[2];
          if (!(n2 > 0.0) || !std::isfinite(n2)) return PHX_MC_INVALID_INPUT;
          if (request->face_plane_offsets != nullptr &&
              !std::isfinite(request->face_plane_offsets[i])) {
            return PHX_MC_INVALID_INPUT;
          }
        }
        if (request->face_bboxes != nullptr) {
          const double* bb = request->face_bboxes + static_cast<std::size_t>(i) * 6;
          if (!non_nan_interval(bb[0], bb[3]) || !non_nan_interval(bb[1], bb[4]) ||
              !non_nan_interval(bb[2], bb[5])) {
            return PHX_MC_INVALID_INPUT;
          }
        }
      }
      if (request->face_loop_offsets[request->face_count] != request->loop_count) {
        return PHX_MC_INVALID_INPUT;
      }
    }

    auto handle = std::make_unique<phx_mc_brep_session>();
    auto& s = handle->session;

    if (request->cad_model != nullptr) {
      const auto& cm = *request->cad_model;
      auto& cn = s.cad_nodes();
      cn.clear();
      if (cm.node_count > 0) {
        const std::size_t n = static_cast<std::size_t>(cm.node_count);
        cn.node_kinds.assign(cm.node_kinds, cm.node_kinds + n);
        cn.node_integer_offsets.assign(cm.node_integer_offsets, cm.node_integer_offsets + n + 1);
        const std::size_t n_ints = static_cast<std::size_t>(cn.node_integer_offsets.back());
        if (n_ints > 0) cn.node_integers.assign(cm.node_integers, cm.node_integers + n_ints);
        cn.node_real_offsets.assign(cm.node_real_offsets, cm.node_real_offsets + n + 1);
        const std::size_t n_reals = static_cast<std::size_t>(cn.node_real_offsets.back());
        if (n_reals > 0) cn.node_reals.assign(cm.node_reals, cm.node_reals + n_reals);
      }
    }

    for (int64_t i = 0; i < request->vertex_count; ++i) {
      const double tol =
          request->vertex_tolerances != nullptr ? request->vertex_tolerances[i] : 1e-9;
      s.add_vertex(request->vertex_points + static_cast<std::size_t>(i) * 3, tol);
    }
    for (int64_t i = 0; i < request->edge_count; ++i) {
      const std::size_t idx2 = static_cast<std::size_t>(i) * 2;
      const int32_t v0 = request->edge_vertices[idx2];
      const int32_t v1 = request->edge_vertices[idx2 + 1];
      const int32_t cnode =
          request->edge_curve_nodes != nullptr ? request->edge_curve_nodes[i] : -1;
      const double t0 = request->edge_ranges != nullptr ? request->edge_ranges[idx2] : 0.0;
      const double t1 = request->edge_ranges != nullptr ? request->edge_ranges[idx2 + 1] : 1.0;
      const bool deg =
          request->edge_degenerate != nullptr ? (request->edge_degenerate[i] != 0) : false;
      s.add_edge(v0, v1, cnode, t0, t1, deg);
    }
    for (int64_t i = 0; i < request->coedge_count; ++i) {
      const double* uv_pts = nullptr;
      int32_t uv_cnt = 0;
      if (request->coedge_uv_offsets != nullptr && request->coedge_uv_points != nullptr) {
        const int64_t a = request->coedge_uv_offsets[i];
        const int64_t b = request->coedge_uv_offsets[i + 1];
        uv_pts = request->coedge_uv_points + static_cast<std::size_t>(a) * 2;
        uv_cnt = static_cast<int32_t>(b - a);
      }
      s.add_coedge(request->coedge_edges[i], request->coedge_senses[i], uv_pts, uv_cnt);
    }
    for (int64_t i = 0; i < request->loop_count; ++i) {
      const int64_t a = request->loop_coedge_offsets[i];
      const int64_t b = request->loop_coedge_offsets[i + 1];
      s.add_loop(request->loop_faces[i], a, static_cast<int32_t>(b - a),
                 request->loop_is_outer[i] != 0);
    }
    const double default_periods[2] = {0.0, 0.0};
    const double default_domain[4] = {-1e30, 1e30, -1e30, 1e30};
    for (int64_t i = 0; i < request->face_count; ++i) {
      const int64_t a = request->face_loop_offsets[i];
      const int64_t b = request->face_loop_offsets[i + 1];
      const int32_t snode =
          request->face_surface_nodes != nullptr ? request->face_surface_nodes[i] : -1;
      const double* periods = request->face_periods != nullptr
                                  ? request->face_periods + static_cast<std::size_t>(i) * 2
                                  : default_periods;
      const double* domain = request->face_uv_domains != nullptr
                                 ? request->face_uv_domains + static_cast<std::size_t>(i) * 4
                                 : default_domain;
      const bool planar =
          request->face_is_planar != nullptr ? (request->face_is_planar[i] != 0) : false;
      const double* pnorm = (planar && request->face_plane_normals != nullptr)
                                ? request->face_plane_normals + static_cast<std::size_t>(i) * 3
                                : nullptr;
      const double poff =
          (planar && request->face_plane_offsets != nullptr) ? request->face_plane_offsets[i] : 0.0;
      const double* bmin = request->face_bboxes != nullptr
                               ? request->face_bboxes + static_cast<std::size_t>(i) * 6
                               : nullptr;
      const double* bmax = request->face_bboxes != nullptr
                               ? request->face_bboxes + static_cast<std::size_t>(i) * 6 + 3
                               : nullptr;
      s.add_face(snode, request->face_orientations[i], periods, domain, a,
                 static_cast<int32_t>(b - a), planar, pnorm, poff, bmin, bmax);
    }

    const int32_t workers = request->parallelism > 0 ? request->parallelism : 1;
    const int32_t rc =
        request->reconstruct_shells != 0 ? s.reconstruct_shells(nullptr, workers) : s.commit();
    if (rc != PHX_MC_OK) return rc;
    *out_session = handle.release();
    return PHX_MC_OK;
  });
}

void phx_mc_brep_session_free(phx_mc_brep_session* session) { delete session; }

int32_t phx_mc_brep_session_generation(const phx_mc_brep_session* session, uint64_t* generation) {
  return phx::mc::guarded([&]() -> int32_t {
    if (session == nullptr || generation == nullptr) return PHX_MC_INVALID_ARGUMENT;
    *generation = session->session.generation();
    return PHX_MC_OK;
  });
}

int32_t phx_mc_brep_session_counts(const phx_mc_brep_session* session, int64_t counts[7]) {
  return phx::mc::guarded([&]() -> int32_t {
    if (session == nullptr || counts == nullptr) return PHX_MC_INVALID_ARGUMENT;
    const auto& s = session->session;
    counts[0] = s.vertex_count();
    counts[1] = s.edge_count();
    counts[2] = s.coedge_count();
    counts[3] = s.loop_count();
    counts[4] = s.face_count();
    counts[5] = s.shell_count();
    counts[6] = s.solid_count();
    return PHX_MC_OK;
  });
}

int32_t phx_mc_brep_session_broad_phase_pairs(const phx_mc_brep_session* a,
                                              const phx_mc_brep_session* b, double tolerance,
                                              int32_t parallelism, int64_t pair_capacity,
                                              int32_t* pairs, int64_t* pair_count) {
  return phx::mc::guarded([&]() -> int32_t {
    if (pair_count != nullptr) *pair_count = 0;
    if (a == nullptr || pair_count == nullptr || pair_capacity < 0 || parallelism < 0 ||
        !std::isfinite(tolerance) || tolerance < 0.0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    const int32_t workers = parallelism > 0 ? parallelism : 1;
    const auto found = b == nullptr
                           ? a->session.broad_phase_self_face_pairs(workers, tolerance)
                           : a->session.broad_phase_face_pairs(b->session, workers, tolerance);
    const int64_t n = static_cast<int64_t>(found.size());
    *pair_count = n;
    if (pair_capacity == 0 && pairs == nullptr) return PHX_MC_OK;
    if (pair_capacity < n) return PHX_MC_CAPACITY_EXCEEDED;
    if (n > 0 && pairs == nullptr) return PHX_MC_INVALID_ARGUMENT;
    for (int64_t i = 0; i < n; ++i) {
      const std::size_t idx = static_cast<std::size_t>(i);
      pairs[idx * 2] = found[idx].a;
      pairs[idx * 2 + 1] = found[idx].b;
    }
    return PHX_MC_OK;
  });
}

int32_t phx_mc_brep_session_locate_points(const phx_mc_brep_session* session, int64_t point_count,
                                          const double* points, double boundary_tolerance,
                                          int32_t parallelism, int32_t* solid_ids,
                                          int32_t* face_ids, int8_t* statuses) {
  return phx::mc::guarded([&]() -> int32_t {
    if (session == nullptr || point_count < 0 || parallelism < 0 ||
        !std::isfinite(boundary_tolerance) || boundary_tolerance < 0.0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (point_count > 0 &&
        (points == nullptr || solid_ids == nullptr || face_ids == nullptr || statuses == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    const int32_t workers = parallelism > 0 ? parallelism : 1;
    const auto res =
        session->session.locate_point_in_solids(points, point_count, workers, boundary_tolerance);
    for (int64_t i = 0; i < point_count; ++i) {
      const auto& r = res[static_cast<std::size_t>(i)];
      solid_ids[i] = r.solid_id;
      face_ids[i] = r.face_id;
      statuses[i] = static_cast<int8_t>(r.status);
    }
    return PHX_MC_OK;
  });
}

int32_t phx_mc_brep_session_boolean(const phx_mc_brep_session* a, const phx_mc_brep_session* b,
                                    int32_t op, double tolerance, int32_t parallelism,
                                    phx_mc_brep_session** out_session, int32_t* out_boolean_status,
                                    int64_t stats[4], int64_t* face_lineage_count) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_session != nullptr) *out_session = nullptr;
    if (out_boolean_status != nullptr) *out_boolean_status = 0;
    if (stats != nullptr) {
      stats[0] = 0;
      stats[1] = 0;
      stats[2] = 0;
      stats[3] = 0;
    }
    if (face_lineage_count != nullptr) *face_lineage_count = 0;
    if (a == nullptr || b == nullptr || out_session == nullptr || out_boolean_status == nullptr) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (op < 0 || op > 3 || parallelism < 0 || !std::isfinite(tolerance) || tolerance < 0.0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;

    phx::mc::brep::BooleanOptions opts{};
    opts.parallelism = parallelism > 0 ? parallelism : 1;
    opts.tolerance = tolerance;
    auto res = phx::mc::brep::boolean_brep_sessions(
        a->session, b->session, static_cast<phx::mc::brep::BooleanOp>(op), opts);
    *out_boolean_status = static_cast<int32_t>(res.status);
    if (stats != nullptr) {
      stats[0] = res.broad_phase_pairs;
      stats[1] = res.intersected_pairs;
      stats[2] = res.touched_faces_a;
      stats[3] = res.touched_faces_b;
    }
    if (face_lineage_count != nullptr) {
      *face_lineage_count = static_cast<int64_t>(res.face_lineage.size());
    }
    if (res.status != phx::mc::brep::BooleanStatus::kOk) {
      return PHX_MC_UNRESOLVED;
    }
    auto handle = std::make_unique<phx_mc_brep_session>();
    handle->session = std::move(res.session);
    handle->face_lineage = std::move(res.face_lineage);
    *out_session = handle.release();
    return PHX_MC_OK;
  });
}

int32_t phx_mc_brep_session_boolean_lineage(const phx_mc_brep_session* session,
                                            int64_t row_capacity,
                                            phx_mc_brep_face_lineage_row* rows,
                                            int64_t* out_count) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_count != nullptr) *out_count = 0;
    if (session == nullptr || row_capacity < 0) return PHX_MC_INVALID_ARGUMENT;
    const auto n = static_cast<int64_t>(session->face_lineage.size());
    if (out_count != nullptr) *out_count = n;
    if (row_capacity == 0 && rows == nullptr) {
      if (out_count == nullptr) return PHX_MC_INVALID_ARGUMENT;
      return PHX_MC_OK;
    }
    if (row_capacity < n) return PHX_MC_CAPACITY_EXCEEDED;
    if (n > 0 && rows == nullptr) return PHX_MC_INVALID_ARGUMENT;
    for (int64_t i = 0; i < n; ++i) {
      const auto& fl = session->face_lineage[static_cast<std::size_t>(i)];
      rows[i] = phx_mc_brep_face_lineage_row{
          static_cast<int32_t>(i),
          static_cast<int32_t>(fl.source_operand),
          fl.source_face_id,
      };
    }
    return PHX_MC_OK;
  });
}

int32_t phx_mc_brep_session_total_volume(const phx_mc_brep_session* session, double* total_volume) {
  return phx::mc::guarded([&]() -> int32_t {
    if (total_volume != nullptr) *total_volume = 0.0;
    if (session == nullptr || total_volume == nullptr) return PHX_MC_INVALID_ARGUMENT;
    *total_volume = session->session.total_volume();
    return PHX_MC_OK;
  });
}

int32_t phx_mc_cad_isolate_curve_surface(const phx_mc_cad_model* model, int32_t curve_node,
                                         double t_lo, double t_hi, int32_t surf_node,
                                         const double uv_lo[2], const double uv_hi[2],
                                         const double* coeff_lo, const double* coeff_hi,
                                         int64_t coeff_count, int32_t max_depth, int32_t max_boxes,
                                         double min_width, int32_t parallelism,
                                         int64_t root_capacity, phx_mc_krawczyk_root_row* roots,
                                         int64_t* root_count, int64_t* unresolved_count) {
  return phx::mc::guarded([&]() -> int32_t {
    if (root_count != nullptr) *root_count = 0;
    if (unresolved_count != nullptr) *unresolved_count = 0;
    if (model == nullptr || uv_lo == nullptr || uv_hi == nullptr || root_count == nullptr ||
        root_capacity < 0 || coeff_count < 0 || max_depth < 0 || max_boxes < 0 || parallelism < 0 ||
        !std::isfinite(min_width) || min_width < 0.0 || !std::isfinite(t_lo) ||
        !std::isfinite(t_hi) || !finite2(uv_lo) || !finite2(uv_hi)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if ((coeff_count > 0 && (coeff_lo == nullptr || coeff_hi == nullptr)) ||
        (coeff_count == 0 && ((coeff_lo == nullptr) != (coeff_hi == nullptr)))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    phx::mc::cad::CadGeometry geom;
    const int32_t bind_rc = geom.bind(*model);
    if (bind_rc != PHX_MC_OK) return bind_rc;

    phx::mc::cad::SubdivideOptions opts{};
    opts.max_depth = max_depth > 0 ? max_depth : 20;
    opts.max_boxes = max_boxes > 0 ? max_boxes : 4096;
    opts.min_width = min_width > 0.0 ? min_width : 1e-12;
    opts.parallelism = parallelism > 0 ? static_cast<uint32_t>(parallelism) : 1u;

    std::vector<phx::mc::cad::KrawczykBox> found;
    std::vector<phx::mc::cad::KrawczykBox> unres;
    const int32_t rc = phx::mc::cad::isolate_curve_surface_roots(
        geom, curve_node, t_lo, t_hi, surf_node, uv_lo, uv_hi, coeff_lo, coeff_hi, coeff_count,
        opts, found, &unres);
    if (rc != PHX_MC_OK && rc != PHX_MC_UNRESOLVED) return rc;
    const int64_t n = static_cast<int64_t>(found.size());
    *root_count = n;
    if (unresolved_count != nullptr) *unresolved_count = static_cast<int64_t>(unres.size());
    if (root_capacity == 0 && roots == nullptr) return rc;
    if (root_capacity < n) return PHX_MC_CAPACITY_EXCEEDED;
    if (n > 0 && roots == nullptr) return PHX_MC_INVALID_ARGUMENT;
    for (int64_t i = 0; i < n; ++i) {
      const auto& b = found[static_cast<std::size_t>(i)];
      phx_mc_krawczyk_root_row row{};
      row.dim = b.dim;
      row.status = static_cast<int32_t>(b.status);
      std::memcpy(row.lower, b.lower, sizeof(row.lower));
      std::memcpy(row.upper, b.upper, sizeof(row.upper));
      std::memcpy(row.midpoint, b.midpoint, sizeof(row.midpoint));
      row.contraction = b.contraction;
      roots[i] = row;
    }
    return rc;
  });
}

int32_t phx_mc_cad_march_ssi_branch(const phx_mc_cad_model* model, int32_t surf1,
                                    const double b1_lo[2], const double b1_hi[2], int32_t surf2,
                                    const double b2_lo[2], const double b2_hi[2],
                                    const double* coeff_lo, const double* coeff_hi,
                                    int64_t coeff_count, const double q_start[4],
                                    int32_t tangent_sign, double step_size, int32_t max_steps,
                                    int64_t chart_capacity, phx_mc_ssi_chart_row* charts,
                                    int64_t* chart_count, int32_t* closed, int32_t* complete) {
  return phx::mc::guarded([&]() -> int32_t {
    if (chart_count != nullptr) *chart_count = 0;
    if (closed != nullptr) *closed = 0;
    if (complete != nullptr) *complete = 0;
    if (model == nullptr || b1_lo == nullptr || b1_hi == nullptr || b2_lo == nullptr ||
        b2_hi == nullptr || q_start == nullptr || chart_count == nullptr || chart_capacity < 0 ||
        coeff_count < 0 || max_steps < 0 || !std::isfinite(step_size) || step_size < 0.0 ||
        !finite2(b1_lo) || !finite2(b1_hi) || !finite2(b2_lo) || !finite2(b2_hi) ||
        !finite2(q_start) || !finite2(q_start + 2)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if ((coeff_count > 0 && (coeff_lo == nullptr || coeff_hi == nullptr)) ||
        (coeff_count == 0 && ((coeff_lo == nullptr) != (coeff_hi == nullptr)))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    phx::mc::cad::CadGeometry geom;
    const int32_t bind_rc = geom.bind(*model);
    if (bind_rc != PHX_MC_OK) return bind_rc;

    phx::mc::cad::SsiBranch branch;
    const int32_t rc = phx::mc::cad::march_ssi_branch(
        geom, surf1, b1_lo, b1_hi, surf2, b2_lo, b2_hi, coeff_lo, coeff_hi, coeff_count, q_start,
        tangent_sign, step_size, max_steps, branch);
    if (rc != PHX_MC_OK && rc != PHX_MC_UNRESOLVED) return rc;
    const int64_t n = static_cast<int64_t>(branch.charts.size());
    *chart_count = n;
    if (closed != nullptr) *closed = branch.closed ? 1 : 0;
    if (complete != nullptr) *complete = branch.complete ? 1 : 0;
    if (chart_capacity == 0 && charts == nullptr) return rc;
    if (chart_capacity < n) return PHX_MC_CAPACITY_EXCEEDED;
    if (n > 0 && charts == nullptr) return PHX_MC_INVALID_ARGUMENT;
    for (int64_t i = 0; i < n; ++i) {
      const auto& c = branch.charts[static_cast<std::size_t>(i)];
      phx_mc_ssi_chart_row row{};
      row.axis = c.axis;
      std::memcpy(row.start, c.start, sizeof(row.start));
      std::memcpy(row.end, c.end, sizeof(row.end));
      std::memcpy(row.lower, c.lower, sizeof(row.lower));
      std::memcpy(row.upper, c.upper, sizeof(row.upper));
      std::memcpy(row.preconditioner, c.preconditioner, sizeof(row.preconditioner));
      row.contraction = c.contraction;
      charts[i] = row;
    }
    return rc;
  });
}

int32_t phx_mc_brep_session_heal(const phx_mc_brep_session* input,
                                 const phx_mc_brep_heal_request* request,
                                 phx_mc_brep_session** out_session,
                                 phx_mc_brep_heal_report** out_report,
                                 phx_mc_brep_heal_summary* summary) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_session != nullptr) *out_session = nullptr;
    if (out_report != nullptr) *out_report = nullptr;
    if (summary != nullptr) std::memset(summary, 0, sizeof(*summary));
    if (input == nullptr || request == nullptr || out_session == nullptr || out_report == nullptr ||
        summary == nullptr) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (!std::isfinite(request->max_healing_tolerance) || request->max_healing_tolerance < 0.0 ||
        !std::isfinite(request->min_edge_length) || request->min_edge_length < 0.0 ||
        request->parallelism < 0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;

    phx::mc::cad::HealingOptions opts{};
    opts.max_healing_tolerance = request->max_healing_tolerance;
    opts.min_edge_length = request->min_edge_length;
    opts.stitch_gaps = request->stitch_gaps != 0;
    opts.collapse_micro_edges = request->collapse_micro_edges != 0;
    opts.remove_sliver_faces = request->remove_sliver_faces != 0;
    opts.normalize_periodic_seams = request->normalize_periodic_seams != 0;
    opts.orient_shells = request->orient_shells != 0;
    opts.parallelism = request->parallelism > 0 ? request->parallelism : 1;

    auto healed = std::make_unique<phx_mc_brep_session>();
    auto report = std::make_unique<phx_mc_brep_heal_report>();
    const int32_t rc =
        phx::mc::cad::heal_brep_session(input->session, opts, healed->session, report->report);
    if (rc != PHX_MC_OK && rc != PHX_MC_UNRESOLVED) return rc;

    const auto& r = report->report;
    summary->succeeded = r.succeeded ? 1 : 0;
    summary->max_vertex_displacement = r.max_vertex_displacement;
    summary->max_edge_displacement = r.max_edge_displacement;
    summary->vertices_merged = r.vertices_merged;
    summary->edges_stitched = r.edges_stitched;
    summary->micro_edges_collapsed = r.micro_edges_collapsed;
    summary->sliver_faces_removed = r.sliver_faces_removed;
    summary->seams_normalized = r.seams_normalized;
    summary->shells_flipped = r.shells_flipped;
    summary->vertex_displacement_count = static_cast<int64_t>(r.vertex_displacements.size());
    summary->unhealed_open_edge_count = static_cast<int64_t>(r.unhealed_open_edges.size());
    summary->reason_length = static_cast<int64_t>(r.reason.size());

    *out_session = healed.release();
    *out_report = report.release();
    return rc;
  });
}

int32_t phx_mc_brep_heal_report_export(const phx_mc_brep_heal_report* report,
                                       int64_t displacement_capacity,
                                       int32_t* displacement_entity_ids,
                                       double* displacement_values, int64_t open_edge_capacity,
                                       int32_t* unhealed_open_edges, int64_t reason_capacity,
                                       char* reason) {
  return phx::mc::guarded([&]() -> int32_t {
    if (report == nullptr || displacement_capacity < 0 || open_edge_capacity < 0 ||
        reason_capacity < 0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const auto& r = report->report;
    const int64_t nd = static_cast<int64_t>(r.vertex_displacements.size());
    const int64_t no = static_cast<int64_t>(r.unhealed_open_edges.size());
    const int64_t nr = static_cast<int64_t>(r.reason.size());
    if (displacement_capacity < nd || open_edge_capacity < no || reason_capacity < nr) {
      return PHX_MC_CAPACITY_EXCEEDED;
    }
    if ((nd > 0 && (displacement_entity_ids == nullptr || displacement_values == nullptr)) ||
        (no > 0 && unhealed_open_edges == nullptr) || (nr > 0 && reason == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int64_t i = 0; i < nd; ++i) {
      const auto& d = r.vertex_displacements[static_cast<std::size_t>(i)];
      displacement_entity_ids[i] = d.entity_id;
      displacement_values[i] = d.max_displacement;
    }
    if (no > 0) {
      std::memcpy(unhealed_open_edges, r.unhealed_open_edges.data(),
                  static_cast<std::size_t>(no) * sizeof(int32_t));
    }
    if (nr > 0) {
      std::memcpy(reason, r.reason.data(), static_cast<std::size_t>(nr));
    }
    return PHX_MC_OK;
  });
}

void phx_mc_brep_heal_report_free(phx_mc_brep_heal_report* report) { delete report; }

int32_t phx_mc_brep_session_export_sizes(const phx_mc_brep_session* session, int64_t sizes[10]) {
  return phx::mc::guarded([&]() -> int32_t {
    if (session == nullptr || sizes == nullptr) return PHX_MC_INVALID_ARGUMENT;
    const auto& s = session->session;
    sizes[0] = s.vertex_count();
    sizes[1] = s.edge_count();
    sizes[2] = s.coedge_count();
    sizes[3] = s.loop_count();
    sizes[4] = s.face_count();
    sizes[5] = s.shell_count();
    sizes[6] = s.solid_count();
    int64_t nuv = 0;
    for (int32_t cnt : s.coedge_uv_count())
      nuv += static_cast<int64_t>(cnt);
    sizes[7] = nuv;
    int64_t nsf = 0;
    for (int32_t cnt : s.shell_face_count())
      nsf += static_cast<int64_t>(cnt);
    sizes[8] = nsf;
    int64_t nss = 0;
    for (int32_t cnt : s.solid_shell_count())
      nss += static_cast<int64_t>(cnt);
    sizes[9] = nss;
    return PHX_MC_OK;
  });
}

int32_t phx_mc_brep_session_export_topology(const phx_mc_brep_session* session,
                                            const phx_mc_brep_session_export_arrays* arrays) {
  return phx::mc::guarded([&]() -> int32_t {
    if (session == nullptr || arrays == nullptr) return PHX_MC_INVALID_ARGUMENT;
    if (arrays->vertex_capacity < 0 || arrays->edge_capacity < 0 || arrays->coedge_capacity < 0 ||
        arrays->uv_point_capacity < 0 || arrays->loop_capacity < 0 || arrays->face_capacity < 0 ||
        arrays->shell_capacity < 0 || arrays->shell_face_capacity < 0 ||
        arrays->solid_capacity < 0 || arrays->solid_shell_capacity < 0) {
      return PHX_MC_INVALID_ARGUMENT;
    }

    const auto& s = session->session;
    const int64_t nv = s.vertex_count();
    const int64_t ne = s.edge_count();
    const int64_t nce = s.coedge_count();
    const int64_t nl = s.loop_count();
    const int64_t nf = s.face_count();
    const int64_t nsh = s.shell_count();
    const int64_t nso = s.solid_count();
    int64_t nuv = 0;
    for (int32_t cnt : s.coedge_uv_count())
      nuv += static_cast<int64_t>(cnt);
    int64_t nsf = 0;
    for (int32_t cnt : s.shell_face_count())
      nsf += static_cast<int64_t>(cnt);
    int64_t nss = 0;
    for (int32_t cnt : s.solid_shell_count())
      nss += static_cast<int64_t>(cnt);

    // Validate ALL capacities before touching any output buffer.
    if (arrays->vertex_capacity < nv || arrays->edge_capacity < ne ||
        arrays->coedge_capacity < nce || arrays->uv_point_capacity < nuv ||
        arrays->loop_capacity < nl || arrays->face_capacity < nf || arrays->shell_capacity < nsh ||
        arrays->shell_face_capacity < nsf || arrays->solid_capacity < nso ||
        arrays->solid_shell_capacity < nss) {
      return PHX_MC_CAPACITY_EXCEEDED;
    }

    // Validate ALL required pointers before writing a single byte.
    if (arrays->coedge_uv_offsets == nullptr || arrays->loop_coedge_offsets == nullptr ||
        arrays->face_loop_offsets == nullptr || arrays->shell_face_offsets == nullptr ||
        arrays->solid_shell_offsets == nullptr) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if ((nv > 0 && arrays->vertex_points == nullptr) ||
        (ne > 0 && (arrays->edge_vertices == nullptr || arrays->edge_curve_nodes == nullptr ||
                    arrays->edge_ranges == nullptr || arrays->edge_degenerate == nullptr)) ||
        (nce > 0 && (arrays->coedge_edges == nullptr || arrays->coedge_senses == nullptr)) ||
        (nuv > 0 && arrays->coedge_uv_points == nullptr) ||
        (nl > 0 && (arrays->loop_faces == nullptr || arrays->loop_is_outer == nullptr)) ||
        (nf > 0 &&
         (arrays->face_surface_nodes == nullptr || arrays->face_orientations == nullptr)) ||
        (nsh > 0 &&
         (arrays->shell_is_closed == nullptr || arrays->shell_volume_signs == nullptr)) ||
        (nsf > 0 &&
         (arrays->shell_faces == nullptr || arrays->shell_face_orientations == nullptr)) ||
        (nss > 0 && arrays->solid_shells == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }

    // All validation passed; write buffers cleanly with monotonic contiguous CSR offsets.
    if (nv > 0) {
      std::memcpy(arrays->vertex_points, s.vertex_points().data(),
                  static_cast<std::size_t>(nv) * 3 * sizeof(double));
    }
    for (int64_t i = 0; i < ne; ++i) {
      const std::size_t idx = static_cast<std::size_t>(i);
      arrays->edge_vertices[idx * 2] = s.edge_v0()[idx];
      arrays->edge_vertices[idx * 2 + 1] = s.edge_v1()[idx];
      arrays->edge_curve_nodes[idx] = s.edge_curve_node()[idx];
      arrays->edge_ranges[idx * 2] = s.edge_t0()[idx];
      arrays->edge_ranges[idx * 2 + 1] = s.edge_t1()[idx];
      arrays->edge_degenerate[idx] = s.edge_degenerate()[idx];
    }

    int64_t uv_cur = 0;
    arrays->coedge_uv_offsets[0] = 0;
    for (int64_t i = 0; i < nce; ++i) {
      const std::size_t idx = static_cast<std::size_t>(i);
      arrays->coedge_edges[idx] = s.coedge_edge()[idx];
      arrays->coedge_senses[idx] = s.coedge_sense()[idx];
      const int32_t cnt = s.coedge_uv_count()[idx];
      if (cnt > 0) {
        const std::size_t src_off = static_cast<std::size_t>(s.coedge_uv_offset()[idx]);
        std::memcpy(arrays->coedge_uv_points + static_cast<std::size_t>(uv_cur) * 2,
                    s.coedge_uv_points().data() + src_off * 2,
                    static_cast<std::size_t>(cnt) * 2 * sizeof(double));
        uv_cur += cnt;
      }
      arrays->coedge_uv_offsets[idx + 1] = uv_cur;
    }

    int64_t lce_cur = 0;
    arrays->loop_coedge_offsets[0] = 0;
    for (int64_t i = 0; i < nl; ++i) {
      const std::size_t idx = static_cast<std::size_t>(i);
      arrays->loop_faces[idx] = s.loop_face()[idx];
      arrays->loop_is_outer[idx] = s.loop_is_outer()[idx];
      lce_cur += static_cast<int64_t>(s.loop_coedge_count()[idx]);
      arrays->loop_coedge_offsets[idx + 1] = lce_cur;
    }

    int64_t fl_cur = 0;
    arrays->face_loop_offsets[0] = 0;
    for (int64_t i = 0; i < nf; ++i) {
      const std::size_t idx = static_cast<std::size_t>(i);
      arrays->face_surface_nodes[idx] = s.face_surface_node()[idx];
      arrays->face_orientations[idx] = s.face_orientation()[idx];
      fl_cur += static_cast<int64_t>(s.face_loop_count()[idx]);
      arrays->face_loop_offsets[idx + 1] = fl_cur;
    }

    int64_t sf_cur = 0;
    arrays->shell_face_offsets[0] = 0;
    for (int64_t i = 0; i < nsh; ++i) {
      const std::size_t idx = static_cast<std::size_t>(i);
      arrays->shell_is_closed[idx] = s.shell_is_closed()[idx];
      arrays->shell_volume_signs[idx] = s.shell_signed_volume_sign()[idx];
      const int32_t cnt = s.shell_face_count()[idx];
      if (cnt > 0) {
        const std::size_t src_off = static_cast<std::size_t>(s.shell_face_offset()[idx]);
        std::memcpy(arrays->shell_faces + static_cast<std::size_t>(sf_cur),
                    s.shell_faces().data() + src_off,
                    static_cast<std::size_t>(cnt) * sizeof(int32_t));
        std::memcpy(arrays->shell_face_orientations + static_cast<std::size_t>(sf_cur),
                    s.shell_face_orientations().data() + src_off,
                    static_cast<std::size_t>(cnt) * sizeof(int8_t));
        sf_cur += cnt;
      }
      arrays->shell_face_offsets[idx + 1] = sf_cur;
    }

    int64_t ss_cur = 0;
    arrays->solid_shell_offsets[0] = 0;
    for (int64_t i = 0; i < nso; ++i) {
      const std::size_t idx = static_cast<std::size_t>(i);
      const int32_t cnt = s.solid_shell_count()[idx];
      if (cnt > 0) {
        const std::size_t src_off = static_cast<std::size_t>(s.solid_shell_offset()[idx]);
        std::memcpy(arrays->solid_shells + static_cast<std::size_t>(ss_cur),
                    s.solid_shells().data() + src_off,
                    static_cast<std::size_t>(cnt) * sizeof(int32_t));
        ss_cur += cnt;
      }
      arrays->solid_shell_offsets[idx + 1] = ss_cur;
    }
    return PHX_MC_OK;
  });
}

}  // extern "C"
