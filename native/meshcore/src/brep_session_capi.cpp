// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// C-ABI adapter for BrepSession, BVH broad phase, 3D Booleans, and Krawczyk solver.

#include <cstring>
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
#include "phydrax_meshcore.h"

struct phx_mc_brep_session {
  phx::mc::brep::BrepSession session;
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
        request->loop_count < 0 || request->face_count < 0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if ((request->vertex_count > 0 && request->vertex_points == nullptr) ||
        (request->edge_count > 0 && request->edge_vertices == nullptr) ||
        (request->coedge_count > 0 &&
         (request->coedge_edges == nullptr || request->coedge_senses == nullptr)) ||
        (request->loop_count > 0 &&
         (request->loop_faces == nullptr || request->loop_coedge_offsets == nullptr ||
          request->loop_is_outer == nullptr)) ||
        (request->face_count > 0 &&
         (request->face_orientations == nullptr || request->face_loop_offsets == nullptr))) {
      return PHX_MC_INVALID_ARGUMENT;
    }

    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;

    auto handle = std::make_unique<phx_mc_brep_session>();
    auto& s = handle->session;

    for (int64_t i = 0; i < request->vertex_count; ++i) {
      const double tol =
          request->vertex_tolerances != nullptr ? request->vertex_tolerances[i] : 1e-9;
      s.add_vertex(request->vertex_points + i * 3, tol);
    }
    for (int64_t i = 0; i < request->edge_count; ++i) {
      const int32_t v0 = request->edge_vertices[i * 2];
      const int32_t v1 = request->edge_vertices[i * 2 + 1];
      const int32_t cnode =
          request->edge_curve_nodes != nullptr ? request->edge_curve_nodes[i] : -1;
      const double t0 = request->edge_ranges != nullptr ? request->edge_ranges[i * 2] : 0.0;
      const double t1 = request->edge_ranges != nullptr ? request->edge_ranges[i * 2 + 1] : 1.0;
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
        if (b < a || a < 0) return PHX_MC_INVALID_INPUT;
        uv_pts = request->coedge_uv_points + a * 2;
        uv_cnt = static_cast<int32_t>(b - a);
      }
      s.add_coedge(request->coedge_edges[i], request->coedge_senses[i], uv_pts, uv_cnt);
    }
    for (int64_t i = 0; i < request->loop_count; ++i) {
      const int64_t a = request->loop_coedge_offsets[i];
      const int64_t b = request->loop_coedge_offsets[i + 1];
      if (b < a || a < 0 || b > request->coedge_count) return PHX_MC_INVALID_INPUT;
      s.add_loop(request->loop_faces[i], a, static_cast<int32_t>(b - a),
                 request->loop_is_outer[i] != 0);
    }
    const double default_periods[2] = {0.0, 0.0};
    const double default_domain[4] = {-1e30, 1e30, -1e30, 1e30};
    for (int64_t i = 0; i < request->face_count; ++i) {
      const int64_t a = request->face_loop_offsets[i];
      const int64_t b = request->face_loop_offsets[i + 1];
      if (b < a || a < 0 || b > request->loop_count) return PHX_MC_INVALID_INPUT;
      const int32_t snode =
          request->face_surface_nodes != nullptr ? request->face_surface_nodes[i] : -1;
      const double* periods =
          request->face_periods != nullptr ? request->face_periods + i * 2 : default_periods;
      const double* domain =
          request->face_uv_domains != nullptr ? request->face_uv_domains + i * 4 : default_domain;
      const bool planar =
          request->face_is_planar != nullptr ? (request->face_is_planar[i] != 0) : false;
      const double* pnorm =
          (planar && request->face_plane_normals != nullptr) ? request->face_plane_normals + i * 3
                                                             : nullptr;
      const double poff =
          (planar && request->face_plane_offsets != nullptr) ? request->face_plane_offsets[i] : 0.0;
      const double* bmin =
          request->face_bboxes != nullptr ? request->face_bboxes + i * 6 : nullptr;
      const double* bmax =
          request->face_bboxes != nullptr ? request->face_bboxes + i * 6 + 3 : nullptr;
      s.add_face(snode, request->face_orientations[i], periods, domain, a,
                 static_cast<int32_t>(b - a), planar, pnorm, poff, bmin, bmax);
    }

    const int32_t workers = request->parallelism > 0 ? request->parallelism : 1;
    const int32_t rc = request->reconstruct_shells != 0
                           ? s.reconstruct_shells(nullptr, workers)
                           : s.commit();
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
    if (a == nullptr || pair_count == nullptr || pair_capacity < 0) {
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
      pairs[i * 2] = found[static_cast<std::size_t>(i)].a;
      pairs[i * 2 + 1] = found[static_cast<std::size_t>(i)].b;
    }
    return PHX_MC_OK;
  });
}

int32_t phx_mc_brep_session_locate_points(const phx_mc_brep_session* session, int64_t point_count,
                                          const double* points, double boundary_tolerance,
                                          int32_t parallelism, int32_t* solid_ids,
                                          int32_t* face_ids, int8_t* statuses) {
  return phx::mc::guarded([&]() -> int32_t {
    if (session == nullptr || point_count < 0) return PHX_MC_INVALID_ARGUMENT;
    if (point_count > 0 &&
        (points == nullptr || solid_ids == nullptr || face_ids == nullptr ||
         statuses == nullptr)) {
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
    if (a == nullptr || b == nullptr || out_session == nullptr || out_boolean_status == nullptr) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (op < 0 || op > 3) return PHX_MC_INVALID_ARGUMENT;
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
    *out_session = handle.release();
    return PHX_MC_OK;
  });
}

int32_t phx_mc_brep_session_total_volume(const phx_mc_brep_session* session, double* total_volume) {
  return phx::mc::guarded([&]() -> int32_t {
    if (session == nullptr || total_volume == nullptr) return PHX_MC_INVALID_ARGUMENT;
    *total_volume = session->session.total_volume();
    return PHX_MC_OK;
  });
}

int32_t phx_mc_invert_small_matrices(int64_t count, int32_t dim, const double* matrices,
                                     double* inverses) {
  return phx::mc::guarded([&]() -> int32_t {
    if (count < 0 || dim < 1 || dim > phx::mc::cad::kMaxKrawczykDim) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (count > 0 && (matrices == nullptr || inverses == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    const int64_t stride = static_cast<int64_t>(dim) * static_cast<int64_t>(dim);
    for (int64_t i = 0; i < count; ++i) {
      const double* m = matrices + i * stride;
      double* inv = inverses + i * stride;
      if (!phx::mc::cad::invert_dense_matrix(dim, m, inv)) {
        std::memset(inv, 0, static_cast<std::size_t>(stride) * sizeof(double));
      }
    }
    return PHX_MC_OK;
  });
}

int32_t phx_mc_cad_isolate_curve_surface(
    const phx_mc_cad_model* model, int32_t curve_node, double t_lo, double t_hi, int32_t surf_node,
    const double uv_lo[2], const double uv_hi[2], const double* coeff_lo, const double* coeff_hi,
    int64_t coeff_count, int32_t max_depth, int32_t max_boxes, double min_width,
    int32_t parallelism, int64_t root_capacity, phx_mc_krawczyk_root_row* roots,
    int64_t* root_count, int64_t* unresolved_count) {
  return phx::mc::guarded([&]() -> int32_t {
    if (model == nullptr || uv_lo == nullptr || uv_hi == nullptr || root_count == nullptr ||
        root_capacity < 0) {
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
    if (model == nullptr || b1_lo == nullptr || b1_hi == nullptr || b2_lo == nullptr ||
        b2_hi == nullptr || q_start == nullptr || chart_count == nullptr || chart_capacity < 0) {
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
    if (input == nullptr || request == nullptr || out_session == nullptr ||
        out_report == nullptr || summary == nullptr) {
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
    const int32_t rc = phx::mc::cad::heal_brep_session(input->session, opts, healed->session,
                                                       report->report);
    if (rc != PHX_MC_OK && rc != PHX_MC_UNRESOLVED) return rc;

    const auto& r = report->report;
    std::memset(summary, 0, sizeof(*summary));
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
    if (report == nullptr) return PHX_MC_INVALID_ARGUMENT;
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
    sizes[7] = static_cast<int64_t>(s.coedge_uv_points().size() / 2);
    sizes[8] = static_cast<int64_t>(s.shell_faces().size());
    sizes[9] = static_cast<int64_t>(s.solid_shells().size());
    return PHX_MC_OK;
  });
}

int32_t phx_mc_brep_session_export_topology(const phx_mc_brep_session* session,
                                            const phx_mc_brep_session_export_arrays* arrays) {
  return phx::mc::guarded([&]() -> int32_t {
    if (session == nullptr || arrays == nullptr) return PHX_MC_INVALID_ARGUMENT;
    const auto& s = session->session;
    const int64_t nv = s.vertex_count();
    const int64_t ne = s.edge_count();
    const int64_t nce = s.coedge_count();
    const int64_t nl = s.loop_count();
    const int64_t nf = s.face_count();
    const int64_t nsh = s.shell_count();
    const int64_t nso = s.solid_count();
    const int64_t nuv = static_cast<int64_t>(s.coedge_uv_points().size() / 2);
    const int64_t nsf = static_cast<int64_t>(s.shell_faces().size());
    const int64_t nss = static_cast<int64_t>(s.solid_shells().size());

    if (arrays->vertex_capacity < nv || arrays->edge_capacity < ne ||
        arrays->coedge_capacity < nce || arrays->uv_point_capacity < nuv ||
        arrays->loop_capacity < nl || arrays->face_capacity < nf ||
        arrays->shell_capacity < nsh || arrays->shell_face_capacity < nsf ||
        arrays->solid_capacity < nso || arrays->solid_shell_capacity < nss) {
      return PHX_MC_CAPACITY_EXCEEDED;
    }

    if (nv > 0) {
      if (arrays->vertex_points == nullptr) return PHX_MC_INVALID_ARGUMENT;
      std::memcpy(arrays->vertex_points, s.vertex_points().data(),
                  static_cast<std::size_t>(nv * 3) * sizeof(double));
    }
    if (ne > 0) {
      if (arrays->edge_vertices == nullptr || arrays->edge_curve_nodes == nullptr ||
          arrays->edge_ranges == nullptr || arrays->edge_degenerate == nullptr) {
        return PHX_MC_INVALID_ARGUMENT;
      }
      for (int64_t i = 0; i < ne; ++i) {
        const auto idx = static_cast<std::size_t>(i);
        arrays->edge_vertices[i * 2] = s.edge_v0()[idx];
        arrays->edge_vertices[i * 2 + 1] = s.edge_v1()[idx];
        arrays->edge_curve_nodes[i] = s.edge_curve_node()[idx];
        arrays->edge_ranges[i * 2] = s.edge_t0()[idx];
        arrays->edge_ranges[i * 2 + 1] = s.edge_t1()[idx];
        arrays->edge_degenerate[i] = s.edge_degenerate()[idx];
      }
    }
    if (arrays->coedge_uv_offsets == nullptr || arrays->loop_coedge_offsets == nullptr ||
        arrays->face_loop_offsets == nullptr || arrays->shell_face_offsets == nullptr ||
        arrays->solid_shell_offsets == nullptr) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (nce > 0 && (arrays->coedge_edges == nullptr || arrays->coedge_senses == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    int64_t uv_cur = 0;
    arrays->coedge_uv_offsets[0] = 0;
    for (int64_t i = 0; i < nce; ++i) {
      const auto idx = static_cast<std::size_t>(i);
      arrays->coedge_edges[i] = s.coedge_edge()[idx];
      arrays->coedge_senses[i] = s.coedge_sense()[idx];
      const int32_t cnt = s.coedge_uv_count()[idx];
      if (cnt > 0) {
        if (arrays->coedge_uv_points == nullptr) return PHX_MC_INVALID_ARGUMENT;
        const int64_t src_off = s.coedge_uv_offset()[idx];
        std::memcpy(arrays->coedge_uv_points + uv_cur * 2,
                    s.coedge_uv_points().data() + src_off * 2,
                    static_cast<std::size_t>(cnt * 2) * sizeof(double));
        uv_cur += cnt;
      }
      arrays->coedge_uv_offsets[i + 1] = uv_cur;
    }
    if (nl > 0 && (arrays->loop_faces == nullptr || arrays->loop_is_outer == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    arrays->loop_coedge_offsets[0] = 0;
    for (int64_t i = 0; i < nl; ++i) {
      const auto idx = static_cast<std::size_t>(i);
      arrays->loop_faces[i] = s.loop_face()[idx];
      arrays->loop_is_outer[i] = s.loop_is_outer()[idx];
      arrays->loop_coedge_offsets[i] = s.loop_coedge_offset()[idx];
      arrays->loop_coedge_offsets[i + 1] =
          s.loop_coedge_offset()[idx] + s.loop_coedge_count()[idx];
    }
    if (nf > 0 && (arrays->face_surface_nodes == nullptr || arrays->face_orientations == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    arrays->face_loop_offsets[0] = 0;
    for (int64_t i = 0; i < nf; ++i) {
      const auto idx = static_cast<std::size_t>(i);
      arrays->face_surface_nodes[i] = s.face_surface_node()[idx];
      arrays->face_orientations[i] = s.face_orientation()[idx];
      arrays->face_loop_offsets[i] = s.face_loop_offset()[idx];
      arrays->face_loop_offsets[i + 1] = s.face_loop_offset()[idx] + s.face_loop_count()[idx];
    }
    if (nsh > 0 && (arrays->shell_is_closed == nullptr || arrays->shell_volume_signs == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    arrays->shell_face_offsets[0] = 0;
    for (int64_t i = 0; i < nsh; ++i) {
      const auto idx = static_cast<std::size_t>(i);
      arrays->shell_is_closed[i] = s.shell_is_closed()[idx];
      arrays->shell_volume_signs[i] = s.shell_signed_volume_sign()[idx];
      arrays->shell_face_offsets[i] = s.shell_face_offset()[idx];
      arrays->shell_face_offsets[i + 1] =
          s.shell_face_offset()[idx] + s.shell_face_count()[idx];
    }
    if (nsf > 0) {
      if (arrays->shell_faces == nullptr || arrays->shell_face_orientations == nullptr) {
        return PHX_MC_INVALID_ARGUMENT;
      }
      std::memcpy(arrays->shell_faces, s.shell_faces().data(),
                  static_cast<std::size_t>(nsf) * sizeof(int32_t));
      std::memcpy(arrays->shell_face_orientations, s.shell_face_orientations().data(),
                  static_cast<std::size_t>(nsf) * sizeof(int8_t));
    }
    arrays->solid_shell_offsets[0] = 0;
    for (int64_t i = 0; i < nso; ++i) {
      const auto idx = static_cast<std::size_t>(i);
      arrays->solid_shell_offsets[i] = s.solid_shell_offset()[idx];
      arrays->solid_shell_offsets[i + 1] =
          s.solid_shell_offset()[idx] + s.solid_shell_count()[idx];
    }
    if (nss > 0) {
      if (arrays->solid_shells == nullptr) return PHX_MC_INVALID_ARGUMENT;
      std::memcpy(arrays->solid_shells, s.solid_shells().data(),
                  static_cast<std::size_t>(nss) * sizeof(int32_t));
    }
    return PHX_MC_OK;
  });
}

}  // extern "C"
