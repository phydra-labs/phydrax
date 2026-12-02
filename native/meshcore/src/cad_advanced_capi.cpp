// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// C-ABI adapters for native SSI, Rolling-Ball Blends, and P-Curve Recovery.

#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

#include "cad_blend.hpp"
#include "cad_geometry.hpp"
#include "cad_pcurve_recover.hpp"
#include "cad_ssi.hpp"
#include "capi_guard.hpp"
#include "floating_point_mode.hpp"
#include "phx_cadcore.h"

namespace {

constexpr double kZeroCoeffSentinel = 0.0;

// Validates optional caller-supplied coefficient bounds without altering them; when omitted
// (both pointers null and count 0), falls back to the model's exact node_reals bank (using a
// non-null sentinel for valid 0-real models so downstream null checks accept count == 0).
bool resolve_capi_coeffs(const phx_mc_cad_model& model, const double* req_lo, const double* req_hi,
                         int64_t req_count, const double*& out_lo, const double*& out_hi,
                         int64_t& out_count) noexcept {
  if (req_count < 0) return false;
  if ((req_lo != nullptr) != (req_hi != nullptr)) return false;
  if (req_count > 0 && (req_lo == nullptr || req_hi == nullptr)) return false;
  if (req_lo != nullptr) {
    for (int64_t i = 0; i < req_count; ++i) {
      if (!std::isfinite(req_lo[i]) || !std::isfinite(req_hi[i]) || !(req_lo[i] <= req_hi[i])) {
        return false;
      }
    }
    out_lo = req_lo;
    out_hi = req_hi;
    out_count = req_count;
    return true;
  }
  const int64_t total_reals = (model.node_count > 0 && model.node_real_offsets != nullptr)
                                  ? model.node_real_offsets[model.node_count]
                                  : 0;
  if (total_reals < 0) return false;
  out_count = total_reals;
  if (total_reals == 0) {
    out_lo = &kZeroCoeffSentinel;
    out_hi = &kZeroCoeffSentinel;
  } else {
    out_lo = model.node_reals;
    out_hi = model.node_reals;
  }
  return out_lo != nullptr && out_hi != nullptr;
}

bool optional_positive_double(double raw, double fallback, double& out) noexcept {
  if (!std::isfinite(raw) || raw < 0.0) return false;
  out = (raw > 0.0) ? raw : fallback;
  return true;
}

bool optional_positive_i32(int32_t raw, int32_t fallback, int32_t& out) noexcept {
  if (raw < 0) return false;
  out = (raw > 0) ? raw : fallback;
  return true;
}

}  // namespace

struct phx_mc_cad_ssi_result {
  phx::mc::cad::SsiResult result;
};

struct phx_mc_cad_blend_result {
  phx::mc::cad::BlendRibbonResult result;
};

struct phx_mc_cad_pcurve_result {
  phx::mc::cad::PCurveRecoverResult result;
};

extern "C" {

// -------------------------------------------------- Native Surface-Surface Intersection

int32_t phx_mc_cad_intersect_surfaces(const phx_mc_cad_ssi_request* request,
                                      phx_mc_cad_ssi_result** out_result,
                                      phx_mc_cad_ssi_summary* summary) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_result != nullptr) *out_result = nullptr;
    if (summary != nullptr) std::memset(summary, 0, sizeof(*summary));
    if (request == nullptr || request->model == nullptr || out_result == nullptr ||
        summary == nullptr) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;

    phx::mc::cad::SsiOptions opts{};
    int32_t workers_i32 = 1;
    if (!optional_positive_double(request->step_size, 0.05, opts.step_size) ||
        !optional_positive_i32(request->max_steps, 4096, opts.max_steps) ||
        !optional_positive_i32(request->max_depth, 14, opts.max_depth) ||
        !optional_positive_i32(request->max_boxes, 4096, opts.max_boxes) ||
        !optional_positive_double(request->fit_position_tolerance, 1e-6,
                                  opts.fit_position_tolerance) ||
        !optional_positive_double(request->fit_angular_tolerance, 1e-4,
                                  opts.fit_angular_tolerance) ||
        !optional_positive_i32(request->parallelism, 1, workers_i32)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    opts.fit_splines = request->fit_splines != 0;
    opts.parallelism = static_cast<uint32_t>(workers_i32);

    phx::mc::cad::CadGeometry geom;
    const int32_t bind_rc = geom.bind(*request->model);
    if (bind_rc != PHX_MC_OK) return bind_rc;

    const double* clo = nullptr;
    const double* chi = nullptr;
    int64_t ccount = 0;
    if (!resolve_capi_coeffs(*request->model, request->coeff_lo, request->coeff_hi,
                             request->coeff_count, clo, chi, ccount)) {
      return PHX_MC_INVALID_ARGUMENT;
    }

    auto handle = std::make_unique<phx_mc_cad_ssi_result>();
    const int32_t rc = phx::mc::cad::intersect_surfaces(
        geom, request->surf1, request->b1_lo, request->b1_hi, request->p1, request->surf2,
        request->b2_lo, request->b2_hi, request->p2, clo, chi, ccount, opts, handle->result);
    if (rc != PHX_MC_OK && rc != PHX_MC_UNRESOLVED) return rc;

    const auto& r = handle->result;
    summary->status = static_cast<int32_t>(r.status);
    summary->overlap_coincident = r.overlap.coincident ? 1 : 0;
    summary->overlap_normal_sign = r.overlap.normal_sign;
    summary->overlap_max_residual_upper = r.overlap.max_residual_upper;
    summary->branch_count = static_cast<int64_t>(r.branches.size());
    int64_t total_charts = 0;
    int64_t total_knots = 0;
    int64_t total_ctrl = 0;
    for (const auto& b : r.branches) {
      total_charts += static_cast<int64_t>(b.branch.charts.size());
      if (b.has_fitted) {
        total_knots += static_cast<int64_t>(b.fitted.knots.size());
        total_ctrl += static_cast<int64_t>(b.fitted.ctrl_3d.size() / 3);
      }
    }
    summary->total_chart_count = total_charts;
    summary->total_knot_count = total_knots;
    summary->total_ctrl_count = total_ctrl;
    summary->singularity_count = static_cast<int64_t>(r.singularities.size());
    summary->unresolved_count = static_cast<int64_t>(r.unresolved.size());

    *out_result = handle.release();
    return rc;
  });
}

int32_t phx_mc_cad_ssi_export(const phx_mc_cad_ssi_result* result, int64_t branch_capacity,
                              phx_mc_cad_ssi_branch_row* branches, int64_t chart_capacity,
                              phx_mc_ssi_chart_row* charts, int64_t knot_capacity, double* knots,
                              int64_t ctrl_capacity, double* ctrl_3d, double* ctrl_uv1,
                              double* ctrl_uv2, int64_t singularity_capacity,
                              phx_mc_cad_ssi_singularity_row* singularities,
                              int64_t unresolved_capacity,
                              phx_mc_cad_ssi_unresolved_row* unresolved) {
  return phx::mc::guarded([&]() -> int32_t {
    if (result == nullptr || branch_capacity < 0 || chart_capacity < 0 || knot_capacity < 0 ||
        ctrl_capacity < 0 || singularity_capacity < 0 || unresolved_capacity < 0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const auto& r = result->result;
    const int64_t nb = static_cast<int64_t>(r.branches.size());
    const int64_t ns = static_cast<int64_t>(r.singularities.size());
    const int64_t nu = static_cast<int64_t>(r.unresolved.size());
    int64_t nc = 0;
    int64_t nk = 0;
    int64_t np = 0;
    for (const auto& b : r.branches) {
      nc += static_cast<int64_t>(b.branch.charts.size());
      if (b.has_fitted) {
        nk += static_cast<int64_t>(b.fitted.knots.size());
        np += static_cast<int64_t>(b.fitted.ctrl_3d.size() / 3);
      }
    }
    if (branch_capacity < nb || chart_capacity < nc || knot_capacity < nk || ctrl_capacity < np ||
        singularity_capacity < ns || unresolved_capacity < nu) {
      return PHX_MC_CAPACITY_EXCEEDED;
    }
    if ((nb > 0 && branches == nullptr) || (nc > 0 && charts == nullptr) ||
        (nk > 0 && knots == nullptr) ||
        (np > 0 && (ctrl_3d == nullptr || ctrl_uv1 == nullptr || ctrl_uv2 == nullptr)) ||
        (ns > 0 && singularities == nullptr) || (nu > 0 && unresolved == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }

    int64_t chart_off = 0;
    int64_t knot_off = 0;
    int64_t ctrl_off = 0;
    for (int64_t i = 0; i < nb; ++i) {
      const auto& b = r.branches[static_cast<std::size_t>(i)];
      phx_mc_cad_ssi_branch_row brow{};
      brow.chart_offset = chart_off;
      brow.chart_count = static_cast<int64_t>(b.branch.charts.size());
      brow.closed = b.branch.closed ? 1 : 0;
      brow.complete = b.branch.complete ? 1 : 0;
      brow.start_singularity = b.start_singularity;
      brow.end_singularity = b.end_singularity;
      brow.has_fitted = b.has_fitted ? 1 : 0;
      brow.fitted_degree = b.has_fitted ? b.fitted.degree : 0;
      brow.fitted_certified = (b.has_fitted && b.fitted.certified) ? 1 : 0;
      brow.knot_offset = knot_off;
      brow.knot_count = b.has_fitted ? static_cast<int64_t>(b.fitted.knots.size()) : 0;
      brow.ctrl_offset = ctrl_off;
      brow.ctrl_count = b.has_fitted ? static_cast<int64_t>(b.fitted.ctrl_3d.size() / 3) : 0;
      brow.certified_position_bound = b.fitted.certified_position_bound;
      brow.certified_angular_bound = b.fitted.certified_angular_bound;
      branches[i] = brow;

      for (const auto& c : b.branch.charts) {
        phx_mc_ssi_chart_row crow{};
        crow.axis = c.axis;
        std::memcpy(crow.start, c.start, sizeof(crow.start));
        std::memcpy(crow.end, c.end, sizeof(crow.end));
        std::memcpy(crow.lower, c.lower, sizeof(crow.lower));
        std::memcpy(crow.upper, c.upper, sizeof(crow.upper));
        std::memcpy(crow.preconditioner, c.preconditioner, sizeof(crow.preconditioner));
        crow.contraction = c.contraction;
        charts[chart_off++] = crow;
      }
      if (b.has_fitted) {
        const auto klen = static_cast<int64_t>(b.fitted.knots.size());
        if (klen > 0) {
          std::memcpy(knots + knot_off, b.fitted.knots.data(),
                      static_cast<std::size_t>(klen) * sizeof(double));
          knot_off += klen;
        }
        const auto plen = static_cast<int64_t>(b.fitted.ctrl_3d.size() / 3);
        if (plen > 0) {
          std::memcpy(ctrl_3d + ctrl_off * 3, b.fitted.ctrl_3d.data(),
                      static_cast<std::size_t>(plen * 3) * sizeof(double));
          std::memcpy(ctrl_uv1 + ctrl_off * 2, b.fitted.ctrl_uv1.data(),
                      static_cast<std::size_t>(plen * 2) * sizeof(double));
          std::memcpy(ctrl_uv2 + ctrl_off * 2, b.fitted.ctrl_uv2.data(),
                      static_cast<std::size_t>(plen * 2) * sizeof(double));
          ctrl_off += plen;
        }
      }
    }

    for (int64_t i = 0; i < ns; ++i) {
      const auto& s = r.singularities[static_cast<std::size_t>(i)];
      phx_mc_cad_ssi_singularity_row srow{};
      srow.kind = static_cast<int32_t>(s.kind);
      srow.certified = s.certified ? 1 : 0;
      std::memcpy(srow.q, s.q, sizeof(srow.q));
      std::memcpy(srow.point, s.point, sizeof(srow.point));
      std::memcpy(srow.normal, s.normal, sizeof(srow.normal));
      std::memcpy(srow.branch_tangents, s.branch_tangents, sizeof(srow.branch_tangents));
      singularities[i] = srow;
    }

    for (int64_t i = 0; i < nu; ++i) {
      const auto& u = r.unresolved[static_cast<std::size_t>(i)];
      phx_mc_cad_ssi_unresolved_row urow{};
      std::memcpy(urow.lo, u.lo, sizeof(urow.lo));
      std::memcpy(urow.hi, u.hi, sizeof(urow.hi));
      urow.depth = u.depth;
      urow.loop_free = u.loop_free ? 1 : 0;
      unresolved[i] = urow;
    }
    return PHX_MC_OK;
  });
}

void phx_mc_cad_ssi_free(phx_mc_cad_ssi_result* result) { delete result; }

// -------------------------------------------------- Rolling-Ball Blends

int32_t phx_mc_cad_trace_blend_ribbon(const phx_mc_cad_blend_request* request,
                                      phx_mc_cad_blend_result** out_result,
                                      phx_mc_cad_blend_summary* summary) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_result != nullptr) *out_result = nullptr;
    if (summary != nullptr) std::memset(summary, 0, sizeof(*summary));
    if (request == nullptr || request->model == nullptr || out_result == nullptr ||
        summary == nullptr) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (request->profile_kind < 0 || request->profile_kind > 3 || request->radius_law_kind < 0 ||
        request->radius_law_kind > 3) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (request->radius_knot_count < 0 || request->radius_ctrl_count < 0 ||
        request->radius_degree < 0 ||
        (request->radius_knot_count > 0 && request->radius_knots == nullptr) ||
        (request->radius_ctrl_count > 0 && request->radius_ctrl_values == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if ((request->sign1 != 0 && request->sign1 != 1 && request->sign1 != -1) ||
        (request->sign2 != 0 && request->sign2 != 1 && request->sign2 != -1)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;

    phx::mc::cad::BlendOptions opts{};
    int32_t workers_i32 = 1;
    if (!optional_positive_i32(request->radius_degree, 3, opts.radius_law.degree) ||
        !optional_positive_i32(request->min_samples, 17, opts.min_samples) ||
        !optional_positive_i32(request->max_samples, 129, opts.max_samples) ||
        !optional_positive_double(request->position_tolerance, 1e-6, opts.position_tolerance) ||
        !optional_positive_double(request->angular_tolerance, 1e-4, opts.angular_tolerance) ||
        !optional_positive_double(request->curvature_safety_factor, 0.99,
                                  opts.curvature_safety_factor) ||
        !optional_positive_i32(request->parallelism, 1, workers_i32)) {
      return PHX_MC_INVALID_ARGUMENT;
    }

    phx::mc::cad::CadGeometry geom;
    const int32_t bind_rc = geom.bind(*request->model);
    if (bind_rc != PHX_MC_OK) return bind_rc;

    const double* clo = nullptr;
    const double* chi = nullptr;
    int64_t ccount = 0;
    if (!resolve_capi_coeffs(*request->model, request->coeff_lo, request->coeff_hi,
                             request->coeff_count, clo, chi, ccount)) {
      return PHX_MC_INVALID_ARGUMENT;
    }

    phx::mc::cad::BlendGuide guide{};
    guide.edge_node = request->edge_node;
    guide.edge_t0 = request->edge_t0;
    guide.edge_t1 = request->edge_t1;
    std::memcpy(guide.domain1_lo, request->domain1_lo, sizeof(guide.domain1_lo));
    std::memcpy(guide.domain1_hi, request->domain1_hi, sizeof(guide.domain1_hi));
    std::memcpy(guide.domain2_lo, request->domain2_lo, sizeof(guide.domain2_lo));
    std::memcpy(guide.domain2_hi, request->domain2_hi, sizeof(guide.domain2_hi));
    guide.has_seed_start = request->has_seed_start != 0;
    guide.has_seed_end = request->has_seed_end != 0;
    std::memcpy(guide.seed_uv1_start, request->seed_uv1_start, sizeof(guide.seed_uv1_start));
    std::memcpy(guide.seed_uv2_start, request->seed_uv2_start, sizeof(guide.seed_uv2_start));
    std::memcpy(guide.seed_uv1_end, request->seed_uv1_end, sizeof(guide.seed_uv1_end));
    std::memcpy(guide.seed_uv2_end, request->seed_uv2_end, sizeof(guide.seed_uv2_end));

    opts.profile = static_cast<phx::mc::cad::BlendProfileKind>(request->profile_kind);
    opts.radius_law.kind = static_cast<phx::mc::cad::RadiusLawKind>(request->radius_law_kind);
    opts.radius_law.r0 = request->r0;
    opts.radius_law.r1 = request->r1;
    opts.radius_law.dr0 = request->dr0;
    opts.radius_law.dr1 = request->dr1;
    if (request->radius_knot_count > 0) {
      opts.radius_law.knots.assign(request->radius_knots,
                                   request->radius_knots + request->radius_knot_count);
    }
    if (request->radius_ctrl_count > 0) {
      opts.radius_law.control_values.assign(
          request->radius_ctrl_values, request->radius_ctrl_values + request->radius_ctrl_count);
    }
    opts.chamfer_d1 = request->chamfer_d1;
    opts.chamfer_d2 = request->chamfer_d2;
    opts.chamfer_angle = request->chamfer_angle;
    opts.sign1 = request->sign1 != 0 ? request->sign1 : static_cast<int8_t>(1);
    opts.sign2 = request->sign2 != 0 ? request->sign2 : static_cast<int8_t>(1);
    opts.parallelism = static_cast<uint32_t>(workers_i32);

    auto handle = std::make_unique<phx_mc_cad_blend_result>();
    handle->result = phx::mc::cad::trace_rolling_ball_ribbon(geom, request->surf1, request->surf2,
                                                             guide, opts, clo, chi, ccount);

    const auto& r = handle->result;
    summary->status = static_cast<int32_t>(r.status);
    summary->regularity_certified = r.regularity_certified ? 1 : 0;
    summary->non_self_intersection_certified = r.non_self_intersection_certified ? 1 : 0;
    summary->u_degree = r.ribbon.u_degree;
    summary->v_degree = r.ribbon.v_degree;
    summary->num_u = r.ribbon.num_u;
    summary->num_v = r.ribbon.num_v;
    summary->rail1_degree = r.rail1.degree;
    summary->rail2_degree = r.rail2.degree;
    summary->spine_degree = r.spine_curve.degree;
    summary->u_knot_count = static_cast<int64_t>(r.ribbon.u_knots.size());
    summary->v_knot_count = static_cast<int64_t>(r.ribbon.v_knots.size());
    summary->rail1_knot_count = static_cast<int64_t>(r.rail1.knots.size());
    summary->rail1_ctrl_count = static_cast<int64_t>(r.rail1.count);
    summary->rail2_knot_count = static_cast<int64_t>(r.rail2.knots.size());
    summary->rail2_ctrl_count = static_cast<int64_t>(r.rail2.count);
    summary->spine_knot_count = static_cast<int64_t>(r.spine_curve.knots.size());
    summary->spine_ctrl_count = static_cast<int64_t>(r.spine_curve.count);
    summary->sample_count = static_cast<int64_t>(r.samples.size());
    summary->reason_length = static_cast<int64_t>(r.reason.size());
    summary->failure_s = r.failure_s;
    summary->certified_position_bound = r.certified_position_bound;
    summary->certified_g1_angle_bound = r.certified_g1_angle_bound;
    summary->certified_g2_curvature_bound = r.certified_g2_curvature_bound;
    summary->max_radius_curvature_product = r.max_radius_curvature_product;
    summary->minimum_jacobian_lower_bound = r.minimum_jacobian_lower_bound;

    *out_result = handle.release();
    return PHX_MC_OK;
  });
}

int32_t phx_mc_cad_blend_export(const phx_mc_cad_blend_result* result,
                                const phx_mc_cad_blend_export_arrays* arrays) {
  return phx::mc::guarded([&]() -> int32_t {
    if (result == nullptr || arrays == nullptr || arrays->u_knot_capacity < 0 ||
        arrays->v_knot_capacity < 0 || arrays->ctrl_capacity < 0 ||
        arrays->rail1_knot_capacity < 0 || arrays->rail1_ctrl_capacity < 0 ||
        arrays->rail2_knot_capacity < 0 || arrays->rail2_ctrl_capacity < 0 ||
        arrays->spine_knot_capacity < 0 || arrays->spine_ctrl_capacity < 0 ||
        arrays->sample_capacity < 0 || arrays->reason_capacity < 0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const auto& r = result->result;
    const int64_t nu_k = static_cast<int64_t>(r.ribbon.u_knots.size());
    const int64_t nv_k = static_cast<int64_t>(r.ribbon.v_knots.size());
    const int64_t nctrl =
        static_cast<int64_t>(r.ribbon.num_u) * static_cast<int64_t>(r.ribbon.num_v);
    const int64_t r1k = static_cast<int64_t>(r.rail1.knots.size());
    const int64_t r1c = static_cast<int64_t>(r.rail1.count);
    const int64_t r2k = static_cast<int64_t>(r.rail2.knots.size());
    const int64_t r2c = static_cast<int64_t>(r.rail2.count);
    const int64_t spk = static_cast<int64_t>(r.spine_curve.knots.size());
    const int64_t spc = static_cast<int64_t>(r.spine_curve.count);
    const int64_t nsamp = static_cast<int64_t>(r.samples.size());
    const int64_t rlen = static_cast<int64_t>(r.reason.size());

    if (arrays->u_knot_capacity < nu_k || arrays->v_knot_capacity < nv_k ||
        arrays->ctrl_capacity < nctrl || arrays->rail1_knot_capacity < r1k ||
        arrays->rail1_ctrl_capacity < r1c || arrays->rail2_knot_capacity < r2k ||
        arrays->rail2_ctrl_capacity < r2c || arrays->spine_knot_capacity < spk ||
        arrays->spine_ctrl_capacity < spc || arrays->sample_capacity < nsamp ||
        arrays->reason_capacity < rlen) {
      return PHX_MC_CAPACITY_EXCEEDED;
    }

    auto copy_vec = [](const std::vector<double>& src, double* dst) {
      if (!src.empty()) {
        std::memcpy(dst, src.data(), src.size() * sizeof(double));
      }
    };
    if (nu_k > 0 && arrays->u_knots == nullptr) return PHX_MC_INVALID_ARGUMENT;
    if (nv_k > 0 && arrays->v_knots == nullptr) return PHX_MC_INVALID_ARGUMENT;
    if (nctrl > 0 && (arrays->control_points == nullptr || arrays->weights == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (r1k > 0 && arrays->rail1_knots == nullptr) return PHX_MC_INVALID_ARGUMENT;
    if (r1c > 0 && (arrays->rail1_ctrl_3d == nullptr || arrays->rail1_ctrl_uv == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (r2k > 0 && arrays->rail2_knots == nullptr) return PHX_MC_INVALID_ARGUMENT;
    if (r2c > 0 && (arrays->rail2_ctrl_3d == nullptr || arrays->rail2_ctrl_uv == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (spk > 0 && arrays->spine_knots == nullptr) return PHX_MC_INVALID_ARGUMENT;
    if (spc > 0 && arrays->spine_ctrl_3d == nullptr) return PHX_MC_INVALID_ARGUMENT;
    if (nsamp > 0 && arrays->samples == nullptr) return PHX_MC_INVALID_ARGUMENT;
    if (rlen > 0 && arrays->reason == nullptr) return PHX_MC_INVALID_ARGUMENT;

    copy_vec(r.ribbon.u_knots, arrays->u_knots);
    copy_vec(r.ribbon.v_knots, arrays->v_knots);
    copy_vec(r.ribbon.control_points, arrays->control_points);
    copy_vec(r.ribbon.weights, arrays->weights);
    copy_vec(r.rail1.knots, arrays->rail1_knots);
    copy_vec(r.rail1.ctrl_3d, arrays->rail1_ctrl_3d);
    copy_vec(r.rail1.ctrl_uv, arrays->rail1_ctrl_uv);
    copy_vec(r.rail2.knots, arrays->rail2_knots);
    copy_vec(r.rail2.ctrl_3d, arrays->rail2_ctrl_3d);
    copy_vec(r.rail2.ctrl_uv, arrays->rail2_ctrl_uv);
    copy_vec(r.spine_curve.knots, arrays->spine_knots);
    copy_vec(r.spine_curve.ctrl_3d, arrays->spine_ctrl_3d);

    for (int64_t i = 0; i < nsamp; ++i) {
      const auto& s = r.samples[static_cast<std::size_t>(i)];
      phx_mc_cad_blend_sample_row row{};
      row.s = s.s;
      std::memcpy(row.spine, s.spine, sizeof(row.spine));
      std::memcpy(row.p1, s.p1, sizeof(row.p1));
      std::memcpy(row.p2, s.p2, sizeof(row.p2));
      std::memcpy(row.uv1, s.uv1, sizeof(row.uv1));
      std::memcpy(row.uv2, s.uv2, sizeof(row.uv2));
      std::memcpy(row.n1, s.n1, sizeof(row.n1));
      std::memcpy(row.n2, s.n2, sizeof(row.n2));
      row.radius = s.radius;
      row.kappa1_max = s.kappa1_max;
      row.kappa2_max = s.kappa2_max;
      row.krawczyk_certified = s.krawczyk_certified ? 1 : 0;
      arrays->samples[i] = row;
    }
    if (rlen > 0) {
      std::memcpy(arrays->reason, r.reason.data(), static_cast<std::size_t>(rlen));
    }
    return PHX_MC_OK;
  });
}

void phx_mc_cad_blend_free(phx_mc_cad_blend_result* result) { delete result; }

// -------------------------------------------------- Certified P-Curve Recovery

int32_t phx_mc_cad_recover_pcurve(const phx_mc_cad_pcurve_request* request,
                                  phx_mc_cad_pcurve_result** out_result,
                                  phx_mc_cad_pcurve_summary* summary) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_result != nullptr) *out_result = nullptr;
    if (summary != nullptr) std::memset(summary, 0, sizeof(*summary));
    if (request == nullptr || request->model == nullptr || out_result == nullptr ||
        summary == nullptr) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (!std::isfinite(request->max_healing_tolerance) || request->max_healing_tolerance < 0.0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;

    phx::mc::cad::PCurveRecoverOptions opts{};
    int32_t workers_i32 = 1;
    opts.max_healing_tolerance = request->max_healing_tolerance;
    if (!optional_positive_i32(request->min_samples, 17, opts.min_samples) ||
        !optional_positive_i32(request->max_samples, 257, opts.max_samples) ||
        !optional_positive_i32(request->degree, 3, opts.degree) ||
        !optional_positive_i32(request->cert_max_depth, 10, opts.cert_max_depth) ||
        !optional_positive_i32(request->parallelism, 1, workers_i32)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    opts.parallelism = static_cast<uint32_t>(workers_i32);

    phx::mc::cad::CadGeometry geom;
    const int32_t bind_rc = geom.bind(*request->model);
    if (bind_rc != PHX_MC_OK) return bind_rc;

    const double* clo = nullptr;
    const double* chi = nullptr;
    int64_t ccount = 0;
    if (!resolve_capi_coeffs(*request->model, request->coeff_lo, request->coeff_hi,
                             request->coeff_count, clo, chi, ccount)) {
      return PHX_MC_INVALID_ARGUMENT;
    }

    auto handle = std::make_unique<phx_mc_cad_pcurve_result>();
    handle->result = phx::mc::cad::recover_certified_pcurve(
        geom, request->curve_node, request->t0, request->t1, request->surface_node, request->uv_lo,
        request->uv_hi, request->periods, clo, chi, ccount, opts);

    const auto& r = handle->result;
    summary->status = static_cast<int32_t>(r.status);
    summary->degree = r.degree;
    summary->knot_count = static_cast<int64_t>(r.knots.size());
    summary->ctrl_count = static_cast<int64_t>(r.ctrl_uv.size() / 2);
    summary->certified_max_gap = r.certified_max_gap;
    summary->crosses_seam = r.crosses_seam ? 1 : 0;
    summary->touches_pole = r.touches_pole ? 1 : 0;

    *out_result = handle.release();
    return PHX_MC_OK;
  });
}

int32_t phx_mc_cad_pcurve_export(const phx_mc_cad_pcurve_result* result, int64_t knot_capacity,
                                 double* knots, int64_t ctrl_capacity, double* ctrl_uv) {
  return phx::mc::guarded([&]() -> int32_t {
    if (result == nullptr || knot_capacity < 0 || ctrl_capacity < 0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const auto& r = result->result;
    const int64_t nk = static_cast<int64_t>(r.knots.size());
    const int64_t np = static_cast<int64_t>(r.ctrl_uv.size() / 2);
    if (knot_capacity < nk || ctrl_capacity < np) return PHX_MC_CAPACITY_EXCEEDED;
    if ((nk > 0 && knots == nullptr) || (np > 0 && ctrl_uv == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (nk > 0) {
      std::memcpy(knots, r.knots.data(), static_cast<std::size_t>(nk) * sizeof(double));
    }
    if (np > 0) {
      std::memcpy(ctrl_uv, r.ctrl_uv.data(), static_cast<std::size_t>(np * 2) * sizeof(double));
    }
    return PHX_MC_OK;
  });
}

void phx_mc_cad_pcurve_free(phx_mc_cad_pcurve_result* result) { delete result; }

}  // extern "C"
