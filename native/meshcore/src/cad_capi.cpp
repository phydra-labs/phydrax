// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#include "cad_mesh.hpp"
#include "cad_curves.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>

#include "capi_guard.hpp"
#include "floating_point_mode.hpp"
#include "phydrax_meshcore.h"

struct phx_mc_cad_surface_result {
  phx::mc::CadSurfaceMesh mesh;
  phx::mc::cad::CurveDiscretization curves;
  phx::mc::CadVolumeMesh volume;
  std::vector<phx_mc_cad_face_failure> initial_face_failures;
  int32_t refinement_retries = 0;
};

namespace {
template <class T>
void copy_rows(const std::vector<T>& source, T* destination) {
  if (!source.empty()) std::copy(source.begin(), source.end(), destination);
}
template <class T, std::size_t N>
void copy_flat(const std::vector<std::array<T, N>>& source, T* destination) {
  for (std::size_t i = 0; i < source.size(); ++i)
    std::copy(source[i].begin(), source[i].end(), destination + N * i);
}
bool present(const void* p, std::size_t n) { return n == 0 || p != nullptr; }

// Curve and face stages into `candidate` (faces at the request's size h,
// refined where its tolerance needs it), with their stage times. A solid
// passes its minimum dihedral target as rim_dihedral_degrees (CurveControls;
// 0 for a surface), which also grades its pole rings (cad_mesh_face).
// Returns OK/UNRESOLVED with a candidate, else the failure. proximity (solid
// route, null: none) is the proximity size field of both stages. A pass
// used only as a proxy keeps its first surface, without shared-curve retries.
int32_t mesh_surface(const phx::mc::cad::CadGeometry& geometry, const phx_mc_cad_model& model,
                     const phx_mc_cad_surface_controls& controls, double rim_dihedral_degrees,
                     phx_mc_cad_surface_result& candidate, int32_t parallelism,
                     const phx::mc::cad::ProximityField* proximity = nullptr,
                     bool refine_shared_curves = true) {
  const double* face_sizes = controls.face_sizes;
  phx::mc::cad::CurveControls curve_controls{face_sizes,
                                             controls.face_tolerances,
                                             controls.curve_tolerances,
                                             controls.tolerance_fraction,
                                             controls.grading,
                                             controls.minimum_size};
  curve_controls.rim_dihedral_degrees = rim_dihedral_degrees;
  curve_controls.proximity = proximity;
  using Clock = std::chrono::steady_clock;
  const auto elapsed_ns = [](Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
  };
  auto& stats = candidate.volume.stats;
  const auto start = Clock::now();
  const int32_t curve_status =
      phx::mc::cad::discretize_curves(geometry, curve_controls, candidate.curves);
  stats.curve_ns = elapsed_ns(start);
  if (curve_status != PHX_MC_OK && curve_status != PHX_MC_UNRESOLVED) return curve_status;
  if (candidate.curves.offsets.size() != static_cast<std::size_t>(model.curve_count) + 1)
    return curve_status == PHX_MC_UNRESOLVED ? curve_status : PHX_MC_INTERNAL_ERROR;
  phx::mc::CadFaceRetryWindow window;
  auto* retry = refine_shared_curves ? &window : nullptr;
  const auto build_faces = [&](const phx::mc::cad::CurveDiscretization& curves,
                               const phx::mc::CadCurveDiscretization* previous = nullptr,
                               bool defer_on_encroachment = false) {
    return phx::mc::cad_mesh_surface(geometry, curves.view(), face_sizes, controls.face_tolerances,
                                     controls.tolerance_fraction, candidate.mesh,
                                     rim_dihedral_degrees > 0.0, proximity, parallelism, retry,
                                     previous, defer_on_encroachment);
  };
  int32_t surface_status =
      build_faces(candidate.curves, nullptr, refine_shared_curves && curve_status == PHX_MC_OK);
  stats.face_ns = candidate.mesh.face_ns;
  stats.assembly_ns = candidate.mesh.assembly_ns;
  if (surface_status != PHX_MC_OK && surface_status != PHX_MC_UNRESOLVED) return surface_status;
  if (curve_status == PHX_MC_UNRESOLVED) return curve_status;
  if (!refine_shared_curves || surface_status != PHX_MC_UNRESOLVED ||
      (candidate.mesh.triangles.empty() && !candidate.mesh.deferred_encroachment))
    return surface_status;

  using phx::mc::cad::CurveDiscretization;
  using phx::mc::cad::CurveInterval;
  std::vector<CurveInterval> intervals;
  for (const auto& failure : candidate.mesh.face_failures) {
    if (failure.reason == PHX_MC_CAD_FACE_REFINEMENT &&
        failure.refusal_kind == static_cast<int32_t>(phx::mc::CadRefine2DRefusal::encroachment) &&
        failure.curve >= 0 && failure.curve_segment >= 0)
      intervals.push_back({failure.curve, failure.curve_segment});
  }
  if (intervals.empty()) {
    if (candidate.mesh.deferred_encroachment) {
      const auto current = candidate.curves.view();
      candidate.mesh = phx::mc::CadSurfaceMesh{};
      surface_status = build_faces(candidate.curves, &current, false);
      if (surface_status != PHX_MC_OK && surface_status != PHX_MC_UNRESOLVED) return surface_status;
      stats.face_ns += candidate.mesh.face_ns;
      stats.assembly_ns += candidate.mesh.assembly_ns;
    }
    return surface_status;
  }
  const auto key = [](const CurveInterval& i) { return std::pair{i.curve, i.segment}; };
  std::sort(intervals.begin(), intervals.end(),
            [&](const CurveInterval& a, const CurveInterval& b) { return key(a) < key(b); });
  intervals.erase(
      std::unique(intervals.begin(), intervals.end(),
                  [&](const CurveInterval& a, const CurveInterval& b) { return key(a) == key(b); }),
      intervals.end());

  // Both attempts are independent refinements of the first shared bank.
  // Retain that bank only once an actual rebuild is about to replace it.
  CurveDiscretization initial;
  for (const bool whole_curves : {false, true}) {
    CurveDiscretization refined;
    const auto curve_start = Clock::now();
    const int32_t status = phx::mc::cad::refine_curve_intervals(
        geometry, curve_controls, candidate.refinement_retries == 0 ? candidate.curves : initial,
        intervals, whole_curves, refined);
    stats.curve_ns += elapsed_ns(curve_start);
    if (status == PHX_MC_UNRESOLVED) continue;
    if (status != PHX_MC_OK) return status;
    if (candidate.refinement_retries != 0 && refined.offsets == candidate.curves.offsets &&
        refined.parameters == candidate.curves.parameters)
      continue;

    if (candidate.refinement_retries == 0) {
      initial = std::move(candidate.curves);
      candidate.initial_face_failures = std::move(candidate.mesh.face_failures);
    }
    candidate.mesh = phx::mc::CadSurfaceMesh{};
    const auto face_start = Clock::now();
    const auto previous = (candidate.refinement_retries == 0 ? initial : candidate.curves).view();
    surface_status = build_faces(refined, &previous, !whole_curves);
    if (surface_status != PHX_MC_OK && surface_status != PHX_MC_UNRESOLVED) return surface_status;
    ++candidate.refinement_retries;
    candidate.curves = std::move(refined);
    if (surface_status == PHX_MC_UNRESOLVED && candidate.mesh.triangles.empty() &&
        !candidate.mesh.deferred_encroachment) {
      // An early trim refusal publishes findings, but no stage clocks.
      stats.face_ns += elapsed_ns(face_start);
      break;
    }
    stats.face_ns += candidate.mesh.face_ns;
    stats.assembly_ns += candidate.mesh.assembly_ns;
    if (surface_status == PHX_MC_OK) break;
  }
  if (candidate.mesh.deferred_encroachment) {
    const auto current = candidate.curves.view();
    candidate.mesh = phx::mc::CadSurfaceMesh{};
    surface_status = build_faces(candidate.curves, &current, false);
    if (surface_status != PHX_MC_OK && surface_status != PHX_MC_UNRESOLVED) return surface_status;
    stats.face_ns += candidate.mesh.face_ns;
    stats.assembly_ns += candidate.mesh.assembly_ns;
  }
  return surface_status;
}

// The proximity field of a solid's controls over a first surface pass at the
// request (`proxy`, OK or UNRESOLVED with its triangles), each proxy
// triangle's deviation bound from its circumradius and the largest
// principal curvature at its corners (cad::proxy_deviation; the face's
// tolerance where a corner does not evaluate): PHX_MC_OK, or
// INVALID_ARGUMENT/INVALID_INPUT for malformed controls or a scope without
// proxy triangles.
int32_t proximity_field(const phx::mc::cad::CadGeometry& geometry, const phx_mc_cad_model& model,
                        const phx_mc_cad_surface_controls& controls,
                        const phx_mc_cad_volume_controls& volume,
                        const phx::mc::CadSurfaceMesh& proxy, phx::mc::cad::ProximityField& field) {
  if (volume.proximity_count < 0 ||
      !present(volume.proximity_controls, static_cast<std::size_t>(volume.proximity_count)))
    return PHX_MC_INVALID_ARGUMENT;
  std::vector<phx::mc::cad::ProximityControl> controls_list;
  for (int64_t i = 0; i < volume.proximity_count; ++i) {
    const phx_mc_cad_proximity_control& c = volume.proximity_controls[i];
    if (c.source_count < 0 || c.target_count < 0 ||
        !present(c.source_faces, static_cast<std::size_t>(c.source_count)) ||
        !present(c.target_faces, static_cast<std::size_t>(c.target_count)) ||
        !std::isfinite(c.minimum_size) || std::isnan(c.maximum_size))
      return PHX_MC_INVALID_ARGUMENT;
    phx::mc::cad::ProximityControl control;
    control.source_faces.assign(c.source_faces, c.source_faces + c.source_count);
    control.target_faces.assign(c.target_faces, c.target_faces + c.target_count);
    control.elements_per_gap = c.elements_per_gap;
    control.minimum_size = c.minimum_size;
    control.maximum_size = std::isfinite(c.maximum_size) ? c.maximum_size : 0.0;
    control.opposite_normals_only = c.opposite_normals_only != 0;
    controls_list.push_back(std::move(control));
  }
  std::vector<double> deviations(proxy.triangles.size());
  phx::mc::cad::EvaluationWorkspace workspace;
  for (std::size_t t = 0; t < proxy.triangles.size(); ++t) {
    const int32_t face = proxy.triangle_patches[t];
    const double tolerance = controls.face_tolerances[face];
    // A corner where the jet or its differential is undefined (a pole)
    // takes no part; a triangle with no defined corner takes the tolerance.
    double kappa = 0.0;
    bool evaluated = false;
    for (int k = 0; k < 3; ++k) {
      double jet[18];
      phx::mc::cad::SurfaceDifferential differential;
      if (!geometry.jets(geometry.surface_node(face), proxy.triangle_uv[t].data() + 2 * k, 2, jet,
                         workspace) ||
          !phx::mc::cad::surface_differential(jet, differential))
        continue;
      evaluated = true;
      kappa = std::max(
          {kappa, std::abs(differential.curvatures[0]), std::abs(differential.curvatures[1])});
    }
    const auto& p = proxy.points;
    const auto& tri = proxy.triangles[t];
    double a = 0, b = 0, c = 0, cross2 = 0, u[3], v[3];
    for (int k = 0; k < 3; ++k) {
      u[k] = p[tri[1]][k] - p[tri[0]][k];
      v[k] = p[tri[2]][k] - p[tri[0]][k];
      a += u[k] * u[k];
      b += v[k] * v[k];
      c += (u[k] - v[k]) * (u[k] - v[k]);
    }
    const double n[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
                         u[0] * v[1] - u[1] * v[0]};
    cross2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
    // R = |u| |v| |u - v| / (2 |u x v|).
    const double radius = std::sqrt(a * b * c / (4.0 * cross2));
    deviations[t] = evaluated && std::isfinite(radius)
                        ? phx::mc::cad::proxy_deviation(radius, kappa, tolerance)
                        : tolerance;
  }
  return field.build(controls_list, proxy.points, proxy.triangles, proxy.triangle_patches,
                     deviations, model.surface_count);
}
}  // namespace

extern "C" int32_t phx_mc_cad_mesh_surface(const phx_mc_cad_model* model,
                                           const phx_mc_cad_surface_controls* controls,
                                           phx_mc_cad_surface_result** result,
                                           int32_t parallelism) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (!model || !controls || !result) return PHX_MC_INVALID_ARGUMENT;
    *result = nullptr;
    if (parallelism < 1) return PHX_MC_INVALID_ARGUMENT;
    phx::mc::cad::CadGeometry geometry;
    const int32_t bound = geometry.bind(*model);
    if (bound != PHX_MC_OK) return bound;
    auto candidate = std::make_unique<phx_mc_cad_surface_result>();
    const int32_t status = mesh_surface(geometry, *model, *controls, 0.0, *candidate, parallelism);
    if (status != PHX_MC_OK && status != PHX_MC_UNRESOLVED) return status;
    *result = candidate.release();
    return status;
  });
}

extern "C" int32_t phx_mc_cad_tetrahedralize_solid(const phx_mc_cad_model* model,
                                                   const phx_mc_cad_surface_controls* controls,
                                                   const phx_mc_cad_volume_controls* volume,
                                                   phx_mc_cad_surface_result** result,
                                                   int32_t parallelism) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (!model || !controls || !volume || !result) return PHX_MC_INVALID_ARGUMENT;
    *result = nullptr;
    if (parallelism < 1) return PHX_MC_INVALID_ARGUMENT;
    if (volume->geometry_order < 1 || volume->geometry_order > 3 ||
        !std::isfinite(volume->radius_edge_bound) || volume->radius_edge_bound < 0.0 ||
        !std::isfinite(volume->min_dihedral_degrees) || volume->min_dihedral_degrees < 0.0 ||
        volume->min_dihedral_degrees >= 180.0 || !std::isfinite(volume->min_relative_determinant) ||
        volume->min_relative_determinant < 0.0 || volume->min_relative_determinant > 1.0 ||
        !(volume->max_dihedral_degrees >= 90.0 && volume->max_dihedral_degrees <= 180.0) ||
        volume->min_dihedral_degrees > volume->max_dihedral_degrees ||
        !(volume->sampled_minimum_scaled_jacobian >= 0.0 &&
          volume->sampled_minimum_scaled_jacobian <= std::sqrt(2.0)) ||
        !(volume->sampled_minimum_determinant_ratio >= 0.0 &&
          volume->sampled_minimum_determinant_ratio <= 1.0) ||
        (volume->geometry_order == 1 && (volume->sampled_minimum_scaled_jacobian > 0.0 ||
                                         volume->sampled_minimum_determinant_ratio > 0.0)))
      return PHX_MC_INVALID_ARGUMENT;
    phx::mc::cad::CadGeometry geometry;
    const int32_t bound = geometry.bind(*model);
    if (bound != PHX_MC_OK) return bound;
    auto candidate = std::make_unique<phx_mc_cad_surface_result>();
    int32_t status = mesh_surface(geometry, *model, *controls, volume->min_dihedral_degrees,
                                  *candidate, parallelism, nullptr, volume->proximity_count == 0);
    if (status != PHX_MC_OK && status != PHX_MC_UNRESOLVED) return status;
    // Proximity controls: the first pass at the request is the field's proxy
    // (cad_proximity.hpp); the solid is the second pass under the field, and
    // its stage times include the first pass.
    phx::mc::cad::ProximityField field;
    if (volume->proximity_count != 0 && !candidate->mesh.triangles.empty()) {
      const int32_t built =
          proximity_field(geometry, *model, *controls, *volume, candidate->mesh, field);
      if (built != PHX_MC_OK) return built;
      const phx_mc_cad_volume_stats first = candidate->volume.stats;
      candidate = std::make_unique<phx_mc_cad_surface_result>();
      status = mesh_surface(geometry, *model, *controls, volume->min_dihedral_degrees, *candidate,
                            parallelism, &field);
      if (status != PHX_MC_OK && status != PHX_MC_UNRESOLVED) return status;
      candidate->volume.stats.curve_ns += first.curve_ns;
      candidate->volume.stats.face_ns += first.face_ns;
      candidate->volume.stats.assembly_ns += first.assembly_ns;
    }
    if (status == PHX_MC_OK) {
      phx::mc::CadVolumeControls volume_controls{
          volume->radius_edge_bound, volume->min_dihedral_degrees, volume->min_relative_determinant,
          volume->geometry_order};
      volume_controls.sampled_minimum_scaled_jacobian = volume->sampled_minimum_scaled_jacobian;
      volume_controls.sampled_minimum_determinant_ratio = volume->sampled_minimum_determinant_ratio;
      if (!field.empty()) volume_controls.proximity = &field;
      volume_controls.parallelism = static_cast<std::uint32_t>(parallelism);
      volume_controls.maximum_dihedral_degrees = volume->max_dihedral_degrees;
      const phx_mc_cad_volume_stats timings = candidate->volume.stats;
      const int32_t solid =
          phx::mc::cad_mesh_volume(geometry, candidate->curves, candidate->mesh,
                                   controls->face_sizes, volume_controls, candidate->volume);
      auto& stats = candidate->volume.stats;
      stats.curve_ns = timings.curve_ns;
      stats.face_ns = timings.face_ns;
      stats.assembly_ns = timings.assembly_ns;
      if (solid != PHX_MC_OK && solid != PHX_MC_UNRESOLVED) return solid;
      *result = candidate.release();
      return solid;
    }
    *result = candidate.release();
    return status;
  });
}

extern "C" int32_t phx_mc_cad_volume_bank_sizes(const phx_mc_cad_surface_result* result,
                                                int64_t sizes[7]) {
  return phx::mc::guarded([&]() -> int32_t {
    if (sizes) std::fill(sizes, sizes + 7, int64_t{0});
    if (!result || !sizes) return PHX_MC_INVALID_ARGUMENT;
    const auto& v = result->volume;
    sizes[0] = static_cast<int64_t>(v.points.size());
    sizes[1] = static_cast<int64_t>(v.tetrahedra.size());
    sizes[2] = static_cast<int64_t>(v.boundary_faces.size());
    sizes[3] = static_cast<int64_t>(v.quadratic.edges.size());
    sizes[4] = static_cast<int64_t>(v.quadratic.straightened.size());
    sizes[5] = static_cast<int64_t>(v.splits.size());
    sizes[6] = static_cast<int64_t>(v.cubic.nodes.size());
    return PHX_MC_OK;
  });
}

extern "C" int32_t phx_mc_cad_export_tetrahedron_banks(const phx_mc_cad_surface_result* result,
                                                       const phx_mc_cad_volume_arrays* a) {
  return phx::mc::guarded([&]() -> int32_t {
    if (!result || !a) return PHX_MC_INVALID_ARGUMENT;
    const auto& v = result->volume;
    const auto& q = v.quadratic;
    const std::size_t np = v.points.size(), nt = v.tetrahedra.size(), nb = v.boundary_faces.size(),
                      ne = q.edges.size(), nr = q.straightened.size(), ns = v.splits.size();
    const std::size_t nc = ne ? nt : 0;
    const auto n3 = v.cubic.nodes.size(), c3 = v.cubic.cell_nodes.size();
    if (a->point_capacity < 0 || a->tetrahedron_capacity < 0 || a->triangle_capacity < 0 ||
        a->edge_capacity < 0 || a->record_capacity < 0 || a->split_capacity < 0 ||
        a->cubic_node_capacity < 0 || (a->curve_rim_wedges && a->curve_capacity < 0))
      return PHX_MC_INVALID_ARGUMENT;
    if (static_cast<uint64_t>(a->point_capacity) < np ||
        static_cast<uint64_t>(a->tetrahedron_capacity) < nt ||
        static_cast<uint64_t>(a->triangle_capacity) < nb ||
        static_cast<uint64_t>(a->edge_capacity) < ne ||
        static_cast<uint64_t>(a->record_capacity) < nr ||
        static_cast<uint64_t>(a->split_capacity) < ns ||
        static_cast<uint64_t>(a->cubic_node_capacity) < n3 ||
        (a->curve_rim_wedges &&
         static_cast<uint64_t>(a->curve_capacity) < v.curve_rim_wedges.size()))
      return PHX_MC_CAPACITY_EXCEEDED;
    if (!present(a->points, np) || !present(a->tetrahedra, nt) ||
        !present(a->tetrahedron_regions, nt) || !present(a->boundary_faces, nb) ||
        !present(a->edges, ne) || !present(a->nodes, ne) || !present(a->edge_kinds, ne) ||
        !present(a->edge_entities, ne) || !present(a->cell_edges, nc) ||
        !present(a->cell_decisions, nc) || !present(a->records, nr) || !present(a->splits, ns) ||
        !present(a->cubic_nodes, n3) || !present(a->cubic_cell_nodes, c3) || !a->stats)
      return PHX_MC_INVALID_ARGUMENT;
    copy_flat(v.points, a->points);
    copy_flat(v.tetrahedra, a->tetrahedra);
    copy_rows(v.regions, a->tetrahedron_regions);
    copy_flat(v.boundary_faces, a->boundary_faces);
    copy_flat(q.edges, a->edges);
    copy_flat(q.nodes, a->nodes);
    copy_rows(q.edge_kinds, a->edge_kinds);
    copy_rows(q.edge_entities, a->edge_entities);
    if (nc) {
      copy_flat(q.cell_edges, a->cell_edges);
      copy_rows(q.cell_decisions, a->cell_decisions);
    }
    copy_flat(q.straightened, a->records);
    copy_rows(v.splits, a->splits);
    copy_flat(v.cubic.nodes, a->cubic_nodes);
    copy_flat(v.cubic.cell_nodes, a->cubic_cell_nodes);
    *a->stats = v.stats;
    if (a->curve_rim_wedges) copy_rows(v.curve_rim_wedges, a->curve_rim_wedges);
    return PHX_MC_OK;
  });
}

extern "C" int32_t phx_mc_cad_surface_result_sizes(const phx_mc_cad_surface_result* result,
                                                   int64_t sizes[9]) {
  return phx::mc::guarded([&]() -> int32_t {
    if (sizes) std::fill(sizes, sizes + 9, int64_t{0});
    if (!result || !sizes) return PHX_MC_INVALID_ARGUMENT;
    const auto& m = result->mesh;
    const std::size_t curve_count =
        result->curves.offsets.empty() ? 0 : result->curves.offsets.size() - 1;
    sizes[0] = static_cast<int64_t>(m.points.size());
    sizes[1] = static_cast<int64_t>(m.triangles.size());
    sizes[2] = static_cast<int64_t>(m.sliver_uv.size());
    sizes[3] = static_cast<int64_t>(m.curve_edges.size());
    sizes[4] = static_cast<int64_t>(m.face_stats.size());
    sizes[5] = static_cast<int64_t>(curve_count);
    sizes[6] = static_cast<int64_t>(result->curves.parameters.size());
    sizes[7] = static_cast<int64_t>(result->curves.statistics.unresolved.size());
    sizes[8] = static_cast<int64_t>(m.face_failures.size());
    return PHX_MC_OK;
  });
}

extern "C" int32_t phx_mc_cad_surface_result_export(const phx_mc_cad_surface_result* result,
                                                    const phx_mc_cad_surface_arrays* a) {
  return phx::mc::guarded([&]() -> int32_t {
    if (!result || !a) return PHX_MC_INVALID_ARGUMENT;
    const auto& m = result->mesh;
    const auto& curves = result->curves;
    const std::size_t curve_count = curves.offsets.empty() ? 0 : curves.offsets.size() - 1;
    if (a->vertex_capacity < 0 || a->triangle_capacity < 0 || a->sliver_capacity < 0 ||
        a->curve_edge_capacity < 0 || a->face_capacity < 0 || a->curve_capacity < 0 ||
        a->parameter_capacity < 0 || a->failure_capacity < 0 || a->face_failure_capacity < 0)
      return PHX_MC_INVALID_ARGUMENT;
    if (static_cast<uint64_t>(a->vertex_capacity) < m.points.size() ||
        static_cast<uint64_t>(a->triangle_capacity) < m.triangles.size() ||
        static_cast<uint64_t>(a->sliver_capacity) < m.sliver_uv.size() ||
        static_cast<uint64_t>(a->curve_edge_capacity) < m.curve_edges.size() ||
        static_cast<uint64_t>(a->face_capacity) < m.face_stats.size() ||
        static_cast<uint64_t>(a->curve_capacity) < curve_count ||
        static_cast<uint64_t>(a->parameter_capacity) < curves.parameters.size() ||
        static_cast<uint64_t>(a->failure_capacity) < curves.statistics.unresolved.size() ||
        static_cast<uint64_t>(a->face_failure_capacity) < m.face_failures.size())
      return PHX_MC_CAPACITY_EXCEEDED;
    const std::size_t sag_split_count =
        curve_count == 0 ? 0 : std::min(curve_count, curves.statistics.sag_splits_per_curve.size());
    if (!present(a->points, m.points.size()) || !present(a->vertex_dimensions, m.points.size()) ||
        !present(a->vertex_entities, m.points.size()) ||
        !present(a->vertex_parameters, m.points.size()) ||
        !present(a->triangles, m.triangles.size()) ||
        !present(a->triangle_patches, m.triangles.size()) ||
        !present(a->triangle_uv, m.triangles.size()) ||
        !present(a->triangle_edge_uses, m.triangles.size()) ||
        !present(a->facet_regions, m.triangles.size()) ||
        !present(a->sliver_uv, m.sliver_uv.size()) ||
        !present(a->sliver_patches, m.sliver_uv.size()) ||
        !present(a->curve_edges, m.curve_edges.size()) ||
        !present(a->curve_edge_curves, m.curve_edges.size()) ||
        !present(a->curve_edge_parameters, m.curve_edges.size()) ||
        !present(a->face_stats, m.face_stats.size()) ||
        !present(a->curve_offsets, curves.offsets.size()) ||
        !present(a->curve_parameters, curves.parameters.size()) ||
        !present(a->curve_sag_splits, sag_split_count) ||
        !present(a->curve_failures, curves.statistics.unresolved.size()) || !a->curve_statistics ||
        !present(a->face_failures, m.face_failures.size()))
      return PHX_MC_INVALID_ARGUMENT;
    copy_flat(m.points, a->points);
    copy_rows(m.vertex_dimensions, a->vertex_dimensions);
    copy_rows(m.vertex_entities, a->vertex_entities);
    copy_flat(m.vertex_parameters, a->vertex_parameters);
    copy_flat(m.triangles, a->triangles);
    copy_rows(m.triangle_patches, a->triangle_patches);
    copy_flat(m.triangle_uv, a->triangle_uv);
    copy_flat(m.triangle_edge_uses, a->triangle_edge_uses);
    copy_flat(m.facet_regions, a->facet_regions);
    copy_flat(m.sliver_uv, a->sliver_uv);
    copy_rows(m.sliver_patches, a->sliver_patches);
    copy_flat(m.curve_edges, a->curve_edges);
    copy_rows(m.curve_edge_curves, a->curve_edge_curves);
    copy_flat(m.curve_edge_parameters, a->curve_edge_parameters);
    for (std::size_t i = 0; i < m.face_stats.size(); ++i) {
      const auto& s = m.face_stats[i];
      a->face_stats[i] = {s.metric_evaluations,      s.insertions,
                          s.unresolved_size,         s.unresolved_angle,
                          s.encroachment_refusals,   s.nonstar_refusals,
                          s.outside_refusals,        s.proximity_refusals,
                          s.unresolved_triangles,    s.excluded_refusals,
                          s.fixed_triangles_skipped, m.omitted_pole_points[i],
                          m.periodic_corner_gaps[i], m.max_periodic_corner_gap_ulps[i]};
    }
    copy_rows(curves.offsets, a->curve_offsets);
    copy_rows(curves.parameters, a->curve_parameters);
    if (sag_split_count > 0) {
      std::copy_n(curves.statistics.sag_splits_per_curve.begin(), sag_split_count,
                  a->curve_sag_splits);
    }
    for (std::size_t i = 0; i < curves.statistics.unresolved.size(); ++i) {
      const auto& failure = curves.statistics.unresolved[i];
      a->curve_failures[i] = {failure.curve, failure.first, failure.last};
    }
    const auto& s = curves.statistics;
    *a->curve_statistics = {s.first_order_evaluations,
                            s.second_order_evaluations,
                            s.sag_evaluations,
                            s.small_feature_resamples,
                            s.sag_splits,
                            static_cast<int64_t>(curves.parameters.size()),
                            static_cast<int64_t>(s.unresolved.size())};
    copy_rows(m.face_failures, a->face_failures);
    return PHX_MC_OK;
  });
}

extern "C" void phx_mc_cad_surface_result_free(phx_mc_cad_surface_result* result) { delete result; }

extern "C" int32_t phx_mc_cad_surface_pole_sectors(const phx_mc_cad_surface_result* result,
                                                   int64_t capacity, int64_t* rows,
                                                   int64_t* count) {
  return phx::mc::guarded([&]() -> int32_t {
    if (count) *count = 0;
    if (!result || !count || capacity < 0) return PHX_MC_INVALID_ARGUMENT;
    const auto& sectors = result->mesh.pole_sectors;
    const int64_t required = static_cast<int64_t>(sectors.size());
    if (capacity == 0 && !rows) {
      *count = required;
      return PHX_MC_OK;
    }
    if (capacity < required || !present(rows, sectors.size())) return PHX_MC_INVALID_ARGUMENT;
    copy_flat(sectors, rows);
    *count = required;
    return PHX_MC_OK;
  });
}

extern "C" int32_t phx_mc_cad_surface_refinement(const phx_mc_cad_surface_result* result,
                                                 int64_t capacity,
                                                 phx_mc_cad_face_failure* initial_face_failures,
                                                 int64_t* initial_count, int32_t* retries) {
  return phx::mc::guarded([&]() -> int32_t {
    if (initial_count) *initial_count = 0;
    if (retries) *retries = 0;
    if (!result || !initial_count || !retries || capacity < 0) return PHX_MC_INVALID_ARGUMENT;
    const auto& failures = result->initial_face_failures;
    const int64_t required = static_cast<int64_t>(failures.size());
    if (capacity != 0 || initial_face_failures) {
      if (capacity < required || !present(initial_face_failures, failures.size()))
        return PHX_MC_INVALID_ARGUMENT;
      copy_rows(failures, initial_face_failures);
    }
    *initial_count = required;
    *retries = result->refinement_retries;
    return PHX_MC_OK;
  });
}

extern "C" int32_t phx_mc_cad_chart_sizes(const phx_mc_cad_surface_result* result,
                                          int64_t sizes[3]) {
  return phx::mc::guarded([&]() -> int32_t {
    if (sizes) std::fill(sizes, sizes + 3, int64_t{0});
    if (!result || !sizes) return PHX_MC_INVALID_ARGUMENT;
    const auto& chart = result->mesh.chart;
    sizes[0] = static_cast<int64_t>(chart.triangles.size());
    sizes[1] = static_cast<int64_t>(chart.use_patch.size());
    sizes[2] = static_cast<int64_t>(chart.chord_use.size());
    return PHX_MC_OK;
  });
}

extern "C" int32_t phx_mc_cad_chart_export(const phx_mc_cad_surface_result* result,
                                           const phx_mc_cad_chart_arrays* a) {
  return phx::mc::guarded([&]() -> int32_t {
    if (!result || !a || a->triangle_capacity < 0 || a->use_capacity < 0 || a->chord_capacity < 0)
      return PHX_MC_INVALID_ARGUMENT;
    const auto& c = result->mesh.chart;
    const auto nt = c.triangles.size(), nu = c.use_patch.size(), nc = c.chord_use.size();
    if (static_cast<uint64_t>(a->triangle_capacity) < nt ||
        static_cast<uint64_t>(a->use_capacity) < nu ||
        static_cast<uint64_t>(a->chord_capacity) < nc)
      return PHX_MC_CAPACITY_EXCEEDED;
    if (!present(a->triangles, nt) || !present(a->patches, nt) || !present(a->uv, nt) ||
        !present(a->chart_to_mesh, nt) || !present(a->edge_chord, nt) ||
        !present(a->use_patch, nu) || !present(a->use_range, nu) || !present(a->chord_use, nc) ||
        !present(a->chord_loop, nc) || !present(a->chord_uv, nc) || !present(a->chord_range, nc))
      return PHX_MC_INVALID_ARGUMENT;
    copy_flat(c.triangles, a->triangles);
    copy_rows(c.patches, a->patches);
    copy_flat(c.uv, a->uv);
    copy_rows(c.chart_to_mesh, a->chart_to_mesh);
    copy_flat(c.edge_chord, a->edge_chord);
    copy_rows(c.use_patch, a->use_patch);
    copy_flat(c.use_range, a->use_range);
    copy_rows(c.chord_use, a->chord_use);
    copy_rows(c.chord_loop, a->chord_loop);
    copy_flat(c.chord_uv, a->chord_uv);
    copy_flat(c.chord_range, a->chord_range);
    return PHX_MC_OK;
  });
}
