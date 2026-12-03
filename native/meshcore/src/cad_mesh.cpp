// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#include "cad_mesh.hpp"

#include <chrono>
#include <memory>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numbers>
#include <utility>
#include <vector>

#include "angle.hpp"
#include "capi_guard.hpp"
#include "floating_point_mode.hpp"
#include "parallel.hpp"
#include "phydrax_meshcore.h"
#include "expansion.hpp"
#include "spatial_sort.hpp"
#include "cavity.hpp"
#include "improve3d.hpp"
#include "plc3d.hpp"
#include "refine3d.hpp"
#include "tet_mesh_handle.hpp"

namespace phx::mc {
namespace {

using Point = std::array<double, 3>;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

int64_t elapsed_ns(std::chrono::steady_clock::time_point since) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() -
                                                              since)
      .count();
}

double curve_parameter(const phx_mc_cad_model& model, int32_t curve, double s) {
  const double first = model.curve_ranges[2 * curve], last = model.curve_ranges[2 * curve + 1];
  return s == 0.0 ? first : s == 1.0 ? last : first + s * (last - first);
}

double chord_parameter(const phx_mc_cad_model& model, int32_t use, double s) {
  const double first = model.use_ranges[2 * use], last = model.use_ranges[2 * use + 1];
  return s == 0.0 ? first : s == 1.0 ? last : first + s * (last - first);
}

int32_t add_vertex(CadSurfaceMesh& mesh, const Point& xyz, int8_t dimension, int32_t entity,
                   std::array<double, 2> parameters) {
  if (mesh.points.size() >= static_cast<std::size_t>(std::numeric_limits<int32_t>::max()))
    return -1;
  const int32_t row = static_cast<int32_t>(mesh.points.size());
  mesh.points.push_back(xyz);
  mesh.vertex_dimensions.push_back(dimension);
  mesh.vertex_entities.push_back(entity);
  mesh.vertex_parameters.push_back(parameters);
  return row;
}

int32_t material_sides(const phx_mc_cad_model& model, std::vector<std::array<int32_t, 2>>& sides) {
  sides.assign(static_cast<std::size_t>(model.surface_count), {-1, -1});
  if (model.region_count > std::numeric_limits<int32_t>::max()) return PHX_MC_INDEX_RANGE_ERROR;
  for (int64_t region = 0; region < model.region_count; ++region) {
    for (int64_t i = model.region_surface_offsets[region];
         i < model.region_surface_offsets[region + 1]; ++i) {
      const int32_t face = model.region_surfaces[i];
      const int side = model.region_orientations[i] > 0 ? 1 : 0;
      if (sides[face][side] != -1) return PHX_MC_INVALID_INPUT;
      sides[face][side] = static_cast<int32_t>(region);
    }
  }
  return PHX_MC_OK;
}

std::uint64_t morton(const Point& p, const Point& low, const Point& high) {
  std::uint64_t q[3];
  for (int k = 0; k < 3; ++k) {
    const double span = high[k] - low[k];
    const double unit = span > 0 ? std::clamp((p[k] - low[k]) / span, 0.0, 1.0) : 0.0;
    q[k] = static_cast<std::uint64_t>(unit * 2097151.0);
  }
  return spread_bits_3(q[0]) | (spread_bits_3(q[1]) << 1) | (spread_bits_3(q[2]) << 2);
}

template <class T>
void reorder(std::vector<T>& rows, const std::vector<SpatialKey>& order) {
  std::vector<T> next;
  next.reserve(order.size());
  for (const auto& key : order)
    next.push_back(std::move(rows[key.index]));
  rows = std::move(next);
}

void morton_reorder(CadSurfaceMesh& mesh) {
  if (mesh.points.empty()) return;
  Point low = mesh.points.front(), high = low;
  for (const Point& p : mesh.points)
    for (int k = 0; k < 3; ++k) {
      low[k] = std::min(low[k], p[k]);
      high[k] = std::max(high[k], p[k]);
    }
  std::vector<SpatialKey> order, scratch;
  order.reserve(mesh.points.size());
  for (std::size_t i = 0; i < mesh.points.size(); ++i)
    order.push_back({morton(mesh.points[i], low, high), static_cast<int32_t>(i), 0});
  radix_sort_keys(order, scratch, true, false);
  std::vector<int32_t> inverse(order.size());
  for (std::size_t i = 0; i < order.size(); ++i)
    inverse[order[i].index] = static_cast<int32_t>(i);
  reorder(mesh.points, order);
  reorder(mesh.vertex_dimensions, order);
  reorder(mesh.vertex_entities, order);
  reorder(mesh.vertex_parameters, order);
  for (auto& triangle : mesh.triangles)
    for (int32_t& v : triangle)
      v = inverse[v];
  for (auto& edge : mesh.curve_edges)
    for (int32_t& v : edge)
      v = inverse[v];
  for (auto& triangle : mesh.chart.triangles)
    for (int64_t& v : triangle)
      v = inverse[static_cast<std::size_t>(v)];
  order.clear();
  order.reserve(mesh.triangles.size());
  for (std::size_t i = 0; i < mesh.triangles.size(); ++i) {
    const auto& t = mesh.triangles[i];
    Point center{};
    for (int k = 0; k < 3; ++k)
      center[k] = (mesh.points[t[0]][k] + mesh.points[t[1]][k] + mesh.points[t[2]][k]) / 3.0;
    order.push_back({morton(center, low, high), static_cast<int32_t>(i), 0});
  }
  radix_sort_keys(order, scratch, true, false);
  std::vector<int32_t> triangle_inverse(order.size());
  for (std::size_t i = 0; i < order.size(); ++i)
    triangle_inverse[order[i].index] = static_cast<int32_t>(i);
  for (int64_t& t : mesh.chart.chart_to_mesh)
    if (t >= 0) t = triangle_inverse[static_cast<std::size_t>(t)];
  reorder(mesh.triangles, order);
  reorder(mesh.triangle_patches, order);
  reorder(mesh.triangle_uv, order);
  reorder(mesh.triangle_edge_uses, order);
  reorder(mesh.facet_regions, order);
}

std::size_t face_storage(const CadFaceMesh& mesh) {
  const auto bytes = []<typename T>(const std::vector<T>& values) {
    return values.capacity() * sizeof(T);
  };
  return sizeof(mesh) + bytes(mesh.vertices) + bytes(mesh.triangles) + bytes(mesh.slivers) +
         bytes(mesh.boundary_edges) + bytes(mesh.pole_sectors) + bytes(mesh.protected_pole_edges) +
         bytes(mesh.refinement_failures);
}

std::vector<uint8_t> changed_faces(const phx_mc_cad_model& model,
                                   const CadCurveDiscretization& before,
                                   const CadCurveDiscretization& after) {
  std::vector<uint8_t> changed(static_cast<std::size_t>(model.surface_count), 0U);
  for (int64_t loop = 0; loop < model.loop_count; ++loop) {
    uint8_t& dirty = changed[static_cast<std::size_t>(model.loop_surfaces[loop])];
    for (int64_t use = model.loop_use_offsets[loop];
         !dirty && use < model.loop_use_offsets[loop + 1]; ++use) {
      if (model.use_kinds[use] != 0) continue;
      const int32_t curve = model.use_entities[use];
      const int64_t left = before.offsets[curve], right = after.offsets[curve];
      const int64_t length = after.offsets[curve + 1] - right;
      dirty = (before.offsets[curve + 1] - left != length ||
               std::memcmp(before.parameters + left, after.parameters + right,
                           static_cast<std::size_t>(length) * sizeof(double)) != 0)
                  ? 1U
                  : 0U;
    }
  }
  return changed;
}

}  // namespace

int32_t cad_mesh_surface(const cad::CadGeometry& geometry, const CadCurveDiscretization& curves,
                         const double* sizes, const double* tolerances, double theta,
                         CadSurfaceMesh& output, bool graded_pole_rings,
                         const cad::ProximityField* proximity, int32_t parallelism,
                         CadFaceRetryWindow* retry, const CadCurveDiscretization* previous_curves,
                         bool defer_on_encroachment) {
  const auto& model = geometry.model();
  if (parallelism < 1 || (model.surface_count && (!sizes || !tolerances)) || !(theta > 0.0) ||
      !std::isfinite(theta))
    return PHX_MC_INVALID_ARGUMENT;
  if (model.surface_count > std::numeric_limits<int32_t>::max() ||
      model.curve_count > std::numeric_limits<int32_t>::max() ||
      model.corner_count > std::numeric_limits<int32_t>::max())
    return PHX_MC_INDEX_RANGE_ERROR;
  const int32_t valid = validate_cad_curve_discretization(model, curves);
  if (valid != PHX_MC_OK) return valid;
  if (retry && retry->faces.size() != static_cast<std::size_t>(model.surface_count)) {
    retry->faces.clear();
    retry->faces.resize(static_cast<std::size_t>(model.surface_count));
    retry->retained_bytes = 0;
  }
  for (int64_t face = 0; face < model.surface_count; ++face)
    if (!(sizes[face] > 0.0) || !(tolerances[face] > 0.0) || !std::isfinite(sizes[face]) ||
        !std::isfinite(tolerances[face]))
      return PHX_MC_INVALID_INPUT;
  const auto surface_start = std::chrono::steady_clock::now();
  CadSurfaceMesh mesh;
  std::vector<std::array<int32_t, 2>> sides;
  int32_t status = material_sides(model, sides);
  if (status != PHX_MC_OK) return status;
  std::vector<int32_t> use_loop(static_cast<std::size_t>(model.use_count), -1);
  mesh.chart.use_patch.resize(static_cast<std::size_t>(model.use_count));
  mesh.chart.use_range.resize(static_cast<std::size_t>(model.use_count));
  std::vector<std::vector<int64_t>> face_loops(static_cast<std::size_t>(model.surface_count));
  for (int64_t loop = 0; loop < model.loop_count; ++loop) {
    const int32_t surf = model.loop_surfaces[loop];
    if (surf >= 0 && surf < model.surface_count) {
      face_loops[static_cast<std::size_t>(surf)].push_back(loop);
    }
    for (int64_t use = model.loop_use_offsets[loop]; use < model.loop_use_offsets[loop + 1];
         ++use) {
      use_loop[use] = static_cast<int32_t>(loop);
      mesh.chart.use_patch[use] = surf;
      const bool forward = model.use_senses[use] > 0;
      mesh.chart.use_range[use] = {model.use_ranges[2 * use + (forward ? 0 : 1)],
                                   model.use_ranges[2 * use + (forward ? 1 : 0)]};
    }
  }
  for (int64_t c = 0; c < model.corner_count; ++c) {
    const double* p = model.corner_points + 3 * c;
    if (add_vertex(mesh, {p[0], p[1], p[2]}, 0, static_cast<int32_t>(c), {kNaN, kNaN}) < 0)
      return PHX_MC_INDEX_RANGE_ERROR;
  }
  cad::EvaluationWorkspace workspace;
  std::vector<int32_t> curve_base(static_cast<std::size_t>(model.curve_count));
  for (int32_t c = 0; c < model.curve_count; ++c) {
    curve_base[c] = static_cast<int32_t>(mesh.points.size());
    const int64_t first = curves.offsets[c], count = curves.offsets[c + 1] - first;
    for (int64_t j = 1; j + 1 < count; ++j) {
      const double t = curve_parameter(model, c, curves.parameters[first + j]);
      Point xyz;
      if (!geometry.jets(geometry.curve_node(c), &t, 0, xyz.data(), workspace))
        return PHX_MC_INVALID_INPUT;
      if (add_vertex(mesh, xyz, 1, c, {t, kNaN}) < 0) return PHX_MC_INDEX_RANGE_ERROR;
    }
    const auto row = [&](int64_t index) -> int32_t {
      if (index == 0) return model.curve_corners[2 * c];
      if (index == count - 1) return model.curve_corners[2 * c + 1];
      return curve_base[c] + static_cast<int32_t>(index - 1);
    };
    for (int64_t j = 0; j + 1 < count; ++j) {
      mesh.curve_edges.push_back({row(j), row(j + 1)});
      mesh.curve_edge_curves.push_back(c);
      mesh.curve_edge_parameters.push_back(
          {curve_parameter(model, c, curves.parameters[first + j]),
           curve_parameter(model, c, curves.parameters[first + j + 1])});
    }
  }
  const auto append_face = [&](int32_t face, const CadFaceMesh& local) -> int32_t {
    mesh.face_failures.insert(mesh.face_failures.end(), local.refinement_failures.begin(),
                              local.refinement_failures.end());
    mesh.face_stats.push_back(local.stats);
    mesh.omitted_pole_points.push_back(local.omitted_pole_points);
    for (const auto& pole : local.pole_sectors)
      mesh.pole_sectors.push_back({face, pole.use, pole.fixed, pole.free});
    mesh.periodic_corner_gaps.push_back(local.periodic_corner_gaps);
    mesh.max_periodic_corner_gap_ulps.push_back(local.max_periodic_corner_gap_ulps);
    std::vector<int32_t> global(local.vertices.size());
    for (std::size_t j = 0; j < local.vertices.size(); ++j) {
      const auto& vertex = local.vertices[j];
      if (vertex.dimension == 0)
        global[j] = vertex.entity;
      else if (vertex.dimension == 1)
        global[j] = curve_base[vertex.entity] + vertex.curve_index - 1;
      else {
        Point xyz;
        if (!geometry.jets(geometry.surface_node(face), vertex.uv.data(), 0, xyz.data(), workspace))
          return PHX_MC_INVALID_INPUT;
        global[j] = add_vertex(mesh, xyz, 2, face, vertex.uv);
        if (global[j] < 0) return PHX_MC_INDEX_RANGE_ERROR;
      }
    }
    using Boundary = std::pair<std::pair<int32_t, int32_t>, int64_t>;
    std::vector<Boundary> boundary;
    // Chord direction must agree with the oriented physical triangles, even
    // when the input loop winding and surface orientation differ independently.
    Expansion area;
    for (const auto& edge : local.boundary_edges) {
      const auto& a = local.vertices[edge.vertices[0]].uv;
      const auto& b = local.vertices[edge.vertices[1]].uv;
      area = area + Expansion::product(a[0], b[1]) - Expansion::product(a[1], b[0]);
    }
    const bool reverse_chords = area.sign() != 0 && area.sign() != model.surface_orientations[face];
    if (reverse_chords) {
      for (const int64_t loop : face_loops[static_cast<std::size_t>(face)]) {
        for (int64_t use = model.loop_use_offsets[loop]; use < model.loop_use_offsets[loop + 1];
             ++use)
          std::swap(mesh.chart.use_range[use][0], mesh.chart.use_range[use][1]);
      }
    }
    boundary.reserve(local.boundary_edges.size());
    for (const auto& edge : local.boundary_edges) {
      const bool forward = !reverse_chords;
      const auto& a = local.vertices[edge.vertices[forward ? 0 : 1]].uv;
      const auto& b = local.vertices[edge.vertices[forward ? 1 : 0]].uv;
      const int64_t chord = static_cast<int64_t>(mesh.chart.chord_use.size());
      boundary.push_back({std::minmax(edge.vertices[0], edge.vertices[1]), chord});
      mesh.chart.chord_use.push_back(edge.use);
      mesh.chart.chord_loop.push_back(use_loop[edge.use]);
      mesh.chart.chord_uv.push_back({a[0], a[1], b[0], b[1]});
      mesh.chart.chord_range.push_back(
          {chord_parameter(model, edge.use, edge.parameters[forward ? 0 : 1]),
           chord_parameter(model, edge.use, edge.parameters[forward ? 1 : 0])});
    }
    std::sort(boundary.begin(), boundary.end());
    const auto uv_record = [&](const std::array<int32_t, 3>& t) {
      return std::array<double, 6>{local.vertices[t[0]].uv[0], local.vertices[t[0]].uv[1],
                                   local.vertices[t[1]].uv[0], local.vertices[t[1]].uv[1],
                                   local.vertices[t[2]].uv[0], local.vertices[t[2]].uv[1]};
    };
    const auto chart_record = [&](const std::array<int32_t, 3>& t, int64_t mesh_row) {
      mesh.chart.triangles.push_back({global[t[0]], global[t[1]], global[t[2]]});
      mesh.chart.patches.push_back(face);
      mesh.chart.uv.push_back(uv_record(t));
      mesh.chart.chart_to_mesh.push_back(mesh_row);
      std::array<int64_t, 3> chords{-1, -1, -1};
      for (int k = 0; k < 3; ++k) {
        const std::pair<int32_t, int32_t> key = std::minmax(t[k], t[(k + 1) % 3]);
        const auto it = std::lower_bound(boundary.begin(), boundary.end(), Boundary{key, -1});
        if (it != boundary.end() && it->first == key) chords[k] = it->second;
      }
      mesh.chart.edge_chord.push_back(chords);
      return chords;
    };
    for (auto t : local.triangles) {
      if (model.surface_orientations[face] < 0) std::swap(t[1], t[2]);
      const auto chords = chart_record(t, static_cast<int64_t>(mesh.triangles.size()));
      mesh.triangles.push_back({global[t[0]], global[t[1]], global[t[2]]});
      mesh.triangle_patches.push_back(face);
      mesh.triangle_uv.push_back(uv_record(t));
      std::array<int32_t, 3> uses{-1, -1, -1};
      for (int k = 0; k < 3; ++k)
        if (chords[k] >= 0) uses[k] = static_cast<int32_t>(mesh.chart.chord_use[chords[k]]);
      mesh.triangle_edge_uses.push_back(uses);
      mesh.facet_regions.push_back(sides[face]);
    }
    for (auto sliver : local.slivers) {
      if (model.surface_orientations[face] < 0) std::swap(sliver[1], sliver[2]);
      chart_record(sliver, -1);
      mesh.sliver_uv.push_back(uv_record(sliver));
      mesh.sliver_patches.push_back(face);
    }
    return PHX_MC_OK;
  };

  // A face reads only its incident curves, by curve-local sample index.
  // Always assemble against the new global bank, even for a reused chart.
  const auto face_count = static_cast<std::size_t>(model.surface_count);
  const std::vector<uint8_t> changed = retry && previous_curves
                                           ? changed_faces(model, *previous_curves, curves)
                                           : std::vector<uint8_t>(face_count, 0U);
  const auto has_reusable_mesh = [&](std::size_t face) {
    return retry && previous_curves && retry->faces[face].retained_bytes != 0 &&
           !retry->faces[face].stage && !changed[face];
  };
  const auto has_reusable_stage = [&](std::size_t face) {
    return retry && previous_curves && retry->faces[face].stage != nullptr && !changed[face];
  };
  constexpr std::size_t kRetainedByteLimit = 8 * 1024 * 1024;

  int32_t overall = PHX_MC_OK;
  if (defer_on_encroachment && face_count > 0) {
    // Phase 1: run 2D chart refinement across all faces first. If any face
    // reports a curve-segment encroachment refusal, skip 3D flip sweeps and
    // smoothing on this pass so the shared-curve retry only smooths once.
    std::vector<CadFaceStagePtr> stages(face_count);
    std::vector<CadFaceMesh> early_results(face_count);
    std::vector<int32_t> outcomes(face_count, PHX_MC_OK);
    std::vector<uint8_t> encroached(face_count, 0U);
    const auto run_phase1 = [&](std::size_t face) {
      if (has_reusable_mesh(face) || has_reusable_stage(face)) {
        outcomes[face] = PHX_MC_OK;
        return;
      }
      outcomes[face] = guarded([&]() -> int32_t {
        const GradualNearestScope mode;
        if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
        bool face_encroached = false;
        const int32_t st = cad_refine_face_stage(
            geometry, curves, static_cast<int32_t>(face), sizes[face], tolerances[face], theta,
            stages[face], early_results[face], face_encroached, graded_pole_rings, proximity);
        encroached[face] = face_encroached ? 1U : 0U;
        return st;
      });
    };
    const auto p1_start = std::chrono::steady_clock::now();
    if (parallelism == 1 || face_count == 1) {
      for (std::size_t face = 0; face < face_count; ++face)
        run_phase1(face);
    } else {
      const auto dispatched = parallel_for(face_count, {1, static_cast<uint32_t>(parallelism)},
                                           [&](std::size_t begin, std::size_t end, ChunkContext&) {
                                             for (std::size_t face = begin; face < end; ++face)
                                               run_phase1(face);
                                           });
      if (dispatched != PHX_MC_OK) return dispatched;
    }
    mesh.face_ns += elapsed_ns(p1_start);

    bool any_encroachment = false;
    for (std::size_t face = 0; face < face_count; ++face) {
      const int32_t outcome = outcomes[face];
      if (outcome != PHX_MC_OK && outcome != PHX_MC_UNRESOLVED) return outcome;
      if (early_results[face].failure.reason != 0) {
        output = CadSurfaceMesh{};
        output.face_failures.push_back(early_results[face].failure);
        return PHX_MC_UNRESOLVED;
      }
      if (encroached[face] != 0U) any_encroachment = true;
    }

    if (any_encroachment) {
      output = CadSurfaceMesh{};
      output.deferred_encroachment = true;
      output.face_ns = mesh.face_ns;
      for (std::size_t face = 0; face < face_count; ++face) {
        if (stages[face]) {
          const auto& failures = cad_face_stage_failures(*stages[face]);
          output.face_failures.insert(output.face_failures.end(), failures.begin(), failures.end());
        }
        if (retry) {
          auto& entry = retry->faces[face];
          if (has_reusable_mesh(face) || has_reusable_stage(face)) continue;
          retry->retained_bytes -= entry.retained_bytes;
          entry = {};
          if (outcomes[face] == PHX_MC_OK && stages[face]) {
            const auto bytes = cad_face_stage_bytes(*stages[face]);
            if (bytes <= kRetainedByteLimit - retry->retained_bytes) {
              entry.stage = std::move(stages[face]);
              entry.retained_bytes = bytes;
              retry->retained_bytes += bytes;
            }
          }
        }
      }
      output.assembly_ns = elapsed_ns(surface_start) - output.face_ns;
      return PHX_MC_UNRESOLVED;
    }

    // No face reported curve encroachment: run Phase 2 (flip sweep + smooth)
    // on every face not already retained as a finished mesh.
    std::vector<CadFaceMesh> finished(face_count);
    const auto run_phase2 = [&](std::size_t face) {
      if (has_reusable_mesh(face)) {
        outcomes[face] = PHX_MC_OK;
        return;
      }
      CadFaceStage* stage_ptr =
          has_reusable_stage(face) ? retry->faces[face].stage.get() : stages[face].get();
      outcomes[face] = guarded([&]() -> int32_t {
        const GradualNearestScope mode;
        if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
        return cad_finish_face_stage(*stage_ptr, curves, finished[face]);
      });
    };
    const auto p2_start = std::chrono::steady_clock::now();
    if (parallelism == 1 || face_count == 1) {
      for (std::size_t face = 0; face < face_count; ++face)
        run_phase2(face);
    } else {
      const auto dispatched = parallel_for(face_count, {1, static_cast<uint32_t>(parallelism)},
                                           [&](std::size_t begin, std::size_t end, ChunkContext&) {
                                             for (std::size_t face = begin; face < end; ++face)
                                               run_phase2(face);
                                           });
      if (dispatched != PHX_MC_OK) return dispatched;
    }
    mesh.face_ns += elapsed_ns(p2_start);

    for (std::size_t face = 0; face < face_count; ++face) {
      const int32_t outcome = outcomes[face];
      const bool reused_mesh = has_reusable_mesh(face);
      const auto& local = reused_mesh ? retry->faces[face].mesh : finished[face];
      if (outcome != PHX_MC_OK && outcome != PHX_MC_UNRESOLVED) return outcome;
      if (outcome == PHX_MC_UNRESOLVED) overall = outcome;
      const int32_t appended = append_face(static_cast<int32_t>(face), local);
      if (appended != PHX_MC_OK) return appended;
      if (retry && !reused_mesh) {
        auto& entry = retry->faces[face];
        retry->retained_bytes -= entry.retained_bytes;
        entry = {};
        if (outcome == PHX_MC_OK) {
          const auto bytes = face_storage(local);
          if (bytes <= kRetainedByteLimit - retry->retained_bytes) {
            entry.mesh = std::move(finished[face]);
            entry.retained_bytes = bytes;
            retry->retained_bytes += bytes;
          }
        }
      }
      stages[face].reset();
      finished[face] = CadFaceMesh{};
    }
    morton_reorder(mesh);
    mesh.assembly_ns = elapsed_ns(surface_start) - mesh.face_ns;
    output = std::move(mesh);
    return overall;
  }

  // Curves are fixed before any face is prepared. Bound the unassembled
  // work, and consume its statuses and records in the original face order.
  constexpr std::size_t kFaceWindow = CadFaceRetryWindow::capacity;
  const std::size_t window = parallelism == 1 ? 1 : kFaceWindow;
  for (std::size_t first = 0; first < face_count; first += window) {
    const auto count = std::min(window, face_count - first);
    std::array<CadFaceMesh, kFaceWindow> staged;
    std::array<int32_t, kFaceWindow> outcomes;
    const auto prepare = [&](std::size_t lane) {
      const auto face = first + lane;
      if (has_reusable_mesh(face)) {
        outcomes[lane] = PHX_MC_OK;
        return;
      }
      if (has_reusable_stage(face)) {
        outcomes[lane] = guarded([&]() -> int32_t {
          const GradualNearestScope mode;
          if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
          return cad_finish_face_stage(*retry->faces[face].stage, curves, staged[lane]);
        });
        return;
      }
      outcomes[lane] = guarded([&]() -> int32_t {
        const GradualNearestScope mode;
        if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
        return cad_mesh_face(geometry, curves, static_cast<int32_t>(face), sizes[face],
                             tolerances[face], theta, staged[lane], nullptr, nullptr,
                             graded_pole_rings, proximity);
      });
    };
    const auto face_start = std::chrono::steady_clock::now();
    if (count == 1) {
      prepare(0);
    } else {
      const auto dispatched = parallel_for(count, {1, static_cast<uint32_t>(parallelism)},
                                           [&](std::size_t begin, std::size_t end, ChunkContext&) {
                                             for (std::size_t lane = begin; lane < end; ++lane)
                                               prepare(lane);
                                           });
      if (dispatched != PHX_MC_OK) return dispatched;
    }
    mesh.face_ns += elapsed_ns(face_start);
    for (std::size_t lane = 0; lane < count; ++lane) {
      const int32_t outcome = outcomes[lane];
      const auto face = first + lane;
      const bool reused = has_reusable_mesh(face);
      const auto& local = reused ? retry->faces[face].mesh : staged[lane];
      if (outcome != PHX_MC_OK && outcome != PHX_MC_UNRESOLVED) return outcome;
      if (local.failure.reason != 0) {
        output = CadSurfaceMesh{};
        output.face_failures = std::move(mesh.face_failures);
        output.face_failures.push_back(local.failure);
        return PHX_MC_UNRESOLVED;
      }
      if (outcome == PHX_MC_UNRESOLVED) overall = outcome;
      const int32_t appended = append_face(static_cast<int32_t>(face), local);
      if (appended != PHX_MC_OK) return appended;
      if (retry && !reused) {
        auto& entry = retry->faces[face];
        retry->retained_bytes -= entry.retained_bytes;
        entry = {};
        if (outcome == PHX_MC_OK) {
          const auto bytes = face_storage(local);
          if (bytes <= kRetainedByteLimit - retry->retained_bytes) {
            entry.mesh = std::move(staged[lane]);
            entry.retained_bytes = bytes;
            retry->retained_bytes += bytes;
          }
        }
      }
      staged[lane] = CadFaceMesh{};
    }
  }
  morton_reorder(mesh);
  mesh.assembly_ns = elapsed_ns(surface_start) - mesh.face_ns;
  output = std::move(mesh);
  return overall;
}

namespace {

// Shifts uv by whole periods of `face` to the copy nearest `near`.
void nearest_period(const phx_mc_cad_model& model, int32_t face, const std::array<double, 2>& near,
                    std::array<double, 2>& uv) {
  if (!model.surface_periods) return;
  for (int k = 0; k < 2; ++k) {
    const double period = model.surface_periods[2 * face + k];
    if (period > 0.0 && std::isfinite(period))
      uv[k] += period * std::nearbyint((near[k] - uv[k]) / period);
  }
}

}  // namespace

int32_t cad_split_surface_edge(const cad::CadGeometry& geometry, cad::CurveDiscretization& curves,
                               CadSurfaceMesh& mesh, int32_t a, int32_t b,
                               phx_mc_cad_boundary_split& record) {
  const auto& model = geometry.model();
  const auto count = static_cast<int64_t>(mesh.points.size());
  if (a < 0 || b < 0 || a >= count || b >= count || a == b) return PHX_MC_INVALID_ARGUMENT;
  struct Incident {
    std::size_t row;
    int k;
  };
  std::vector<Incident> incident;
  for (std::size_t t = 0; t < mesh.triangles.size(); ++t)
    for (int k = 0; k < 3; ++k) {
      const int32_t x = mesh.triangles[t][k], y = mesh.triangles[t][(k + 1) % 3];
      if ((x == a && y == b) || (x == b && y == a)) incident.push_back({t, k});
    }
  if (incident.size() != 2) return PHX_MC_UNRESOLVED;
  int64_t curve_edge = -1;
  for (std::size_t e = 0; e < mesh.curve_edges.size() && curve_edge < 0; ++e) {
    const auto& edge = mesh.curve_edges[e];
    if ((edge[0] == a && edge[1] == b) || (edge[0] == b && edge[1] == a))
      curve_edge = static_cast<int64_t>(e);
  }
  if (curve_edge < 0 &&
      mesh.triangle_patches[incident[0].row] != mesh.triangle_patches[incident[1].row])
    return PHX_MC_UNRESOLVED;
  // Chart rows of the two triangles; a curve edge must be a published chord
  // edge of both (an edge at a pole, carried by a collapsed sliver, is not
  // split). Checked before anything changes.
  auto& chart = mesh.chart;
  std::array<std::size_t, 2> chart_rows{};
  for (int i = 0; i < 2; ++i) {
    chart_rows[i] = chart.chart_to_mesh.size();
    for (std::size_t r = 0; r < chart.chart_to_mesh.size(); ++r)
      if (chart.chart_to_mesh[r] == static_cast<int64_t>(incident[i].row)) {
        chart_rows[i] = r;
        break;
      }
    if (chart_rows[i] == chart.chart_to_mesh.size()) return PHX_MC_INTERNAL_ERROR;
    if (curve_edge >= 0 && chart.edge_chord[chart_rows[i]][incident[i].k] < 0)
      return PHX_MC_UNRESOLVED;
  }
  cad::EvaluationWorkspace workspace;
  Point xyz{};
  int8_t dimension = 2;
  int32_t carrier = -1;
  std::array<double, 2> parameters{kNaN, kNaN};
  const auto corner_uv = [](const std::array<double, 6>& record_uv, int j) {
    return std::array<double, 2>{record_uv[2 * (j % 3)], record_uv[2 * (j % 3) + 1]};
  };
  const auto record_midpoint = [&](const Incident& use) {
    const auto& uv = mesh.triangle_uv[use.row];
    const auto p = corner_uv(uv, use.k), q = corner_uv(uv, use.k + 1);
    return std::array<double, 2>{0.5 * p[0] + 0.5 * q[0], 0.5 * p[1] + 0.5 * q[1]};
  };
  if (curve_edge >= 0) {
    carrier = mesh.curve_edge_curves[curve_edge];
    const auto& range = mesh.curve_edge_parameters[curve_edge];
    const double t = 0.5 * range[0] + 0.5 * range[1];
    if (!geometry.jets(geometry.curve_node(carrier), &t, 0, xyz.data(), workspace))
      return PHX_MC_INVALID_INPUT;
    dimension = 1;
    parameters = {t, kNaN};
  } else {
    carrier = mesh.triangle_patches[incident[0].row];
    parameters = record_midpoint(incident[0]);
    if (!geometry.jets(geometry.surface_node(carrier), parameters.data(), 0, xyz.data(), workspace))
      return PHX_MC_INVALID_INPUT;
  }
  // Stage all fallible p-curve evaluations and periodic-aligned orientations
  // before mutating mesh, chart, or curves so mid-split failures leave state intact.
  struct SplitSidePlan {
    std::array<double, 2> um{};
    std::array<double, 2> um_chord{};
    double p = 0.0;
    bool forward = true;
  };
  std::array<SplitSidePlan, 2> side_plans{};
  for (int i = 0; i < 2; ++i) {
    const Incident& use = incident[i];
    const std::size_t row = use.row;
    const int k = use.k;
    const auto record_uv = mesh.triangle_uv[row];
    const auto ux = corner_uv(record_uv, k), uy = corner_uv(record_uv, k + 1);
    const int32_t face = mesh.triangle_patches[row];
    const std::array<double, 2> near = record_midpoint(use);
    side_plans[i].um = near;
    side_plans[i].um_chord = near;
    if (curve_edge >= 0) {
      const int64_t chord = chart.edge_chord[chart_rows[i]][k];
      const auto range = chart.chord_range[chord];
      const auto chord_uv = chart.chord_uv[chord];
      const double p = 0.5 * range[0] + 0.5 * range[1];
      std::array<double, 2> eval_uv{};
      if (!geometry.jets(geometry.pcurve_node(chart.chord_use[chord]), &p, 0, eval_uv.data(),
                         workspace)) {
        return PHX_MC_INVALID_INPUT;
      }
      std::array<double, 2> um = eval_uv;
      nearest_period(model, face, near, um);
      const std::array<double, 2> c_start{chord_uv[0], chord_uv[1]};
      const std::array<double, 2> c_end{chord_uv[2], chord_uv[3]};
      const std::array<double, 2> c_mid{0.5 * c_start[0] + 0.5 * c_end[0],
                                        0.5 * c_start[1] + 0.5 * c_end[1]};
      std::array<double, 2> um_chord = eval_uv;
      nearest_period(model, face, c_mid, um_chord);
      auto aligned_dist2 = [&](std::array<double, 2> uv, const std::array<double, 2>& ref) {
        nearest_period(model, face, ref, uv);
        const double du = uv[0] - ref[0], dv = uv[1] - ref[1];
        return du * du + dv * dv;
      };
      const double d_fwd = aligned_dist2(c_start, ux) + aligned_dist2(c_end, uy);
      const double d_rev = aligned_dist2(c_start, uy) + aligned_dist2(c_end, ux);
      side_plans[i].um = um;
      side_plans[i].um_chord = um_chord;
      side_plans[i].p = p;
      side_plans[i].forward = (d_fwd <= d_rev);
    }
  }
  const int32_t m = add_vertex(mesh, xyz, dimension, carrier, parameters);
  if (m < 0) return PHX_MC_INDEX_RANGE_ERROR;
  for (int i = 0; i < 2; ++i) {
    const Incident& use = incident[i];
    const std::size_t row = use.row;
    const int k = use.k;
    const auto triangle = mesh.triangles[row];
    const int32_t x = triangle[k], y = triangle[(k + 1) % 3], opposite = triangle[(k + 2) % 3];
    const auto record_uv = mesh.triangle_uv[row];
    const auto ux = corner_uv(record_uv, k), uy = corner_uv(record_uv, k + 1),
               uc = corner_uv(record_uv, k + 2);
    const int32_t face = mesh.triangle_patches[row];
    const std::array<double, 2>& um = side_plans[i].um;
    const std::size_t chart_row = chart_rows[i];
    const auto chords = chart.edge_chord[chart_row];
    int64_t chord_xm = -1, chord_my = -1;
    if (curve_edge >= 0) {
      const int64_t chord = chords[k];
      const auto range = chart.chord_range[chord];
      const auto chord_uv = chart.chord_uv[chord];
      const double p = side_plans[i].p;
      const std::array<double, 2>& um_chord = side_plans[i].um_chord;
      const bool forward = side_plans[i].forward;
      chart.chord_uv[chord] = {chord_uv[0], chord_uv[1], um_chord[0], um_chord[1]};
      chart.chord_range[chord] = {range[0], p};
      const auto added = static_cast<int64_t>(chart.chord_use.size());
      chart.chord_use.push_back(chart.chord_use[chord]);
      chart.chord_loop.push_back(chart.chord_loop[chord]);
      chart.chord_uv.push_back({um_chord[0], um_chord[1], chord_uv[2], chord_uv[3]});
      chart.chord_range.push_back({p, range[1]});
      chord_xm = forward ? chord : added;
      chord_my = forward ? added : chord;
    }
    const auto uv_record = [](const std::array<double, 2>& p, const std::array<double, 2>& q,
                              const std::array<double, 2>& r) {
      return std::array<double, 6>{p[0], p[1], q[0], q[1], r[0], r[1]};
    };
    const auto new_row = static_cast<int64_t>(mesh.triangles.size());
    const auto uses = mesh.triangle_edge_uses[row];
    mesh.triangles[row] = {x, m, opposite};
    mesh.triangle_uv[row] = uv_record(ux, um, uc);
    mesh.triangle_edge_uses[row] = {uses[k], -1, uses[(k + 2) % 3]};
    mesh.triangles.push_back({m, y, opposite});
    mesh.triangle_patches.push_back(face);
    mesh.triangle_uv.push_back(uv_record(um, uy, uc));
    mesh.triangle_edge_uses.push_back({uses[k], uses[(k + 1) % 3], -1});
    mesh.facet_regions.push_back(mesh.facet_regions[row]);
    chart.triangles[chart_row] = {x, m, opposite};
    chart.uv[chart_row] = uv_record(ux, um, uc);
    chart.edge_chord[chart_row] = {chord_xm, -1, chords[(k + 2) % 3]};
    chart.triangles.push_back({m, y, opposite});
    chart.patches.push_back(face);
    chart.uv.push_back(uv_record(um, uy, uc));
    chart.chart_to_mesh.push_back(new_row);
    chart.edge_chord.push_back({chord_my, chords[(k + 1) % 3], -1});
  }
  if (curve_edge >= 0) {
    const auto edge = mesh.curve_edges[curve_edge];
    const auto range = mesh.curve_edge_parameters[curve_edge];
    const double t = parameters[0];
    mesh.curve_edges[curve_edge] = {edge[0], m};
    mesh.curve_edge_parameters[curve_edge] = {range[0], t};
    mesh.curve_edges.push_back({m, edge[1]});
    mesh.curve_edge_curves.push_back(carrier);
    mesh.curve_edge_parameters.push_back({t, range[1]});
    // The shared discretization keeps its normalized parameters sorted.
    const double first = model.curve_ranges[2 * carrier],
                 last = model.curve_ranges[2 * carrier + 1];
    const double s = (t - first) / (last - first);
    const auto begin = curves.parameters.begin() + curves.offsets[carrier];
    const auto end = curves.parameters.begin() + curves.offsets[carrier + 1];
    curves.parameters.insert(std::lower_bound(begin, end, s), s);
    for (std::size_t c = static_cast<std::size_t>(carrier) + 1; c < curves.offsets.size(); ++c)
      ++curves.offsets[c];
  }
  record.vertices[0] = a;
  record.vertices[1] = b;
  record.vertex = m;
  record.dimension = dimension;
  record.carrier = carrier;
  record.parameters[0] = parameters[0];
  record.parameters[1] = parameters[1];
  return PHX_MC_OK;
}

namespace {

struct PlcResultDeleter {
  void operator()(phx_mc_plc3d_result* r) const noexcept { phx_mc_plc3d_free(r); }
};
struct TetMeshDeleter {
  void operator()(phx_mc_tet_mesh* m) const noexcept { phx_mc_tet_mesh_free(m); }
};
using PlcHandle = std::unique_ptr<phx_mc_plc3d_result, PlcResultDeleter>;

// Fixed-boundary PLC recovery: one facet per surface triangle (its row), the
// triangle's region sides, curve segments as protected PLC edges.
int32_t recover_surface(const CadSurfaceMesh& s, PlcHandle& handle, double uniform_radius = 0.0,
                        int32_t parallelism = 1) {
  const auto count = static_cast<int64_t>(s.triangles.size());
  std::vector<int64_t> offsets(static_cast<std::size_t>(count) + 1);
  std::vector<int32_t> facets(static_cast<std::size_t>(count));
  for (int64_t t = 0; t <= count; ++t)
    offsets[static_cast<std::size_t>(t)] = 3 * t;
  for (int64_t t = 0; t < count; ++t)
    facets[static_cast<std::size_t>(t)] = static_cast<int32_t>(t);
  phx_mc_plc3d_result* result = nullptr;
  phx_mc_plc3d_prepare_source_request request{};
  request.point_count = static_cast<int64_t>(s.points.size());
  request.points = reinterpret_cast<const double*>(s.points.data());
  request.polygon_count = count;
  request.polygon_vertex_count = 3 * count;
  request.polygon_offsets = offsets.data();
  request.polygon_vertices = reinterpret_cast<const int32_t*>(s.triangles.data());
  request.polygon_facets = facets.data();
  request.facet_count = count;
  request.facet_regions = reinterpret_cast<const int32_t*>(s.facet_regions.data());
  request.segment_count = static_cast<int64_t>(s.curve_edges.size());
  request.segments = reinterpret_cast<const int32_t*>(s.curve_edges.data());
  request.boundary_policy = PHX_MC_TET_MESH_BOUNDARY_FIXED;
  request.result = &result;
  int32_t status = PHX_MC_OK;
  if (uniform_radius > 0.0) {
    double preseeded_radius = 0.0;
    status = phx_mc_plc3d_recover_uniform_sized(&request, uniform_radius, parallelism,
                                                &preseeded_radius);
  } else {
    status = phx_mc_plc3d_recover(&request);
  }
  handle.reset(result);
  return status;
}

double squared_length(const Point& p, const Point& q) {
  const double x = p[0] - q[0], y = p[1] - q[1], z = p[2] - q[2];
  return x * x + y * y + z * z;
}

// Unmet cells split by cause (stats.unmet_forced_cells and
// unmet_unforced_cells), decided per unmet cell. A cell on a surface curve
// edge AB lies in the meshed wedge between the edge's two boundary triangles
// ABC, ABD, so its dihedral at AB is at most that wedge, which tends to the
// true wedge w between the two faces at the curve as the mesh refines: when
// w is below the minimum dihedral target, no tetrahedralization of a
// boundary resolving that curve meets it there. w at an end point of AB is
// the angle in the plane across the curve tangent T (the curve's own
// derivative) between the face conormals m = n x T (n = Su x Sv of the face
// at the triangle's uv), each turned toward its triangle's apex; it is the
// reflex 2 pi - angle when the cell's centroid falls outside the cone of the
// two conormals. An end where the tangent or a normal vanishes (a pole)
// defines no wedge; a seam (both triangles on one face) has none. A curve
// edge is a forced edge when w is below the target at each end that defines
// it. An unmet cell is forced only when every one of its records is a
// dihedral record and every edge of it whose dihedral is below the target is
// a forced edge; any other failure (radius-edge, size, validity, a small
// dihedral off the rim) leaves it unforced.
// The radius-edge bound is never forced by the wedge: with AB = AC = BD = 1,
// C on one face across A and D on the other across B, the circumcenter is
// (1/2, 1/2, tan(w/2)/2) in the frame of A, AB, AC, so the radius-edge ratio
// is sqrt(1/2 + tan^2(w/2)/4) <= 2 for every w up to 2 atan(sqrt 14) (150
// deg): any wedge admits a cell meeting the radius-edge bound 2 there.
// A rim below the target forces more than its own cells, which is why the
// run stays UNRESOLVED and the rim is reported (curve_wedges): a cell on rim
// edge AB (length L) meeting the radius-edge bound has circumradius >= L/2,
// so every edge >= L/4 and its other corners C, D lie >= L/4 from the rim;
// the cell across its face ACD lies in the solid within O(L) of the rim,
// whose thickness there is O(w L), so its height over an edge >= L/4 is
// O(w L) and one of its dihedrals, at an edge off the rim, is O(w): below
// the target for a small w whatever the apex placement. Either the rim cells
// fail radius-edge or their neighbors fail the dihedral off the rim, so the
// dihedral target is unattainable in a neighborhood of such a rim for any
// mesh; only relaxing the target resolves it. That neighborhood is not
// decidable cell by cell, so its cells stay unforced.
// curve_wedges (when given, one per model curve, NaN where undefined): the
// smallest true wedge in degrees over the curve edges' defined ends, filled
// only when some unmet cell is unforced. forced_ids (when given) receives the
// forced cells' ids in ascending order.
int32_t count_forced_cells(const cad::CadGeometry& geometry, const CadSurfaceMesh& surface,
                           const TetMesh& state, const std::vector<TetUnmetRecord>& records,
                           double target_degrees, int64_t& forced, int64_t& unforced,
                           std::vector<double>* curve_wedges, std::vector<uint64_t>* forced_ids) {
  forced = 0;
  unforced = 0;
  const double target = target_degrees * (std::numbers::pi / 180.0);
  const auto surface_points = static_cast<int32_t>(surface.points.size());
  using Edge = std::array<int32_t, 3>;  // low, high, row
  std::vector<Edge> curve_edges;
  curve_edges.reserve(surface.curve_edges.size());
  for (std::size_t k = 0; k < surface.curve_edges.size(); ++k) {
    const auto [a, b] = std::minmax(surface.curve_edges[k][0], surface.curve_edges[k][1]);
    curve_edges.push_back({a, b, static_cast<int32_t>(k)});
  }
  std::sort(curve_edges.begin(), curve_edges.end());
  const auto find_edge = [&](int32_t a, int32_t b) -> int32_t {
    const auto [low, high] = std::minmax(a, b);
    const auto it = std::lower_bound(curve_edges.begin(), curve_edges.end(), Edge{low, high, -1});
    return it != curve_edges.end() && (*it)[0] == low && (*it)[1] == high ? (*it)[2] : -1;
  };
  // Surface triangles on each curve edge: (curve edge row, triangle).
  std::vector<std::array<int32_t, 2>> sides;
  for (std::size_t t = 0; t < surface.triangles.size(); ++t)
    for (int k = 0; k < 3; ++k) {
      const int32_t row = find_edge(surface.triangles[t][k], surface.triangles[t][(k + 1) % 3]);
      if (row >= 0) sides.push_back({row, static_cast<int32_t>(t)});
    }
  std::sort(sides.begin(), sides.end());
  cad::EvaluationWorkspace workspace;
  const auto cross = [](const double* x, const double* y, double* z) {
    z[0] = x[1] * y[2] - x[2] * y[1];
    z[1] = x[2] * y[0] - x[0] * y[2];
    z[2] = x[0] * y[1] - x[1] * y[0];
  };
  const auto dot = [](const double* x, const double* y) {
    return x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
  };
  // The true wedge at end `end` of curve edge `row` on the side of `inside`
  // (a point of the cell), NaN where undefined; false when the geometry
  // cannot be evaluated.
  const auto wedge = [&](int32_t row, int end, const std::array<int32_t, 2>& triangles,
                         const double* inside, double& angle) {
    const auto& edge = surface.curve_edges[row];
    const int32_t vertex = edge[end];
    const double t = surface.curve_edge_parameters[row][end];
    double curve[6];
    if (!geometry.jets(geometry.curve_node(surface.curve_edge_curves[row]), &t, 1, curve,
                       workspace))
      return false;
    double tangent[3] = {curve[3], curve[4], curve[5]};
    const double speed = std::sqrt(dot(tangent, tangent));
    angle = std::numeric_limits<double>::quiet_NaN();
    if (!(speed > 0) || !std::isfinite(speed)) return true;
    for (double& x : tangent)
      x /= speed;
    const double* p = surface.points[vertex].data();
    double conormals[2][3];
    for (int side = 0; side < 2; ++side) {
      const auto& triangle = surface.triangles[triangles[side]];
      int corner = 0, apex = 0;
      for (int k = 0; k < 3; ++k) {
        if (triangle[k] == vertex) corner = k;
        if (triangle[k] != edge[0] && triangle[k] != edge[1]) apex = triangle[k];
      }
      const auto& uv = surface.triangle_uv[triangles[side]];
      const double parameters[2] = {uv[2 * corner], uv[2 * corner + 1]};
      double jet[9], normal[3], m[3], toward[3];
      if (!geometry.jets(geometry.surface_node(surface.triangle_patches[triangles[side]]),
                         parameters, 1, jet, workspace))
        return false;
      cross(jet + 3, jet + 6, normal);
      cross(normal, tangent, m);
      for (int k = 0; k < 3; ++k)
        toward[k] = surface.points[apex][k] - p[k];
      const double length = std::sqrt(dot(m, m)) * (dot(m, toward) < 0 ? -1.0 : 1.0);
      if (!(std::abs(length) > 0) || !std::isfinite(length)) return true;
      for (int k = 0; k < 3; ++k)
        conormals[side][k] = m[k] / length;
    }
    double g[3];
    for (int k = 0; k < 3; ++k)
      g[k] = inside[k] - p[k];
    const double along = dot(g, tangent);
    for (int k = 0; k < 3; ++k)
      g[k] -= along * tangent[k];
    const double c = std::clamp(dot(conormals[0], conormals[1]), -1.0, 1.0);
    const double g0 = dot(g, conormals[0]), g1 = dot(g, conormals[1]);
    const double determinant = 1.0 - c * c;
    const bool within = determinant > 0 ? g0 - c * g1 >= 0 && g1 - c * g0 >= 0 : g0 > 0;
    angle = within ? std::acos(c) : 2 * std::numbers::pi - std::acos(c);
    return true;
  };
  // Records grouped by cell: a cell is forced only if all its records are
  // dihedral records.
  std::vector<std::pair<uint64_t, bool>> cells;
  cells.reserve(records.size());
  for (const TetUnmetRecord& record : records)
    cells.push_back({record.cell_id, record.criterion == PHX_MC_TET_UNMET_DIHEDRAL});
  std::sort(cells.begin(), cells.end());
  std::size_t next = 0;
  for (std::size_t first = 0; first < cells.size(); first = next) {
    const uint64_t id = cells[first].first;
    bool dihedral_only = true;
    for (next = first; next < cells.size() && cells[next].first == id; ++next)
      dihedral_only = dihedral_only && cells[next].second;
    const int32_t slot = state.cell_slot(id);
    bool is_forced = dihedral_only && slot >= 0;
    const Tetrahedron* tet = is_forced ? &state.tet(slot) : nullptr;
    const double* q[4] = {};
    for (int k = 0; k < 4 && is_forced; ++k) {
      q[k] = tet->v[k] == kDeadVertex ? nullptr : state.point(tet->v[k]);
      is_forced = q[k] != nullptr;
    }
    double centroid[3] = {0, 0, 0};
    for (int k = 0; k < 4 && is_forced; ++k)
      for (int axis = 0; axis < 3; ++axis)
        centroid[axis] += 0.25 * q[k][axis];
    bool any_small = false;
    for (int i = 0; i < 4 && is_forced; ++i)
      for (int j = i + 1; j < 4 && is_forced; ++j) {
        // Dihedral at edge ij: the angle between the face normals of
        // (i, j, k) and (i, j, l) taken with the same edge vector.
        int k = 0;
        while (k == i || k == j)
          ++k;
        const int l = 6 - i - j - k;
        double e[3], f[3], g[3], nk[3], nl[3];
        for (int axis = 0; axis < 3; ++axis) {
          e[axis] = q[j][axis] - q[i][axis];
          f[axis] = q[k][axis] - q[i][axis];
          g[axis] = q[l][axis] - q[i][axis];
        }
        cross(e, f, nk);
        cross(e, g, nl);
        const double scale = std::sqrt(dot(nk, nk) * dot(nl, nl));
        const double dihedral =
            scale > 0 ? std::acos(std::clamp(dot(nk, nl) / scale, -1.0, 1.0)) : 0.0;
        if (!(dihedral < target)) continue;
        any_small = true;
        is_forced = false;
        if (tet->v[i] >= surface_points || tet->v[j] >= surface_points) continue;
        const int32_t row = find_edge(tet->v[i], tet->v[j]);
        if (row < 0) continue;
        const auto side =
            std::lower_bound(sides.begin(), sides.end(), std::array<int32_t, 2>{row, -1});
        if (sides.end() - side < 2 || (*side)[0] != row || side[1][0] != row ||
            (sides.end() - side > 2 && side[2][0] == row))
          continue;
        const std::array<int32_t, 2> triangles{(*side)[1], side[1][1]};
        if (surface.triangle_patches[triangles[0]] == surface.triangle_patches[triangles[1]])
          continue;
        double at_start = 0, at_end = 0;
        if (!wedge(row, 0, triangles, centroid, at_start) ||
            !wedge(row, 1, triangles, centroid, at_end))
          return PHX_MC_INVALID_INPUT;
        // NaN compares false: an undefined end neither forces nor clears.
        is_forced = (std::isnan(at_start) || at_start < target) &&
                    (std::isnan(at_end) || at_end < target) &&
                    !(std::isnan(at_start) && std::isnan(at_end));
      }
    // A dihedral record whose small angle this binary64 check does not see
    // (at the threshold) is not explained by a forced edge.
    is_forced = is_forced && any_small;
    (is_forced ? forced : unforced) += 1;
    if (is_forced && forced_ids) forced_ids->push_back(id);
  }
  if (unforced == 0 || !curve_wedges) return PHX_MC_OK;
  // Every rim edge once, its side decided by the centroid of a cell on it.
  std::vector<bool> seen(surface.curve_edges.size(), false);
  const auto& complex = state.complex();
  for (std::size_t slot = 0; slot < complex.tets.size(); ++slot) {
    const Tetrahedron& tet = complex.tets[slot];
    if (tet.v[0] == kDeadVertex || is_ghost(tet)) continue;
    double centroid[3] = {0, 0, 0};
    for (int k = 0; k < 4; ++k)
      for (int axis = 0; axis < 3; ++axis)
        centroid[axis] += 0.25 * state.point(tet.v[k])[axis];
    for (int i = 0; i < 4; ++i)
      for (int j = i + 1; j < 4; ++j) {
        if (tet.v[i] >= surface_points || tet.v[j] >= surface_points) continue;
        const int32_t row = find_edge(tet.v[i], tet.v[j]);
        if (row < 0 || seen[static_cast<std::size_t>(row)]) continue;
        seen[static_cast<std::size_t>(row)] = true;
        const auto side =
            std::lower_bound(sides.begin(), sides.end(), std::array<int32_t, 2>{row, -1});
        if (sides.end() - side < 2 || (*side)[0] != row || side[1][0] != row ||
            (sides.end() - side > 2 && side[2][0] == row))
          continue;
        const std::array<int32_t, 2> triangles{(*side)[1], side[1][1]};
        if (surface.triangle_patches[triangles[0]] == surface.triangle_patches[triangles[1]])
          continue;
        double& smallest = (*curve_wedges)[static_cast<std::size_t>(
            surface.curve_edge_curves[static_cast<std::size_t>(row)])];
        for (int end = 0; end < 2; ++end) {
          double angle = 0;
          if (!wedge(row, end, triangles, centroid, angle)) return PHX_MC_INVALID_INPUT;
          const double degrees = angle * (180.0 / std::numbers::pi);
          if (!std::isnan(degrees) && !(degrees >= smallest)) smallest = degrees;
        }
      }
  }
  return PHX_MC_OK;
}

}  // namespace

int32_t cad_mesh_volume(const cad::CadGeometry& geometry, cad::CurveDiscretization& curves,
                        CadSurfaceMesh& surface, const double* sizes,
                        const CadVolumeControls& controls, CadVolumeMesh& result,
                        const CadForcedRefusal* forced) {
  result = CadVolumeMesh{};
  auto& stats = result.stats;
  const auto& model = geometry.model();
  if (!sizes || controls.geometry_order < 1 || controls.geometry_order > 3 ||
      controls.parallelism == 0) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  const auto volume_start = std::chrono::steady_clock::now();
  double smallest = std::numeric_limits<double>::infinity();
  bool uniform_sizes = controls.proximity == nullptr && model.surface_count > 0;
  for (int64_t f = 0; f < model.surface_count; ++f) {
    const double h = sizes[f];
    smallest = std::min(smallest, h);
    uniform_sizes = uniform_sizes && std::isfinite(h) && h > 0.0 && h == sizes[0];
  }
  const bool affine_reserve = controls.sampled_minimum_scaled_jacobian > 0.0 ||
                              controls.sampled_minimum_determinant_ratio > 0.0;
  // Leave headroom below the requested cap before improving the affine
  // cells. Source charts and the fixed wall are not part of this fill.
  constexpr double reserve = 0.90;
  const double uniform_radius =
      uniform_sizes ? (affine_reserve ? smallest * reserve : smallest) : 0.0;
  const int32_t recovery_parallelism = static_cast<int32_t>(std::min<std::uint64_t>(
      controls.parallelism, static_cast<std::uint64_t>(std::numeric_limits<int32_t>::max())));
  PlcHandle recovery;
  for (int attempt = 0;; ++attempt) {
    phx_mc_cad_boundary_split split{};
    int32_t a = -1, b = -1;
    if (attempt == 0 && forced && forced->a >= 0) {
      split.entity_kind = PHX_MC_PLC_ENTITY_EDGE;
      split.entity = -1;
      a = forced->a;
      b = forced->b;
    } else {
      ++stats.recovery_attempts;
      const int32_t status =
          recover_surface(surface, recovery, uniform_radius, recovery_parallelism);
      stats.recovery_status = status;
      if (status == PHX_MC_OK) break;
      if (!recovery) return status;
      int32_t reason = 0, first_kind = 0, second_kind = 0;
      int64_t first = -1, second = -1;
      double deviation = 0.0, bound = 0.0;
      phx_mc_plc3d_failure(recovery.get(), &reason, &first_kind, &first, &second_kind, &second,
                           &deviation, &bound);
      stats.recovery_reason = reason;
      stats.failure_kind = first_kind;
      stats.failure_entity = first;
      // PLC recovery refuses a flat-to-rounding triangle (smallest-angle sine below the
      // determinant floor) before recovery; its sine is the evidence.
      if (reason == PHX_MC_PLC_INVALID_FACET) stats.failure_measure = deviation;
      if (reason == PHX_MC_PLC_FIXED_SEGMENT || reason == PHX_MC_PLC_FIXED_FACET ||
          reason == PHX_MC_PLC_STEINER_SUPPRESSION) {
        const auto& edges = recovery->recovery.plc_edges;
        const auto points = static_cast<int32_t>(surface.points.size());
        if (first_kind == PHX_MC_PLC_ENTITY_EDGE && first >= 0 &&
            static_cast<std::size_t>(2 * first + 1) < edges.size()) {
          a = edges[static_cast<std::size_t>(2 * first)];
          b = edges[static_cast<std::size_t>(2 * first + 1)];
          if (a >= points || b >= points) a = b = -1;
        } else if (first_kind == PHX_MC_PLC_ENTITY_FACET && first >= 0 &&
                   static_cast<std::size_t>(first) < surface.triangles.size()) {
          const auto& t = surface.triangles[static_cast<std::size_t>(first)];
          double longest = -1.0;
          for (int k = 0; k < 3; ++k) {
            const double length =
                squared_length(surface.points[t[k]], surface.points[t[(k + 1) % 3]]);
            if (length > longest) {
              longest = length;
              a = t[k];
              b = t[(k + 1) % 3];
            }
          }
        }
      }
      recovery.reset();
      split.reason = reason;
      split.entity_kind = first_kind;
      split.entity = first;
      if (attempt > 0 || a < 0) {
        stats.volume_ns = elapsed_ns(volume_start);
        return PHX_MC_UNRESOLVED;
      }
    }
    const int32_t split_status = cad_split_surface_edge(geometry, curves, surface, a, b, split);
    if (split_status != PHX_MC_OK) {
      stats.volume_ns = elapsed_ns(volume_start);
      return split_status == PHX_MC_UNRESOLVED ? PHX_MC_UNRESOLVED : split_status;
    }
    result.splits.push_back(split);
    ++stats.boundary_splits;
  }
  // Volume refinement size is an upper bound on each cell's circumradius; the
  // request h is passed as that bound unchanged. Refinement seeds the interior
  // with the coarsest lattice meeting it (refine3d.cpp): at requested size h
  // every cell has circumradius at most h, whereas passing the regular-tet
  // circumradius h * sqrt(6) / 4 would oversample by several multiples. Each
  // surface point takes the smallest h of its faces, the rest the smallest h
  // overall; refinement interpolates inside.
  const auto surface_points = surface.points.size();
  const auto& recovered = recovery->recovery;
  const std::size_t point_count = recovered.points.size() / 3;
  std::vector<double> targets;
  if (uniform_sizes) {
    targets.assign(point_count, smallest);
  } else {
    targets.assign(point_count, std::numeric_limits<double>::infinity());
    for (std::size_t t = 0; t < surface.triangles.size(); ++t) {
      const int32_t face = surface.triangle_patches[t];
      for (int32_t v : surface.triangles[t]) {
        targets[v] = std::min(targets[v], sizes[face]);
        // A proximity control's size at the point bounds it too.
        if (controls.proximity)
          targets[v] =
              std::min(targets[v], controls.proximity->size(face, surface.points[v].data()));
      }
    }
    for (double& target : targets)
      target = std::isfinite(target) ? target : smallest;
  }
  phx_mc_tet_mesh_create_request create{};
  create.point_count = static_cast<int64_t>(point_count);
  create.tetrahedron_count = static_cast<int64_t>(recovered.tets.size() / 4);
  create.face_count = static_cast<int64_t>(recovered.faces.size() / 3);
  create.face_sources = recovered.face_sources.data();
  create.segment_count = static_cast<int64_t>(recovered.segments.size() / 2);
  create.segment_sources = recovered.segment_sources.data();
  create.boundary_policy = PHX_MC_TET_MESH_BOUNDARY_FIXED;
  phx_mc_tet_mesh* raw = nullptr;
  create.result = &raw;
  const int32_t created = phx_mc_tet_mesh_create_from_plc(recovery.get(), &create, nullptr, 0);
  std::unique_ptr<phx_mc_tet_mesh, TetMeshDeleter> handle(raw);
  recovery.reset();
  if (created != PHX_MC_OK) return created;
  TetMesh& state = tet_mesh_state(*handle);
  if (affine_reserve) {
    for (double& target : targets)
      target *= reserve;
  }
  const int32_t refined =
      refine_mesh(state, controls.radius_edge_bound, targets, stats.refine_inserted,
                  stats.refine_unmet, controls.parallelism);
  if (refined != PHX_MC_OK && refined != PHX_MC_UNRESOLVED) return refined;
  if (affine_reserve) {
    double maximum_target = 0.0;
    for (int64_t f = 0; f < model.surface_count; ++f) {
      maximum_target = std::max(maximum_target, sizes[f]);
    }
    targets.clear();
    targets.reserve(state.vertex_slot_count());
    for (std::size_t slot = 0; slot < state.vertex_slot_count(); ++slot) {
      const auto vertex = static_cast<int32_t>(slot);
      if (state.live_vertex(vertex)) {
        targets.push_back(std::min(maximum_target, state.vertex_size(vertex) / reserve));
      }
    }
  }
  TetQualityRequest quality{controls.radius_edge_bound, controls.minimum_dihedral_degrees,
                            controls.minimum_relative_determinant};
  if (affine_reserve) {
    quality.minimum_relative_determinant = std::max(0.20, controls.minimum_relative_determinant);
    quality.absolute_size_limit = true;
  }
  if (controls.maximum_dihedral_degrees == 90.0) {
    quality.upper_angle_cosine = 0.0;
  } else if (controls.maximum_dihedral_degrees < 180.0) {
    quality.upper_angle_cosine =
        std::max(-1.0, angle::cosine(controls.maximum_dihedral_degrees * (angle::kPi / 180.0)));
  }
  const std::span<const double> improvement_sizes =
      affine_reserve ? std::span<const double>(targets) : std::span<const double>();
  const int32_t improved =
      improve_mesh(state, quality, improvement_sizes, stats.improve_inserted,
                   stats.improve_collapsed, stats.improve_relocated, stats.unmet_cells);
  if (improved != PHX_MC_OK && improved != PHX_MC_UNRESOLVED) return improved;
  result.curve_rim_wedges.assign(static_cast<std::size_t>(model.curve_count),
                                 std::numeric_limits<double>::quiet_NaN());
  if (stats.unmet_cells > 0) {
    // The split uses improve_mesh's own final records (one or more per
    // unmet cell, the set unmet_cells counts), not a second evaluation:
    // evaluate_mesh_quality also checks size targets and a determinant
    // floor, so it can name cells improve_mesh does not count.
    std::vector<uint64_t> forced;
    const int32_t counted = count_forced_cells(
        geometry, surface, state, state.unmet_records(), controls.minimum_dihedral_degrees,
        stats.unmet_forced_cells, stats.unmet_unforced_cells, &result.curve_rim_wedges, &forced);
    if (counted != PHX_MC_OK) return counted;
    if (stats.unmet_forced_cells + stats.unmet_unforced_cells != stats.unmet_cells)
      return PHX_MC_INTERNAL_ERROR;
    // Split the final rows for a soft shape schedule (see the stats doc); a
    // forced cell is never a hard cell.
    std::vector<uint64_t> hard;
    for (const TetUnmetRecord& record : state.unmet_records()) {
      if (record.criterion == PHX_MC_TET_UNMET_SIZE) continue;
      if (record.criterion == PHX_MC_TET_UNMET_UPPER_DIHEDRAL) ++stats.unmet_upper_dihedral_cells;
      const bool shape = (record.criterion == PHX_MC_TET_UNMET_RADIUS_EDGE ||
                          record.criterion == PHX_MC_TET_UNMET_DIHEDRAL ||
                          record.criterion == PHX_MC_TET_UNMET_UPPER_DIHEDRAL) &&
                         record.reason != PHX_MC_TET_UNMET_NONREPRESENTABLE;
      if (shape)
        ++stats.unmet_shape_rows;
      else if (!std::binary_search(forced.begin(), forced.end(), record.cell_id))
        hard.push_back(record.cell_id);
    }
    std::sort(hard.begin(), hard.end());
    stats.unmet_hard_cells =
        static_cast<int64_t>(std::unique(hard.begin(), hard.end()) - hard.begin());
  }
  // Live vertex slots in order; the surface keeps its rows.
  std::vector<int32_t> rows(state.vertex_slot_count(), -1);
  result.points.reserve(state.vertex_slot_count());
  for (std::size_t slot = 0; slot < rows.size(); ++slot) {
    const double* p = state.point(static_cast<int32_t>(slot));
    if (!p) continue;
    rows[slot] = static_cast<int32_t>(result.points.size());
    result.points.push_back({p[0], p[1], p[2]});
  }
  if (result.points.size() < surface_points) return PHX_MC_INTERNAL_ERROR;
  for (std::size_t v = 0; v < surface_points; ++v)
    if (rows[v] != static_cast<int32_t>(v) || result.points[v] != surface.points[v])
      return PHX_MC_INTERNAL_ERROR;
  const auto& complex = state.complex();
  const auto finite_count = static_cast<std::size_t>(std::max<int64_t>(complex.finite_count, 0));
  result.tetrahedra.reserve(finite_count);
  result.regions.reserve(finite_count);
  // Each fixed surface triangle carries its own row index as its facet
  // constraint; a triangle between two cells takes the cell of region
  // facet_regions[t][0] when that is a region, else the lower cell index.
  result.boundary_faces.assign(surface.triangles.size(), {-1, -1});
  for (std::size_t slot = 0; slot < complex.tets.size(); ++slot) {
    const Tetrahedron& tet = complex.tets[slot];
    if (tet.v[0] == kDeadVertex || is_ghost(tet)) continue;
    const auto cell = static_cast<int32_t>(result.tetrahedra.size());
    const int32_t region = complex.region(static_cast<int32_t>(slot));
    result.tetrahedra.push_back({rows[tet.v[0]], rows[tet.v[1]], rows[tet.v[2]], rows[tet.v[3]]});
    result.regions.push_back(region);
    if (tet.constrained == 0) continue;
    for (int local = 0; local < 4; ++local) {
      const int32_t t = complex.constraint(static_cast<int32_t>(slot), local);
      if (t == kNoConstraint) continue;
      if (t < 0 || static_cast<std::size_t>(t) >= result.boundary_faces.size()) {
        return PHX_MC_INTERNAL_ERROR;
      }
      auto& entry = result.boundary_faces[static_cast<std::size_t>(t)];
      if (entry[0] < 0 || (region == surface.facet_regions[static_cast<std::size_t>(t)][0] &&
                           result.regions[static_cast<std::size_t>(entry[0])] !=
                               surface.facet_regions[static_cast<std::size_t>(t)][0])) {
        entry = {cell, local};
      }
    }
  }
  handle.reset();
  const auto sorted = [](std::array<int32_t, 3> k) {
    if (k[0] > k[1]) std::swap(k[0], k[1]);
    if (k[1] > k[2]) std::swap(k[1], k[2]);
    if (k[0] > k[1]) std::swap(k[0], k[1]);
    return k;
  };
  for (std::size_t t = 0; t < surface.triangles.size(); ++t) {
    const auto& entry = result.boundary_faces[t];
    if (entry[0] < 0) return PHX_MC_INTERNAL_ERROR;
    const auto& v = result.tetrahedra[static_cast<std::size_t>(entry[0])];
    const int local = entry[1];
    const std::array<int32_t, 3> face{v[(local + 1) % 4], v[(local + 2) % 4], v[(local + 3) % 4]};
    if (sorted(face) != sorted(surface.triangles[t])) return PHX_MC_INTERNAL_ERROR;
  }
  stats.volume_ns = elapsed_ns(volume_start);
  // UNRESOLVED iff some unmet cell is not forced by the input
  // (count_forced_cells); forced cells are reported, not unmet.
  int32_t overall = stats.unmet_unforced_cells > 0 ? PHX_MC_UNRESOLVED : PHX_MC_OK;
  if (controls.geometry_order > 1) {
    const auto curve_start = std::chrono::steady_clock::now();
    const CadQuadraticInput input{
        static_cast<int64_t>(result.points.size()),
        reinterpret_cast<const double*>(result.points.data()),
        static_cast<int64_t>(surface_points),
        surface.vertex_dimensions.data(),
        surface.vertex_entities.data(),
        static_cast<int64_t>(result.tetrahedra.size()),
        reinterpret_cast<const int32_t*>(result.tetrahedra.data()),
        static_cast<int64_t>(surface.triangles.size()),
        reinterpret_cast<const int32_t*>(surface.triangles.data()),
        surface.triangle_patches.data(),
        reinterpret_cast<const double*>(surface.triangle_uv.data()),
        static_cast<int64_t>(surface.curve_edges.size()),
        reinterpret_cast<const int32_t*>(surface.curve_edges.data()),
        surface.curve_edge_curves.data(),
        reinterpret_cast<const double*>(surface.curve_edge_parameters.data()),
        controls.minimum_relative_determinant,
        smallest,
        controls.sampled_minimum_scaled_jacobian,
        controls.sampled_minimum_determinant_ratio};
    if (controls.geometry_order == 2) {
      const int32_t curved = cad_quadratic_nodes(geometry, input, result.quadratic);
      stats.quadratic_ns = elapsed_ns(curve_start);
      if (curved != PHX_MC_OK && curved != PHX_MC_UNRESOLVED) return curved;
      stats.quadratic = result.quadratic.stats;
      stats.unmet_scaled_jacobian_cells = result.quadratic.unmet_sampled_shape[0];
      stats.unmet_determinant_ratio_cells = result.quadratic.unmet_sampled_shape[1];
      if (curved == PHX_MC_UNRESOLVED || stats.quadratic.final_invalid > 0 ||
          stats.quadratic.final_unresolved > 0)
        overall = PHX_MC_UNRESOLVED;
    } else {
      const int32_t curved = cad_cubic_nodes(geometry, input, result.cubic);
      stats.cubic_ns = elapsed_ns(curve_start);
      if (curved != PHX_MC_OK && curved != PHX_MC_UNRESOLVED) return curved;
      stats.unmet_scaled_jacobian_cells = result.cubic.unmet_sampled_shape[0];
      stats.unmet_determinant_ratio_cells = result.cubic.unmet_sampled_shape[1];
      if (curved == PHX_MC_UNRESOLVED) overall = curved;
    }
  }
  return overall;
}

}  // namespace phx::mc
