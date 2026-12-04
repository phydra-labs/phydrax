//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// C entry of the overset assembly: argument validation, then overset.cpp.
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "capi_guard.hpp"
#include "floating_point_mode.hpp"
#include "overset.hpp"
#include "phx_mesh_wave2.h"
#include "phydrax_meshcore.h"
#include "predicates.hpp"

namespace phx::mc::overset {
void assemble_2d(const phx_mc_overset_2d_parts& in, const phx_mc_overset_2d_result& out);
void assemble_polyhedral(const phx_mc_overset_poly_parts& in,
                         const phx_mc_overset_poly_result& out);
}  // namespace phx::mc::overset

namespace {

bool offsets_valid(const int64_t* offsets, int32_t parts) {
  if (offsets == nullptr || offsets[0] != 0) return false;
  for (int32_t part = 0; part < parts; ++part) {
    if (offsets[part + 1] < offsets[part]) return false;
  }
  return offsets[parts] <= std::numeric_limits<int32_t>::max();
}

// Every row of `width` entries holds `required` (or, when `optional`, all
// `width`) indices in its part's vertex range, then -1 padding.
bool rows_valid(const int32_t* rows, const int64_t* row_offsets, const int64_t* vertex_offsets,
                int32_t parts, int width, int required) {
  for (int32_t part = 0; part < parts; ++part) {
    const int64_t lo = vertex_offsets[part], hi = vertex_offsets[part + 1];
    for (int64_t row = row_offsets[part]; row < row_offsets[part + 1]; ++row) {
      const int32_t* r = rows + width * row;
      const int used = r[required] < 0 ? required : width;
      for (int k = 0; k < width; ++k) {
        if (k < used ? (r[k] < lo || r[k] >= hi) : r[k] != -1) return false;
      }
    }
  }
  return true;
}

int32_t validate(const phx_mc_overset_parts* in, const phx_mc_overset_result* out) {
  if (in == nullptr || out == nullptr || in->part_count < 1 || in->fringe_layers < 1 ||
      (in->donor_priority != 0 && in->donor_priority != 1) || out->stats == nullptr ||
      in->priorities == nullptr || in->name_ranks == nullptr ||
      !offsets_valid(in->vertex_offsets, in->part_count) ||
      !offsets_valid(in->cell_offsets, in->part_count) ||
      !offsets_valid(in->face_offsets, in->part_count)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  const int64_t vertices = in->vertex_offsets[in->part_count];
  const int64_t cells = in->cell_offsets[in->part_count];
  const int64_t faces = in->face_offsets[in->part_count];
  if ((vertices > 0 &&
       (in->vertices == nullptr || out->vertex_status == nullptr || out->fringe_layer == nullptr ||
        out->wall_contact == nullptr || out->protected_conflict == nullptr ||
        out->donor_status == nullptr || out->donor_cell == nullptr ||
        out->donor_reference == nullptr || out->donor_residual == nullptr ||
        out->donor_measure == nullptr || out->candidate_parts == nullptr)) ||
      (cells > 0 &&
       (in->cells == nullptr || in->cell_ids == nullptr || in->cell_excluded == nullptr ||
        out->cell_status == nullptr || out->ambiguous == nullptr)) ||
      (faces > 0 && (in->faces == nullptr || in->face_roles == nullptr)) ||
      !phx::mc::addressable(vertices, 3, sizeof(double)) ||
      !phx::mc::addressable(cells, 8, sizeof(int32_t)) ||
      !phx::mc::addressable(faces, 4, sizeof(int32_t))) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  for (int64_t k = 0; k < 3 * vertices; ++k) {
    if (!std::isfinite(in->vertices[k])) return PHX_MC_NONFINITE_INPUT;
    if (!phx::mc::coordinate_in_domain(in->vertices[k])) return PHX_MC_RANGE_ERROR;
  }
  for (int64_t face = 0; face < faces; ++face) {
    if (in->face_roles[face] > 2) return PHX_MC_INVALID_INPUT;
  }
  if (!rows_valid(in->cells, in->cell_offsets, in->vertex_offsets, in->part_count, 8, 4) ||
      !rows_valid(in->faces, in->face_offsets, in->vertex_offsets, in->part_count, 4, 3)) {
    return PHX_MC_INVALID_INPUT;
  }
  return PHX_MC_OK;
}

}  // namespace

extern "C" {

int32_t phx_mc_overset_assemble(const phx_mc_overset_parts* parts,
                                const phx_mc_overset_result* result) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    const int32_t status = validate(parts, result);
    if (status != PHX_MC_OK) return status;
    const phx::mc::overset::Input input{
        parts->part_count,    parts->vertex_offsets, parts->vertices,      parts->cell_offsets,
        parts->cells,         parts->cell_ids,       parts->cell_excluded, parts->face_offsets,
        parts->faces,         parts->face_roles,     parts->priorities,    parts->name_ranks,
        parts->fringe_layers, parts->donor_priority, parts->fringe_donors, parts->prove};
    const phx::mc::overset::Output output{result->vertex_status,
                                          result->fringe_layer,
                                          result->wall_contact,
                                          result->protected_conflict,
                                          result->cell_status,
                                          result->ambiguous,
                                          result->donor_status,
                                          result->donor_cell,
                                          result->donor_reference,
                                          result->donor_residual,
                                          result->donor_measure,
                                          result->candidate_parts,
                                          result->stats};
    phx::mc::overset::assemble(input, output);
    return PHX_MC_OK;
  });
}

int32_t phx_mc_overset_assemble_2d(const phx_mc_overset_2d_parts* parts,
                                   const phx_mc_overset_2d_result* result) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (parts == nullptr || result == nullptr || parts->part_count < 1 ||
        parts->fringe_layers < 1 || (parts->donor_priority != 0 && parts->donor_priority != 1) ||
        result->stats == nullptr || parts->priorities == nullptr || parts->name_ranks == nullptr ||
        !offsets_valid(parts->vertex_offsets, parts->part_count) ||
        !offsets_valid(parts->cell_offsets, parts->part_count) ||
        !offsets_valid(parts->edge_offsets, parts->part_count)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const int64_t vertices = parts->vertex_offsets[parts->part_count];
    const int64_t cells = parts->cell_offsets[parts->part_count];
    const int64_t edges = parts->edge_offsets[parts->part_count];
    if ((vertices > 0 &&
         (parts->vertices == nullptr || result->vertex_status == nullptr ||
          result->fringe_layer == nullptr || result->wall_contact == nullptr ||
          result->protected_conflict == nullptr || result->donor_status == nullptr ||
          result->donor_cell == nullptr || result->donor_reference == nullptr ||
          result->donor_residual == nullptr || result->donor_measure == nullptr ||
          result->candidate_parts == nullptr)) ||
        (cells > 0 && (parts->cells == nullptr || parts->cell_ids == nullptr ||
                       parts->cell_excluded == nullptr || result->cell_status == nullptr ||
                       result->ambiguous == nullptr)) ||
        (edges > 0 && (parts->edges == nullptr || parts->edge_roles == nullptr)) ||
        !phx::mc::addressable(vertices, 2, sizeof(double)) ||
        !phx::mc::addressable(cells, 4, sizeof(int32_t)) ||
        !phx::mc::addressable(edges, 2, sizeof(int32_t))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int64_t k = 0; k < 2 * vertices; ++k) {
      if (!std::isfinite(parts->vertices[k])) return PHX_MC_NONFINITE_INPUT;
      if (!phx::mc::coordinate_in_domain(parts->vertices[k])) return PHX_MC_RANGE_ERROR;
    }
    for (int64_t e = 0; e < edges; ++e) {
      if (parts->edge_roles[e] > 2) return PHX_MC_INVALID_INPUT;
    }
    if (!rows_valid(parts->cells, parts->cell_offsets, parts->vertex_offsets, parts->part_count, 4,
                    3)) {
      return PHX_MC_INVALID_INPUT;
    }
    for (int32_t part = 0; part < parts->part_count; ++part) {
      const int64_t lo = parts->vertex_offsets[part];
      const int64_t hi = parts->vertex_offsets[part + 1];
      for (int64_t e = parts->edge_offsets[part]; e < parts->edge_offsets[part + 1]; ++e) {
        const int32_t a = parts->edges[2 * e + 0];
        const int32_t b = parts->edges[2 * e + 1];
        if (a < lo || a >= hi || b < lo || b >= hi) return PHX_MC_INVALID_INPUT;
      }
    }
    phx::mc::overset::assemble_2d(*parts, *result);
    return PHX_MC_OK;
  });
}

int32_t phx_mc_overset_assemble_polyhedral(const phx_mc_overset_poly_parts* parts,
                                           const phx_mc_overset_poly_result* result) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (parts == nullptr || result == nullptr || parts->part_count < 1 ||
        parts->fringe_layers < 1 || (parts->donor_priority != 0 && parts->donor_priority != 1) ||
        result->stats == nullptr || parts->priorities == nullptr || parts->name_ranks == nullptr ||
        parts->total_face_count < 0 || !offsets_valid(parts->vertex_offsets, parts->part_count) ||
        !offsets_valid(parts->cell_offsets, parts->part_count) ||
        !offsets_valid(parts->ext_face_offsets, parts->part_count)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const int64_t vertices = parts->vertex_offsets[parts->part_count];
    const int64_t cells = parts->cell_offsets[parts->part_count];
    const int64_t ext_faces = parts->ext_face_offsets[parts->part_count];
    if ((vertices > 0 &&
         (parts->vertices == nullptr || result->vertex_status == nullptr ||
          result->fringe_layer == nullptr || result->wall_contact == nullptr ||
          result->protected_conflict == nullptr || result->donor_status == nullptr ||
          result->donor_cell == nullptr || result->donor_reference == nullptr ||
          result->donor_residual == nullptr || result->donor_measure == nullptr ||
          result->candidate_parts == nullptr)) ||
        (cells > 0 && (parts->cell_ids == nullptr || parts->cell_excluded == nullptr ||
                       parts->cell_face_offsets == nullptr || parts->cell_faces == nullptr ||
                       parts->cell_face_orient == nullptr || result->cell_status == nullptr ||
                       result->ambiguous == nullptr)) ||
        (parts->total_face_count > 0 &&
         (parts->face_vertex_offsets == nullptr || parts->face_vertices == nullptr)) ||
        (ext_faces > 0 &&
         (parts->ext_face_indices == nullptr || parts->ext_face_roles == nullptr)) ||
        !phx::mc::addressable(vertices, 3, sizeof(double))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int64_t k = 0; k < 3 * vertices; ++k) {
      if (!std::isfinite(parts->vertices[k])) return PHX_MC_NONFINITE_INPUT;
      if (!phx::mc::coordinate_in_domain(parts->vertices[k])) return PHX_MC_RANGE_ERROR;
    }
    std::vector<int32_t> face_min_v;
    std::vector<int32_t> face_max_v;
    if (parts->total_face_count > 0) {
      if (parts->face_vertex_offsets[0] != 0) return PHX_MC_INVALID_ARGUMENT;
      face_min_v.resize(static_cast<std::size_t>(parts->total_face_count));
      face_max_v.resize(static_cast<std::size_t>(parts->total_face_count));
      for (int64_t f = 0; f < parts->total_face_count; ++f) {
        const int64_t f0 = parts->face_vertex_offsets[f];
        const int64_t f1 = parts->face_vertex_offsets[f + 1];
        if (f1 < f0 || f1 - f0 < 3) {
          return PHX_MC_INVALID_INPUT;
        }
        int32_t vmin = std::numeric_limits<int32_t>::max();
        int32_t vmax = std::numeric_limits<int32_t>::min();
        for (int64_t k = f0; k < f1; ++k) {
          const int32_t v = parts->face_vertices[k];
          if (v < 0 || v >= vertices) {
            return PHX_MC_INVALID_INPUT;
          }
          if (v < vmin) vmin = v;
          if (v > vmax) vmax = v;
        }
        face_min_v[static_cast<std::size_t>(f)] = vmin;
        face_max_v[static_cast<std::size_t>(f)] = vmax;
      }
    }
    if (cells > 0) {
      if (parts->cell_face_offsets[0] != 0) return PHX_MC_INVALID_ARGUMENT;
      for (int32_t p = 0; p < parts->part_count; ++p) {
        const int64_t v_lo = parts->vertex_offsets[p];
        const int64_t v_hi = parts->vertex_offsets[p + 1];
        for (int64_t c = parts->cell_offsets[p]; c < parts->cell_offsets[p + 1]; ++c) {
          const int64_t cf0 = parts->cell_face_offsets[c];
          const int64_t cf1 = parts->cell_face_offsets[c + 1];
          if (cf1 < cf0) {
            return PHX_MC_INVALID_ARGUMENT;
          }
          for (int64_t k = cf0; k < cf1; ++k) {
            const int32_t f = parts->cell_faces[k];
            if (f < 0 || f >= parts->total_face_count) {
              return PHX_MC_INVALID_INPUT;
            }
            const auto fu = static_cast<std::size_t>(f);
            if (face_min_v[fu] < v_lo || face_max_v[fu] >= v_hi) {
              return PHX_MC_INVALID_INPUT;
            }
          }
        }
      }
    }
    for (int32_t p = 0; p < parts->part_count; ++p) {
      const int64_t v_lo = parts->vertex_offsets[p];
      const int64_t v_hi = parts->vertex_offsets[p + 1];
      for (int64_t e = parts->ext_face_offsets[p]; e < parts->ext_face_offsets[p + 1]; ++e) {
        const int32_t f = parts->ext_face_indices[e];
        if (f < 0 || f >= parts->total_face_count || parts->ext_face_roles[e] > 2) {
          return PHX_MC_INVALID_INPUT;
        }
        const auto fu = static_cast<std::size_t>(f);
        if (face_min_v[fu] < v_lo || face_max_v[fu] >= v_hi) {
          return PHX_MC_INVALID_INPUT;
        }
      }
    }
    phx::mc::overset::assemble_polyhedral(*parts, *result);
    return PHX_MC_OK;
  });
}

}  // extern "C"
