// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Shared polyhedral outward face orientation (edge-BFS + signed volume) and
// canonical flat-hash facet lookup serving Exodus, CGNS, VTKHDF, Gmsh, and OpenFOAM.
#pragma once

#include <cstdint>

#include "phx_mesh_io.h"

namespace phx::mc::mesh_io {

int32_t orient_polyhedra_batch(int64_t point_count, const double* coordinates, int64_t cell_count,
                               const int64_t* cell_face_offsets, int64_t face_count,
                               const int64_t* face_vertex_offsets, const int32_t* face_vertices,
                               int8_t* out_face_flips, int32_t* out_oriented_vertices);

int32_t polyhedra_signed_volumes6(int64_t point_count, const double* coordinates,
                                  int64_t cell_count, const int64_t* cell_face_offsets,
                                  int64_t face_count, const int64_t* face_vertex_offsets,
                                  const int32_t* face_vertices, double* out_volumes6);

int32_t facet_lookup_match(int32_t mode, int64_t haystack_count, const int64_t* haystack_offsets,
                           const int32_t* haystack_vertices, const int64_t* haystack_ids,
                           int64_t query_count, const int64_t* query_offsets,
                           const int32_t* query_vertices, int64_t not_found_id,
                           int64_t* out_matched_ids, int64_t* out_matched_rows);

}  // namespace phx::mc::mesh_io
