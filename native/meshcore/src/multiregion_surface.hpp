// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Internal C++ declarations for multi-region surface label extraction, exact
// wedge/star/nesting validation, transitions, local guards, and volume restore.
#pragma once

#include <cstdint>

#include "phx_multiregion.h"

namespace phx::mc::multiregion {

int32_t freudenthal_extract(int64_t nx, int64_t ny, int64_t nz, const int64_t* labels,
                            const double* affine_3x4, const int64_t* lattice_offset,
                            int64_t max_vertices, int64_t max_faces, int64_t max_key_data,
                            int64_t* out_ambiguous_cells, int64_t* out_multi_label_tets,
                            int64_t* out_vertex_count, int64_t* out_face_count,
                            int64_t* out_key_data_len, double* out_positions, int64_t* out_faces,
                            int64_t* out_face_labels, int64_t* out_source_key_offsets,
                            int64_t* out_source_key_data);

int32_t region_cycles(int64_t face_count, int64_t edge_count, int64_t region_count,
                      const int64_t* labels, const int64_t* face_edges,
                      const int64_t* face_edge_signs, const uint8_t* region_finite,
                      int64_t* out_inconsistent_edges, int64_t* out_open_edges);

int32_t edge_wedges(int64_t vertex_count, int64_t face_count, int64_t edge_count,
                    int64_t edge_width, int64_t region_count, const double* points,
                    const int64_t* faces, const int64_t* labels, const int64_t* edges,
                    const int64_t* edge_faces, const int64_t* edge_signs,
                    const uint8_t* region_finite, int64_t max_links,
                    int64_t* out_inconsistent_edges, int64_t* out_uncertain_edges,
                    uint8_t* out_border, int64_t* out_link_count, int64_t* out_links);

int32_t vertex_stars(int64_t vertex_count, int64_t face_count, int64_t edge_count,
                     int64_t edge_width, int64_t region_count, const int64_t* faces,
                     const int64_t* labels, const int64_t* edges, const int64_t* edge_faces,
                     const uint8_t* border, uint8_t* out_singular, uint8_t* out_incomplete);

int32_t degenerate_faces(int64_t vertex_count, int64_t face_count, const double* points,
                         const int64_t* faces, uint8_t* out_degenerate, uint8_t* out_certain);

int32_t shell_nesting(int64_t vertex_count, int64_t face_count, int64_t edge_count,
                      int64_t region_count, const double* points, const int64_t* faces,
                      const int64_t* labels, const uint8_t* region_finite,
                      const int64_t* face_side_components, int32_t* out_consistent);

int32_t triangle_distances(int64_t pair_count, const double* first_tris, const double* second_tris,
                           double* out_distance, double* out_roundoff);

int32_t certify_diameter(int64_t point_count, const double* points, double limit,
                         int32_t* out_below, int64_t* out_examined);

int32_t find_neck_loops(int64_t vertex_count, int64_t face_count, const double* points,
                        const int64_t* faces, double max_perimeter, int64_t max_loops,
                        int64_t* out_loop_count, int64_t* out_loops, double* out_perimeters);

int32_t local_intersections(int64_t vertex_count, int64_t face_count, const double* points,
                            const int64_t* faces, int64_t changed_count, const int64_t* changed,
                            int64_t others_count, const int64_t* others,
                            int32_t* out_hit_or_uncertain);

int32_t face_aabb_query(int64_t vertex_count, int64_t face_count, const double* positions,
                        const int64_t* faces, const uint8_t* face_alive, const double* box_low,
                        const double* box_high, int64_t excluded_count,
                        const int64_t* excluded_sorted, int64_t max_out, int64_t* out_count,
                        int64_t* out_faces);

int32_t independent_set_2ring(int64_t vertex_count, int64_t face_count, const int64_t* faces,
                              const uint8_t* face_alive, int64_t proposal_count,
                              const int64_t* prop_offsets, const int64_t* prop_vertices,
                              uint8_t* out_selected);

int32_t restore_volumes(int64_t point_count, int64_t new_face_count, int64_t region_count,
                        int64_t active_region_count, int64_t core_count, int64_t ring_count,
                        const int64_t* new_faces, const int64_t* new_labels,
                        const uint8_t* region_finite, const int64_t* active_regions,
                        const double* reference, const double* base_volumes, double tolerance,
                        double volume_scale, const int64_t* core_free, const int64_t* ring_free,
                        double* points_inout, double* out_relative_residual, int32_t* out_restored);

}  // namespace phx::mc::multiregion
