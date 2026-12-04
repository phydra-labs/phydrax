// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Wave 2A-4: Batched simplex level-set clipping, multi-body AMR cut-complex
// extraction, trimmed IGA UV classification & box clipping, exact rational
// tet-halfspace clipping, and fracture halfspace/coplanar interface extraction.
#pragma once

#include <cstdint>

#include "phx_mesh_wave2.h"

namespace phx::mc::cut_clip {

int32_t clip_simplices_batch(int32_t dim, int64_t count, const double* ref_verts,
                             const double* phys_verts, const double* phi,
                             double predicate_tolerance, int32_t* out_vol_counts,
                             int32_t* out_surf_counts, uint8_t* out_fully_inside,
                             double* out_vol_simplices, double* out_surf_simplices,
                             double* out_surf_normals, double* out_volumes,
                             double* out_surface_areas, int32_t* out_item_status);

int32_t amr_cut_cell_2d(const int64_t* cell_coord, int64_t divisions, const double* lower,
                        const double* upper, double tolerance, const double* references,
                        const double* physical, const double* phi, const int32_t* body_tags,
                        phx_mc_amr_cut_cell_output& output);

int32_t amr_cut_cell_3d(const int64_t* cell_coord, int64_t divisions, const double* lower,
                        const double* upper, double tolerance, const double* references,
                        const double* physical, const double* phi, const int32_t* body_tags,
                        phx_mc_amr_cut_cell_output& output);

int32_t iga_uv_classify_polygon(int64_t poly_vertex_count, const double* poly_vertices,
                                int64_t point_count, const double* points, double tolerance,
                                int8_t* out_labels);

int32_t iga_uv_loops_intersect(int64_t loop_a_count, const double* loop_a, int64_t loop_b_count,
                               const double* loop_b, double tolerance, uint8_t* out_intersects);

int32_t iga_uv_clip_polygons_box(int64_t loop_count, const int64_t* loop_offsets,
                                 const double* loop_vertices, int64_t box_count,
                                 const double* box_bounds, int64_t out_vertex_capacity,
                                 int64_t* out_poly_offsets, double* out_vertices,
                                 int64_t* out_total_vertices);

int32_t clip_tet_halfspaces_exact(const uint8_t* tet_num, const uint8_t* tet_den,
                                  int32_t input_word_limbs, int32_t plane_count,
                                  const uint8_t* plane_normal_num, const uint8_t* plane_normal_den,
                                  const uint8_t* plane_rhs_num, const uint8_t* plane_rhs_den,
                                  phx_mc_exact_plane_clip_output& output);

int32_t fracture_clip_cell_plane(int64_t vertex_count, const double* vertices, int64_t face_count,
                                 const int64_t* face_offsets, const int32_t* face_vertices,
                                 const double* face_normals, const double* plane_normal,
                                 double plane_offset, double plane_tol, int64_t out_vertex_capacity,
                                 int64_t out_face_capacity, int64_t out_fv_capacity,
                                 int64_t* out_vertex_count, int64_t* out_face_count,
                                 int64_t* out_fv_count, double* out_vertices,
                                 int64_t* out_face_offsets, int32_t* out_face_vertices,
                                 double* out_face_normals);

int32_t fracture_clip_voronoi_cells(int64_t shell_vertex_count, const double* shell_vertices,
                                    int64_t shell_face_count, const int64_t* shell_face_offsets,
                                    const int32_t* shell_face_vertices,
                                    const double* shell_face_normals, int64_t site_count,
                                    const double* sites, double plane_tol, double min_volume,
                                    phx_mc_fracture_voronoi_output& output);

int32_t fracture_coplanar_interfaces(int64_t cell_count, const int64_t* cell_vertex_offsets,
                                     const double* vertices, const int64_t* cell_face_offsets,
                                     const int64_t* face_vertex_offsets,
                                     const int32_t* face_vertices, const double* face_normals,
                                     const double* centroids, double normal_tol, double plane_tol,
                                     double area_tol, int64_t out_bond_capacity,
                                     int64_t* out_bond_count, int32_t* out_left, int32_t* out_right,
                                     double* out_areas, double* out_normals, double* out_centroids);

}  // namespace phx::mc::cut_clip
