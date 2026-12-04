/*
 * Copyright © 2026 PHYDRA, Inc. All rights reserved.
 *
 * Layer 2 (Meshcore) plain C ABI for multi-region surface remeshing/surgery,
 * exact wedge-cycle / vertex-star / shell-nesting validation, 3D Freudenthal
 * multi-label marching tetrahedra, and 3D voxel compartment boundary extraction.
 */
#ifndef PHX_MULTIREGION_H
#define PHX_MULTIREGION_H

#include "phx_geom_base.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------- 3D Voxel Compartments */

/* Enumerate unique sorted adjacent compartment code pairs (first < second) on a
 * 3D int32 grid `(nx, ny, nz)` respecting `valid_mask` (uint8, nonzero = valid)
 * and ignoring negative codes.
 * Writes required pair count to `*out_pair_count`; if `*out_pair_count > max_pairs`,
 * returns PHX_MC_CAPACITY_EXCEEDED without writing past `max_pairs`.
 */
PHX_MC_API int32_t phx_mc_voxel_observed_pairs(int64_t nx, int64_t ny, int64_t nz,
                                               const int32_t* compartment_code,
                                               const uint8_t* valid_mask, int64_t max_pairs,
                                               int64_t* out_pair_count, int32_t* out_pairs);

/* Extract welded per-interface triangle surfaces from a 3D int32 compartment
 * code grid `(nx, ny, nz)` with doubled-index lexicographic vertex welding,
 * reflected-affine (`reflected_world_frame != 0`) winding reversal, and
 * quad->2-triangle split `(0,1,2)`, `(0,2,3)`.
 *
 * `interface_first_code` and `interface_second_code` each have length `interface_count`
 * (the ordered compartment codes of each requested interface definition).
 * Writes per-interface CSR offsets `out_vertex_offsets[interface_count + 1]`,
 * `out_triangle_offsets[interface_count + 1]`, `out_lower_face_counts[interface_count]`,
 * and totals `*out_total_vertices`, `*out_total_triangles`.
 * If `*out_total_vertices > max_vertices` or `*out_total_triangles > max_triangles`,
 * returns PHX_MC_CAPACITY_EXCEEDED after populating counts and offsets.
 * Otherwise writes `out_index_coords` `(total_vertices, 3)` in voxel-index units
 * (doubled integer coords / 2.0) and per-interface 0-based `out_triangles` `(total_triangles, 3)`.
 */
PHX_MC_API int32_t phx_mc_voxel_compartment_extract(
    int64_t nx, int64_t ny, int64_t nz, const int32_t* compartment_code, const uint8_t* valid_mask,
    int64_t interface_count, const int32_t* interface_first_code,
    const int32_t* interface_second_code, int32_t reflected_world_frame, int64_t max_vertices,
    int64_t max_triangles, int64_t* out_total_vertices, int64_t* out_total_triangles,
    int64_t* out_vertex_offsets, int64_t* out_triangle_offsets, int64_t* out_lower_face_counts,
    double* out_index_coords, int64_t* out_triangles);

/* ------------------------------------------- Multi-Region Label Extraction */

/* 3D Freudenthal 6-tetrahedra multi-label marching tetrahedra over a padded
 * `(nx, ny, nz)` int64 label grid. Computes ambiguity & multi-label tetrahedron
 * counts alongside the welded junction-conforming dual surface and deterministic
 * source feature keys `(feature, sorted_corner_coords...)`.
 *
 * `affine_3x4` is 12 doubles in row-major order; `lattice_offset` is 3 int64.
 * If `vertex_count > max_vertices` or `face_count > max_faces` or
 * `key_data_len > max_key_data`, writes required totals into
 * `*out_vertex_count`, `*out_face_count`, `*out_key_data_len`, plus
 * `*out_ambiguous_cells`, `*out_multi_label_tets`, and returns
 * PHX_MC_CAPACITY_EXCEEDED.
 */
PHX_MC_API int32_t phx_mc_multiregion_freudenthal_extract(
    int64_t nx, int64_t ny, int64_t nz, const int64_t* labels, const double* affine_3x4,
    const int64_t* lattice_offset, int64_t max_vertices, int64_t max_faces, int64_t max_key_data,
    int64_t* out_ambiguous_cells, int64_t* out_multi_label_tets, int64_t* out_vertex_count,
    int64_t* out_face_count, int64_t* out_key_data_len, double* out_positions, int64_t* out_faces,
    int64_t* out_face_labels, int64_t* out_source_key_offsets, int64_t* out_source_key_data);

/* ------------------------------------------- Multi-Region Validation */

/* Exact signed/unsigned incidence of every finite label at every edge. */
PHX_MC_API int32_t phx_mc_multiregion_region_cycles(
    int64_t face_count, int64_t edge_count, int64_t region_count, const int64_t* labels,
    const int64_t* face_edges, const int64_t* face_edge_signs, const uint8_t* region_finite,
    int64_t* out_inconsistent_edges, int64_t* out_open_edges);

/* Exact wedge-label consistency and counterclockwise cyclic ordering around every
 * active edge using exact orient3d / orient2d predicates.
 * Returns PHX_MC_RANGE_ERROR if any referenced coordinate lies outside the exact
 * coordinate domain; returns PHX_MC_CAPACITY_EXCEEDED if `*out_link_count > max_links`.
 */
PHX_MC_API int32_t phx_mc_multiregion_edge_wedges(
    int64_t vertex_count, int64_t face_count, int64_t edge_count, int64_t edge_width,
    int64_t region_count, const double* points, const int64_t* faces, const int64_t* labels,
    const int64_t* edges, const int64_t* edge_faces, const int64_t* edge_signs,
    const uint8_t* region_finite, int64_t max_links, int64_t* out_inconsistent_edges,
    int64_t* out_uncertain_edges, uint8_t* out_border, int64_t* out_link_count, int64_t* out_links);

/* Exact singular sheet-fan and incomplete region-graph vertex classification. */
PHX_MC_API int32_t phx_mc_multiregion_vertex_stars(int64_t vertex_count, int64_t face_count,
                                                   int64_t edge_count, int64_t edge_width,
                                                   int64_t region_count, const int64_t* faces,
                                                   const int64_t* labels, const int64_t* edges,
                                                   const int64_t* edge_faces, const uint8_t* border,
                                                   uint8_t* out_singular, uint8_t* out_incomplete);

/* Exact collinear-triangle detection across all three coordinate projections.
 * Returns PHX_MC_RANGE_ERROR if any coordinate lies outside the exact domain.
 */
PHX_MC_API int32_t phx_mc_multiregion_degenerate_faces(int64_t vertex_count, int64_t face_count,
                                                       const double* points, const int64_t* faces,
                                                       uint8_t* out_degenerate,
                                                       uint8_t* out_certain);

/* Exact 3D shell-nesting winding verification over all face-side components
 * using an internal AABB tree, float-filtered Plucker determinants, and exact
 * dyadic fallback on ambiguous candidates.
 * Sets `*out_consistent` to 1 if all finite shell windings match, else 0.
 * Returns PHX_MC_UNRESOLVED if any exact fallback overflows dyadic bounds.
 */
PHX_MC_API int32_t phx_mc_multiregion_shell_nesting(
    int64_t vertex_count, int64_t face_count, int64_t edge_count, int64_t region_count,
    const double* points, const int64_t* faces, const int64_t* labels, const uint8_t* region_finite,
    const int64_t* face_side_components, int32_t* out_consistent);

/* ------------------------------------------- Transitions, Guards & Edits */

/* Minimum distance and conservative roundoff bound `64 * eps * scale` for
 * `pair_count` disjoint 3D triangle pairs (`(pair_count, 3, 3)`).
 */
PHX_MC_API int32_t phx_mc_multiregion_triangle_distances(int64_t pair_count,
                                                         const double* first_tris,
                                                         const double* second_tris,
                                                         double* out_distance,
                                                         double* out_roundoff);

/* Branch-and-bound diameter certificate `max |p_i - p_j| < limit` over a
 * median-split box tree (`leaf_size = 4`, squared guard `1e-12`).
 * Sets `*out_below` to 1 (BELOW) or 0 (NOT_BELOW) and writes node pairs examined.
 */
PHX_MC_API int32_t phx_mc_multiregion_certify_diameter(int64_t point_count, const double* points,
                                                       double limit, int32_t* out_below,
                                                       int64_t* out_examined);

/* Enumerate all closed 3-edge non-face vertex loops `(i < j < k)` whose
 * perimeter is strictly less than `max_perimeter`.
 * Returns PHX_MC_CAPACITY_EXCEEDED if `*out_loop_count > max_loops`.
 */
PHX_MC_API int32_t phx_mc_multiregion_find_neck_loops(int64_t vertex_count, int64_t face_count,
                                                      const double* points, const int64_t* faces,
                                                      double max_perimeter, int64_t max_loops,
                                                      int64_t* out_loop_count, int64_t* out_loops,
                                                      double* out_perimeters);

/* Exact welded intersection test between `changed` faces and `others` faces
 * using AABB filtering followed by exact `intersect_triangles` with vertex IDs.
 * Sets `*out_hit_or_uncertain` to 1 iff any non-self pair intersects or is uncertain.
 * Returns PHX_MC_RANGE_ERROR if any coordinate lies outside the exact domain.
 */
PHX_MC_API int32_t phx_mc_multiregion_local_intersections(
    int64_t vertex_count, int64_t face_count, const double* points, const int64_t* faces,
    int64_t changed_count, const int64_t* changed, int64_t others_count, const int64_t* others,
    int32_t* out_hit_or_uncertain);

/* Outward-rounded AABB query over alive working-mesh faces excluding a sorted
 * list of excluded face slots.
 * Returns PHX_MC_CAPACITY_EXCEEDED if `*out_count > max_out`.
 */
PHX_MC_API int32_t phx_mc_multiregion_face_aabb_query(
    int64_t vertex_count, int64_t face_count, const double* positions, const int64_t* faces,
    const uint8_t* face_alive, const double* box_low, const double* box_high,
    int64_t excluded_count, const int64_t* excluded_sorted, int64_t max_out, int64_t* out_count,
    int64_t* out_faces);

/* 2-ring independent set selection (greedy in caller's canonical priority order)
 * over a flat CSR working mesh.
 * Each proposal `p` has core vertices `prop_vertices[prop_offsets[p] .. prop_offsets[p + 1])`.
 * Writes `out_selected[p]` = 1 if accepted into the 2-ring independent set, else 0.
 */
PHX_MC_API int32_t phx_mc_multiregion_independent_set_2ring(
    int64_t vertex_count, int64_t face_count, const int64_t* faces, const uint8_t* face_alive,
    int64_t proposal_count, const int64_t* prop_offsets, const int64_t* prop_vertices,
    uint8_t* out_selected);

/* Minimum-norm Newton + monotone line search volume restoration for a local
 * edit patch over `core` then `ring` free vertex sets.
 * `points_inout` `(point_count, 3)` holds initial edited positions on input and
 * receives restored positions on success (`*out_restored == 1`).
 */
PHX_MC_API int32_t phx_mc_multiregion_restore_volumes(
    int64_t point_count, int64_t new_face_count, int64_t region_count, int64_t active_region_count,
    int64_t core_count, int64_t ring_count, const int64_t* new_faces, const int64_t* new_labels,
    const uint8_t* region_finite, const int64_t* active_regions, const double* reference,
    const double* base_volumes, double tolerance, double volume_scale, const int64_t* core_free,
    const int64_t* ring_free, double* points_inout, double* out_relative_residual,
    int32_t* out_restored);

#ifdef __cplusplus
}
#endif

#endif /* PHX_MULTIREGION_H */
