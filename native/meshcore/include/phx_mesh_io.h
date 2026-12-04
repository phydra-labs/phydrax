/*
 * Copyright © 2026 PHYDRA, Inc. All rights reserved.
 *
 * Plain C ABI for native mesh, CAD BRep-text, NanoVDB voxel, and Urban GIS
 * codecs in phydrax_meshcore.
 *
 * Layer 1 (phx_cadcore): phx_mc_brep_text_* (OCCT .brep text V1/V2/V3 codec).
 * Layer 2 (phx_meshcore): polyhedral orientation & facet lookup, OpenFOAM
 * polyMesh, Gmsh MSH 4.1/2.2, STL/OBJ/OFF/PLY surface formats, VTK Legacy 4.2
 * & polyhedron face streams, NanoVDB 5-4-3 binary tree, Urban GIS LoD2
 * ear-clipping & spatial-hash vertex welding.
 *
 * All untrusted counts and byte ranges are overflow-checked before allocation.
 * No C++ exception crosses any extern "C" boundary.
 */
#ifndef PHX_MESH_IO_H
#define PHX_MESH_IO_H

#include "phx_geom_base.h"

#ifdef __cplusplus
extern "C" {
#endif

enum phx_mc_io_error_kind {
  PHX_MC_IO_ERR_NONE = 0,
  PHX_MC_IO_ERR_MALFORMED = 1,
  PHX_MC_IO_ERR_LIMIT = 2,
  PHX_MC_IO_ERR_INVALID_FORMAT = 3,
  PHX_MC_IO_ERR_DANGLING_REF = 4,
  PHX_MC_IO_ERR_CYCLIC_REF = 5,
  PHX_MC_IO_ERR_DEGENERATE = 6
};

/* ============================================================================
 * Layer 1 (phx_cadcore): OCCT BRep Text (.brep / .brp) V1 / V2 / V3 Codec
 * ============================================================================ */

typedef struct phx_mc_brep_text_doc phx_mc_brep_text_doc;
typedef struct phx_mc_brep_text_bytes phx_mc_brep_text_bytes;

typedef struct phx_mc_brep_text_summary {
  int32_t version;    /* 1=V1, 2=V2, 3=V3 */
  int32_t error_kind; /* phx_mc_io_error_kind */
  int64_t error_byte_offset;
  int64_t derived_polygon3d;
  int64_t derived_polygon_on_tri;
  int64_t derived_triangulations;
  int64_t location_count;
  int64_t location_factor_count;
  int64_t curve2d_count;
  int64_t curve3d_count;
  int64_t swept_curve_count;
  int64_t curve_wrapper_count;
  int64_t surface_count;
  int64_t surface_wrapper_count;
  int64_t real_arena_count;
  int64_t int_arena_count;
  int64_t tshape_count;
  int64_t rep_count;
  int64_t child_count;
  int32_t root_orientation; /* '+'=0, '-'=1, 'i'=2, 'e'=3 */
  int32_t reserved0;
  int64_t root_number;
  int64_t root_location;
  int64_t error_entity_length;
  int64_t error_message_length;
} phx_mc_brep_text_summary;

typedef struct phx_mc_brep_text_location_row {
  int32_t kind; /* 1=datum matrix, 2=composed factor product */
  int32_t reserved;
  int64_t factor_offset;
  int64_t factor_count;
  double matrix[12];
} phx_mc_brep_text_location_row;

typedef struct phx_mc_brep_text_loc_factor_row {
  int64_t factor_index;
  int64_t power;
} phx_mc_brep_text_loc_factor_row;

typedef struct phx_mc_brep_text_curve_wrapper_row {
  int32_t kind; /* 8=trimmed, 9=offset */
  int32_t has_direction;
  double param0; /* u1 or distance */
  double param1; /* u2 */
  double direction[3];
} phx_mc_brep_text_curve_wrapper_row;

typedef struct phx_mc_brep_text_curve_row {
  int32_t kind; /* 1..7 base OCCT curve kind */
  int32_t dimension;
  int32_t rational;
  int32_t periodic;
  int32_t degree;
  int32_t pole_count;
  int32_t knot_count;
  int32_t reserved;
  int64_t wrapper_offset;
  int64_t wrapper_count;
  int64_t real_offset;
  int64_t real_count;
  int64_t int_offset;
  int64_t int_count;
} phx_mc_brep_text_curve_row;

typedef struct phx_mc_brep_text_surface_wrapper_row {
  int32_t kind; /* 10=rectangular trimmed, 11=offset */
  int32_t reserved;
  double params[4]; /* [u0,u1,v0,v1] or [distance,0,0,0] */
} phx_mc_brep_text_surface_wrapper_row;

typedef struct phx_mc_brep_text_surface_row {
  int32_t kind; /* 1..9 base OCCT surface kind */
  int32_t u_rational;
  int32_t v_rational;
  int32_t u_periodic;
  int32_t v_periodic;
  int32_t u_degree;
  int32_t v_degree;
  int32_t u_poles;
  int32_t v_poles;
  int32_t u_knots;
  int32_t v_knots;
  int32_t swept_curve_index; /* index in swept_curves bank or -1 */
  int64_t wrapper_offset;
  int64_t wrapper_count;
  int64_t real_offset;
  int64_t real_count;
  int64_t int_offset;
  int64_t int_count;
} phx_mc_brep_text_surface_row;

typedef struct phx_mc_brep_text_rep_row {
  int32_t kind; /* 1=3D curve, 2=pcurve, 3=closed pcurve */
  int32_t reserved;
  int64_t curve;
  int64_t second;
  int64_t surface;
  int64_t location;
  double first;
  double last;
} phx_mc_brep_text_rep_row;

typedef struct phx_mc_brep_text_ref_row {
  int32_t orientation; /* '+'=0, '-'=1, 'i'=2, 'e'=3 */
  int32_t reserved;
  int64_t number;
  int64_t location;
} phx_mc_brep_text_ref_row;

typedef struct phx_mc_brep_text_tshape_row {
  int32_t kind; /* 0=Ve,1=Ed,2=Wi,3=Fa,4=Sh,5=So,6=CS,7=Co */
  int32_t has_tolerance;
  int32_t has_point;
  int32_t same_parameter;
  int32_t same_range;
  int32_t degenerated;
  int64_t number;
  double tolerance;
  double point[3];
  int64_t surface;
  int64_t surface_location;
  int64_t rep_offset;
  int64_t rep_count;
  int64_t child_offset;
  int64_t child_count;
} phx_mc_brep_text_tshape_row;

typedef struct phx_mc_brep_text_export_arrays {
  int64_t location_capacity;
  phx_mc_brep_text_location_row* locations;
  int64_t location_factor_capacity;
  phx_mc_brep_text_loc_factor_row* location_factors;
  int64_t curve2d_capacity;
  phx_mc_brep_text_curve_row* curves2d;
  int64_t curve3d_capacity;
  phx_mc_brep_text_curve_row* curves3d;
  int64_t swept_curve_capacity;
  phx_mc_brep_text_curve_row* swept_curves;
  int64_t curve_wrapper_capacity;
  phx_mc_brep_text_curve_wrapper_row* curve_wrappers;
  int64_t surface_capacity;
  phx_mc_brep_text_surface_row* surfaces;
  int64_t surface_wrapper_capacity;
  phx_mc_brep_text_surface_wrapper_row* surface_wrappers;
  int64_t real_arena_capacity;
  double* real_arena;
  int64_t int_arena_capacity;
  int32_t* int_arena;
  int64_t tshape_capacity;
  phx_mc_brep_text_tshape_row* tshapes;
  int64_t rep_capacity;
  phx_mc_brep_text_rep_row* reps;
  int64_t child_capacity;
  phx_mc_brep_text_ref_row* children;
} phx_mc_brep_text_export_arrays;

PHX_MC_API int32_t phx_mc_brep_text_parse(const char* data, int64_t length,
                                          phx_mc_brep_text_doc** out_doc,
                                          phx_mc_brep_text_summary* summary);
PHX_MC_API int32_t phx_mc_brep_text_error_detail(const phx_mc_brep_text_doc* doc,
                                                 int64_t entity_capacity, char* entity,
                                                 int64_t message_capacity, char* message);
PHX_MC_API int32_t phx_mc_brep_text_export(const phx_mc_brep_text_doc* doc,
                                           const phx_mc_brep_text_export_arrays* arrays);
/* Computes reachability and free-shape classification iteratively for shapes 1..N.
 * out_reachable[i] and out_free_shape[i] correspond to TShape number (i + 1). */
PHX_MC_API int32_t phx_mc_brep_text_analyze_topology(const phx_mc_brep_text_doc* doc,
                                                     int64_t tshape_capacity,
                                                     uint8_t* out_reachable,
                                                     uint8_t* out_free_shape);
PHX_MC_API void phx_mc_brep_text_free(phx_mc_brep_text_doc* doc);

/* Deterministic OCCT BRep text serializer.
 * Section strings are passed as CSR byte banks (offsets[count + 1] into bytes).
 * TShape records pass kind code (0..7), geometry CSR slice, 7-char flag string
 * (7 bytes per record), and child references CSR (orient 0..3, record_index, loc). */
typedef struct phx_mc_brep_text_serialize_request {
  int32_t version; /* 1=V1, 2=V2, 3=V3 */
  int32_t root_orientation;
  int64_t root_record_index;
  int64_t root_location;
  int64_t location_count;
  const int64_t* location_offsets;
  const char* location_bytes;
  int64_t curve2d_count;
  const int64_t* curve2d_offsets;
  const char* curve2d_bytes;
  int64_t curve3d_count;
  const int64_t* curve3d_offsets;
  const char* curve3d_bytes;
  int64_t surface_count;
  const int64_t* surface_offsets;
  const char* surface_bytes;
  int64_t record_count;
  const int32_t* record_kinds;
  const int64_t* record_geom_offsets;
  const char* record_geom_bytes;
  const char* record_flags_7; /* record_count * 7 ASCII '0'/'1' chars */
  const int64_t* record_child_offsets;
  const int32_t* child_orientations;
  const int64_t* child_record_indices;
  const int64_t* child_locations;
} phx_mc_brep_text_serialize_request;

PHX_MC_API int32_t phx_mc_brep_text_serialize(const phx_mc_brep_text_serialize_request* request,
                                              phx_mc_brep_text_bytes** out_bytes);
PHX_MC_API int64_t phx_mc_brep_text_bytes_size(const phx_mc_brep_text_bytes* buf);
PHX_MC_API int32_t phx_mc_brep_text_bytes_copy(const phx_mc_brep_text_bytes* buf, int64_t capacity,
                                               char* out_data);
PHX_MC_API void phx_mc_brep_text_bytes_free(phx_mc_brep_text_bytes* buf);

/* ============================================================================
 * Layer 2 (phx_meshcore): Generic Owned Byte Buffer
 * ============================================================================ */

typedef struct phx_mc_io_bytes phx_mc_io_bytes;

PHX_MC_API int64_t phx_mc_io_bytes_size(const phx_mc_io_bytes* buf);
PHX_MC_API int32_t phx_mc_io_bytes_copy(const phx_mc_io_bytes* buf, int64_t capacity,
                                        char* out_data);
PHX_MC_API void phx_mc_io_bytes_free(phx_mc_io_bytes* buf);

/* ============================================================================
 * Layer 2: Shared Polyhedral Orientation & Canonical Facet Lookup
 * ============================================================================ */

/* Consistently orient a batch of closed polyhedra outward via edge-BFS + signed volume.
 * coordinates is (point_count, 3); cell_face_offsets is (cell_count + 1);
 * face_vertex_offsets is (face_count + 1) into face_vertices.
 * out_face_flips is (face_count,) receiving +1 (keep) or -1 (reverse).
 * out_oriented_vertices (optional, may be NULL) receives oriented vertex loops. */
PHX_MC_API int32_t phx_mc_orient_polyhedra_batch(
    int64_t point_count, const double* coordinates, int64_t cell_count,
    const int64_t* cell_face_offsets, int64_t face_count, const int64_t* face_vertex_offsets,
    const int32_t* face_vertices, int8_t* out_face_flips, int32_t* out_oriented_vertices);

/* Compute 6x signed volume relative to unique-vertex centroid for each polyhedral cell. */
PHX_MC_API int32_t phx_mc_polyhedra_signed_volumes6(
    int64_t point_count, const double* coordinates, int64_t cell_count,
    const int64_t* cell_face_offsets, int64_t face_count, const int64_t* face_vertex_offsets,
    const int32_t* face_vertices, double* out_volumes6);

/* Canonical flat-hash facet lookup:
 * mode = 0: sorted vertex set key (Exodus, Gmsh, CGNS, OpenFOAM _facet_lookup)
 * mode = 1: undirected canonical cycle key (OpenFOAM face-cycle matching)
 * Matches each query facet against haystack facets, writing haystack_ids[row]
 * (or not_found_id if absent) into out_matched_ids, and optionally row index
 * (or -1) into out_matched_rows. */
PHX_MC_API int32_t phx_mc_facet_lookup_match(int32_t mode, int64_t haystack_count,
                                             const int64_t* haystack_offsets,
                                             const int32_t* haystack_vertices,
                                             const int64_t* haystack_ids, int64_t query_count,
                                             const int64_t* query_offsets,
                                             const int32_t* query_vertices, int64_t not_found_id,
                                             int64_t* out_matched_ids, int64_t* out_matched_rows);

/* ============================================================================
 * Layer 2: OpenFOAM polyMesh Codec
 * ============================================================================ */

typedef struct phx_mc_of_result phx_mc_of_result;

typedef struct phx_mc_of_summary {
  int32_t error_kind;  /* phx_mc_io_error_kind */
  int32_t format_kind; /* 0=ascii, 1=binary, 2=unknown */
  int64_t point_count;
  int64_t face_count;
  int64_t total_face_vertices;
  int64_t label_count;
  int64_t patch_count;
  int64_t kv_count;
  int64_t string_bytes;
  int64_t error_message_length;
} phx_mc_of_summary;

typedef struct phx_mc_of_patch_row {
  int64_t name_offset;
  int64_t name_length;
  int64_t type_offset;
  int64_t type_length;
  int64_t neighbour_offset;
  int64_t neighbour_length; /* -1 if absent */
  int64_t n_faces;
  int64_t start_face;
  int64_t extra_offset;
  int64_t extra_count;
} phx_mc_of_patch_row;

typedef struct phx_mc_of_kv_row {
  int64_t key_offset;
  int64_t key_length;
  int64_t val_offset;
  int64_t val_length;
} phx_mc_of_kv_row;

PHX_MC_API int32_t phx_mc_of_parse_points(const char* data, int64_t length, int64_t max_vertices,
                                          phx_mc_of_result** out_res, phx_mc_of_summary* summary);
PHX_MC_API int32_t phx_mc_of_parse_faces(const char* data, int64_t length, int64_t max_faces,
                                         phx_mc_of_result** out_res, phx_mc_of_summary* summary);
PHX_MC_API int32_t phx_mc_of_parse_label_list(const char* data, int64_t length, int64_t max_count,
                                              int32_t allow_empty, phx_mc_of_result** out_res,
                                              phx_mc_of_summary* summary);
PHX_MC_API int32_t phx_mc_of_parse_boundary(const char* data, int64_t length,
                                            phx_mc_of_result** out_res, phx_mc_of_summary* summary);
PHX_MC_API int32_t phx_mc_of_export_points(const phx_mc_of_result* res, int64_t point_capacity,
                                           double* out_points);
PHX_MC_API int32_t phx_mc_of_export_faces(const phx_mc_of_result* res, int64_t face_offset_capacity,
                                          int64_t* out_face_offsets, int64_t vertex_capacity,
                                          int32_t* out_face_vertices);
PHX_MC_API int32_t phx_mc_of_export_labels(const phx_mc_of_result* res, int64_t label_capacity,
                                           int32_t* out_labels);
PHX_MC_API int32_t phx_mc_of_export_boundary(const phx_mc_of_result* res, int64_t patch_capacity,
                                             phx_mc_of_patch_row* out_patches, int64_t kv_capacity,
                                             phx_mc_of_kv_row* out_kvs, int64_t string_capacity,
                                             char* out_strings);
PHX_MC_API int32_t phx_mc_of_error_message(const phx_mc_of_result* res, int64_t capacity,
                                           char* out_message);
PHX_MC_API void phx_mc_of_free(phx_mc_of_result* res);

PHX_MC_API int32_t phx_mc_of_encode_ascii_points(int64_t point_count, const double* points,
                                                 phx_mc_io_bytes** out_bytes);
PHX_MC_API int32_t phx_mc_of_encode_ascii_faces(int64_t face_count, const int64_t* face_offsets,
                                                const int32_t* face_vertices,
                                                phx_mc_io_bytes** out_bytes);
PHX_MC_API int32_t phx_mc_of_encode_ascii_labels(int64_t label_count, const int32_t* labels,
                                                 phx_mc_io_bytes** out_bytes);

/* ============================================================================
 * Layer 2: Gmsh MSH 4.1 & MSH 2.2 Codec
 * ============================================================================ */

typedef struct phx_mc_gmsh_result phx_mc_gmsh_result;

typedef struct phx_mc_gmsh_summary {
  int32_t error_kind; /* phx_mc_io_error_kind */
  int32_t reserved;
  int64_t node_count;
  int64_t param_block_count;
  int64_t total_param_nodes;
  int64_t total_param_values;
  int64_t elem_block_count;
  int64_t total_elems;
  int64_t total_elem_nodes;
  int64_t entity_count;
  int64_t total_phys_tags;
  int64_t total_bnd_tags;
  int64_t error_message_length;
} phx_mc_gmsh_summary;

typedef struct phx_mc_gmsh_param_block_row {
  int32_t entity_dim;
  int32_t entity_tag;
  int32_t param_dim;
  int32_t reserved;
  int64_t node_offset;
  int64_t node_count;
  int64_t value_offset;
} phx_mc_gmsh_param_block_row;

typedef struct phx_mc_gmsh_elem_block_row {
  int32_t entity_dim;
  int32_t entity_tag;
  int32_t phys_tag; /* MSH 2.2 physical tag (>0) or 0 */
  int32_t elem_type;
  int32_t node_count_per_elem;
  int32_t reserved;
  int64_t elem_offset;
  int64_t elem_count;
  int64_t node_offset;
} phx_mc_gmsh_elem_block_row;

typedef struct phx_mc_gmsh_entity_row {
  int32_t dimension;
  int32_t tag;
  double bounds_min[3];
  double bounds_max[3];
  int64_t phys_offset;
  int64_t phys_count;
  int64_t bnd_offset;
  int64_t bnd_count;
} phx_mc_gmsh_entity_row;

PHX_MC_API int32_t phx_mc_gmsh_parse_nodes_msh4(const char* data, int64_t length, int32_t binary,
                                                int32_t big_endian, int64_t max_vertices,
                                                phx_mc_gmsh_result** out_res,
                                                phx_mc_gmsh_summary* summary);
PHX_MC_API int32_t phx_mc_gmsh_parse_nodes_msh2(const char* data, int64_t length, int32_t binary,
                                                int32_t big_endian, int64_t max_vertices,
                                                phx_mc_gmsh_result** out_res,
                                                phx_mc_gmsh_summary* summary);
PHX_MC_API int32_t phx_mc_gmsh_parse_elements_msh4(const char* data, int64_t length, int32_t binary,
                                                   int32_t big_endian, int64_t max_elems,
                                                   phx_mc_gmsh_result** out_res,
                                                   phx_mc_gmsh_summary* summary);
PHX_MC_API int32_t phx_mc_gmsh_parse_elements_msh2(const char* data, int64_t length, int32_t binary,
                                                   int32_t big_endian, int64_t max_elems,
                                                   phx_mc_gmsh_result** out_res,
                                                   phx_mc_gmsh_summary* summary);
PHX_MC_API int32_t phx_mc_gmsh_parse_entities_msh4(const char* data, int64_t length, int32_t binary,
                                                   int32_t big_endian, phx_mc_gmsh_result** out_res,
                                                   phx_mc_gmsh_summary* summary);
PHX_MC_API int32_t phx_mc_gmsh_export_nodes(const phx_mc_gmsh_result* res, int64_t node_capacity,
                                            int64_t* out_tags, double* out_coords,
                                            int64_t pblock_capacity,
                                            phx_mc_gmsh_param_block_row* out_pblocks,
                                            int64_t pnode_capacity, int64_t* out_ptags,
                                            int64_t pval_capacity, double* out_pvals);
PHX_MC_API int32_t phx_mc_gmsh_export_elements(const phx_mc_gmsh_result* res,
                                               int64_t block_capacity,
                                               phx_mc_gmsh_elem_block_row* out_blocks,
                                               int64_t elem_capacity, int64_t* out_elem_tags,
                                               int64_t node_capacity, int64_t* out_elem_nodes);
PHX_MC_API int32_t phx_mc_gmsh_export_entities(const phx_mc_gmsh_result* res,
                                               int64_t entity_capacity,
                                               phx_mc_gmsh_entity_row* out_entities,
                                               int64_t phys_capacity, int32_t* out_phys_tags,
                                               int64_t bnd_capacity, int32_t* out_bnd_tags);
PHX_MC_API int32_t phx_mc_gmsh_error_message(const phx_mc_gmsh_result* res, int64_t capacity,
                                             char* out_message);
PHX_MC_API void phx_mc_gmsh_free(phx_mc_gmsh_result* res);

/* ============================================================================
 * Layer 2: Surface Mesh Codecs (STL, Wavefront OBJ, Geomview OFF, Stanford PLY)
 * ============================================================================ */

enum phx_mc_io_dtype {
  PHX_MC_IO_DTYPE_INT8 = 0,
  PHX_MC_IO_DTYPE_UINT8 = 1,
  PHX_MC_IO_DTYPE_INT16 = 2,
  PHX_MC_IO_DTYPE_UINT16 = 3,
  PHX_MC_IO_DTYPE_INT32 = 4,
  PHX_MC_IO_DTYPE_UINT32 = 5,
  PHX_MC_IO_DTYPE_INT64 = 6,
  PHX_MC_IO_DTYPE_UINT64 = 7,
  PHX_MC_IO_DTYPE_FLOAT32 = 8,
  PHX_MC_IO_DTYPE_FLOAT64 = 9
};

enum phx_mc_surf_cell_kind {
  PHX_MC_SURF_CELL_VERTEX = 0,
  PHX_MC_SURF_CELL_LINE = 1,
  PHX_MC_SURF_CELL_TRIANGLE = 2,
  PHX_MC_SURF_CELL_QUAD = 3,
  PHX_MC_SURF_CELL_POLYGON = 4
};

typedef struct phx_mc_surface_io_result phx_mc_surface_io_result;

typedef struct phx_mc_surface_io_summary {
  int32_t error_kind;
  int32_t point_is_f32; /* 1 for f32 STL dedup, 0 for f64 */
  int64_t point_count;
  int64_t block_count;
  int64_t total_cell_indices;
  int64_t group_count;
  int64_t total_group_entries;
  int64_t group_name_bytes;
  int64_t solid_name_length;
  int64_t scalar_column_count;
  int64_t scalar_value_count; /* per column = face_count or vertex_count */
  int64_t error_message_length;
} phx_mc_surface_io_summary;

typedef struct phx_mc_surf_block_row {
  int32_t cell_kind; /* phx_mc_surf_cell_kind */
  int32_t width;
  int64_t cell_count;
  int64_t index_offset;
  int64_t global_cell_start;
} phx_mc_surf_block_row;

typedef struct phx_mc_surf_group_row {
  int64_t name_offset;
  int64_t name_length;
  int64_t entry_offset; /* entries are pairs (block_idx, local_cell_idx) */
  int64_t entry_count;
} phx_mc_surf_group_row;

PHX_MC_API int32_t phx_mc_stl_decode_ascii(const char* data, int64_t length,
                                           phx_mc_surface_io_result** out_res,
                                           phx_mc_surface_io_summary* summary);
PHX_MC_API int32_t phx_mc_stl_deduplicate_f32(int64_t tri_count, const float* raw_vertices_f32,
                                              phx_mc_surface_io_result** out_res,
                                              phx_mc_surface_io_summary* summary);
PHX_MC_API int32_t phx_mc_stl_encode_ascii(int64_t point_count, const double* points,
                                           int64_t tri_count, const int64_t* triangles,
                                           phx_mc_io_bytes** out_bytes);
PHX_MC_API int32_t phx_mc_obj_decode(const char* data, int64_t length,
                                     phx_mc_surface_io_result** out_res,
                                     phx_mc_surface_io_summary* summary);
PHX_MC_API int32_t phx_mc_obj_encode(int64_t point_count, const double* points, int64_t cell_count,
                                     const int32_t* cell_prefixes, /* 0=f, 1=l, 2=p */
                                     const int64_t* cell_offsets, const int64_t* cell_vertices,
                                     int64_t group_line_count, const int64_t* group_line_cell_idx,
                                     const int64_t* group_line_offsets,
                                     const char* group_line_bytes, phx_mc_io_bytes** out_bytes);
PHX_MC_API int32_t phx_mc_off_decode(const char* data, int64_t length,
                                     phx_mc_surface_io_result** out_res,
                                     phx_mc_surface_io_summary* summary);
PHX_MC_API int32_t phx_mc_off_encode(int64_t point_count, const double* points, int64_t face_count,
                                     const int64_t* face_offsets, const int64_t* face_vertices,
                                     phx_mc_io_bytes** out_bytes);
/* Parse PLY face stream (binary or ASCII).
 * prop_kinds[p]: 0=scalar, 1=list (target vertex_indices if p == target_list_prop).
 * prop_type1/prop_type2 use phx_mc_io_dtype. */
PHX_MC_API int32_t phx_mc_ply_decode_faces(
    const char* data, int64_t length, int64_t start_offset, int32_t binary, int32_t big_endian,
    int64_t face_count, int32_t prop_count, const int32_t* prop_kinds, const int32_t* prop_type1,
    const int32_t* prop_type2, int32_t target_list_prop, phx_mc_surface_io_result** out_res,
    phx_mc_surface_io_summary* summary, int64_t* out_next_offset);
/* Parse PLY ASCII vertex table of vertex_count rows x col_count columns into double buffer. */
PHX_MC_API int32_t phx_mc_ply_decode_ascii_vertices(const char* data, int64_t length,
                                                    int64_t start_offset, int64_t vertex_count,
                                                    int32_t col_count, double* out_columns_rowmajor,
                                                    int64_t* out_next_offset);
PHX_MC_API int32_t phx_mc_surface_io_export(
    const phx_mc_surface_io_result* res, int64_t point_capacity, double* out_points_f64,
    float* out_points_f32, int64_t block_capacity, phx_mc_surf_block_row* out_blocks,
    int64_t index_capacity, int64_t* out_cell_indices, int64_t group_capacity,
    phx_mc_surf_group_row* out_groups, int64_t group_entry_capacity, int64_t* out_group_entries,
    int64_t group_name_capacity, char* out_group_names, int64_t solid_name_capacity,
    char* out_solid_name, int64_t scalar_capacity, double* out_scalars);
PHX_MC_API int32_t phx_mc_surface_io_error_message(const phx_mc_surface_io_result* res,
                                                   int64_t capacity, char* out_message);
PHX_MC_API void phx_mc_surface_io_free(phx_mc_surface_io_result* res);

/* ============================================================================
 * Layer 2: VTK Legacy 4.2 & Polyhedron Face Stream Codec
 * ============================================================================ */

typedef struct phx_mc_vtk_poly_result phx_mc_vtk_poly_result;

typedef struct phx_mc_vtk_poly_summary {
  int32_t error_kind;
  int32_t reserved;
  int64_t cell_count;
  int64_t total_faces;
  int64_t total_face_vertices;
  int64_t total_unique_vertices;
  int64_t error_message_length;
} phx_mc_vtk_poly_summary;

PHX_MC_API int32_t phx_mc_vtk_split_legacy_cells(int64_t n_entries, int64_t total_size,
                                                 const int64_t* raw_cells, int64_t conn_capacity,
                                                 int64_t* out_conn, int64_t* out_offsets,
                                                 int64_t* out_conn_count);
PHX_MC_API int32_t phx_mc_vtk_parse_ascii_array(const char* data, int64_t length,
                                                int64_t start_offset, int64_t count,
                                                int32_t dtype_code, void* out_buffer,
                                                int64_t* out_next_offset);
PHX_MC_API int32_t phx_mc_vtk_format_ascii_array(int64_t count, int32_t dtype_code,
                                                 const void* in_buffer,
                                                 phx_mc_io_bytes** out_bytes);
PHX_MC_API int32_t phx_mc_vtk_decode_polyhedron_streams(
    int64_t cell_count, const int64_t* stream_offsets, const int64_t* stream_data,
    int64_t point_offset, int64_t point_remap_count, const int64_t* point_remap,
    int32_t strict_min_faces, phx_mc_vtk_poly_result** out_res, phx_mc_vtk_poly_summary* summary);
PHX_MC_API int32_t phx_mc_vtk_poly_export(const phx_mc_vtk_poly_result* res, int64_t cell_capacity,
                                          int64_t* out_cell_face_offsets,
                                          int64_t* out_cell_unique_offsets, int64_t face_capacity,
                                          int64_t* out_face_vertex_offsets,
                                          int64_t face_vert_capacity, int32_t* out_face_vertices,
                                          int64_t unique_vert_capacity,
                                          int64_t* out_unique_vertices);
PHX_MC_API int32_t phx_mc_vtk_poly_error_message(const phx_mc_vtk_poly_result* res,
                                                 int64_t capacity, char* out_message);
PHX_MC_API void phx_mc_vtk_poly_free(phx_mc_vtk_poly_result* res);

PHX_MC_API int32_t phx_mc_vtk_encode_polyhedron_streams(
    int64_t cell_count, const int64_t* cell_face_offsets, const int64_t* face_vertex_offsets,
    const int64_t* face_vertices, int64_t stream_capacity, int64_t* out_stream_offsets,
    int64_t* out_stream_data, int64_t* out_total_stream_len);

/* ============================================================================
 * Layer 2: NanoVDB 5-4-3 Binary Tree Encoder, Decoder & Sampler
 * ============================================================================ */

enum phx_mc_nanovdb_grid_type {
  PHX_MC_NANOVDB_FLOAT32 = 1,
  PHX_MC_NANOVDB_FLOAT64 = 2,
  PHX_MC_NANOVDB_VEC3F = 6
};

enum phx_mc_nanovdb_checksum_mode {
  PHX_MC_NANOVDB_CRC_NONE = 0,
  PHX_MC_NANOVDB_CRC_PARTIAL = 1,
  PHX_MC_NANOVDB_CRC_FULL = 2
};

typedef struct phx_mc_nanovdb_header_info {
  uint64_t magic;
  uint32_t version_major;
  uint32_t version_minor;
  uint32_t version_patch;
  uint32_t grid_count;
  uint32_t codec;
  uint32_t grid_type;
  uint32_t grid_class;
  int32_t checksum_valid;
  uint64_t grid_size;
  uint64_t file_size;
  uint64_t voxel_count;
  uint32_t leaf_count;
  uint32_t lower_count;
  uint32_t upper_count;
  uint32_t root_tile_count;
  double voxel_size[3];
  double origin[3];
  int32_t index_bbox_min[3];
  int32_t index_bbox_max[3];
  double world_bbox_min[3];
  double world_bbox_max[3];
  uint64_t checksum;
  int64_t grid_buffer_offset;
  int64_t name_length;
} phx_mc_nanovdb_header_info;

PHX_MC_API int32_t phx_mc_nanovdb_encode(const char* name, int64_t name_length, uint32_t grid_type,
                                         uint32_t grid_class, int32_t checksum_mode,
                                         const double voxel_size[3], const double origin[3],
                                         const double background[3], int64_t voxel_count,
                                         const int32_t* coords_i32, const void* values_raw,
                                         int64_t max_bytes, phx_mc_io_bytes** out_bytes,
                                         int64_t err_capacity, char* out_err);

PHX_MC_API int32_t phx_mc_nanovdb_decode_header(const char* data, int64_t length,
                                                phx_mc_nanovdb_header_info* out_info,
                                                int64_t name_capacity, char* out_name,
                                                int64_t err_capacity, char* out_err);

PHX_MC_API int32_t phx_mc_nanovdb_sample_voxels(const char* data, int64_t length,
                                                int64_t query_count, const int32_t* ijk_i32,
                                                uint8_t* out_active, double* out_values_3,
                                                int64_t err_capacity, char* out_err);

/* ============================================================================
 * Layer 2: Urban GIS Ear-Clipping & Spatial-Hash LoD2 Welding
 * ============================================================================ */

typedef struct phx_mc_urban_lod2_result phx_mc_urban_lod2_result;

typedef struct phx_mc_urban_lod2_summary {
  int32_t error_kind;
  int32_t reserved;
  int64_t vertex_count;
  int64_t triangle_count;
  int64_t error_message_length;
} phx_mc_urban_lod2_summary;

PHX_MC_API int32_t phx_mc_urban_prune_polygon_corners(int64_t point_count, const double* poly_xy,
                                                      double duplicate_tol_m,
                                                      double collinear_tol_deg,
                                                      int64_t out_capacity, double* out_xy,
                                                      int64_t* out_count);

PHX_MC_API int32_t phx_mc_urban_ear_clip_2d(int64_t point_count, const double* poly_xy,
                                            int64_t tri_capacity, int32_t* out_tris,
                                            int64_t* out_tri_count);

PHX_MC_API int32_t phx_mc_urban_triangulate_lod2(int64_t ring_count, const int64_t* ring_offsets,
                                                 const double* ring_xyz, double weld_tol,
                                                 phx_mc_urban_lod2_result** out_res,
                                                 phx_mc_urban_lod2_summary* summary);

PHX_MC_API int32_t phx_mc_urban_lod2_export(const phx_mc_urban_lod2_result* res,
                                            int64_t vertex_capacity, double* out_vertices,
                                            int64_t tri_capacity, int32_t* out_tris,
                                            int32_t* out_tri_surface_ids);

PHX_MC_API int32_t phx_mc_urban_lod2_error_message(const phx_mc_urban_lod2_result* res,
                                                   int64_t capacity, char* out_message);
PHX_MC_API void phx_mc_urban_lod2_free(phx_mc_urban_lod2_result* res);

#ifdef __cplusplus
}
#endif

#endif /* PHX_MESH_IO_H */
