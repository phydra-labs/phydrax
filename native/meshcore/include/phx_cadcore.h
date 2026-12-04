/*
 * Copyright © 2026 PHYDRA, Inc. All rights reserved.
 *
 * Layer 1 (CAD) plain C ABI of the Phydrax native CAD core:
 * CAD geometry graph evaluation, proximity controls, native STEP/IGES codecs,
 * B-Rep sessions, Booleans, healing, certified Krawczyk/subdivision root
 * isolation, native surface-surface intersection, rolling-ball blends,
 * p-curve recovery, and CAD fast-path batch kernels.
 */
#ifndef PHX_CADCORE_H
#define PHX_CADCORE_H

#include "phx_geom_base.h"

#ifdef __cplusplus
extern "C" {
#endif

/* CAD geometry bundle: every surface, 3D curve and p-curve of a CAD model is a
 * node of one geometry graph; a node's children precede it. Per node kind,
 * the integers and reals (ragged, by offsets) are:
 *   TEMPLATE         [template] / coefficients: a straight-line kind of the
 *                    generated program table, coefficients in seed order
 *   BSPLINE_CURVE    [degree, count, dimension] / knots (count + degree + 1),
 *                    control points (count, dimension), weights (count);
 *                    parameters outside the active knot interval are refused
 *   BSPLINE_SURFACE  [u degree, v degree, u count, v count] / u knots, v knots,
 *                    control points (u count, v count, 3), weights (u count,
 *                    v count); parameters are clamped to the active domain
 *                    with zero derivative across a clamped axis
 *   TSPLINE_SURFACE  [pieces, coefficients, width, rows (pieces, width), -1
 *                    padded] / piece bounds (pieces, 4: u0 u1 v0 v1),
 *                    extraction operators (pieces, width, 16), control points
 *                    (coefficients, 3), weights (coefficients); a point
 *                    takes the first piece containing it
 *   AFFINE           [child, dimension] / L (dimension, dimension), b:
 *                    x -> L child(x) + b
 *   REPARAMETERIZED  [child, reversed] / first, last: t -> child(first +
 *                    s (last - first)), s = 1 - t when reversed, else t
 *   OFFSET_SURFACE   [child] / signed distance d: S + d (Su x Sv) / |Su x Sv|
 *   OFFSET_CURVE     [child, has direction] / distance, direction (3, when
 *                    present): C + d n / |n|, n = (C'1, -C'0) for a planar
 *                    child, else C' x direction
 *   RULED            [first, second]: (1 - v) first(u) + v second(u)
 *   EXTRUSION        [curve] / direction: curve(u) + v direction
 *   REVOLUTION       [curve] / axis origin, axis direction: the profile
 *                    point curve(v) turned by angle u about the axis
 *   SURFACE_MAPPED   [surface, pcurve]: surface(pcurve(t))
 *   ISOPARAMETRIC    [surface, fixed axis] / fixed value
 *   INTERSECTION     [first surface, second surface, charts, output (0 point
 *                    on the first surface, 1 first UV, 2 second UV), fixed
 *                    chart or -1, terminal chart or -1, reversed, chart axes
 *                    (charts)] / carrier sum, terminal threshold, then per
 *                    chart start (4), end (4), lower (4), upper (4),
 *                    preconditioner (3, 3): the root of S1(q01) = S2(q23)
 *                    with one chart coordinate fixed, from the chart's
 *                    interpolation by two preconditioned clipped corrections
 *                    (the source iteration) and Newton polishing to rounding
 *                    level, else the source's 64 corrections */
enum {
  PHX_MC_CAD_NODE_TEMPLATE = 0,
  PHX_MC_CAD_NODE_BSPLINE_CURVE = 1,
  PHX_MC_CAD_NODE_BSPLINE_SURFACE = 2,
  PHX_MC_CAD_NODE_TSPLINE_SURFACE = 3,
  PHX_MC_CAD_NODE_AFFINE = 4,
  PHX_MC_CAD_NODE_REPARAMETERIZED = 5,
  PHX_MC_CAD_NODE_OFFSET_SURFACE = 6,
  PHX_MC_CAD_NODE_OFFSET_CURVE = 7,
  PHX_MC_CAD_NODE_RULED = 8,
  PHX_MC_CAD_NODE_EXTRUSION = 9,
  PHX_MC_CAD_NODE_REVOLUTION = 10,
  PHX_MC_CAD_NODE_SURFACE_MAPPED = 11,
  PHX_MC_CAD_NODE_ISOPARAMETRIC = 12,
  PHX_MC_CAD_NODE_INTERSECTION = 13
};

/* The flat CAD model (all arrays row-major, caller-owned). Surfaces carry
 * their node, orientation, native periods (0 when not periodic) and parameter
 * domain (+-inf when unbounded); curves their 3D node, corners and parameter
 * range; loops their surface and uses; uses (curve traversals or collapsed
 * pole sides) their entity, sense, parameter range and p-curve node;
 * regions their oriented bounding surfaces. */
typedef struct phx_mc_cad_model {
  int64_t node_count;
  const int32_t* node_kinds;           /* (N,) PHX_MC_CAD_NODE_* */
  const int64_t* node_integer_offsets; /* (N + 1,) */
  const int64_t* node_integers;
  const int64_t* node_real_offsets; /* (N + 1,) */
  const double* node_reals;
  int64_t corner_count;
  const double* corner_points; /* (C, 3) */
  int64_t surface_count;
  const int32_t* surface_nodes;            /* (F,) */
  const int8_t* surface_orientations;      /* (F,) +1 or -1 */
  const double* surface_periods;           /* (F, 2) */
  const double* surface_parameter_domains; /* (F, 2, 2): (u lower, u upper), (v ...) */
  int64_t curve_count;
  const int32_t* curve_nodes;   /* (E,) */
  const int32_t* curve_corners; /* (E, 2) start, end */
  const double* curve_ranges;   /* (E, 2) */
  int64_t loop_count;
  const int64_t* loop_use_offsets; /* (L + 1,) */
  const int32_t* loop_surfaces;    /* (L,) */
  int64_t use_count;
  const int8_t* use_kinds;         /* (U,) 0 curve, 1 pole */
  const int32_t* use_entities;     /* (U,) curve or corner */
  const int8_t* use_senses;        /* (U,) +1 or -1 */
  const double* use_ranges;        /* (U, 2) first, last */
  const int32_t* use_pcurve_nodes; /* (U,) */
  int64_t region_count;
  const int64_t* region_surface_offsets; /* (R + 1,) */
  const int32_t* region_surfaces;
  const int8_t* region_orientations;
} phx_mc_cad_model;

enum { PHX_MC_CAD_SURFACE = 0, PHX_MC_CAD_CURVE = 1, PHX_MC_CAD_PCURVE = 2 };
enum {
  PHX_MC_CAD_VALUE = 0,
  PHX_MC_CAD_FIRST_DERIVATIVES = 1,
  PHX_MC_CAD_SECOND_DERIVATIVES = 2,
  PHX_MC_CAD_DIFFERENTIAL = 3
};

/* Binary64 geometry of one surface (by surface row), 3D curve (by curve row)
 * or p-curve (by use row) at `count` parameter points ((count, 2) for a
 * surface, (count,) otherwise). quantity VALUE, FIRST_DERIVATIVES or
 * SECOND_DERIVATIVES writes the value and its derivatives order by order
 * (surface: x, Su, Sv, Suu, Suv, Svv; curve: C, C', C''), as many as the
 * order: 3 / 9 / 18 doubles per surface point, 3 / 6 / 9 per curve point and
 * 2 / 4 / 6 per p-curve point. DIFFERENTIAL writes, per surface point, the
 * first fundamental form E F G, the unit normal Su x Sv / |Su x Sv| and the
 * principal curvatures k1 <= k2 for that normal (8 doubles), and per curve
 * point the speed |C'| and the curvature (2 doubles). A malformed model or
 * row is PHX_MC_INVALID_ARGUMENT / PHX_MC_INVALID_INPUT before any write; a
 * point outside an entity's evaluation domain (B-spline curve knots,
 * T-spline pieces, intersection charts) or a degenerate differential is
 * PHX_MC_INVALID_INPUT with `result` unspecified. Floating-point proposals:
 * nothing here bounds an error. */
PHX_MC_API int32_t phx_mc_cad_geometry_evaluate(const phx_mc_cad_model* model, int32_t entity_kind,
                                                int64_t entity, int64_t count,
                                                const double* parameters, int32_t quantity,
                                                double* result);

/* Proximity size control (ProximitySizeControl) of the CAD solid: two
 * disjoint face-row sets. At a point of a scoped face the size is the local
 * gap (its distance to the other set's faces) over elements_per_gap,
 * clamped to [minimum_size, maximum_size] (0: no bound); the gap is a lower
 * bound from a first surface pass at the request (the proxy distance less
 * the nearest proxy face's tolerance), and with opposite_normals_only it is
 * infinite where the nearest proxy triangle of the other set does not face
 * the point. Curves, faces and the volume's surface size targets take it
 * where it is below the face size. A zero size (a gap bound reaching zero
 * without minimum_size) is PHX_MC_INVALID_INPUT. */
typedef struct phx_mc_cad_proximity_control {
  int64_t source_count;
  const int32_t* source_faces;
  int64_t target_count;
  const int32_t* target_faces;
  int32_t elements_per_gap;
  int32_t opposite_normals_only;
  double minimum_size;
  double maximum_size;
} phx_mc_cad_proximity_control;

/* ------------------------------------------------ Streaming STEP / IGES */

typedef struct phx_mc_step_doc phx_mc_step_doc;
typedef struct phx_mc_step_summary {
  int32_t schema;     /* 0=unknown, 1=AP203, 2=AP214, 3=AP242 */
  int32_t error_kind; /* 0=none */
  int64_t error_entity_id;
  uint32_t error_byte_offset;
  uint32_t max_ref_depth;
  int64_t entity_count;
  int64_t part_count;
  int64_t header_record_count;
  int64_t value_count;
  int64_t type_name_count;
  int64_t ref_edge_count;
  int64_t error_chain_length;
  int64_t error_message_length;
} phx_mc_step_summary;

typedef struct phx_mc_step_entity_row {
  int64_t id;
  uint32_t part_offset;
  uint32_t part_count;
  uint32_t is_complex;
  uint32_t byte_offset;
} phx_mc_step_entity_row;

typedef struct phx_mc_step_part_row {
  uint32_t type_name_id;
  uint32_t arg_offset;
  uint32_t arg_count;
} phx_mc_step_part_row;

typedef struct phx_mc_step_value_row {
  int64_t int_val;
  double real_val;
  uint32_t raw_offset;
  uint32_t raw_length;
  uint32_t child_offset;
  uint32_t child_count;
  uint32_t type_name_id;
  uint8_t kind;
  uint8_t reserved[3];
} phx_mc_step_value_row;

/* Parse and optionally graph-validate a STEP Part-21 ASCII buffer.
 * Always writes `summary`. On parse/graph error, returns PHX_MC_INVALID_INPUT
 * while still populating `*out_doc` with error details when non-null so caller
 * can read the exact chain/message via phx_mc_step_error_detail before freeing.
 *
 * LIFETIME CONTRACT: `*out_doc` borrows `data[0..length)` zero-copy without
 * duplicating the input buffer. The caller MUST keep `data` alive and
 * unmodified until `phx_mc_step_free(*out_doc)` (including across any
 * `phx_mc_step_export_*` and `phx_mc_step_packed_counts` calls). */
PHX_MC_API int32_t phx_mc_step_parse(const char* data, int64_t length, int32_t validate_graph,
                                     phx_mc_step_doc** out_doc, phx_mc_step_summary* summary);
PHX_MC_API int32_t phx_mc_step_error_detail(const phx_mc_step_doc* doc, int64_t chain_capacity,
                                            int64_t* chain, int64_t message_capacity,
                                            char* message);
PHX_MC_API int32_t phx_mc_step_export_type_names(const phx_mc_step_doc* doc,
                                                 int64_t offset_capacity, int64_t* offsets,
                                                 int64_t byte_capacity, char* bytes,
                                                 int64_t* total_bytes);
PHX_MC_API int32_t phx_mc_step_export_ast(const phx_mc_step_doc* doc, int64_t entity_capacity,
                                          phx_mc_step_entity_row* entities, int64_t part_capacity,
                                          phx_mc_step_part_row* parts, int64_t header_capacity,
                                          phx_mc_step_part_row* header, int64_t value_capacity,
                                          phx_mc_step_value_row* values);
/* Packed topology counts: [points, directions, vectors, vertices, edges,
 * faces, face_bounds, shells, shell_faces, solids]. */
PHX_MC_API int32_t phx_mc_step_packed_counts(const phx_mc_step_doc* doc, int64_t counts[10]);

/* Bulk-extract Cartesian 2D/3D coordinates directly from a parsed STEP document
 * without AST hydration.
 * When entity_type_name is NULL or empty, extracts all simple CARTESIAN_POINT
 * entities. Also supports "CARTESIAN_POINT", "DIRECTION",
 * "CARTESIAN_POINT_LIST_3D", and "COORDINATES_LIST" (flattening each list's
 * 3D triples while tagging every emitted point with its owning entity #id in
 * out_entity_ids). out_entity_ids and out_dims are optional (may be NULL).
 * Two-call protocol: point_capacity == 0 && out_coords == NULL writes required
 * count into *out_count and returns PHX_MC_OK. */
PHX_MC_API int32_t phx_mc_step_extract_cartesian_points(const phx_mc_step_doc* doc,
                                                        const char* entity_type_name,
                                                        int64_t point_capacity,
                                                        int64_t* out_entity_ids, double* out_coords,
                                                        uint8_t* out_dims, int64_t* out_count);

/* Bulk-extract 1D or 2D integer (value_mode == 0, unwrapping typed values) or
 * #ref (value_mode == 1) lists from argument arg_index of every STEP entity
 * part whose uppercase type name matches entity_type_name (simple or complex).
 * Emits a 2-level CSR structure:
 *   out_entity_ids[entity_count]         : owning entity #id
 *   out_entity_offsets[entity_count + 1] : CSR offsets into inner lists
 *   out_list_offsets[list_count + 1]     : CSR offsets into out_values
 *   out_values[value_count]              : contiguous integer / ref values
 * A 1D list emits 1 inner list; a 2D list emits 1 inner list per sublist;
 * $ (null) or () emits 0 inner lists.
 * Two-call protocol: all capacities == 0 and output buffers == NULL writes
 * required counts and returns PHX_MC_OK. */
PHX_MC_API int32_t phx_mc_step_extract_entity_int_lists(
    const phx_mc_step_doc* doc, const char* entity_type_name, int32_t arg_index, int32_t value_mode,
    int64_t entity_capacity, int64_t list_capacity, int64_t value_capacity, int64_t* out_entity_ids,
    int64_t* out_entity_offsets, int64_t* out_list_offsets, int64_t* out_values,
    int64_t* out_entity_count, int64_t* out_list_count, int64_t* out_value_count);

PHX_MC_API void phx_mc_step_free(phx_mc_step_doc* doc);

typedef struct phx_mc_iges_doc phx_mc_iges_doc;
typedef struct phx_mc_iges_summary {
  int32_t error_kind;
  int32_t error_de_pointer;
  uint32_t error_line_number;
  int32_t unit_flag;
  double model_scale;
  double min_resolution;
  int32_t has_min_resolution;
  uint8_t param_delimiter;
  uint8_t record_delimiter;
  uint8_t reserved[2];
  int64_t entry_count;
  int64_t param_count;
  int64_t arena_bytes;
  int64_t global_param_offset;
  int64_t global_param_count;
  int64_t ref_edge_count;
  int64_t error_chain_length;
  int64_t error_message_length;
} phx_mc_iges_summary;

typedef struct phx_mc_iges_entry_row {
  int32_t de_pointer;
  int32_t entity_type;
  int32_t param_data_ptr;
  int32_t structure_ptr;
  int32_t transform_ptr;
  int32_t form;
  int32_t param_line_count;
  int32_t status_number;
  uint32_t param_offset;
  uint32_t param_count;
  int32_t subscript;
  char label[9];
  char reserved[3];
} phx_mc_iges_entry_row;

typedef struct phx_mc_iges_param_row {
  int64_t int_val;
  double real_val;
  uint32_t raw_offset;
  uint32_t raw_length;
  uint8_t kind;
  uint8_t reserved[3];
} phx_mc_iges_param_row;

PHX_MC_API int32_t phx_mc_iges_parse(const char* data, int64_t length, int32_t validate_graph,
                                     phx_mc_iges_doc** out_doc, phx_mc_iges_summary* summary);
PHX_MC_API int32_t phx_mc_iges_error_detail(const phx_mc_iges_doc* doc, int64_t chain_capacity,
                                            int32_t* chain, int64_t message_capacity,
                                            char* message);
PHX_MC_API int32_t phx_mc_iges_export_ast(const phx_mc_iges_doc* doc, int64_t entry_capacity,
                                          phx_mc_iges_entry_row* entries, int64_t param_capacity,
                                          phx_mc_iges_param_row* params, int64_t arena_capacity,
                                          char* arena);

/* Bulk-extract binary64 real parameters directly from a parsed IGES 5.3
 * document without AST hydration.
 * Filters by de_pointer (> 0: O(1) single-DE lookup) and/or entity_type
 * (> 0: exact IGES entity type match; 0: any type).
 * For each matching entry, extracts parameters [start_param, start_param +
 * param_count) (or [start_param, entry.param_count) when param_count == 0).
 * Real and integer parameters convert to binary64; empty parameters default to
 * 0.0 per IGES 5.3 §2.2.4; string parameters or out-of-range explicit slices
 * fail closed with PHX_MC_INVALID_INPUT. out_de_pointers may be NULL.
 * Two-call protocol: capacities == 0 and output buffers == NULL writes
 * *out_entry_count and *out_value_count and returns PHX_MC_OK. */
PHX_MC_API int32_t phx_mc_iges_extract_param_reals(
    const phx_mc_iges_doc* doc, int32_t entity_type, int32_t de_pointer, int32_t start_param,
    int32_t param_count, int64_t entry_capacity, int64_t value_capacity, int32_t* out_de_pointers,
    int64_t* out_offsets, double* out_values, int64_t* out_entry_count, int64_t* out_value_count);

PHX_MC_API void phx_mc_iges_free(phx_mc_iges_doc* doc);

/* ------------------------------------------------ B-Rep Session & Solver */

typedef struct phx_mc_brep_session phx_mc_brep_session;

typedef struct phx_mc_brep_session_create_request {
  int64_t vertex_count;
  const double* vertex_points;     /* (V, 3) */
  const double* vertex_tolerances; /* (V,) optional */
  int64_t edge_count;
  const int32_t* edge_vertices;    /* (E, 2) */
  const int32_t* edge_curve_nodes; /* (E,) optional */
  const double* edge_ranges;       /* (E, 2) optional */
  const uint8_t* edge_degenerate;  /* (E,) optional */
  int64_t coedge_count;
  const int32_t* coedge_edges;      /* (CE,) */
  const int8_t* coedge_senses;      /* (CE,) */
  const int64_t* coedge_uv_offsets; /* (CE + 1,) optional */
  const double* coedge_uv_points;   /* (U_pts, 2) optional */
  int64_t coedge_uv_point_count;    /* U_pts; bounds-checked against coedge_uv_offsets */
  int64_t loop_count;
  const int32_t* loop_faces;          /* (L,) */
  const int64_t* loop_coedge_offsets; /* (L + 1,) */
  const uint8_t* loop_is_outer;       /* (L,) */
  int64_t face_count;
  const int32_t* face_surface_nodes; /* (F,) optional */
  const int8_t* face_orientations;   /* (F,) */
  const double* face_periods;        /* (F, 2) optional */
  const double* face_uv_domains;     /* (F, 4) optional */
  const int64_t* face_loop_offsets;  /* (F + 1,) */
  const uint8_t* face_is_planar;     /* (F,) optional */
  const double* face_plane_normals;  /* (F, 3) optional */
  const double* face_plane_offsets;  /* (F,) optional */
  const double* face_bboxes;         /* (F, 6): min3, max3 optional */
  int32_t reconstruct_shells;        /* nonzero: run radial shell/solid assembly */
  int32_t parallelism;
  const phx_mc_cad_model* cad_model; /* optional; cloned into session's owned CAD nodes */
} phx_mc_brep_session_create_request;

PHX_MC_API int32_t phx_mc_brep_session_create(const phx_mc_brep_session_create_request* request,
                                              phx_mc_brep_session** out_session);
PHX_MC_API void phx_mc_brep_session_free(phx_mc_brep_session* session);
PHX_MC_API int32_t phx_mc_brep_session_generation(const phx_mc_brep_session* session,
                                                  uint64_t* generation);
/* counts[7] = {vertices, edges, coedges, loops, faces, shells, solids}. */
PHX_MC_API int32_t phx_mc_brep_session_counts(const phx_mc_brep_session* session,
                                              int64_t counts[7]);
/* Broad-phase overlapping face pairs (b == NULL computes self-pairs a < b).
 * Two-call protocol: pair_capacity == 0 && pairs == NULL writes required count. */
PHX_MC_API int32_t phx_mc_brep_session_broad_phase_pairs(const phx_mc_brep_session* a,
                                                         const phx_mc_brep_session* b,
                                                         double tolerance, int32_t parallelism,
                                                         int64_t pair_capacity, int32_t* pairs,
                                                         int64_t* pair_count);
PHX_MC_API int32_t phx_mc_brep_session_locate_points(const phx_mc_brep_session* session,
                                                     int64_t point_count, const double* points,
                                                     double boundary_tolerance, int32_t parallelism,
                                                     int32_t* solid_ids, int32_t* face_ids,
                                                     int8_t* statuses);
/* Boolean op: 0=union, 1=intersection, 2=difference, 3=partition.
 * stats[4] = {broad_phase_pairs, intersected_pairs, touched_faces_a, touched_faces_b}. */
PHX_MC_API int32_t phx_mc_brep_session_boolean(const phx_mc_brep_session* a,
                                               const phx_mc_brep_session* b, int32_t op,
                                               double tolerance, int32_t parallelism,
                                               phx_mc_brep_session** out_session,
                                               int32_t* out_boolean_status, int64_t stats[4],
                                               int64_t* face_lineage_count);

typedef struct phx_mc_brep_face_lineage_row {
  int32_t result_face;
  int32_t source_operand; /* 0 = operand A, 1 = operand B */
  int32_t source_face;
} phx_mc_brep_face_lineage_row;

/* Export full (result_face, source_operand, source_face) lineage rows recorded
 * on a session produced by phx_mc_brep_session_boolean.
 * Two-call protocol: row_capacity == 0 && rows == NULL writes *out_count and
 * returns PHX_MC_OK. */
PHX_MC_API int32_t phx_mc_brep_session_boolean_lineage(const phx_mc_brep_session* session,
                                                       int64_t row_capacity,
                                                       phx_mc_brep_face_lineage_row* rows,
                                                       int64_t* out_count);

PHX_MC_API int32_t phx_mc_brep_session_total_volume(const phx_mc_brep_session* session,
                                                    double* total_volume);

/* Certified Krawczyk solver entries over phx_mc_cad_model. */
typedef struct phx_mc_krawczyk_root_row {
  int32_t dim;
  int32_t status;
  double lower[6];
  double upper[6];
  double midpoint[6];
  double contraction;
} phx_mc_krawczyk_root_row;

typedef struct phx_mc_ssi_chart_row {
  int32_t axis;
  int32_t reserved;
  double start[4];
  double end[4];
  double lower[4];
  double upper[4];
  double preconditioner[9];
  double contraction;
} phx_mc_ssi_chart_row;

PHX_MC_API int32_t phx_mc_cad_isolate_curve_surface(
    const phx_mc_cad_model* model, int32_t curve_node, double t_lo, double t_hi, int32_t surf_node,
    const double uv_lo[2], const double uv_hi[2], const double* coeff_lo, const double* coeff_hi,
    int64_t coeff_count, int32_t max_depth, int32_t max_boxes, double min_width,
    int32_t parallelism, int64_t root_capacity, phx_mc_krawczyk_root_row* roots,
    int64_t* root_count, int64_t* unresolved_count);

PHX_MC_API int32_t phx_mc_cad_march_ssi_branch(
    const phx_mc_cad_model* model, int32_t surf1, const double b1_lo[2], const double b1_hi[2],
    int32_t surf2, const double b2_lo[2], const double b2_hi[2], const double* coeff_lo,
    const double* coeff_hi, int64_t coeff_count, const double q_start[4], int32_t tangent_sign,
    double step_size, int32_t max_steps, int64_t chart_capacity, phx_mc_ssi_chart_row* charts,
    int64_t* chart_count, int32_t* closed, int32_t* complete);

/* ------------------------------------------------ Native Surface-Surface Intersection */

typedef struct phx_mc_cad_ssi_result phx_mc_cad_ssi_result;

typedef struct phx_mc_cad_ssi_request {
  const phx_mc_cad_model* model;
  int32_t surf1;
  int32_t surf2;
  double b1_lo[2];
  double b1_hi[2];
  double p1[2];
  double b2_lo[2];
  double b2_hi[2];
  double p2[2];
  const double* coeff_lo;
  const double* coeff_hi;
  int64_t coeff_count;
  double step_size;
  int32_t max_steps;
  int32_t max_depth;
  int32_t max_boxes;
  int32_t fit_splines;
  double fit_position_tolerance;
  double fit_angular_tolerance;
  int32_t parallelism;
} phx_mc_cad_ssi_request;

typedef struct phx_mc_cad_ssi_summary {
  int32_t status; /* 0=complete, 1=empty, 2=coincident, 3=unresolved */
  int32_t overlap_coincident;
  int8_t overlap_normal_sign;
  int8_t reserved[7];
  double overlap_max_residual_upper;
  int64_t branch_count;
  int64_t total_chart_count;
  int64_t total_knot_count;
  int64_t total_ctrl_count;
  int64_t singularity_count;
  int64_t unresolved_count;
} phx_mc_cad_ssi_summary;

typedef struct phx_mc_cad_ssi_branch_row {
  int64_t chart_offset;
  int64_t chart_count;
  int32_t closed;
  int32_t complete;
  int32_t start_singularity;
  int32_t end_singularity;
  int32_t has_fitted;
  int32_t fitted_degree;
  int32_t fitted_certified;
  int32_t reserved;
  int64_t knot_offset;
  int64_t knot_count;
  int64_t ctrl_offset;
  int64_t ctrl_count;
  double certified_position_bound;
  double certified_angular_bound;
} phx_mc_cad_ssi_branch_row;

typedef struct phx_mc_cad_ssi_singularity_row {
  int32_t kind; /* 0=none, 1=elliptic, 2=hyperbolic, 3=parabolic, 4=unresolved */
  int32_t certified;
  double q[4];
  double point[3];
  double normal[3];
  double branch_tangents[8];
} phx_mc_cad_ssi_singularity_row;

typedef struct phx_mc_cad_ssi_unresolved_row {
  double lo[4];
  double hi[4];
  int32_t depth;
  int32_t loop_free;
} phx_mc_cad_ssi_unresolved_row;

PHX_MC_API int32_t phx_mc_cad_intersect_surfaces(const phx_mc_cad_ssi_request* request,
                                                 phx_mc_cad_ssi_result** out_result,
                                                 phx_mc_cad_ssi_summary* summary);
PHX_MC_API int32_t phx_mc_cad_ssi_export(
    const phx_mc_cad_ssi_result* result, int64_t branch_capacity,
    phx_mc_cad_ssi_branch_row* branches, int64_t chart_capacity, phx_mc_ssi_chart_row* charts,
    int64_t knot_capacity, double* knots, int64_t ctrl_capacity, double* ctrl_3d, double* ctrl_uv1,
    double* ctrl_uv2, int64_t singularity_capacity, phx_mc_cad_ssi_singularity_row* singularities,
    int64_t unresolved_capacity, phx_mc_cad_ssi_unresolved_row* unresolved);
PHX_MC_API void phx_mc_cad_ssi_free(phx_mc_cad_ssi_result* result);

/* ------------------------------------------------ Rolling-Ball Blends */

typedef struct phx_mc_cad_blend_result phx_mc_cad_blend_result;

typedef struct phx_mc_cad_blend_request {
  const phx_mc_cad_model* model;
  int32_t surf1;
  int32_t surf2;
  int32_t edge_node;
  double edge_t0;
  double edge_t1;
  double domain1_lo[2];
  double domain1_hi[2];
  double domain2_lo[2];
  double domain2_hi[2];
  int32_t has_seed_start;
  int32_t has_seed_end;
  double seed_uv1_start[2];
  double seed_uv2_start[2];
  double seed_uv1_end[2];
  double seed_uv2_end[2];
  int32_t profile_kind;    /* 0=CircularG1, 1=QuinticG2, 2=Chamfer2D, 3=ChamferDA */
  int32_t radius_law_kind; /* 0=Constant, 1=Linear, 2=CubicHermite, 3=BSpline */
  double r0;
  double r1;
  double dr0;
  double dr1;
  int32_t radius_degree;
  int64_t radius_knot_count;
  const double* radius_knots;
  int64_t radius_ctrl_count;
  const double* radius_ctrl_values;
  double chamfer_d1;
  double chamfer_d2;
  double chamfer_angle;
  int8_t sign1;
  int8_t sign2;
  int8_t reserved[6];
  int32_t min_samples;
  int32_t max_samples;
  double position_tolerance;
  double angular_tolerance;
  double curvature_safety_factor;
  int32_t parallelism;
  const double* coeff_lo;
  const double* coeff_hi;
  int64_t coeff_count;
} phx_mc_cad_blend_request;

typedef struct phx_mc_cad_blend_summary {
  int32_t status;
  int32_t regularity_certified;
  int32_t non_self_intersection_certified;
  int32_t u_degree;
  int32_t v_degree;
  int32_t num_u;
  int32_t num_v;
  int32_t rail1_degree;
  int32_t rail2_degree;
  int32_t spine_degree;
  int64_t u_knot_count;
  int64_t v_knot_count;
  int64_t rail1_knot_count;
  int64_t rail1_ctrl_count;
  int64_t rail2_knot_count;
  int64_t rail2_ctrl_count;
  int64_t spine_knot_count;
  int64_t spine_ctrl_count;
  int64_t sample_count;
  int64_t reason_length;
  double failure_s;
  double certified_position_bound;
  double certified_g1_angle_bound;
  double certified_g2_curvature_bound;
  double max_radius_curvature_product;
  double minimum_jacobian_lower_bound;
} phx_mc_cad_blend_summary;

typedef struct phx_mc_cad_blend_sample_row {
  double s;
  double spine[3];
  double p1[3];
  double p2[3];
  double uv1[2];
  double uv2[2];
  double n1[3];
  double n2[3];
  double radius;
  double kappa1_max;
  double kappa2_max;
  int32_t krawczyk_certified;
  int32_t reserved;
} phx_mc_cad_blend_sample_row;

typedef struct phx_mc_cad_blend_export_arrays {
  int64_t u_knot_capacity;
  double* u_knots;
  int64_t v_knot_capacity;
  double* v_knots;
  int64_t ctrl_capacity;  /* >= num_u * num_v */
  double* control_points; /* (num_u * num_v, 3) */
  double* weights;        /* (num_u * num_v,) */
  int64_t rail1_knot_capacity;
  double* rail1_knots;
  int64_t rail1_ctrl_capacity;
  double* rail1_ctrl_3d;
  double* rail1_ctrl_uv;
  int64_t rail2_knot_capacity;
  double* rail2_knots;
  int64_t rail2_ctrl_capacity;
  double* rail2_ctrl_3d;
  double* rail2_ctrl_uv;
  int64_t spine_knot_capacity;
  double* spine_knots;
  int64_t spine_ctrl_capacity;
  double* spine_ctrl_3d;
  int64_t sample_capacity;
  phx_mc_cad_blend_sample_row* samples;
  int64_t reason_capacity;
  char* reason;
} phx_mc_cad_blend_export_arrays;

PHX_MC_API int32_t phx_mc_cad_trace_blend_ribbon(const phx_mc_cad_blend_request* request,
                                                 phx_mc_cad_blend_result** out_result,
                                                 phx_mc_cad_blend_summary* summary);
PHX_MC_API int32_t phx_mc_cad_blend_export(const phx_mc_cad_blend_result* result,
                                           const phx_mc_cad_blend_export_arrays* arrays);
PHX_MC_API void phx_mc_cad_blend_free(phx_mc_cad_blend_result* result);

/* ------------------------------------------------ P-Curve & B-Rep Healing */

typedef struct phx_mc_cad_pcurve_result phx_mc_cad_pcurve_result;

typedef struct phx_mc_cad_pcurve_request {
  const phx_mc_cad_model* model;
  int32_t curve_node;
  int32_t surface_node;
  double t0;
  double t1;
  double uv_lo[2];
  double uv_hi[2];
  double periods[2];
  const double* coeff_lo;
  const double* coeff_hi;
  int64_t coeff_count;
  double max_healing_tolerance;
  int32_t min_samples;
  int32_t max_samples;
  int32_t degree;
  int32_t cert_max_depth;
  int32_t parallelism;
} phx_mc_cad_pcurve_request;

typedef struct phx_mc_cad_pcurve_summary {
  int32_t status; /* 0=certified, 1=tolerance_exceeded, 2=unresolved, 3=invalid_input */
  int32_t degree;
  int64_t knot_count;
  int64_t ctrl_count;
  double certified_max_gap;
  int32_t crosses_seam;
  int32_t touches_pole;
} phx_mc_cad_pcurve_summary;

PHX_MC_API int32_t phx_mc_cad_recover_pcurve(const phx_mc_cad_pcurve_request* request,
                                             phx_mc_cad_pcurve_result** out_result,
                                             phx_mc_cad_pcurve_summary* summary);
PHX_MC_API int32_t phx_mc_cad_pcurve_export(const phx_mc_cad_pcurve_result* result,
                                            int64_t knot_capacity, double* knots,
                                            int64_t ctrl_capacity, double* ctrl_uv);
PHX_MC_API void phx_mc_cad_pcurve_free(phx_mc_cad_pcurve_result* result);

typedef struct phx_mc_brep_heal_report phx_mc_brep_heal_report;

typedef struct phx_mc_brep_heal_request {
  double max_healing_tolerance;
  double min_edge_length;
  int32_t stitch_gaps;
  int32_t collapse_micro_edges;
  int32_t remove_sliver_faces;
  int32_t normalize_periodic_seams;
  int32_t orient_shells;
  int32_t parallelism;
} phx_mc_brep_heal_request;

typedef struct phx_mc_brep_heal_summary {
  int32_t succeeded;
  int32_t reserved;
  double max_vertex_displacement;
  double max_edge_displacement;
  int64_t vertices_merged;
  int64_t edges_stitched;
  int64_t micro_edges_collapsed;
  int64_t sliver_faces_removed;
  int64_t seams_normalized;
  int64_t shells_flipped;
  int64_t vertex_displacement_count;
  int64_t unhealed_open_edge_count;
  int64_t reason_length;
} phx_mc_brep_heal_summary;

PHX_MC_API int32_t phx_mc_brep_session_heal(const phx_mc_brep_session* input,
                                            const phx_mc_brep_heal_request* request,
                                            phx_mc_brep_session** out_session,
                                            phx_mc_brep_heal_report** out_report,
                                            phx_mc_brep_heal_summary* summary);
PHX_MC_API int32_t phx_mc_brep_heal_report_export(
    const phx_mc_brep_heal_report* report, int64_t displacement_capacity,
    int32_t* displacement_entity_ids, double* displacement_values, int64_t open_edge_capacity,
    int32_t* unhealed_open_edges, int64_t reason_capacity, char* reason);
PHX_MC_API void phx_mc_brep_heal_report_free(phx_mc_brep_heal_report* report);

/* Export committed BrepSession topology banks.
 * sizes[10] = {V, E, CE, L, F, SH, SO, total_uv_points, total_shell_faces, total_solid_shells}. */
PHX_MC_API int32_t phx_mc_brep_session_export_sizes(const phx_mc_brep_session* session,
                                                    int64_t sizes[10]);

typedef struct phx_mc_brep_session_export_arrays {
  int64_t vertex_capacity;
  double* vertex_points; /* (V, 3) */
  int64_t edge_capacity;
  int32_t* edge_vertices;    /* (E, 2) */
  int32_t* edge_curve_nodes; /* (E,) */
  double* edge_ranges;       /* (E, 2) */
  uint8_t* edge_degenerate;  /* (E,) */
  int64_t coedge_capacity;
  int32_t* coedge_edges;      /* (CE,) */
  int8_t* coedge_senses;      /* (CE,) */
  int64_t* coedge_uv_offsets; /* (CE + 1,) */
  int64_t uv_point_capacity;
  double* coedge_uv_points; /* (U, 2) */
  int64_t loop_capacity;
  int32_t* loop_faces;          /* (L,) */
  int64_t* loop_coedge_offsets; /* (L + 1,) */
  uint8_t* loop_is_outer;       /* (L,) */
  int64_t face_capacity;
  int32_t* face_surface_nodes; /* (F,) */
  int8_t* face_orientations;   /* (F,) */
  int64_t* face_loop_offsets;  /* (F + 1,) */
  int64_t shell_capacity;
  int64_t* shell_face_offsets; /* (SH + 1,) */
  uint8_t* shell_is_closed;    /* (SH,) */
  int8_t* shell_volume_signs;  /* (SH,) */
  int64_t shell_face_capacity;
  int32_t* shell_faces;            /* (SF,) */
  int8_t* shell_face_orientations; /* (SF,) */
  int64_t solid_capacity;
  int64_t* solid_shell_offsets; /* (SO + 1,) */
  int64_t solid_shell_capacity;
  int32_t* solid_shells; /* (SS,) */
} phx_mc_brep_session_export_arrays;

PHX_MC_API int32_t phx_mc_brep_session_export_topology(
    const phx_mc_brep_session* session, const phx_mc_brep_session_export_arrays* arrays);

/* ------------------------------------------------ CAD Fast-Path Batch Kernels */

/* Per-coedge gap certification statuses for phx_mc_cad_certify_coedge_gaps_batch. */
#define PHX_MC_CAD_COEDGE_GAP_CERTIFIED 0
#define PHX_MC_CAD_COEDGE_GAP_EXCEEDED 1
#define PHX_MC_CAD_COEDGE_GAP_UNRESOLVED 2

/* Batch whole-domain interval coedge gap certification over a bound phx_mc_cad_model.
 * For each i in [0, count), certifies sup_{t in [t_lo[i], t_hi[i]]} ||C_i(t) - S_i(p_i(t))||
 * using outward-rounded interval jets and Bernstein convex hulls.
 * Outputs are bit-identical across parallelism = 1, 2, 4, 8, ... */
typedef struct phx_mc_cad_coedge_gap_batch_request {
  const phx_mc_cad_model* model;
  const double* coeff_lo;       /* optional: NULL -> exact model->node_reals */
  const double* coeff_hi;       /* optional: NULL -> exact model->node_reals */
  int64_t coeff_count;          /* 0 when coeff_lo/coeff_hi are NULL */
  int64_t count;                /* number of coedges */
  const int32_t* curve3d_nodes; /* (count,) 1->3 curve node indices */
  const int32_t* pcurve_nodes;  /* (count,) 1->2 p-curve node indices */
  const int32_t* surface_nodes; /* (count,) 2->3 surface node indices */
  const double* t_lo;           /* (count,) parameter lower endpoints */
  const double* t_hi;           /* (count,) parameter upper endpoints (>= t_lo) */
  const double* tolerances;     /* (count,) non-negative target tolerances */
  int32_t max_depth;            /* 0 -> default (10) */
  int32_t parallelism;          /* 0 or 1 -> serial; >1 -> parallel */
} phx_mc_cad_coedge_gap_batch_request;

PHX_MC_API int32_t
phx_mc_cad_certify_coedge_gaps_batch(const phx_mc_cad_coedge_gap_batch_request* request,
                                     int32_t* status_flags, double* gap_lo, double* gap_hi);

/* Batch evaluation of a single polynomial (weights == NULL) or rational NURBS
 * B-spline curve (parametric_dim == 1) or surface (parametric_dim == 2) of
 * arbitrary ambient dimension >= 1, with analytic 1st and optional 2nd derivatives.
 *
 * Curve layout (parametric_dim == 1):
 *   u_knots[num_u + u_degree + 1], control_points[num_u * ambient_dim],
 *   weights[num_u] (optional), params[point_count].
 *   Output rows are (point_count, ambient_dim); d1_v, d2_uv, d2_vv are unused.
 *
 * Surface layout (parametric_dim == 2):
 *   u_knots[num_u + u_degree + 1], v_knots[num_v + v_degree + 1],
 *   control_points[num_u * num_v * ambient_dim] (row-major: (i * num_v + j) * ambient_dim),
 *   weights[num_u * num_v] (optional), params[point_count * 2] ([u0, v0, ...]). */
typedef struct phx_mc_cad_bspline_eval_request {
  int32_t parametric_dim;       /* 1 = curve, 2 = surface */
  int32_t ambient_dim;          /* >= 1 */
  int32_t u_degree;             /* 0..31 */
  int32_t v_degree;             /* 0..31 (ignored when parametric_dim == 1) */
  int64_t num_u;                /* > u_degree */
  int64_t num_v;                /* > v_degree (ignored when parametric_dim == 1) */
  const double* u_knots;        /* (num_u + u_degree + 1,) nondecreasing */
  const double* v_knots;        /* (num_v + v_degree + 1,) when parametric_dim == 2 */
  const double* control_points; /* (num_u * [num_v] * ambient_dim,) */
  const double* weights;        /* optional: NULL -> polynomial */
  int64_t point_count;          /* number of parameter samples */
  const double* params;         /* (point_count * parametric_dim,) */
  int32_t max_order;            /* 0 = positions, 1 = +1st ders, 2 = +2nd ders */
  int32_t parallelism;          /* 0 or 1 -> serial; >1 -> parallel */
} phx_mc_cad_bspline_eval_request;

PHX_MC_API int32_t phx_mc_cad_eval_bspline_batch(const phx_mc_cad_bspline_eval_request* request,
                                                 double* positions, double* d1_u, double* d1_v,
                                                 double* d2_uu, double* d2_uv, double* d2_vv);

/* Batch closest-point parameter inversion for a polynomial or rational B-spline curve
 * over [t_lo, t_hi] using pre-evaluated multi-start sampling, damped analytic Newton
 * polish, and outward-rounded interval residual and derivative certification. */
typedef struct phx_mc_cad_bspline_invert_request {
  int32_t ambient_dim;          /* >= 1 */
  int32_t degree;               /* 0..31 */
  int64_t num_ctrl;             /* > degree */
  const double* knots;          /* (num_ctrl + degree + 1,) nondecreasing */
  const double* control_points; /* (num_ctrl * ambient_dim,) */
  const double* weights;        /* optional: NULL -> polynomial */
  double t_lo;                  /* finite lower domain bound within knot range */
  double t_hi;                  /* finite upper domain bound (>= t_lo) */
  int32_t sample_count;         /* 0 -> default max(65, 8 * num_ctrl + 1) */
  int32_t max_newton_iters;     /* 0 -> default 64 */
  int64_t target_count;         /* number of query points */
  const double* targets;        /* (target_count * ambient_dim,) */
  int32_t parallelism;          /* 0 or 1 -> serial; >1 -> parallel */
} phx_mc_cad_bspline_invert_request;

PHX_MC_API int32_t phx_mc_cad_invert_bspline_curve_batch(
    const phx_mc_cad_bspline_invert_request* request, double* out_params, double* out_distances,
    double* out_gap_upper, int32_t* out_certified);

/* Outward-rounded 2D Bernstein interval polynomial multiplication along axes (0, 1).
 * Inputs have shapes (pu1+1, pv1+1, a_channels) and (pu2+1, pv2+1, b_channels), with
 * channel broadcasting supported when a_channels == 1 or b_channels == 1.
 * Outputs have shape (pu1+pu2+1, pv1+pv2+1, max(a_channels, b_channels)). */
PHX_MC_API int32_t phx_mc_cad_iv_bernstein_mul_2d(int32_t pu1, int32_t pv1, int32_t a_channels,
                                                  const double* a_lo, const double* a_hi,
                                                  int32_t pu2, int32_t pv2, int32_t b_channels,
                                                  const double* b_lo, const double* b_hi,
                                                  double* out_lo, double* out_hi);

/* Whole-domain (or restricted subpatch) outward-rounded Bernstein lower bound on
 * inf_{(u,v)} ||S_u x S_v||_2 for a 3D polynomial or rational B-spline surface patch,
 * with optional outward-rounded 3D position AABB enclosure. */
typedef struct phx_mc_cad_bernstein_jacobian_request {
  int32_t u_degree;             /* 1..31 */
  int32_t v_degree;             /* 1..31 */
  int64_t num_u;                /* > u_degree */
  int64_t num_v;                /* > v_degree */
  const double* u_knots;        /* (num_u + u_degree + 1,) nondecreasing */
  const double* v_knots;        /* (num_v + v_degree + 1,) nondecreasing */
  const double* control_points; /* (num_u * num_v * 3,) row-major */
  const double* weights;        /* optional: NULL -> polynomial */
  int32_t restrict_domain;      /* 0 -> full knot domain, 1 -> [u_lo, u_hi] x [v_lo, v_hi] */
  double u_lo;
  double u_hi;
  double v_lo;
  double v_hi;
  int32_t max_splits_per_span; /* 0 -> default 16 */
  int32_t parallelism;         /* 0 or 1 -> serial; >1 -> parallel */
} phx_mc_cad_bernstein_jacobian_request;

PHX_MC_API int32_t phx_mc_cad_certify_bernstein_jacobian_lb(
    const phx_mc_cad_bernstein_jacobian_request* request, double* out_jacobian_lb,
    double* out_aabb_lo, double* out_aabb_hi);

#ifdef __cplusplus
}
#endif

#endif /* PHX_CADCORE_H */
