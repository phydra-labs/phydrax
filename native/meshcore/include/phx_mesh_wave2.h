/*
 * Copyright © 2026 PHYDRA, Inc. All rights reserved.
 *
 * Wave 2A-4 (Layer 2 phx_meshcore) plain C ABI:
 *   1. Anisotropic 2D metric adaptation, UV pullback, and mixed template closure.
 *   2. Extended prism/hexahedral boundary layers (quad walls, open rims, split
 *      ridge fans/corners, obstacles, local termination, periodic walls).
 *   3. Extended overset assembly for 2D (triangle/quad) and 3D polyhedral parts.
 *   4. Batched simplex level-set clipping, multi-body AMR cut-complex extraction,
 *      trimmed IGA UV clipping/classification, exact tet-box halfspace clipping,
 *      and convex fracture halfspace/coplanar interface extraction.
 *   5. Batched curved-cell polynomial inverse locator with explicit UNRESOLVED.
 *   6. Adaptive implicit octree subdivision, edge bisection, cell contouring,
 *      exact Newell ear-clipping, and triangle-orientation certification.
 *
 * All array inputs are C-contiguous. Functions returning int32_t report call
 * status from phx_mc_status. No C++ exception crosses the ABI.
 */
#ifndef PHX_MESH_WAVE2_H
#define PHX_MESH_WAVE2_H

#include "phx_geom_base.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ==========================================================================
 * 1. Anisotropic 2D Metric Adaptation, Surface Pullback & Mixed Closure
 * ========================================================================== */

/* Deterministic 2D Riemannian edge lengths for (count) edges.
 * points: (vertex_count, 2); metrics: (vertex_count, 4) row-major 2x2 SPD;
 * edges: (edge_count, 2) int64 vertex indices; out_lengths: (edge_count,). */
PHX_MC_API int32_t phx_mc_metric2d_edge_lengths(int64_t vertex_count, const double* points,
                                                const double* metrics, int64_t edge_count,
                                                const int64_t* edges, double* out_lengths);

/* Deterministic 2x2 SPD Log-Euclidean mean exp(sum_k w_k log M_k) for `count`
 * rows of `width` samples. Exact constant-preserving: equal tensors return the
 * first tensor unchanged.
 * tensors: (count, width, 4); weights: (count, width); out_metrics: (count, 4). */
PHX_MC_API int32_t phx_mc_metric2d_log_euclidean_mean(int64_t count, int64_t width,
                                                      const double* tensors, const double* weights,
                                                      double* out_metrics);

/* Batched 2D UV pullback J^T M J symmetrized as 0.5*(A + A^T) for `count` points.
 * jacobians: (count, 3, 2) row-major; physical_metrics: (count, 3, 3) row-major;
 * out_pullback: (count, 4) row-major 2x2; out_spd_valid: optional (count,) uint8
 * (1 iff symmetric positive definite within binary64 tolerance, else 0). */
PHX_MC_API int32_t phx_mc_metric2d_pullback(int64_t count, const double* jacobians,
                                            const double* physical_metrics, double* out_pullback,
                                            uint8_t* out_spd_valid);

/* Batched 2D metric triangle quality 4*sqrt(3)*A / sum(l^2) (Heron on sorted
 * edge lengths). edge_lengths: (count, 3); out_quality: (count,). */
PHX_MC_API int32_t phx_mc_metric2d_triangle_quality(int64_t count, const double* edge_lengths,
                                                    double* out_quality);

/* Batched exact 2D point-in-triangle location using orient2d_filtered + grid bins.
 * source_points: (source_vertex_count, 2); source_cells: (source_cell_count, 3);
 * source_cell_ids: (source_cell_count,) tie-break ascending IDs;
 * query_points: (query_count, 2); tolerance: >= 0 box padding.
 * Outputs (each length query_count): out_cells (-1 if not found),
 * out_weights (query_count, 3) normalized convex barycentric weights,
 * out_located (uint8 1/0). */
PHX_MC_API int32_t phx_mc_metric2d_locate(int64_t source_vertex_count, const double* source_points,
                                          int64_t source_cell_count, const int64_t* source_cells,
                                          const int64_t* source_cell_ids, int64_t query_count,
                                          const double* query_points, double tolerance,
                                          int64_t* out_cells, double* out_weights,
                                          uint8_t* out_located);

/* Physical-angle edge-flip improvement pass on a chart triangulation (for
 * native surface meshing). Flips interior edges whose quad is strictly convex
 * in UV (checked via orient2d_filtered) and where the alternate diagonal raises
 * min(angle_0, angle_1) by more than angle_gain_degrees while current min <
 * minimum_angle_degrees.
 * uv_points: (vertex_count, 2); physical_points: (vertex_count, 3);
 * triangles: in/out (tri_count, 3) int64; protected_edges: optional (prot_count, 2)
 * undirected sorted vertex pairs; cell_roots: optional (tri_count,) int64 root IDs
 * (edges between different roots are not flipped); locked_vertices: optional
 * (vertex_count,) uint8 (1 locks incident cells from flipping, e.g. pole copies).
 * out_flips: optional scalar total flips applied. */
PHX_MC_API int32_t phx_mc_surface_physical_angle_flips(
    int64_t vertex_count, const double* uv_points, const double* physical_points, int64_t tri_count,
    int64_t* triangles, int64_t protected_edge_count, const int64_t* protected_edges,
    const int64_t* cell_roots, const uint8_t* locked_vertices, double minimum_angle_degrees,
    double angle_gain_degrees, int64_t* out_flips);

/* Full 2D anisotropic local-reconnection metric adaptation request & result.
 * Supports full 2x2 SPD tensors, multi-class cell/edge domains, protected edges,
 * fixed vertices, and optional periodic vertex orbit coupling.
 * Every new/modified triangle is certified positive by exact orient2d_filtered. */
typedef struct phx_mc_metric_adapt2d_request {
  int64_t vertex_count;
  const double* points;          /* (vertex_count, 2) */
  const double* metrics;         /* (vertex_count, 4) row-major 2x2 SPD */
  const int64_t* vertex_ids;     /* (vertex_count,) */
  const uint8_t* fixed_vertices; /* (vertex_count,) */
  int64_t cell_count;
  const int64_t* cells;        /* (cell_count, 3) */
  const int64_t* cell_ids;     /* (cell_count,) */
  const int64_t* cell_classes; /* (cell_count,) */
  int64_t edge_count;
  const int64_t* edges;           /* (edge_count, 2) */
  const int64_t* edge_classes;    /* (edge_count,) */
  const uint8_t* protected_edges; /* (edge_count,) */
  /* Optional periodic vertex orbit IDs (length vertex_count) or NULL. */
  const int64_t* orbit_keys;
  int64_t next_vertex_id;
  int64_t next_cell_id;
  int32_t topology_operations; /* 0 or 1 */
  int32_t relocation;          /* 0 or 1 */
  int32_t max_passes;          /* >= 1 (0 -> default 64) */
  double lower_length;         /* default 1/sqrt(2) */
  double upper_length;         /* default sqrt(2) */
} phx_mc_metric_adapt2d_request;

typedef struct phx_mc_metric_adapt2d_result {
  /* Capacities on input; actual sizes written on output. */
  int64_t vertex_capacity;
  int64_t cell_capacity;
  int64_t stencil_capacity;
  int64_t ancestry_capacity;
  int64_t vertex_count;
  int64_t cell_count;
  int64_t stencil_entry_count;
  int64_t ancestry_entry_count;
  double* points;               /* (vertex_capacity, 2) */
  double* metrics;              /* (vertex_capacity, 4) */
  int64_t* vertex_ids;          /* (vertex_capacity,) */
  int64_t* stencil_offsets;     /* (vertex_capacity + 1,) */
  int64_t* stencil_source_rows; /* (stencil_capacity,) */
  double* stencil_weights;      /* (stencil_capacity,) */
  int64_t* cells;               /* (cell_capacity, 3) */
  int64_t* cell_ids;            /* (cell_capacity,) */
  int64_t* cell_classes;        /* (cell_capacity,) */
  int32_t* cell_lineage_ranks;  /* (cell_capacity,) 0..4 */
  int64_t* ancestry_offsets;    /* (cell_capacity + 1,) */
  int64_t* ancestry_source_ids; /* (ancestry_capacity,) */
  /* Evidence counters and unit-mesh measurements:
   * counts[0..7]: passes, splits, collapses, flips, relocations,
   *   rejected_uncertain, rejected_invalid, measured_edges
   * counts[8..10]: out_of_range_edges, converged (0/1), stalled (0/1)
   * measures[0..3]: min_len, max_len, unit_fraction, min_quality. */
  int64_t counts[11];
  double measures[4];
} phx_mc_metric_adapt2d_result;

/* Two-call protocol supported: when result->points == NULL, runs adaptation
 * and populates required vertex_count / cell_count / stencil_entry_count /
 * ancestry_entry_count, counts, and measures, or returns PHX_MC_OK directly if
 * buffers fit; if buffers are non-null and too small, returns
 * PHX_MC_CAPACITY_EXCEEDED with required counts filled. */
PHX_MC_API int32_t phx_mc_metric2d_adapt(const phx_mc_metric_adapt2d_request* request,
                                         phx_mc_metric_adapt2d_result* result);

/* Arc-consistency + branch-and-bound template closure solver for mixed volume
 * adaptation (_mixed_adaptation.py::_close_templates).
 * Each cell i has a domain of discrete candidate template indices
 * domain_values[domain_offsets[i]..domain_offsets[i+1]).
 * Each interface e connects (iface_left[e], iface_right[e]).
 * For each interface e and candidate index slot s on left (or right),
 * left_sig_ids[left_sig_offsets[e] + s] and right_sig_ids[right_sig_offsets[e] + s]
 * carry exact canonical integer signature IDs matching the transported face traces.
 * cell_ids: (cell_count,) stable tie-break cell IDs.
 * identity_mask: (cell_count,) uint8 whether candidate slot 0 is identity (index == 0).
 * Outputs: out_chosen_slots (cell_count,) chosen local slot index per cell,
 * out_steps: number of propagation/branch steps.
 * Returns PHX_MC_OK if closed, PHX_MC_UNRESOLVED if no assignment exists. */
PHX_MC_API int32_t phx_mc_mixed_close_templates(
    int64_t cell_count, const int64_t* cell_ids, const int64_t* domain_offsets,
    const int32_t* domain_is_identity, int64_t interface_count, const int64_t* iface_left,
    const int64_t* iface_right, const int64_t* left_sig_offsets, const int64_t* left_sig_ids,
    const int64_t* right_sig_offsets, const int64_t* right_sig_ids, int32_t* out_chosen_slots,
    int64_t* out_steps);

/* ==========================================================================
 * 2. Extended Prism & Hexahedral Boundary Layers
 * ========================================================================== */

enum phx_mc_prism_collision_policy {
  PHX_MC_PRISM_COLLISION_FAIL = 0,
  PHX_MC_PRISM_COLLISION_REDUCE_THICKNESS = 1,
  PHX_MC_PRISM_COLLISION_TERMINATE_LOCALLY = 2
};

enum phx_mc_prism_corner_policy { PHX_MC_PRISM_CORNER_SMOOTH = 0, PHX_MC_PRISM_CORNER_SPLIT = 1 };

/* Extended boundary layer request supporting mixed tri/quad walls, open rims,
 * non-grown side faces, split ridge fans/corners, obstacle triangles, local
 * termination, thickness reduction, and periodic vertex orbits. */
typedef struct phx_mc_prism_layers_ext_request {
  int64_t vertex_count;
  const double* vertices; /* (vertex_count, 3) */
  int64_t face_count;
  const int32_t* faces;      /* (face_count, 4); triangles have faces[4*f+3] = -1 */
  const uint8_t* face_arity; /* (face_count,) 3 or 4 */
  const uint8_t* face_grow;  /* (face_count,) 1 = grown wall, 0 = non-grown rim/side */
  int32_t layer_count;
  const double* heights;        /* (layer_count,) strictly increasing positive heights */
  double feature_angle_degrees; /* (0, 180) */
  double minimum_scale;         /* (0, 1] */
  double reduction_factor;      /* (0, 1), default 0.8 if <= 0 */
  int32_t smoothing_iterations; /* >= 0 */
  int32_t collision_policy;     /* phx_mc_prism_collision_policy */
  int32_t corner_policy;        /* phx_mc_prism_corner_policy */
  int32_t prove;                /* 0 or 1 */
  /* Optional obstacle mesh (obstacle_tri_count == 0 disables). */
  int64_t obstacle_vertex_count;
  const double* obstacle_vertices; /* (obstacle_vertex_count, 3) */
  int64_t obstacle_tri_count;
  const int32_t* obstacle_triangles; /* (obstacle_tri_count, 3) */
  /* Optional periodic vertex representative orbits (length vertex_count) or NULL. */
  const int32_t* vertex_orbits;
  /* Optional explicit column directions (vertex_count, 3) overriding internal fit, or NULL. */
  const double* column_directions;
  /* Optional source frames per face corner (4*face_count, 3) and (4*face_count, 6), or NULL. */
  const double* source_normals;
  const double* source_shape_operators;
} phx_mc_prism_layers_ext_request;

typedef struct phx_mc_prism_layers_ext_result {
  /* Preallocated outputs for single-column-per-vertex growth (and split-column
   * capacity when corner_policy == SPLIT):
   * column_count is filled with actual columns (== vertex_count when SMOOTH,
   * >= vertex_count when SPLIT). Two-call supported when points == NULL. */
  int64_t column_capacity;
  int64_t column_count;
  double* points;         /* ((layer_count + 1) * column_capacity, 3) */
  int32_t* column_vertex; /* (column_capacity,) source wall vertex per column */
  double* displacement;   /* (column_capacity, 3) full-thickness displacement */
  double* scale;          /* (column_capacity,) final thickness scale in [min_scale, 1] */
  int32_t* active_layers; /* (column_capacity,) final active layer count in [0, layer_count] */
  uint8_t* vertex_kind;   /* (column_capacity,) 0 smooth, 1 ridge, 2 corner, 3 rim */
  double* stats;          /* (21,) same slot meanings as phx_mc_prism_layers */
} phx_mc_prism_layers_ext_result;

PHX_MC_API int32_t phx_mc_prism_layers_extended(const phx_mc_prism_layers_ext_request* request,
                                                phx_mc_prism_layers_ext_result* result);

/* Fast exact BVH-accelerated collision & side-sheet contact certification for
 * general advancing-front boundary layer cells (_boundary_layer.py::_certify_cells).
 * Tests all pairs (first < second) with first in [0, new_tri_count) and second
 * in [0, total_tri_count) whose closed AABBs overlap using exact intersect_triangles.
 * For pairs where second has side_mask[second] == 1 (rim sliding sheet), contact
 * that does not strictly straddle the side triangle plane (exact orient3d) is
 * permitted as sliding contact rather than penetration.
 * warped_mask[first] == 1 && second >= fixed_start skips the diagonal proxy test.
 * Outputs: out_tri_bad (new_tri_count,) uint8 (1 if colliding or uncertain),
 * out_hit_count: number of certain colliding pairs. */
PHX_MC_API int32_t phx_mc_prism_certify_tri_collisions(
    int64_t point_count, const double* points, int64_t new_tri_count, int64_t total_tri_count,
    int64_t fixed_start, const int32_t* triangles, const uint8_t* warped_mask,
    const uint8_t* side_mask, int32_t parallelism, uint8_t* out_tri_bad, int64_t* out_hit_count);

/* ==========================================================================
 * 3. Extended Overset Assembly (2D & 3D Polyhedral)
 * ========================================================================== */

/* 2D overset assembly for P1 triangles and Q1 quadrilaterals across parts.
 * vertices: (V, 2); cells: (C, 4) with -1 in slot 3 for triangles;
 * edges: (E, 2) exterior boundary segments; edge_roles: (E) 0 other, 1 wall, 2 boundary.
 * Output layout mirrors phx_mc_overset_result with donor_reference (V, 2). */
typedef struct phx_mc_overset_2d_parts {
  int32_t part_count;
  const int64_t* vertex_offsets; /* (part_count + 1,) */
  const double* vertices;        /* (V, 2) */
  const int64_t* cell_offsets;   /* (part_count + 1,) */
  const int32_t* cells;          /* (C, 4); triangles have -1 in slot 3 */
  const int64_t* cell_ids;       /* (C,) */
  const uint8_t* cell_excluded;  /* (C,) */
  const int64_t* edge_offsets;   /* (part_count + 1,) */
  const int32_t* edges;          /* (E, 2) */
  const uint8_t* edge_roles;     /* (E,) 0 other, 1 wall, 2 receptor boundary */
  const int32_t* priorities;     /* (part_count,) */
  const int32_t* name_ranks;     /* (part_count,) */
  int32_t fringe_layers;
  int32_t donor_priority; /* 0 finest donor, 1 part priority */
  int32_t fringe_donors;  /* 0 or 1 */
  int32_t prove;          /* 0 or 1 */
} phx_mc_overset_2d_parts;

typedef struct phx_mc_overset_2d_result {
  int8_t* vertex_status;       /* (V,) */
  int32_t* fringe_layer;       /* (V,) */
  uint8_t* wall_contact;       /* (V,) */
  uint8_t* protected_conflict; /* (V,) */
  int8_t* cell_status;         /* (C,) */
  uint8_t* ambiguous;          /* (C,) */
  int32_t* donor_status;       /* (V,) */
  int64_t* donor_cell;         /* (V,) */
  double* donor_reference;     /* (V, 2) */
  double* donor_residual;      /* (V,) */
  double* donor_measure;       /* (V,) */
  int32_t* candidate_parts;    /* (V,) */
  double* stats;               /* (16,) */
} phx_mc_overset_2d_result;

PHX_MC_API int32_t phx_mc_overset_assemble_2d(const phx_mc_overset_2d_parts* parts,
                                              const phx_mc_overset_2d_result* result);

/* 3D overset assembly for general polyhedral parts.
 * Each cell c owns faces cell_faces[cell_face_offsets[c]..cell_face_offsets[c+1])
 * with outward orientation flag cell_face_orient (1 = face winding outward from c,
 * 0 = inward). Each face f owns polygon vertices
 * face_vertices[face_vertex_offsets[f]..face_vertex_offsets[f+1]).
 * Exterior wall/receptor faces are given in ext_face_indices with ext_face_roles.
 * donor_reference receives the physical point (or cell centroid offset) as (V, 3). */
typedef struct phx_mc_overset_poly_parts {
  int32_t part_count;
  const int64_t* vertex_offsets;    /* (part_count + 1,) */
  const double* vertices;           /* (V, 3) */
  const int64_t* cell_offsets;      /* (part_count + 1,) */
  const int64_t* cell_ids;          /* (C,) */
  const uint8_t* cell_excluded;     /* (C,) */
  const int64_t* cell_face_offsets; /* (C + 1,) */
  const int32_t* cell_faces;        /* (CF,) global face indices */
  const uint8_t* cell_face_orient;  /* (CF,) 1 outward, 0 reversed */
  int64_t total_face_count;
  const int64_t* face_vertex_offsets; /* (F_total + 1,) */
  const int32_t* face_vertices;       /* (FV,) global vertex indices */
  const int64_t* ext_face_offsets;    /* (part_count + 1,) */
  const int32_t* ext_face_indices;    /* (E_ext,) global face indices */
  const uint8_t* ext_face_roles;      /* (E_ext,) 0 other, 1 wall, 2 receptor boundary */
  const int32_t* priorities;          /* (part_count,) */
  const int32_t* name_ranks;          /* (part_count,) */
  int32_t fringe_layers;
  int32_t donor_priority; /* 0 finest donor, 1 part priority */
  int32_t fringe_donors;  /* 0 or 1 */
  int32_t prove;          /* 0 or 1 */
} phx_mc_overset_poly_parts;

typedef struct phx_mc_overset_poly_result {
  int8_t* vertex_status;       /* (V,) */
  int32_t* fringe_layer;       /* (V,) */
  uint8_t* wall_contact;       /* (V,) */
  uint8_t* protected_conflict; /* (V,) */
  int8_t* cell_status;         /* (C,) */
  uint8_t* ambiguous;          /* (C,) */
  int32_t* donor_status;       /* (V,) */
  int64_t* donor_cell;         /* (V,) */
  double* donor_reference;     /* (V, 3) */
  double* donor_residual;      /* (V,) */
  double* donor_measure;       /* (V,) */
  int32_t* candidate_parts;    /* (V,) */
  double* stats;               /* (16,) */
} phx_mc_overset_poly_result;

PHX_MC_API int32_t phx_mc_overset_assemble_polyhedral(const phx_mc_overset_poly_parts* parts,
                                                      const phx_mc_overset_poly_result* result);

/* ==========================================================================
 * 4. Cut-Cell, Simplex, AMR, IGA, Hex-Cut & Fracture Clipping
 * ========================================================================== */

/* 4a. Batched 2D/3D simplex level-set clipping onto phi > 0.
 * dim: 2 or 3.
 * ref_verts / phys_verts: (count, dim + 1, dim); phi: (count, dim + 1).
 * Max output per input simplex:
 *   dim == 2: at most 2 volume triangles (2*3*2 doubles) and 1 surface segment (1*2*2 doubles).
 *   dim == 3: at most 3 volume tets (3*4*3 doubles) and 2 surface triangles (2*3*3 doubles).
 * Outputs are fixed-stride per input simplex:
 *   out_vol_counts: (count,) int32 in [0..max_vol]
 *   out_surf_counts: (count,) int32 in [0..max_surf]
 *   out_fully_inside: (count,) uint8 (1/0)
 *   out_vol_simplices: (count, max_vol, dim + 1, dim)
 *   out_surf_simplices: (count, max_surf, dim, dim)
 *   out_surf_normals: (count, max_surf, dim)
 *   out_volumes: (count,); out_surface_areas: (count,)
 *   out_item_status: (count,) int32 (PHX_MC_OK, PHX_MC_DEGENERATE_INPUT,
 *     PHX_MC_INVALID_INPUT for ambiguous all-zero or vanishing gradient). */
PHX_MC_API int32_t phx_mc_clip_simplices_batch(int32_t dim, int64_t count, const double* ref_verts,
                                               const double* phys_verts, const double* phi,
                                               double predicate_tolerance, int32_t* out_vol_counts,
                                               int32_t* out_surf_counts, uint8_t* out_fully_inside,
                                               double* out_vol_simplices,
                                               double* out_surf_simplices, double* out_surf_normals,
                                               double* out_volumes, double* out_surface_areas,
                                               int32_t* out_item_status);

/* 4b. Multi-body AMR 2D & 3D Freudenthal cut-complex per-leaf-cell extraction
 * with union-find connected components, canonical vertex keying, and shell
 * edge/face extraction.
 * Given one leaf cell's (divisions + 1)^dim sample grid:
 *   cell_coord[dim], divisions, finest_level, subdivision
 *   lower[dim], upper[dim], tolerance
 *   references: ((divisions+1)^dim, dim)
 *   physical: ((divisions+1)^dim, dim)
 *   phi: ((divisions+1)^dim,)
 *   body_tags: ((divisions+1)^dim,) int32
 * Vertex encoding: each output vertex is either a grid vertex (v_kind = 0,
 * v_key = (gx, gy, [gz], 0, 0, 0), v_frac = 0) or an edge cut vertex (v_kind = 1,
 * v_key = (gx0, gy0, [gz0], gx1, gy1, [gz1]) with lex-ordered endpoints, v_frac
 * = canonical edge fraction).
 * Two-call protocol: when out_vertex_points == NULL, computes and fills all
 * counts (component_count, vertex_count, boundary_count, simplex_count) and
 * returns PHX_MC_OK (or error status if degenerate/nonmanifold/multi-body tag). */
typedef struct phx_mc_amr_cut_cell_output {
  int64_t component_capacity;
  int64_t vertex_capacity;
  int64_t face_capacity;
  int64_t face_vertex_capacity;
  int64_t simplex_capacity;
  int64_t component_count;
  int64_t vertex_count;
  int64_t face_count;
  int64_t face_vertex_count;
  int64_t simplex_count;
  double full_measure;
  double fluid_measure;
  /* Per-vertex arrays (length vertex_capacity): */
  uint8_t* vertex_is_cut;    /* 0 = grid vertex, 1 = edge intersection */
  int64_t* vertex_grid_keys; /* (vertex_capacity, 6): (g0[0..2], g1[0..2]) */
  double* vertex_edge_frac;  /* (vertex_capacity,) rounded canonical fraction */
  double* vertex_points;     /* (vertex_capacity, dim) */
  double* vertex_references; /* (vertex_capacity, dim) */
  int32_t* vertex_body_tags; /* (vertex_capacity,) */
  /* Per-component arrays (length component_capacity): */
  double* comp_measures;         /* (component_capacity,) area (2D) or volume (3D) */
  double* comp_centroids;        /* (component_capacity, dim) */
  int64_t* comp_face_offsets;    /* (component_capacity + 1,) into shell faces/edges */
  int64_t* comp_simplex_offsets; /* (component_capacity + 1,) into simplices */
  /* Per-shell-face (3D) or per-shell-edge (2D) arrays (length face_capacity): */
  int64_t* face_vertex_offsets; /* (face_capacity + 1,) into face_vertices */
  int32_t* face_vertices;       /* (face_vertex_capacity,) local vertex indices */
  int32_t* face_kinds;          /* (face_capacity,) 0 internal, 1 physical, 2 embedded */
  int32_t* face_axes;           /* (face_capacity,) -1 or 0..dim-1 */
  int32_t* face_sides;          /* (face_capacity,) -1 or 0/1 */
  int32_t* face_body_tags;      /* (face_capacity,) -1 or tag */
  /* Per-component triangulation (2D: (simplex_capacity, 3, 2)) or
   * tetrahedralization (3D: (simplex_capacity, 4, 3)) physical coordinates: */
  double* simplex_points;
} phx_mc_amr_cut_cell_output;

PHX_MC_API int32_t phx_mc_amr_cut_cell_2d(const int64_t* cell_coord, int64_t divisions,
                                          const double* lower, const double* upper,
                                          double tolerance, const double* references,
                                          const double* physical, const double* phi,
                                          const int32_t* body_tags,
                                          phx_mc_amr_cut_cell_output* output);

PHX_MC_API int32_t phx_mc_amr_cut_cell_3d(const int64_t* cell_coord, int64_t divisions,
                                          const double* lower, const double* upper,
                                          double tolerance, const double* references,
                                          const double* physical, const double* phi,
                                          const int32_t* body_tags,
                                          phx_mc_amr_cut_cell_output* output);

/* 4c. Trimmed IGA exact 2D predicate classification & UV polygon/box clipping.
 * Uses exact Shewchuk orient2d_filtered + exact adaptive expansion determinant
 * (replacing platform-dependent np.longdouble).
 * phx_mc_iga_uv_classify_polygon: +1 inside, 0 boundary, -1 outside. */
PHX_MC_API int32_t phx_mc_iga_uv_classify_polygon(int64_t poly_vertex_count,
                                                  const double* poly_vertices, int64_t point_count,
                                                  const double* points, double tolerance,
                                                  int8_t* out_labels);

/* Check whether a closed polygon loop is simple (no non-adjacent edge crossings)
 * or whether any edge of loop A intersects any edge of loop B.
 * When loop_b_count == 0, checks self-intersection of loop A; otherwise checks
 * pairwise intersection between loop A and loop B.
 * An out-of-domain coordinate causes PHX_MC_RANGE_ERROR, as for classification.
 * out_intersects: 1 if intersection found, 0 otherwise. */
PHX_MC_API int32_t phx_mc_iga_uv_loops_intersect(int64_t loop_a_count, const double* loop_a,
                                                 int64_t loop_b_count, const double* loop_b,
                                                 double tolerance, uint8_t* out_intersects);

/* Batched Sutherland-Hodgman polygon-against-box clipping for `box_count` boxes
 * against `loop_count` loops (CSR loop_offsets, loop_vertices).
 * Pair index p = box_idx * loop_count + loop_idx.
 * Two-call protocol: when out_vertices == NULL, fills *out_total_vertices and
 * out_poly_offsets (length box_count * loop_count + 1). */
PHX_MC_API int32_t phx_mc_iga_uv_clip_polygons_box(int64_t loop_count, const int64_t* loop_offsets,
                                                   const double* loop_vertices, int64_t box_count,
                                                   const double* box_bounds,
                                                   int64_t out_vertex_capacity,
                                                   int64_t* out_poly_offsets, double* out_vertices,
                                                   int64_t* out_total_vertices);

/* 4d. Exact tetrahedron-against-halfspaces rational polytope clipping (for
 * _hex_cut_generation.py, replacing C(10,3)=120 Python Fraction solves).
 * Inputs: 4 exact tetrahedron vertices and 6 (or general `plane_count`) halfspaces
 * `dot(normal, x) <= rhs` given as exact integer fractions num/den (int64_t).
 * More generally, takes `plane_count` (typically 10: 4 tet planes + 6 box planes)
 * planes with exact integer numerators and denominators (int64_t):
 *   plane_nx_num/den, plane_ny_num/den, plane_nz_num/den, plane_rhs_num/den.
 * Uses exact arbitrary-precision signed integer arithmetic (exact GCD-reduced
 * rationals) with a 4096-bit cap; returns PHX_MC_RANGE_ERROR if exceeded.
 * Outputs exact clipped vertices as decimal/hex or exact int64/limb buffers:
 * each vertex coordinate is encoded as an exact signed byte string or binary64
 * plus exact numerator/denominator multi-limb two's-complement int64/uint8 words.
 * For ergonomic zero-copy marshaling to Python Fraction:
 *   each rational coordinate is written as little-endian two's-complement
 *   `word_limbs` * 8 bytes (numerator, positive denominator).
 *   out_active_masks[v]: uint64_t bitmask of planes where dot(n, x) == rhs exactly.
 *   out_face_planes[f]: plane index of face f; out_face_offsets/out_face_vertices:
 *   CCW vertex loops around each non-degenerate face.
 * Two-call protocol: when out_coord_num == NULL, computes the exact clipped
 * polytope and returns required counts (vertex_count, face_count, face_vertex_count,
 * word_limbs) in `out`. */
typedef struct phx_mc_exact_plane_clip_output {
  int64_t vertex_capacity;
  int64_t face_capacity;
  int64_t face_vertex_capacity;
  int32_t word_limbs; /* caller chosen or returned minimum limbs (4, 8, 16, 32, 64) */
  int64_t vertex_count;
  int64_t face_count;
  int64_t face_vertex_count;
  uint8_t* coord_num;          /* (vertex_capacity, 3, 8 * word_limbs) signed LE */
  uint8_t* coord_den;          /* (vertex_capacity, 3, 8 * word_limbs) positive LE */
  double* coord_f64;           /* (vertex_capacity, 3) rounded binary64 */
  uint64_t* active_plane_mask; /* (vertex_capacity,) bit p set iff plane p active */
  int32_t* face_plane_index;   /* (face_capacity,) index in [0, plane_count) */
  int64_t* face_offsets;       /* (face_capacity + 1,) */
  int32_t* face_vertices;      /* (face_vertex_capacity,) */
} phx_mc_exact_plane_clip_output;

PHX_MC_API int32_t phx_mc_clip_tet_halfspaces_exact(
    const uint8_t* tet_num, const uint8_t* tet_den, int32_t input_word_limbs, int32_t plane_count,
    const uint8_t* plane_normal_num, const uint8_t* plane_normal_den, const uint8_t* plane_rhs_num,
    const uint8_t* plane_rhs_den, phx_mc_exact_plane_clip_output* output);

/* 4e. Convex fracture half-space clipping & exact 2D coplanar interface extraction
 * (for particle/_fracture_authoring.py).
 * Clip one convex cell (vertices, face CSR, face normals) by dot(normal, x) <= offset.
 * Two-call protocol: when out_vertices == NULL, fills counts.
 * If clipped empty, out_face_count == 0 and returns PHX_MC_OK. */
PHX_MC_API int32_t phx_mc_fracture_clip_cell_plane(
    int64_t vertex_count, const double* vertices, int64_t face_count, const int64_t* face_offsets,
    const int32_t* face_vertices, const double* face_normals, const double* plane_normal,
    double plane_offset, double plane_tol, int64_t out_vertex_capacity, int64_t out_face_capacity,
    int64_t out_fv_capacity, int64_t* out_vertex_count, int64_t* out_face_count,
    int64_t* out_fv_count, double* out_vertices, int64_t* out_face_offsets,
    int32_t* out_face_vertices, double* out_face_normals);

/* Batched Voronoi cell clipping: clips a convex shell cell against all site
 * bisectors for `site_count` isotropic sites (site_count, 3) and drops cells
 * with volume <= min_volume. Outputs all surviving cells packed in CSR.
 * Two-call protocol: when out_vertices == NULL, fills total counts. */
typedef struct phx_mc_fracture_voronoi_output {
  int64_t cell_capacity;
  int64_t vertex_capacity;
  int64_t face_capacity;
  int64_t fv_capacity;
  int64_t cell_count;
  int64_t vertex_count;
  int64_t face_count;
  int64_t fv_count;
  int64_t* cell_vertex_offsets; /* (cell_capacity + 1,) */
  int64_t* cell_face_offsets;   /* (cell_capacity + 1,) */
  double* vertices;             /* (vertex_capacity, 3) */
  int64_t* face_vertex_offsets; /* (face_capacity + 1,) */
  int32_t* face_vertices;       /* (fv_capacity,) cell-local vertex indices */
  double* face_normals;         /* (face_capacity, 3) */
} phx_mc_fracture_voronoi_output;

PHX_MC_API int32_t phx_mc_fracture_clip_voronoi_cells(
    int64_t shell_vertex_count, const double* shell_vertices, int64_t shell_face_count,
    const int64_t* shell_face_offsets, const int32_t* shell_face_vertices,
    const double* shell_face_normals, int64_t site_count, const double* sites, double plane_tol,
    double min_volume, phx_mc_fracture_voronoi_output* output);

/* Exact coplanar opposing face overlap extraction across `cell_count` convex cells.
 * Uses AABB broad-phase + exact 2D rational Sutherland-Hodgman polygon intersection
 * + exact rational area and centroid computation matching _extract_coplanar_interfaces.
 * Two-call protocol: when out_left == NULL, fills *out_bond_count. */
PHX_MC_API int32_t phx_mc_fracture_coplanar_interfaces(
    int64_t cell_count, const int64_t* cell_vertex_offsets, const double* vertices,
    const int64_t* cell_face_offsets, const int64_t* face_vertex_offsets,
    const int32_t* face_vertices, const double* face_normals, const double* centroids,
    double normal_tol, double plane_tol, double area_tol, int64_t out_bond_capacity,
    int64_t* out_bond_count, int32_t* out_left, int32_t* out_right, double* out_areas,
    double* out_normals, double* out_centroids);

/* ==========================================================================
 * 5. Batched Curved-Cell Polynomial Inverse Locator
 * ========================================================================== */

enum phx_mc_mapped_cell_kind {
  PHX_MC_MAPPED_SIMPLEX = 0,
  PHX_MC_MAPPED_BOX = 1,
  PHX_MC_MAPPED_PRISM = 2,
  PHX_MC_MAPPED_PYRAMID = 3
};

enum phx_mc_mapped_pair_status {
  PHX_MC_MAPPED_EXCLUDED = 0,  /* certified no root in reference margin */
  PHX_MC_MAPPED_ISOLATED = 1,  /* certified unique isolated root */
  PHX_MC_MAPPED_AMBIGUOUS = 2, /* multiple distinct certified isolated roots */
  PHX_MC_MAPPED_UNRESOLVED = 3 /* numerical limit / singular / rootless witness needed */
};

/* Batched BVH candidate collection + directed-interval Krawczyk inverse location
 * for polynomial curved cells (1 <= ref_dim <= ambient_dim <= 3).
 * Cell polynomial maps are packed as monomials:
 *   For cell c in [0, cell_count) and ambient axis a in [0, ambient_dim),
 *   slot s = c * ambient_dim + a owns terms [term_offsets[s], term_offsets[s+1])
 *   with exponents term_exponents[t * ref_dim + d] (nonnegative int32) and
 *   coefficients term_coeffs[t] (binary64).
 *   Optional cell_poly_valid[c] == 0 marks a non-polynomial (e.g. rational) cell,
 *   which immediately emits PHX_MC_MAPPED_UNRESOLVED if BVH-matched so the caller
 *   can dispatch it to its exact rational solver.
 * Two-call protocol: when out_pair_points == NULL, fills *out_pair_count
 * (total BVH candidate pairs that are non-excluded, i.e. ISOLATED/AMBIGUOUS/UNRESOLVED)
 * or caller passes sufficient pair_capacity.
 * Note: excluded pairs are dropped from the output list (saving bandwidth), while
 * all ISOLATED, AMBIGUOUS (one row per root if isolated, or marked AMBIGUOUS),
 * and UNRESOLVED candidate pairs are returned in ascending (point, cell) order. */
typedef struct phx_mc_mapped_locate_request {
  const phx_mc_bvh_tree_view* tree;
  int32_t ref_dim;     /* 1..3 */
  int32_t ambient_dim; /* ref_dim..3 */
  int32_t cell_kind;   /* phx_mc_mapped_cell_kind */
  int64_t cell_count;
  const uint8_t* cell_mask;       /* optional (cell_count,) 1 = active */
  const uint8_t* cell_poly_valid; /* optional (cell_count,) 1 = polynomial valid */
  const int64_t* term_offsets;    /* (cell_count * ambient_dim + 1,) */
  const int32_t* term_exponents;  /* (total_terms, ref_dim) */
  const double* term_coeffs;      /* (total_terms,) */
  int64_t query_count;
  const double* query_points;  /* (query_count, ambient_dim) */
  double residual_tolerance;   /* > 0 */
  double reference_tolerance;  /* >= 0 */
  double parameter_resolution; /* > 0 */
  int32_t max_subdivisions;    /* >= 1 (0 -> default 512) */
  int32_t parallelism;         /* >= 1 */
} phx_mc_mapped_locate_request;

typedef struct phx_mc_mapped_locate_output {
  int64_t pair_capacity;
  int64_t pair_count;
  int64_t* pair_points;         /* (pair_capacity,) query point index */
  int32_t* pair_cells;          /* (pair_capacity,) cell index */
  int32_t* pair_status;         /* (pair_capacity,) phx_mc_mapped_pair_status */
  double* pair_reference;       /* (pair_capacity, ref_dim) */
  double* pair_enclosure_lower; /* (pair_capacity, ref_dim) */
  double* pair_enclosure_upper; /* (pair_capacity, ref_dim) */
  double* pair_residual;        /* (pair_capacity,) */
  double* pair_condition;       /* (pair_capacity,) */
  int32_t* pair_steps;          /* (pair_capacity,) */
  int32_t* pair_selected_rows;  /* (pair_capacity, ref_dim) */
} phx_mc_mapped_locate_output;

PHX_MC_API int32_t phx_mc_mapped_locate_polynomial(const phx_mc_mapped_locate_request* request,
                                                   phx_mc_mapped_locate_output* output);

/* Batched polynomial Jacobian evaluation at fixed (cell, reference_point) rows.
 * out_jacobians: (count, ambient_dim, ref_dim). */
PHX_MC_API int32_t phx_mc_mapped_eval_jacobians(
    int32_t ref_dim, int32_t ambient_dim, int64_t cell_count, const int64_t* term_offsets,
    const int32_t* term_exponents, const double* term_coeffs, int64_t count,
    const int64_t* cell_indices, const double* reference_points, double* out_jacobians);

/* ==========================================================================
 * 6. Adaptive Implicit Discovery & Contouring
 * ========================================================================== */

/* 6a. Native octree subdivision over a validated interval program (3D).
 * Subdivides domain [domain_min[3], domain_max[3]] from level 0 to target_level,
 * evaluating `phx_mc_interval_program_batch` on each level's active boxes.
 * Boxes with value_lower > 0 or value_upper < 0 become pruned leaves; remaining
 * boxes subdivide until target_level (or representability collapse).
 * seeds: (workspace_size,) template; value_output_idx: output slot of scalar value;
 * grad_output_indices: optional int64_t[3] (or NULL if no gradient outputs).
 * Two-call protocol: when out_leaf_levels == NULL, populates leaf_count,
 * surface_count, deepest_level, and status. */
typedef struct phx_mc_implicit_octree_request {
  const int64_t* instructions;
  int64_t instruction_count;
  const int64_t* indices;
  int64_t index_count;
  const double* parameters;
  int64_t parameter_count;
  const double* seeds_lower; /* (workspace_size,) template */
  const double* seeds_upper; /* optional (workspace_size,), NULL reuses seeds_lower */
  int64_t workspace_size;
  int64_t value_output_idx;
  const int64_t* grad_output_indices; /* optional length 3, or NULL */
  double domain_lower[3];
  double domain_upper[3];
  int32_t target_level;
  int32_t parallelism;
} phx_mc_implicit_octree_request;

typedef struct phx_mc_implicit_octree_output {
  int64_t leaf_capacity;
  int64_t surface_capacity;
  int64_t leaf_count;
  int64_t surface_count;
  int32_t deepest_level;
  int32_t status_flags;
  int32_t* leaf_levels;     /* (leaf_capacity,) */
  int64_t* leaf_indices;    /* (leaf_capacity, 3) */
  double* leaf_boxes;       /* (leaf_capacity, 6) lo[3], hi[3] */
  double* leaf_value_lower; /* (leaf_capacity,) */
  double* leaf_value_upper; /* (leaf_capacity,) */
  double* leaf_grad_lower;  /* optional (leaf_capacity, 3) */
  double* leaf_grad_upper;  /* optional (leaf_capacity, 3) */
  int64_t* surface_rows;    /* (surface_capacity,) indices into leaf arrays */
} phx_mc_implicit_octree_output;

PHX_MC_API int32_t phx_mc_implicit_octree_subdivide(const phx_mc_implicit_octree_request* request,
                                                    phx_mc_implicit_octree_output* output);

/* 6b. Native multi-probe certified edge bisection over an interval program.
 * Matches _adaptive_discovery.py::_root_on_edges exactly: probes fractions
 * (1/2, 1/3, 2/3, 1/4, 3/4) on active brackets until binary64 half-length upper
 * bound <= tolerance, representability stalls, or all 5 probes fail to certify
 * a sign (PHYSICAL_RESOLUTION).
 * endpoint_bounds: (edge_count, 2, 3); endpoint_signs: (edge_count, 2) in {-1, +1}.
 * Outputs: out_points (edge_count, 3), out_errors (edge_count,),
 * out_issues (edge_count,) bitmask (0, issue_representability, issue_physical_res),
 * out_brackets (edge_count, 2, 3), out_signs (edge_count, 2). */
PHX_MC_API int32_t phx_mc_implicit_bisect_edges(
    const int64_t* instructions, int64_t instruction_count, const int64_t* indices,
    int64_t index_count, const double* parameters, int64_t parameter_count,
    const double* seeds_lower, const double* seeds_upper, int64_t workspace_size,
    int64_t value_output_idx, int64_t edge_count, const double* endpoint_bounds,
    const int8_t* endpoint_signs, double tolerance, int64_t issue_representability,
    int64_t issue_physical_resolution, int32_t parallelism, double* out_points, double* out_errors,
    int64_t* out_issues, double* out_brackets, int8_t* out_signs);

/* 6c. Exact Newell-normal ear-clipping triangulation of 3D contour cycles
 * (exact binary64-integer arithmetic matching _triangulate_polygon bit-for-bit).
 * vertex_count: number of vertices in `vertices` (vertex_count, 3).
 * cycle_count: number of cycles; cycle_offsets (cycle_count + 1,) into
 * cycle_vertices (total cycle entries, indexing `vertices`).
 * out_tri_offsets: (cycle_count + 1,) into out_triangles (capacity * 3 int64_t).
 * out_valid: (cycle_count,) uint8 (1 if triangulated, 0 if degenerate/failed).
 * Two-call protocol: when out_triangles == NULL, computes out_tri_offsets and
 * out_valid and writes total triangle count to *out_total_triangles. */
PHX_MC_API int32_t phx_mc_implicit_exact_ear_clip(int64_t vertex_count, const double* vertices,
                                                  int64_t cycle_count, const int64_t* cycle_offsets,
                                                  const int64_t* cycle_vertices,
                                                  int64_t out_tri_capacity,
                                                  int64_t* out_tri_offsets, int64_t* out_triangles,
                                                  uint8_t* out_valid, int64_t* out_total_triangles);

/* 6d. Batched rigorous triangle-orientation certification + exact widest-corner
 * rotation offsets (matching _certified_triangle_orientations and
 * _widest_corner_offsets bit-for-bit).
 * corners: (tri_count, 3, 3); root_errors: (tri_count, 3);
 * gradients: (tri_count, 3).
 * Outputs: out_certified (tri_count,) uint8 (1/0),
 * out_widest_offsets (tri_count,) int64 in {0, 1, 2}. */
PHX_MC_API int32_t phx_mc_implicit_certify_triangles(int64_t tri_count, const double* corners,
                                                     const double* root_errors,
                                                     const double* gradients,
                                                     uint8_t* out_certified,
                                                     int64_t* out_widest_offsets);

/* 6e. Full batched cell contouring with saddle face-center disambiguation,
 * exact Newell-vs-gradient orientation, exact ear-clipping, orientation
 * certification, and widest-corner rotation (handling ALL cells, extending
 * phx_mc_implicit_contours).
 * cell_count: cells to contour; root_count: shared root table size.
 * cell_signs: (cell_count, 8) in {-1, +1};
 * cell_values: (cell_count, 8); cell_boxes: (cell_count, 6) lo[3], hi[3];
 * cell_roots: (cell_count, 12) root index or -1 per cube edge;
 * cell_face_center_signs: (cell_count, 6) in {-1, 0, +1} for 4-crossing faces;
 * root_vertices: (root_count,) vertex IDs; root_points: (root_count, 3);
 * root_errors: (root_count,); root_issues: (root_count,);
 * root_order_keys: (root_count,) int64 canonical vertex order rank matching _GridEdge order;
 * issue_bits[4]: {ISSUE_EDGE, ISSUE_FACE, ISSUE_MULTIPLE_SHEETS, ISSUE_SINGULAR}.
 * Outputs per cell:
 *   out_tri_counts: (cell_count,) int8 in [0..10]
 *   out_triangles: (cell_count, 10, 3) vertex IDs (widest-corner rotated, oriented)
 *   out_issues: (cell_count,) int64 combined issue bitmask. */
PHX_MC_API int32_t phx_mc_implicit_contour_cells(
    int64_t cell_count, int64_t root_count, const int8_t* cell_signs, const double* cell_values,
    const double* cell_boxes, const int64_t* cell_roots, const int8_t* cell_face_center_signs,
    const int64_t* root_vertices, const double* root_points, const double* root_errors,
    const int64_t* root_issues, const int64_t* root_order_keys, const int64_t* issue_bits,
    int8_t* out_tri_counts, int64_t* out_triangles, int64_t* out_issues);

#ifdef __cplusplus
}
#endif

#endif /* PHX_MESH_WAVE2_H */
