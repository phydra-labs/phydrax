/*
 * Copyright © 2026 PHYDRA, Inc. All rights reserved.
 *
 * Layer 3 (Domain CPU) plain C ABI of the Phydrax unified native compute
 * library:
 *   - Sub-Slice 6.2: ML hard trees (exact/histogram/random CART & Newton-GBDT)
 *                    and host clustering / exact kNN & radius queries
 *   - Sub-Slice 6.3: Crystallography & CSP (Niggli reduction, HNF sublattices,
 *                    basis enumeration, LAPJV threshold assignment, 1-WL color
 *                    refinement, bitset stereo VF2 isomorphism, Kekule matching,
 *                    ring BFS, checked affine group closure & Wyckoff helpers)
 *   - Sub-Slice 6.4: FCI/CASCI Knowles-Handy builder/matvec/Davidson,
 *                    parallel 3-phonon RTA & IFC3 mode vertices, and quantum
 *                    lattice symmetry group closure / orbit & irrep sectors
 *   - Sub-Slice 6.5: Finite-state common-information game DP & multinomial
 *                    master equation, tiled RQA & correlation dimension,
 *                    streaming Wannier90 HR/MMN, CIF 1.1, ExtendedXYZ, and
 *                    ragged HEP event packing.
 */
#ifndef PHX_DOMAIN_CPU_H
#define PHX_DOMAIN_CPU_H

#include <stdint.h>

#include "phx_compute_base.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Sub-Slice 6.2: ML Hard Trees & Host Clustering / kNN
 * ============================================================================ */

/* Split search modes for phx_compute_ml_build_tree. */
enum phx_ml_split_search {
  PHX_ML_SPLIT_EXACT = 0,
  PHX_ML_SPLIT_HISTOGRAM = 1,
  PHX_ML_SPLIT_RANDOM = 2
};

/* Linkage modes for phx_compute_ml_agglomerative. */
enum phx_ml_linkage {
  PHX_ML_LINKAGE_WARD = 0,
  PHX_ML_LINKAGE_CENTROID = 1,
  PHX_ML_LINKAGE_AVERAGE = 2,
  PHX_ML_LINKAGE_COMPLETE = 3,
  PHX_ML_LINKAGE_SINGLE = 4
};

/* Metric modes for host kNN / radius queries. */
enum phx_ml_metric {
  PHX_ML_METRIC_EUCLIDEAN = 0,
  PHX_ML_METRIC_SQUARED_EUCLIDEAN = 1,
  PHX_ML_METRIC_MANHATTAN = 2,
  PHX_ML_METRIC_COSINE = 3
};

/* Build one hard CART or Newton-GBDT tree in BFS node order.
 *
 * When is_newton == 0:
 *   target_real / target_imag (nullable) hold y of shape (N, C);
 *   weight_or_hess holds sample weights of shape (N,).
 * When is_newton != 0:
 *   target_real / target_imag (nullable) hold gradient of shape (N, C);
 *   weight_or_hess holds hessian of shape (N, C).
 *
 * feature_kinds[f]: 0 = numeric, 1 = categorical/boolean.
 * monotonic_constraints: length F (or null if disabled), entries in {-1, 0, 1}.
 * interaction_offsets: length num_interaction_groups + 1 (nullable if 0 groups).
 */
typedef struct phx_ml_tree_params {
  int64_t n_samples;
  int64_t n_features;
  int64_t n_outputs;
  int32_t node_capacity;
  int32_t max_depth;
  int32_t min_samples_split;
  int32_t min_samples_leaf;
  double min_weight_leaf;
  double min_gain;
  int32_t max_leaf_nodes; /* <= 0 means unlimited */
  int32_t selected_feature_count;
  int32_t split_search; /* phx_ml_split_search */
  int32_t max_bins;
  int32_t max_categories;
  int32_t is_newton;
  int32_t is_complex;
  int32_t threshold_is_f32;
  int32_t value_is_f32;
  double l2_regularization;
  double l1_regularization;
  double gamma;
  int32_t has_max_delta_step;
  double max_delta_step;
  int32_t has_key;
  uint32_t key_k0;
  uint32_t key_k1;
  int32_t num_interaction_groups;
} phx_ml_tree_params;

typedef struct phx_ml_tree_outputs {
  int32_t* feature_index;      /* (node_capacity,) */
  double* threshold;           /* (node_capacity,) */
  int32_t* left_child;         /* (node_capacity,) */
  int32_t* right_child;        /* (node_capacity,) */
  uint8_t* default_left;       /* (node_capacity,) */
  int8_t* split_kind;          /* (node_capacity,) */
  double* category_values;     /* (node_capacity, max_categories) */
  uint8_t* category_mask;      /* (node_capacity, max_categories) */
  double* leaf_value_real;     /* (node_capacity, n_outputs) */
  double* leaf_value_imag;     /* (node_capacity, n_outputs) or null */
  uint8_t* node_mask;          /* (node_capacity,) */
  uint8_t* leaf_mask;          /* (node_capacity,) */
  double* node_gain;           /* (node_capacity,) */
  double* node_cover;          /* (node_capacity,) */
  uint8_t* capacity_exhausted; /* scalar */
} phx_ml_tree_outputs;

PHX_COMPUTE_API int32_t phx_compute_ml_build_tree(
    const phx_ml_tree_params* params, const double* x, const double* target_real,
    const double* target_imag, const double* weight_or_hess, const uint8_t* root_mask,
    const int8_t* feature_kinds, const int8_t* monotonic_constraints,
    const int32_t* interaction_offsets, const int32_t* interaction_features,
    const phx_ml_tree_outputs* out);

/* Exact batched agglomerative clustering on host concrete arrays.
 * Supports Ward, centroid, average, complete, single linkages; real or complex. */
PHX_COMPUTE_API int32_t phx_compute_ml_agglomerative(
    int64_t case_count, int64_t n_samples, int64_t n_features, int32_t is_complex,
    int32_t weight_is_f32, int32_t cluster_count, int32_t linkage, const double* x_real,
    const double* x_imag, const double* weights, double* out_centers_real, double* out_centers_imag,
    double* out_mass, int32_t* out_labels, int32_t* out_final_count);

/* Exact batched DBSCAN / connectivity clustering using KD-tree + Union-Find. */
PHX_COMPUTE_API int32_t phx_compute_ml_dbscan(
    int64_t case_count, int64_t n_samples, int64_t n_features, int32_t is_complex,
    int32_t weight_is_f32, double radius, double minimum_mass, int32_t cluster_capacity,
    int32_t core_capacity, const double* x_real, const double* x_imag, const double* weights,
    double* out_centers_real, double* out_centers_imag, double* out_mass, int32_t* out_labels,
    double* out_core_points_real, double* out_core_points_imag, int32_t* out_core_labels,
    uint8_t* out_core_active, int32_t* out_cluster_count, int32_t* out_core_count,
    int32_t* out_active_count);

/* Exact batched host kNN top-k with lexicographic (distance, support_index) ties. */
PHX_COMPUTE_API int32_t phx_compute_ml_knn_top_k(
    int64_t case_count, int64_t n_queries, int64_t n_support, int64_t n_features,
    int32_t is_complex, int32_t metric, int32_t k, const double* query_real,
    const double* query_imag, const double* support_real, const double* support_imag,
    const uint8_t* support_mask, int32_t* out_indices, double* out_distances);

/* Exact batched host radius weighted sum over support values. */
PHX_COMPUTE_API int32_t phx_compute_ml_radius_sum(
    int64_t case_count, int64_t n_queries, int64_t n_support, int64_t n_features,
    int64_t n_channels, int32_t query_is_complex, int32_t values_is_complex, int32_t metric,
    const double* radii, const double* query_real, const double* query_imag,
    const double* support_real, const double* support_imag, const uint8_t* support_mask,
    const double* support_weight, const double* values_real, const double* values_imag,
    double* out_num_real, double* out_num_imag, double* out_den);

/* ============================================================================
 * Sub-Slice 6.3: Crystallography & CSP (crystalcore)
 * ============================================================================ */

/* Krivy-Gruber Niggli reduction with exact unimodular integer transformation. */
PHX_COMPUTE_API int32_t phx_compute_crystal_niggli_reduce(
    const double* cell_vectors, double relative_tolerance, int32_t maximum_iterations,
    int64_t* out_transform, double* out_vectors, double* out_metric, int32_t* out_iterations,
    double* out_eps, int64_t* out_det, uint8_t* out_conditions_satisfied, uint8_t* out_reduced);

/* Exact column-HNF sublattice transform enumeration of a given index. */
PHX_COMPUTE_API int32_t phx_compute_crystal_enumerate_sublattices(int64_t index,
                                                                  int64_t maximum_count,
                                                                  int64_t* out_transforms,
                                                                  int64_t* out_count);

/* Enumerate unimodular integer bases of left lattice matching right metric.
 * out_exhausted_mask bits: 1 = lattice-vectors, 2 = basis-checks, 4 = bases. */
PHX_COMPUTE_API int32_t phx_compute_crystal_enumerate_bases(
    const double* left_vectors, const double* right_vectors, double lattice_tolerance,
    int64_t max_lattice_vectors, int64_t max_basis_checks, int64_t max_bases, int64_t* out_matrices,
    double* out_residuals, int64_t* out_found_count, int64_t* out_lattice_vectors,
    int64_t* out_basis_checks, uint32_t* out_exhausted_mask);

/* Species-preserving periodic threshold linear assignment (LAPJV / shortest path). */
PHX_COMPUTE_API int32_t phx_compute_crystal_match_threshold(
    int64_t n_atoms, const double* vectors, const double* left_frac, const int64_t* left_species,
    const double* right_frac, const int64_t* right_species, const double* shift, double threshold,
    uint8_t* out_feasible, uint8_t* out_unique, int64_t* out_mapping, double* out_displacement);

/* Joint 1-WL color refinement over one or more labeled molecular graphs. */
PHX_COMPUTE_API int32_t phx_compute_crystal_refine_colors(
    int64_t num_graphs, const int64_t* graph_node_offsets, int64_t total_nodes, int64_t label_width,
    const int64_t* node_labels, const int64_t* adj_offsets, const int32_t* adj_neighbors,
    const int32_t* adj_edge_labels, int32_t* out_colors);

/* Bitset stereo VF2 bounded graph isomorphism / automorphism search.
 * out_status: 0 = complete, 1 = incompatible, 2 = mapping-limit, 3 = node-limit. */
typedef struct phx_crystal_graph_view {
  int32_t n_nodes;
  int32_t label_width;
  const int64_t* node_labels; /* (n_nodes, label_width) */
  const int32_t* adj_offsets; /* (n_nodes + 1,) */
  const int32_t* adj_neighbors;
  const int32_t* adj_edge_labels;
  int32_t n_tetrahedral;
  const int32_t* tet_centers; /* (n_tetrahedral,) */
  const int32_t* tet_signs;   /* (n_tetrahedral,) */
  int32_t n_double_bonds;
  const int32_t* db_a;
  const int32_t* db_b;
  const int32_t* db_c;
  const int32_t* db_d;
  const int32_t* db_signs;
} phx_crystal_graph_view;

PHX_COMPUTE_API int32_t phx_compute_crystal_correspond(
    const phx_crystal_graph_view* source, const phx_crystal_graph_view* target, int32_t fixed_src,
    int32_t fixed_dst, int32_t mirror, int32_t max_mappings, int64_t max_nodes,
    int32_t* out_mappings, int32_t* out_num_mappings, int32_t* out_status,
    int64_t* out_nodes_visited);

/* Bounded deterministic backtracking Kekule matching for aromatic bonds.
 * out_status: 0 = solved, 1 = impossible, 2 = node-limit. */
PHX_COMPUTE_API int32_t phx_compute_crystal_kekule_match(
    int32_t n_atoms, int32_t n_bonds, const int32_t* bond_u, const int32_t* bond_v,
    const int32_t* bond_orders, int32_t n_required, const int32_t* required_atoms,
    const uint8_t* flexible_mask, int64_t max_nodes, uint8_t* out_doubled_mask,
    int32_t* out_status);

/* Shortest cycle through a simple path (BFS avoiding interior vertices). */
PHX_COMPUTE_API int32_t phx_compute_crystal_ring_through(int32_t n_atoms,
                                                         const int32_t* adj_offsets,
                                                         const int32_t* adj_neighbors,
                                                         int32_t path_len, const int32_t* path,
                                                         int32_t limit, int32_t* out_ring_size);

/* Checked int64/int128 exact BFS closure of affine space-group operations mod Z^3.
 * Translations are represented as exact integer numerators over a common denominator D > 0. */
PHX_COMPUTE_API int32_t phx_compute_crystal_close_affine_group(
    int32_t n_generators, int64_t common_denom, const int64_t* gen_rotations,
    const int64_t* gen_trans_num, int32_t maximum_order, int64_t* out_rotations,
    int64_t* out_trans_num, int32_t* out_order);

/* Checked exact Wyckoff site stabilizer and left coset representatives. */
PHX_COMPUTE_API int32_t phx_compute_crystal_wyckoff_stabilizer(
    int32_t n_ops, int64_t op_denom, const int64_t* op_rotations, const int64_t* op_trans_num,
    int64_t point_denom, const int64_t* point_num, int32_t n_dirs, const int64_t* dirs,
    int32_t* out_op_indices, int64_t* out_shifts, int32_t* out_count);

PHX_COMPUTE_API int32_t phx_compute_crystal_wyckoff_cosets(
    int32_t n_ops, int64_t op_denom, const int64_t* op_rotations, const int64_t* op_trans_num,
    int32_t n_stab, const int32_t* stab_indices, int32_t* out_coset_reps, int32_t* out_count);

/* ============================================================================
 * Sub-Slice 6.4: FCI/CASCI, 3-Phonon RTA & Quantum Lattice Sectors
 * ============================================================================ */

/* Build dense Hermitian FCI/CASCI Hamiltonian directly from active-space integrals.
 * Integrals use chemists' notation two[p, r, q, s] = (pr|qs).
 * Determinants are ordered lexicographically by (alpha_comb, beta_comb),
 * with alpha in bits [0, M) and beta in bits [M, 2M). */
PHX_COMPUTE_API int32_t phx_compute_fci_build_hamiltonian(
    int32_t n_spatial, int32_t n_alpha, int32_t n_beta, int32_t is_complex, double core_energy,
    const double* one_real, const double* one_imag, const double* two_real, const double* two_imag,
    double* out_h_real, double* out_h_imag, uint64_t* out_det_bits);

/* Matrix-free Knowles-Handy / Slater-Condon H|c> for real or complex FCI. */
PHX_COMPUTE_API int32_t phx_compute_fci_matvec(int32_t n_spatial, int32_t n_alpha, int32_t n_beta,
                                               int32_t is_complex, double core_energy,
                                               const double* one_real, const double* one_imag,
                                               const double* two_real, const double* two_imag,
                                               const double* c_real, const double* c_imag,
                                               double* out_hc_real, double* out_hc_imag);

/* Matrix-free Davidson eigensolver for the lowest root_count FCI eigenstates. */
PHX_COMPUTE_API int32_t phx_compute_fci_davidson(
    int32_t n_spatial, int32_t n_alpha, int32_t n_beta, int32_t is_complex, double core_energy,
    const double* one_real, const double* one_imag, const double* two_real, const double* two_imag,
    int32_t root_count, double residual_tolerance, int32_t max_iterations, double* out_energies,
    double* out_vecs_real, double* out_vecs_imag, double* out_residuals, uint8_t* out_converged,
    uint64_t* out_det_bits);

/* Streaming worker-pool parallel 5-index 3-phonon decay/coalescence integrator.
 * Vertices have interleaved complex128 layout (Q, B, Q, B, B, 2). */
PHX_COMPUTE_API int32_t phx_compute_phonon_rta_scatter(
    int64_t qpoints, int64_t branches, int32_t mesh_rank, const int32_t* mesh_shape,
    const int32_t* qpoint_indices, const double* qpoint_weights, const double* frequencies,
    const double* decay_vertices_c128, const double* coal_vertices_c128, double beta_hbar,
    double broadening, int32_t parallelism, double* out_decay, double* out_coalescence,
    double* out_balance_num, double* out_balance_den);

/* Worker-pool parallel real-space IFC3 to 3-phonon mode-vertex transform. */
PHX_COMPUTE_API int32_t phx_compute_phonon_ifc3_vertices(
    int64_t qpoints, int64_t branches, int64_t atom_count, int64_t n_triplets, int32_t mesh_rank,
    const int32_t* mesh_shape, const int32_t* qpoint_indices, const double* fractional_q,
    const double* modes_c128, const int32_t* atom_triplets, const double* translations,
    const double* ifc3_values, int32_t parallelism, double* out_decay_c128, double* out_coal_c128);

/* Hash-indexed monomial generator permutation & phase table on a direct sector.
 * out_error_code: 0=ok, 1=not-closed, 2=not-bijective, 3=not-unitary. */
PHX_COMPUTE_API int32_t phx_compute_lattice_generator_table(
    int64_t dim, int32_t n_sites, const int32_t* coordinates, const int32_t* site_perm,
    const int32_t* local_map_offsets, const int32_t* local_maps, const double* local_phases_c128,
    int32_t n_fermions, const int32_t* fermionic_sites, int32_t* out_perm, double* out_phases_c128,
    int32_t* out_error_code);

/* Hash-indexed O(|G|*D) BFS group closure for monomial symmetry actions.
 * out_error_code: 0=ok, 1=order-exceeded. */
PHX_COMPUTE_API int32_t phx_compute_lattice_group_closure(
    int64_t dim, int32_t n_generators, const int32_t* gen_perms, const double* gen_phases_c128,
    const double* gen_chars_c128, double tolerance, int32_t max_group_order, int32_t* out_perms,
    double* out_phases_c128, double* out_chars_c128, int32_t* out_word_parent,
    int32_t* out_word_gen, int32_t* out_group_order, int32_t* out_error_code);

/* Sparse O(|G|*D) orbit sector projector builder.
 * out_error_code: 0=ok, 1=orbit-dim-exceeded, 2=empty-sector. */
PHX_COMPUTE_API int32_t phx_compute_lattice_orbit_projector(
    int64_t dim, int32_t group_order, const int32_t* perms, const double* phases_c128,
    const double* chars_c128, double tolerance, int32_t max_orbit_dim, int32_t* out_raw_to_orbit,
    double* out_embedding_c128, int32_t* out_rep_raw_indices, int32_t* out_orbit_sizes,
    int32_t* out_orbit_dim, int32_t* out_error_code);

/* Hash-indexed O(|G|^2 * D) action multiplication table. */
PHX_COMPUTE_API int32_t phx_compute_lattice_product_table(int64_t dim, int32_t group_order,
                                                          const int32_t* perms,
                                                          const double* phases_c128,
                                                          double tolerance, int32_t* out_mult_table,
                                                          int32_t* out_unique_ok);

/* Twisted corepresentation cocycle verification and matrix table extension.
 * out_error_code: 0=ok, 1=antiunitary-parity, 2=indeterminate-phase,
 *                 3=not-linear, 4=not-projective, 5=cocycle-violation. */
PHX_COMPUTE_API int32_t phx_compute_lattice_irrep_cocycle(
    int32_t group_order, int32_t irrep_dim, const int32_t* mult_table, const double* matrices_c128,
    const uint8_t* antiunitary_flags, int32_t is_projective, double tolerance,
    double* out_cocycle_c128, double* out_max_residual, double* out_max_modulus_error,
    double* out_cocycle_residual, int32_t* out_error_code);

/* Deterministic column-pivoted Gram-Schmidt with positive-real gauge. */
PHX_COMPUTE_API int32_t phx_compute_lattice_gram_schmidt(int64_t dim, int32_t multiplicity,
                                                         const double* projector_c128,
                                                         double tolerance, double* out_seeds_c128,
                                                         int32_t* out_pivots, int32_t* out_found);

/* ============================================================================
 * Sub-Slice 6.5: Games, Chaos Diagnostics, Streaming I/O & HEP Packing
 * ============================================================================ */

/* Finite-state common-information game backward Q-values and stage Nash/Bayes evaluation. */
PHX_COMPUTE_API int32_t phx_compute_common_info_stage_eval(
    int32_t num_players, int32_t num_common_states, int32_t num_joint_types,
    int32_t num_joint_actions, int32_t candidate_count, const int32_t* type_counts,
    const int32_t* action_counts, const int32_t* joint_types, const double* belief,
    const double* next_beliefs, const double* stage_cost_slice, const double* next_values,
    const double* type_trans_slice, const double* obs_trans_slice,
    const int32_t* flat_prescriptions, const int32_t* prescription_offsets,
    const int32_t* profile_actions, double incentive_tol, double bayes_tol, double* out_q_values,
    double* out_expected_costs, double* out_cond_costs_flat, double* out_inc_gains_flat,
    double* out_priv_probs_flat, double* out_bayes_consistency, uint8_t* out_nash,
    uint8_t* out_bayes_consistent, uint8_t* out_q_finite);

/* Exact finite-state, finite-population multinomial master equation backward solver
 * (when aggregate_law_transition is None).
 * out_status maps directly to FiniteStateMasterEquationStatus (0..6). */
PHX_COMPUTE_API int32_t phx_compute_master_eq_solve(
    int32_t horizon, int32_t num_states, int32_t num_actions, int32_t num_laws,
    int32_t population_size, const int32_t* lattice_counts, const double* terminal_values,
    const double* running_costs, const double* physical_transitions, double probability_tolerance,
    double* out_values, double* out_action_values, int32_t* out_selectors,
    double* out_law_transitions, double* out_law_simplex_residuals, int32_t* out_status);

/* Tiled Recurrence Quantification Analysis (RQA) across cases.
 * metric: 0 = euclidean, 1 = supremum.
 * out_recurrence / out_eligible / out_distances are filled in (C, N, N) when non-null. */
PHX_COMPUTE_API int32_t phx_compute_chaos_rqa(
    int64_t case_count, int64_t n_samples, int64_t state_dim, int32_t metric,
    int32_t theiler_window, int32_t min_diag_len, int32_t min_vert_len, const double* states,
    const uint8_t* sample_valid, const double* radii, uint8_t* out_recurrence,
    uint8_t* out_eligible, double* out_distances, double* out_scalars, int32_t* out_diag_hist,
    int32_t* out_vert_hist, uint8_t* out_valid, int32_t* out_status);

/* Tiled O(1)-RAM Grassberger-Procaccia correlation sum accumulation across cases.
 * metric: 0 = euclidean, 1 = supremum. */
PHX_COMPUTE_API int32_t phx_compute_chaos_corr_sum(int64_t case_count, int64_t n_samples,
                                                   int64_t state_dim, int32_t metric,
                                                   int32_t theiler_window, int64_t n_radii,
                                                   const double* states,
                                                   const uint8_t* sample_valid, const double* radii,
                                                   int64_t* out_pair_counts, double* out_corr_sum);

/* Streaming Wannier90 *_hr.dat parser (two-phase: header then body).
 * Supports Fortran D/d exponents. out_err_code distinguishes resource vs format errors. */
PHX_COMPUTE_API int32_t phx_compute_parse_wannier90_hr_header(const uint8_t* data, int64_t length,
                                                              int32_t* out_orbital_count,
                                                              int32_t* out_translation_count,
                                                              int64_t* out_body_offset,
                                                              int32_t* out_err_code);

PHX_COMPUTE_API int32_t phx_compute_parse_wannier90_hr_body(
    const uint8_t* data, int64_t length, int64_t body_offset, int32_t orbital_count,
    int32_t translation_count, int32_t cell_rank, int32_t* out_degeneracies,
    int32_t* out_translations, double* out_blocks_c128, int32_t* out_err_code);

/* Streaming Wannier90 *.mmn parser (header + body with connectivity lookup). */
PHX_COMPUTE_API int32_t phx_compute_parse_wannier90_mmn_header(
    const uint8_t* data, int64_t length, int32_t* out_band_count, int32_t* out_point_count,
    int32_t* out_neighbors_per_point, int64_t* out_body_offset, int32_t* out_err_code);

PHX_COMPUTE_API int32_t phx_compute_parse_wannier90_mmn_body(
    const uint8_t* data, int64_t length, int64_t body_offset, int32_t band_count,
    int32_t edge_count, int32_t cell_rank, const int32_t* edge_sources, const int32_t* edge_targets,
    const int32_t* edge_shifts, double* out_overlaps_c128, int32_t* out_err_code);

/* Streaming CIF 1.1 tokenizer into byte spans + quoted flags (two-pass or capacity-checked).
 * When out_offsets == null, writes required token count into out_num_tokens. */
PHX_COMPUTE_API int32_t phx_compute_cif_tokenize(const uint8_t* data, int64_t length,
                                                 int64_t token_capacity, int64_t* out_starts,
                                                 int64_t* out_ends, uint8_t* out_quoted,
                                                 int64_t* out_num_tokens, int32_t* out_err_code);

/* CIF minimum-image symmetry expansion of ASU sites with special-position merging.
 * out_err_site >= 0 indicates overlap refusal at that site index. */
PHX_COMPUTE_API int32_t phx_compute_cif_expand(int64_t n_sites, int64_t n_ops,
                                               const double* site_frac, const double* op_rotations,
                                               const double* op_translations,
                                               const double* cell_vectors, double tolerance,
                                               double* out_expanded_frac, int64_t* out_site_indices,
                                               int64_t* out_op_indices, int32_t* out_multiplicities,
                                               int64_t* out_total_expanded, int64_t* out_err_site);

/* Streaming ExtendedXYZ coordinate block parser (count lines of `<species> x y z`). */
PHX_COMPUTE_API int32_t phx_compute_parse_extxyz_coords(const uint8_t* data, int64_t length,
                                                        int64_t count, double* out_positions,
                                                        int32_t* out_err_code);

/* Ragged HEP host event packing into fixed-capacity arrays. */
typedef struct phx_hep_pack_inputs {
  int64_t n_admitted_events;
  int64_t event_capacity;
  int64_t particle_capacity;
  int64_t vertex_capacity;
  const int64_t* event_particle_offsets; /* (n_admitted_events + 1,) */
  const int64_t* event_vertex_offsets;   /* (n_admitted_events + 1,) */
  const int64_t* in_particle_ids;
  const int32_t* in_pdg_ids;
  const int32_t* in_roles;
  const int32_t* in_provider_status;
  const double* in_momenta;       /* (total_p, 4) */
  const double* in_rest_energies; /* (total_p,) */
  const int32_t* in_color_flow;   /* (total_p, 2) */
  const int64_t* in_prod_vtx_id;  /* -1 if None */
  const int64_t* in_end_vtx_id;   /* -1 if None */
  const int64_t* in_vertex_ids;
  const double* in_vertex_pos;            /* (total_v, 4) */
  const int64_t* in_vtx_incoming_offsets; /* (total_v + 1,) */
  const int64_t* in_vtx_incoming_ids;
} phx_hep_pack_inputs;

typedef struct phx_hep_pack_outputs {
  int64_t* particle_ids;
  int32_t* pdg_ids;
  int32_t* roles;
  int32_t* provider_status;
  double* momenta;
  double* rest_energies;
  uint8_t* particle_active;
  int32_t* mother_indices;
  int32_t* prod_vtx_indices;
  int32_t* end_vtx_indices;
  int32_t* color_flow;
  double* vertices;
  int64_t* vertex_ids;
  uint8_t* vertex_active;
  uint8_t* overflow;
  int32_t* event_statuses; /* 0=admitted, 1=particle, 2=vertex, 3=relation */
} phx_hep_pack_outputs;

PHX_COMPUTE_API int32_t phx_compute_hep_pack_events(const phx_hep_pack_inputs* in,
                                                    const phx_hep_pack_outputs* out);

#ifdef __cplusplus
}
#endif

#endif /* PHX_DOMAIN_CPU_H */
