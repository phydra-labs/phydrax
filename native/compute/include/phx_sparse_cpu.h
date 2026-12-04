/*
 * Copyright © 2026 PHYDRA, Inc. All rights reserved.
 *
 * Layer 2 (Sparse CPU) plain C ABI of the Phydrax unified native compute
 * library: fill-reducing orderings (AMD, COLAMD, RCM, nested dissection),
 * sparse symbolic analysis (column etree/GNP counts, supernodal CHOLMOD
 * amalgamation, ILU/IC/LU symbolic rows, triangular wavefront schedules,
 * reduced/augmented KKT CSR patterns), multifrontal supernodal Cholesky
 * kernels, unpadded CSR ILU/IC/SpTRSV kernels, and CPU AMG setup.
 *
 * Every entry point catches C++ exceptions at the ABI boundary and validates
 * array addressability before allocation or indexing.
 */
#ifndef PHX_SPARSE_CPU_H
#define PHX_SPARSE_CPU_H

#include <stdint.h>

#include "phx_compute_base.h"

#ifdef __cplusplus
extern "C" {
#endif

enum phx_sparse_dtype {
  PHX_SPARSE_F32 = 0,
  PHX_SPARSE_F64 = 1,
  PHX_SPARSE_C64 = 2,
  PHX_SPARSE_C128 = 3
};

enum phx_sparse_factor_status {
  PHX_SPARSE_FACTOR_SUCCESS = 0,
  PHX_SPARSE_FACTOR_ZERO_PIVOT = 1,
  PHX_SPARSE_FACTOR_NONPOSITIVE_PIVOT = 2,
  PHX_SPARSE_FACTOR_NONFINITE = 3
};

enum phx_sparse_triangular_status {
  PHX_SPARSE_TRIANGULAR_SUCCESS = 0,
  PHX_SPARSE_TRIANGULAR_ZERO_PIVOT = 1,
  PHX_SPARSE_TRIANGULAR_NONFINITE = 2
};

enum phx_sparse_pivot_kind {
  PHX_SPARSE_PIVOT_BLOCKED = 0,
  PHX_SPARSE_PIVOT_ACCEPTED = 1,
  PHX_SPARSE_PIVOT_CONSTANT = 2
};

enum phx_sparse_ordering_refusal {
  PHX_SPARSE_ORDERING_REFUSAL_NONE = 0,
  PHX_SPARSE_ORDERING_REFUSAL_WORK = 1,
  PHX_SPARSE_ORDERING_REFUSAL_SEPARATOR = 2
};

enum phx_sparse_symbolic_refusal {
  PHX_SPARSE_SYMBOLIC_REFUSAL_NONE = 0,
  PHX_SPARSE_SYMBOLIC_REFUSAL_NNZ = 1,
  PHX_SPARSE_SYMBOLIC_REFUSAL_BYTES = 2,
  PHX_SPARSE_SYMBOLIC_REFUSAL_WORK = 3
};

enum phx_amg_strength_mode {
  PHX_AMG_STRENGTH_VANEK_SCALAR = 0,
  PHX_AMG_STRENGTH_VANEK_BLOCK = 1,
  PHX_AMG_STRENGTH_PAIRWISE_HEAVY_EDGE = 2,
  PHX_AMG_STRENGTH_PAIRWISE_NOTAY_DOUBLE = 3
};

/* --------------------------------------------------------------- Ordering */

/* Approximate Minimum Degree (AMD) on the symmetrized off-diagonal graph of A.
 * work_limit < 0 means unlimited. On work-cap refusal, sets *out_refusal_kind
 * to PHX_SPARSE_ORDERING_REFUSAL_WORK, *out_work to the projected exceeding
 * work, and returns PHX_COMPUTE_CAPACITY_EXCEEDED. */
PHX_COMPUTE_API int32_t phx_compute_sparse_amd(int64_t size, const int64_t* indptr,
                                               const int64_t* indices, int64_t nnz,
                                               int64_t work_limit, int64_t* out_permutation,
                                               int64_t* out_work, int32_t* out_refusal_kind);

/* Column Approximate Minimum Degree (COLAMD) on A^T A from CSR rows of A. */
PHX_COMPUTE_API int32_t phx_compute_sparse_colamd(int64_t n_rows, int64_t n_cols,
                                                  const int64_t* indptr, const int64_t* indices,
                                                  int64_t nnz, int64_t work_limit,
                                                  int64_t* out_permutation, int64_t* out_work,
                                                  int32_t* out_refusal_kind);

/* Reverse Cuthill-McKee (RCM) on the symmetrized graph of A. */
PHX_COMPUTE_API int32_t phx_compute_sparse_rcm(int64_t size, const int64_t* indptr,
                                               const int64_t* indices, int64_t nnz,
                                               int64_t work_limit, int64_t* out_permutation,
                                               int64_t* out_work, int32_t* out_refusal_kind);

/* Nested Dissection (graph BFS level split or geometric median split when
 * coordinates != NULL with coord_dim > 0). out_separator_sizes and
 * out_leaf_sizes must each have capacity >= size. */
PHX_COMPUTE_API int32_t phx_compute_sparse_nested_dissection(
    int64_t size, const int64_t* indptr, const int64_t* indices, int64_t nnz,
    const double* coordinates, int64_t coord_dim, int64_t leaf_capacity, int64_t separator_capacity,
    int64_t work_limit, int64_t* out_permutation, int64_t* out_separator_sizes,
    int64_t* out_num_separators, int64_t* out_leaf_sizes, int64_t* out_num_leaves,
    int64_t* out_work, int32_t* out_refusal_kind, int64_t* out_refusal_value);

/* --------------------------------------------------------------- Symbolic */

/* Column elimination tree, DFS postorder, Gilbert-Ng-Peyton column counts of
 * (A Q)^T (A Q), and structural nonsingularity (maximum bipartite matching
 * cardinality == n_cols). */
PHX_COMPUTE_API int32_t phx_compute_sparse_column_etree_counts(
    int64_t n_rows, int64_t n_cols, const int64_t* indptr, const int64_t* indices, int64_t nnz,
    const int64_t* inverse_col_perm, int64_t* out_parent, int64_t* out_postorder,
    int64_t* out_counts, int32_t* out_structurally_nonsingular);

/* Phase 1 of supernodal Cholesky symbolic analysis: symmetric pair selection,
 * elimination tree, postorder, GNP column counts, and CHOLMOD relaxed
 * amalgamation (_RELAX={4,16,48}, _ZERO={0.8,0.1,0.05}).
 * Caller buffers:
 *   out_post_parent[size], out_postorder[size], out_column_counts[size],
 *   out_lower_indptr[size + 1], out_lower_indices[nnz],
 *   out_source_rows[nnz], out_source_columns[nnz], out_source_positions[nnz],
 *   out_source_conjugate[nnz], out_supernode_columns[size + 1],
 *   out_row_counts[size]. */
PHX_COMPUTE_API int32_t phx_compute_sparse_supernodal_counts(
    int64_t size, const int64_t* indptr, const int64_t* indices, int64_t nnz,
    const int64_t* inverse_perm, int64_t* out_post_parent, int64_t* out_postorder,
    int64_t* out_column_counts, int64_t* out_lower_indptr, int64_t* out_lower_indices,
    int64_t* out_lower_nnz, int64_t* out_source_rows, int64_t* out_source_columns,
    int64_t* out_source_positions, uint8_t* out_source_conjugate, int64_t* out_num_pairs,
    int64_t* out_supernode_columns, int64_t* out_row_counts, int64_t* out_num_supernodes);

/* Phase 2 of supernodal Cholesky symbolic analysis (called after resource
 * admission): builds row structures, relative parent maps, scatter targets,
 * flop counts, and multifrontal front/stack peaks. */
PHX_COMPUTE_API int32_t phx_compute_sparse_supernodal_analyze(
    int64_t size, int64_t num_supernodes, int64_t num_pairs, int64_t rows_total,
    const int64_t* permutation, const int64_t* post_parent, const int64_t* postorder,
    const int64_t* lower_indptr, const int64_t* lower_indices, const int64_t* source_rows,
    const int64_t* source_columns, const int64_t* supernode_columns, const int64_t* row_counts,
    int64_t* out_elimination, int64_t* out_row_offsets, int64_t* out_rows,
    int64_t* out_value_offsets, int64_t* out_update_offsets, int64_t* out_relative,
    uint8_t* out_contiguous_update, int64_t* out_child_counts, int64_t* out_input_targets,
    int64_t* out_diagonal_targets, int64_t* out_factor_size, int64_t* out_factor_flops,
    int64_t* out_solve_flops, int64_t* out_front_entries, int64_t* out_stack_entries);

/* Symbolic ILU(k) / IC(k) / complete LU / complete Cholesky schedule builder
 * with exact _SymbolicResourceTracker metering and pre-allocation refusals.
 * fill_level < 0 means complete (unlimited fill level).
 * If actual factor_nnz exceeds factor_capacity (while within max_factor_nnz),
 * sets *out_refusal_kind = PHX_SPARSE_SYMBOLIC_REFUSAL_NONE, populates
 * *out_factor_nnz, *out_strictly_lower_nnz, *out_lower_nnz, *out_upper_nnz,
 * and returns PHX_COMPUTE_CAPACITY_EXCEEDED so caller can allocate exact sizes. */
typedef struct phx_sparse_ilu_symbolic_caps {
  int64_t batch_count;
  int64_t value_itemsize;
  int64_t index_itemsize;
  int64_t base_bytes;
  int64_t max_factor_nnz;
  int64_t max_factor_bytes;
  int64_t max_symbolic_work;
  int64_t initial_symbolic_work;
} phx_sparse_ilu_symbolic_caps;

typedef struct phx_sparse_ilu_symbolic_out {
  int64_t factor_capacity;
  int64_t strictly_lower_capacity;
  int64_t lower_capacity;
  int64_t upper_capacity;
  int64_t* factor_indptr;      /* [size + 1] */
  int64_t* factor_indices;     /* [factor_capacity] */
  int64_t* factor_rows;        /* [factor_capacity] */
  int64_t* input_positions;    /* [factor_capacity] */
  uint8_t* input_conjugate;    /* [factor_capacity] */
  int64_t* diagonal_positions; /* [size] */
  int64_t* column_offsets;     /* [size + 1] */
  int64_t* column_positions;   /* [strictly_lower_capacity] */
  int64_t* lower_indptr;       /* [size + 1] */
  int64_t* lower_indices;      /* [lower_capacity] */
  int64_t* lower_positions;    /* [lower_capacity] */
  int64_t* upper_indptr;       /* [size + 1] or NULL for Cholesky */
  int64_t* upper_indices;      /* [upper_capacity] or NULL for Cholesky */
  int64_t* upper_positions;    /* [upper_capacity] or NULL for Cholesky */
  int64_t factor_nnz;
  int64_t strictly_lower_nnz;
  int64_t lower_nnz;
  int64_t upper_nnz;
  int64_t row_width;
  int64_t column_width;
  int64_t upper_width;
  int64_t factor_flops;
  int64_t factor_bytes;
  int64_t symbolic_work;
  int32_t refusal_kind; /* enum phx_sparse_symbolic_refusal */
  int64_t refusal_required;
  int64_t refusal_limit;
} phx_sparse_ilu_symbolic_out;

PHX_COMPUTE_API int32_t phx_compute_sparse_ilu_symbolic(int64_t size, const int64_t* indptr,
                                                        const int64_t* indices, int64_t nnz,
                                                        const int64_t* permutation,
                                                        int32_t is_cholesky, int64_t fill_level,
                                                        const phx_sparse_ilu_symbolic_caps* caps,
                                                        phx_sparse_ilu_symbolic_out* out);

/* Triangular CSR validation, transpose construction, DAG levels, and
 * fixed-width wavefront schedule with exact steps * (256 + block * width) cost
 * model. Both forward and transpose schedules have total slots <= max(1, 2*size). */
typedef struct phx_sparse_triangular_levels_out {
  int64_t* row_indices;                  /* [nnz] */
  int64_t* diagonal_positions;           /* [size] */
  int32_t* row_levels;                   /* [size] */
  int64_t* level_schedule;               /* [max(1, 2 * size)] */
  int64_t* transpose_indptr;             /* [size + 1] */
  int64_t* transpose_indices;            /* [nnz] */
  int64_t* transpose_row_indices;        /* [nnz] */
  int64_t* transpose_value_positions;    /* [nnz] */
  int64_t* transpose_diagonal_positions; /* [size] */
  int32_t* transpose_row_levels;         /* [size] */
  int64_t* transpose_level_schedule;     /* [max(1, 2 * size)] */
  int64_t number_levels;
  int64_t transpose_number_levels;
  int64_t row_width;
  int64_t transpose_row_width;
  int64_t schedule_steps;
  int64_t schedule_block;
  int64_t transpose_schedule_steps;
  int64_t transpose_schedule_block;
  int32_t validation_error; /* 0=ok, 1=outside_triangle, 2=missing_diag, 3=unsorted */
  int64_t validation_row;
} phx_sparse_triangular_levels_out;

PHX_COMPUTE_API int32_t phx_compute_sparse_triangular_levels(int64_t size, const int64_t* indptr,
                                                             const int64_t* indices, int64_t nnz,
                                                             int32_t is_upper,
                                                             int32_t unit_diagonal,
                                                             phx_sparse_triangular_levels_out* out);

/* Canonical sorted CSR pattern and scatter routes for reduced conic KKT
 * [[Q + A_C^T W A_C, A_Z^T], [A_Z, 0]] with exact max_symbolic_work cap.
 * block_kinds: 0=ZeroCone, 1=NonnegativeCone (orthant), 2=GeneralCone (dense W).
 * If out_entry_capacity or out_product_capacity is insufficient (while within
 * max_symbolic_work), sets out_num_entries, out_num_products, out_num_zero_edges,
 * out_total_work, and returns PHX_COMPUTE_CAPACITY_EXCEEDED with *out_work_exceeded = 0.
 * If work exceeds max_symbolic_work, sets *out_work_exceeded = 1 and returns
 * PHX_COMPUTE_CAPACITY_EXCEEDED. */
typedef struct phx_sparse_ata_kkt_out {
  int64_t entry_capacity;
  int64_t product_capacity;
  int64_t constraint_capacity;
  int32_t* entry_rows;           /* [entry_capacity] */
  int32_t* entry_columns;        /* [entry_capacity] */
  int32_t* quadratic_positions;  /* [q_nnz] */
  int32_t* product_positions;    /* [product_capacity] */
  int32_t* product_left;         /* [product_capacity] */
  int32_t* product_right;        /* [product_capacity] */
  int32_t* product_weights;      /* [product_capacity] */
  int32_t* constraint_positions; /* [constraint_capacity] */
  int32_t* constraint_edges;     /* [constraint_capacity] */
  int32_t* primal_diagonal;      /* [n] */
  int32_t* dual_diagonal;        /* [num_zero_rows] */
  int64_t num_entries;
  int64_t num_products;
  int64_t num_constraints;
  int64_t total_work;
  int32_t work_exceeded;
} phx_sparse_ata_kkt_out;

PHX_COMPUTE_API int32_t phx_compute_sparse_ata_kkt_pattern(
    int64_t n, int64_t m, int64_t num_zero_rows, const int64_t* zero_rows, const int64_t* a_rows,
    const int64_t* a_cols, const int64_t* a_edges, int64_t a_nnz, const int64_t* q_rows,
    const int64_t* q_cols, int64_t q_nnz, int64_t num_blocks, const int64_t* block_starts,
    const int64_t* block_stops, const int32_t* block_kinds, int64_t max_symbolic_work,
    phx_sparse_ata_kkt_out* out);

/* Canonical sorted CSR pattern and scatter routes for bound-form augmented KKT
 * in phydrax/optim/_sparse_kkt.py. */
typedef struct phx_sparse_augmented_kkt_out {
  int64_t entry_capacity;
  int64_t equality_capacity;
  int64_t general_capacity;
  int32_t* entry_rows;                   /* [entry_capacity] */
  int32_t* entry_columns;                /* [entry_capacity] */
  int32_t* hessian_positions;            /* [h_nnz] */
  int32_t* equality_jacobian_positions;  /* [equality_capacity] */
  int32_t* equality_jacobian_sources;    /* [equality_capacity] */
  int32_t* general_jacobian_positions;   /* [general_capacity] */
  int32_t* general_jacobian_sources;     /* [general_capacity] */
  int32_t* primal_diagonal_positions;    /* [n] */
  int32_t* slack_diagonal_positions;     /* [nd] */
  int32_t* equality_dual_diag_positions; /* [nc] */
  int32_t* general_dual_diag_positions;  /* [nd] */
  int32_t* slack_constraint_positions;   /* [2 * nd] */
  int64_t num_entries;
  int64_t num_equality_entries;
  int64_t num_general_entries;
} phx_sparse_augmented_kkt_out;

PHX_COMPUTE_API int32_t phx_compute_sparse_augmented_kkt_pattern(
    int64_t n, int64_t nc, int64_t nd, const int32_t* equality_indices,
    const int32_t* general_indices, const int32_t* h_rows, const int32_t* h_cols, int64_t h_nnz,
    const int32_t* j_rows, const int32_t* j_cols, int64_t j_nnz, phx_sparse_augmented_kkt_out* out);

/* ----------------------------------------------------- Supernodal Numeric */

typedef struct phx_sparse_supernodal_view {
  int64_t size;
  int64_t num_supernodes;
  int64_t factor_size;
  int64_t input_nnz;
  int64_t num_entries;
  int64_t rows_len;
  int64_t relative_len;
  int64_t front_entries;
  int64_t stack_entries;
  const int64_t* elimination;       /* [size] (required by solve) */
  const int64_t* supernode_columns; /* [num_supernodes + 1] */
  const int64_t* row_offsets;       /* [num_supernodes + 1] */
  const int64_t* rows;              /* [rows_len] (required by solve) */
  const int64_t* value_offsets;     /* [num_supernodes + 1] */
  const int64_t* update_offsets;    /* [num_supernodes + 1] */
  const int64_t* relative;          /* [relative_len] */
  const uint8_t* contiguous_update; /* [num_supernodes] */
  const int64_t* child_counts;      /* [num_supernodes] */
  const int64_t* input_sources;     /* [num_entries] (required by factor/admit) */
  const int64_t* input_targets;     /* [num_entries] (required by factor/admit) */
  const uint8_t* input_conjugate;   /* [num_entries] (required by factor/admit) */
  const int64_t* diagonal_targets;  /* [size] (required by factor/admit) */
} phx_sparse_supernodal_view;

PHX_COMPUTE_API int32_t phx_compute_supernodal_factor(
    int32_t dtype_code, int64_t batch_count, const phx_sparse_supernodal_view* view,
    const void* values, double diagonal_shift, double pivot_tolerance, int32_t allow_replacement,
    double replacement_value, void* out_panels, int32_t* out_status, void* out_minimum_pivot,
    int32_t* out_replaced, int32_t* out_rejected, int32_t* out_nonzeros, uint8_t* out_finite,
    int32_t* out_minimum_position, int8_t* out_pivot_kinds);

PHX_COMPUTE_API int32_t phx_compute_supernodal_admit(
    int32_t dtype_code, int64_t batch_count, const phx_sparse_supernodal_view* view,
    const void* values, double diagonal_shift, double pivot_tolerance, int32_t allow_replacement,
    double replacement_value, int32_t* out_status, void* out_minimum_pivot, int32_t* out_replaced,
    int32_t* out_rejected, uint8_t* out_finite);

/* Mixed factor/RHS solve dtypes are promoted cleanly into out_dtype_code. */
PHX_COMPUTE_API int32_t phx_compute_supernodal_solve(
    int32_t panels_dtype_code, int32_t rhs_dtype_code, int32_t out_dtype_code, int64_t batch_count,
    int64_t nrhs, const phx_sparse_supernodal_view* view, const void* panels, const void* rhs,
    void* out_solution, int32_t* out_forward_status, int32_t* out_backward_status);

PHX_COMPUTE_API int32_t phx_compute_supernodal_tangent(
    int32_t panels_dtype_code, int32_t seed_dtype_code, int32_t out_dtype_code, int64_t batch_count,
    const phx_sparse_supernodal_view* view, const void* panels, const int8_t* pivot_kinds,
    const void* seed, void* out_tangents);

PHX_COMPUTE_API int32_t phx_compute_supernodal_product(
    int32_t left_dtype_code, int32_t right_dtype_code, int32_t out_dtype_code, int64_t batch_count,
    const phx_sparse_supernodal_view* view, const void* left, const void* right, void* out_product);

/* ------------------------------------------- Unpadded CSR ILU/IC & SpTRSV */

/* Unpadded CSR triangular solve supporting implicit unit diagonal
 * (diagonal_positions[r] == -1 safe!), finite tiny-pivot continuation 1.0,
 * and NONFINITE(2) > ZERO_PIVOT(1) > SUCCESS(0) precedence. */
PHX_COMPUTE_API int32_t phx_compute_sparse_csr_trsv(
    int32_t dtype_code, int64_t batch_count, int64_t size, int64_t nnz, int64_t nrhs,
    const int64_t* indptr, const int64_t* indices, const int64_t* diagonal_positions,
    const void* values, const void* rhs, int32_t is_upper, int32_t unit_diagonal, int32_t conjugate,
    double pivot_tolerance, void* out_solution, int32_t* out_status, void* out_minimum_pivot,
    uint8_t* out_finite);

/* Unpadded CSR numeric ILU(k)/ILUT/LU elimination. */
PHX_COMPUTE_API int32_t phx_compute_sparse_csr_ilu(
    int32_t dtype_code, int64_t batch_count, int64_t size, int64_t factor_nnz, int64_t input_nnz,
    int64_t strictly_lower_nnz, const int64_t* factor_indptr, const int64_t* factor_indices,
    const int64_t* factor_rows, const int64_t* diagonal_positions, const int64_t* input_positions,
    const uint8_t* input_conjugate, const int64_t* column_offsets, const int64_t* column_positions,
    const void* input_values, double diagonal_shift, double pivot_tolerance, double drop_tolerance,
    int64_t maximum_fill_per_row, int32_t allow_replacement, double replacement_value,
    void* out_values, int32_t* out_status, void* out_minimum_pivot, int32_t* out_replaced,
    int32_t* out_rejected, int32_t* out_dropped);

/* Unpadded CSR numeric IC(k)/Cholesky elimination. */
PHX_COMPUTE_API int32_t phx_compute_sparse_csr_ic(
    int32_t dtype_code, int64_t batch_count, int64_t size, int64_t factor_nnz, int64_t input_nnz,
    int64_t strictly_lower_nnz, const int64_t* factor_indptr, const int64_t* factor_indices,
    const int64_t* factor_rows, const int64_t* diagonal_positions, const int64_t* input_positions,
    const uint8_t* input_conjugate, const int64_t* column_offsets, const int64_t* column_positions,
    const void* input_values, double diagonal_shift, double pivot_tolerance, double drop_tolerance,
    int64_t maximum_fill_per_row, int32_t allow_replacement, double replacement_value,
    void* out_values, int32_t* out_status, void* out_minimum_pivot, int32_t* out_replaced,
    int32_t* out_rejected, int32_t* out_dropped);

/* ---------------------------------------------------------- CPU AMG Setup */

/* Symmetrized strength graph in sorted CSR (all 4 modes in enum
 * phx_amg_strength_mode). For mode == PHX_AMG_STRENGTH_VANEK_BLOCK,
 * block_offsets[num_blocks + 1] defines nodal blocks; otherwise num_blocks == size
 * and block_offsets may be NULL. For PHX_AMG_STRENGTH_PAIRWISE_NOTAY_DOUBLE,
 * out_in_degree[num_blocks] receives directed strong in-degrees.
 * If out_capacity < actual_nnz, populates out_indptr and *out_nnz and returns
 * PHX_COMPUTE_CAPACITY_EXCEEDED. */
PHX_COMPUTE_API int32_t phx_compute_amg_strength_graph(
    int32_t dtype_code, int32_t mode, int64_t size, const int64_t* indptr, const int64_t* indices,
    const void* values, int64_t nnz, int64_t num_blocks, const int64_t* block_offsets,
    double threshold, int64_t out_capacity, int64_t* out_indptr, int64_t* out_indices,
    double* out_weights, int64_t* out_nnz, int64_t* out_in_degree);

/* Vanek-Mandel-Brezina 3-pass greedy aggregation with strict > tie-break. */
PHX_COMPUTE_API int32_t phx_compute_amg_vanek_aggregates(int64_t size, const int64_t* indptr,
                                                         const int64_t* indices,
                                                         const double* weights, int64_t nnz,
                                                         int64_t* out_aggregate,
                                                         int64_t* out_num_aggregates);

/* Deterministic heavy-edge / Notay pairwise matching pass with
 * (priority, degree, node) ordering when node_priority != NULL. */
PHX_COMPUTE_API int32_t phx_compute_amg_pairwise_match(
    int64_t size, const int64_t* indptr, const int64_t* indices, const double* weights, int64_t nnz,
    int32_t drop_isolated, const int64_t* node_priority, int64_t* out_aggregate,
    int64_t* out_num_coarse);

/* Parallel per-aggregate QR with column pivoting (via blas_dispatch.hpp) for
 * tentative prolongator P_0 and coarse near-nullspace candidates.
 * Caller allocates out_indptr[n_fine + 1], out_indices[n_fine * n_candidates],
 * out_values[n_fine * n_candidates], out_coarse_candidates[n_fine * n_candidates * n_candidates]
 * (or passes out_value_capacity / out_coarse_rows_capacity and retries if needed). */
PHX_COMPUTE_API int32_t phx_compute_amg_tentative_prolongator(
    int32_t dtype_code, int64_t n_fine, int64_t n_candidates, int64_t num_aggregates,
    const int64_t* aggregate, const void* candidates, int32_t has_rank_tolerance,
    double rank_tolerance, int32_t parallelism, int64_t* out_indptr, int64_t* out_indices,
    void* out_values, int64_t* out_nnz, void* out_coarse_candidates, int64_t* out_coarse_size,
    int64_t* out_ranks);

/* Deterministic Arnoldi spectral radius estimate of D^{-1} A in >= float64
 * with modified Gram-Schmidt (default max_steps = 15). */
PHX_COMPUTE_API int32_t phx_compute_amg_arnoldi_radius(int32_t dtype_code, int64_t size,
                                                       const int64_t* indptr,
                                                       const int64_t* indices, const void* values,
                                                       int64_t nnz, int64_t max_steps,
                                                       double* out_radius);

/* Multi-threaded CSR triple product C = R @ A @ P (or two-matrix A @ P when
 * r_indptr == NULL). Returns PHX_COMPUTE_CAPACITY_EXCEEDED with populated
 * out_indptr and *out_nnz if out_capacity < actual_nnz. */
PHX_COMPUTE_API int32_t phx_compute_amg_galerkin_rap(
    int32_t dtype_code, int64_t r_rows, int64_t a_rows, int64_t a_cols, int64_t p_cols,
    const int64_t* r_indptr, const int64_t* r_indices, const void* r_values, int64_t r_nnz,
    const int64_t* a_indptr, const int64_t* a_indices, const void* a_values, int64_t a_nnz,
    const int64_t* p_indptr, const int64_t* p_indices, const void* p_values, int64_t p_nnz,
    int32_t drop_zeros, int32_t parallelism, int64_t out_capacity, int64_t* out_indptr,
    int64_t* out_indices, void* out_values, int64_t* out_nnz);

#ifdef __cplusplus
}
#endif

#endif /* PHX_SPARSE_CPU_H */
