#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Hierarchical H² preconditioners and H² Cholesky / log-determinant solvers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations_with_replacement
from math import prod
from numbers import Integral
from typing import final

import equinox as eqx
import jax
import jax.core as jax_core
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ..._compute._integral import (
    h2_extended_sparse_assemble,
    integral_compute_available,
)
from ..._fingerprint import (
    array_bytes_digest,
    array_tree_fingerprint,
    canonical_fingerprint,
)
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...linalg import (
    AbstractLinearOperator,
    AbstractPreconditioner,
    ArraySpace,
    MaterializationPolicy,
    PreconditionerCostEstimate,
    PreconditionerProperties,
    prepare_local_block_factorization,
    prepare_sparse_factorization,
    PreparedSparseFactorization,
    refresh_sparse_factorization,
    SmallLinearSolvePlan,
    solve_local_blocks_detailed,
    solve_small_linear,
    SparseFactorizationPolicy,
    SparseFactorizationStatus,
    SparseOrdering,
)
from ...sparse import EdgeRelation, SparseLinearMap
from ...typing import parse
from ._h2_bbfmm import (
    _evaluate_kernel_block_4d,
    _normalize_points,
    ChebyshevClusterTreeData,
    KernelCallable,
    NestedH2LinearOperator,
)


type _ActiveKey = tuple[str, int]

_KNN_CHUNK_SIZE = 128


def _content_identity(value: object, /) -> object:
    """Return content-addressed identity for concrete arrays or static traced signature."""
    if value is None:
        return None
    leaves = jax.tree_util.tree_leaves(value)
    if any(isinstance(leaf, jax_core.Tracer) for leaf in leaves):
        return [
            {"shape": list(leaf.shape), "dtype": str(leaf.dtype), "traced": True}
            for leaf in leaves
            if isinstance(leaf, (jax.Array, np.ndarray))
        ]
    return array_tree_fingerprint(value)


def _preconditioner_cost_estimate(
    preconditioner: AbstractPreconditioner,
    setup_operator: AbstractLinearOperator,
    /,
    *,
    apply_workspace_multiplier: int,
    reason: str,
) -> PreconditionerCostEstimate:
    if not isinstance(setup_operator, AbstractLinearOperator):
        raise TypeError("setup_operator must be an AbstractLinearOperator.")
    if not preconditioner.space.compatible(setup_operator.source):
        raise ValueError("Prepared action and setup operator spaces must match.")
    storage = sum(
        leaf.size * leaf.dtype.itemsize
        for leaf in jax.tree_util.tree_leaves(preconditioner)
        if isinstance(leaf, (jax.Array, np.ndarray))
    )
    source_space = setup_operator.source
    itemsize = source_space.dtype.itemsize if isinstance(source_space, ArraySpace) else 8
    return PreconditionerCostEstimate(
        component=preconditioner.preconditioner_id,
        storage_bytes=storage,
        apply_workspace_bytes_per_rhs=(
            apply_workspace_multiplier * source_space.size * itemsize
        ),
        reason=reason,
    )


def _svd_factors(matrix: Array, /) -> tuple[Array, Array, Array]:
    u_arr, s_arr, vh_arr = jnp.linalg.svd(matrix, full_matrices=False)
    return u_arr, s_arr, vh_arr


def _cholesky_factor(matrix: Array, /) -> tuple[Array, Array]:
    factor = jnp.linalg.cholesky(matrix)
    real_dtype = jnp.empty((), dtype=matrix.dtype).real.dtype
    zero = jnp.asarray(0.0, dtype=real_dtype)
    diag = jnp.real(jnp.diagonal(factor, axis1=-2, axis2=-1))
    invalid = jnp.any(~jnp.isfinite(factor), axis=(-2, -1)) | jnp.any(
        diag <= zero, axis=-1
    )
    return factor, invalid


def _require_square_h2(operator: NestedH2LinearOperator, context: str, /) -> ArraySpace:
    if not isinstance(operator, NestedH2LinearOperator):
        raise TypeError(f"{context} requires a NestedH2LinearOperator.")
    if not operator.symmetric_tree or operator.output_channels != operator.input_channels:
        raise ValueError(
            f"{context} requires a square symmetric-tree NestedH2LinearOperator "
            "with output_channels == input_channels."
        )
    if not isinstance(operator.source, ArraySpace):
        raise TypeError(f"{context} requires an ArraySpace source space.")
    return operator.source


def _extract_m2l_map(
    operator: NestedH2LinearOperator,
    /,
) -> dict[tuple[int, int], Array]:
    couplings: dict[tuple[int, int], Array] = {}
    if operator.m2l_dense is not None:
        dense = operator.m2l_dense
        chunk_size = dense.matrices.shape[1]
        for idx, pair in enumerate(dense.pair_clusters_static):
            c_idx = idx // chunk_size
            slot = idx % chunk_size
            couplings[pair] = dense.matrices[c_idx, slot]
        return couplings

    for bucket in operator.m2l_compressed:
        chunk_size = bucket.left_factors.shape[1]
        for idx, pair in enumerate(bucket.pair_clusters_static):
            c_idx = idx // chunk_size
            slot = idx % chunk_size
            left = bucket.left_factors[c_idx, slot]
            right = bucket.right_factors[c_idx, slot]
            couplings[pair] = ein.contract("mk,nk->mn", left, right, backend="jax")
    return couplings


def _extract_near_map(
    operator: NestedH2LinearOperator,
    /,
) -> dict[tuple[int, int], Array]:
    blocks: dict[tuple[int, int], Array] = {}
    plan = operator.near_plan
    if plan is None:
        return blocks
    channels = operator.output_channels
    chunk_size = plan.values.shape[1]
    for idx, (pair, (m, n)) in enumerate(
        zip(plan.block_clusters_static, plan.block_shapes_static, strict=True)
    ):
        c_idx = idx // chunk_size
        slot = idx % chunk_size
        raw = plan.values[c_idx, slot, :m, :n]
        mat = jnp.transpose(raw, (0, 2, 1, 3)).reshape((m * channels, n * channels))
        blocks[pair] = mat
    return blocks


def _transfer_lookup(tree: ChebyshevClusterTreeData, /) -> dict[int, Array]:
    transfers: dict[int, Array] = {}
    for level in tree.transfer_levels:
        for pos, child_id in enumerate(level.child_ids_static):
            transfers[child_id] = level.transfer_matrices[pos]
    return transfers


def _leaf_basis_lookup(tree: ChebyshevClusterTreeData, /) -> dict[int, Array]:
    bases: dict[int, Array] = {}
    for pos, (leaf_id, size) in enumerate(
        zip(tree.leaf_ids_static, tree.leaf_sizes_static, strict=True)
    ):
        bases[leaf_id] = tree.leaf_bases[pos, :size, :]
    return bases


def _truncate_rank(
    singular_values: np.ndarray,
    tolerance: float,
    rank_cap: int,
    /,
) -> int:
    total_sq = float(np.sum(singular_values**2))
    if total_sq <= 0.0:
        return 1
    limit = min(singular_values.shape[0], rank_cap)
    tail_sq = np.cumsum(singular_values[::-1] ** 2)[::-1]
    threshold_sq = (tolerance**2) * total_sq
    for candidate in range(1, limit + 1):
        rem_sq = (
            float(tail_sq[candidate]) if candidate < singular_values.shape[0] else 0.0
        )
        if rem_sq <= threshold_sq:
            return candidate
    return limit


@dataclass(slots=True)
class _OrthogonalNestedBasis:
    leaf_q: dict[int, np.ndarray]
    child_t: dict[int, np.ndarray]
    cluster_r: dict[int, np.ndarray]
    cluster_ranks: dict[int, int]


def _build_orthogonal_nested_basis(
    tree: ChebyshevClusterTreeData,
    tolerance: float,
    maximum_rank: int | None,
    /,
) -> _OrthogonalNestedBasis:
    leaf_bases = _leaf_basis_lookup(tree)
    transfers = _transfer_lookup(tree)
    k_nodes = tree.nodes_per_cell
    rank_limit = k_nodes if maximum_rank is None else min(k_nodes, maximum_rank)

    leaf_q: dict[int, np.ndarray] = {}
    child_t: dict[int, np.ndarray] = {}
    cluster_r: dict[int, np.ndarray] = {}
    cluster_ranks: dict[int, int] = {}

    order = sorted(
        range(tree.cluster_count),
        key=lambda cid: (-tree.cluster_depths_static[cid], cid),
    )
    for cid in order:
        children = tree.cluster_children_static[cid]
        if not children:
            u_arr, s_arr, vh_arr = _svd_factors(leaf_bases[cid])
            s_host = np.asarray(s_arr, dtype=np.float64)
            rank = _truncate_rank(s_host, tolerance, min(u_arr.shape[0], rank_limit))
            leaf_q[cid] = np.asarray(u_arr[:, :rank], dtype=np.float64)
            cluster_r[cid] = s_host[:rank, None] * np.asarray(
                vh_arr[:rank, :], dtype=np.float64
            )
            cluster_ranks[cid] = rank
            continue

        blocks = [
            cluster_r[child] @ np.asarray(transfers[child], dtype=np.float64)
            for child in children
        ]
        child_ranks = [cluster_ranks[child] for child in children]
        stacked = np.vstack(blocks)
        u_arr, s_arr, vh_arr = _svd_factors(jnp.asarray(stacked, dtype=jnp.float64))
        s_host = np.asarray(s_arr, dtype=np.float64)
        rank = _truncate_rank(s_host, tolerance, min(stacked.shape[0], rank_limit))
        q_host = np.asarray(u_arr[:, :rank], dtype=np.float64)
        offset = 0
        for child, child_rank in zip(children, child_ranks, strict=True):
            child_t[child] = q_host[offset : offset + child_rank, :]
            offset += child_rank
        cluster_r[cid] = s_host[:rank, None] * np.asarray(
            vh_arr[:rank, :], dtype=np.float64
        )
        cluster_ranks[cid] = rank

    return _OrthogonalNestedBasis(
        leaf_q=leaf_q,
        child_t=child_t,
        cluster_r=cluster_r,
        cluster_ranks=cluster_ranks,
    )


def _active_far_clusters(
    tree: ChebyshevClusterTreeData,
    far_pairs: list[tuple[int, int]],
    /,
) -> tuple[int, ...]:
    if not far_pairs:
        return ()
    active: set[int] = set()
    stack: list[int] = []
    for t_id, s_id in far_pairs:
        for cid in (t_id, s_id):
            if cid not in active:
                active.add(cid)
                stack.append(cid)
    while stack:
        cid = stack.pop()
        for child in tree.cluster_children_static[cid]:
            if child not in active:
                active.add(child)
                stack.append(child)
    return tuple(sorted(active))


@dataclass(slots=True)
class _COOAccumulator:
    rows: list[np.ndarray]
    cols: list[np.ndarray]
    vals: list[np.ndarray]


def _add_dense_block(
    accumulator: _COOAccumulator,
    row_indices: np.ndarray,
    col_indices: np.ndarray,
    block: np.ndarray,
    drop_tol: float,
    /,
) -> None:
    keep = block != 0
    if drop_tol > 0.0:
        is_diag = row_indices[:, None] == col_indices[None, :]
        keep = keep & (~(np.abs(block) < drop_tol) | is_diag)
    nz_i, nz_j = np.nonzero(keep)
    if nz_i.size == 0:
        return
    accumulator.rows.append(row_indices[nz_i])
    accumulator.cols.append(col_indices[nz_j])
    accumulator.vals.append(block[nz_i, nz_j])


def _finalize_coo_entries(
    accumulator: _COOAccumulator,
    extended_size: int,
    dtype: np.dtype,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not accumulator.rows:
        return (
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=dtype),
        )
    all_rows = np.concatenate(accumulator.rows)
    all_cols = np.concatenate(accumulator.cols)
    all_vals = np.concatenate(accumulator.vals)
    linear_keys = all_rows.astype(np.int64) * extended_size + all_cols.astype(np.int64)
    order = np.argsort(linear_keys, kind="stable")
    sorted_keys = linear_keys[order]
    sorted_rows = all_rows[order]
    sorted_cols = all_cols[order]
    sorted_vals = all_vals[order]
    is_new = np.empty(sorted_keys.size, dtype=np.bool_)
    is_new[0] = True
    is_new[1:] = sorted_keys[1:] != sorted_keys[:-1]
    starts = np.flatnonzero(is_new)
    rows_np = sorted_rows[starts]
    cols_np = sorted_cols[starts]
    if starts.size == sorted_keys.size:
        vals_np = sorted_vals
    else:
        vals_np = np.add.reduceat(sorted_vals, starts)
    return rows_np, cols_np, vals_np


def _populate_extended_near_and_transfers(
    accumulator: _COOAccumulator,
    tree: ChebyshevClusterTreeData,
    basis: _OrthogonalNestedBasis,
    near_map: dict[tuple[int, int], Array],
    leaf_dof_map: dict[int, np.ndarray],
    active_clusters: tuple[int, ...],
    m_offset: dict[int, int],
    l_offset: dict[int, int],
    extended_size: int,
    channels: int,
    total_shift: float | complex,
    entry_drop_tol: float,
    dtype: np.dtype,
    /,
) -> None:
    n_dof = tree.point_count * channels
    for (t_id, s_id), block_arr in near_map.items():
        _add_dense_block(
            accumulator,
            leaf_dof_map[t_id],
            leaf_dof_map[s_id],
            np.asarray(block_arr, dtype=dtype),
            entry_drop_tol,
        )
    diag_idx = np.arange(n_dof, dtype=np.int32)
    accumulator.rows.append(diag_idx)
    accumulator.cols.append(diag_idx)
    accumulator.vals.append(np.full((n_dof,), total_shift, dtype=dtype))
    if extended_size > n_dof:
        aux_idx = np.arange(n_dof, extended_size, dtype=np.int32)
        accumulator.rows.append(aux_idx)
        accumulator.cols.append(aux_idx)
        accumulator.vals.append(np.ones((aux_idx.size,), dtype=dtype))

    active_set = frozenset(active_clusters)
    eye_ch = np.eye(channels, dtype=np.float64)
    for cid in active_clusters:
        r_c = basis.cluster_ranks[cid] * channels
        m_start = m_offset[cid]
        l_start = l_offset[cid]
        if not tree.cluster_children_static[cid]:
            q_lift = np.kron(basis.leaf_q[cid], eye_ch).astype(dtype)
            dofs = leaf_dof_map[cid]
            _add_dense_block(
                accumulator,
                dofs,
                np.arange(l_start, l_start + r_c, dtype=np.int32),
                q_lift,
                entry_drop_tol,
            )
            _add_dense_block(
                accumulator,
                np.arange(m_start, m_start + r_c, dtype=np.int32),
                dofs,
                -q_lift.T,
                entry_drop_tol,
            )
        parent = tree.cluster_parents_static[cid]
        if parent >= 0 and parent in active_set:
            t_lift = np.kron(basis.child_t[cid], eye_ch).astype(dtype)
            r_p = basis.cluster_ranks[parent] * channels
            m_c = np.arange(m_start, m_start + r_c, dtype=np.int32)
            l_c = np.arange(l_start, l_start + r_c, dtype=np.int32)
            m_p = np.arange(m_offset[parent], m_offset[parent] + r_p, dtype=np.int32)
            l_p = np.arange(l_offset[parent], l_offset[parent] + r_p, dtype=np.int32)
            _add_dense_block(accumulator, m_p, m_c, -t_lift.T, entry_drop_tol)
            _add_dense_block(accumulator, l_c, l_p, -t_lift, entry_drop_tol)


def _populate_extended_m2l(
    accumulator: _COOAccumulator,
    basis: _OrthogonalNestedBasis,
    m2l_map: dict[tuple[int, int], Array],
    m_offset: dict[int, int],
    l_offset: dict[int, int],
    k_nodes: int,
    channels: int,
    entry_drop_tol: float,
    dtype: np.dtype,
    /,
) -> None:
    for (t_id, s_id), c_arr in m2l_map.items():
        c_4d = c_arr.reshape((k_nodes, channels, k_nodes, channels))
        r_t = jnp.asarray(basis.cluster_r[t_id], dtype=c_arr.dtype)
        r_s = jnp.asarray(basis.cluster_r[s_id], dtype=c_arr.dtype)
        c_orth = ein.contract("ak,kobj,lb->aolj", r_t, c_4d, r_s, backend="jax")
        c_mat = np.asarray(c_orth, dtype=dtype).reshape(
            (r_t.shape[0] * channels, r_s.shape[0] * channels)
        )
        l_rows = np.arange(
            l_offset[t_id], l_offset[t_id] + c_mat.shape[0], dtype=np.int32
        )
        m_cols = np.arange(
            m_offset[s_id], m_offset[s_id] + c_mat.shape[1], dtype=np.int32
        )
        _add_dense_block(accumulator, l_rows, m_cols, -c_mat, entry_drop_tol)


def _pack_offsets_and_flat(
    chunks: list[np.ndarray],
    dtype: np.dtype,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.empty((len(chunks) + 1,), dtype=np.int64)
    offsets[0] = 0
    if not chunks:
        return offsets, np.empty((0,), dtype=dtype)
    flat_chunks = [np.ascontiguousarray(chunk, dtype=dtype).ravel() for chunk in chunks]
    cursor = 0
    for idx, chunk in enumerate(flat_chunks):
        cursor += chunk.size
        offsets[idx + 1] = cursor
    return offsets, np.concatenate(flat_chunks)


def _assemble_extended_sparse_map_native(
    tree: ChebyshevClusterTreeData,
    basis: _OrthogonalNestedBasis,
    near_map: dict[tuple[int, int], Array],
    m2l_map: dict[tuple[int, int], Array],
    leaf_dof_map: dict[int, np.ndarray],
    active_clusters: tuple[int, ...],
    m_offset: dict[int, int],
    l_offset: dict[int, int],
    extended_size: int,
    channels: int,
    total_shift: float | complex,
    entry_drop_tolerance: float,
    np_dtype: np.dtype,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    is_complex = bool(np.issubdtype(np_dtype, np.complexfloating))
    n_dof = tree.point_count * channels
    near_r_list = [leaf_dof_map[t_id] for t_id, _s_id in near_map]
    near_c_list = [leaf_dof_map[s_id] for _t_id, s_id in near_map]
    near_v_list = [np.asarray(block, dtype=np_dtype) for block in near_map.values()]
    near_r_off, near_r = _pack_offsets_and_flat(near_r_list, np.dtype(np.int32))
    near_c_off, near_c = _pack_offsets_and_flat(near_c_list, np.dtype(np.int32))
    near_v_off, near_v = _pack_offsets_and_flat(near_v_list, np_dtype)

    active_set = frozenset(active_clusters)
    leaf_dof_list: list[np.ndarray] = []
    leaf_l_starts: list[int] = []
    leaf_m_starts: list[int] = []
    leaf_ranks: list[int] = []
    leaf_q_list: list[np.ndarray] = []
    tr_mc: list[int] = []
    tr_lc: list[int] = []
    tr_mp: list[int] = []
    tr_lp: list[int] = []
    tr_rc: list[int] = []
    tr_rp: list[int] = []
    tr_t_list: list[np.ndarray] = []
    for cid in active_clusters:
        if not tree.cluster_children_static[cid]:
            leaf_dof_list.append(leaf_dof_map[cid])
            leaf_l_starts.append(l_offset[cid])
            leaf_m_starts.append(m_offset[cid])
            leaf_ranks.append(basis.cluster_ranks[cid])
            leaf_q_list.append(basis.leaf_q[cid])
        parent = tree.cluster_parents_static[cid]
        if parent >= 0 and parent in active_set:
            tr_mc.append(m_offset[cid])
            tr_lc.append(l_offset[cid])
            tr_mp.append(m_offset[parent])
            tr_lp.append(l_offset[parent])
            tr_rc.append(basis.cluster_ranks[cid])
            tr_rp.append(basis.cluster_ranks[parent])
            tr_t_list.append(basis.child_t[cid])

    leaf_dof_off, leaf_dofs = _pack_offsets_and_flat(leaf_dof_list, np.dtype(np.int32))
    leaf_q_off, leaf_q = _pack_offsets_and_flat(leaf_q_list, np.dtype(np.float64))
    tr_t_off, tr_t = _pack_offsets_and_flat(tr_t_list, np.dtype(np.float64))

    m2l_l: list[int] = []
    m2l_m: list[int] = []
    m2l_rt_r: list[int] = []
    m2l_rs_r: list[int] = []
    m2l_rt_list: list[np.ndarray] = []
    m2l_rs_list: list[np.ndarray] = []
    m2l_c_list: list[np.ndarray] = []
    for (t_id, s_id), c_arr in m2l_map.items():
        m2l_l.append(l_offset[t_id])
        m2l_m.append(m_offset[s_id])
        m2l_rt_r.append(basis.cluster_ranks[t_id])
        m2l_rs_r.append(basis.cluster_ranks[s_id])
        m2l_rt_list.append(basis.cluster_r[t_id])
        m2l_rs_list.append(basis.cluster_r[s_id])
        m2l_c_list.append(np.asarray(c_arr, dtype=np_dtype))

    m2l_rt_off, m2l_rt = _pack_offsets_and_flat(m2l_rt_list, np.dtype(np.float64))
    m2l_rs_off, m2l_rs = _pack_offsets_and_flat(m2l_rs_list, np.dtype(np.float64))
    m2l_c = np.stack(m2l_c_list, axis=0) if m2l_c_list else np.empty((0,), dtype=np_dtype)

    out = h2_extended_sparse_assemble(
        extended_size=extended_size,
        n_dof=n_dof,
        channels=channels,
        is_complex=is_complex,
        total_shift=total_shift,
        entry_drop_tolerance=entry_drop_tolerance,
        near_row_offsets=near_r_off,
        near_rows=near_r,
        near_col_offsets=near_c_off,
        near_cols=near_c,
        near_val_offsets=near_v_off,
        near_vals=near_v,
        leaf_dof_offsets=leaf_dof_off,
        leaf_dofs=leaf_dofs,
        leaf_l_starts=np.asarray(leaf_l_starts, dtype=np.int32),
        leaf_m_starts=np.asarray(leaf_m_starts, dtype=np.int32),
        leaf_ranks=np.asarray(leaf_ranks, dtype=np.int32),
        leaf_q_offsets=leaf_q_off,
        leaf_q=leaf_q,
        transfer_m_c=np.asarray(tr_mc, dtype=np.int32),
        transfer_l_c=np.asarray(tr_lc, dtype=np.int32),
        transfer_m_p=np.asarray(tr_mp, dtype=np.int32),
        transfer_l_p=np.asarray(tr_lp, dtype=np.int32),
        transfer_r_c=np.asarray(tr_rc, dtype=np.int32),
        transfer_r_p=np.asarray(tr_rp, dtype=np.int32),
        transfer_t_offsets=tr_t_off,
        transfer_t=tr_t,
        k_nodes=tree.nodes_per_cell,
        m2l_l_starts=np.asarray(m2l_l, dtype=np.int32),
        m2l_m_starts=np.asarray(m2l_m, dtype=np.int32),
        m2l_r_t=np.asarray(m2l_rt_r, dtype=np.int32),
        m2l_r_s=np.asarray(m2l_rs_r, dtype=np.int32),
        m2l_rt_offsets=m2l_rt_off,
        m2l_rt=m2l_rt,
        m2l_rs_offsets=m2l_rs_off,
        m2l_rs=m2l_rs,
        m2l_c=m2l_c,
    )
    return out.rows, out.cols, out.vals


def _assemble_extended_sparse_map(
    operator: NestedH2LinearOperator,
    space: ArraySpace,
    basis: _OrthogonalNestedBasis,
    total_shift: float | complex,
    entry_drop_tolerance: float,
    /,
) -> tuple[SparseLinearMap, int, int]:
    tree = operator.source_tree
    channels = operator.output_channels
    n_dof = tree.point_count * channels
    dtype = space.dtype
    np_dtype = np.dtype(dtype)
    m2l_map = _extract_m2l_map(operator)
    near_map = _extract_near_map(operator)
    active_clusters = _active_far_clusters(tree, sorted(m2l_map))

    m_offset: dict[int, int] = {}
    l_offset: dict[int, int] = {}
    cursor = n_dof
    for cid in active_clusters:
        m_offset[cid] = cursor
        cursor += basis.cluster_ranks[cid] * channels
    for cid in active_clusters:
        l_offset[cid] = cursor
        cursor += basis.cluster_ranks[cid] * channels
    extended_size = cursor

    leaf_dof_map = {
        leaf_id: np.asarray(
            [pt * channels + ch for pt in pts for ch in range(channels)], dtype=np.int32
        )
        for leaf_id, pts in zip(
            tree.leaf_ids_static, tree.leaf_point_lists_static, strict=True
        )
    }
    concrete_blocks = all(
        not isinstance(v, jax_core.Tracer) for v in near_map.values()
    ) and all(not isinstance(v, jax_core.Tracer) for v in m2l_map.values())
    if (
        concrete_blocks
        and np_dtype in (np.dtype(np.float64), np.dtype(np.complex128))
        and integral_compute_available()
    ):
        rows_np, cols_np, vals_np = _assemble_extended_sparse_map_native(
            tree,
            basis,
            near_map,
            m2l_map,
            leaf_dof_map,
            active_clusters,
            m_offset,
            l_offset,
            extended_size,
            channels,
            total_shift,
            entry_drop_tolerance,
            np_dtype,
        )
    else:
        accumulator = _COOAccumulator(rows=[], cols=[], vals=[])
        _populate_extended_near_and_transfers(
            accumulator,
            tree,
            basis,
            near_map,
            leaf_dof_map,
            active_clusters,
            m_offset,
            l_offset,
            extended_size,
            channels,
            total_shift,
            entry_drop_tolerance,
            dtype,
        )
        _populate_extended_m2l(
            accumulator,
            basis,
            m2l_map,
            m_offset,
            l_offset,
            tree.nodes_per_cell,
            channels,
            entry_drop_tolerance,
            dtype,
        )
        rows_np, cols_np, vals_np = _finalize_coo_entries(
            accumulator, extended_size, dtype
        )
    relation = EdgeRelation(
        jnp.asarray(cols_np),
        jnp.asarray(rows_np),
        source_size=extended_size,
        target_size=extended_size,
    )
    return SparseLinearMap(relation, jnp.asarray(vals_np)), extended_size, vals_np.size


def _validate_optional_positive_int(value: int | None, name: str, /) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer or None.")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be positive.")
    return result


@final
class ExtendedSparseFormPreconditioner(AbstractPreconditioner, NonTrainableState):
    """Sushnikova–Oseledets (2018) extended sparse form preconditioner for H² operators.

    Lifts ``A + sigma^2 I`` into the equivalent sparse block system over leaf
    values and compressed orthogonalized multipole/local cluster variables
    ``(x, m, l)`` and factors it via ``phydrax.linalg.prepare_sparse_factorization``.
    """

    factorization: PreparedSparseFactorization
    system_size: int = eqx.field(static=True)
    extended_size: int = eqx.field(static=True)
    extended_nnz: int = eqx.field(static=True)
    diagonal_shift: float = eqx.field(static=True)
    compression_tolerance: float = eqx.field(static=True)
    fill_level: int | None = eqx.field(static=True)
    ordering: SparseOrdering = eqx.field(static=True)

    def __init__(
        self,
        operator: NestedH2LinearOperator,
        /,
        *,
        diagonal_shift: float = 0.0,
        compression_tolerance: float = 1.0e-12,
        maximum_extended_rank: int | None = None,
        fill_level: int | None = None,
        drop_tolerance: float = 0.0,
        entry_drop_tolerance: float = 0.0,
        ordering: SparseOrdering = "approximate-minimum-degree",
        allow_pivot_replacement: bool = True,
        replacement_value: float = 1.0e-12,
        max_factor_nnz: int = 2_000_000,
        max_factor_bytes: int = 256 * 1024 * 1024,
        max_symbolic_work: int = 512_000_000,
        preconditioner_id: str | None = None,
    ) -> None:
        space = _require_square_h2(operator, "ExtendedSparseFormPreconditioner")
        shift = float(diagonal_shift)
        comp_tol = float(compression_tolerance)
        entry_drop = float(entry_drop_tolerance)
        if not np.isfinite(shift):
            raise ValueError("diagonal_shift must be finite.")
        if not np.isfinite(comp_tol) or comp_tol <= 0.0:
            raise ValueError("compression_tolerance must be finite and positive.")
        if not np.isfinite(entry_drop) or entry_drop < 0.0:
            raise ValueError("entry_drop_tolerance must be finite and non-negative.")
        rank_cap = _validate_optional_positive_int(
            maximum_extended_rank, "maximum_extended_rank"
        )
        ordering_ = parse(ordering, SparseOrdering, "ordering")
        is_complex = bool(np.issubdtype(space.dtype, np.complexfloating))
        if operator.diagonal_shift is None:
            total_shift: float | complex = complex(shift) if is_complex else shift
        else:
            raw_shift = np.asarray(operator.diagonal_shift).item()
            total_shift = (
                complex(raw_shift) + shift if is_complex else float(raw_shift) + shift
            )
        basis = _build_orthogonal_nested_basis(operator.source_tree, comp_tol, rank_cap)
        extended_map, ext_size, ext_nnz = _assemble_extended_sparse_map(
            operator, space, basis, total_shift, entry_drop
        )
        sparse_policy = SparseFactorizationPolicy(
            "lu",
            ordering=ordering_,
            fill_level=fill_level,
            drop_tolerance=drop_tolerance,
            allow_pivot_replacement=allow_pivot_replacement,
            replacement_value=replacement_value,
            max_factor_nnz=max_factor_nnz,
            max_factor_bytes=max_factor_bytes,
            max_symbolic_work=max_symbolic_work,
        )
        plan = prepare_sparse_factorization(extended_map, sparse_policy)
        factorization = refresh_sparse_factorization(plan, extended_map)

        identifier = (
            canonical_fingerprint(
                {
                    "kind": "h2-extended-sparse-form-preconditioner",
                    "operator": operator.operator_id,
                    "diagonal_shift": shift,
                    "compression_tolerance": comp_tol,
                    "maximum_extended_rank": rank_cap,
                    "fill_level": fill_level,
                    "ordering": ordering_,
                    "extended_size": ext_size,
                    "extended_nnz": ext_nnz,
                }
            )
            if preconditioner_id is None
            else str(preconditioner_id)
        )
        if not identifier:
            raise ValueError("preconditioner_id must be non-empty.")

        self.space = space
        self.properties = PreconditionerProperties(
            linear=True,
            stationary=True,
            self_adjoint=False,
            positive_definite=False,
            evidence={"linear": "construction", "stationary": "construction"},
        )
        self.preconditioner_id = identifier
        self.factorization = factorization
        self.system_size = space.size
        self.extended_size = ext_size
        self.extended_nnz = ext_nnz
        self.diagonal_shift = shift
        self.compression_tolerance = comp_tol
        self.fill_level = fill_level
        self.ordering = ordering_

    @property
    def preparation_failed(self) -> Array:
        success_code = jnp.asarray(
            SparseFactorizationStatus.SUCCESS.value,
            dtype=self.factorization.status.dtype,
        )
        return self.factorization.status != success_code

    def _apply_mode(self, residual: ArrayLike, /, *, adjoint: bool) -> Array:
        coords = self.space.flatten(self.space.validate(residual))
        aux_size = self.extended_size - self.system_size
        extended_rhs = (
            jnp.concatenate((coords, jnp.zeros((aux_size,), dtype=coords.dtype)), axis=0)
            if aux_size > 0
            else coords
        )
        solved = self.factorization.solve(extended_rhs, adjoint=adjoint)
        success_code = jnp.asarray(
            SparseFactorizationStatus.SUCCESS.value,
            dtype=solved.status.dtype,
        )
        value = eqx.error_if(
            solved.value,
            solved.status != success_code,
            "ExtendedSparseFormPreconditioner solve failed; inspect factorization status.",
        )
        return jnp.asarray(self.space.unflatten(value[: self.system_size]))

    def apply(
        self,
        residual: ArrayLike,
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> Array:
        del iteration
        return self._apply_mode(residual, adjoint=False)

    def apply_adjoint(
        self,
        residual: ArrayLike,
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> Array:
        del iteration
        return self._apply_mode(residual, adjoint=True)

    def cost_for(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy | None = None,
    ) -> PreconditionerCostEstimate:
        del materialization
        return _preconditioner_cost_estimate(
            self,
            setup_operator,
            apply_workspace_multiplier=4,
            reason="extended sparse LU factors and auxiliary (x, m, l) workspace",
        )


def _knn_stencils(points: Array, stencil_size: int, /) -> Array:
    """Compute exact k-nearest neighbor stencil indices with self always at slot 0."""
    n_pts = points.shape[0]
    chunks: list[Array] = []
    for start in range(0, n_pts, _KNN_CHUNK_SIZE):
        stop = min(start + _KNN_CHUNK_SIZE, n_pts)
        rows = jnp.arange(start, stop, dtype=jnp.int32)
        diff = points[start:stop, None, :] - points[None, :, :]
        dist2 = jnp.sum(diff * diff, axis=-1)
        is_self = rows[:, None] == jnp.arange(n_pts, dtype=jnp.int32)[None, :]
        dist2 = jnp.where(is_self, -1.0, dist2)
        _, idx = jax.lax.top_k(-dist2, stencil_size)
        chunks.append(idx.astype(jnp.int32))
    return jnp.concatenate(chunks, axis=0)


def _polynomial_exponents(dimension: int, degree: int, /) -> tuple[tuple[int, ...], ...]:
    if degree < 0:
        return ()
    exponents: list[tuple[int, ...]] = [(0,) * dimension]
    for deg in range(1, degree + 1):
        for axes in combinations_with_replacement(range(dimension), deg):
            counts = [0] * dimension
            for axis in axes:
                counts[axis] += 1
            exponents.append(tuple(counts))
    return tuple(exponents)


def _evaluate_local_monomials(
    stencil_points: Array,
    exponents: tuple[tuple[int, ...], ...],
    dtype: jnp.dtype,
    /,
) -> Array:
    center = stencil_points[0:1, :]
    rel = stencil_points - center
    dists = jnp.sqrt(jnp.sum(rel * rel, axis=-1))
    scale = jnp.maximum(jnp.max(dists), 1.0e-12)
    scaled = rel / scale
    columns: list[Array] = []
    for exp in exponents:
        col = jnp.ones((stencil_points.shape[0],), dtype=dtype)
        for axis, power in enumerate(exp):
            if power > 0:
                col = col * (scaled[:, axis].astype(dtype) ** power)
        columns.append(col)
    return jnp.stack(columns, axis=-1)


def _solve_cardinal_systems(
    matrices: Array,
    rhs: Array,
    /,
) -> tuple[Array, Array]:
    """Solve batched local cardinal systems via ``phydrax.linalg`` (no raw solve)."""
    local_dim = matrices.shape[-1]
    if local_dim <= 4:
        plan = SmallLinearSolvePlan(local_dim)
        result = solve_small_linear(plan, matrices, rhs)
        return result.value, ~result.successful
    factorization = prepare_local_block_factorization(matrices, positive_definite=False)
    solved = solve_local_blocks_detailed(factorization, rhs)
    return solved.value, solved.failed_blocks


def _validate_cardinal_parameters(
    n_pts: int,
    stencil_size: int,
    polynomial_degree: int,
    diagonal_shift: float,
    regularization: float,
    /,
) -> tuple[int, int, float, float]:
    if isinstance(stencil_size, bool) or not isinstance(stencil_size, Integral):
        raise TypeError("stencil_size must be an integer.")
    k = int(stencil_size)
    if k < 1 or k > n_pts:
        raise ValueError(f"stencil_size must satisfy 1 <= stencil_size <= {n_pts}.")
    if isinstance(polynomial_degree, bool) or not isinstance(polynomial_degree, Integral):
        raise TypeError("polynomial_degree must be an integer.")
    poly_deg = int(polynomial_degree)
    if poly_deg < -1 or poly_deg > 2:
        raise ValueError("polynomial_degree must be in {-1, 0, 1, 2}.")
    shift = float(diagonal_shift)
    reg = float(regularization)
    if not np.isfinite(shift):
        raise ValueError("diagonal_shift must be finite.")
    if not np.isfinite(reg) or reg < 0.0:
        raise ValueError("regularization must be finite and non-negative.")
    return k, poly_deg, shift, reg


def _probe_square_kernel(
    pts: Array,
    kernel: KernelCallable,
    /,
) -> tuple[bool, int, jnp.dtype]:
    probe = jnp.asarray(kernel(pts[:1], pts[:1]))
    value_dtype = (
        probe.dtype
        if jnp.issubdtype(probe.dtype, jnp.inexact)
        else jnp.dtype(jnp.float64)
    )
    if probe.ndim == 2 and probe.shape == (1, 1):
        return True, 1, value_dtype
    if (
        probe.ndim == 4
        and probe.shape[:2] == (1, 1)
        and probe.shape[2] == probe.shape[3]
        and probe.shape[2] > 0
    ):
        return False, probe.shape[2], value_dtype
    raise ValueError(
        "CardinalRBFPreconditioner requires a square scalar (M, N) or "
        f"matrix-valued (M, N, c, c) kernel; got probe shape {probe.shape}."
    )


def _compute_cardinal_weights(
    pts: Array,
    kernel: KernelCallable,
    stencil_indices: Array,
    exponents: tuple[tuple[int, ...], ...],
    scalar_kernel: bool,
    channels: int,
    diag_shift_total: float,
    value_dtype: jnp.dtype,
    /,
) -> tuple[Array, Array]:
    n_pts = pts.shape[0]
    k = stencil_indices.shape[1]
    q_scalar = len(exponents)
    kc = k * channels
    qc = q_scalar * channels
    local_dim = kc + qc
    diag_total = jnp.asarray(diag_shift_total, dtype=value_dtype)
    eye_kc = jnp.eye(kc, dtype=value_dtype)
    eye_ch = jnp.eye(channels, dtype=value_dtype)

    def build_local_matrix(idx_row: Array) -> Array:
        s_pts = pts[idx_row]
        block4 = _evaluate_kernel_block_4d(
            kernel, s_pts, s_pts, scalar_kernel, channels, channels, value_dtype
        )
        k_mat = jnp.transpose(block4, (0, 2, 1, 3)).reshape((kc, kc))
        k_t = jnp.swapaxes(k_mat, -1, -2) + diag_total * eye_kc
        if q_scalar == 0:
            return k_t
        p_scalar = _evaluate_local_monomials(s_pts, exponents, value_dtype)
        p_mat = jnp.kron(p_scalar, eye_ch)
        zero_q = jnp.zeros((qc, qc), dtype=value_dtype)
        top = jnp.concatenate((k_t, p_mat), axis=1)
        bot = jnp.concatenate((jnp.swapaxes(p_mat, -1, -2), zero_q), axis=1)
        return jnp.concatenate((top, bot), axis=0)

    local_matrices = jax.vmap(build_local_matrix)(stencil_indices)
    e0 = jnp.zeros((local_dim, channels), dtype=value_dtype).at[:channels, :].set(eye_ch)
    local_rhs = jnp.broadcast_to(e0[None, :, :], (n_pts, local_dim, channels))
    solution, failed = _solve_cardinal_systems(local_matrices, local_rhs)
    weights = jnp.swapaxes(
        solution[:, :kc, :].reshape((n_pts, k, channels, channels)), -1, -2
    )
    return weights, failed


@final
class CardinalRBFPreconditioner(AbstractPreconditioner, NonTrainableState):
    """Local cardinal-function RBF preconditioner (Beatson–Cherrie–Mouat).

    For each point ``i``, solves the local ``(k c + q c) x (k c + q c)``
    augmented stencil system via batched ``phydrax.linalg`` solvers to obtain
    sparse cardinal weights ``w_i`` applied in ``O(k N)`` via gather-contract.
    """

    stencil_indices: Array
    weights: Array
    failed_stencils: Array
    stencil_size: int = eqx.field(static=True)
    polynomial_degree: int = eqx.field(static=True)
    diagonal_shift: float = eqx.field(static=True)
    scalar_kernel: bool = eqx.field(static=True)
    channels: int = eqx.field(static=True)

    def __init__(
        self,
        points: ArrayLike,
        kernel: KernelCallable,
        /,
        *,
        stencil_size: int = 16,
        diagonal_shift: float = 0.0,
        polynomial_degree: int = -1,
        regularization: float = 0.0,
        preconditioner_id: str | None = None,
    ) -> None:
        if not callable(kernel):
            raise TypeError("kernel must be callable.")
        pts_host = _normalize_points(points, "points")
        n_pts, dim = pts_host.shape
        k, poly_deg, shift, reg = _validate_cardinal_parameters(
            n_pts, stencil_size, polynomial_degree, diagonal_shift, regularization
        )
        pts = jnp.asarray(pts_host, dtype=jnp.float64)
        scalar_kernel, channels, value_dtype = _probe_square_kernel(pts, kernel)
        exponents = _polynomial_exponents(dim, poly_deg)
        if len(exponents) > 0 and k <= len(exponents):
            raise ValueError(
                f"stencil_size ({k}) must exceed polynomial basis size ({len(exponents)})."
            )
        stencil_indices = _knn_stencils(pts, k)
        weights, failed = _compute_cardinal_weights(
            pts,
            kernel,
            stencil_indices,
            exponents,
            scalar_kernel,
            channels,
            shift + reg,
            value_dtype,
        )
        if not isinstance(failed, jax_core.Tracer) and bool(jnp.any(failed)):
            raise ValueError(
                "CardinalRBFPreconditioner encountered a singular local RBF stencil; "
                "increase diagonal_shift, regularization, or stencil_size."
            )

        space_shape = (n_pts,) if scalar_kernel else (n_pts, channels)
        space = ArraySpace(space_shape, dtype=value_dtype)
        identifier = (
            canonical_fingerprint(
                {
                    "kind": "cardinal-rbf-preconditioner",
                    "space": space.space_id,
                    "points_digest": array_bytes_digest(pts_host),
                    "weights_identity": _content_identity(weights),
                    "stencil_size": k,
                    "polynomial_degree": poly_deg,
                    "diagonal_shift": shift,
                    "regularization": reg,
                }
            )
            if preconditioner_id is None
            else str(preconditioner_id)
        )
        if not identifier:
            raise ValueError("preconditioner_id must be non-empty.")

        self.space = space
        self.properties = PreconditionerProperties(
            linear=True,
            stationary=True,
            self_adjoint=False,
            positive_definite=False,
            evidence={"linear": "construction", "stationary": "construction"},
        )
        self.preconditioner_id = identifier
        self.stencil_indices = stencil_indices
        self.weights = weights
        self.failed_stencils = failed
        self.stencil_size = k
        self.polynomial_degree = poly_deg
        self.diagonal_shift = shift
        self.scalar_kernel = scalar_kernel
        self.channels = channels

    @property
    def preparation_failed(self) -> Array:
        return jnp.any(self.failed_stencils)

    def _output_shape(self) -> tuple[int, ...]:
        n_pts = self.stencil_indices.shape[0]
        return (n_pts,) if self.scalar_kernel else (n_pts, self.channels)

    def apply(
        self,
        residual: ArrayLike,
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> Array:
        del iteration
        validated = jnp.asarray(self.space.validate(residual))
        reshaped = validated.reshape((self.stencil_indices.shape[0], self.channels))
        gathered = reshaped[self.stencil_indices]
        image = ein.contract("nkab,nkb->na", self.weights, gathered, backend="jax")
        image = eqx.error_if(
            image,
            self.preparation_failed,
            "CardinalRBFPreconditioner preparation failed on one or more stencils.",
        )
        return image.reshape(self._output_shape())

    def apply_adjoint(
        self,
        residual: ArrayLike,
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> Array:
        del iteration
        validated = jnp.asarray(self.space.validate(residual))
        reshaped = validated.reshape((self.stencil_indices.shape[0], self.channels))
        contrib = ein.contract(
            "nkab,na->nkb", jnp.conj(self.weights), reshaped, backend="jax"
        )
        image = jnp.zeros_like(reshaped).at[self.stencil_indices].add(contrib)
        image = eqx.error_if(
            image,
            self.preparation_failed,
            "CardinalRBFPreconditioner preparation failed on one or more stencils.",
        )
        return image.reshape(self._output_shape())

    def cost_for(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy | None = None,
    ) -> PreconditionerCostEstimate:
        del materialization
        return _preconditioner_cost_estimate(
            self,
            setup_operator,
            apply_workspace_multiplier=2,
            reason="sparse cardinal stencil weights and gather-contract workspace",
        )


# ---------------------------------------------------------------------------
# Hierarchical H² Cholesky factorization & log-determinant (pure JAX / JIT)
# ---------------------------------------------------------------------------


@final
class _H2EliminationStep(StrictModule):
    cluster_id: int = eqx.field(static=True)
    cholesky_factor: Array
    neighbor_keys: tuple[_ActiveKey, ...] = eqx.field(static=True)
    multipliers: tuple[Array, ...]


@final
class _H2LevelFactor(StrictModule):
    depth: int = eqx.field(static=True)
    level_clusters: tuple[int, ...] = eqx.field(static=True)
    orthogonal_bases: tuple[Array | None, ...]
    interior_sizes: tuple[int, ...] = eqx.field(static=True)
    skeleton_sizes: tuple[int, ...] = eqx.field(static=True)
    steps: tuple[_H2EliminationStep, ...]
    parent_merges: tuple[tuple[int, tuple[int, ...], tuple[int, ...]], ...] = eqx.field(
        static=True
    )


def _complete_orthogonal_split(
    basis_u: Array,
    /,
) -> tuple[Array | None, Array, int, int]:
    """Split ``basis_u`` (n x k_cols) into ``Q = [Q_int, Q_skel]`` and ``R`` via complete QR."""
    n_rows, k_cols = basis_u.shape
    if n_rows <= k_cols:
        return None, basis_u, 0, n_rows
    q_qr, r_qr = jnp.linalg.qr(basis_u, mode="complete")
    q_skel = q_qr[:, :k_cols]
    q_int = q_qr[:, k_cols:]
    r_mat = r_qr[:k_cols, :]
    m_int = n_rows - k_cols
    return jnp.concatenate((q_int, q_skel), axis=1), r_mat, m_int, k_cols


def _check_block_hermitian_cholesky(
    block: Array,
    sym_tol: float,
    /,
) -> tuple[Array, Array, Array]:
    """Validate Hermiticity, compute Cholesky via ``phydrax.linalg``, and return logdet."""
    real_dtype = jnp.empty((), dtype=block.dtype).real.dtype
    scale = jnp.maximum(jnp.max(jnp.abs(block)), jnp.asarray(1.0, dtype=real_dtype))
    asym = jnp.max(jnp.abs(block - jnp.conj(block.T)))
    hermitian_ok = asym <= jnp.asarray(sym_tol, dtype=real_dtype) * scale
    finite_ok = jnp.all(jnp.isfinite(block))
    sym_block = 0.5 * (block + jnp.conj(block.T))
    factor, chol_invalid = _cholesky_factor(sym_block)
    diag = jnp.real(jnp.diagonal(factor, axis1=-2, axis2=-1))
    diag_ok = jnp.all(jnp.isfinite(diag) & (diag > 0.0))
    invalid = (~hermitian_ok) | (~finite_ok) | chol_invalid | (~diag_ok)
    safe_diag = jnp.where(diag > 0.0, diag, jnp.asarray(1.0, dtype=real_dtype))
    logdet_part = 2.0 * jnp.sum(jnp.log(safe_diag))
    safe_factor = jnp.where(invalid, jnp.eye(block.shape[0], dtype=block.dtype), factor)
    return safe_factor, logdet_part, invalid


def _cluster_split_parts(
    cid: int,
    level_set: frozenset[int],
    interior_sizes: dict[int, int],
    /,
) -> list[tuple[_ActiveKey, slice]]:
    if cid not in level_set:
        return [(("leaf", cid), slice(None))]
    m_int = interior_sizes[cid]
    if m_int > 0:
        return [(("int", cid), slice(0, m_int)), (("skel", cid), slice(m_int, None))]
    return [(("skel", cid), slice(None))]


def _split_level_active_blocks(
    active_blocks: dict[tuple[int, int], Array],
    level_set: frozenset[int],
    interior_sizes: dict[int, int],
    /,
) -> dict[tuple[_ActiveKey, _ActiveKey], Array]:
    split: dict[tuple[_ActiveKey, _ActiveKey], Array] = {}
    for (t_id, s_id), mat in active_blocks.items():
        t_parts = _cluster_split_parts(t_id, level_set, interior_sizes)
        s_parts = _cluster_split_parts(s_id, level_set, interior_sizes)
        for t_key, t_sl in t_parts:
            for s_key, s_sl in s_parts:
                split[(t_key, s_key)] = mat[t_sl, s_sl]
    return split


def _symmetric_offdiag_block(
    a_ui: Array | None,
    a_iu: Array | None,
    sym_tol: float,
    real_dtype: jnp.dtype,
    /,
) -> tuple[Array, Array]:
    if a_ui is not None and a_iu is not None:
        scale = jnp.maximum(jnp.max(jnp.abs(a_ui)), jnp.asarray(1.0, dtype=real_dtype))
        asym = jnp.max(jnp.abs(a_ui - jnp.conj(a_iu.T)))
        bad = asym > jnp.asarray(sym_tol, dtype=real_dtype) * scale
        return 0.5 * (a_ui + jnp.conj(a_iu.T)), bad
    if a_ui is not None:
        return a_ui, jnp.asarray(False, dtype=jnp.bool_)
    if a_iu is not None:
        return jnp.conj(a_iu.T), jnp.asarray(False, dtype=jnp.bool_)
    raise RuntimeError("Missing neighbor block during H2 elimination.")


def _eliminate_level_interiors(
    split_blocks: dict[tuple[_ActiveKey, _ActiveKey], Array],
    level_clusters: tuple[int, ...],
    interior_sizes: dict[int, int],
    sym_tol: float,
    logdet_acc: Array,
    any_invalid: Array,
    /,
) -> tuple[
    dict[tuple[_ActiveKey, _ActiveKey], Array],
    tuple[_H2EliminationStep, ...],
    Array,
    Array,
]:
    steps: list[_H2EliminationStep] = []
    real_dtype = logdet_acc.dtype
    row_neighbors: dict[_ActiveKey, set[_ActiveKey]] = {}
    col_neighbors: dict[_ActiveKey, set[_ActiveKey]] = {}
    for row_key, col_key in split_blocks:
        row_neighbors.setdefault(row_key, set()).add(col_key)
        col_neighbors.setdefault(col_key, set()).add(row_key)
    for cid in level_clusters:
        if interior_sizes[cid] == 0:
            continue
        i_key: _ActiveKey = ("int", cid)
        chol_i, logdet_part, inv_i = _check_block_hermitian_cholesky(
            split_blocks.pop((i_key, i_key)), sym_tol
        )
        logdet_acc = logdet_acc + logdet_part
        any_invalid = any_invalid | inv_i

        in_neighbors = col_neighbors.pop(i_key, set())
        out_neighbors = row_neighbors.pop(i_key, set())
        neighbors = sorted((in_neighbors | out_neighbors) - {i_key})
        multipliers: list[Array] = []
        for nbr in neighbors:
            nbr_rows = row_neighbors.get(nbr)
            if nbr_rows is not None:
                nbr_rows.discard(i_key)
            nbr_cols = col_neighbors.get(nbr)
            if nbr_cols is not None:
                nbr_cols.discard(i_key)
            a_ui_sym, bad_sym = _symmetric_offdiag_block(
                split_blocks.pop((nbr, i_key), None),
                split_blocks.pop((i_key, nbr), None),
                sym_tol,
                real_dtype,
            )
            any_invalid = any_invalid | bad_sym
            solved_h = jsp.linalg.solve_triangular(
                chol_i, jnp.conj(a_ui_sym.T), lower=True
            )
            multipliers.append(jnp.conj(solved_h.T))

        for u_idx, u_key in enumerate(neighbors):
            w_u = multipliers[u_idx]
            for v_idx, v_key in enumerate(neighbors):
                update = w_u @ jnp.conj(multipliers[v_idx].T)
                existing = split_blocks.get((u_key, v_key))
                if existing is None:
                    split_blocks[(u_key, v_key)] = -update
                    row_neighbors.setdefault(u_key, set()).add(v_key)
                    col_neighbors.setdefault(v_key, set()).add(u_key)
                else:
                    split_blocks[(u_key, v_key)] = existing - update
        steps.append(
            _H2EliminationStep(
                cluster_id=cid,
                cholesky_factor=chol_i,
                neighbor_keys=tuple(neighbors),
                multipliers=tuple(multipliers),
            )
        )
    return split_blocks, tuple(steps), logdet_acc, any_invalid


def _merge_children_to_parents(
    active_blocks: dict[tuple[int, int], Array],
    cur_basis: dict[int, Array],
    cur_sizes: dict[int, int],
    level_clusters: tuple[int, ...],
    tree: ChebyshevClusterTreeData,
    transfers: dict[int, Array],
    channels: int,
    dtype: jnp.dtype,
    /,
) -> tuple[
    dict[tuple[int, int], Array],
    dict[int, Array],
    dict[int, int],
    tuple[tuple[int, tuple[int, ...], tuple[int, ...]], ...],
]:
    level_set = frozenset(level_clusters)
    parents_map: dict[int, list[int]] = {}
    for cid in level_clusters:
        parents_map.setdefault(tree.cluster_parents_static[cid], []).append(cid)

    parent_merges: list[tuple[int, tuple[int, ...], tuple[int, ...]]] = []
    child_to_parent_slice: dict[int, tuple[int, int, int]] = {}
    new_sizes = {cid: size for cid, size in cur_sizes.items() if cid not in level_set}
    new_basis = {cid: basis for cid, basis in cur_basis.items() if cid not in level_set}
    eye_ch = jnp.eye(channels, dtype=dtype)

    for parent_id in sorted(parents_map):
        child_ids = tuple(
            cid for cid in tree.cluster_children_static[parent_id] if cid in level_set
        )
        child_sizes = tuple(cur_sizes[cid] for cid in child_ids)
        parent_merges.append((parent_id, child_ids, child_sizes))
        offset = 0
        basis_parts: list[Array] = []
        for cid, size in zip(child_ids, child_sizes, strict=True):
            child_to_parent_slice[cid] = (parent_id, offset, offset + size)
            offset += size
            t_lift = jnp.kron(transfers[cid].astype(dtype), eye_ch)
            basis_parts.append(cur_basis[cid] @ t_lift)
        new_sizes[parent_id] = offset
        new_basis[parent_id] = jnp.concatenate(basis_parts, axis=0)

    merged_blocks: dict[tuple[int, int], Array] = {}
    for (t_id, s_id), block in active_blocks.items():
        new_t, t0, t1 = child_to_parent_slice.get(t_id, (t_id, 0, cur_sizes[t_id]))
        new_s, s0, s1 = child_to_parent_slice.get(s_id, (s_id, 0, cur_sizes[s_id]))
        key = (new_t, new_s)
        acc = merged_blocks.get(key)
        if acc is None:
            acc = jnp.zeros((new_sizes[new_t], new_sizes[new_s]), dtype=dtype)
        merged_blocks[key] = acc.at[t0:t1, s0:s1].add(block)

    return merged_blocks, new_basis, new_sizes, tuple(parent_merges)


def _apply_level_orthogonal_congruence(
    active_blocks: dict[tuple[int, int], Array],
    cur_basis: dict[int, Array],
    level_clusters: tuple[int, ...],
    /,
) -> tuple[list[Array | None], dict[int, int], dict[int, int], int]:
    row_neighbors: dict[int, list[int]] = {}
    col_neighbors: dict[int, list[int]] = {}
    for t_id, s_id in active_blocks:
        row_neighbors.setdefault(t_id, []).append(s_id)
        col_neighbors.setdefault(s_id, []).append(t_id)
    q_list: list[Array | None] = []
    int_sizes: dict[int, int] = {}
    skel_sizes: dict[int, int] = {}
    max_int = 0
    for cid in level_clusters:
        q_full, r_mat, m_int, k_skel = _complete_orthogonal_split(cur_basis[cid])
        q_list.append(q_full)
        int_sizes[cid] = m_int
        skel_sizes[cid] = k_skel
        cur_basis[cid] = r_mat
        if m_int == 0 or q_full is None:
            continue
        max_int = max(max_int, m_int)
        q_h = jnp.conj(q_full.T)
        for s_id in row_neighbors.get(cid, ()):
            active_blocks[(cid, s_id)] = q_h @ active_blocks[(cid, s_id)]
        for t_id in col_neighbors.get(cid, ()):
            active_blocks[(t_id, cid)] = active_blocks[(t_id, cid)] @ q_full
    return q_list, int_sizes, skel_sizes, max_int


def _forward_level_solve(
    level: _H2LevelFactor,
    vec: dict[int, Array],
    z_saved: dict[tuple[int, int], Array],
    work_dtype: jnp.dtype,
    /,
) -> dict[int, Array]:
    active: dict[_ActiveKey, Array] = {}
    for cid, q_mat, m_int in zip(
        level.level_clusters,
        level.orthogonal_bases,
        level.interior_sizes,
        strict=True,
    ):
        cur = vec.pop(cid)
        if m_int > 0 and q_mat is not None:
            rotated = jnp.conj(q_mat.astype(work_dtype).T) @ cur
            active[("int", cid)] = rotated[:m_int, :]
            active[("skel", cid)] = rotated[m_int:, :]
        else:
            active[("skel", cid)] = cur
    untouched = tuple(sorted(vec))
    for uid in untouched:
        active[("leaf", uid)] = vec.pop(uid)

    for step in level.steps:
        z_i = jsp.linalg.solve_triangular(
            step.cholesky_factor.astype(work_dtype),
            active[("int", step.cluster_id)],
            lower=True,
        )
        z_saved[(level.depth, step.cluster_id)] = z_i
        for nbr_key, w_u in zip(step.neighbor_keys, step.multipliers, strict=True):
            active[nbr_key] = active[nbr_key] - w_u.astype(work_dtype) @ z_i

    next_vec = {uid: active[("leaf", uid)] for uid in untouched}
    for parent_id, child_ids, _child_sizes in level.parent_merges:
        next_vec[parent_id] = jnp.concatenate(
            [active[("skel", cid)] for cid in child_ids], axis=0
        )
    return next_vec


def _backward_level_solve(
    level: _H2LevelFactor,
    x_vec: dict[int, Array],
    z_saved: dict[tuple[int, int], Array],
    work_dtype: jnp.dtype,
    /,
) -> dict[int, Array]:
    active_x: dict[_ActiveKey, Array] = {}
    merged_parents = frozenset(merge[0] for merge in level.parent_merges)
    untouched_x = tuple(sorted(uid for uid in x_vec if uid not in merged_parents))
    for uid in untouched_x:
        active_x[("leaf", uid)] = x_vec.pop(uid)
    for parent_id, child_ids, child_sizes in level.parent_merges:
        parent_val = x_vec.pop(parent_id)
        offset = 0
        for cid, size in zip(child_ids, child_sizes, strict=True):
            active_x[("skel", cid)] = parent_val[offset : offset + size, :]
            offset += size

    for step in reversed(level.steps):
        rhs_i = z_saved[(level.depth, step.cluster_id)]
        for nbr_key, w_u in zip(step.neighbor_keys, step.multipliers, strict=True):
            rhs_i = rhs_i - jnp.conj(w_u.astype(work_dtype).T) @ active_x[nbr_key]
        active_x[("int", step.cluster_id)] = jsp.linalg.solve_triangular(
            jnp.conj(step.cholesky_factor.astype(work_dtype).T),
            rhs_i,
            lower=False,
        )

    next_x = {uid: active_x[("leaf", uid)] for uid in untouched_x}
    for cid, q_mat, m_int in zip(
        level.level_clusters,
        level.orthogonal_bases,
        level.interior_sizes,
        strict=True,
    ):
        if m_int > 0 and q_mat is not None:
            stacked = jnp.concatenate(
                (active_x[("int", cid)], active_x[("skel", cid)]), axis=0
            )
            next_x[cid] = q_mat.astype(work_dtype) @ stacked
        else:
            next_x[cid] = active_x[("skel", cid)]
    return next_x


@final
class H2CholeskyFactor(StrictModule):
    """Hierarchical orthogonal-complement block Cholesky factor of an SPD H² operator."""

    levels: tuple[_H2LevelFactor, ...]
    root_cholesky: Array
    logdet: Array
    sign: Array
    successful: Array
    diagonal_shift: Array
    space: ArraySpace
    leaf_ids_static: tuple[int, ...] = eqx.field(static=True)
    leaf_point_lists_static: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    leaf_depths_static: tuple[int, ...] = eqx.field(static=True)
    scalar_kernel: bool = eqx.field(static=True)
    channels: int = eqx.field(static=True)
    maximum_factor_block_size: int = eqx.field(static=True)
    factor_id: str = eqx.field(static=True)

    def _prepare_rhs(self, rhs: ArrayLike, /) -> tuple[Array, tuple[int, ...], jnp.dtype]:
        raw = jnp.asarray(rhs)
        prefix = self.space.shape
        if raw.ndim < len(prefix) or raw.shape[: len(prefix)] != prefix:
            raise ValueError(f"rhs must begin with shape {prefix}; got {raw.shape}.")
        rhs_shape = raw.shape[len(prefix) :]
        rhs_cols = prod(rhs_shape) if rhs_shape else 1
        work_dtype = jnp.result_type(raw.dtype, self.space.dtype)
        flat = raw.astype(work_dtype).reshape((self.space.size, rhs_cols))
        return flat, tuple(rhs_shape), work_dtype

    def _pack_leaf_vectors(self, flat: Array, /) -> dict[int, Array]:
        ch = self.channels
        return {
            leaf_id: flat[
                jnp.asarray(
                    [pt * ch + c for pt in pts for c in range(ch)], dtype=jnp.int32
                ),
                :,
            ]
            for leaf_id, pts in zip(
                self.leaf_ids_static, self.leaf_point_lists_static, strict=True
            )
        }

    def _scatter_leaf_vectors(
        self,
        x_vec: dict[int, Array],
        rhs_cols: int,
        dtype: jnp.dtype,
        /,
    ) -> Array:
        out = jnp.zeros((self.space.size, rhs_cols), dtype=dtype)
        ch = self.channels
        for leaf_id, pts in zip(
            self.leaf_ids_static, self.leaf_point_lists_static, strict=True
        ):
            dofs = jnp.asarray(
                [pt * ch + c for pt in pts for c in range(ch)], dtype=jnp.int32
            )
            out = out.at[dofs, :].set(x_vec[leaf_id])
        return out

    def solve(self, rhs: ArrayLike, /) -> Array:
        """Solve ``(A + sigma^2 I) x = rhs`` using forward and backward hierarchical passes."""
        flat, rhs_shape, work_dtype = self._prepare_rhs(rhs)
        vec = self._pack_leaf_vectors(flat)
        z_saved: dict[tuple[int, int], Array] = {}
        for level in self.levels:
            vec = _forward_level_solve(level, vec, z_saved, work_dtype)
        root_chol = self.root_cholesky.astype(work_dtype)
        z_root = jsp.linalg.solve_triangular(root_chol, vec[0], lower=True)
        x_vec: dict[int, Array] = {
            0: jsp.linalg.solve_triangular(jnp.conj(root_chol.T), z_root, lower=False)
        }
        for level in reversed(self.levels):
            x_vec = _backward_level_solve(level, x_vec, z_saved, work_dtype)
        solution = self._scatter_leaf_vectors(x_vec, flat.shape[1], work_dtype)
        checked_solution = jnp.where(
            self.successful, solution, jnp.full_like(solution, jnp.nan)
        )
        return checked_solution.reshape(self.space.shape + rhs_shape)

    def as_preconditioner(self, /) -> H2CholeskyPreconditioner:
        """Wrap this SPD hierarchical Cholesky factor as an ``AbstractPreconditioner``."""
        return H2CholeskyPreconditioner(self)


@final
class H2CholeskyPreconditioner(AbstractPreconditioner, NonTrainableState):
    """SPD ``AbstractPreconditioner`` backed by an ``H2CholeskyFactor``."""

    factor: H2CholeskyFactor

    def __init__(
        self,
        factor: H2CholeskyFactor,
        /,
        *,
        preconditioner_id: str | None = None,
    ) -> None:
        if not isinstance(factor, H2CholeskyFactor):
            raise TypeError("factor must be an H2CholeskyFactor.")
        identifier = (
            canonical_fingerprint(
                {"kind": "h2-cholesky-preconditioner", "factor": factor.factor_id}
            )
            if preconditioner_id is None
            else str(preconditioner_id)
        )
        if not identifier:
            raise ValueError("preconditioner_id must be non-empty.")
        self.space = factor.space
        self.properties = PreconditionerProperties(
            linear=True,
            stationary=True,
            self_adjoint=True,
            positive_definite=True,
            evidence={
                "linear": "construction",
                "stationary": "construction",
                "self_adjoint": "construction",
                "positive_definite": "construction",
            },
        )
        self.preconditioner_id = identifier
        self.factor = factor

    @property
    def preparation_failed(self) -> Array:
        return ~self.factor.successful

    def apply(
        self,
        residual: ArrayLike,
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> Array:
        del iteration
        return self.factor.solve(self.space.validate(residual))

    def apply_adjoint(
        self,
        residual: ArrayLike,
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> Array:
        del iteration
        return self.factor.solve(self.space.validate(residual))

    def cost_for(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy | None = None,
    ) -> PreconditionerCostEstimate:
        del materialization
        return _preconditioner_cost_estimate(
            self,
            setup_operator,
            apply_workspace_multiplier=2,
            reason="hierarchical H2 Cholesky factors and forward/backward solve workspace",
        )


@final
class H2CholeskyResult(StrictModule):
    """Hierarchical H² Cholesky factorization result with log-determinant and solve."""

    factor: H2CholeskyFactor
    logdet: Array
    sign: Array
    relative_residual: Array
    successful: Array

    @property
    def solve_fn(self) -> Callable[[ArrayLike], Array]:
        return self.factor.solve

    def solve(self, rhs: ArrayLike, /) -> Array:
        return self.factor.solve(rhs)


def _normalize_m2l_to_active_depths(
    m2l_map: dict[tuple[int, int], Array],
    tree: ChebyshevClusterTreeData,
    transfers: dict[int, Array],
    channels: int,
    dtype: jnp.dtype,
    /,
) -> dict[int, list[tuple[int, int, Array]]]:
    """Push cross-depth internal M2L edges down so both endpoints are active together."""
    eye_ch = jnp.eye(channels, dtype=dtype)
    pending = {pair: mat.astype(dtype) for pair, mat in m2l_map.items()}
    normalized: dict[tuple[int, int], Array] = {}
    while pending:
        (t_id, s_id), c_mat = pending.popitem()
        d_t = tree.cluster_depths_static[t_id]
        d_s = tree.cluster_depths_static[s_id]
        if d_t < d_s and tree.cluster_children_static[t_id]:
            for child in tree.cluster_children_static[t_id]:
                t_lift = jnp.kron(transfers[child].astype(dtype), eye_ch)
                pushed = t_lift @ c_mat
                prev = pending.get((child, s_id))
                pending[(child, s_id)] = pushed if prev is None else prev + pushed
        elif d_s < d_t and tree.cluster_children_static[s_id]:
            for child in tree.cluster_children_static[s_id]:
                t_lift = jnp.kron(transfers[child].astype(dtype), eye_ch)
                pushed = c_mat @ jnp.conj(jnp.swapaxes(t_lift, -1, -2))
                prev = pending.get((t_id, child))
                pending[(t_id, child)] = pushed if prev is None else prev + pushed
        else:
            prev = normalized.get((t_id, s_id))
            normalized[(t_id, s_id)] = c_mat if prev is None else prev + c_mat

    by_depth: dict[int, list[tuple[int, int, Array]]] = {}
    for t_id, s_id in sorted(normalized):
        pair_depth = max(
            tree.cluster_depths_static[t_id], tree.cluster_depths_static[s_id]
        )
        by_depth.setdefault(pair_depth, []).append((t_id, s_id, normalized[(t_id, s_id)]))
    return by_depth


def _initialize_h2_cholesky_state(
    operator: NestedH2LinearOperator,
    space: ArraySpace,
    total_shift: Array,
    transfers: dict[int, Array],
    /,
) -> tuple[
    dict[tuple[int, int], Array],
    dict[int, Array],
    dict[int, int],
    dict[int, list[tuple[int, int, Array]]],
]:
    tree = operator.source_tree
    channels = operator.output_channels
    dtype = space.dtype
    active_blocks = _extract_near_map(operator)
    m2l_map = _extract_m2l_map(operator)
    leaf_bases_raw = _leaf_basis_lookup(tree)
    eye_ch = jnp.eye(channels, dtype=dtype)

    cur_basis: dict[int, Array] = {}
    cur_sizes: dict[int, int] = {}
    for leaf_id, leaf_size in zip(
        tree.leaf_ids_static, tree.leaf_sizes_static, strict=True
    ):
        n_c = leaf_size * channels
        cur_sizes[leaf_id] = n_c
        cur_basis[leaf_id] = jnp.kron(leaf_bases_raw[leaf_id].astype(dtype), eye_ch)
        diag_block = active_blocks.get((leaf_id, leaf_id))
        eye_c = jnp.eye(n_c, dtype=dtype)
        active_blocks[(leaf_id, leaf_id)] = (
            total_shift * eye_c
            if diag_block is None
            else diag_block + total_shift * eye_c
        )

    m2l_by_depth = _normalize_m2l_to_active_depths(
        m2l_map, tree, transfers, channels, dtype
    )
    return active_blocks, cur_basis, cur_sizes, m2l_by_depth


def _factor_h2_level(
    depth: int,
    active_blocks: dict[tuple[int, int], Array],
    cur_basis: dict[int, Array],
    cur_sizes: dict[int, int],
    m2l_entries: list[tuple[int, int, Array]],
    tree: ChebyshevClusterTreeData,
    transfers: dict[int, Array],
    channels: int,
    dtype: jnp.dtype,
    sym_tol: float,
    logdet_acc: Array,
    any_invalid: Array,
    /,
) -> tuple[
    dict[tuple[int, int], Array],
    dict[int, Array],
    dict[int, int],
    _H2LevelFactor,
    Array,
    Array,
    int,
]:
    level_clusters = tuple(
        sorted(cid for cid in cur_sizes if tree.cluster_depths_static[cid] == depth)
    )
    level_set = frozenset(level_clusters)
    q_list, int_sizes, skel_sizes, max_int = _apply_level_orthogonal_congruence(
        active_blocks, cur_basis, level_clusters
    )
    split_blocks = _split_level_active_blocks(active_blocks, level_set, int_sizes)
    split_blocks, steps, logdet_acc, any_invalid = _eliminate_level_interiors(
        split_blocks, level_clusters, int_sizes, sym_tol, logdet_acc, any_invalid
    )
    active_blocks = {
        (row_key[1], col_key[1]): block
        for (row_key, col_key), block in split_blocks.items()
    }
    for cid in level_clusters:
        cur_sizes[cid] = skel_sizes[cid]
    for t_id, s_id, c_mat in m2l_entries:
        contrib = (
            cur_basis[t_id]
            @ c_mat.astype(dtype)
            @ jnp.conj(jnp.swapaxes(cur_basis[s_id], -1, -2))
        )
        existing = active_blocks.get((t_id, s_id))
        active_blocks[(t_id, s_id)] = contrib if existing is None else existing + contrib

    active_blocks, cur_basis, cur_sizes, parent_merges = _merge_children_to_parents(
        active_blocks,
        cur_basis,
        cur_sizes,
        level_clusters,
        tree,
        transfers,
        channels,
        dtype,
    )
    level_factor = _H2LevelFactor(
        depth=depth,
        level_clusters=level_clusters,
        orthogonal_bases=tuple(q_list),
        interior_sizes=tuple(int_sizes[cid] for cid in level_clusters),
        skeleton_sizes=tuple(skel_sizes[cid] for cid in level_clusters),
        steps=steps,
        parent_merges=parent_merges,
    )
    return (
        active_blocks,
        cur_basis,
        cur_sizes,
        level_factor,
        logdet_acc,
        any_invalid,
        max_int,
    )


def h2_cholesky_logdet(
    operator: NestedH2LinearOperator,
    /,
    *,
    diagonal_shift: ArrayLike = 0.0,
    tolerance: float = 1.0e-6,
) -> H2CholeskyResult:
    """Compute hierarchical H² Cholesky factorization, solve, and ``log det(A + sigma^2 I)``.

    Uses exact orthogonal-complement Schur-complement elimination up the H²
    cluster tree with complete QR and block Cholesky on leaf, interior, and
    root skeleton blocks (never forming a dense ``N x N`` Cholesky). Pure JAX
    and ``jax.jit``-compatible; fails closed on non-Hermitian or non-PD inputs.
    """
    space = _require_square_h2(operator, "h2_cholesky_logdet")
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, float))
        or not np.isfinite(tolerance)
        or tolerance <= 0.0
    ):
        raise ValueError("tolerance must be finite and positive.")
    tol = float(tolerance)

    tree = operator.source_tree
    channels = operator.output_channels
    dtype = space.dtype
    real_dtype = jnp.empty((), dtype=dtype).real.dtype
    shift_arr = jnp.asarray(diagonal_shift)
    if shift_arr.ndim != 0:
        raise ValueError("diagonal_shift must be a scalar value.")
    shift_val = shift_arr.astype(dtype)
    total_shift = (
        shift_val
        if operator.diagonal_shift is None
        else operator.diagonal_shift.astype(dtype) + shift_val
    )
    eps = float(np.finfo(np.dtype(real_dtype)).eps)
    sym_tol = max(tol, 100.0 * eps)

    transfers = _transfer_lookup(tree)
    active_blocks, cur_basis, cur_sizes, m2l_by_depth = _initialize_h2_cholesky_state(
        operator, space, total_shift, transfers
    )
    logdet_acc = jnp.asarray(0.0, dtype=real_dtype)
    any_invalid = jnp.asarray(False, dtype=jnp.bool_)
    level_factors: list[_H2LevelFactor] = []
    max_factor_block = 0

    for depth in range(tree.tree_depth, 0, -1):
        (
            active_blocks,
            cur_basis,
            cur_sizes,
            level_factor,
            logdet_acc,
            any_invalid,
            max_int,
        ) = _factor_h2_level(
            depth,
            active_blocks,
            cur_basis,
            cur_sizes,
            m2l_by_depth.get(depth, []),
            tree,
            transfers,
            channels,
            dtype,
            sym_tol,
            logdet_acc,
            any_invalid,
        )
        max_factor_block = max(max_factor_block, max_int)
        level_factors.append(level_factor)

    root_block = active_blocks[(0, 0)]
    max_factor_block = max(max_factor_block, root_block.shape[0])
    root_chol, root_logdet, root_invalid = _check_block_hermitian_cholesky(
        root_block, sym_tol
    )
    logdet_raw = logdet_acc + root_logdet
    factor_ok = (~(any_invalid | root_invalid)) & jnp.isfinite(logdet_raw)
    sign_val = jnp.where(
        factor_ok,
        jnp.asarray(1.0, dtype=real_dtype),
        jnp.asarray(0.0, dtype=real_dtype),
    )
    logdet_val = jnp.where(factor_ok, logdet_raw, jnp.asarray(jnp.nan, dtype=real_dtype))

    factor = H2CholeskyFactor(
        levels=tuple(level_factors),
        root_cholesky=root_chol,
        logdet=logdet_val,
        sign=sign_val,
        successful=factor_ok,
        diagonal_shift=shift_val,
        space=space,
        leaf_ids_static=tree.leaf_ids_static,
        leaf_point_lists_static=tree.leaf_point_lists_static,
        leaf_depths_static=tuple(
            tree.cluster_depths_static[lid] for lid in tree.leaf_ids_static
        ),
        scalar_kernel=operator.scalar_kernel,
        channels=channels,
        maximum_factor_block_size=max_factor_block,
        factor_id=canonical_fingerprint(
            {
                "kind": "h2-cholesky-factor",
                "operator": operator.operator_id,
                "diagonal_shift": _content_identity(shift_val),
                "tolerance": tol,
                "maximum_factor_block_size": max_factor_block,
            }
        ),
    )

    probe_idx = jnp.arange(space.size, dtype=real_dtype)
    probe_vec = (
        jnp.cos(probe_idx + jnp.asarray(0.5, dtype=real_dtype))
        .astype(dtype)
        .reshape(space.shape)
    )
    probe_sol = factor.solve(probe_vec)
    residual = (operator.mv(probe_sol) + shift_val * probe_sol) - probe_vec
    res_norm = jnp.sqrt(jnp.sum(jnp.abs(residual) ** 2))
    rhs_norm = jnp.maximum(
        jnp.sqrt(jnp.sum(jnp.abs(probe_vec) ** 2)), jnp.asarray(eps, dtype=real_dtype)
    )
    rel_residual = jnp.where(
        factor_ok, res_norm / rhs_norm, jnp.asarray(jnp.nan, dtype=real_dtype)
    )
    return H2CholeskyResult(
        factor=factor,
        logdet=logdet_val,
        sign=sign_val,
        relative_residual=rel_residual,
        successful=factor_ok & jnp.isfinite(rel_residual),
    )


__all__ = [
    "CardinalRBFPreconditioner",
    "ExtendedSparseFormPreconditioner",
    "H2CholeskyFactor",
    "H2CholeskyPreconditioner",
    "H2CholeskyResult",
    "h2_cholesky_logdet",
]
