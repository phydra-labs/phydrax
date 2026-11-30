#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Fill-free sparse Cholesky factorization and mass-whitened contact rows.

Given any prepared articulated tree or forest (scalar joints, multi-DOF
``BALL``/``D6`` joints, floating ``FREE`` roots, or multi-root forests), the
generalized velocity DOFs form a tree/forest under ancestor coupling. Ordering
DOFs by a deterministic leaf-first reverse-DFS permutation ``P`` guarantees
that every child DOF precedes its parent DOF (``perm_idx(child) < perm_idx(parent)``),
which yields **exact zero fill-in** in both the lower-triangular Cholesky
factor ``L`` of ``M̃_P = P M̃ Pᵀ = L Lᵀ`` and its exact inverse ``L⁻¹``:

* Column ``k`` of ``L`` is supported strictly on ``{k} ∪ ancestors(k)``
  (at most ``max_depth`` entries per DOF, ``nnz(L) = Σ_j (depth(j) + 1)``).
* Column ``k`` of ``L⁻¹`` has the identical ancestor-sparse pattern.
* Any contact/constraint row ``J_i`` acting on bodies ``(left_i, right_i)``
  maps under mass whitening ``Z_i = J_i Pᵀ L⁻ᵀ`` onto the exact same
  ancestor union ``ancestors(left_i) ∪ ancestors(right_i)``, with
  ``Z_i Z_jᵀ = J_i M̃⁻¹ J_jᵀ`` and ``O(row_nnz)`` factored PGS updates.
"""

from __future__ import annotations

import math
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, core as jax_core
from jax.typing import ArrayLike

from phydrax.ein import contract

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...linalg import (
    AbstractLinearOperator,
    ArraySpace,
    DualSpace,
    LinearCapabilityError,
    OperatorCapabilities,
    OperatorProperties,
)
from ...typing import ConvertibleToArray
from ._articulated_mass import (
    _normalize_diagonal_augmentation,
    _require_articulation,
    _spatial_inertia,
    _world_body_inertia,
)
from ._reduced_articulation import PreparedReducedArticulation


def _build_dof_forest(
    articulation: PreparedReducedArticulation, /
) -> tuple[list[int], list[int], list[int], list[int], list[int]]:
    """Build original-order DOF parent chain, body owner, edge owner, and local index."""

    nv = articulation.nv
    capacity = articulation.graph.bodies.capacity
    dof_parent = [-1] * nv
    dof_body = [0] * nv
    dof_edge = [-1] * nv
    dof_local = [0] * nv
    body_last_dof = [-1] * capacity

    for root_idx, motion, v_slice in zip(
        articulation.root_indices,
        articulation.root_motions,
        articulation.root_v_slices,
        strict=True,
    ):
        if motion == "fixed":
            body_last_dof[root_idx] = -1
            continue
        for local in range(6):
            dof = v_slice.start + local
            dof_parent[dof] = -1 if local == 0 else dof - 1
            dof_body[dof] = root_idx
            dof_edge[dof] = -1
            dof_local[dof] = local
        body_last_dof[root_idx] = v_slice.stop - 1

    for edge in range(articulation.edge_count):
        parent_body = articulation._parent_order[edge]
        child_body = articulation._child_order[edge]
        v_slice = articulation.joint_velocity_slices[edge]
        width = v_slice.stop - v_slice.start
        if width == 0:
            body_last_dof[child_body] = body_last_dof[parent_body]
            continue
        for local in range(width):
            dof = v_slice.start + local
            dof_parent[dof] = body_last_dof[parent_body] if local == 0 else dof - 1
            dof_body[dof] = child_body
            dof_edge[dof] = edge
            dof_local[dof] = local
        body_last_dof[child_body] = v_slice.stop - 1

    return dof_parent, dof_body, dof_edge, dof_local, body_last_dof


def _reverse_dfs_permutation(dof_parent: list[int], /) -> tuple[list[int], list[int]]:
    """Return deterministic leaf-first post-order DFS permutation ``(perm, inv_perm)``."""

    nv = len(dof_parent)
    children: list[list[int]] = [[] for _ in range(nv)]
    roots: list[int] = []
    for dof, parent in enumerate(dof_parent):
        if parent < 0:
            roots.append(dof)
        else:
            children[parent].append(dof)

    perm: list[int] = []
    stack: list[tuple[int, bool]] = [(root, False) for root in reversed(roots)]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            perm.append(node)
        else:
            stack.append((node, True))
            for child in reversed(children[node]):
                stack.append((child, False))

    inv_perm = [0] * nv
    for pos, orig in enumerate(perm):
        inv_perm[orig] = pos
    return perm, inv_perm


def _ancestor_chains_perm(
    dof_parent_perm: tuple[int, ...], /
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Compute permuted ancestor tables ``(nv, max_depth)`` and exact ``nnz(L)``."""

    nv = len(dof_parent_perm)
    chains: list[list[int]] = []
    for dof in range(nv):
        chain: list[int] = []
        cursor = dof
        while cursor >= 0:
            chain.append(cursor)
            cursor = dof_parent_perm[cursor]
        chains.append(chain)
    max_depth = max((len(chain) for chain in chains), default=0)
    expected_nnz = sum(len(chain) for chain in chains)
    ancestor_dofs = np.full((nv, max_depth), -1, dtype=np.int32)
    ancestor_mask = np.zeros((nv, max_depth), dtype=np.bool_)
    for dof, chain in enumerate(chains):
        length = len(chain)
        ancestor_dofs[dof, :length] = np.asarray(chain, dtype=np.int32)
        ancestor_mask[dof, :length] = True
    return ancestor_dofs, ancestor_mask, max_depth, expected_nnz


def _body_ancestor_tables(
    capacity: int,
    body_last_dof: list[int],
    inv_perm: list[int],
    dof_parent_perm: tuple[int, ...],
    /,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute per-body ancestor DOF tables in permuted order."""

    chains: list[list[int]] = []
    for body in range(capacity):
        last_orig = body_last_dof[body]
        if last_orig < 0:
            chains.append([])
            continue
        chain: list[int] = []
        cursor = inv_perm[last_orig]
        while cursor >= 0:
            chain.append(cursor)
            cursor = dof_parent_perm[cursor]
        chains.append(chain)
    max_body_dofs = max((len(chain) for chain in chains), default=0)
    body_dofs = np.full((capacity, max_body_dofs), -1, dtype=np.int32)
    body_mask = np.zeros((capacity, max_body_dofs), dtype=np.bool_)
    for body, chain in enumerate(chains):
        length = len(chain)
        if length > 0:
            body_dofs[body, :length] = np.asarray(chain, dtype=np.int32)
            body_mask[body, :length] = True
    return body_dofs, body_mask, max_body_dofs


@final
class ArticulatedSparseTopology(StrictModule, NonTrainableState):
    """Static leaf-first reverse-DFS elimination topology for fill-free Cholesky."""

    ancestor_dofs: Array
    ancestor_mask: Array
    body_ancestor_dofs: Array
    body_ancestor_mask: Array
    perm_array: Array
    inv_perm_array: Array
    dof_body_perm: Array
    dof_edge_perm: Array
    dof_local_perm: Array
    nv: int = eqx.field(static=True)
    max_depth: int = eqx.field(static=True)
    max_body_dofs: int = eqx.field(static=True)
    body_capacity: int = eqx.field(static=True)
    dof_parent: tuple[int, ...] = eqx.field(static=True)
    perm: tuple[int, ...] = eqx.field(static=True)
    inv_perm: tuple[int, ...] = eqx.field(static=True)
    dof_parent_perm: tuple[int, ...] = eqx.field(static=True)
    expected_nnz: int = eqx.field(static=True)
    articulation_id: str = eqx.field(static=True)
    topology_id: str = eqx.field(static=True)

    @classmethod
    def from_articulation(
        cls, articulation: PreparedReducedArticulation, /
    ) -> ArticulatedSparseTopology:
        """Prepare the exact zero-fill-in elimination topology on host."""

        articulation = _require_articulation(articulation)
        dof_parent, dof_body, dof_edge, dof_local, body_last_dof = _build_dof_forest(
            articulation
        )
        perm, inv_perm = _reverse_dfs_permutation(dof_parent)
        dof_parent_perm = tuple(
            -1 if dof_parent[orig] < 0 else inv_perm[dof_parent[orig]] for orig in perm
        )
        ancestor_dofs, ancestor_mask, max_depth, expected_nnz = _ancestor_chains_perm(
            dof_parent_perm
        )
        capacity = articulation.graph.bodies.capacity
        body_dofs, body_mask, max_body_dofs = _body_ancestor_tables(
            capacity, body_last_dof, inv_perm, dof_parent_perm
        )
        perm_arr = np.asarray(perm, dtype=np.int32)
        inv_perm_arr = np.asarray(inv_perm, dtype=np.int32)
        dof_body_perm = np.asarray([dof_body[orig] for orig in perm], dtype=np.int32)
        dof_edge_perm = np.asarray([dof_edge[orig] for orig in perm], dtype=np.int32)
        dof_local_perm = np.asarray([dof_local[orig] for orig in perm], dtype=np.int32)
        topology_id = canonical_fingerprint(
            {
                "kind": "articulated-sparse-topology",
                "articulation": articulation.prepared_id,
                "nv": articulation.nv,
                "max_depth": max_depth,
                "expected_nnz": expected_nnz,
                "tables": array_tree_fingerprint(
                    {
                        "perm": perm_arr,
                        "inv_perm": inv_perm_arr,
                        "ancestor_dofs": ancestor_dofs,
                        "body_ancestor_dofs": body_dofs,
                    }
                ),
            }
        )
        return cls(
            jnp.asarray(ancestor_dofs),
            jnp.asarray(ancestor_mask),
            jnp.asarray(body_dofs),
            jnp.asarray(body_mask),
            jnp.asarray(perm_arr),
            jnp.asarray(inv_perm_arr),
            jnp.asarray(dof_body_perm),
            jnp.asarray(dof_edge_perm),
            jnp.asarray(dof_local_perm),
            articulation.nv,
            max_depth,
            max_body_dofs,
            capacity,
            tuple(dof_parent),
            tuple(perm),
            tuple(inv_perm),
            dof_parent_perm,
            expected_nnz,
            articulation.prepared_id,
            topology_id,
        )


def _assemble_sparse_mass_columns(
    articulation: PreparedReducedArticulation,
    topology: ArticulatedSparseTopology,
    configuration: Array,
    diagonal_augmentation: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Assemble CRBA ancestor-sparse columns ``M̃_P[anc(k, d), k]`` without dense ``M``."""

    kinematics = articulation.forward_kinematics(configuration)
    position = kinematics.bodies.position
    orientation = kinematics.bodies.orientation
    rotation = kinematics.body_transforms[:, :3, :3]
    dtype = position.dtype
    nv = topology.nv
    if nv == 0:
        return (
            position,
            jnp.zeros((0, 6), dtype=dtype),
            jnp.zeros((0, 0), dtype=dtype),
            kinematics.finite,
        )
    subspaces, transforms = articulation.joint_subspaces_world(
        configuration, position, orientation
    )
    mass, world_inertia = _world_body_inertia(articulation, rotation)
    composite = _spatial_inertia(mass, world_inertia)
    edge_count = articulation.edge_count
    if edge_count > 0:
        parent = articulation.parent_indices
        child = articulation.child_indices

        def reverse_crba(index: Array, inertia: Array) -> Array:
            edge = edge_count - 1 - index
            update = transforms[edge].T @ inertia[child[edge]] @ transforms[edge]
            return inertia.at[parent[edge]].add(update.astype(inertia.dtype))

        composite = jax.lax.fori_loop(0, edge_count, reverse_crba, composite)

    eye6 = jnp.eye(6, dtype=dtype)
    free_sub = eye6[topology.dof_local_perm]
    if edge_count == 0:
        dof_subspace_perm = free_sub
    else:
        safe_edge = jnp.clip(topology.dof_edge_perm, 0, edge_count - 1)
        safe_local = jnp.clip(topology.dof_local_perm, 0, subspaces.shape[2] - 1)
        edge_sub = subspaces[safe_edge, :, safe_local]
        dof_subspace_perm = jnp.where(
            (topology.dof_edge_perm >= 0)[:, None], edge_sub, free_sub
        )

    b_k = topology.dof_body_perm
    wrench_k = contract("kij,kj->ki", composite[b_k], dof_subspace_perm)
    safe_anc = jnp.clip(topology.ancestor_dofs, 0, nv - 1)
    b_a = b_k[safe_anc]
    lever = position[b_k][:, None, :] - position[b_a]
    f_lin = wrench_k[:, None, :3]
    f_ang = wrench_k[:, None, 3:] + jnp.cross(lever, f_lin)
    s_a = dof_subspace_perm[safe_anc]
    m_col = jnp.sum(s_a[..., :3] * f_lin, axis=-1) + jnp.sum(
        s_a[..., 3:] * f_ang, axis=-1
    )
    diag_perm = diagonal_augmentation[topology.perm_array]
    m_col = m_col.at[:, 0].add(diag_perm)
    m_col = jnp.where(topology.ancestor_mask, m_col, jnp.asarray(0.0, dtype=dtype))
    geom_finite = (
        kinematics.finite
        & jnp.all(jnp.isfinite(composite))
        & jnp.all(jnp.isfinite(dof_subspace_perm))
        & jnp.all(jnp.isfinite(m_col))
    )
    return position, dof_subspace_perm, m_col, geom_finite


def _sparse_cholesky_columns(
    m_col: Array,
    topology: ArticulatedSparseTopology,
    pivot_tolerance: float,
    /,
) -> tuple[Array, Array, Array]:
    """Compute fill-free lower Cholesky ``L[anc(k, d), k]`` over ``(nv, max_depth)``."""

    nv = topology.nv
    depth = topology.max_depth
    dtype = m_col.dtype
    if nv == 0 or depth == 0:
        return (
            jnp.zeros((nv, depth), dtype=dtype),
            jnp.asarray(jnp.inf, dtype=dtype),
            jnp.asarray(True, dtype=jnp.bool_),
        )
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    tol = jnp.asarray(pivot_tolerance, dtype=dtype)
    safe_anc = jnp.clip(topology.ancestor_dofs, 0, nv - 1)
    mask = topology.ancestor_mask
    orig_diag_scale = jnp.abs(m_col[:, 0])
    fallback_col = jnp.zeros((depth,), dtype=dtype).at[0].set(one)

    if depth > 1:
        d1_grid = jnp.arange(1, depth, dtype=jnp.int32)[:, None]
        delta_grid = jnp.arange(depth, dtype=jnp.int32)[None, :]
        d2_grid = d1_grid + delta_grid
        in_range = d2_grid < depth
        safe_d2 = jnp.minimum(d2_grid, depth - 1)
    else:
        in_range = jnp.zeros((0, depth), dtype=jnp.bool_)
        safe_d2 = jnp.zeros((0, depth), dtype=jnp.int32)

    type _CholCarry = tuple[Array, Array, Array, Array]

    def eliminate_column(k: Array, carry: _CholCarry) -> _CholCarry:
        m_work, l_out, pivots_out, all_ok = carry
        col = m_work[k]
        mask_k = mask[k]
        piv = col[0]
        step_ok = jnp.isfinite(piv) & (piv > zero) & (piv > tol * orig_diag_scale[k])
        l_kk = jnp.sqrt(jnp.where(step_ok, piv, one))
        l_raw = jnp.where(mask_k, col / l_kk, zero)
        l_k = jnp.where(step_ok, l_raw, fallback_col)
        l_out = l_out.at[k].set(l_k)
        pivots_out = pivots_out.at[k].set(piv)
        if depth > 1:
            l_d1 = l_k[1:]
            l_d2 = l_k[safe_d2]
            upd_mask = mask_k[1:, None] & in_range & mask_k[safe_d2] & step_ok
            update = jnp.where(upd_mask, l_d1[:, None] * l_d2, zero)
            m_work = m_work.at[safe_anc[k, 1:]].add(-update)
        return m_work, l_out, pivots_out, all_ok & step_ok

    _, l_col, pivots, positive = jax.lax.fori_loop(
        0,
        nv,
        eliminate_column,
        (
            m_col,
            jnp.zeros((nv, depth), dtype=dtype),
            jnp.zeros((nv,), dtype=dtype),
            jnp.asarray(True, dtype=jnp.bool_),
        ),
    )
    minimum_pivot = jnp.min(pivots, initial=jnp.asarray(jnp.inf, dtype=dtype))
    return l_col, minimum_pivot, positive


def _invert_sparse_cholesky_columns(
    l_col: Array, topology: ArticulatedSparseTopology, /
) -> Array:
    """Compute exact ancestor-sparse ``L⁻¹[anc(k, d), k]`` by native forward substitution."""

    nv = topology.nv
    depth = topology.max_depth
    dtype = l_col.dtype
    if nv == 0 or depth == 0:
        return jnp.zeros((nv, depth), dtype=dtype)
    safe_anc = jnp.clip(topology.ancestor_dofs, 0, nv - 1)
    mask = topology.ancestor_mask
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    diag_0 = jnp.where(mask[:, 0], l_col[:, 0], one)
    inv = (
        jnp.zeros((nv, depth), dtype=dtype)
        .at[:, 0]
        .set(jnp.where(mask[:, 0], one / diag_0, zero))
    )
    if depth == 1:
        return inv
    m_idx = jnp.arange(depth, dtype=jnp.int32)

    def forward_level(d: Array, inv_work: Array) -> Array:
        valid_m = (m_idx < d)[None, :] & mask
        delta = jnp.clip(d - m_idx, 0, depth - 1)
        l_dm = l_col[safe_anc, delta[None, :]]
        dot = jnp.sum(jnp.where(valid_m, l_dm * inv_work, zero), axis=1)
        diag_d = l_col[safe_anc[:, d], 0]
        valid_d = mask[:, d]
        val_d = jnp.where(valid_d, -dot / jnp.where(valid_d, diag_d, one), zero)
        return inv_work.at[:, d].set(val_d)

    return jax.lax.fori_loop(1, depth, forward_level, inv)


@final
class SparseArticulatedInverseMassOperator(AbstractLinearOperator):
    """``M̃(q)⁻¹`` backed by fill-free sparse Cholesky ``Pᵀ L⁻ᵀ L⁻¹ P``."""

    sparse_mass: PreparedSparseArticulatedMass

    def __init__(
        self,
        sparse_mass: PreparedSparseArticulatedMass,
        /,
        *,
        operator_id: str,
    ) -> None:
        if not isinstance(sparse_mass, PreparedSparseArticulatedMass):
            raise TypeError("sparse_mass must be PreparedSparseArticulatedMass.")
        self.sparse_mass = sparse_mass
        self.source = sparse_mass.effort_space
        self.target = sparse_mass.velocity_space
        self.properties = OperatorProperties(
            self_adjoint=True,
            positive_semidefinite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_semidefinite": "construction",
            },
        )
        self.capabilities = OperatorCapabilities(
            transpose=True, adjoint=True, materialize=False
        )
        self.batch_shape = ()
        self.operator_id = str(operator_id)

    def mv(self, vector: ArrayLike, /) -> Array:
        value = self.source.validate(vector)
        return self.target.validate(self.sparse_mass.apply_inverse(value))

    def transpose_mv(self, vector: ArrayLike, /) -> Array:
        value = self.target.validate(vector)
        return self.source.validate(self.sparse_mass.apply_inverse(value))

    def adjoint_mv(self, vector: ArrayLike, /) -> Array:
        covector = jnp.conj(self.target.riesz(vector))
        return self.source.inverse_riesz(jnp.conj(self.transpose_mv(covector)))

    def _materialize(self, /) -> Array:
        raise LinearCapabilityError(
            "Sparse articulated inverse mass does not materialize a dense matrix."
        )


def _as_column_matrix(
    value: ArrayLike, nv: int, dtype: np.dtype, name: str, /
) -> tuple[Array, bool]:
    arr = jnp.asarray(value, dtype=dtype)
    if arr.ndim == 1:
        if arr.shape != (nv,):
            raise ValueError(f"{name} must have shape {(nv,)}; got {arr.shape}.")
        return arr[:, None], True
    if arr.ndim == 2:
        if arr.shape[0] != nv:
            raise ValueError(f"{name} must have leading extent {nv}; got {arr.shape}.")
        return arr, False
    raise ValueError(f"{name} must be rank 1 or rank 2; got rank {arr.ndim}.")


@final
class PreparedSparseArticulatedMass(StrictModule, NonTrainableState):
    """Ancestor-sparse Cholesky factor ``L`` and exact inverse ``L⁻¹`` of ``P M̃ Pᵀ``."""

    topology: ArticulatedSparseTopology
    configuration: Array
    body_positions: Array
    dof_subspaces_perm: Array
    mass_columns: Array
    cholesky_columns: Array
    inverse_cholesky_columns: Array
    diagonal_augmentation: Array
    minimum_pivot: Array
    finite: Array
    successful: Array
    velocity_space: ArraySpace
    effort_space: DualSpace
    mass_id: str = eqx.field(static=True)

    @property
    def nv(self) -> int:
        return self.topology.nv

    @property
    def inverse_mass_operator(self) -> SparseArticulatedInverseMassOperator:
        return SparseArticulatedInverseMassOperator(
            self, operator_id=f"{self.mass_id}:inverse-mass"
        )

    def is_current(
        self,
        configuration: ArrayLike,
        /,
        *,
        diagonal_augmentation: ArrayLike | None = None,
    ) -> Array:
        """Return whether ``(configuration, diagonal_augmentation)`` matches the bound factor."""

        dtype = np.dtype(self.velocity_space.dtype)
        q = jnp.asarray(configuration, dtype=dtype)
        if q.shape != self.configuration.shape:
            raise ValueError(
                f"configuration must have shape {self.configuration.shape}; got {q.shape}."
            )
        current = (
            jnp.all(q == self.configuration)
            & jnp.all(jnp.isfinite(q))
            & jnp.all(jnp.isfinite(self.configuration))
        )
        if diagonal_augmentation is not None:
            if isinstance(diagonal_augmentation, bool):
                raise TypeError("diagonal_augmentation must be numeric.")
            diag_raw = jnp.asarray(diagonal_augmentation)
            if jnp.issubdtype(diag_raw.dtype, jnp.bool_):
                raise TypeError("diagonal_augmentation must be numeric.")
            if diag_raw.shape != self.diagonal_augmentation.shape:
                raise ValueError(
                    f"diagonal_augmentation must have shape {self.diagonal_augmentation.shape}; "
                    f"got {diag_raw.shape}."
                )
            diag_cast = diag_raw.astype(dtype)
            current = (
                current
                & jnp.all(diag_cast == self.diagonal_augmentation)
                & jnp.all(jnp.isfinite(diag_cast))
                & jnp.all(jnp.isfinite(self.diagonal_augmentation))
            )
        return current

    def solve_L(self, rhs: ArrayLike, /) -> Array:
        """Apply ``L⁻¹`` to permuted-order vector ``(nv,)`` or matrix ``(nv, K)``."""

        dtype = np.dtype(self.velocity_space.dtype)
        cols, was_1d = _as_column_matrix(rhs, self.nv, dtype, "rhs")
        if self.nv == 0 or self.topology.max_depth == 0:
            out = jnp.zeros_like(cols)
            return out[:, 0] if was_1d else out
        safe_anc = jnp.clip(self.topology.ancestor_dofs, 0, self.nv - 1)
        l_inv = jnp.where(
            self.topology.ancestor_mask,
            self.inverse_cholesky_columns,
            jnp.asarray(0.0, dtype=dtype),
        )
        contrib = l_inv[:, :, None] * cols[:, None, :]
        out = (
            jnp.zeros_like(cols)
            .at[safe_anc.reshape((-1,))]
            .add(contrib.reshape((-1, cols.shape[1])))
        )
        return out[:, 0] if was_1d else out

    def solve_LT(self, rhs: ArrayLike, /) -> Array:
        """Apply ``L⁻ᵀ`` to permuted-order vector ``(nv,)`` or matrix ``(nv, K)``."""

        dtype = np.dtype(self.velocity_space.dtype)
        cols, was_1d = _as_column_matrix(rhs, self.nv, dtype, "rhs")
        if self.nv == 0 or self.topology.max_depth == 0:
            out = jnp.zeros_like(cols)
            return out[:, 0] if was_1d else out
        safe_anc = jnp.clip(self.topology.ancestor_dofs, 0, self.nv - 1)
        l_inv = jnp.where(
            self.topology.ancestor_mask,
            self.inverse_cholesky_columns,
            jnp.asarray(0.0, dtype=dtype),
        )
        out = contract("kd,kdc->kc", l_inv, cols[safe_anc])
        return out[:, 0] if was_1d else out

    def apply_inverse(self, effort: ArrayLike, /) -> Array:
        """Apply ``M̃⁻¹ = Pᵀ L⁻ᵀ L⁻¹ P`` in original articulation DOF order."""

        dtype = np.dtype(self.velocity_space.dtype)
        cols, was_1d = _as_column_matrix(effort, self.nv, dtype, "effort")
        if self.nv == 0:
            return cols[:, 0] if was_1d else cols
        permuted = cols[self.topology.perm_array]
        solved_perm = self.solve_LT(self.solve_L(permuted))
        out = solved_perm[self.topology.inv_perm_array]
        return out[:, 0] if was_1d else out

    def apply_mass(self, velocity: ArrayLike, /) -> Array:
        """Apply ``M̃ = M(q) + diag(d)`` in original articulation DOF order."""

        dtype = np.dtype(self.velocity_space.dtype)
        cols, was_1d = _as_column_matrix(velocity, self.nv, dtype, "velocity")
        if self.nv == 0 or self.topology.max_depth == 0:
            out = jnp.zeros_like(cols)
            return out[:, 0] if was_1d else out
        v_perm = cols[self.topology.perm_array]
        safe_anc = jnp.clip(self.topology.ancestor_dofs, 0, self.nv - 1)
        m_masked = jnp.where(
            self.topology.ancestor_mask,
            self.mass_columns,
            jnp.asarray(0.0, dtype=dtype),
        )
        # Diagonal plus strictly upper entries: row k accumulates M[anc(k, d), k] * v[anc(k, d)].
        out_perm = contract("kd,kdc->kc", m_masked, v_perm[safe_anc])
        # Strictly lower entries (d >= 1): row anc(k, d) accumulates M[anc(k, d), k] * v[k].
        if self.topology.max_depth > 1:
            lower_vals = m_masked[:, 1:, None] * v_perm[:, None, :]
            out_perm = out_perm.at[safe_anc[:, 1:].reshape((-1,))].add(
                lower_vals.reshape((-1, cols.shape[1]))
            )
        out = out_perm[self.topology.inv_perm_array]
        return out[:, 0] if was_1d else out

    def generalized_velocity_delta(self, whitened_momentum: ArrayLike, /) -> Array:
        """Map whitened momentum ``y = Zᵀ p`` to generalized velocity delta ``Pᵀ L⁻ᵀ y``."""

        dtype = np.dtype(self.velocity_space.dtype)
        cols, was_1d = _as_column_matrix(
            whitened_momentum, self.nv, dtype, "whitened_momentum"
        )
        if self.nv == 0:
            return cols[:, 0] if was_1d else cols
        out = self.solve_LT(cols)[self.topology.inv_perm_array]
        return out[:, 0] if was_1d else out

    def dense_L(self, /) -> Array:
        """Materialize the permuted lower-triangular Cholesky factor ``L`` ``(nv, nv)``."""

        dtype = self.velocity_space.dtype
        nv = self.nv
        if nv == 0 or self.topology.max_depth == 0:
            return jnp.zeros((nv, nv), dtype=dtype)
        safe_anc = jnp.clip(self.topology.ancestor_dofs, 0, nv - 1)
        cols = jnp.broadcast_to(jnp.arange(nv, dtype=jnp.int32)[:, None], safe_anc.shape)
        vals = jnp.where(
            self.topology.ancestor_mask,
            self.cholesky_columns,
            jnp.asarray(0.0, dtype=dtype),
        )
        return jnp.zeros((nv, nv), dtype=dtype).at[safe_anc, cols].add(vals)

    def dense_L_inv(self, /) -> Array:
        """Materialize the permuted lower-triangular inverse factor ``L⁻¹`` ``(nv, nv)``."""

        dtype = self.velocity_space.dtype
        nv = self.nv
        if nv == 0 or self.topology.max_depth == 0:
            return jnp.zeros((nv, nv), dtype=dtype)
        safe_anc = jnp.clip(self.topology.ancestor_dofs, 0, nv - 1)
        cols = jnp.broadcast_to(jnp.arange(nv, dtype=jnp.int32)[:, None], safe_anc.shape)
        vals = jnp.where(
            self.topology.ancestor_mask,
            self.inverse_cholesky_columns,
            jnp.asarray(0.0, dtype=dtype),
        )
        return jnp.zeros((nv, nv), dtype=dtype).at[safe_anc, cols].add(vals)


def prepare_sparse_articulated_mass(
    articulation: PreparedReducedArticulation,
    configuration: ArrayLike,
    /,
    *,
    diagonal_augmentation: ArrayLike | None = None,
    topology: ArticulatedSparseTopology | None = None,
    pivot_tolerance: float = 1.0e-12,
) -> PreparedSparseArticulatedMass:
    """Prepare the fill-free sparse Cholesky ``L`` and exact inverse ``L⁻¹`` of ``M̃(q)``."""

    articulation = _require_articulation(articulation)
    tol = float(pivot_tolerance)
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError("pivot_tolerance must be finite and nonnegative.")
    if topology is None:
        topo = ArticulatedSparseTopology.from_articulation(articulation)
    else:
        if not isinstance(topology, ArticulatedSparseTopology):
            raise TypeError("topology must be ArticulatedSparseTopology or None.")
        if topology.articulation_id != articulation.prepared_id:
            raise ValueError("topology does not match articulation identity.")
        topo = topology
    dtype = np.dtype(articulation.reference_position.dtype)
    q = jnp.asarray(configuration, dtype=dtype)
    if q.shape != (articulation.nq,):
        raise ValueError("configuration must have articulation configuration shape.")
    diag, _ = _normalize_diagonal_augmentation(articulation, diagonal_augmentation, dtype)
    diag_valid = jnp.all(jnp.isfinite(diag)) & jnp.all(diag >= 0.0)
    safe_diag = jnp.where(diag_valid, diag, jnp.zeros_like(diag))
    body_pos, dof_sub_perm, m_col, geom_finite = _assemble_sparse_mass_columns(
        articulation, topo, q, safe_diag
    )
    l_col, min_pivot, positive = _sparse_cholesky_columns(m_col, topo, tol)
    l_inv_col = _invert_sparse_cholesky_columns(l_col, topo)
    input_finite = jnp.all(jnp.isfinite(q)) & jnp.all(jnp.isfinite(diag))
    finite = (
        input_finite
        & geom_finite
        & jnp.all(jnp.isfinite(l_col))
        & jnp.all(jnp.isfinite(l_inv_col))
    )
    successful = finite & diag_valid & positive
    mass_id = canonical_fingerprint(
        {
            "kind": "prepared-sparse-articulated-mass",
            "topology": topo.topology_id,
            "mass_properties": articulation.graph.bodies.mass_properties.properties_id,
            "dtype": dtype.str,
            "pivot_tolerance": tol.hex(),
        }
    )
    return PreparedSparseArticulatedMass(
        topo,
        q,
        body_pos,
        dof_sub_perm,
        m_col,
        l_col,
        l_inv_col,
        diag,
        min_pivot,
        finite,
        successful,
        articulation.generalized_velocity_space,
        articulation.generalized_effort_space,
        mass_id,
    )


@final
class MassWhitenedRows(StrictModule):
    """Sparse mass-whitened contact/constraint rows ``Z_i = J_i Pᵀ L⁻ᵀ``."""

    z_values: Array
    z_dofs: Array
    z_mask: Array
    diagonal_blocks: Array
    valid: Array
    dof_count: int = eqx.field(static=True)
    finite: Array

    @property
    def contact_count(self) -> int:
        return self.z_values.shape[0]

    @property
    def width(self) -> int:
        return self.z_values.shape[1]

    @property
    def max_row_nnz(self) -> int:
        return self.z_values.shape[2]


def _validate_endpoint_indices(
    indices: ConvertibleToArray, capacity: int, name: str, /
) -> Array:
    arr = jnp.asarray(indices)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a rank-1 integer array.")
    if jnp.issubdtype(arr.dtype, jnp.bool_) or not jnp.issubdtype(arr.dtype, jnp.integer):
        raise TypeError(f"{name} must contain integers.")
    if not isinstance(arr, jax_core.Tracer):
        host = np.asarray(arr, dtype=np.int64)
        if np.any((host < -1) | (host >= capacity)):
            raise ValueError(
                f"{name} entries must be -1 (world/static) or lie in [0, {capacity})."
            )
    return arr.astype(jnp.int32)


def _body_block_to_ancestor_jacobian(
    sparse_mass: PreparedSparseArticulatedMass,
    body_indices: Array,
    body_blocks: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Map ``(m, w, 6)`` body blocks to ``(m, w, D)`` ancestor-DOF Jacobians."""

    topo = sparse_mass.topology
    dtype = body_blocks.dtype
    m, width, _ = body_blocks.shape
    d_max = topo.max_body_dofs
    if m == 0 or d_max == 0 or topo.nv == 0:
        return (
            jnp.zeros((m, width, d_max), dtype=dtype),
            jnp.full((m, d_max), -1, dtype=jnp.int32),
            jnp.zeros((m, d_max), dtype=jnp.bool_),
        )
    has_body = (body_indices >= 0) & (body_indices < topo.body_capacity)
    safe_body = jnp.clip(body_indices, 0, topo.body_capacity - 1)
    dofs = topo.body_ancestor_dofs[safe_body]
    mask = topo.body_ancestor_mask[safe_body] & has_body[:, None]
    safe_dofs = jnp.clip(dofs, 0, topo.nv - 1)
    b_a = topo.dof_body_perm[safe_dofs]
    s_a = sparse_mass.dof_subspaces_perm[safe_dofs]
    lever = (
        sparse_mass.body_positions[safe_body][:, None, :]
        - sparse_mass.body_positions[b_a]
    )
    j_lin = s_a[..., :3] + jnp.cross(s_a[..., 3:], lever)
    j_ang = s_a[..., 3:]
    j_body = jnp.concatenate((j_lin, j_ang), axis=-1)
    j_row = contract("mwk,mdk->mwd", body_blocks, j_body)
    j_row = jnp.where(mask[:, None, :], j_row, jnp.asarray(0.0, dtype=dtype))
    dofs_out = jnp.where(mask, dofs, jnp.asarray(-1, dtype=jnp.int32))
    return j_row, dofs_out, mask


def _merge_endpoint_rows(
    j_left: Array,
    left_dofs: Array,
    left_mask: Array,
    j_right: Array,
    right_dofs: Array,
    right_mask: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Merge and deduplicate left/right ancestor chains into unique permuted DOFs."""

    dtype = j_left.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    match = (
        (left_dofs[:, :, None] == right_dofs[:, None, :])
        & left_mask[:, :, None]
        & right_mask[:, None, :]
    )
    j_left_merged = j_left + contract("mwr,mlr->mwl", j_right, match.astype(dtype))
    right_keep = right_mask & ~jnp.any(match, axis=1)
    row_dofs = jnp.concatenate(
        (
            jnp.where(left_mask, left_dofs, jnp.asarray(-1, dtype=jnp.int32)),
            jnp.where(right_keep, right_dofs, jnp.asarray(-1, dtype=jnp.int32)),
        ),
        axis=-1,
    )
    row_mask = jnp.concatenate((left_mask, right_keep), axis=-1)
    j_row = jnp.concatenate(
        (
            jnp.where(left_mask[:, None, :], j_left_merged, zero),
            jnp.where(right_keep[:, None, :], j_right, zero),
        ),
        axis=-1,
    )
    return j_row, row_dofs, row_mask


def _parse_generalized_jacobian_input(
    sparse_mass: PreparedSparseArticulatedMass,
    left_idx: Array,
    right_idx: Array,
    generalized_jacobians: ConvertibleToArray,
    /,
) -> tuple[Array, Array, Array]:
    """Gather ancestor-sparse rows from dense generalized Jacobians ``(m, w, nv)``."""

    dtype = sparse_mass.velocity_space.dtype
    m = left_idx.shape[0]
    arr = jnp.asarray(generalized_jacobians, dtype=dtype)
    if arr.ndim != 3 or arr.shape[0] != m or arr.shape[2] != sparse_mass.nv:
        raise ValueError(
            f"generalized_jacobians must have shape ({m}, width, {sparse_mass.nv}); "
            f"got {arr.shape}."
        )
    topo = sparse_mass.topology
    width = arr.shape[1]
    dummy = jnp.zeros((m, width, 6), dtype=dtype)
    _, l_dofs, l_mask = _body_block_to_ancestor_jacobian(sparse_mass, left_idx, dummy)
    _, r_dofs, r_mask = _body_block_to_ancestor_jacobian(sparse_mass, right_idx, dummy)
    _, row_dofs, row_mask = _merge_endpoint_rows(
        jnp.zeros((m, width, topo.max_body_dofs), dtype=dtype),
        l_dofs,
        l_mask,
        jnp.zeros((m, width, topo.max_body_dofs), dtype=dtype),
        r_dofs,
        r_mask,
    )
    if sparse_mass.nv == 0:
        return jnp.zeros((m, width, 0), dtype=dtype), row_dofs, row_mask
    j_perm = arr[:, :, topo.perm_array]
    safe_dofs = jnp.clip(row_dofs, 0, sparse_mass.nv - 1)
    j_gathered = jnp.take_along_axis(j_perm, safe_dofs[:, None, :], axis=2)
    j_row = jnp.where(row_mask[:, None, :], j_gathered, jnp.asarray(0.0, dtype=dtype))
    return j_row, row_dofs, row_mask


def _parse_local_jacobian_input(
    sparse_mass: PreparedSparseArticulatedMass,
    left_idx: Array,
    right_idx: Array,
    local_body_jacobians: ConvertibleToArray
    | tuple[ConvertibleToArray, ConvertibleToArray],
    /,
) -> tuple[Array, Array, Array]:
    """Assemble unwhitened ancestor-sparse rows from 6D local body Jacobian blocks."""

    dtype = sparse_mass.velocity_space.dtype
    m = left_idx.shape[0]
    if isinstance(local_body_jacobians, tuple):
        if len(local_body_jacobians) != 2:
            raise ValueError(
                "Tuple local_body_jacobians must be (left_blocks, right_blocks)."
            )
        left_b = jnp.asarray(local_body_jacobians[0], dtype=dtype)
        right_b = jnp.asarray(local_body_jacobians[1], dtype=dtype)
        if (
            left_b.ndim != 3
            or right_b.shape != left_b.shape
            or left_b.shape[0] != m
            or left_b.shape[2] != 6
        ):
            raise ValueError(
                f"left_blocks and right_blocks must have shape ({m}, width, 6)."
            )
    else:
        arr = jnp.asarray(local_body_jacobians, dtype=dtype)
        if arr.ndim == 4 and arr.shape[0] == m and arr.shape[2:] == (2, 6):
            left_b = arr[:, :, 0, :]
            right_b = arr[:, :, 1, :]
        elif arr.ndim == 3 and arr.shape[0] == m and arr.shape[2] == 6:
            left_b = arr
            right_b = jnp.zeros_like(arr)
        else:
            raise ValueError(
                "local_body_jacobians must be (left_blocks, right_blocks) of shape "
                f"({m}, w, 6), a stacked array of shape ({m}, w, 2, 6), or a single-body "
                f"array of shape ({m}, w, 6); pass generalized_jacobians=... for (m, w, nv)."
            )
    j_l, l_dofs, l_mask = _body_block_to_ancestor_jacobian(sparse_mass, left_idx, left_b)
    j_r, r_dofs, r_mask = _body_block_to_ancestor_jacobian(
        sparse_mass, right_idx, right_b
    )
    return _merge_endpoint_rows(j_l, l_dofs, l_mask, j_r, r_dofs, r_mask)


def whiten_constraint_rows(
    sparse_mass: PreparedSparseArticulatedMass,
    left_body_indices: ConvertibleToArray,
    right_body_indices: ConvertibleToArray,
    local_body_jacobians: (
        ConvertibleToArray | tuple[ConvertibleToArray, ConvertibleToArray] | None
    ) = None,
    /,
    *,
    generalized_jacobians: ConvertibleToArray | None = None,
    valid: ConvertibleToArray | None = None,
) -> MassWhitenedRows:
    """Compute ancestor-sparse mass-whitened rows ``Z_i = J_i Pᵀ L⁻ᵀ`` in ``O(m * depth)``."""

    if not isinstance(sparse_mass, PreparedSparseArticulatedMass):
        raise TypeError("sparse_mass must be PreparedSparseArticulatedMass.")
    if (local_body_jacobians is None) == (generalized_jacobians is None):
        raise ValueError(
            "Provide exactly one of local_body_jacobians or generalized_jacobians."
        )
    topo = sparse_mass.topology
    left_idx = _validate_endpoint_indices(
        left_body_indices, topo.body_capacity, "left_body_indices"
    )
    right_idx = _validate_endpoint_indices(
        right_body_indices, topo.body_capacity, "right_body_indices"
    )
    if left_idx.shape != right_idx.shape:
        raise ValueError("left_body_indices and right_body_indices must match shape.")
    m = left_idx.shape[0]
    if valid is None:
        valid_mask = jnp.ones((m,), dtype=jnp.bool_)
    else:
        valid_mask = jnp.asarray(valid, dtype=jnp.bool_)
        if valid_mask.shape != (m,):
            raise ValueError(f"valid must have shape {(m,)}; got {valid_mask.shape}.")

    if generalized_jacobians is not None:
        j_row, row_dofs, row_mask = _parse_generalized_jacobian_input(
            sparse_mass, left_idx, right_idx, generalized_jacobians
        )
    else:
        if local_body_jacobians is None:
            raise ValueError(
                "Provide exactly one of local_body_jacobians or generalized_jacobians."
            )
        j_row, row_dofs, row_mask = _parse_local_jacobian_input(
            sparse_mass, left_idx, right_idx, local_body_jacobians
        )
    dtype = j_row.dtype
    width = j_row.shape[1]
    row_nnz = row_dofs.shape[1]
    zero = jnp.asarray(0.0, dtype=dtype)
    effective_mask = row_mask & valid_mask[:, None]
    if m == 0 or row_nnz == 0 or topo.nv == 0 or topo.max_depth == 0:
        z_values = jnp.zeros((m, width, row_nnz), dtype=dtype)
        diag_blocks = jnp.zeros((m, width, width), dtype=dtype)
        return MassWhitenedRows(
            z_values,
            row_dofs,
            effective_mask,
            diag_blocks,
            valid_mask,
            topo.nv,
            sparse_mass.finite & jnp.all(jnp.isfinite(j_row)),
        )

    # For each contact row i and active DOF a = row_dofs[i, u], L⁻ᵀ maps a onto
    # k = anc(a, d) with weight L_inv_col[a, d], and k is guaranteed to appear at
    # a unique slot v in row_dofs[i].
    safe_dofs = jnp.clip(row_dofs, 0, topo.nv - 1)
    anc_u = topo.ancestor_dofs[safe_dofs]  # (m, row_nnz, max_depth)
    anc_u_mask = topo.ancestor_mask[safe_dofs] & effective_mask[:, :, None]
    l_inv_u = jnp.where(anc_u_mask, sparse_mass.inverse_cholesky_columns[safe_dofs], zero)
    hits = (
        (anc_u[:, :, None, :] == row_dofs[:, None, :, None])
        & anc_u_mask[:, :, None, :]
        & effective_mask[:, None, :, None]
    )
    coeff = jnp.sum(jnp.where(hits, l_inv_u[:, :, None, :], zero), axis=-1)
    z_values = contract("mwu,muv->mwv", j_row, coeff)
    z_values = jnp.where(effective_mask[:, None, :], z_values, zero)
    z_dofs = jnp.where(effective_mask, row_dofs, jnp.asarray(-1, dtype=jnp.int32))
    diag_blocks = contract("mwk,mjk->mwj", z_values, z_values)
    finite = (
        sparse_mass.finite
        & jnp.all(jnp.isfinite(j_row))
        & jnp.all(jnp.isfinite(z_values))
        & jnp.all(jnp.isfinite(diag_blocks))
    )
    return MassWhitenedRows(
        z_values,
        z_dofs,
        effective_mask,
        diag_blocks,
        valid_mask,
        topo.nv,
        finite,
    )


__all__ = [
    "ArticulatedSparseTopology",
    "MassWhitenedRows",
    "PreparedSparseArticulatedMass",
    "SparseArticulatedInverseMassOperator",
    "prepare_sparse_articulated_mass",
    "whiten_constraint_rows",
]
