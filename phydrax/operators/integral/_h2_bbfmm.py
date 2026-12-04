#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Kernel-independent Chebyshev BBFMM and level-batched nested H²-matrix operator."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import pi, sqrt
from numbers import Integral
from typing import assert_never, ClassVar, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.core as jax_core
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ..._compute._integral import (
    h2_block_partition,
    h2_chebyshev_pack,
    H2AdmissibilityKind,
    integral_compute_available,
)
from ..._fingerprint import (
    array_bytes_digest,
    array_tree_fingerprint,
    canonical_fingerprint,
)
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...discretization.spatial import MortonAddressPlan, MortonPointHierarchyPlan
from ...linalg import (
    AbstractLinearOperator,
    ArraySpace,
    OperatorCapabilities,
    OperatorProperties,
)
from ...typing import parse
from .layer_potential._hierarchical3d import (
    ACAFactorizationResult,
    partially_pivoted_aca,
)


M2LCompressionKind: TypeAlias = Literal["none", "svd", "aca"]

type KernelCallable = Callable[[Array, Array], ArrayLike]

_M2L_CHUNK_SIZE = 64
_NEAR_CHUNK_SIZE = 32
_RANK_BUCKET_UPPER_BOUNDS = (8, 16, 32)
_MAX_MORTON_BITS = 63


@dataclass(slots=True)
class _SpatialCluster:
    indices: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    diameter: float
    depth: int
    parent: int
    children: tuple[int, ...]
    cheb_nodes: np.ndarray


@final
class ChebyshevTransferLevel(StrictModule, NonTrainableState):
    """Batched child-to-parent Chebyshev transfer matrices at one tree depth."""

    child_clusters: Array
    parent_clusters: Array
    transfer_matrices: Array
    child_ids_static: tuple[int, ...] = eqx.field(static=True)
    parent_ids_static: tuple[int, ...] = eqx.field(static=True)
    depth: int = eqx.field(static=True)


@final
class ChebyshevClusterTreeData(StrictModule, NonTrainableState):
    """Packed level-batched Chebyshev cluster tree for source or target clouds."""

    leaf_cluster_ids: Array
    leaf_point_indices: Array
    leaf_bases: Array
    transfer_levels: tuple[ChebyshevTransferLevel, ...]
    chebyshev_nodes: Array
    cluster_count: int = eqx.field(static=True)
    point_count: int = eqx.field(static=True)
    leaf_count: int = eqx.field(static=True)
    tree_depth: int = eqx.field(static=True)
    nodes_per_cell: int = eqx.field(static=True)
    leaf_ids_static: tuple[int, ...] = eqx.field(static=True)
    leaf_sizes_static: tuple[int, ...] = eqx.field(static=True)
    leaf_point_lists_static: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    cluster_depths_static: tuple[int, ...] = eqx.field(static=True)
    cluster_parents_static: tuple[int, ...] = eqx.field(static=True)
    cluster_children_static: tuple[tuple[int, ...], ...] = eqx.field(static=True)


@final
class ChebyshevM2LDensePlan(StrictModule):
    """Chunked uncompressed M2L interaction tensors."""

    target_clusters: Array
    source_clusters: Array
    matrices: Array
    pair_count: int = eqx.field(static=True)
    pair_clusters_static: tuple[tuple[int, int], ...] = eqx.field(static=True)


@final
class ChebyshevM2LCompressedBucket(StrictModule):
    """Chunked low-rank ``U @ V.T`` M2L bucket for one rank tier."""

    target_clusters: Array
    source_clusters: Array
    left_factors: Array
    right_factors: Array
    pair_count: int = eqx.field(static=True)
    rank: int = eqx.field(static=True)
    pair_clusters_static: tuple[tuple[int, int], ...] = eqx.field(static=True)


@final
class ChebyshevNearPlan(StrictModule):
    """Chunked exact near-field P2P interaction tensors."""

    target_indices: Array
    source_indices: Array
    values: Array
    block_count: int = eqx.field(static=True)
    block_clusters_static: tuple[tuple[int, int], ...] = eqx.field(static=True)
    block_shapes_static: tuple[tuple[int, int], ...] = eqx.field(static=True)


@final
class ChebyshevBBFMMBuildEvidence(StrictModule, NonTrainableState):
    """Compression, storage, and geometry evidence for one nested H² assembly."""

    dimension: int = eqx.field(static=True)
    interpolation_order: int = eqx.field(static=True)
    nodes_per_cell: int = eqx.field(static=True)
    source_count: int = eqx.field(static=True)
    target_count: int = eqx.field(static=True)
    output_channels: int = eqx.field(static=True)
    input_channels: int = eqx.field(static=True)
    source_cluster_count: int = eqx.field(static=True)
    target_cluster_count: int = eqx.field(static=True)
    source_leaf_count: int = eqx.field(static=True)
    target_leaf_count: int = eqx.field(static=True)
    tree_depth: int = eqx.field(static=True)
    far_block_count: int = eqx.field(static=True)
    near_block_count: int = eqx.field(static=True)
    m2l_compression: M2LCompressionKind = eqx.field(static=True)
    maximum_m2l_rank: int = eqx.field(static=True)
    uncompressed_m2l_bytes: int = eqx.field(static=True)
    resident_m2l_bytes: int = eqx.field(static=True)
    total_resident_bytes: int = eqx.field(static=True)
    m2l_compression_ratio: float = eqx.field(static=True)
    maximum_m2l_relative_error: float = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)


def _positive_int(value: int, name: str, /) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer.")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be positive.")
    return result


def _positive_float(value: float, name: str, /) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real number.")
    result = float(value)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    return result


def _normalize_points(points: ArrayLike, name: str, /) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"{name} must be a non-empty 1-D or 2-D point array.")
    if arr.shape[1] not in (1, 2, 3):
        raise ValueError(f"{name} spatial dimension must be 1, 2, or 3.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite coordinates.")
    return arr


def _chebyshev_nodes_1d(order: int, /) -> np.ndarray:
    indices = np.arange(order, dtype=np.float64)
    angles = (2.0 * indices + 1.0) * (pi / (2.0 * float(order)))
    return np.cos(angles)


def _chebyshev_lagrange_1d(coords: np.ndarray, order: int, /) -> np.ndarray:
    """Evaluate exact 1-D Chebyshev Lagrange interpolation matrix ``S_p(coords)``."""
    x = np.asarray(coords, dtype=np.float64).reshape((-1,))
    count = x.shape[0]
    if order == 1:
        return np.ones((count, 1), dtype=np.float64)
    cheb_vals = np.empty((count, order), dtype=np.float64)
    cheb_vals[:, 0] = 1.0
    cheb_vals[:, 1] = x
    for degree in range(2, order):
        cheb_vals[:, degree] = (
            2.0 * x * cheb_vals[:, degree - 1] - cheb_vals[:, degree - 2]
        )
    node_idx = np.arange(order, dtype=np.float64)
    angles = (2.0 * node_idx + 1.0) * (pi / (2.0 * float(order)))
    degrees = np.arange(order, dtype=np.float64)[:, None]
    weights = np.cos(degrees * angles[None, :])
    weights[0, :] = 1.0 / float(order)
    weights[1:, :] *= 2.0 / float(order)
    return cheb_vals @ weights


def _normalize_to_box(
    points: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    /,
) -> np.ndarray:
    center = 0.5 * (lower + upper)
    half = 0.5 * (upper - lower)
    safe_half = np.where(half > 0.0, half, 1.0)
    return np.where(
        half[None, :] > 0.0,
        (points - center[None, :]) / safe_half[None, :],
        0.0,
    )


def _tensor_lagrange_matrix(local_coords: np.ndarray, order: int, /) -> np.ndarray:
    count, dim = local_coords.shape
    basis = _chebyshev_lagrange_1d(local_coords[:, 0], order)
    for axis in range(1, dim):
        factor = _chebyshev_lagrange_1d(local_coords[:, axis], order)
        basis = (basis[:, :, None] * factor[:, None, :]).reshape((count, -1))
    return basis


def _box_chebyshev_nodes(
    lower: np.ndarray,
    upper: np.ndarray,
    nodes_1d: np.ndarray,
    /,
) -> np.ndarray:
    center = 0.5 * (lower + upper)
    half = 0.5 * (upper - lower)
    grids = tuple(center[axis] + half[axis] * nodes_1d for axis in range(lower.shape[0]))
    mesh = np.meshgrid(*grids, indexing="ij")
    return np.stack([axis_grid.reshape((-1,)) for axis_grid in mesh], axis=-1)


def _child_to_parent_transfer(
    child_lower: np.ndarray,
    child_upper: np.ndarray,
    parent_lower: np.ndarray,
    parent_upper: np.ndarray,
    nodes_1d: np.ndarray,
    order: int,
    /,
) -> np.ndarray:
    dim = child_lower.shape[0]
    p_center = 0.5 * (parent_lower + parent_upper)
    p_half = 0.5 * (parent_upper - parent_lower)
    c_center = 0.5 * (child_lower + child_upper)
    c_half = 0.5 * (child_upper - child_lower)
    transfer = np.ones((1, 1), dtype=np.float64)
    for axis in range(dim):
        child_coords = c_center[axis] + c_half[axis] * nodes_1d
        if p_half[axis] > 0.0:
            local = (child_coords - p_center[axis]) / p_half[axis]
        else:
            local = np.zeros_like(nodes_1d)
        axis_transfer = _chebyshev_lagrange_1d(local, order)
        transfer = np.kron(transfer, axis_transfer)
    return transfer


def _morton_bounds(points: np.ndarray, /) -> tuple[tuple[float, ...], tuple[float, ...]]:
    lower = np.min(points, axis=0)
    upper = np.max(points, axis=0)
    span = upper - lower
    scale = max(float(np.max(span)), 1.0)
    pad = np.maximum(span * 1.0e-5, scale * 1.0e-6)
    return tuple((lower - pad).tolist()), tuple((upper + pad).tolist())


def _build_spatial_tree(
    points: np.ndarray,
    leaf_size: int,
    maximum_depth: int,
    nodes_1d: np.ndarray,
    /,
) -> list[_SpatialCluster]:
    """Build a deterministic adaptive 1D/2D/3D cluster tree via ``MortonPointHierarchyPlan``."""
    count, dim = points.shape
    lower_box, upper_box = _morton_bounds(points)
    morton_depth = min(maximum_depth, _MAX_MORTON_BITS // dim)
    address_plan = MortonAddressPlan(lower_box, upper_box, morton_depth)
    hierarchy_plan = MortonPointHierarchyPlan(
        address_plan,
        count,
        target_leaf_occupancy=leaf_size,
    )
    state = hierarchy_plan.build(jnp.asarray(points, dtype=jnp.float64))
    if not bool(state.evidence.successful):
        raise ValueError("Morton point hierarchy construction failed.")

    order = np.asarray(state.storage_to_logical, dtype=np.int32)
    node_active = np.asarray(state.node_active, dtype=np.bool_)
    node_children = np.asarray(state.node_children, dtype=np.int32)
    node_starts = np.asarray(state.node_item_starts, dtype=np.int32)
    node_counts = np.asarray(state.node_item_counts, dtype=np.int32)
    root_slot = int(np.asarray(state.root_slot))

    clusters: list[_SpatialCluster] = []

    def visit(slot: int, parent_id: int, depth: int) -> int:
        active_children = [
            int(child)
            for child in node_children[slot]
            if child >= 0 and bool(node_active[child]) and node_counts[child] > 0
        ]
        while len(active_children) == 1:
            slot = active_children[0]
            active_children = [
                int(child)
                for child in node_children[slot]
                if child >= 0 and bool(node_active[child]) and node_counts[child] > 0
            ]
        start = int(node_starts[slot])
        size = int(node_counts[slot])
        indices = order[start : start + size].copy()
        selected = points[indices]
        box_lower = np.min(selected, axis=0)
        box_upper = np.max(selected, axis=0)
        diameter = float(np.linalg.norm(box_upper - box_lower))
        cheb_nodes = _box_chebyshev_nodes(box_lower, box_upper, nodes_1d)
        cluster_id = len(clusters)
        clusters.append(
            _SpatialCluster(
                indices=indices,
                lower=box_lower,
                upper=box_upper,
                diameter=diameter,
                depth=depth,
                parent=parent_id,
                children=(),
                cheb_nodes=cheb_nodes,
            )
        )
        if not active_children:
            return cluster_id
        child_ids = tuple(
            visit(child_slot, cluster_id, depth + 1) for child_slot in active_children
        )
        clusters[cluster_id].children = child_ids
        return cluster_id

    visit(root_slot, -1, 0)
    return clusters


def _is_admissible(
    target: _SpatialCluster,
    source: _SpatialCluster,
    eta: float,
    /,
) -> bool:
    gap = np.maximum(
        np.maximum(target.lower - source.upper, source.lower - target.upper),
        0.0,
    )
    distance = float(np.linalg.norm(gap))
    return distance > 0.0 and max(target.diameter, source.diameter) <= eta * distance


def _pack_spatial_cluster_tree_arrays(
    clusters: list[_SpatialCluster],
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lower = np.stack([cluster.lower for cluster in clusters], axis=0).astype(
        np.float64, copy=False
    )
    upper = np.stack([cluster.upper for cluster in clusters], axis=0).astype(
        np.float64, copy=False
    )
    diameters = np.asarray([cluster.diameter for cluster in clusters], dtype=np.float64)
    child_offsets = np.empty((len(clusters) + 1,), dtype=np.int64)
    child_offsets[0] = 0
    children_list: list[int] = []
    for idx, cluster in enumerate(clusters):
        children_list.extend(cluster.children)
        child_offsets[idx + 1] = len(children_list)
    children = np.asarray(children_list, dtype=np.int32)
    return lower, upper, diameters, child_offsets, children


def _partition_block_tree(
    target_clusters: list[_SpatialCluster],
    source_clusters: list[_SpatialCluster],
    eta: float,
    maximum_blocks: int,
    /,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    if integral_compute_available():
        t_lo, t_hi, t_diam, t_off, t_ch = _pack_spatial_cluster_tree_arrays(
            target_clusters
        )
        if target_clusters is source_clusters:
            s_lo, s_hi, s_diam, s_off, s_ch = t_lo, t_hi, t_diam, t_off, t_ch
        else:
            s_lo, s_hi, s_diam, s_off, s_ch = _pack_spatial_cluster_tree_arrays(
                source_clusters
            )
        far_t, far_s, near_t, near_s = h2_block_partition(
            dim=t_lo.shape[1],
            admissibility_kind=H2AdmissibilityKind.BOX,
            admissibility=eta,
            maximum_blocks=maximum_blocks,
            target_root=0,
            target_centers=None,
            target_lower=t_lo,
            target_upper=t_hi,
            target_diameters=t_diam,
            target_child_offsets=t_off,
            target_children=t_ch,
            source_root=0,
            source_centers=None,
            source_lower=s_lo,
            source_upper=s_hi,
            source_diameters=s_diam,
            source_child_offsets=s_off,
            source_children=s_ch,
            capacity_error_message=(
                "Chebyshev BBFMM block partition exceeded maximum_blocks."
            ),
        )
        far_pairs = list(zip(far_t.tolist(), far_s.tolist(), strict=True))
        near_pairs = list(zip(near_t.tolist(), near_s.tolist(), strict=True))
        return far_pairs, near_pairs

    far_pairs: list[tuple[int, int]] = []
    near_pairs: list[tuple[int, int]] = []

    def visit(t_id: int, s_id: int) -> None:
        if len(far_pairs) + len(near_pairs) >= maximum_blocks:
            raise ValueError("Chebyshev BBFMM block partition exceeded maximum_blocks.")
        target = target_clusters[t_id]
        source = source_clusters[s_id]
        if _is_admissible(target, source, eta):
            far_pairs.append((t_id, s_id))
            return
        if not target.children and not source.children:
            near_pairs.append((t_id, s_id))
            return
        split_target = bool(target.children) and (
            not source.children or target.diameter >= source.diameter
        )
        if split_target:
            for child in target.children:
                visit(child, s_id)
        else:
            for child in source.children:
                visit(t_id, child)

    visit(0, 0)
    return far_pairs, near_pairs


def _pack_cluster_tree(
    clusters: list[_SpatialCluster],
    points: np.ndarray,
    nodes_1d: np.ndarray,
    order: int,
    /,
) -> ChebyshevClusterTreeData:
    cluster_count = len(clusters)
    point_count = points.shape[0]
    nodes_per_cell = order ** points.shape[1]
    leaf_ids = [idx for idx, cluster in enumerate(clusters) if not cluster.children]
    max_leaf_size = max(clusters[idx].indices.size for idx in leaf_ids)
    leaf_point_indices = np.full(
        (len(leaf_ids), max_leaf_size),
        point_count,
        dtype=np.int32,
    )
    leaf_bases = np.zeros(
        (len(leaf_ids), max_leaf_size, nodes_per_cell), dtype=np.float64
    )
    leaf_sizes: list[int] = []
    leaf_point_lists: list[tuple[int, ...]] = []
    for pos, leaf_id in enumerate(leaf_ids):
        cluster = clusters[leaf_id]
        m = cluster.indices.size
        leaf_point_indices[pos, :m] = cluster.indices
        leaf_sizes.append(m)
        leaf_point_lists.append(tuple(cluster.indices.tolist()))

    transfer_levels: list[ChebyshevTransferLevel] = []
    if integral_compute_available():
        edge_depths: list[int] = []
        edge_children_list: list[int] = []
        edge_parents_list: list[int] = []
        for parent_id, parent in enumerate(clusters):
            for child_id in parent.children:
                edge_depths.append(clusters[child_id].depth)
                edge_children_list.append(child_id)
                edge_parents_list.append(parent_id)
        cluster_lower = np.stack([c.lower for c in clusters], axis=0).astype(
            np.float64, copy=False
        )
        cluster_upper = np.stack([c.upper for c in clusters], axis=0).astype(
            np.float64, copy=False
        )
        leaf_bases, edge_transfers = h2_chebyshev_pack(
            order=order,
            points=points,
            cluster_lower=cluster_lower,
            cluster_upper=cluster_upper,
            leaf_cluster_ids=np.asarray(leaf_ids, dtype=np.int32),
            leaf_sizes=np.asarray(leaf_sizes, dtype=np.int32),
            leaf_point_indices=leaf_point_indices,
            edge_children=np.asarray(edge_children_list, dtype=np.int32),
            edge_parents=np.asarray(edge_parents_list, dtype=np.int32),
        )
        grouped_positions: dict[int, list[int]] = {}
        for edge_pos, depth in enumerate(edge_depths):
            grouped_positions.setdefault(depth, []).append(edge_pos)
        for depth in sorted(grouped_positions):
            positions = grouped_positions[depth]
            child_ids = tuple(edge_children_list[pos] for pos in positions)
            parent_ids = tuple(edge_parents_list[pos] for pos in positions)
            matrices = edge_transfers[positions]
            transfer_levels.append(
                ChebyshevTransferLevel(
                    child_clusters=jnp.asarray(child_ids, dtype=jnp.int32),
                    parent_clusters=jnp.asarray(parent_ids, dtype=jnp.int32),
                    transfer_matrices=jnp.asarray(matrices, dtype=jnp.float64),
                    child_ids_static=child_ids,
                    parent_ids_static=parent_ids,
                    depth=depth,
                )
            )
    else:
        for pos, leaf_id in enumerate(leaf_ids):
            cluster = clusters[leaf_id]
            m = cluster.indices.size
            local = _normalize_to_box(
                points[cluster.indices], cluster.lower, cluster.upper
            )
            leaf_bases[pos, :m, :] = _tensor_lagrange_matrix(local, order)

        edges_by_depth: dict[int, list[tuple[int, int, np.ndarray]]] = {}
        for parent_id, parent in enumerate(clusters):
            for child_id in parent.children:
                child = clusters[child_id]
                transfer = _child_to_parent_transfer(
                    child.lower,
                    child.upper,
                    parent.lower,
                    parent.upper,
                    nodes_1d,
                    order,
                )
                edges_by_depth.setdefault(child.depth, []).append(
                    (child_id, parent_id, transfer)
                )

        for depth in sorted(edges_by_depth):
            edges = edges_by_depth[depth]
            child_ids = tuple(edge[0] for edge in edges)
            parent_ids = tuple(edge[1] for edge in edges)
            matrices = np.stack([edge[2] for edge in edges], axis=0)
            transfer_levels.append(
                ChebyshevTransferLevel(
                    child_clusters=jnp.asarray(child_ids, dtype=jnp.int32),
                    parent_clusters=jnp.asarray(parent_ids, dtype=jnp.int32),
                    transfer_matrices=jnp.asarray(matrices, dtype=jnp.float64),
                    child_ids_static=child_ids,
                    parent_ids_static=parent_ids,
                    depth=depth,
                )
            )

    cheb_nodes = np.stack([cluster.cheb_nodes for cluster in clusters], axis=0)
    tree_depth = max(cluster.depth for cluster in clusters)
    return ChebyshevClusterTreeData(
        leaf_cluster_ids=jnp.asarray(leaf_ids, dtype=jnp.int32),
        leaf_point_indices=jnp.asarray(leaf_point_indices),
        leaf_bases=jnp.asarray(leaf_bases),
        transfer_levels=tuple(transfer_levels),
        chebyshev_nodes=jnp.asarray(cheb_nodes, dtype=jnp.float64),
        cluster_count=cluster_count,
        point_count=point_count,
        leaf_count=len(leaf_ids),
        tree_depth=tree_depth,
        nodes_per_cell=nodes_per_cell,
        leaf_ids_static=tuple(leaf_ids),
        leaf_sizes_static=tuple(leaf_sizes),
        leaf_point_lists_static=tuple(leaf_point_lists),
        cluster_depths_static=tuple(cluster.depth for cluster in clusters),
        cluster_parents_static=tuple(cluster.parent for cluster in clusters),
        cluster_children_static=tuple(cluster.children for cluster in clusters),
    )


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


def _validate_h2_properties(
    properties: OperatorProperties,
    source: ArraySpace,
    target: ArraySpace,
    /,
) -> None:
    if properties.rank is not None and properties.rank > min(source.size, target.size):
        raise ValueError("Certified operator rank exceeds the operator dimensions.")
    square_required = (
        properties.diagonal
        or properties.triangular
        or properties.self_adjoint
        or properties.positive_definite
        or properties.positive_semidefinite
    )
    if square_required and not source.compatible(target):
        raise ValueError("Square operator properties require compatible spaces.")


def _batched_svd_factors(matrices: Array, /) -> tuple[Array, Array, Array]:
    """Compute batched economy SVD factors ``(U, S, Vh)``."""
    u_arr, s_arr, vh_arr = jnp.linalg.svd(matrices, full_matrices=False)
    return u_arr, s_arr, vh_arr


def _probe_kernel(
    kernel: KernelCallable,
    target_tree: ChebyshevClusterTreeData,
    source_tree: ChebyshevClusterTreeData,
    target_points: Array,
    source_points: Array,
    far_pairs: tuple[tuple[int, int], ...],
    /,
) -> tuple[bool, int, int, jnp.dtype, bool]:
    if far_pairs:
        t0, s0 = far_pairs[0]
        probe_x = target_tree.chebyshev_nodes[t0, :1, :]
        probe_y = source_tree.chebyshev_nodes[s0, :1, :]
    else:
        probe_x = target_points[:1, :]
        probe_y = source_points[:1, :]
    raw = jnp.asarray(kernel(probe_x, probe_y))
    if not jnp.issubdtype(raw.dtype, jnp.inexact):
        value_dtype = jnp.dtype(jnp.float64)
    else:
        value_dtype = raw.dtype
    is_traced = isinstance(raw, jax_core.Tracer)
    if raw.ndim == 2 and raw.shape == (1, 1):
        return True, 1, 1, value_dtype, is_traced
    if (
        raw.ndim == 4
        and raw.shape[:2] == (1, 1)
        and raw.shape[2] > 0
        and raw.shape[3] > 0
    ):
        return False, raw.shape[2], raw.shape[3], value_dtype, is_traced
    raise ValueError(
        "Kernel must return shape (M, N) for scalar kernels or "
        f"(M, N, c_out, c_in) for matrix-valued kernels; got {raw.shape}."
    )


def _evaluate_kernel_block_4d(
    kernel: KernelCallable,
    x: Array,
    y: Array,
    scalar_kernel: bool,
    c_out: int,
    c_in: int,
    dtype: jnp.dtype,
    /,
) -> Array:
    raw = jnp.asarray(kernel(x, y), dtype=dtype)
    expected = (
        (x.shape[0], y.shape[0])
        if scalar_kernel
        else (x.shape[0], y.shape[0], c_out, c_in)
    )
    if raw.shape != expected:
        raise ValueError(f"Kernel returned shape {raw.shape}; expected {expected}.")
    if scalar_kernel:
        return raw[:, :, None, None]
    return raw


def _evaluate_m2l_matrix(
    kernel: KernelCallable,
    x_nodes: Array,
    y_nodes: Array,
    scalar_kernel: bool,
    c_out: int,
    c_in: int,
    dtype: jnp.dtype,
    /,
) -> Array:
    block4 = _evaluate_kernel_block_4d(
        kernel, x_nodes, y_nodes, scalar_kernel, c_out, c_in, dtype
    )
    k_t, k_s = x_nodes.shape[0], y_nodes.shape[0]
    return jnp.transpose(block4, (0, 2, 1, 3)).reshape((k_t * c_out, k_s * c_in))


def _bucket_index_for_rank(rank: int, /) -> int:
    for idx, bound in enumerate(_RANK_BUCKET_UPPER_BOUNDS):
        if rank <= bound:
            return idx
    return len(_RANK_BUCKET_UPPER_BOUNDS)


def _balanced_chunking(count: int, max_chunk: int, /) -> tuple[int, int, int]:
    num_chunks = (count + max_chunk - 1) // max_chunk
    chunk_size = (count + num_chunks - 1) // num_chunks
    return num_chunks, chunk_size, num_chunks * chunk_size


def _pack_compressed_buckets(
    entries: list[tuple[int, int, Array, Array, int]],
    target_cluster_count: int,
    source_cluster_count: int,
    m_dim: int,
    n_dim: int,
    dtype: jnp.dtype,
    /,
) -> tuple[ChebyshevM2LCompressedBucket, ...]:
    grouped: dict[int, list[tuple[int, int, Array, Array, int]]] = {}
    for item in entries:
        grouped.setdefault(_bucket_index_for_rank(item[4]), []).append(item)
    buckets: list[ChebyshevM2LCompressedBucket] = []
    for key in sorted(grouped):
        items = grouped[key]
        count = len(items)
        bucket_rank = max(1, max(item[4] for item in items))
        num_chunks, chunk_size, padded = _balanced_chunking(count, _M2L_CHUNK_SIZE)
        tgt_arr = np.full((padded,), target_cluster_count, dtype=np.int32)
        src_arr = np.full((padded,), source_cluster_count, dtype=np.int32)
        left_arr = np.zeros((padded, m_dim, bucket_rank), dtype=dtype)
        right_arr = np.zeros((padded, n_dim, bucket_rank), dtype=dtype)
        pair_clusters: list[tuple[int, int]] = []
        for idx, (t_id, s_id, left_f, right_f, r_i) in enumerate(items):
            tgt_arr[idx] = t_id
            src_arr[idx] = s_id
            pair_clusters.append((t_id, s_id))
            if r_i > 0:
                left_arr[idx, :, :r_i] = np.asarray(left_f[:, :r_i], dtype=dtype)
                right_arr[idx, :, :r_i] = np.asarray(right_f[:, :r_i], dtype=dtype)
        buckets.append(
            ChebyshevM2LCompressedBucket(
                target_clusters=jnp.asarray(tgt_arr.reshape((num_chunks, chunk_size))),
                source_clusters=jnp.asarray(src_arr.reshape((num_chunks, chunk_size))),
                left_factors=jnp.asarray(
                    left_arr.reshape((num_chunks, chunk_size, m_dim, bucket_rank))
                ),
                right_factors=jnp.asarray(
                    right_arr.reshape((num_chunks, chunk_size, n_dim, bucket_rank))
                ),
                pair_count=count,
                rank=bucket_rank,
                pair_clusters_static=tuple(pair_clusters),
            )
        )
    return tuple(buckets)


def _assemble_m2l_dense(
    kernel: KernelCallable,
    target_tree: ChebyshevClusterTreeData,
    source_tree: ChebyshevClusterTreeData,
    far_pairs: tuple[tuple[int, int], ...],
    scalar_kernel: bool,
    c_out: int,
    c_in: int,
    dtype: jnp.dtype,
    /,
) -> ChebyshevM2LDensePlan:
    count = len(far_pairs)
    num_chunks, chunk_size, padded = _balanced_chunking(count, _M2L_CHUNK_SIZE)
    tgt_ids = np.full((padded,), target_tree.cluster_count, dtype=np.int32)
    src_ids = np.full((padded,), source_tree.cluster_count, dtype=np.int32)
    valid = np.zeros((padded,), dtype=np.bool_)
    safe_tgt = np.zeros((padded,), dtype=np.int32)
    safe_src = np.zeros((padded,), dtype=np.int32)
    first_t, first_s = far_pairs[0]
    safe_tgt[:] = first_t
    safe_src[:] = first_s
    for idx, (t_id, s_id) in enumerate(far_pairs):
        tgt_ids[idx] = t_id
        src_ids[idx] = s_id
        safe_tgt[idx] = t_id
        safe_src[idx] = s_id
        valid[idx] = True

    safe_t_chunks = jnp.asarray(safe_tgt.reshape((num_chunks, chunk_size)))
    safe_s_chunks = jnp.asarray(safe_src.reshape((num_chunks, chunk_size)))
    valid_chunks = jnp.asarray(valid.reshape((num_chunks, chunk_size)))

    def eval_one(t_id: Array, s_id: Array, is_valid: Array) -> Array:
        mat = _evaluate_m2l_matrix(
            kernel,
            target_tree.chebyshev_nodes[t_id],
            source_tree.chebyshev_nodes[s_id],
            scalar_kernel,
            c_out,
            c_in,
            dtype,
        )
        return jnp.where(is_valid, mat, jnp.zeros((), dtype=dtype))

    def eval_chunk(
        _carry: None,
        chunk: tuple[Array, Array, Array],
    ) -> tuple[None, Array]:
        t_c, s_c, v_c = chunk
        mats = jax.vmap(eval_one)(t_c, s_c, v_c)
        return None, mats

    _, matrices = jax.lax.scan(
        eval_chunk, None, (safe_t_chunks, safe_s_chunks, valid_chunks)
    )
    return ChebyshevM2LDensePlan(
        target_clusters=jnp.asarray(tgt_ids.reshape((num_chunks, chunk_size))),
        source_clusters=jnp.asarray(src_ids.reshape((num_chunks, chunk_size))),
        matrices=matrices,
        pair_count=count,
        pair_clusters_static=far_pairs,
    )


def _svd_rank_for_singular_values(
    singular_values: np.ndarray,
    tolerance: float,
    rank_cap: int,
    /,
) -> tuple[int, float]:
    total_sq = float(np.sum(singular_values**2))
    if total_sq <= 0.0:
        return 0, 0.0
    tail_sq = np.cumsum(singular_values[::-1] ** 2)[::-1]
    limit = min(singular_values.shape[0], rank_cap)
    threshold_sq = (tolerance**2) * total_sq
    for candidate in range(1, limit + 1):
        rem_sq = (
            float(tail_sq[candidate]) if candidate < singular_values.shape[0] else 0.0
        )
        if rem_sq <= threshold_sq:
            return candidate, sqrt(max(rem_sq, 0.0) / total_sq)
    rem_sq = float(tail_sq[limit]) if limit < singular_values.shape[0] else 0.0
    return limit, sqrt(max(rem_sq, 0.0) / total_sq)


def _assemble_m2l_svd(
    kernel: KernelCallable,
    target_tree: ChebyshevClusterTreeData,
    source_tree: ChebyshevClusterTreeData,
    far_pairs: tuple[tuple[int, int], ...],
    scalar_kernel: bool,
    c_out: int,
    c_in: int,
    dtype: jnp.dtype,
    tolerance: float,
    maximum_rank: int | None,
    is_traced: bool,
    /,
) -> tuple[tuple[ChebyshevM2LCompressedBucket, ...], int, float]:
    dense = _assemble_m2l_dense(
        kernel,
        target_tree,
        source_tree,
        far_pairs,
        scalar_kernel,
        c_out,
        c_in,
        dtype,
    )
    m_dim = target_tree.nodes_per_cell * c_out
    n_dim = source_tree.nodes_per_cell * c_in
    full_rank = min(m_dim, n_dim)
    rank_cap = full_rank if maximum_rank is None else min(full_rank, maximum_rank)

    if is_traced:
        valid_chunks = dense.target_clusters < target_tree.cluster_count
        real_dtype = jnp.empty((), dtype=dtype).real.dtype
        diag_idx = jnp.arange(full_rank, dtype=jnp.int32)
        dummy_vals = jnp.arange(1, full_rank + 1, dtype=real_dtype).astype(dtype)
        dummy_mat = (
            jnp.zeros((m_dim, n_dim), dtype=dtype).at[diag_idx, diag_idx].set(dummy_vals)
        )
        zero = jnp.asarray(0.0, dtype=dtype)

        def svd_chunk(
            _carry: None,
            inputs: tuple[Array, Array],
        ) -> tuple[None, tuple[Array, Array]]:
            mats, valid_c = inputs
            safe_mats = jnp.where(valid_c[:, None, None], mats, dummy_mat[None, :, :])
            u_arr, s_arr, vh_arr = _batched_svd_factors(safe_mats)
            left = u_arr[:, :, :rank_cap] * s_arr[:, None, :rank_cap].astype(dtype)
            right = jnp.swapaxes(vh_arr[:, :rank_cap, :], -1, -2)
            left = jnp.where(valid_c[:, None, None], left, zero)
            right = jnp.where(valid_c[:, None, None], right, zero)
            return None, (left, right)

        _, (left_chunks, right_chunks) = jax.lax.scan(
            svd_chunk, None, (dense.matrices, valid_chunks)
        )
        bucket = ChebyshevM2LCompressedBucket(
            target_clusters=dense.target_clusters,
            source_clusters=dense.source_clusters,
            left_factors=left_chunks,
            right_factors=right_chunks,
            pair_count=dense.pair_count,
            rank=rank_cap,
            pair_clusters_static=far_pairs,
        )
        return (bucket,), rank_cap, 0.0

    count = len(far_pairs)
    chunk_size = dense.matrices.shape[1]
    entries: list[tuple[int, int, Array, Array, int]] = []
    max_rank_seen = 0
    max_rel_err = 0.0
    for chunk_idx in range(dense.matrices.shape[0]):
        u_c, s_c, vh_c = _batched_svd_factors(dense.matrices[chunk_idx])
        s_host = np.asarray(s_c, dtype=np.float64)
        if not np.all(np.isfinite(s_host)):
            raise ValueError("M2L SVD compression produced non-finite singular values.")
        for slot in range(chunk_size):
            pair_idx = chunk_idx * chunk_size + slot
            if pair_idx >= count:
                break
            t_id, s_id = far_pairs[pair_idx]
            rank_i, rel_err = _svd_rank_for_singular_values(
                s_host[slot], tolerance, rank_cap
            )
            left_i = u_c[slot, :, :rank_i] * s_c[slot, None, :rank_i].astype(dtype)
            right_i = jnp.swapaxes(vh_c[slot, :rank_i, :], -1, -2)
            entries.append((t_id, s_id, left_i, right_i, rank_i))
            max_rank_seen = max(max_rank_seen, rank_i)
            max_rel_err = max(max_rel_err, rel_err)

    buckets = _pack_compressed_buckets(
        entries,
        target_tree.cluster_count,
        source_tree.cluster_count,
        m_dim,
        n_dim,
        dtype,
    )
    return buckets, max_rank_seen, max_rel_err


def _assemble_m2l_aca(
    kernel: KernelCallable,
    target_tree: ChebyshevClusterTreeData,
    source_tree: ChebyshevClusterTreeData,
    far_pairs: tuple[tuple[int, int], ...],
    scalar_kernel: bool,
    c_out: int,
    c_in: int,
    dtype: jnp.dtype,
    tolerance: float,
    maximum_rank: int | None,
    is_traced: bool,
    /,
) -> tuple[tuple[ChebyshevM2LCompressedBucket, ...], int, float]:
    if is_traced:
        raise ValueError(
            "ACA M2L compression requires concrete kernel values; use 'none' or 'svd' under jax.jit/jax.grad."
        )
    k_nodes = target_tree.nodes_per_cell
    m_dim = k_nodes * c_out
    n_dim = k_nodes * c_in
    rank_cap = (
        min(m_dim, n_dim) if maximum_rank is None else min(m_dim, n_dim, maximum_rank)
    )
    entries: list[tuple[int, int, Array, Array, int]] = []
    max_rank_seen = 0
    max_rel_err = 0.0
    for t_id, s_id in far_pairs:
        x_nodes = target_tree.chebyshev_nodes[t_id]
        y_nodes = source_tree.chebyshev_nodes[s_id]
        row_cache: dict[int, np.ndarray] = {}
        col_cache: dict[int, np.ndarray] = {}

        def eval_row(
            row_idx: int,
            xn: Array = x_nodes,
            yn: Array = y_nodes,
            cache: dict[int, np.ndarray] = row_cache,
        ) -> np.ndarray:
            node_i = row_idx // c_out
            chan_o = row_idx % c_out
            cached = cache.get(node_i)
            if cached is None:
                block = _evaluate_kernel_block_4d(
                    kernel, xn[node_i : node_i + 1], yn, scalar_kernel, c_out, c_in, dtype
                )
                cached = np.asarray(block[0], dtype=dtype)
                cache[node_i] = cached
            return cached[:, chan_o, :].reshape((n_dim,))

        def eval_col(
            col_idx: int,
            xn: Array = x_nodes,
            yn: Array = y_nodes,
            cache: dict[int, np.ndarray] = col_cache,
        ) -> np.ndarray:
            node_j = col_idx // c_in
            chan_i = col_idx % c_in
            cached = cache.get(node_j)
            if cached is None:
                block = _evaluate_kernel_block_4d(
                    kernel, xn, yn[node_j : node_j + 1], scalar_kernel, c_out, c_in, dtype
                )
                cached = np.asarray(block[:, 0], dtype=dtype)
                cache[node_j] = cached
            return cached[:, :, chan_i].reshape((m_dim,))

        aca = partially_pivoted_aca(
            m_dim,
            n_dim,
            eval_row,
            eval_col,
            tolerance=tolerance,
            maximum_rank=rank_cap,
            recompress=True,
        )
        entries.append((t_id, s_id, aca.left_factor, aca.right_factor, aca.rank))
        max_rank_seen = max(max_rank_seen, aca.rank)
        max_rel_err = max(max_rel_err, aca.estimated_relative_error)

    buckets = _pack_compressed_buckets(
        entries,
        target_tree.cluster_count,
        source_tree.cluster_count,
        m_dim,
        n_dim,
        dtype,
    )
    return buckets, max_rank_seen, max_rel_err


def _assemble_near_plan(
    kernel: KernelCallable,
    target_tree: ChebyshevClusterTreeData,
    source_tree: ChebyshevClusterTreeData,
    target_points: Array,
    source_points: Array,
    near_pairs: tuple[tuple[int, int], ...],
    scalar_kernel: bool,
    c_out: int,
    c_in: int,
    dtype: jnp.dtype,
    /,
) -> ChebyshevNearPlan | None:
    if not near_pairs:
        return None
    count = len(near_pairs)
    tgt_leaf_lookup = {cid: pos for pos, cid in enumerate(target_tree.leaf_ids_static)}
    src_leaf_lookup = {cid: pos for pos, cid in enumerate(source_tree.leaf_ids_static)}
    block_shapes: list[tuple[int, int]] = []
    for t_id, s_id in near_pairs:
        m = target_tree.leaf_sizes_static[tgt_leaf_lookup[t_id]]
        n = source_tree.leaf_sizes_static[src_leaf_lookup[s_id]]
        block_shapes.append((m, n))

    max_m = max(shape[0] for shape in block_shapes)
    max_n = max(shape[1] for shape in block_shapes)
    num_chunks, chunk_size, padded = _balanced_chunking(count, _NEAR_CHUNK_SIZE)
    n_t = target_tree.point_count
    n_s = source_tree.point_count
    dim = target_points.shape[1]

    tgt_idx = np.full((padded, max_m), n_t, dtype=np.int32)
    src_idx = np.full((padded, max_n), n_s, dtype=np.int32)
    tgt_valid = np.zeros((padded, max_m), dtype=np.bool_)
    src_valid = np.zeros((padded, max_n), dtype=np.bool_)
    for pos, ((t_id, s_id), (m, n)) in enumerate(
        zip(near_pairs, block_shapes, strict=True)
    ):
        t_pts = target_tree.leaf_point_lists_static[tgt_leaf_lookup[t_id]]
        s_pts = source_tree.leaf_point_lists_static[src_leaf_lookup[s_id]]
        tgt_idx[pos, :m] = t_pts
        src_idx[pos, :n] = s_pts
        tgt_valid[pos, :m] = True
        src_valid[pos, :n] = True

    all_pts = jnp.concatenate((target_points, source_points), axis=0)
    box_min = jnp.min(all_pts, axis=0)
    box_max = jnp.max(all_pts, axis=0)
    span = jnp.maximum(jnp.max(box_max - box_min), 1.0)
    dummy_t = (box_max + 10.0 * span).reshape((1, dim))
    dummy_s = (box_min - 10.0 * span).reshape((1, dim))
    tgt_pts_padded = jnp.concatenate((target_points, dummy_t), axis=0)
    src_pts_padded = jnp.concatenate((source_points, dummy_s), axis=0)

    tgt_idx_chunks = jnp.asarray(tgt_idx.reshape((num_chunks, chunk_size, max_m)))
    src_idx_chunks = jnp.asarray(src_idx.reshape((num_chunks, chunk_size, max_n)))
    pair_valid = (tgt_valid[:, :, None] & src_valid[:, None, :]).reshape(
        (num_chunks, chunk_size, max_m, max_n)
    )
    pair_valid_chunks = jnp.asarray(pair_valid)

    def eval_one(t_i: Array, s_i: Array, valid_mask: Array) -> Array:
        block = _evaluate_kernel_block_4d(
            kernel,
            tgt_pts_padded[t_i],
            src_pts_padded[s_i],
            scalar_kernel,
            c_out,
            c_in,
            dtype,
        )
        return jnp.where(valid_mask[:, :, None, None], block, jnp.zeros((), dtype=dtype))

    def eval_chunk(
        _carry: None,
        chunk: tuple[Array, Array, Array],
    ) -> tuple[None, Array]:
        t_c, s_c, v_c = chunk
        return None, jax.vmap(eval_one)(t_c, s_c, v_c)

    _, values = jax.lax.scan(
        eval_chunk, None, (tgt_idx_chunks, src_idx_chunks, pair_valid_chunks)
    )
    return ChebyshevNearPlan(
        target_indices=tgt_idx_chunks,
        source_indices=src_idx_chunks,
        values=values,
        block_count=count,
        block_clusters_static=near_pairs,
        block_shapes_static=tuple(block_shapes),
    )


def _tree_resident_bytes(tree: ChebyshevClusterTreeData, /) -> int:
    total = (
        tree.leaf_cluster_ids.size * tree.leaf_cluster_ids.dtype.itemsize
        + tree.leaf_point_indices.size * tree.leaf_point_indices.dtype.itemsize
        + tree.leaf_bases.size * tree.leaf_bases.dtype.itemsize
        + tree.chebyshev_nodes.size * tree.chebyshev_nodes.dtype.itemsize
    )
    for level in tree.transfer_levels:
        total += (
            level.child_clusters.size * level.child_clusters.dtype.itemsize
            + level.parent_clusters.size * level.parent_clusters.dtype.itemsize
            + level.transfer_matrices.size * level.transfer_matrices.dtype.itemsize
        )
    return total


def _m2l_resident_bytes(
    m2l_dense: ChebyshevM2LDensePlan | None,
    m2l_compressed: tuple[ChebyshevM2LCompressedBucket, ...],
    /,
) -> int:
    total = 0
    if m2l_dense is not None:
        total += (
            m2l_dense.matrices.size * m2l_dense.matrices.dtype.itemsize
            + m2l_dense.target_clusters.size * m2l_dense.target_clusters.dtype.itemsize
            + m2l_dense.source_clusters.size * m2l_dense.source_clusters.dtype.itemsize
        )
    for bucket in m2l_compressed:
        total += (
            bucket.left_factors.size * bucket.left_factors.dtype.itemsize
            + bucket.right_factors.size * bucket.right_factors.dtype.itemsize
            + bucket.target_clusters.size * bucket.target_clusters.dtype.itemsize
            + bucket.source_clusters.size * bucket.source_clusters.dtype.itemsize
        )
    return total


def _near_resident_bytes(near_plan: ChebyshevNearPlan | None, /) -> int:
    if near_plan is None:
        return 0
    return (
        near_plan.values.size * near_plan.values.dtype.itemsize
        + near_plan.target_indices.size * near_plan.target_indices.dtype.itemsize
        + near_plan.source_indices.size * near_plan.source_indices.dtype.itemsize
    )


def _normalize_diagonal_shift(
    diagonal_shift: ArrayLike | None,
    symmetric_tree: bool,
    c_out: int,
    c_in: int,
    dtype: jnp.dtype,
    /,
) -> Array | None:
    if diagonal_shift is None:
        return None
    if not symmetric_tree or c_out != c_in:
        raise ValueError(
            "diagonal_shift requires identical source and target clouds with output_channels == input_channels."
        )
    shift = jnp.asarray(diagonal_shift)
    if shift.ndim != 0:
        raise ValueError("diagonal_shift must be a scalar value.")
    return shift.astype(dtype)


@final
class NestedH2LinearOperator(AbstractLinearOperator):
    """Level-batched Chebyshev BBFMM / nested H²-matrix ``AbstractLinearOperator``."""

    _fused_block_action_kind: ClassVar[str] = "fused"

    source_points: Array
    target_points: Array
    source_tree: ChebyshevClusterTreeData
    target_tree: ChebyshevClusterTreeData
    m2l_dense: ChebyshevM2LDensePlan | None
    m2l_compressed: tuple[ChebyshevM2LCompressedBucket, ...]
    near_plan: ChebyshevNearPlan | None
    diagonal_shift: Array | None
    evidence: ChebyshevBBFMMBuildEvidence
    symmetric_tree: bool = eqx.field(static=True)
    scalar_kernel: bool = eqx.field(static=True)
    output_channels: int = eqx.field(static=True)
    input_channels: int = eqx.field(static=True)
    nodes_per_cell: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        source_points: Array,
        target_points: Array,
        source_tree: ChebyshevClusterTreeData,
        target_tree: ChebyshevClusterTreeData,
        m2l_dense: ChebyshevM2LDensePlan | None,
        m2l_compressed: tuple[ChebyshevM2LCompressedBucket, ...],
        near_plan: ChebyshevNearPlan | None,
        diagonal_shift: Array | None,
        evidence: ChebyshevBBFMMBuildEvidence,
        symmetric_tree: bool,
        scalar_kernel: bool,
        output_channels: int,
        input_channels: int,
        dtype: jnp.dtype,
        properties: OperatorProperties | None = None,
        operator_id: str | None = None,
    ) -> None:
        source_shape = (
            (source_tree.point_count,)
            if scalar_kernel
            else (source_tree.point_count, input_channels)
        )
        target_shape = (
            (target_tree.point_count,)
            if scalar_kernel
            else (target_tree.point_count, output_channels)
        )
        source_space = ArraySpace(source_shape, dtype=dtype)
        target_space = ArraySpace(target_shape, dtype=dtype)
        properties_ = OperatorProperties() if properties is None else properties
        if not isinstance(properties_, OperatorProperties):
            raise TypeError("properties must be OperatorProperties or None.")
        _validate_h2_properties(properties_, source_space, target_space)
        identifier = (
            canonical_fingerprint(
                {
                    "kind": "nested-h2-linear-operator",
                    "evidence": evidence.evidence_id,
                    "source": source_space.space_id,
                    "target": target_space.space_id,
                    "diagonal_shift": _content_identity(diagonal_shift),
                }
            )
            if operator_id is None
            else str(operator_id)
        )
        if not identifier:
            raise ValueError("operator_id must be non-empty.")

        self.source = source_space
        self.target = target_space
        self.properties = properties_
        self.capabilities = OperatorCapabilities(
            transpose=True,
            adjoint=True,
            materialize=True,
            diagonal_assembly=symmetric_tree and output_channels == input_channels,
        )
        self.batch_shape = ()
        self.operator_id = identifier
        self.source_points = source_points
        self.target_points = target_points
        self.source_tree = source_tree
        self.target_tree = target_tree
        self.m2l_dense = m2l_dense
        self.m2l_compressed = m2l_compressed
        self.near_plan = near_plan
        self.diagonal_shift = diagonal_shift
        self.evidence = evidence
        self.symmetric_tree = bool(symmetric_tree)
        self.scalar_kernel = bool(scalar_kernel)
        self.output_channels = output_channels
        self.input_channels = input_channels
        self.nodes_per_cell = source_tree.nodes_per_cell

    def _prepare_vector(
        self,
        vector: ArrayLike,
        /,
        *,
        transpose: bool,
    ) -> tuple[Array, tuple[int, ...], jnp.dtype]:
        space = self.target if transpose else self.source
        if not isinstance(space, ArraySpace):
            raise TypeError("NestedH2LinearOperator requires ArraySpace spaces.")
        raw = jnp.asarray(vector)
        if not jnp.issubdtype(raw.dtype, jnp.number):
            raise TypeError("Operator input must have numeric dtype.")
        prefix = space.shape
        if raw.ndim < len(prefix) or raw.shape[: len(prefix)] != prefix:
            raise ValueError(f"Input must begin with shape {prefix}; got {raw.shape}.")
        rhs_shape = raw.shape[len(prefix) :]
        work_dtype = jnp.result_type(raw.dtype, space.dtype)
        rhs_size = int(np.prod(rhs_shape)) if rhs_shape else 1
        n_pts = (
            self.target_tree.point_count if transpose else self.source_tree.point_count
        )
        channels = self.output_channels if transpose else self.input_channels
        normalized = raw.astype(work_dtype).reshape((n_pts, channels, rhs_size))
        return normalized, tuple(rhs_shape), work_dtype

    def _apply_far_field(
        self,
        x_padded: Array,
        work_dtype: jnp.dtype,
        /,
        *,
        transpose: bool,
    ) -> Array:
        in_tree = self.target_tree if transpose else self.source_tree
        out_tree = self.source_tree if transpose else self.target_tree
        in_ch = self.output_channels if transpose else self.input_channels
        out_ch = self.input_channels if transpose else self.output_channels
        k_nodes = self.nodes_per_cell
        rhs = x_padded.shape[2]

        # Stage 1: Batched P2M across all input leaves.
        leaf_x = x_padded[in_tree.leaf_point_indices]
        in_leaf_bases = in_tree.leaf_bases.astype(work_dtype)
        leaf_m = ein.contract("lmk,lmcr->lkcr", in_leaf_bases, leaf_x, backend="jax")
        multipoles = jnp.zeros(
            (in_tree.cluster_count, k_nodes, in_ch, rhs), dtype=work_dtype
        )
        multipoles = multipoles.at[in_tree.leaf_cluster_ids].add(leaf_m)

        # Stage 2: Level-batched upward M2M from deepest level to root.
        for level in reversed(in_tree.transfer_levels):
            child_m = multipoles[level.child_clusters]
            transfer = level.transfer_matrices.astype(work_dtype)
            translated = ein.contract("ekp,ekcr->epcr", transfer, child_m, backend="jax")
            multipoles = multipoles.at[level.parent_clusters].add(translated)

        # Stage 3: Chunked batched M2L sweep via jax.lax.scan.
        m_in_flat = multipoles.reshape((in_tree.cluster_count, k_nodes * in_ch, rhs))
        m_padded = jnp.concatenate(
            (m_in_flat, jnp.zeros((1, k_nodes * in_ch, rhs), dtype=work_dtype)),
            axis=0,
        )
        l_padded = jnp.zeros(
            (out_tree.cluster_count + 1, k_nodes * out_ch, rhs), dtype=work_dtype
        )
        l_padded = self._apply_m2l(m_padded, l_padded, work_dtype, transpose=transpose)
        locals_arr = l_padded[: out_tree.cluster_count].reshape(
            (out_tree.cluster_count, k_nodes, out_ch, rhs)
        )

        # Stage 4: Level-batched downward L2L from root to leaves.
        for level in out_tree.transfer_levels:
            parent_l = locals_arr[level.parent_clusters]
            transfer = level.transfer_matrices.astype(work_dtype)
            translated = ein.contract("ekp,epcr->ekcr", transfer, parent_l, backend="jax")
            locals_arr = locals_arr.at[level.child_clusters].add(translated)

        # Stage 5: Batched L2P across all output leaves.
        leaf_l = locals_arr[out_tree.leaf_cluster_ids]
        out_leaf_bases = out_tree.leaf_bases.astype(work_dtype)
        leaf_y = ein.contract("lmk,lkcr->lmcr", out_leaf_bases, leaf_l, backend="jax")
        y_padded = jnp.zeros((out_tree.point_count + 1, out_ch, rhs), dtype=work_dtype)
        return y_padded.at[out_tree.leaf_point_indices].add(leaf_y)

    def _apply_m2l(
        self,
        m_padded: Array,
        l_padded: Array,
        work_dtype: jnp.dtype,
        /,
        *,
        transpose: bool,
    ) -> Array:
        if self.m2l_dense is not None:
            dense = self.m2l_dense

            def dense_step(
                acc: Array,
                chunk: tuple[Array, Array, Array],
            ) -> tuple[Array, None]:
                tgt_c, src_c, mats = chunk
                mats_w = mats.astype(work_dtype)
                if transpose:
                    gathered = m_padded[tgt_c]
                    contrib = ein.contract(
                        "bmn,bmr->bnr", mats_w, gathered, backend="jax"
                    )
                    return acc.at[src_c].add(contrib), None
                gathered = m_padded[src_c]
                contrib = ein.contract("bmn,bnr->bmr", mats_w, gathered, backend="jax")
                return acc.at[tgt_c].add(contrib), None

            l_padded, _ = jax.lax.scan(
                dense_step,
                l_padded,
                (dense.target_clusters, dense.source_clusters, dense.matrices),
            )
            return l_padded

        for bucket in self.m2l_compressed:

            def compressed_step(
                acc: Array,
                chunk: tuple[Array, Array, Array, Array],
            ) -> tuple[Array, None]:
                tgt_c, src_c, left_f, right_f = chunk
                left_w = left_f.astype(work_dtype)
                right_w = right_f.astype(work_dtype)
                if transpose:
                    gathered = m_padded[tgt_c]
                    mid = ein.contract("bmk,bmr->bkr", left_w, gathered, backend="jax")
                    contrib = ein.contract("bnk,bkr->bnr", right_w, mid, backend="jax")
                    return acc.at[src_c].add(contrib), None
                gathered = m_padded[src_c]
                mid = ein.contract("bnk,bnr->bkr", right_w, gathered, backend="jax")
                contrib = ein.contract("bmk,bkr->bmr", left_w, mid, backend="jax")
                return acc.at[tgt_c].add(contrib), None

            l_padded, _ = jax.lax.scan(
                compressed_step,
                l_padded,
                (
                    bucket.target_clusters,
                    bucket.source_clusters,
                    bucket.left_factors,
                    bucket.right_factors,
                ),
            )
        return l_padded

    def _apply_near_field(
        self,
        x_padded: Array,
        y_padded: Array,
        work_dtype: jnp.dtype,
        /,
        *,
        transpose: bool,
    ) -> Array:
        plan = self.near_plan
        if plan is None:
            return y_padded

        def near_step(
            acc: Array,
            chunk: tuple[Array, Array, Array],
        ) -> tuple[Array, None]:
            tgt_i, src_i, vals = chunk
            vals_w = vals.astype(work_dtype)
            if transpose:
                gathered = x_padded[tgt_i]
                contrib = ein.contract(
                    "bmnoi,bmor->bnir", vals_w, gathered, backend="jax"
                )
                return acc.at[src_i].add(contrib), None
            gathered = x_padded[src_i]
            contrib = ein.contract("bmnoi,bnir->bmor", vals_w, gathered, backend="jax")
            return acc.at[tgt_i].add(contrib), None

        y_padded, _ = jax.lax.scan(
            near_step,
            y_padded,
            (plan.target_indices, plan.source_indices, plan.values),
        )
        return y_padded

    def _apply(self, vector: ArrayLike, /, *, transpose: bool) -> Array:
        x_norm, rhs_shape, work_dtype = self._prepare_vector(vector, transpose=transpose)
        in_ch = x_norm.shape[1]
        rhs = x_norm.shape[2]
        out_tree = self.source_tree if transpose else self.target_tree
        out_ch = self.input_channels if transpose else self.output_channels

        x_padded = jnp.concatenate(
            (x_norm, jnp.zeros((1, in_ch, rhs), dtype=work_dtype)),
            axis=0,
        )
        has_far = self.m2l_dense is not None or bool(self.m2l_compressed)
        if has_far:
            y_padded = self._apply_far_field(x_padded, work_dtype, transpose=transpose)
        else:
            y_padded = jnp.zeros(
                (out_tree.point_count + 1, out_ch, rhs), dtype=work_dtype
            )
        y_padded = self._apply_near_field(
            x_padded, y_padded, work_dtype, transpose=transpose
        )
        result = y_padded[: out_tree.point_count]
        if self.diagonal_shift is not None:
            result = result + self.diagonal_shift.astype(work_dtype) * x_norm
        out_space = self.source if transpose else self.target
        if not isinstance(out_space, ArraySpace):
            raise TypeError("NestedH2LinearOperator requires ArraySpace spaces.")
        return result.reshape(out_space.shape + rhs_shape)

    def mv(self, vector: ArrayLike, /) -> Array:
        return self._apply(vector, transpose=False)

    def transpose_mv(self, vector: ArrayLike, /) -> Array:
        return self._apply(vector, transpose=True)

    def adjoint_mv(self, vector: ArrayLike, /) -> Array:
        return jnp.conj(self.transpose_mv(jnp.conj(jnp.asarray(vector))))

    def _materialize(self, /) -> Array:
        if not isinstance(self.source, ArraySpace) or not isinstance(
            self.target, ArraySpace
        ):
            raise TypeError("NestedH2LinearOperator requires ArraySpace spaces.")
        basis = jnp.eye(self.source.size, dtype=self.source.dtype)
        return self.mv_block(basis)

    def _assemble_diagonal(self, /) -> Array:
        if not self.symmetric_tree or self.output_channels != self.input_channels:
            raise ValueError(
                "Diagonal assembly requires identical source and target clouds with output_channels == input_channels."
            )
        if not isinstance(self.source, ArraySpace):
            raise TypeError("NestedH2LinearOperator requires ArraySpace spaces.")
        n_pts = self.source_tree.point_count
        channels = self.output_channels
        dtype = self.source.dtype
        diag = jnp.zeros((n_pts, channels), dtype=dtype)
        plan = self.near_plan
        if plan is not None:
            chunk_size = plan.values.shape[1]
            chan_idx = jnp.arange(channels, dtype=jnp.int32)
            for idx, ((t_id, s_id), (m, _n)) in enumerate(
                zip(
                    plan.block_clusters_static,
                    plan.block_shapes_static,
                    strict=True,
                )
            ):
                if t_id != s_id:
                    continue
                c_idx = idx // chunk_size
                slot = idx % chunk_size
                pts = plan.target_indices[c_idx, slot, :m]
                block = plan.values[c_idx, slot, :m, :m]
                pt_idx = jnp.arange(m, dtype=jnp.int32)
                self_entries = block[pt_idx, pt_idx][:, chan_idx, chan_idx]
                diag = diag.at[pts].add(self_entries)
        if self.diagonal_shift is not None:
            diag = diag + self.diagonal_shift.astype(dtype)
        return diag.reshape((self.source.size,))


@final
class ChebyshevBBFMMTopology(StrictModule, NonTrainableState):
    """Prepared point-cloud geometry, cluster tree, and Chebyshev transfer topology."""

    plan: ChebyshevBBFMMPlan
    source_points: Array
    target_points: Array
    source_tree: ChebyshevClusterTreeData
    target_tree: ChebyshevClusterTreeData
    far_pairs_static: tuple[tuple[int, int], ...] = eqx.field(static=True)
    near_pairs_static: tuple[tuple[int, int], ...] = eqx.field(static=True)
    symmetric_tree: bool = eqx.field(static=True)
    dimension: int = eqx.field(static=True)
    topology_id: str = eqx.field(static=True)

    def assemble(
        self,
        kernel: KernelCallable,
        /,
        *,
        diagonal_shift: ArrayLike | None = None,
        properties: OperatorProperties | None = None,
        operator_id: str | None = None,
    ) -> NestedH2LinearOperator:
        """Assemble a ``NestedH2LinearOperator`` for ``kernel`` on this topology."""
        if not callable(kernel):
            raise TypeError("kernel must be callable.")
        scalar_kernel, c_out, c_in, value_dtype, is_traced = _probe_kernel(
            kernel,
            self.target_tree,
            self.source_tree,
            self.target_points,
            self.source_points,
            self.far_pairs_static,
        )
        shift_arr = _normalize_diagonal_shift(
            diagonal_shift, self.symmetric_tree, c_out, c_in, value_dtype
        )

        m2l_dense: ChebyshevM2LDensePlan | None = None
        m2l_compressed: tuple[ChebyshevM2LCompressedBucket, ...] = ()
        max_m2l_rank = 0
        max_m2l_error = 0.0
        k_nodes = self.source_tree.nodes_per_cell
        uncompressed_m2l_bytes = (
            len(self.far_pairs_static)
            * (k_nodes * c_out)
            * (k_nodes * c_in)
            * value_dtype.itemsize
        )

        if self.far_pairs_static:
            match self.plan.m2l_compression:
                case "none":
                    m2l_dense = _assemble_m2l_dense(
                        kernel,
                        self.target_tree,
                        self.source_tree,
                        self.far_pairs_static,
                        scalar_kernel,
                        c_out,
                        c_in,
                        value_dtype,
                    )
                    max_m2l_rank = min(k_nodes * c_out, k_nodes * c_in)
                case "svd":
                    if is_traced and self.plan.maximum_m2l_rank is None:
                        m2l_dense = _assemble_m2l_dense(
                            kernel,
                            self.target_tree,
                            self.source_tree,
                            self.far_pairs_static,
                            scalar_kernel,
                            c_out,
                            c_in,
                            value_dtype,
                        )
                        max_m2l_rank = min(k_nodes * c_out, k_nodes * c_in)
                    else:
                        m2l_compressed, max_m2l_rank, max_m2l_error = _assemble_m2l_svd(
                            kernel,
                            self.target_tree,
                            self.source_tree,
                            self.far_pairs_static,
                            scalar_kernel,
                            c_out,
                            c_in,
                            value_dtype,
                            self.plan.compression_tolerance,
                            self.plan.maximum_m2l_rank,
                            is_traced,
                        )
                case "aca":
                    m2l_compressed, max_m2l_rank, max_m2l_error = _assemble_m2l_aca(
                        kernel,
                        self.target_tree,
                        self.source_tree,
                        self.far_pairs_static,
                        scalar_kernel,
                        c_out,
                        c_in,
                        value_dtype,
                        self.plan.compression_tolerance,
                        self.plan.maximum_m2l_rank,
                        is_traced,
                    )
                case unknown:
                    assert_never(unknown)

        near_plan = _assemble_near_plan(
            kernel,
            self.target_tree,
            self.source_tree,
            self.target_points,
            self.source_points,
            self.near_pairs_static,
            scalar_kernel,
            c_out,
            c_in,
            value_dtype,
        )

        resident_m2l = _m2l_resident_bytes(m2l_dense, m2l_compressed)
        tree_bytes = _tree_resident_bytes(self.source_tree)
        if not self.symmetric_tree:
            tree_bytes += _tree_resident_bytes(self.target_tree)
        total_bytes = tree_bytes + resident_m2l + _near_resident_bytes(near_plan)
        compression_ratio = (
            float(uncompressed_m2l_bytes) / float(max(resident_m2l, 1))
            if self.far_pairs_static
            else 1.0
        )

        evidence_payload: dict[str, object] = {
            "kind": "chebyshev-bbfmm-build-evidence",
            "topology": self.topology_id,
            "dtype": value_dtype.name,
            "c_out": c_out,
            "c_in": c_in,
            "m2l_compression": self.plan.m2l_compression,
            "maximum_m2l_rank": max_m2l_rank,
            "resident_m2l_bytes": resident_m2l,
            "m2l_content": _content_identity((m2l_dense, m2l_compressed)),
            "near_content": _content_identity(near_plan),
        }
        evidence = ChebyshevBBFMMBuildEvidence(
            dimension=self.dimension,
            interpolation_order=self.plan.interpolation_order,
            nodes_per_cell=k_nodes,
            source_count=self.source_tree.point_count,
            target_count=self.target_tree.point_count,
            output_channels=c_out,
            input_channels=c_in,
            source_cluster_count=self.source_tree.cluster_count,
            target_cluster_count=self.target_tree.cluster_count,
            source_leaf_count=self.source_tree.leaf_count,
            target_leaf_count=self.target_tree.leaf_count,
            tree_depth=max(self.source_tree.tree_depth, self.target_tree.tree_depth),
            far_block_count=len(self.far_pairs_static),
            near_block_count=len(self.near_pairs_static),
            m2l_compression=self.plan.m2l_compression,
            maximum_m2l_rank=max_m2l_rank,
            uncompressed_m2l_bytes=uncompressed_m2l_bytes,
            resident_m2l_bytes=resident_m2l,
            total_resident_bytes=total_bytes,
            m2l_compression_ratio=compression_ratio,
            maximum_m2l_relative_error=max_m2l_error,
            evidence_id=canonical_fingerprint(evidence_payload),
        )
        return NestedH2LinearOperator(
            source_points=self.source_points,
            target_points=self.target_points,
            source_tree=self.source_tree,
            target_tree=self.target_tree,
            m2l_dense=m2l_dense,
            m2l_compressed=m2l_compressed,
            near_plan=near_plan,
            diagonal_shift=shift_arr,
            evidence=evidence,
            symmetric_tree=self.symmetric_tree,
            scalar_kernel=scalar_kernel,
            output_channels=c_out,
            input_channels=c_in,
            dtype=value_dtype,
            properties=properties,
            operator_id=operator_id,
        )


@final
class ChebyshevBBFMMPlan(StrictModule, NonTrainableState):
    """Static configuration for kernel-independent Chebyshev BBFMM / nested H² operators."""

    interpolation_order: int = eqx.field(static=True)
    leaf_size: int = eqx.field(static=True)
    admissibility: float = eqx.field(static=True)
    m2l_compression: M2LCompressionKind = eqx.field(static=True)
    compression_tolerance: float = eqx.field(static=True)
    maximum_m2l_rank: int | None = eqx.field(static=True)
    maximum_depth: int = eqx.field(static=True)
    maximum_blocks: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        interpolation_order: int = 4,
        leaf_size: int = 16,
        admissibility: float = 1.0,
        m2l_compression: M2LCompressionKind = "svd",
        compression_tolerance: float = 1.0e-7,
        maximum_m2l_rank: int | None = None,
        maximum_depth: int = 12,
        maximum_blocks: int = 500_000,
    ) -> None:
        order = _positive_int(interpolation_order, "interpolation_order")
        leaf = _positive_int(leaf_size, "leaf_size")
        eta = _positive_float(admissibility, "admissibility")
        compression = parse(m2l_compression, M2LCompressionKind, "m2l_compression")
        tol = _positive_float(compression_tolerance, "compression_tolerance")
        max_rank = (
            None
            if maximum_m2l_rank is None
            else _positive_int(maximum_m2l_rank, "maximum_m2l_rank")
        )
        depth = _positive_int(maximum_depth, "maximum_depth")
        blocks = _positive_int(maximum_blocks, "maximum_blocks")
        self.interpolation_order = order
        self.leaf_size = leaf
        self.admissibility = eta
        self.m2l_compression = compression
        self.compression_tolerance = tol
        self.maximum_m2l_rank = max_rank
        self.maximum_depth = depth
        self.maximum_blocks = blocks
        self.plan_id = canonical_fingerprint(
            {
                "kind": "chebyshev-bbfmm-plan",
                "interpolation_order": order,
                "leaf_size": leaf,
                "admissibility": eta,
                "m2l_compression": compression,
                "compression_tolerance": tol,
                "maximum_m2l_rank": max_rank,
                "maximum_depth": depth,
                "maximum_blocks": blocks,
            }
        )

    def prepare(
        self,
        source_points: ArrayLike,
        /,
        *,
        target_points: ArrayLike | None = None,
    ) -> ChebyshevBBFMMTopology:
        """Build the spatial hierarchy, Chebyshev nodes, transfers, and block partition."""
        src = _normalize_points(source_points, "source_points")
        symmetric = target_points is None
        tgt = src if symmetric else _normalize_points(target_points, "target_points")
        if tgt.shape[1] != src.shape[1]:
            raise ValueError(
                "source_points and target_points must have the same spatial dimension."
            )
        nodes_1d = _chebyshev_nodes_1d(self.interpolation_order)
        source_clusters = _build_spatial_tree(
            src, self.leaf_size, self.maximum_depth, nodes_1d
        )
        source_tree = _pack_cluster_tree(
            source_clusters, src, nodes_1d, self.interpolation_order
        )
        if symmetric:
            target_clusters = source_clusters
            target_tree = source_tree
        else:
            target_clusters = _build_spatial_tree(
                tgt, self.leaf_size, self.maximum_depth, nodes_1d
            )
            target_tree = _pack_cluster_tree(
                target_clusters, tgt, nodes_1d, self.interpolation_order
            )
        far_pairs, near_pairs = _partition_block_tree(
            target_clusters, source_clusters, self.admissibility, self.maximum_blocks
        )
        src_arr = jnp.asarray(src, dtype=jnp.float64)
        tgt_arr = src_arr if symmetric else jnp.asarray(tgt, dtype=jnp.float64)
        topology_payload: dict[str, object] = {
            "kind": "chebyshev-bbfmm-topology",
            "plan": self.plan_id,
            "source_count": src.shape[0],
            "target_count": tgt.shape[0],
            "dimension": src.shape[1],
            "symmetric": symmetric,
            "far_blocks": len(far_pairs),
            "near_blocks": len(near_pairs),
            "source_points_digest": array_bytes_digest(src),
        }
        if not symmetric:
            topology_payload["target_points_digest"] = array_bytes_digest(tgt)
        topology_id = canonical_fingerprint(topology_payload)
        return ChebyshevBBFMMTopology(
            plan=self,
            source_points=src_arr,
            target_points=tgt_arr,
            source_tree=source_tree,
            target_tree=target_tree,
            far_pairs_static=tuple(far_pairs),
            near_pairs_static=tuple(near_pairs),
            symmetric_tree=symmetric,
            dimension=src.shape[1],
            topology_id=topology_id,
        )

    def build(
        self,
        source_points: ArrayLike,
        kernel: KernelCallable,
        /,
        *,
        target_points: ArrayLike | None = None,
        diagonal_shift: ArrayLike | None = None,
        properties: OperatorProperties | None = None,
        operator_id: str | None = None,
    ) -> NestedH2LinearOperator:
        """Prepare the hierarchy and assemble a ``NestedH2LinearOperator`` in one call."""
        topology = self.prepare(source_points, target_points=target_points)
        return topology.assemble(
            kernel,
            diagonal_shift=diagonal_shift,
            properties=properties,
            operator_id=operator_id,
        )


__all__ = [
    "ACAFactorizationResult",
    "ChebyshevBBFMMBuildEvidence",
    "ChebyshevBBFMMPlan",
    "ChebyshevBBFMMTopology",
    "ChebyshevClusterTreeData",
    "ChebyshevM2LCompressedBucket",
    "ChebyshevM2LDensePlan",
    "ChebyshevNearPlan",
    "ChebyshevTransferLevel",
    "M2LCompressionKind",
    "NestedH2LinearOperator",
    "partially_pivoted_aca",
]
