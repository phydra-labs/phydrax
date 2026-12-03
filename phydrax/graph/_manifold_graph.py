#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Manifold heat-kernel graph discretization, local PCA frames, and Procrustes transports."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.core as jcore
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .. import ein
from .._dtype_names import inexact_result_type
from .._model import register_artifact_value
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import finite_real_scalar, positive_integer
from ..linalg._dense_svd import economy_svd
from ..metrix._manifold import AbstractGeodesicManifold
from ..sparse import EdgeRelation, route_reduce
from ..typing import Bool, checked, Dim, Float, Int32, parse, Scalar
from ._geometry import knn_graph, radius_graph
from ._ir import GraphIR


ManifoldGraphConnectivity: TypeAlias = Literal["complete", "knn", "radius"]
KNNSymmetrization: TypeAlias = Literal["union", "mutual"]


class NodeDim(Dim):
    """Point-cloud and graph node axis."""


class EdgeDim(Dim):
    """Directed graph edge axis."""


class AmbientDim(Dim):
    """Ambient Euclidean coordinate axis."""


class IntrinsicDim(Dim):
    """Intrinsic manifold tangent dimension axis."""


@final
class ManifoldHeatKernelResult(StrictModule, NonTrainableState):
    """Heat-kernel graph discretization and Coifman-Lafon / Belkin-Niyogi evidence."""

    __strict_contract__ = True

    graph: GraphIR
    density: Float[NodeDim]
    belkin_niyogi_scale: Float[Scalar]
    effective_neighbors: Float[NodeDim]
    bandwidth: float = eqx.field(static=True)
    alpha: float = eqx.field(static=True)
    connectivity: ManifoldGraphConnectivity = eqx.field(static=True)
    intrinsic_dim: int | None = eqx.field(static=True)


@final
class LocalTangentFrameResult(StrictModule, NonTrainableState):
    """Local weighted PCA tangent frames and numerical-regularity evidence."""

    __strict_contract__ = True

    frames: Float[NodeDim, AmbientDim, IntrinsicDim]
    singular_values: Float[NodeDim, IntrinsicDim]
    explained_variance_ratio: Float[NodeDim]
    neighborhood_counts: Int32[NodeDim]
    valid: Bool[NodeDim]
    intrinsic_dim: int = eqx.field(static=True)


@final
class ProcrustesTransportEvidence(StrictModule, NonTrainableState):
    """Singer-Wu Procrustes orthogonal edge transports and orientation evidence."""

    __strict_contract__ = True

    transports: Float[EdgeDim, IntrinsicDim, IntrinsicDim]
    singular_values: Float[EdgeDim, IntrinsicDim]
    min_singular_value: Float[EdgeDim]
    determinants: Float[EdgeDim]
    orientation_reversing: Bool[EdgeDim]


def _require_positive_float(value: float, name: str, /) -> float:
    result = finite_real_scalar(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be strictly positive, got {result}.")
    return result


def _validate_real_points_2d(points: ArrayLike, name: str, /) -> Array:
    array = jnp.asarray(points)
    if jnp.issubdtype(array.dtype, jnp.complexfloating) or array.dtype == jnp.bool_:
        raise TypeError(f"{name} must have a real numeric dtype, got {array.dtype!r}.")
    if not jnp.issubdtype(array.dtype, jnp.floating):
        array = array.astype(inexact_result_type(array.dtype))
    if array.ndim != 2:
        raise ValueError(
            f"{name} must have shape (n_node, ambient_dim); got {array.shape!r}."
        )
    if array.shape[0] < 1:
        raise ValueError(f"{name} must contain at least one point.")
    if array.shape[1] < 1:
        raise ValueError(f"{name} must have positive ambient dimension.")
    nonfinite = jnp.any(~jnp.isfinite(array))
    if isinstance(nonfinite, jcore.Tracer):
        return eqx.error_if(array, nonfinite, f"{name} must contain only finite values.")
    if bool(nonfinite):
        raise ValueError(f"{name} must contain only finite values.")
    return array


def _validate_manifold_points(
    points: ArrayLike,
    manifold: AbstractGeodesicManifold | None,
    distance_fn: Callable[[Array, Array], Array] | None,
    /,
) -> Array:
    if manifold is None and distance_fn is None:
        return _validate_real_points_2d(points, "points")
    array = jnp.asarray(points)
    if array.dtype == jnp.bool_:
        raise TypeError("points must have a numeric dtype, got bool.")
    if not jnp.issubdtype(array.dtype, jnp.inexact):
        array = array.astype(inexact_result_type(array.dtype))
    if array.ndim < 1:
        raise ValueError(f"points must have leading node axis; got {array.shape!r}.")
    if array.shape[0] < 1:
        raise ValueError("points must contain at least one point.")
    if manifold is not None and array.shape[1:] != manifold.point_shape:
        raise ValueError(
            f"points trailing shape {array.shape[1:]!r} must match "
            f"manifold.point_shape {manifold.point_shape!r}."
        )
    nonfinite = jnp.any(~jnp.isfinite(array))
    if isinstance(nonfinite, jcore.Tracer):
        return eqx.error_if(array, nonfinite, "points must contain only finite values.")
    if bool(nonfinite):
        raise ValueError("points must contain only finite values.")
    return array


def _real_float_dtype(dtype: jnp.dtype, /) -> jnp.dtype:
    if jnp.issubdtype(dtype, jnp.complexfloating):
        return jnp.zeros((), dtype=dtype).real.dtype
    if jnp.issubdtype(dtype, jnp.floating):
        return dtype
    return inexact_result_type(dtype)


def _pairwise_euclidean_sqdist(points: Array, /) -> Array:
    def row_sqdist(point: Array, /) -> Array:
        return jnp.sum(jnp.square(points - point[None, :]), axis=-1)

    return jax.vmap(row_sqdist)(points)


def _pairwise_manifold_sqdist(
    points: Array, manifold: AbstractGeodesicManifold, /
) -> Array:
    def row_sqdist(left: Array, /) -> Array:
        return jax.vmap(lambda right: manifold.squared_distance(left, right))(points)

    d2 = jax.vmap(row_sqdist)(points)
    half = jnp.asarray(0.5, dtype=d2.dtype)
    zero = jnp.asarray(0.0, dtype=d2.dtype)
    d2 = jnp.maximum(half * (d2 + d2.T), zero)
    return jnp.where(jnp.eye(points.shape[0], dtype=jnp.bool_), zero, d2)


def _pairwise_custom_sqdist(
    points: Array, distance_fn: Callable[[Array, Array], Array], /
) -> Array:
    def pair_distance(left: Array, right: Array, /) -> Array:
        return jnp.asarray(distance_fn(left, right))

    def row_distance(left: Array, /) -> Array:
        return jax.vmap(lambda right: pair_distance(left, right))(points)

    dist = jax.vmap(row_distance)(points)
    n_nodes = points.shape[0]
    if dist.shape != (n_nodes, n_nodes):
        raise ValueError(
            "distance_fn(x, y) must return a scalar distance; "
            f"got pairwise shape {dist.shape!r}."
        )
    if jnp.issubdtype(dist.dtype, jnp.complexfloating) or dist.dtype == jnp.bool_:
        raise TypeError(
            f"distance_fn must return a real numeric scalar, got {dist.dtype!r}."
        )
    if not jnp.issubdtype(dist.dtype, jnp.floating):
        dist = dist.astype(inexact_result_type(dist.dtype))
    zero = jnp.asarray(0.0, dtype=dist.dtype)
    invalid = jnp.any(~jnp.isfinite(dist) | (dist < zero))
    if isinstance(invalid, jcore.Tracer):
        dist = eqx.error_if(
            dist,
            invalid,
            "distance_fn must return finite nonnegative scalar distances.",
        )
    elif bool(invalid):
        raise ValueError("distance_fn must return finite nonnegative scalar distances.")
    half = jnp.asarray(0.5, dtype=dist.dtype)
    sym_dist = half * (dist + dist.T)
    d2 = jnp.square(sym_dist)
    return jnp.where(jnp.eye(n_nodes, dtype=jnp.bool_), zero, d2)


def _dense_adjacency(
    d2: Array,
    connectivity: ManifoldGraphConnectivity,
    *,
    k: int,
    radius: float | None,
    symmetrization: KNNSymmetrization,
) -> Array:
    n_nodes = d2.shape[0]
    diag_mask = jnp.eye(n_nodes, dtype=jnp.bool_)
    match connectivity:
        case "complete":
            return ~diag_mask
        case "knn":
            if n_nodes == 1:
                return jnp.zeros((1, 1), dtype=jnp.bool_)
            inf = jnp.asarray(jnp.inf, dtype=d2.dtype)
            d2_no_self = jnp.where(diag_mask, inf, d2)
            order = jnp.argsort(d2_no_self, axis=1, stable=True)[:, :k]
            rows = jnp.repeat(jnp.arange(n_nodes, dtype=jnp.int32), k)
            cols = order.reshape((-1,))
            directed = (
                jnp.zeros((n_nodes, n_nodes), dtype=jnp.bool_).at[rows, cols].set(True)
            )
            directed = directed & (~diag_mask)
            match symmetrization:
                case "union":
                    return directed | directed.T
                case "mutual":
                    return directed & directed.T
                case _:
                    assert_never(symmetrization)
        case "radius":
            if radius is None:
                raise ValueError("radius is required when connectivity='radius'.")
            radius_sq = jnp.asarray(radius * radius, dtype=d2.dtype)
            return (d2 <= radius_sq) & (~diag_mask)
        case _:
            assert_never(connectivity)


def _symmetrize_sparse_pairs(
    senders_np: np.ndarray,
    receivers_np: np.ndarray,
    symmetrization: KNNSymmetrization,
    /,
) -> tuple[Array, Array]:
    directed = {
        (s, r)
        for s, r in zip(senders_np.tolist(), receivers_np.tolist(), strict=True)
        if s != r
    }
    match symmetrization:
        case "union":
            undirected = sorted({(min(u, v), max(u, v)) for u, v in directed})
        case "mutual":
            undirected = sorted(
                (u, v) for u, v in directed if u < v and (v, u) in directed
            )
        case _:
            assert_never(symmetrization)
    reciprocal = sorted(pair for u, v in undirected for pair in ((u, v), (v, u)))
    if not reciprocal:
        empty = jnp.zeros((0,), dtype=jnp.int32)
        return empty, empty
    pairs_np = np.asarray(reciprocal, dtype=np.int32)
    return (
        jnp.asarray(pairs_np[:, 0], dtype=jnp.int32),
        jnp.asarray(pairs_np[:, 1], dtype=jnp.int32),
    )


def _large_euclidean_edges(
    points: Array,
    connectivity: ManifoldGraphConnectivity,
    *,
    k: int,
    radius: float | None,
    symmetrization: KNNSymmetrization,
) -> tuple[Array, Array, Array]:
    if isinstance(points, jcore.Tracer):
        raise TypeError(
            "Sparse Euclidean graph construction beyond max_complete_nodes requires "
            "concrete points."
        )
    points_np = np.asarray(jax.device_get(points), dtype=np.float64)
    match connectivity:
        case "knn":
            base = knn_graph(
                points_np,
                k=k,
                node_features=None,
                edge_features=None,
                add_self_edges=False,
                validate=False,
            )
            sym_mode: KNNSymmetrization = symmetrization
        case "radius":
            if radius is None:
                raise ValueError("radius is required when connectivity='radius'.")
            base = radius_graph(
                points_np,
                radius=radius,
                node_features=None,
                edge_features=None,
                add_self_edges=False,
                validate=False,
            )
            sym_mode = "union"
        case "complete":
            raise ValueError("Complete connectivity cannot use sparse fallback.")
        case _:
            assert_never(connectivity)
    if base.senders is None or base.receivers is None:
        empty_idx = jnp.zeros((0,), dtype=jnp.int32)
        empty_d2 = jnp.zeros((0,), dtype=points.dtype)
        return empty_idx, empty_idx, empty_d2
    senders, receivers = _symmetrize_sparse_pairs(
        np.asarray(base.senders, dtype=np.int32),
        np.asarray(base.receivers, dtype=np.int32),
        sym_mode,
    )
    if senders.shape[0] == 0:
        return senders, receivers, jnp.zeros((0,), dtype=points.dtype)
    d2_edges = jnp.sum(jnp.square(points[receivers] - points[senders]), axis=-1)
    return senders, receivers, d2_edges


def _belkin_niyogi_scale(
    n_nodes: int,
    bandwidth: float,
    belkin_niyogi_dim: int | None,
    volume: float | None,
    dtype: jnp.dtype,
    /,
) -> Array:
    if belkin_niyogi_dim is None:
        return jnp.asarray(1.0, dtype=dtype)
    vol = 1.0 if volume is None else volume
    scale = vol / (
        n_nodes * bandwidth * ((4.0 * math.pi * bandwidth) ** (0.5 * belkin_niyogi_dim))
    )
    return jnp.asarray(scale, dtype=dtype)


def _validate_connectivity_args(
    n_nodes: int,
    connectivity: ManifoldGraphConnectivity,
    *,
    k: int,
    radius: float | None,
    max_complete_nodes: int,
    uses_custom_metric: bool,
) -> tuple[int, float | None]:
    if uses_custom_metric and n_nodes > max_complete_nodes:
        raise ValueError(
            f"Pairwise distance materialization for custom manifold/distance_fn with "
            f"n={n_nodes} exceeds max_complete_nodes={max_complete_nodes}. "
            "Increase max_complete_nodes explicitly to materialize all pairs."
        )
    match connectivity:
        case "complete":
            if n_nodes > max_complete_nodes:
                raise ValueError(
                    f"connectivity='complete' with n={n_nodes} exceeds "
                    f"max_complete_nodes={max_complete_nodes}."
                )
            return k, None
        case "knn":
            k_val = positive_integer(k, "k")
            if n_nodes > 1 and k_val >= n_nodes:
                raise ValueError(
                    f"k ({k_val}) must be strictly less than n_nodes ({n_nodes})."
                )
            return k_val, None
        case "radius":
            if radius is None:
                raise ValueError("radius must be provided when connectivity='radius'.")
            return k, _require_positive_float(radius, "radius")
        case _:
            assert_never(connectivity)


def _extract_graph_edges(
    pts: Array,
    connectivity: ManifoldGraphConnectivity,
    *,
    k: int,
    radius: float | None,
    symmetrization: KNNSymmetrization,
    manifold: AbstractGeodesicManifold | None,
    distance_fn: Callable[[Array, Array], Array] | None,
    max_nodes: int,
) -> tuple[Array, Array, Array, jnp.dtype]:
    n_nodes = pts.shape[0]
    uses_custom_metric = manifold is not None or distance_fn is not None
    if not uses_custom_metric and n_nodes > max_nodes:
        senders, receivers, d2_edges = _large_euclidean_edges(
            pts,
            connectivity,
            k=k,
            radius=radius,
            symmetrization=symmetrization,
        )
        return senders, receivers, d2_edges, d2_edges.dtype
    if n_nodes == 1:
        work_dtype = _real_float_dtype(pts.dtype)
        empty_idx = jnp.zeros((0,), dtype=jnp.int32)
        return empty_idx, empty_idx, jnp.zeros((0,), dtype=work_dtype), work_dtype
    if manifold is not None:
        d2 = _pairwise_manifold_sqdist(pts, manifold)
    elif distance_fn is not None:
        d2 = _pairwise_custom_sqdist(pts, distance_fn)
    else:
        d2 = _pairwise_euclidean_sqdist(pts)
    if connectivity == "complete":
        raw_senders_np, raw_receivers_np = np.nonzero(~np.eye(n_nodes, dtype=np.bool_))
        senders = jnp.asarray(raw_senders_np, dtype=jnp.int32)
        receivers = jnp.asarray(raw_receivers_np, dtype=jnp.int32)
        return senders, receivers, d2[senders, receivers], d2.dtype
    adj = _dense_adjacency(
        d2,
        connectivity,
        k=k,
        radius=radius,
        symmetrization=symmetrization,
    )
    if isinstance(adj, jcore.Tracer):
        raise TypeError(
            f"connectivity={connectivity!r} has data-dependent edge topology and "
            "requires concrete points (use connectivity='complete' under jax.jit)."
        )
    raw_senders, raw_receivers = jnp.nonzero(adj)
    senders = raw_senders.astype(jnp.int32)
    receivers = raw_receivers.astype(jnp.int32)
    return senders, receivers, d2[senders, receivers], d2.dtype


@checked
def manifold_heat_kernel_graph(
    points: ArrayLike,
    /,
    *,
    bandwidth: float,
    connectivity: ManifoldGraphConnectivity = "knn",
    k: int = 8,
    radius: float | None = None,
    symmetrization: KNNSymmetrization = "union",
    distance_fn: Callable[[Array, Array], Array] | None = None,
    manifold: AbstractGeodesicManifold | None = None,
    alpha: float = 0.0,
    belkin_niyogi_dim: int | None = None,
    volume: float | None = None,
    max_complete_nodes: int = 2048,
) -> ManifoldHeatKernelResult:
    """Build a symmetric heat-kernel manifold graph with Coifman-Lafon normalization.

    Edges use heat-kernel weights ``k_ij = exp(-d(x_i, x_j)^2 / (4 * bandwidth))``
    with optional Coifman-Lafon density normalization
    ``w_ij = k_ij / (q_i^alpha * q_j^alpha)``, where ``q_i = 1 + sum_{j ~ i} k_ij``.
    Reciprocal directed edge pairs ``(u, v)`` and ``(v, u)`` are emitted in canonical
    lexicographical order with zero self-loops and identical symmetric weights.

    When ``distance_fn`` is provided, ``distance_fn(x, y)`` must return a scalar
    nonnegative metric distance ``d(x, y) >= 0`` (which is squared internally).
    """
    connectivity_ = parse(connectivity, ManifoldGraphConnectivity, "connectivity")
    symmetrization_ = parse(symmetrization, KNNSymmetrization, "symmetrization")
    bandwidth_val = _require_positive_float(bandwidth, "bandwidth")
    alpha_val = finite_real_scalar(alpha, "alpha")
    if alpha_val < 0.0 or alpha_val > 1.0:
        raise ValueError(f"alpha must lie in [0.0, 1.0], got {alpha_val}.")
    if distance_fn is not None and manifold is not None:
        raise ValueError("Cannot specify both `distance_fn` and `manifold`.")
    max_nodes = positive_integer(max_complete_nodes, "max_complete_nodes")
    bn_dim = (
        None
        if belkin_niyogi_dim is None
        else positive_integer(belkin_niyogi_dim, "belkin_niyogi_dim")
    )
    volume_val = None if volume is None else _require_positive_float(volume, "volume")

    pts = _validate_manifold_points(points, manifold, distance_fn)
    n_nodes = pts.shape[0]
    uses_custom_metric = manifold is not None or distance_fn is not None
    k_val, radius_val = _validate_connectivity_args(
        n_nodes,
        connectivity_,
        k=k,
        radius=radius,
        max_complete_nodes=max_nodes,
        uses_custom_metric=uses_custom_metric,
    )
    senders, receivers, d2_edges, work_dtype = _extract_graph_edges(
        pts,
        connectivity_,
        k=k_val,
        radius=radius_val,
        symmetrization=symmetrization_,
        manifold=manifold,
        distance_fn=distance_fn,
        max_nodes=max_nodes,
    )

    four_h = jnp.asarray(4.0 * bandwidth_val, dtype=work_dtype)
    raw_kernel = jnp.exp(-d2_edges / four_h)
    relation = EdgeRelation(senders, receivers, source_size=n_nodes, target_size=n_nodes)
    effective_neighbors = route_reduce(relation, raw_kernel)
    density = jnp.ones((n_nodes,), dtype=work_dtype) + effective_neighbors

    if alpha_val > 0.0:
        alpha_arr = jnp.asarray(alpha_val, dtype=work_dtype)
        q_alpha = jnp.power(density, alpha_arr)
        weights = raw_kernel / (q_alpha[senders] * q_alpha[receivers])
    else:
        weights = raw_kernel

    edge_features: dict[str, Array] = {
        "weight": weights,
        "squared_distance": d2_edges,
    }
    if not uses_custom_metric and pts.ndim == 2:
        edge_features["relative"] = pts[receivers] - pts[senders]

    node_features: dict[str, Array] | None = (
        {"coordinates": pts} if pts.ndim == 2 else None
    )
    graph = GraphIR(
        nodes=node_features,
        edges=edge_features,
        senders=senders,
        receivers=receivers,
        n_node=jnp.asarray([n_nodes], dtype=jnp.int32),
        n_edge=jnp.asarray([senders.shape[0]], dtype=jnp.int32),
        validate=True,
    )
    bn_scale = _belkin_niyogi_scale(
        n_nodes, bandwidth_val, bn_dim, volume_val, work_dtype
    )
    return ManifoldHeatKernelResult(
        graph=graph,
        density=density,
        belkin_niyogi_scale=bn_scale,
        effective_neighbors=effective_neighbors,
        bandwidth=bandwidth_val,
        alpha=alpha_val,
        connectivity=connectivity_,
        intrinsic_dim=bn_dim,
    )


def _canonicalize_frame_signs(frames: Array, /) -> Array:
    """Orient each frame column so its first largest-magnitude entry is nonnegative."""
    pivot_indices = jnp.argmax(jnp.abs(frames), axis=1, keepdims=True)
    pivots = jnp.take_along_axis(frames, pivot_indices, axis=1)
    one = jnp.asarray(1.0, dtype=frames.dtype)
    zero = jnp.asarray(0.0, dtype=frames.dtype)
    signs = jnp.where(pivots < zero, -one, one)
    return frames * signs


def _weighted_displacements_from_neighbors(
    raw_displacements: Array,
    safe_d2: Array,
    active: Array,
    counts: Array,
    bandwidth: float | None,
    /,
) -> tuple[Array, Array]:
    """Compute Gaussian-weighted local displacement matrices ``(N, D, W)``."""
    n_nodes = raw_displacements.shape[0]
    dtype = raw_displacements.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)

    if bandwidth is not None:
        h = jnp.full((n_nodes, 1), bandwidth, dtype=dtype)
    else:
        row_ids = jnp.arange(n_nodes, dtype=jnp.int32)
        low_pos = jnp.maximum((counts - 1) // 2, 0)
        high_pos = jnp.maximum(counts // 2, 0)
        last_pos = jnp.maximum(counts - 1, 0)
        half = jnp.asarray(0.5, dtype=dtype)
        quarter = jnp.asarray(0.25, dtype=dtype)
        med_d2 = half * (safe_d2[row_ids, low_pos] + safe_d2[row_ids, high_pos])
        max_d2 = safe_d2[row_ids, last_pos]
        h_raw = quarter * jnp.where(med_d2 > zero, med_d2, max_d2)
        h = jnp.where((counts > 0) & (h_raw > zero), h_raw, one)[:, None]

    four = jnp.asarray(4.0, dtype=dtype)
    weights = jnp.where(active, jnp.exp(-safe_d2 / (four * h)), zero)
    displacements = jnp.where(active[..., None], raw_displacements, zero)
    weighted = jnp.swapaxes(displacements * jnp.sqrt(weights)[..., None], -1, -2)
    return weighted, counts


def _knn_local_displacements(
    points: Array,
    d2: Array,
    k: int,
    bandwidth: float | None,
    /,
) -> tuple[Array, Array]:
    n_nodes = points.shape[0]
    dtype = points.dtype
    diag_mask = jnp.eye(n_nodes, dtype=jnp.bool_)
    d2_no_self = jnp.where(diag_mask, jnp.asarray(jnp.inf, dtype=dtype), d2)
    neighbor_idx = jnp.argsort(d2_no_self, axis=1, stable=True)[:, :k]
    neighbor_d2 = jnp.take_along_axis(d2, neighbor_idx, axis=1)
    raw_disp = points[neighbor_idx] - points[:, None, :]
    active = jnp.ones((n_nodes, k), dtype=jnp.bool_)
    counts = jnp.full((n_nodes,), k, dtype=jnp.int32)
    return _weighted_displacements_from_neighbors(
        raw_disp, neighbor_d2, active, counts, bandwidth
    )


def _radius_local_displacements(
    points: Array,
    d2: Array,
    radius: float,
    bandwidth: float | None,
    max_complete_nodes: int,
    /,
) -> tuple[Array, Array]:
    n_nodes, ambient_dim = points.shape
    dtype = points.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    diag_mask = jnp.eye(n_nodes, dtype=jnp.bool_)
    radius_sq = jnp.asarray(radius * radius, dtype=dtype)
    active_full = (d2 <= radius_sq) & (~diag_mask)
    counts = jnp.sum(active_full, axis=1, dtype=jnp.int32)

    if n_nodes == 1:
        return jnp.zeros((1, ambient_dim, 0), dtype=dtype), counts

    d2_no_self = jnp.where(diag_mask, jnp.asarray(jnp.inf, dtype=dtype), d2)
    order = jnp.argsort(d2_no_self, axis=1, stable=True)
    sorted_d2 = jnp.take_along_axis(d2_no_self, order, axis=1)

    if isinstance(counts, jcore.Tracer):
        width = min(n_nodes - 1, max_complete_nodes - 1)
    else:
        width = int(np.asarray(jnp.max(counts)))
    if width == 0:
        return jnp.zeros((n_nodes, ambient_dim, 0), dtype=dtype), counts

    neighbor_idx = order[:, :width]
    neighbor_d2 = sorted_d2[:, :width]
    active = jnp.arange(width, dtype=jnp.int32)[None, :] < counts[:, None]
    safe_d2 = jnp.where(active, neighbor_d2, zero)
    raw_disp = points[neighbor_idx] - points[:, None, :]
    return _weighted_displacements_from_neighbors(
        raw_disp, safe_d2, active, counts, bandwidth
    )


def _sparse_local_displacements(
    points: Array,
    *,
    k: int | None,
    radius: float | None,
    bandwidth: float | None,
) -> tuple[Array, Array]:
    """Build local weighted displacements via tiled neighbor search without O(N^2) storage."""
    n_nodes, ambient_dim = points.shape
    dtype = points.dtype
    points_host = np.asarray(jax.device_get(points))
    points_f64 = points_host.astype(np.float64, copy=False)
    if radius is not None:
        base = radius_graph(
            points_f64,
            radius=radius,
            node_features=None,
            edge_features=None,
            add_self_edges=False,
            validate=False,
        )
    else:
        if k is None:
            raise ValueError("Either `k` or `radius` must be specified.")
        base = knn_graph(
            points_f64,
            k=k,
            node_features=None,
            edge_features=None,
            add_self_edges=False,
            validate=False,
        )
    if base.senders is None or base.receivers is None or base.senders.shape[0] == 0:
        counts = jnp.zeros((n_nodes,), dtype=jnp.int32)
        return jnp.zeros((n_nodes, ambient_dim, 0), dtype=dtype), counts

    # In knn_graph / radius_graph, receiver is the query center node and sender is its neighbor.
    neighbors_np = np.asarray(base.senders, dtype=np.int32)
    centers_np = np.asarray(base.receivers, dtype=np.int32)
    counts_np = np.bincount(centers_np, minlength=n_nodes).astype(np.int32)
    width = int(counts_np.max())
    if width == 0:
        counts = jnp.asarray(counts_np, dtype=jnp.int32)
        return jnp.zeros((n_nodes, ambient_dim, 0), dtype=dtype), counts

    edge_d2 = np.sum(
        np.square(points_host[neighbors_np] - points_host[centers_np]), axis=-1
    )
    order = np.lexsort((neighbors_np, edge_d2, centers_np))
    sorted_centers = centers_np[order]
    sorted_neighbors = neighbors_np[order]

    offsets = np.zeros((n_nodes,), dtype=np.int64)
    if n_nodes > 1:
        np.cumsum(counts_np[:-1], out=offsets[1:])
    slot = np.arange(sorted_centers.size, dtype=np.int64) - offsets[sorted_centers]

    neighbor_idx_np = np.zeros((n_nodes, width), dtype=np.int32)
    active_np = np.zeros((n_nodes, width), dtype=np.bool_)
    neighbor_idx_np[sorted_centers, slot] = sorted_neighbors
    active_np[sorted_centers, slot] = True

    neighbor_idx = jnp.asarray(neighbor_idx_np, dtype=jnp.int32)
    active = jnp.asarray(active_np, dtype=jnp.bool_)
    counts = jnp.asarray(counts_np, dtype=jnp.int32)
    zero = jnp.asarray(0.0, dtype=dtype)
    raw_disp = points[neighbor_idx] - points[:, None, :]
    safe_d2 = jnp.where(active, jnp.sum(jnp.square(raw_disp), axis=-1), zero)
    return _weighted_displacements_from_neighbors(
        raw_disp, safe_d2, active, counts, bandwidth
    )


def _weighted_pca_frames(
    weighted: Array,
    intrinsic_dim: int,
    counts: Array,
    /,
) -> LocalTangentFrameResult:
    n_nodes, ambient_dim, width = weighted.shape
    dtype = weighted.dtype
    if width < ambient_dim:
        pad = jnp.zeros((n_nodes, ambient_dim, ambient_dim - width), dtype=dtype)
        matrix = jnp.concatenate((weighted, pad), axis=-1)
    else:
        matrix = weighted

    left_vectors, all_singular, _ = economy_svd(matrix)
    frames = _canonicalize_frame_signs(left_vectors[:, :, :intrinsic_dim])
    singular_values = all_singular[:, :intrinsic_dim]

    total_energy = jnp.sum(jnp.square(all_singular), axis=-1)
    tangent_energy = jnp.sum(jnp.square(singular_values), axis=-1)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    explained_variance_ratio = jnp.clip(
        tangent_energy / jnp.maximum(total_energy, tiny), zero, one
    )

    leading = singular_values[:, 0]
    trailing = singular_values[:, -1]
    rel_tol = jnp.asarray(max(1e-12, 100.0 * float(jnp.finfo(dtype).eps)), dtype=dtype)
    finite = jnp.all(jnp.isfinite(frames), axis=(-2, -1)) & jnp.all(
        jnp.isfinite(singular_values), axis=-1
    )
    well_conditioned = (leading > tiny) & (trailing > rel_tol * leading)
    valid = finite & (counts >= intrinsic_dim) & well_conditioned
    return LocalTangentFrameResult(
        frames=frames,
        singular_values=singular_values,
        explained_variance_ratio=explained_variance_ratio,
        neighborhood_counts=counts,
        valid=valid,
        intrinsic_dim=intrinsic_dim,
    )


def _resolve_tangent_neighborhood(
    n_nodes: int,
    intrinsic_dim: int,
    *,
    k: int | None,
    radius: float | None,
) -> tuple[int | None, float | None]:
    if k is not None and radius is not None:
        raise ValueError("Specify at most one of `k` or `radius`.")
    if radius is not None:
        return None, _require_positive_float(radius, "radius")
    if k is None:
        if n_nodes < 2:
            raise ValueError(
                "points must contain at least 2 points when `k` is inferred."
            )
        return min(n_nodes - 1, max(intrinsic_dim + 4, 2 * intrinsic_dim + 2)), None
    k_val = positive_integer(k, "k")
    if k_val >= n_nodes:
        raise ValueError(f"k ({k_val}) must be strictly less than n_nodes ({n_nodes}).")
    return k_val, None


def estimate_local_tangent_frames(
    points: ArrayLike,
    intrinsic_dim: int,
    /,
    *,
    k: int | None = None,
    radius: float | None = None,
    bandwidth: float | None = None,
    max_complete_nodes: int = 2048,
) -> LocalTangentFrameResult:
    """Estimate orthonormal local tangent frames via Gaussian-weighted local PCA."""
    pts = _validate_real_points_2d(points, "points")
    n_nodes, ambient_dim = pts.shape
    m = positive_integer(intrinsic_dim, "intrinsic_dim")
    if m >= ambient_dim:
        raise ValueError(
            f"intrinsic_dim ({m}) must satisfy 1 <= intrinsic_dim < ambient_dim ({ambient_dim})."
        )
    max_nodes = positive_integer(max_complete_nodes, "max_complete_nodes")
    bandwidth_val = (
        None if bandwidth is None else _require_positive_float(bandwidth, "bandwidth")
    )
    k_val, radius_val = _resolve_tangent_neighborhood(n_nodes, m, k=k, radius=radius)

    if n_nodes > max_nodes:
        if isinstance(pts, jcore.Tracer):
            raise ValueError(
                f"Traced estimate_local_tangent_frames with n={n_nodes} exceeds "
                f"max_complete_nodes={max_nodes}. Increase max_complete_nodes "
                "explicitly to materialize all pairs under tracing."
            )
        weighted, counts = _sparse_local_displacements(
            pts, k=k_val, radius=radius_val, bandwidth=bandwidth_val
        )
    else:
        d2 = _pairwise_euclidean_sqdist(pts)
        if radius_val is not None:
            weighted, counts = _radius_local_displacements(
                pts, d2, radius_val, bandwidth_val, max_nodes
            )
        else:
            if k_val is None:
                raise RuntimeError("Resolved kNN neighborhood count is missing.")
            weighted, counts = _knn_local_displacements(pts, d2, k_val, bandwidth_val)

    return _weighted_pca_frames(weighted, m, counts)


def _validate_edge_indices(value: ArrayLike, name: str, n_nodes: int, /) -> Array:
    array = jnp.asarray(value)
    if not jnp.issubdtype(array.dtype, jnp.integer):
        raise TypeError(f"{name} must have integer dtype, got {array.dtype!r}.")
    if array.ndim != 1:
        raise ValueError(f"{name} must be rank-1, got shape {array.shape!r}.")
    indices = array.astype(jnp.int32)
    if indices.shape[0] > 0 and not isinstance(indices, jcore.Tracer):
        if n_nodes == 0:
            raise ValueError(f"{name} is nonempty but frames has zero nodes.")
        if bool(jnp.any(indices < 0)) or bool(jnp.any(indices >= n_nodes)):
            raise ValueError(f"{name} entries must lie in [0, {n_nodes}).")
    return indices


def procrustes_edge_transports(
    frames: ArrayLike,
    senders: ArrayLike,
    receivers: ArrayLike,
    /,
    *,
    enforce_so: bool = False,
) -> ProcrustesTransportEvidence:
    """Compute Singer-Wu Procrustes orthogonal transports along directed edges.

    For each edge ``e = (u -> v)``, computes the cross-frame Gram matrix
    ``M_e = frames[v]^T @ frames[u]`` and its nearest orthogonal alignment
    ``O_e = U_e @ V_e^T`` in ``O(m)`` (or ``SO(m)`` when ``enforce_so=True``),
    mapping tangent coordinates from sender ``u`` into receiver ``v``.
    ``orientation_reversing`` always diagnoses ``det(O_raw) < 0`` prior to any
    ``SO(m)`` sign flip.
    """
    if not isinstance(enforce_so, bool):
        raise TypeError("enforce_so must be a bool.")
    frame_arr = jnp.asarray(frames)
    if jnp.issubdtype(frame_arr.dtype, jnp.complexfloating) or (
        frame_arr.dtype == jnp.bool_
    ):
        raise TypeError(
            f"frames must have a real numeric dtype, got {frame_arr.dtype!r}."
        )
    if not jnp.issubdtype(frame_arr.dtype, jnp.floating):
        frame_arr = frame_arr.astype(inexact_result_type(frame_arr.dtype))
    if frame_arr.ndim != 3:
        raise ValueError(
            "frames must have shape (n_node, ambient_dim, intrinsic_dim); "
            f"got {frame_arr.shape!r}."
        )
    n_nodes, ambient_dim, intrinsic_dim = frame_arr.shape
    if ambient_dim < 1 or intrinsic_dim < 1:
        raise ValueError("frames ambient_dim and intrinsic_dim must be positive.")
    if intrinsic_dim > ambient_dim:
        raise ValueError(
            f"intrinsic_dim ({intrinsic_dim}) cannot exceed ambient_dim ({ambient_dim})."
        )

    sender_idx = _validate_edge_indices(senders, "senders", n_nodes)
    receiver_idx = _validate_edge_indices(receivers, "receivers", n_nodes)
    if sender_idx.shape != receiver_idx.shape:
        raise ValueError("senders and receivers must have the same length.")

    dtype = frame_arr.dtype
    if sender_idx.shape[0] == 0:
        return ProcrustesTransportEvidence(
            transports=jnp.zeros((0, intrinsic_dim, intrinsic_dim), dtype=dtype),
            singular_values=jnp.zeros((0, intrinsic_dim), dtype=dtype),
            min_singular_value=jnp.zeros((0,), dtype=dtype),
            determinants=jnp.zeros((0,), dtype=dtype),
            orientation_reversing=jnp.zeros((0,), dtype=jnp.bool_),
        )

    gram = ein.contract("eai,eaj->eij", frame_arr[receiver_idx], frame_arr[sender_idx])
    u, singular_values, vt = economy_svd(gram)
    raw_transports = u @ vt
    # Batched signed determinant of small (E, m, m) orthogonal Procrustes blocks
    # diagnoses orientation reversal without forming an inverse.
    raw_determinants = jnp.linalg.det(raw_transports)
    zero = jnp.asarray(0.0, dtype=dtype)
    orientation_reversing = raw_determinants < zero

    if enforce_so:
        one = jnp.asarray(1.0, dtype=dtype)
        last_sign = jnp.where(orientation_reversing, -one, one)
        u_adjusted = u.at[:, :, -1].multiply(last_sign[:, None])
        transports = u_adjusted @ vt
        determinants = raw_determinants * last_sign
    else:
        transports = raw_transports
        determinants = raw_determinants

    min_singular_value = jnp.min(singular_values, axis=-1)
    return ProcrustesTransportEvidence(
        transports=transports,
        singular_values=singular_values,
        min_singular_value=min_singular_value,
        determinants=determinants,
        orientation_reversing=orientation_reversing,
    )


__all__ = [
    "AmbientDim",
    "EdgeDim",
    "IntrinsicDim",
    "KNNSymmetrization",
    "LocalTangentFrameResult",
    "ManifoldGraphConnectivity",
    "ManifoldHeatKernelResult",
    "NodeDim",
    "ProcrustesTransportEvidence",
    "estimate_local_tangent_frames",
    "manifold_heat_kernel_graph",
    "procrustes_edge_transports",
]

for _artifact_type in (
    ManifoldHeatKernelResult,
    LocalTangentFrameResult,
    ProcrustesTransportEvidence,
):
    register_artifact_value(
        f"phydrax.graph.manifold:{_artifact_type.__name__}",
        _artifact_type,
    )

del _artifact_type
