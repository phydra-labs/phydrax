#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Fixed-capacity masked JAX DBSCAN clustering with deterministic canonical IDs."""

from __future__ import annotations

import math
from enum import IntEnum
from typing import assert_never, final, Literal

import equinox as eqx
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import positive_finite_float, positive_integer
from ..typing import Bool, Dim, Float, Identifier, Int32, parse, Scalar


type DistanceMetric = Literal["euclidean", "manhattan"]


class DBSCANStatus(IntEnum):
    """Portable execution status for fixed-capacity masked DBSCAN."""

    SUCCESS = 0
    CLUSTER_CAPACITY_OVERFLOW = 1
    NONFINITE_INPUT = 2


class _PointDim(Dim):
    """Fixed-capacity point/detection slot count."""


class _FeatureDim(Dim):
    """Feature dimension of clustered detection coordinates."""


class _ClusterDim(Dim):
    """Fixed-capacity cluster output slot count."""


def _pairwise_distance(points: Array, metric: DistanceMetric, /) -> Array:
    diff = points[:, None, :] - points[None, :, :]
    match metric:
        case "euclidean":
            return jnp.sqrt(jnp.sum(diff * diff, axis=-1))
        case "manhattan":
            return jnp.sum(jnp.abs(diff), axis=-1)
        case _:
            assert_never(metric)


def _core_connected_components(adjacency: Array, is_core: Array, /) -> Array:
    """Return canonical minimum-index core root for each core point (sentinel ``N`` otherwise)."""
    n = adjacency.shape[0]
    core_adj = adjacency & is_core[:, None] & is_core[None, :]
    eye_core = jnp.eye(n, dtype=jnp.bool_) & is_core[:, None]
    reach = core_adj | eye_core
    steps = max(1, math.ceil(math.log2(max(n, 2))))
    for _ in range(steps):
        reach_int = reach.astype(jnp.int32)
        reach = (reach_int @ reach_int) > 0
    idx = jnp.arange(n, dtype=jnp.int32)[None, :]
    sentinel = jnp.asarray(n, dtype=jnp.int32)
    return jnp.min(jnp.where(reach, idx, sentinel), axis=-1)


@final
class MaskedDBSCANResult(StrictModule, NonTrainableState):
    """Fixed-capacity DBSCAN labels, weighted cluster summaries, and overflow evidence."""

    __strict_contract__ = True

    labels: Int32[_PointDim]
    is_core: Bool[_PointDim]
    cluster_valid: Bool[_ClusterDim]
    cluster_count: Int32[Scalar]
    total_clusters: Int32[Scalar]
    cluster_sizes: Int32[_ClusterDim]
    cluster_weights: Float[_ClusterDim]
    cluster_centroids: Float[_ClusterDim, _FeatureDim]
    overflow: Bool[Scalar]
    status: Int32[Scalar]
    plan_id: Identifier = eqx.field(static=True)


@final
class MaskedDBSCANPlan(StrictModule, NonTrainableState):
    """Zero-host-sync fixed-capacity masked DBSCAN plan with canonical cluster IDs."""

    eps: float = eqx.field(static=True)
    min_points: int = eqx.field(static=True)
    metric: DistanceMetric = eqx.field(static=True)
    max_clusters: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        eps: float,
        min_points: int = 2,
        metric: DistanceMetric = "euclidean",
        max_clusters: int = 32,
    ) -> None:
        resolved_eps = positive_finite_float(eps, "eps")
        resolved_min = positive_integer(min_points, "min_points")
        resolved_metric = parse(metric, DistanceMetric, "metric")
        resolved_max = positive_integer(max_clusters, "max_clusters")
        self.eps = resolved_eps
        self.min_points = resolved_min
        self.metric = resolved_metric
        self.max_clusters = resolved_max
        self.plan_id = canonical_fingerprint(
            {
                "kind": "masked-dbscan-plan",
                "eps": resolved_eps,
                "min_points": resolved_min,
                "metric": resolved_metric,
                "max_clusters": resolved_max,
            }
        )

    def cluster(
        self,
        points: ArrayLike,
        /,
        *,
        valid_mask: ArrayLike | None = None,
        weights: ArrayLike | None = None,
    ) -> MaskedDBSCANResult:
        """Cluster padded ``(N, D)`` points under ``valid_mask`` with optional weights."""
        pts = jnp.asarray(points)
        if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] == 0:
            raise ValueError("points must have nonempty shape (num_points, features).")
        if jnp.issubdtype(pts.dtype, jnp.complexfloating) or pts.dtype == jnp.dtype(
            jnp.bool_
        ):
            raise TypeError("points must be real numeric values.")
        if not jnp.issubdtype(pts.dtype, jnp.floating):
            pts = pts.astype(jnp.float64)
        n, feat = pts.shape
        dtype = pts.dtype

        if valid_mask is None:
            mask = jnp.ones((n,), dtype=jnp.bool_)
        else:
            mask = jnp.asarray(valid_mask, dtype=jnp.bool_)
            if mask.shape != (n,):
                raise ValueError(f"valid_mask must have shape ({n},); got {mask.shape}.")

        if weights is None:
            w = jnp.ones((n,), dtype=dtype)
        else:
            w = jnp.asarray(weights, dtype=dtype)
            if w.shape != (n,):
                raise ValueError(f"weights must have shape ({n},); got {w.shape}.")

        active_points_finite = jnp.all(jnp.where(mask[:, None], jnp.isfinite(pts), True))
        active_weights_finite = jnp.all(
            jnp.where(mask, jnp.isfinite(w) & (w >= jnp.asarray(0.0, dtype=dtype)), True)
        )
        finite_input = active_points_finite & active_weights_finite

        safe_pts = jnp.where(mask[:, None], pts, jnp.asarray(0.0, dtype=dtype))
        safe_pts = jnp.where(finite_input, safe_pts, jnp.asarray(0.0, dtype=dtype))
        effective_mask = mask & finite_input

        dist = _pairwise_distance(safe_pts, self.metric)
        eps_val = jnp.asarray(self.eps, dtype=dtype)
        adjacency = (dist <= eps_val) & effective_mask[:, None] & effective_mask[None, :]
        neighbor_count = jnp.sum(adjacency, axis=-1, dtype=jnp.int32)
        is_core = effective_mask & (neighbor_count >= self.min_points)

        core_roots = _core_connected_components(adjacency, is_core)
        # Canonical deterministic cluster IDs 0, 1, ... in ascending first-index order.
        idx = jnp.arange(n, dtype=jnp.int32)
        is_rep = is_core & (core_roots == idx)
        rep_id = jnp.cumsum(is_rep.astype(jnp.int32)) - jnp.asarray(1, dtype=jnp.int32)
        core_labels = jnp.where(
            is_core,
            rep_id[jnp.clip(core_roots, 0, n - 1)],
            jnp.asarray(-1, dtype=jnp.int32),
        )

        # Assign border points deterministically to the closest adjacent core point.
        border_candidates = adjacency & is_core[None, :]
        inf_d = jnp.asarray(math.inf, dtype=dtype)
        core_dist = jnp.where(border_candidates, dist, inf_d)
        nearest_core = jnp.argmin(core_dist, axis=-1)
        has_core_neighbor = jnp.any(border_candidates, axis=-1)
        raw_labels = jnp.where(
            is_core,
            core_labels,
            jnp.where(
                effective_mask & has_core_neighbor,
                core_labels[nearest_core],
                jnp.asarray(-1, dtype=jnp.int32),
            ),
        )

        total_clusters = jnp.sum(is_rep, dtype=jnp.int32)
        cap = self.max_clusters
        overflow = total_clusters > jnp.asarray(cap, dtype=jnp.int32)
        cluster_count = jnp.minimum(total_clusters, jnp.asarray(cap, dtype=jnp.int32))
        labels = jnp.where(raw_labels < cap, raw_labels, jnp.asarray(-1, dtype=jnp.int32))

        # Fixed-capacity weighted group reductions.
        cluster_ids = jnp.arange(cap, dtype=jnp.int32)
        cluster_valid = cluster_ids < cluster_count
        membership = effective_mask[None, :] & (labels[None, :] == cluster_ids[:, None])
        cluster_sizes = jnp.sum(membership, axis=-1, dtype=jnp.int32)
        eff_w = jnp.where(effective_mask, w, jnp.asarray(0.0, dtype=dtype))
        member_w = jnp.where(membership, eff_w[None, :], jnp.asarray(0.0, dtype=dtype))
        cluster_weights = jnp.sum(member_w, axis=-1)
        # If all weights in a valid cluster are zero, fall back to uniform point average.
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        uniform_w = membership.astype(dtype)
        use_weights = cluster_weights > zero
        eff_member_w = jnp.where(use_weights[:, None], member_w, uniform_w)
        denom = jnp.where(
            use_weights, cluster_weights, jnp.maximum(cluster_sizes.astype(dtype), one)
        )
        weighted_sum = eff_member_w @ safe_pts
        centroids = jnp.where(
            cluster_valid[:, None],
            weighted_sum / denom[:, None],
            jnp.zeros((cap, feat), dtype=dtype),
        )

        status = jnp.where(
            ~finite_input,
            jnp.asarray(int(DBSCANStatus.NONFINITE_INPUT), dtype=jnp.int32),
            jnp.where(
                overflow,
                jnp.asarray(int(DBSCANStatus.CLUSTER_CAPACITY_OVERFLOW), dtype=jnp.int32),
                jnp.asarray(int(DBSCANStatus.SUCCESS), dtype=jnp.int32),
            ),
        )
        return MaskedDBSCANResult(
            labels=labels,
            is_core=is_core,
            cluster_valid=cluster_valid,
            cluster_count=cluster_count,
            total_clusters=total_clusters,
            cluster_sizes=cluster_sizes,
            cluster_weights=cluster_weights,
            cluster_centroids=centroids,
            overflow=overflow,
            status=status,
            plan_id=self.plan_id,
        )


__all__ = [
    "DBSCANStatus",
    "DistanceMetric",
    "MaskedDBSCANPlan",
    "MaskedDBSCANResult",
]
